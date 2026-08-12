"""Pack all Scribe transcripts in <edit>/transcripts/ into one readable markdown.

Groups word-level entries into phrase-level lines, breaking on any silence
>= 0.5s OR speaker change. Each phrase gets a [start-end] prefix. This is
the PRIMARY artifact the editor sub-agent reads to pick cuts — it fits one
hour of takes in a tenth the tokens of raw Scribe JSON and gives
word-boundary precision from text alone.

Output: <edit>/takes_packed.md

Usage:
    python helpers/pack_transcripts.py --edit-dir <edit_dir>
    python helpers/pack_transcripts.py --edit-dir <edit_dir> --silence-threshold 0.5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:
    from transcript_cache import (
        atomic_write_json,
        atomic_write_text,
        fingerprints_match,
        read_sources_manifest,
        resolve_portable_path,
        source_fingerprint,
    )
except ImportError:
    from helpers.transcript_cache import (
        atomic_write_json,
        atomic_write_text,
        fingerprints_match,
        read_sources_manifest,
        resolve_portable_path,
        source_fingerprint,
    )


# Scripts that do not separate words with spaces. Their ASR "words" are single
# characters, so joining them with " " turns 老公我来看你了 into 老 公 我 来 看 你 了 —
# still parseable, but the LLM reads this file to choose cuts and the spacing
# noise costs both tokens and legibility. Hangul is deliberately absent: Korean
# orthography does use spaces.
UNSPACED_RANGES = (
    (0x3040, 0x30FF),   # Hiragana + Katakana
    (0x3400, 0x4DBF),   # CJK Unified Ideographs Extension A
    (0x4E00, 0x9FFF),   # CJK Unified Ideographs
    (0xF900, 0xFAFF),   # CJK Compatibility Ideographs
)


def _is_unspaced_char(ch: str) -> bool:
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in UNSPACED_RANGES)


def join_tokens(parts: list[str]) -> str:
    """Join ASR tokens, omitting the separator for scripts that have none."""
    letters = [c for p in parts for c in p if c.isalpha() or _is_unspaced_char(c)]
    if letters and sum(1 for c in letters if _is_unspaced_char(c)) / len(letters) >= 0.7:
        return "".join(parts)
    return " ".join(parts)


def format_time(seconds: float) -> str:
    """Format a time in seconds as "NNN.NN" with fixed 6-char width for alignment."""
    return f"{seconds:06.2f}"


def format_duration(seconds: float) -> str:
    """Format a duration as "Ms" or "Mm SSs"."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    m = int(seconds // 60)
    s = seconds - m * 60
    return f"{m}m {s:04.1f}s"


def group_into_phrases(
    words: list[dict],
    silence_threshold: float = 0.5,
) -> list[dict]:
    """Walk a Scribe word list, break into phrases on silence >= threshold
    OR speaker change. Returns list of {start, end, text, speaker_id}.

    Scribe `words` entries have types 'word', 'spacing', or 'audio_event'.
    We keep 'word' and 'audio_event' content in phrase text. 'spacing'
    entries carry the silence information via their start/end times.
    """
    phrases: list[dict] = []
    current_words: list[dict] = []
    current_start: float | None = None
    current_speaker: str | None = None

    def flush() -> None:
        nonlocal current_words, current_start, current_speaker
        if not current_words:
            return
        text_parts: list[str] = []
        for w in current_words:
            t = w.get("type", "word")
            raw = (w.get("text") or "").strip()
            if not raw:
                continue
            if t == "audio_event":
                if not raw.startswith("("):
                    raw = f"({raw})"
            text_parts.append(raw)
        if not text_parts:
            current_words = []
            current_start = None
            current_speaker = None
            return
        text = join_tokens(text_parts)
        text = text.replace(" ,", ",").replace(" .", ".").replace(" ?", "?").replace(" !", "!")
        end_time = current_words[-1].get("end", current_words[-1].get("start", current_start or 0.0))
        phrases.append({
            "start": current_start,
            "end": end_time,
            "text": text,
            "speaker_id": current_speaker,
        })
        current_words = []
        current_start = None
        current_speaker = None

    prev_end: float | None = None

    for w in words:
        t = w.get("type", "word")
        if t == "spacing":
            # spacing entries mark the gaps between words; if the gap is long,
            # flush the current phrase.
            start = w.get("start")
            end = w.get("end")
            if start is not None and end is not None:
                gap = end - start
                if gap >= silence_threshold:
                    flush()
            continue

        # 'word' or 'audio_event'
        start = w.get("start")
        if start is None:
            continue
        speaker = w.get("speaker_id")

        # Flush on speaker change
        if current_speaker is not None and speaker is not None and speaker != current_speaker:
            flush()

        # Flush on a long gap from the previous kept token
        if prev_end is not None and start - prev_end >= silence_threshold:
            flush()

        if current_start is None:
            current_start = start
            current_speaker = speaker
        current_words.append(w)
        prev_end = w.get("end", start)

    flush()
    return phrases


def pack_one_file(json_path: Path, silence_threshold: float) -> tuple[str, float, list[dict]]:
    """Return (header_name, duration, phrases) for one transcript file."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    words = data.get("words", [])
    phrases = group_into_phrases(words, silence_threshold)
    if phrases:
        duration = phrases[-1]["end"] - phrases[0]["start"]
    else:
        duration = 0.0
    return json_path.stem, duration, phrases


def render_markdown(entries: list[tuple[str, float, list[dict]]], silence_threshold: float) -> str:
    lines: list[str] = []
    lines.append("# Packed transcripts")
    lines.append("")
    lines.append(f"Phrase-level, grouped on silences ≥ {silence_threshold:.1f}s or speaker change.")
    lines.append("Use `[start-end]` ranges to address cuts in the EDL.")
    lines.append("")
    for name, duration, phrases in entries:
        lines.append(
            f"## {name}  (speech span: {format_duration(duration)}, {len(phrases)} phrases)"
        )
        if not phrases:
            lines.append("  _no speech detected_")
            lines.append("")
            continue
        for p in phrases:
            spk = p.get("speaker_id")
            if spk is not None:
                # Scribe returns IDs like "speaker_0" — strip the prefix for readability
                spk_str = str(spk)
                if spk_str.startswith("speaker_"):
                    spk_str = spk_str[len("speaker_"):]
                spk_tag = f" S{spk_str}"
            else:
                spk_tag = ""
            lines.append(f"  [{format_time(p['start'])}-{format_time(p['end'])}]{spk_tag} {p['text']}")
        lines.append("")
    return "\n".join(lines)


def audit_transcripts(
    edit_dir: Path,
    *,
    allow_partial: bool = False,
) -> tuple[list[Path], list[dict]]:
    """Select only transcripts belonging to the canonical source inventory."""
    transcripts_dir = edit_dir / "transcripts"
    all_json = {path.stem: path for path in sorted(transcripts_dir.glob("*.json"))}
    manifest = read_sources_manifest(edit_dir)
    if not manifest:
        return list(all_json.values()), []

    selected: list[Path] = []
    issues: list[dict] = []
    for source_id, entry in sorted(manifest.items()):
        source = resolve_portable_path(entry["path"], edit_dir)
        transcript = all_json.get(source_id)
        if not source.is_file():
            issues.append({
                "severity": "error", "code": "source_missing", "source_id": source_id,
                "message": f"source does not exist: {source}",
            })
            continue
        try:
            current_fingerprint = source_fingerprint(source)
        except OSError as exc:
            issues.append({
                "severity": "error", "code": "source_unreadable", "source_id": source_id,
                "message": str(exc),
            })
            continue
        if not fingerprints_match(entry.get("fingerprint"), current_fingerprint):
            issues.append({
                "severity": "error", "code": "inventory_stale", "source_id": source_id,
                "message": "source fingerprint differs from sources.json; rerun inventory/transcribe",
            })
            continue
        if transcript is None:
            issues.append({
                "severity": "warning" if allow_partial else "error",
                "code": "transcript_missing", "source_id": source_id,
                "message": f"transcript does not exist: {transcripts_dir / (source_id + '.json')}",
            })
            continue
        try:
            payload = json.loads(transcript.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            issues.append({
                "severity": "error", "code": "transcript_invalid", "source_id": source_id,
                "message": str(exc),
            })
            continue
        if not isinstance(payload, dict):
            issues.append({
                "severity": "error", "code": "transcript_invalid", "source_id": source_id,
                "message": "transcript root must be an object",
            })
            continue
        metadata = payload.get("_video_use")
        if isinstance(metadata, dict):
            if metadata.get("source_id") not in (None, source_id):
                issues.append({
                    "severity": "error", "code": "transcript_source_id", "source_id": source_id,
                    "message": f"transcript metadata belongs to {metadata.get('source_id')!r}",
                })
                continue
            if not fingerprints_match(metadata.get("source_fingerprint"), current_fingerprint):
                issues.append({
                    "severity": "error", "code": "transcript_stale", "source_id": source_id,
                    "message": "transcript fingerprint does not match the current source",
                })
                continue
        else:
            issues.append({
                "severity": "warning", "code": "legacy_transcript", "source_id": source_id,
                "message": "legacy transcript has no source metadata",
            })
        selected.append(transcript)

    for source_id in sorted(set(all_json) - set(manifest)):
        issues.append({
            "severity": "warning", "code": "orphan_transcript", "source_id": source_id,
            "message": "excluded because it is not present in sources.json",
        })
    return selected, issues


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack Scribe transcripts into takes_packed.md")
    ap.add_argument("--edit-dir", type=Path, required=True, help="Edit directory containing transcripts/")
    ap.add_argument(
        "--silence-threshold",
        type=float,
        default=0.5,
        help="Break phrases on silences >= this (seconds). Default 0.5.",
    )
    ap.add_argument(
        "--allow-partial",
        action="store_true",
        help="Pack available manifest transcripts while warning about sources not yet transcribed",
    )
    ap.add_argument("--report-json", type=Path, default=None)
    ap.add_argument(
        "-o", "--output",
        type=Path,
        default=None,
        help="Output path (default: <edit-dir>/takes_packed.md)",
    )
    args = ap.parse_args()

    edit_dir = args.edit_dir.resolve()
    transcripts_dir = edit_dir / "transcripts"
    if not transcripts_dir.is_dir():
        sys.exit(f"no transcripts directory at {transcripts_dir}")

    json_files, issues = audit_transcripts(edit_dir, allow_partial=args.allow_partial)
    for issue in issues:
        print(f"[{issue['severity'].upper()}] {issue['code']} {issue['source_id']}: "
              f"{issue['message']}")
    errors = [issue for issue in issues if issue["severity"] == "error"]
    if args.report_json:
        atomic_write_json(args.report_json.resolve(), {
            "passed": not errors,
            "selected": [path.stem for path in json_files],
            "issues": issues,
        })
    if errors:
        sys.exit(f"transcript inventory audit failed with {len(errors)} error(s)")
    if not json_files:
        sys.exit(f"no .json files in {transcripts_dir}")

    try:
        entries = [pack_one_file(p, args.silence_threshold) for p in json_files]
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"cannot pack transcript: {exc}") from exc
    markdown = render_markdown(entries, args.silence_threshold)

    out_path = args.output or (edit_dir / "takes_packed.md")
    atomic_write_text(out_path, markdown)

    total_phrases = sum(len(e[2]) for e in entries)
    total_duration = sum(e[1] for e in entries)
    kb = out_path.stat().st_size / 1024
    print(f"packed {len(entries)} transcripts → {out_path}")
    print(f"  {total_phrases} phrases, {format_duration(total_duration)} total speech span")
    print(f"  {kb:.1f} KB")


if __name__ == "__main__":
    main()
