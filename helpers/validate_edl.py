"""Validate a video-use EDL before ffmpeg is allowed to render it.

The renderer can successfully produce a playable file from an invalid EDL:
negative ranges become empty clips, source overruns shorten the timeline, and a
cut through a spoken word sounds wrong without causing an ffmpeg error.  This
module turns those silent failures into an explicit preflight report.

Relative paths in an EDL are always resolved from the directory containing the
EDL.  For the normal ``<videos_dir>/edit/edl.json`` layout that means overlay
paths are written as ``animations/slot_1/render.mp4`` and subtitles as
``master.srt`` -- never with another leading ``edit/``.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

try:
    from transcript_cache import (
        fingerprints_match,
        read_sources_manifest,
        resolve_portable_path,
        source_fingerprint,
    )
except ImportError:
    from helpers.transcript_cache import (
        fingerprints_match,
        read_sources_manifest,
        resolve_portable_path,
        source_fingerprint,
    )


MIN_CUT_PADDING_S = 0.03
MAX_CUT_PADDING_S = 0.20
SOURCE_END_TOLERANCE_S = 0.02
# A long reaction tail can be an intentional editorial choice. Structural
# corruption, source overruns, cuts inside words, and output escapes can never
# be accepted away.
ACCEPTABLE_VALIDATION_CODES = {"cut_padding"}


@dataclass
class ValidationIssue:
    severity: str  # "error" | "warning"
    code: str
    message: str
    range_index: int | None = None


@dataclass
class ValidationReport:
    issues: list[ValidationIssue] = field(default_factory=list)

    def add(
        self,
        severity: str,
        code: str,
        message: str,
        range_index: int | None = None,
        accepted: set[str] | None = None,
    ) -> None:
        if (
            severity == "error"
            and accepted
            and code in accepted
            and code in ACCEPTABLE_VALIDATION_CODES
        ):
            severity = "warning"
            message = f"(EDL accepted) {message}"
        self.issues.append(ValidationIssue(severity, code, message, range_index))

    @property
    def errors(self) -> list[ValidationIssue]:
        return [issue for issue in self.issues if issue.severity == "error"]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [issue for issue in self.issues if issue.severity == "warning"]

    @property
    def passed(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "errors": len(self.errors),
            "warnings": len(self.warnings),
            "issues": [asdict(issue) for issue in self.issues],
        }


class EdlValidationError(ValueError):
    def __init__(self, report: ValidationReport):
        self.report = report
        super().__init__(f"EDL validation failed with {len(report.errors)} error(s)")


def resolve_edl_path(value: str | Path, edit_dir: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (edit_dir / path).resolve()


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _fps(value: Any) -> Fraction | None:
    try:
        fps = Fraction(str(value))
    except (ValueError, ZeroDivisionError):
        return None
    return fps if 0 < fps <= 480 else None


def _probe_duration(path: Path) -> float | None:
    try:
        proc = subprocess.run(
            [
                "ffprobe", "-v", "error", "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1", str(path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        duration = float(proc.stdout.strip())
        return duration if math.isfinite(duration) and duration >= 0 else None
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None


def _probe_dimensions(path: Path) -> tuple[int, int] | None:
    try:
        proc = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=width,height", "-of", "csv=p=0", str(path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        width, height = (int(value) for value in proc.stdout.strip().split(","))
        return (width, height) if width > 0 and height > 0 else None
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None


def _has_audio_stream(path: Path) -> bool:
    try:
        proc = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "a:0",
                "-show_entries", "stream=index", "-of", "csv=p=0", str(path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        return bool(proc.stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        return False


def _word_entries(payload: dict, report: ValidationReport, source_id: str) -> list[dict]:
    raw_words = payload.get("words")
    if not isinstance(raw_words, list):
        report.add("error", "word_timestamps", f"{source_id}: transcript has no words list")
        return []

    engine = payload.get("_engine") or {}
    if isinstance(engine, dict) and engine.get("aligned") is False:
        report.add(
            "error",
            "word_timestamps",
            f"{source_id}: ASR alignment failed; segment-level timestamps are unsafe for cuts",
        )

    words: list[dict] = []
    previous_start = -math.inf
    for index, word in enumerate(raw_words):
        if not isinstance(word, dict) or word.get("type", "word") != "word":
            continue
        start = _number(word.get("start"))
        end = _number(word.get("end"))
        if start is None or end is None or start < 0 or end <= start:
            report.add(
                "error",
                "word_timestamps",
                f"{source_id}: word entry {index} has an invalid start/end timestamp",
            )
            continue
        if start + 1e-6 < previous_start:
            report.add(
                "error",
                "word_timestamps",
                f"{source_id}: word timestamps are not monotonic at entry {index}",
            )
        previous_start = max(previous_start, start)
        words.append({**word, "start": start, "end": end})
    return words


def _check_cut_boundaries(
    words: list[dict],
    start: float,
    end: float,
    source_duration: float | None,
    source_id: str,
    range_index: int,
    report: ValidationReport,
    accepted: set[str],
) -> None:
    if not words:
        return

    eps = 0.001
    for edge_name, edge in (("start", start), ("end", end)):
        covering = [w for w in words if w["start"] + eps < edge < w["end"] - eps]
        if covering:
            word = covering[0]
            report.add(
                "error",
                "cut_inside_word",
                f"[{range_index}] {source_id} {edge_name}={edge:.3f}s cuts inside "
                f"{word.get('text', '<word>')!r} ({word['start']:.3f}-{word['end']:.3f}s)",
                range_index,
                accepted,
            )

    included = [w for w in words if w["end"] > start and w["start"] < end]
    if not included:
        return

    left_pad = included[0]["start"] - start
    right_pad = end - included[-1]["end"]
    edge_pads = (
        ("start", left_pad, start <= SOURCE_END_TOLERANCE_S),
        (
            "end",
            right_pad,
            source_duration is not None
            and abs(end - source_duration) <= SOURCE_END_TOLERANCE_S,
        ),
    )
    for edge_name, padding, clamped_to_source in edge_pads:
        if clamped_to_source:
            continue
        if padding < MIN_CUT_PADDING_S - eps or padding > MAX_CUT_PADDING_S + eps:
            report.add(
                "error",
                "cut_padding",
                f"[{range_index}] {source_id} {edge_name} padding is {padding * 1000:.0f}ms; "
                f"expected {MIN_CUT_PADDING_S * 1000:.0f}-{MAX_CUT_PADDING_S * 1000:.0f}ms",
                range_index,
                accepted,
            )


def validate_edl(
    edl: Any,
    edit_dir: Path,
    *,
    output_path: Path | None = None,
    check_files: bool = True,
    check_transcripts: bool = True,
    check_subtitles: bool = True,
) -> ValidationReport:
    """Return every structural and production-correctness issue in an EDL."""
    report = ValidationReport()
    edit_dir = edit_dir.resolve()

    if not isinstance(edl, dict):
        report.add("error", "edl_type", "EDL root must be a JSON object")
        return report

    accepted_raw = edl.get("accept") or []
    accepted = set(accepted_raw) if isinstance(accepted_raw, list) else set()
    if accepted_raw and not isinstance(accepted_raw, list):
        report.add("error", "accept_type", "accept must be a list of validation codes")

    version = edl.get("version")
    if version is None:
        report.add("warning", "version", "EDL version is missing; version 1 is assumed")
    elif version != 1:
        report.add("error", "version", f"unsupported EDL version: {version!r}")

    sources = edl.get("sources")
    if not isinstance(sources, dict) or not sources:
        report.add("error", "sources", "sources must be a non-empty object")
        sources = {}

    ranges = edl.get("ranges")
    if not isinstance(ranges, list) or not ranges:
        report.add("error", "ranges", "ranges must be a non-empty array")
        return report

    allow_untranscribed = edl.get("allow_untranscribed", False)
    if not isinstance(allow_untranscribed, bool):
        report.add(
            "error", "allow_untranscribed_type",
            "allow_untranscribed must be true or false",
        )
        allow_untranscribed = False

    resolved_sources: dict[str, Path] = {}
    source_durations: dict[str, float | None] = {}
    source_dimensions: dict[str, tuple[int, int] | None] = {}
    inventory_sources = read_sources_manifest(edit_dir)
    for source_id, value in sources.items():
        if not isinstance(source_id, str) or not source_id:
            report.add("error", "source_id", "source IDs must be non-empty strings")
            continue
        if not isinstance(value, str) or not value:
            report.add("error", "source_path", f"{source_id}: source path must be a string")
            continue
        path = resolve_edl_path(value, edit_dir)
        resolved_sources[source_id] = path
        if inventory_sources:
            inventory_entry = inventory_sources.get(source_id)
            if inventory_entry is None:
                report.add(
                    "error", "source_inventory",
                    f"{source_id}: source ID is not present in {edit_dir / 'sources.json'}",
                )
            else:
                inventory_path = resolve_portable_path(inventory_entry["path"], edit_dir)
                if inventory_path != path.resolve():
                    report.add(
                        "error", "source_inventory",
                        f"{source_id}: EDL path {path} does not match inventory path {inventory_path}",
                    )
        if check_files and not path.is_file():
            report.add("error", "source_missing", f"{source_id}: source does not exist: {path}")
            source_durations[source_id] = None
            source_dimensions[source_id] = None
        elif check_files:
            duration = _probe_duration(path)
            source_durations[source_id] = duration
            source_dimensions[source_id] = _probe_dimensions(path)
            if duration is None:
                report.add("error", "source_unreadable", f"{source_id}: ffprobe could not read {path}")
            inventory_entry = inventory_sources.get(source_id)
            if inventory_entry is not None and inventory_entry.get("fingerprint"):
                try:
                    current_fingerprint = source_fingerprint(path)
                except OSError:
                    current_fingerprint = None
                if current_fingerprint is not None and not fingerprints_match(
                    current_fingerprint, inventory_entry["fingerprint"]
                ):
                    report.add(
                        "error", "source_fingerprint",
                        f"{source_id}: source changed after inventory; rerun inventory and transcription",
                    )

    transcript_words: dict[str, list[dict]] = {}
    if check_transcripts:
        used_source_ids = {
            item.get("source")
            for item in ranges
            if isinstance(item, dict) and isinstance(item.get("source"), str)
            and item.get("source") in sources
        }
        for source_id in sorted(used_source_ids):
            transcript_path = edit_dir / "transcripts" / f"{source_id}.json"
            if not transcript_path.exists():
                report.add(
                    "warning" if allow_untranscribed else "error",
                    "transcript_missing",
                    f"{source_id}: required transcript does not exist: {transcript_path}"
                    + (" (explicitly allowed by EDL)" if allow_untranscribed else ""),
                )
                continue
            try:
                payload = json.loads(transcript_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                report.add(
                    "error", "transcript_invalid",
                    f"{source_id}: cannot read transcript {transcript_path}: {exc}",
                )
                continue
            if not isinstance(payload, dict):
                report.add("error", "transcript_invalid", f"{source_id}: transcript root is not an object")
                continue
            transcript_words[source_id] = _word_entries(payload, report, source_id)

    total = 0.0
    for index, item in enumerate(ranges):
        if not isinstance(item, dict):
            report.add("error", "range_type", f"range {index} must be an object", index)
            continue
        source_id = item.get("source")
        if not isinstance(source_id, str) or source_id not in sources:
            report.add(
                "error", "range_source",
                f"range {index} references unknown source {source_id!r}", index,
            )
            continue
        start = _number(item.get("start"))
        end = _number(item.get("end"))
        if start is None or end is None:
            report.add("error", "range_time", f"range {index} start/end must be finite numbers", index)
            continue
        if start < 0 or end <= start:
            report.add(
                "error", "range_order",
                f"range {index} must satisfy 0 <= start < end (got {start}, {end})", index,
            )
            continue
        duration = source_durations.get(source_id)
        if duration is not None and end > duration + SOURCE_END_TOLERANCE_S:
            report.add(
                "error", "range_overruns_source",
                f"[{index}] {source_id} ends at {end:.3f}s but source duration is {duration:.3f}s",
                index,
                accepted,
            )
        speed = _number(item.get("speed", 1.0))
        if speed is None or not 0.25 <= speed <= 4.0:
            report.add(
                "error", "range_speed",
                f"range {index} speed must be between 0.25 and 4.0", index,
            )
            speed = 1.0
        crop = item.get("crop")
        if crop is not None:
            if not isinstance(crop, dict):
                report.add("error", "range_crop", f"range {index} crop must be an object", index)
            else:
                values = {key: _number(crop.get(key)) for key in ("x", "y", "width", "height")}
                if (
                    any(value is None or not value.is_integer() for value in values.values())
                    or values["x"] < 0 or values["y"] < 0
                    or values["width"] < 2 or values["height"] < 2
                ):
                    report.add(
                        "error", "range_crop",
                        f"range {index} crop needs integer x/y >= 0 and width/height >= 2", index,
                    )
                else:
                    dimensions = source_dimensions.get(source_id)
                    if dimensions and (
                        values["x"] + values["width"] > dimensions[0]
                        or values["y"] + values["height"] > dimensions[1]
                    ):
                        report.add(
                            "error", "range_crop",
                            f"range {index} crop exceeds {dimensions[0]}x{dimensions[1]} source bounds",
                            index,
                        )
        gain = _number(item.get("audio_gain_db", 0.0))
        if gain is None or not -60 <= gain <= 24:
            report.add(
                "error", "range_audio", f"range {index} audio_gain_db must be -60..24", index)
        if "mute" in item and not isinstance(item["mute"], bool):
            report.add("error", "range_audio", f"range {index} mute must be boolean", index)
        transition_overlap = 0.0
        transition = item.get("transition")
        if transition is not None:
            if transition == {"type": "cut"}:
                pass
            elif isinstance(transition, dict) and transition.get("type") == "crossfade":
                transition_duration = _number(transition.get("duration"))
                if set(transition) != {"type", "duration"} or transition_duration is None:
                    report.add(
                        "error", "transition",
                        f"range {index} crossfade needs only type and a finite duration", index,
                    )
                elif not 0.05 <= transition_duration <= 2.0:
                    report.add(
                        "error", "transition",
                        f"range {index} crossfade duration must be 0.05..2.0 seconds", index,
                    )
                elif index == len(ranges) - 1:
                    report.add(
                        "error", "transition",
                        f"range {index} cannot crossfade because it is the final range", index,
                    )
                else:
                    next_item = ranges[index + 1]
                    next_duration = None
                    if isinstance(next_item, dict):
                        next_start = _number(next_item.get("start"))
                        next_end = _number(next_item.get("end"))
                        next_speed = _number(next_item.get("speed", 1.0))
                        if (
                            next_start is not None and next_end is not None
                            and next_end > next_start and next_speed is not None
                            and 0.25 <= next_speed <= 4.0
                        ):
                            next_duration = (next_end - next_start) / next_speed
                    current_duration = (end - start) / speed
                    if next_duration is not None and transition_duration >= min(
                        current_duration, next_duration
                    ):
                        report.add(
                            "error", "transition",
                            f"range {index} crossfade must be shorter than both adjacent ranges",
                            index,
                        )
                    else:
                        transition_overlap = transition_duration
            else:
                report.add(
                    "error", "transition",
                    f"range {index} transition must be cut or crossfade", index,
                )
        total += (end - start) / speed - transition_overlap
        if source_id in transcript_words:
            _check_cut_boundaries(
                transcript_words[source_id], start, end, duration, source_id,
                index, report, accepted,
            )

    declared_total = _number(edl.get("total_duration_s")) if "total_duration_s" in edl else None
    if "total_duration_s" in edl and declared_total is None:
        report.add("error", "total_duration", "total_duration_s must be a finite number")
    elif declared_total is not None and abs(declared_total - total) > 0.05:
        report.add(
            "error", "total_duration",
            f"total_duration_s is {declared_total:.3f}s but ranges sum to {total:.3f}s",
            accepted=accepted,
        )

    output = edl.get("output") or {}
    if not isinstance(output, dict):
        report.add("error", "output", "output must be an object")
    else:
        for dimension in ("width", "height"):
            if dimension not in output:
                continue
            value = _number(output[dimension])
            if value is None or value <= 0 or not value.is_integer():
                report.add("error", "output_spec", f"output.{dimension} must be a positive integer")
            elif int(value) % 2:
                report.add(
                    "warning", "output_even",
                    f"output.{dimension}={int(value)} will be rounded up for yuv420p",
                )
        if "fps" in output and _fps(output["fps"]) is None:
            report.add(
                "error", "output_spec",
                "output.fps must be a positive frame rate <= 480 (decimal or rational string)",
            )

    overlays = edl.get("overlays") or []
    if not isinstance(overlays, list):
        report.add("error", "overlays", "overlays must be an array")
    else:
        for index, overlay in enumerate(overlays):
            if not isinstance(overlay, dict):
                report.add("error", "overlay_type", f"overlay {index} must be an object")
                continue
            value = overlay.get("file")
            if not isinstance(value, str) or not value:
                report.add("error", "overlay_path", f"overlay {index} has no file")
            else:
                path = resolve_edl_path(value, edit_dir)
                if check_files and not path.is_file():
                    report.add("error", "overlay_missing", f"overlay {index} does not exist: {path}")
                elif path.is_file() and not path.is_relative_to(edit_dir):
                    report.add(
                        "warning", "output_location",
                        f"overlay {index} is outside the edit directory: {path}",
                    )
            start = _number(overlay.get("start_in_output"))
            duration = _number(overlay.get("duration"))
            if start is None or start < 0 or duration is None or duration <= 0:
                report.add(
                    "error", "overlay_time",
                    f"overlay {index} needs start_in_output >= 0 and duration > 0",
                )
            elif start + duration > total + 0.02:
                report.add(
                    "error", "overlay_time",
                    f"overlay {index} ends at {start + duration:.3f}s beyond timeline {total:.3f}s",
                    accepted=accepted,
                )

    audio_tracks = edl.get("audio_tracks") or []
    if not isinstance(audio_tracks, list):
        report.add("error", "audio_tracks", "audio_tracks must be an array")
    else:
        for index, track in enumerate(audio_tracks):
            if not isinstance(track, dict):
                report.add("error", "audio_track_type", f"audio track {index} must be an object")
                continue
            value = track.get("file")
            if not isinstance(value, str) or not value:
                report.add("error", "audio_track_path", f"audio track {index} has no file")
                continue
            path = resolve_edl_path(value, edit_dir)
            if check_files and not path.is_file():
                report.add("error", "audio_track_missing", f"audio track {index} does not exist: {path}")
            elif check_files:
                if not _has_audio_stream(path):
                    report.add(
                        "error", "audio_track_stream",
                        f"audio track {index} has no readable audio stream: {path}",
                    )
            start = _number(track.get("start_in_output"))
            source_start = _number(track.get("source_start", 0.0))
            track_duration = _number(track.get("duration"))
            gain = _number(track.get("gain_db", 0.0))
            if start is None or start < 0 or source_start is None or source_start < 0:
                report.add("error", "audio_track_time", f"audio track {index} has invalid start")
            if track_duration is None or track_duration <= 0:
                report.add("error", "audio_track_time", f"audio track {index} duration must be > 0")
            elif start is not None and start + track_duration > total + 0.02:
                report.add(
                    "error", "audio_track_time",
                    f"audio track {index} ends beyond timeline {total:.3f}s",
                )
            if check_files and path.is_file() and source_start is not None and track_duration is not None:
                media_duration = _probe_duration(path)
                if media_duration is None:
                    report.add(
                        "error", "audio_track_unreadable",
                        f"audio track {index} duration could not be read: {path}",
                    )
                elif source_start + track_duration > media_duration + SOURCE_END_TOLERANCE_S:
                    report.add(
                        "error", "audio_track_overrun",
                        f"audio track {index} requests {source_start + track_duration:.3f}s "
                        f"from a {media_duration:.3f}s file",
                    )
            if gain is None or not -60 <= gain <= 24:
                report.add("error", "audio_track_gain", f"audio track {index} gain_db must be -60..24")

    subtitles = edl.get("subtitles")
    if subtitles is not None and check_subtitles:
        if not isinstance(subtitles, str) or not subtitles:
            report.add("error", "subtitle_path", "subtitles must be a non-empty path string")
        else:
            path = resolve_edl_path(subtitles, edit_dir)
            if check_files and not path.is_file():
                report.add("error", "subtitle_missing", f"subtitle file does not exist: {path}")

    if output_path is not None:
        resolved_output = output_path.resolve()
        if not resolved_output.is_relative_to(edit_dir):
            report.add(
                "error", "output_location",
                f"render output must stay inside {edit_dir}, got {resolved_output}",
                accepted=accepted,
            )

    return report


def print_report(report: ValidationReport) -> None:
    if not report.issues:
        print("EDL preflight: PASS")
        return
    print(
        f"EDL preflight: {'PASS' if report.passed else 'FAIL'} "
        f"({len(report.errors)} error(s), {len(report.warnings)} warning(s))"
    )
    for issue in report.issues:
        where = f" range={issue.range_index}" if issue.range_index is not None else ""
        print(f"  [{issue.severity.upper()}] {issue.code}{where}: {issue.message}")


def require_valid_edl(
    edl: Any,
    edit_dir: Path,
    *,
    output_path: Path | None = None,
    check_files: bool = True,
    check_transcripts: bool = True,
    check_subtitles: bool = True,
) -> ValidationReport:
    report = validate_edl(
        edl,
        edit_dir,
        output_path=output_path,
        check_files=check_files,
        check_transcripts=check_transcripts,
        check_subtitles=check_subtitles,
    )
    print_report(report)
    if not report.passed:
        raise EdlValidationError(report)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate a video-use EDL before rendering")
    ap.add_argument("edl", type=Path)
    ap.add_argument("--output", type=Path, default=None, help="Optional render output path to validate")
    ap.add_argument("--no-files", action="store_true", help="Skip source/overlay/subtitle existence probes")
    ap.add_argument("--no-transcripts", action="store_true", help="Skip word-boundary and padding checks")
    ap.add_argument("--json", type=Path, default=None, help="Write the validation report as JSON")
    args = ap.parse_args()

    edl_path = args.edl.resolve()
    if not edl_path.is_file():
        sys.exit(f"edl not found: {edl_path}")
    try:
        edl = json.loads(edl_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        sys.exit(f"invalid EDL JSON: {exc}")

    report = validate_edl(
        edl,
        edl_path.parent,
        output_path=args.output,
        check_files=not args.no_files,
        check_transcripts=not args.no_transcripts,
    )
    print_report(report)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    raise SystemExit(0 if report.passed else 1)


if __name__ == "__main__":
    main()
