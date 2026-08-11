"""Batch-transcribe every video in a directory with 4 parallel workers.

Walks <videos_dir> for common video extensions, runs ElevenLabs Scribe on
each, writes transcripts to <videos_dir>/edit/transcripts/<name>.json.

Cached per-file: any source that already has a transcript is skipped.

Usage:
    python helpers/transcribe_batch.py <videos_dir>
    python helpers/transcribe_batch.py <videos_dir> --workers 4
    python helpers/transcribe_batch.py <videos_dir> --num-speakers 2
    python helpers/transcribe_batch.py <videos_dir> --edit-dir /custom/edit
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from transcribe import load_api_key, transcribe_one
from transcript_cache import (
    assign_source_ids,
    cache_status,
    needs_diarization,
    needs_event_detection,
    transcription_config,
    write_sources_manifest,
)


VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".m4v", ".webm"}


def find_videos(videos_dir: Path) -> list[Path]:
    videos = sorted(
        p for p in videos_dir.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    )
    return videos


def main() -> None:
    ap = argparse.ArgumentParser(description="Parallel batch transcription of a videos directory")
    ap.add_argument("videos_dir", type=Path, help="Directory containing source videos")
    ap.add_argument(
        "--edit-dir",
        type=Path,
        default=None,
        help="Edit output directory (default: <videos_dir>/edit)",
    )
    ap.add_argument("--workers", type=int, default=4, help="Parallel workers (default: 4)")
    ap.add_argument(
        "--engine",
        default="scribe",
        choices=["scribe", "local", "whisperx", "qwen3"],
        help="scribe = hosted ElevenLabs (billed per audio hour; speaker labels "
             "and audio events included). "
             "local = route by language (zh/ja→qwen3, else whisperx). "
             "whisperx/qwen3 force one engine. Local engines are free and offline; "
             "add --diarize for speaker labels.",
    )
    ap.add_argument(
        "--diarize",
        action="store_true",
        help="Local engines only. Labels speakers as a post-pass using SpeechBrain "
             "ECAPA embeddings + clustering. Accurate when --num-speakers is given; "
             "the automatic count is unreliable on ~1s phrases.",
    )
    ap.add_argument(
        "--separate",
        action="store_true",
        help="Local engines only. Runs analysis on an HTDemucs vocals stem instead "
             "of the mix (the render always uses the original audio). "
             "MEASURED NOT TO HELP cut finding on this project's material: against "
             "the audio that actually plays it bought +0.5dB of gap contrast and "
             "cost 13 of 149 cut candidates. Left in for material where music "
             "genuinely masks dialogue — measure before trusting it. Stems cached.",
    )
    ap.add_argument(
        "--detect-events",
        action="store_true",
        help="Local engines only. Tags (laughs)/(applause)/(crying)/(sigh) with an "
             "AudioSet classifier, and records how much of the clip is scored with "
             "background music — silence-based cut candidates are unreliable when it is.",
    )
    ap.add_argument(
        "--language",
        type=str,
        default=None,
        help="Optional ISO language code. Omit to auto-detect per file.",
    )
    ap.add_argument(
        "--num-speakers",
        type=int,
        default=None,
        help="Optional number of speakers. Improves diarization when known.",
    )
    ap.add_argument(
        "--refresh",
        action="store_true",
        help="Re-transcribe every source, replacing valid and legacy cache entries.",
    )
    ap.add_argument(
        "--refresh-postprocess",
        action="store_true",
        help="Re-run requested local diarization/event passes even when metadata matches.",
    )
    args = ap.parse_args()

    videos_dir = args.videos_dir.resolve()
    if not videos_dir.is_dir():
        sys.exit(f"not a directory: {videos_dir}")

    edit_dir = (args.edit_dir or (videos_dir / "edit")).resolve()
    (edit_dir / "transcripts").mkdir(parents=True, exist_ok=True)

    videos = find_videos(videos_dir)
    if not videos:
        sys.exit(f"no videos found in {videos_dir}")

    source_ids = assign_source_ids(videos, edit_dir)
    manifest = write_sources_manifest(edit_dir, source_ids)
    print(f"source manifest: {manifest}")

    def transcript_path(video: Path) -> Path:
        return edit_dir / "transcripts" / f"{source_ids[video]}.json"

    local_api = None
    if args.engine == "scribe":
        selected_engine = "scribe"
        model_name = "scribe_v1"
    else:
        from asr_local import (OUT_OF_PROCESS, diarize_many, select_engine,
                               separate_many, tag_events_many, transcribe_many)

        selected_engine = (
            select_engine(args.language) if args.engine == "local" else args.engine
        )
        model_name = OUT_OF_PROCESS[selected_engine]["default_model"]
        local_api = (diarize_many, separate_many, tag_events_many, transcribe_many)

    config = transcription_config(
        selected_engine,
        model=model_name,
        language=args.language,
        num_speakers=None,
        separate=args.separate if args.engine != "scribe" else False,
    )
    if args.engine == "scribe":
        config["num_speakers"] = args.num_speakers

    statuses = {v: cache_status(transcript_path(v), v, config) for v in videos}
    already_cached = [v for v in videos if not args.refresh and statuses[v].reusable]
    pending = [v for v in videos if v not in already_cached]

    print(f"found {len(videos)} videos ({len(already_cached)} cached, {len(pending)} to transcribe)")
    for video in videos:
        status = statuses[video]
        if status.state not in {"missing", "valid"}:
            print(f"  cache {source_ids[video]}: {status.state} — {status.reason}")

    if not pending and args.engine == "scribe":
        print("nothing to do")
        return

    if args.engine != "scribe":
        assert local_api is not None
        diarize_many, separate_many, tag_events_many, transcribe_many = local_api
        out_paths = [transcript_path(v) for v in pending]

        existing_diarize = [
            v for v in already_cached
            if args.diarize and (
                args.refresh_postprocess
                or needs_diarization(transcript_path(v), args.num_speakers)
            )
        ]
        planned_diarize = list(dict.fromkeys([*existing_diarize, *pending])) if args.diarize else []

        stems = None
        if args.separate:
            print("separating vocals (analysis only — the render still uses the mix)")
            t0 = time.time()
            stem_targets = list(dict.fromkeys([*pending, *planned_diarize]))
            stems = separate_many(
                stem_targets, edit_dir / "stems", cache_names=source_ids)
            print(f"done in {time.time() - t0:.1f}s  ({len(stems)}/{len(stem_targets)} stems)")

        written: list[Path] = []
        if pending:
            print(f"transcribing {len(pending)} files locally (one worker process)")
            t0 = time.time()
            written = transcribe_many(
                pending,
                out_paths,
                engine=selected_engine,
                model_name=model_name,
                language=args.language,
                stems=stems,
                source_ids=[source_ids[v] for v in pending],
                cache_config=config,
            )
            print(f"\ndone in {time.time() - t0:.1f}s  ({len(written)}/{len(pending)} written)")
        else:
            print("transcription cache is current")

        if args.diarize:
            diarize_targets = [
                v for v in videos
                if transcript_path(v).exists() and (
                    args.refresh_postprocess
                    or needs_diarization(transcript_path(v), args.num_speakers)
                )
            ]
            print(f"labelling speakers "
                  f"({'n=' + str(args.num_speakers) if args.num_speakers else 'count estimated'})")
            if diarize_targets:
                t0 = time.time()
                n = diarize_many(
                    diarize_targets,
                    [transcript_path(v) for v in diarize_targets],
                    num_speakers=args.num_speakers,
                    stems=stems,
                )
                print(f"done in {time.time() - t0:.1f}s  ({n}/{len(diarize_targets)} labelled)")
            else:
                print("  cached diarization metadata matches; skipping")
            if not args.num_speakers:
                print("  note: the automatic speaker count is unreliable on short "
                      "phrases — pass --num-speakers when you know it")

        if args.detect_events:
            event_targets = [
                v for v in videos
                if transcript_path(v).exists() and (
                    args.refresh_postprocess or needs_event_detection(transcript_path(v))
                )
            ]
            print("tagging audio events ((laughs), (applause), (crying) …)")
            if event_targets:
                t0 = time.time()
                n = tag_events_many(
                    event_targets,
                    [transcript_path(v) for v in event_targets],
                    stems=stems,
                )
                print(f"done in {time.time() - t0:.1f}s  ({n}/{len(event_targets)} scanned)")
            else:
                print("  cached event metadata matches; skipping")

        if len(written) != len(pending):
            sys.exit(1)
        return

    api_key = load_api_key()

    print(f"transcribing {len(pending)} files with {args.workers} parallel workers")
    t0 = time.time()

    errors: list[tuple[Path, str]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                transcribe_one,
                video=v,
                edit_dir=edit_dir,
                api_key=api_key,
                language=args.language,
                num_speakers=args.num_speakers,
                verbose=False,
                source_id=source_ids[v],
                refresh=args.refresh,
            ): v
            for v in pending
        }
        for fut in as_completed(futures):
            v = futures[fut]
            try:
                out = fut.result()
                print(f"  + {v.stem}  →  {out.name}")
            except Exception as e:
                errors.append((v, str(e)))
                print(f"  x {v.stem}  FAILED: {e}")

    dt = time.time() - t0
    print(f"\ndone in {dt:.1f}s")
    if errors:
        print(f"{len(errors)} failures:")
        for v, msg in errors:
            print(f"  {v.name}: {msg}")
        sys.exit(1)


if __name__ == "__main__":
    main()
