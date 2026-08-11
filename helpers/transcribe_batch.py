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


VIDEO_EXTS = {".mp4", ".MP4", ".mov", ".MOV", ".mkv", ".MKV", ".avi", ".AVI", ".m4v"}


def find_videos(videos_dir: Path) -> list[Path]:
    videos = sorted(
        p for p in videos_dir.iterdir()
        if p.is_file() and p.suffix in VIDEO_EXTS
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
        help="scribe = hosted ElevenLabs (billed per audio hour; the only option "
             "that gives (laughs) audio events). "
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
    args = ap.parse_args()

    videos_dir = args.videos_dir.resolve()
    if not videos_dir.is_dir():
        sys.exit(f"not a directory: {videos_dir}")

    edit_dir = (args.edit_dir or (videos_dir / "edit")).resolve()
    (edit_dir / "transcripts").mkdir(parents=True, exist_ok=True)

    videos = find_videos(videos_dir)
    if not videos:
        sys.exit(f"no videos found in {videos_dir}")

    already_cached = [v for v in videos if (edit_dir / "transcripts" / f"{v.stem}.json").exists()]
    pending = [v for v in videos if v not in already_cached]

    print(f"found {len(videos)} videos ({len(already_cached)} cached, {len(pending)} to transcribe)")
    if not pending:
        print("nothing to do")
        return

    if args.engine != "scribe":
        from asr_local import (diarize_many, separate_many, tag_events_many,
                               transcribe_many)

        engine = "auto" if args.engine == "local" else args.engine
        out_paths = [edit_dir / "transcripts" / f"{v.stem}.json" for v in pending]

        stems = None
        if args.separate:
            print("separating vocals (analysis only — the render still uses the mix)")
            t0 = time.time()
            stems = separate_many(pending, edit_dir / "stems")
            print(f"done in {time.time() - t0:.1f}s  ({len(stems)}/{len(pending)} stems)")

        print(f"transcribing {len(pending)} files locally (one worker process)")
        t0 = time.time()
        written = transcribe_many(
            pending, out_paths, engine=engine, language=args.language, stems=stems)
        print(f"\ndone in {time.time() - t0:.1f}s  ({len(written)}/{len(pending)} written)")

        if args.diarize:
            print(f"labelling speakers "
                  f"({'n=' + str(args.num_speakers) if args.num_speakers else 'count estimated'})")
            t0 = time.time()
            n = diarize_many(pending, out_paths, num_speakers=args.num_speakers, stems=stems)
            print(f"done in {time.time() - t0:.1f}s  ({n}/{len(written)} labelled)")
            if not args.num_speakers:
                print("  note: the automatic speaker count is unreliable on short "
                      "phrases — pass --num-speakers when you know it")

        if args.detect_events:
            print("tagging audio events ((laughs), (applause), (crying) …)")
            t0 = time.time()
            n = tag_events_many(pending, out_paths, stems=stems)
            print(f"done in {time.time() - t0:.1f}s  ({n}/{len(written)} scanned)")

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
