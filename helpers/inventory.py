"""Build and audit the canonical media inventory for a video-use project."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

try:
    from transcribe_batch import AUDIO_EXTS, find_videos
    from transcript_cache import assign_source_ids, atomic_write_json, write_sources_manifest
except ImportError:
    from helpers.transcribe_batch import AUDIO_EXTS, find_videos
    from helpers.transcript_cache import (
        assign_source_ids,
        atomic_write_json,
        write_sources_manifest,
    )


def _rate(value: str | None) -> float | None:
    if not value or value == "0/0":
        return None
    try:
        return round(float(Fraction(value)), 6)
    except (ValueError, ZeroDivisionError):
        return None


def probe_media(path: Path) -> tuple[dict[str, Any], str | None]:
    """Return compact ffprobe metadata and an actionable error, if any."""
    proc = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_format", "-show_streams",
            "-of", "json", str(path),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        message = proc.stderr.strip().splitlines()
        return {}, message[-1] if message else f"ffprobe exit {proc.returncode}"
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        return {}, f"invalid ffprobe JSON: {exc}"

    streams = payload.get("streams") if isinstance(payload, dict) else []
    streams = streams if isinstance(streams, list) else []
    video = next((stream for stream in streams if stream.get("codec_type") == "video"), None)
    audio = next((stream for stream in streams if stream.get("codec_type") == "audio"), None)
    fmt = payload.get("format") if isinstance(payload.get("format"), dict) else {}
    try:
        duration = round(float(fmt.get("duration")), 3)
    except (TypeError, ValueError):
        duration = None

    metadata: dict[str, Any] = {
        "kind": "video" if video else ("audio" if audio else "unknown"),
        "duration_s": duration,
        "container": fmt.get("format_name"),
        "size_bytes": path.stat().st_size,
    }
    if video:
        tags = video.get("tags") if isinstance(video.get("tags"), dict) else {}
        rotation = tags.get("rotate")
        for side_data in video.get("side_data_list") or []:
            if isinstance(side_data, dict) and side_data.get("rotation") is not None:
                rotation = side_data["rotation"]
                break
        metadata["video"] = {
            "codec": video.get("codec_name"),
            "width": video.get("width"),
            "height": video.get("height"),
            "fps": _rate(video.get("avg_frame_rate") or video.get("r_frame_rate")),
            "pix_fmt": video.get("pix_fmt"),
            "color_transfer": video.get("color_transfer"),
            "rotation": rotation,
        }
    if audio:
        metadata["audio"] = {
            "codec": audio.get("codec_name"),
            "sample_rate": int(audio["sample_rate"]) if str(audio.get("sample_rate", "")).isdigit() else None,
            "channels": audio.get("channels"),
        }
    return metadata, None


def build_inventory(
    sources_dir: Path,
    edit_dir: Path,
    *,
    recursive: bool = True,
    prune: bool = False,
) -> dict[str, Any]:
    sources_dir = sources_dir.resolve()
    edit_dir = edit_dir.resolve()
    media = find_videos(sources_dir, recursive=recursive, edit_dir=edit_dir)
    source_ids = assign_source_ids(media, edit_dir)
    metadata: dict[Path, dict[str, Any]] = {}
    errors: list[dict[str, str]] = []
    for path in media:
        details, error = probe_media(path)
        if error:
            details = {
                "kind": "audio" if path.suffix.lower() in AUDIO_EXTS else "video",
                "probe_error": error,
                "size_bytes": path.stat().st_size,
            }
            errors.append({"source_id": source_ids[path], "path": str(path), "error": error})
        metadata[path] = {"media": details}

    manifest = write_sources_manifest(
        edit_dir,
        source_ids,
        merge=True,
        prune=prune,
        metadata=metadata,
    )
    rows = [
        {
            "source_id": source_ids[path],
            "path": str(path),
            **metadata[path]["media"],
        }
        for path in media
    ]
    return {
        "sources_dir": str(sources_dir),
        "edit_dir": str(edit_dir),
        "manifest": str(manifest),
        "n_sources": len(rows),
        "n_errors": len(errors),
        "sources": rows,
        "errors": errors,
        "passed": bool(rows) and not errors,
    }


def _print_report(report: dict[str, Any]) -> None:
    print(f"inventory: {'PASS' if report['passed'] else 'FAIL'} "
          f"({report['n_sources']} source(s), {report['n_errors']} error(s))")
    for row in report["sources"]:
        duration = row.get("duration_s")
        duration_text = f"{duration:.2f}s" if isinstance(duration, (int, float)) else "duration?"
        if row.get("kind") == "video":
            video = row.get("video") or {}
            spec = f"{video.get('width')}x{video.get('height')}@{video.get('fps')}"
        else:
            audio = row.get("audio") or {}
            spec = f"{audio.get('sample_rate')}Hz/{audio.get('channels')}ch"
        print(f"  {row['source_id']:<24} {row.get('kind', 'unknown'):<7} "
              f"{duration_text:<12} {spec:<24} {row['path']}")
    for error in report["errors"]:
        print(f"  ERROR {error['source_id']}: {error['error']}")
    print(f"manifest: {report['manifest']}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Inventory and ffprobe all project media")
    ap.add_argument("sources_dir", type=Path)
    ap.add_argument(
        "--edit-dir", type=Path, default=None,
        help="Project edit directory (default: <sources_dir>/edit)",
    )
    ap.add_argument("--no-recursive", action="store_true")
    ap.add_argument(
        "--prune", action="store_true",
        help="Remove manifest sources not present in this inventory scan",
    )
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    sources_dir = args.sources_dir.resolve()
    if not sources_dir.is_dir():
        sys.exit(f"not a directory: {sources_dir}")
    edit_dir = (args.edit_dir or (sources_dir / "edit")).resolve()
    edit_dir.mkdir(parents=True, exist_ok=True)
    report = build_inventory(
        sources_dir,
        edit_dir,
        recursive=not args.no_recursive,
        prune=args.prune,
    )
    _print_report(report)
    if args.json:
        atomic_write_json(args.json.resolve(), report)
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
