"""Rebase legacy absolute project paths after moving a video-use project."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

try:
    from transcript_cache import atomic_write_json, portable_path
except ImportError:
    from helpers.transcript_cache import atomic_write_json, portable_path


def _mapped(value: Any, old_root: Path, new_root: Path, edit_dir: Path) -> str | None:
    if not isinstance(value, str):
        return None
    path = Path(value).expanduser()
    if not path.is_absolute():
        return None
    try:
        remainder = path.resolve().relative_to(old_root)
    except ValueError:
        return None
    return portable_path(new_root / remainder, edit_dir)


def rebase_project(
    edit_dir: Path,
    old_root: Path,
    new_root: Path,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    edit_dir = edit_dir.resolve()
    old_root = old_root.expanduser().resolve()
    new_root = new_root.expanduser().resolve()
    changes: list[dict[str, str]] = []

    def record(file: Path, field: str, old: str, new: str) -> None:
        changes.append({"file": str(file), "field": field, "old": old, "new": new})

    sources_path = edit_dir / "sources.json"
    if sources_path.exists():
        payload = json.loads(sources_path.read_text(encoding="utf-8"))
        sources = payload.get("sources") if isinstance(payload, dict) else None
        if isinstance(sources, dict):
            for source_id, entry in sources.items():
                if not isinstance(entry, dict):
                    continue
                for field in ("path", "provenance_manifest"):
                    replacement = _mapped(entry.get(field), old_root, new_root, edit_dir)
                    if replacement is not None:
                        record(sources_path, f"sources.{source_id}.{field}", entry[field], replacement)
                        entry[field] = replacement
            payload["version"] = 2
            payload["path_base"] = "edit_dir"
            if not dry_run:
                atomic_write_json(sources_path, payload)

    for transcript_path in sorted((edit_dir / "transcripts").glob("*.json")):
        payload = json.loads(transcript_path.read_text(encoding="utf-8"))
        metadata = payload.get("_video_use") if isinstance(payload, dict) else None
        if not isinstance(metadata, dict):
            continue
        replacement = _mapped(metadata.get("source_path"), old_root, new_root, edit_dir)
        if replacement is not None:
            record(
                transcript_path,
                "_video_use.source_path",
                metadata["source_path"],
                replacement,
            )
            metadata["source_path"] = replacement
            metadata["schema_version"] = 2
            if not dry_run:
                atomic_write_json(transcript_path, payload)

    edl_path = edit_dir / "edl.json"
    if edl_path.exists():
        payload = json.loads(edl_path.read_text(encoding="utf-8"))
        sources = payload.get("sources") if isinstance(payload, dict) else None
        if isinstance(sources, dict):
            for source_id, value in list(sources.items()):
                replacement = _mapped(value, old_root, new_root, edit_dir)
                if replacement is not None:
                    record(edl_path, f"sources.{source_id}", value, replacement)
                    sources[source_id] = replacement
            if not dry_run:
                atomic_write_json(edl_path, payload)

    return {
        "edit_dir": str(edit_dir),
        "old_root": str(old_root),
        "new_root": str(new_root),
        "dry_run": dry_run,
        "n_changes": len(changes),
        "changes": changes,
        "passed": True,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Rebase legacy absolute paths after moving a project")
    ap.add_argument("edit_dir", type=Path)
    ap.add_argument("--old-root", type=Path, required=True)
    ap.add_argument("--new-root", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()
    if not args.edit_dir.is_dir():
        sys.exit(f"not a directory: {args.edit_dir}")
    try:
        report = rebase_project(
            args.edit_dir,
            args.old_root,
            args.new_root,
            dry_run=args.dry_run,
        )
    except (OSError, json.JSONDecodeError) as exc:
        sys.exit(f"rebase failed: {exc}")
    print(f"rebase: PASS ({report['n_changes']} path(s) "
          f"{'would change' if args.dry_run else 'changed'})")
    for change in report["changes"]:
        print(f"  {change['field']}: {change['old']} -> {change['new']}")
    if args.json:
        atomic_write_json(args.json.resolve(), report)


if __name__ == "__main__":
    main()
