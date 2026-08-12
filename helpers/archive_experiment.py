#!/usr/bin/env python3
"""Copy an experiment directory to an immutable, hash-verified NAS snapshot."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ARCHIVE_DOCUMENT_TYPE = "nu_video_use_experiment_archive"
RECEIPT_DOCUMENT_TYPE = "nu_video_use_experiment_archive_receipt"
SCHEMA_VERSION = "1.1"
SUPPORTED_SCHEMA_VERSIONS = {"1.0", SCHEMA_VERSION}
ARCHIVE_MANIFEST = "archive-manifest.json"
LOCAL_RECEIPT = Path(".nas-archive/latest.json")
EXCLUDED_TOP_LEVEL_NAMES = {LOCAL_RECEIPT.parts[0]}
DEFAULT_MOUNT_ROOT = Path("/mnt/newunivers-sdb")
DEFAULT_NAS_ROOT = DEFAULT_MOUNT_ROOT / "nu-video-use/experiments"
EXPERIMENT_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class ArchiveError(RuntimeError):
    """Raised when an archive cannot be proven complete and intact."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _archive_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_json(path: Path) -> Any:
    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ArchiveError(f"{path}: duplicate JSON key: {key}")
            result[key] = value
        return result

    try:
        with path.open(encoding="utf-8") as handle:
            return json.load(handle, object_pairs_hook=reject_duplicates)
    except (OSError, json.JSONDecodeError) as exc:
        raise ArchiveError(f"cannot read JSON {path}: {exc}") from exc


def _relative_to(path: Path, parent: Path, *, label: str) -> Path:
    try:
        return path.resolve().relative_to(parent.resolve())
    except ValueError as exc:
        raise ArchiveError(f"{label} {path} is outside {parent}") from exc


def _validate_experiment_id(value: str) -> str:
    if not EXPERIMENT_ID_PATTERN.fullmatch(value):
        raise ArchiveError(
            "experiment ID must start with an ASCII letter or digit and contain only "
            "ASCII letters, digits, '.', '_', or '-' (maximum 128 characters)"
        )
    return value


def _validate_mount(nas_root: Path, mount_root: Path | None) -> None:
    if mount_root is None:
        return
    _relative_to(nas_root, mount_root, label="NAS root")
    if not mount_root.is_mount():
        raise ArchiveError(f"required NAS mount is not mounted: {mount_root}")


def _source_files(source_root: Path) -> list[Path]:
    files: list[Path] = []
    for path in sorted(source_root.rglob("*")):
        relative = path.relative_to(source_root)
        if relative.parts and relative.parts[0] in EXCLUDED_TOP_LEVEL_NAMES:
            continue
        if path.is_symlink():
            raise ArchiveError(f"archive source contains a symlink: {path}")
        if path.is_file():
            files.append(path)
        elif not path.is_dir():
            raise ArchiveError(f"archive source contains an unsupported entry: {path}")
    if not files:
        raise ArchiveError(f"archive source contains no files: {source_root}")
    return files


def _inventory(source_root: Path) -> list[dict[str, Any]]:
    return [
        {
            "path": path.relative_to(source_root).as_posix(),
            "size": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in _source_files(source_root)
    ]


def _tree_digest(files: list[dict[str, Any]]) -> str:
    payload = json.dumps(
        files,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _safe_archive_member(payload_root: Path, raw: str) -> Path:
    relative = Path(raw)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ArchiveError(f"unsafe archive member path: {raw!r}")
    destination = (payload_root / relative).resolve()
    _relative_to(destination, payload_root, label="archive member")
    return destination


def verify_snapshot(snapshot: Path, *, expected_tree_sha256: str | None = None) -> dict[str, Any]:
    """Re-hash a snapshot and fail unless its manifest and payload match exactly."""

    snapshot = snapshot.expanduser().resolve()
    manifest_path = snapshot / ARCHIVE_MANIFEST
    manifest = load_json(manifest_path)
    if not isinstance(manifest, dict):
        raise ArchiveError(f"{manifest_path}: archive manifest must be an object")
    if manifest.get("document_type") != ARCHIVE_DOCUMENT_TYPE:
        raise ArchiveError(f"{manifest_path}: invalid document_type")
    if manifest.get("schema_version") not in SUPPORTED_SCHEMA_VERSIONS:
        raise ArchiveError(f"{manifest_path}: invalid schema_version")
    archive_id = manifest.get("archive_id")
    staging_name = (
        isinstance(archive_id, str)
        and snapshot.name.startswith(f".staging-{archive_id}-")
    )
    if not isinstance(archive_id, str) or (archive_id != snapshot.name and not staging_name):
        raise ArchiveError(f"{manifest_path}: archive_id does not match snapshot directory")
    experiment_id = manifest.get("experiment_id")
    if not isinstance(experiment_id, str):
        raise ArchiveError(f"{manifest_path}: experiment_id is missing")
    _validate_experiment_id(experiment_id)
    previous_tree = manifest.get("previous_tree_sha256")
    if previous_tree is not None and (
        not isinstance(previous_tree, str)
        or len(previous_tree) != 64
        or any(character not in "0123456789abcdef" for character in previous_tree)
    ):
        raise ArchiveError(f"{manifest_path}: previous_tree_sha256 is invalid")
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise ArchiveError(f"{manifest_path}: files must be a non-empty array")
    tree_sha256 = manifest.get("tree_sha256")
    if tree_sha256 != _tree_digest(files):
        raise ArchiveError(f"{manifest_path}: tree_sha256 does not match its inventory")
    if expected_tree_sha256 is not None and tree_sha256 != expected_tree_sha256:
        raise ArchiveError(f"{manifest_path}: tree_sha256 does not match the requested source")

    payload_root = snapshot / "payload"
    declared_paths: set[str] = set()
    total_bytes = 0
    for index, record in enumerate(files):
        if not isinstance(record, dict) or set(record) != {"path", "size", "sha256"}:
            raise ArchiveError(f"{manifest_path}: files[{index}] has invalid fields")
        raw_path = record.get("path")
        size = record.get("size")
        digest = record.get("sha256")
        if not isinstance(raw_path, str) or raw_path in declared_paths:
            raise ArchiveError(f"{manifest_path}: files[{index}].path is invalid or duplicated")
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            raise ArchiveError(f"{manifest_path}: files[{index}].size is invalid")
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ArchiveError(f"{manifest_path}: files[{index}].sha256 is invalid")
        path = _safe_archive_member(payload_root, raw_path)
        try:
            file_stat = path.lstat()
        except OSError as exc:
            raise ArchiveError(f"cannot inspect archive member {path}: {exc}") from exc
        if not stat.S_ISREG(file_stat.st_mode):
            raise ArchiveError(f"archive member is missing or not a regular file: {path}")
        if file_stat.st_size != size:
            raise ArchiveError(f"archive member size mismatch: {path}")
        if sha256_file(path) != digest:
            raise ArchiveError(f"archive member SHA-256 mismatch: {path}")
        declared_paths.add(raw_path)
        total_bytes += size

    if not payload_root.is_dir() or payload_root.is_symlink():
        raise ArchiveError(f"archive payload is missing or not a directory: {payload_root}")
    actual_paths: set[str] = set()
    for directory, directory_names, file_names in os.walk(payload_root, followlinks=False):
        current = Path(directory)
        for name in directory_names:
            path = current / name
            if not stat.S_ISDIR(path.lstat().st_mode):
                raise ArchiveError(f"archive payload contains an invalid directory: {path}")
        for name in file_names:
            path = current / name
            if not stat.S_ISREG(path.lstat().st_mode):
                raise ArchiveError(f"archive payload contains an unsupported entry: {path}")
            actual_paths.add(path.relative_to(payload_root).as_posix())
    if actual_paths != declared_paths:
        raise ArchiveError(f"{manifest_path}: payload file set does not exactly match inventory")
    if manifest.get("file_count") != len(files) or manifest.get("total_bytes") != total_bytes:
        raise ArchiveError(f"{manifest_path}: file_count or total_bytes is stale")
    return manifest


def _existing_snapshot(experiment_dir: Path, tree_sha256: str) -> Path | None:
    snapshots = experiment_dir / "snapshots"
    if not snapshots.is_dir():
        return None
    suffix = f"-{tree_sha256[:16]}"
    for candidate in sorted(snapshots.iterdir(), reverse=True):
        if candidate.is_dir() and not candidate.is_symlink() and candidate.name.endswith(suffix):
            verify_snapshot(candidate, expected_tree_sha256=tree_sha256)
            return candidate
    return None


def _previous_tree_sha256(experiment_dir: Path) -> str | None:
    """Return the newest complete snapshot identity for the manifest history link."""

    snapshots = experiment_dir / "snapshots"
    if not snapshots.is_dir():
        return None
    for candidate in sorted(snapshots.iterdir(), reverse=True):
        if candidate.name.startswith(".staging-") or candidate.is_symlink():
            continue
        if not candidate.is_dir():
            continue
        manifest = load_json(candidate / ARCHIVE_MANIFEST)
        if not isinstance(manifest, dict):
            continue
        tree = manifest.get("tree_sha256")
        if isinstance(tree, str) and len(tree) == 64:
            return tree
    return None


def _write_receipts(
    source_root: Path,
    nas_root: Path,
    snapshot: Path,
    manifest: dict[str, Any],
    *,
    status: str,
    write_source_receipt: bool = True,
) -> dict[str, Any]:
    manifest_path = snapshot / ARCHIVE_MANIFEST
    receipt: dict[str, Any] = {
        "document_type": RECEIPT_DOCUMENT_TYPE,
        "schema_version": SCHEMA_VERSION,
        "recorded_at": _now(),
        "status": status,
        "experiment_id": manifest["experiment_id"],
        "source_root": str(source_root),
        "nas_root": str(nas_root),
        "snapshot": str(snapshot),
        "archive_manifest": str(manifest_path),
        "archive_manifest_sha256": sha256_file(manifest_path),
        "tree_sha256": manifest["tree_sha256"],
        "file_count": manifest["file_count"],
        "total_bytes": manifest["total_bytes"],
        "verified": True,
        "local_receipt": str(source_root / LOCAL_RECEIPT) if write_source_receipt else None,
        "local_receipt_written": write_source_receipt,
    }
    if write_source_receipt:
        try:
            write_json_atomic(source_root / LOCAL_RECEIPT, receipt)
        except OSError as exc:
            receipt["local_receipt_written"] = False
            receipt["local_receipt_error"] = str(exc)
    write_json_atomic(snapshot.parent.parent / "latest.json", receipt)
    return receipt


def archive_experiment(
    source_root: Path,
    nas_root: Path = DEFAULT_NAS_ROOT,
    *,
    experiment_id: str | None = None,
    mount_root: Path | None = DEFAULT_MOUNT_ROOT,
    write_source_receipt: bool = True,
) -> dict[str, Any]:
    """Create or reuse a content-addressed experiment snapshot on the NAS."""

    source_root = source_root.expanduser().resolve()
    nas_root = nas_root.expanduser().resolve()
    if not source_root.is_dir():
        raise ArchiveError(f"archive source is not a directory: {source_root}")
    experiment_id = _validate_experiment_id(experiment_id or source_root.name)
    resolved_mount = mount_root.expanduser().resolve() if mount_root is not None else None
    _validate_mount(nas_root, resolved_mount)

    files = _inventory(source_root)
    tree_sha256 = _tree_digest(files)
    experiment_dir = nas_root / experiment_id
    snapshots = experiment_dir / "snapshots"
    try:
        snapshots.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ArchiveError(f"cannot create NAS archive directory {snapshots}: {exc}") from exc

    existing = _existing_snapshot(experiment_dir, tree_sha256)
    if existing is not None:
        manifest = verify_snapshot(existing, expected_tree_sha256=tree_sha256)
        return _write_receipts(
            source_root,
            nas_root,
            existing,
            manifest,
            status="already_archived",
            write_source_receipt=write_source_receipt,
        )

    archive_id = f"{_archive_timestamp()}-{tree_sha256[:16]}"
    destination = snapshots / archive_id
    staging = snapshots / f".staging-{archive_id}-{uuid.uuid4().hex}"
    manifest = {
        "document_type": ARCHIVE_DOCUMENT_TYPE,
        "schema_version": SCHEMA_VERSION,
        "archive_id": archive_id,
        "experiment_id": experiment_id,
        "archived_at": _now(),
        "source_root": str(source_root),
        "source_name": source_root.name,
        "previous_tree_sha256": _previous_tree_sha256(experiment_dir),
        "tree_sha256": tree_sha256,
        "file_count": len(files),
        "total_bytes": sum(record["size"] for record in files),
        "files": files,
    }
    try:
        payload_root = staging / "payload"
        payload_root.mkdir(parents=True)
        for record in files:
            source = source_root / record["path"]
            if source.is_symlink() or not source.is_file():
                raise ArchiveError(f"source changed type while it was being archived: {source}")
            target = _safe_archive_member(payload_root, record["path"])
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            if sha256_file(source) != record["sha256"]:
                raise ArchiveError(f"source changed while it was being archived: {source}")
        write_json_atomic(staging / ARCHIVE_MANIFEST, manifest)
        verified = verify_snapshot(staging, expected_tree_sha256=tree_sha256)
        if destination.exists():
            raise ArchiveError(f"archive destination unexpectedly exists: {destination}")
        os.rename(staging, destination)
    except Exception as exc:
        if staging.parent == snapshots and staging.name.startswith(".staging-"):
            shutil.rmtree(staging, ignore_errors=True)
        if isinstance(exc, ArchiveError):
            raise
        raise ArchiveError(f"NAS archive failed: {exc}") from exc
    return _write_receipts(
        source_root,
        nas_root,
        destination,
        verified,
        status="archived",
        write_source_receipt=write_source_receipt,
    )


def parser() -> argparse.ArgumentParser:  # pragma: no cover - clean-wheel CLI smoke
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", nargs="?", type=Path, help="Experiment directory to snapshot")
    ap.add_argument(
        "--experiment-id",
        help="Stable NAS collection name; defaults to the source directory name",
    )
    ap.add_argument(
        "--nas-root",
        type=Path,
        default=Path(os.environ.get("NU_VIDEO_USE_NAS_ROOT", str(DEFAULT_NAS_ROOT))),
        help=f"Archive collection root (default: {DEFAULT_NAS_ROOT})",
    )
    ap.add_argument(
        "--mount-root",
        type=Path,
        default=Path(os.environ.get("NU_VIDEO_USE_NAS_MOUNT", str(DEFAULT_MOUNT_ROOT))),
        help=f"Mounted filesystem that must contain NAS root (default: {DEFAULT_MOUNT_ROOT})",
    )
    ap.add_argument(
        "--no-mount-check",
        action="store_true",
        help="Allow a non-mounted destination (intended only for tests or deliberate local archives)",
    )
    ap.add_argument(
        "--verify",
        type=Path,
        metavar="SNAPSHOT",
        help="Verify an existing snapshot instead of creating one",
    )
    return ap


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - clean-wheel CLI smoke
    args = parser().parse_args(argv)
    try:
        if args.verify is not None:
            if args.source is not None or args.experiment_id is not None:
                raise ArchiveError("--verify cannot be combined with source or --experiment-id")
            manifest = verify_snapshot(args.verify)
            result = {
                "status": "verified",
                "snapshot": str(args.verify.expanduser().resolve()),
                "tree_sha256": manifest["tree_sha256"],
                "file_count": manifest["file_count"],
                "total_bytes": manifest["total_bytes"],
                "verified": True,
            }
        else:
            if args.source is None:
                raise ArchiveError("source is required unless --verify is used")
            result = archive_experiment(
                args.source,
                args.nas_root,
                experiment_id=args.experiment_id,
                mount_root=None if args.no_mount_check else args.mount_root,
            )
    except (ArchiveError, OSError) as exc:
        print(f"archive-experiment: error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
