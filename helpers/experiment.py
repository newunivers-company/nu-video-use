#!/usr/bin/env python3
"""Run, archive, audit, retry, and restore video-use experiments."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO

try:
    from .archive_experiment import (
        ARCHIVE_DOCUMENT_TYPE,
        ARCHIVE_MANIFEST,
        DEFAULT_MOUNT_ROOT,
        DEFAULT_NAS_ROOT,
        LOCAL_RECEIPT,
        RECEIPT_DOCUMENT_TYPE,
        SUPPORTED_SCHEMA_VERSIONS,
        ArchiveError,
        _validate_experiment_id,
        _validate_mount,
        archive_experiment,
        load_json,
        sha256_file,
        verify_snapshot,
        write_json_atomic,
    )
except ImportError:
    from archive_experiment import (
        ARCHIVE_DOCUMENT_TYPE,
        ARCHIVE_MANIFEST,
        DEFAULT_MOUNT_ROOT,
        DEFAULT_NAS_ROOT,
        LOCAL_RECEIPT,
        RECEIPT_DOCUMENT_TYPE,
        SUPPORTED_SCHEMA_VERSIONS,
        ArchiveError,
        _validate_experiment_id,
        _validate_mount,
        archive_experiment,
        load_json,
        sha256_file,
        verify_snapshot,
        write_json_atomic,
    )

SCHEMA_VERSION = "1.0"
RUN_DOCUMENT_TYPE = "nu_video_use_experiment_run"
PENDING_DOCUMENT_TYPE = "nu_video_use_pending_archive"
RESTORE_DOCUMENT_TYPE = "nu_video_use_experiment_restore"
AUDIT_DOCUMENT_TYPE = "nu_video_use_archive_audit"
RUN_MANIFEST = "experiment-run.json"
PENDING_RECEIPT = Path(".nas-archive/pending.json")
SENSITIVE_OPTION = re.compile(
    r"(?:api[-_]?key|authorization|password|secret|token|credential)", re.IGNORECASE
)


class ExperimentError(RuntimeError):
    """Raised when an experiment lifecycle operation cannot be completed."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def default_pending_root() -> Path:
    configured = os.environ.get("NU_VIDEO_USE_PENDING_ROOT")
    if configured:
        return Path(configured).expanduser()
    return Path.home() / ".local/state/nu-video-use/pending"


def redact_command(command: list[str]) -> list[str]:
    """Keep a reproducible command without persisting obvious inline secrets."""

    redacted: list[str] = []
    hide_next = False
    for token in command:
        if hide_next:
            redacted.append("***REDACTED***")
            hide_next = False
            continue
        if token.startswith("-") and "=" in token:
            option, value = token.split("=", 1)
            redacted.append(f"{option}=***REDACTED***" if SENSITIVE_OPTION.search(option) else token)
            continue
        redacted.append(token)
        if token.startswith("-") and SENSITIVE_OPTION.search(token):
            hide_next = True
    return redacted


def _stream_to_log(pipe: TextIO, terminal: TextIO, log: TextIO) -> None:
    for line in iter(pipe.readline, ""):
        terminal.write(line)
        terminal.flush()
        log.write(line)
        log.flush()
    pipe.close()


def run_command(
    command: list[str],
    *,
    cwd: Path,
    stdout_log: Path,
    stderr_log: Path,
) -> tuple[int, float]:
    stdout_log.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with stdout_log.open("w", encoding="utf-8") as stdout_file, stderr_log.open(
        "w", encoding="utf-8"
    ) as stderr_file:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            bufsize=1,
        )
        assert process.stdout is not None and process.stderr is not None
        threads = [
            threading.Thread(
                target=_stream_to_log,
                args=(process.stdout, sys.stdout, stdout_file),
                daemon=True,
            ),
            threading.Thread(
                target=_stream_to_log,
                args=(process.stderr, sys.stderr, stderr_file),
                daemon=True,
            ),
        ]
        for thread in threads:
            thread.start()
        try:
            returncode = process.wait()
        except KeyboardInterrupt:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            returncode = 130
        for thread in threads:
            thread.join()
    return returncode, round(time.monotonic() - started, 3)


def queue_pending_archive(
    source_root: Path,
    experiment_id: str,
    *,
    pending_root: Path,
    nas_root: Path,
    mount_root: Path | None,
    error: str,
) -> dict[str, Any]:
    """Create a verified local snapshot so an unavailable NAS cannot lose evidence."""

    pending_root = pending_root.expanduser().resolve()
    local_receipt = archive_experiment(
        source_root,
        pending_root / "content",
        experiment_id=experiment_id,
        mount_root=None,
        write_source_receipt=False,
    )
    tree_sha256 = str(local_receipt["tree_sha256"])
    record_path = pending_root / "queue" / f"{experiment_id}-{tree_sha256[:16]}.json"
    previous: dict[str, Any] = {}
    if record_path.is_file():
        loaded = load_json(record_path)
        if isinstance(loaded, dict):
            previous = loaded
    record = {
        "document_type": PENDING_DOCUMENT_TYPE,
        "schema_version": SCHEMA_VERSION,
        "status": "pending",
        "created_at": previous.get("created_at") or utc_now(),
        "updated_at": utc_now(),
        "attempts": int(previous.get("attempts") or 0) + 1,
        "experiment_id": experiment_id,
        "original_source_root": str(source_root),
        "pending_snapshot": local_receipt["snapshot"],
        "pending_payload": str(Path(local_receipt["snapshot"]) / "payload"),
        "tree_sha256": tree_sha256,
        "file_count": local_receipt["file_count"],
        "total_bytes": local_receipt["total_bytes"],
        "nas_root": str(nas_root),
        "mount_root": str(mount_root) if mount_root is not None else None,
        "last_error": error,
    }
    write_json_atomic(record_path, record)
    write_json_atomic(source_root / PENDING_RECEIPT, {**record, "queue_record": str(record_path)})
    return {**record, "queue_record": str(record_path)}


def finalize_experiment(
    source_root: Path,
    *,
    experiment_id: str | None = None,
    nas_root: Path = DEFAULT_NAS_ROOT,
    mount_root: Path | None = DEFAULT_MOUNT_ROOT,
    pending_root: Path | None = None,
) -> dict[str, Any]:
    source_root = source_root.expanduser().resolve()
    if not source_root.is_dir():
        raise ExperimentError(f"experiment directory does not exist: {source_root}")
    stable_id = _validate_experiment_id(experiment_id or source_root.name)
    try:
        receipt = archive_experiment(
            source_root,
            nas_root,
            experiment_id=stable_id,
            mount_root=mount_root,
        )
        return {"status": receipt["status"], "archived": True, "receipt": receipt}
    except (ArchiveError, OSError) as exc:
        try:
            pending = queue_pending_archive(
                source_root,
                stable_id,
                pending_root=(pending_root or default_pending_root()),
                nas_root=nas_root,
                mount_root=mount_root,
                error=str(exc),
            )
        except (ArchiveError, OSError) as pending_exc:
            raise ExperimentError(
                f"NAS archive failed ({exc}); verified pending copy also failed ({pending_exc})"
            ) from pending_exc
        return {
            "status": "queued",
            "archived": False,
            "archive_error": str(exc),
            "pending": pending,
        }


def run_experiment(
    source_root: Path,
    command: list[str],
    *,
    experiment_id: str | None = None,
    cwd: Path | None = None,
    nas_root: Path = DEFAULT_NAS_ROOT,
    mount_root: Path | None = DEFAULT_MOUNT_ROOT,
    pending_root: Path | None = None,
) -> tuple[dict[str, Any], int]:
    if not command:
        raise ExperimentError("experiment command is empty")
    source_root = source_root.expanduser().resolve()
    source_root.mkdir(parents=True, exist_ok=True)
    stable_id = _validate_experiment_id(experiment_id or source_root.name)
    command_cwd = (cwd or Path.cwd()).expanduser().resolve()
    if not command_cwd.is_dir():
        raise ExperimentError(f"command working directory does not exist: {command_cwd}")
    logs = source_root / "logs"
    stdout_log = logs / "command.stdout.log"
    stderr_log = logs / "command.stderr.log"
    started_at = utc_now()
    returncode, duration_s = run_command(
        command,
        cwd=command_cwd,
        stdout_log=stdout_log,
        stderr_log=stderr_log,
    )
    run_manifest = {
        "document_type": RUN_DOCUMENT_TYPE,
        "schema_version": SCHEMA_VERSION,
        "experiment_id": stable_id,
        "status": "passed" if returncode == 0 else "failed",
        "started_at": started_at,
        "finished_at": utc_now(),
        "duration_s": duration_s,
        "command": redact_command(command),
        "cwd": str(command_cwd),
        "exit_code": returncode,
        "stdout_log": str(stdout_log.relative_to(source_root)),
        "stderr_log": str(stderr_log.relative_to(source_root)),
        "archive_required": True,
    }
    write_json_atomic(source_root / RUN_MANIFEST, run_manifest)
    archive_result = finalize_experiment(
        source_root,
        experiment_id=stable_id,
        nas_root=nas_root,
        mount_root=mount_root,
        pending_root=pending_root,
    )
    result = {"run": run_manifest, "archive": archive_result}
    exit_code = returncode if returncode != 0 else (0 if archive_result["archived"] else 3)
    return result, exit_code


def retry_pending(
    *,
    pending_root: Path,
    nas_root: Path | None = None,
    mount_root: Path | None = DEFAULT_MOUNT_ROOT,
) -> tuple[dict[str, Any], bool]:
    queue = pending_root.expanduser().resolve() / "queue"
    records = sorted(queue.glob("*.json")) if queue.is_dir() else []
    results: list[dict[str, Any]] = []
    for record_path in records:
        record = load_json(record_path)
        if not isinstance(record, dict) or record.get("document_type") != PENDING_DOCUMENT_TYPE:
            results.append({"record": str(record_path), "status": "invalid"})
            continue
        if record.get("status") != "pending":
            continue
        destination = Path(str(nas_root or record["nas_root"]))
        payload = Path(record["pending_payload"])
        configured_mount = mount_root
        if nas_root is None and record.get("mount_root"):
            configured_mount = Path(record["mount_root"])
        try:
            receipt = archive_experiment(
                payload,
                destination,
                experiment_id=str(record["experiment_id"]),
                mount_root=configured_mount,
                write_source_receipt=False,
            )
        except (ArchiveError, OSError) as exc:
            record["updated_at"] = utc_now()
            record["attempts"] = int(record.get("attempts") or 0) + 1
            record["last_error"] = str(exc)
            write_json_atomic(record_path, record)
            results.append({"record": str(record_path), "status": "pending", "error": str(exc)})
            continue
        record.update(
            {
                "status": "completed",
                "updated_at": utc_now(),
                "archive_receipt": receipt,
                "last_error": None,
            }
        )
        write_json_atomic(record_path, record)
        results.append({"record": str(record_path), "status": "completed", "receipt": receipt})
    passed = all(item["status"] == "completed" for item in results)
    return {"processed": len(results), "results": results, "passed": passed}, passed


def audit_archives(
    nas_root: Path,
    *,
    mount_root: Path | None = DEFAULT_MOUNT_ROOT,
    pending_root: Path | None = None,
    verify_payloads: bool = False,
) -> tuple[dict[str, Any], bool]:
    nas_root = nas_root.expanduser().resolve()
    _validate_mount(nas_root, mount_root.expanduser().resolve() if mount_root else None)
    issues: list[dict[str, Any]] = []
    experiments: list[dict[str, Any]] = []
    if not nas_root.is_dir():
        raise ExperimentError(f"NAS experiment root does not exist: {nas_root}")
    total_snapshots = 0
    verified_snapshots = 0
    for experiment_dir in sorted(nas_root.iterdir()):
        if experiment_dir.is_symlink():
            issues.append({"code": "invalid_experiment_entry", "path": str(experiment_dir)})
            continue
        if not experiment_dir.is_dir():
            continue
        try:
            _validate_experiment_id(experiment_dir.name)
        except ArchiveError as exc:
            issues.append({
                "code": "invalid_experiment_id", "path": str(experiment_dir), "error": str(exc)
            })
            continue
        snapshots_dir = experiment_dir / "snapshots"
        staging = sorted(snapshots_dir.glob(".staging-*"))
        for path in staging:
            issues.append({"code": "stale_staging", "path": str(path)})
        snapshot_records: list[dict[str, Any]] = []
        completed_snapshots: list[Path] = []
        if snapshots_dir.is_dir() and not snapshots_dir.is_symlink():
            for path in sorted(snapshots_dir.iterdir()):
                if path.name.startswith(".staging-"):
                    continue
                if path.is_symlink() or not path.is_dir():
                    issues.append({"code": "invalid_snapshot_entry", "path": str(path)})
                    continue
                completed_snapshots.append(path)
        elif not snapshots_dir.exists():
            issues.append({"code": "missing_snapshots", "path": str(experiment_dir)})
        else:
            issues.append({"code": "invalid_snapshots", "path": str(snapshots_dir)})

        previous_tree: str | None = None
        for snapshot in completed_snapshots:
            total_snapshots += 1
            declared_tree: str | None = None
            try:
                if snapshot.resolve().parent != snapshots_dir.resolve():
                    raise ExperimentError("snapshot resolves outside its experiment snapshots directory")
                raw_manifest = load_json(snapshot / ARCHIVE_MANIFEST)
                if isinstance(raw_manifest, dict) and isinstance(
                    raw_manifest.get("tree_sha256"), str
                ):
                    declared_tree = raw_manifest["tree_sha256"]
                if verify_payloads:
                    manifest = verify_snapshot(snapshot)
                else:
                    manifest = raw_manifest
                    if not isinstance(manifest, dict):
                        raise ExperimentError("archive manifest is not an object")
                    if manifest.get("document_type") != ARCHIVE_DOCUMENT_TYPE:
                        raise ExperimentError("archive manifest document_type is invalid")
                    if manifest.get("schema_version") not in SUPPORTED_SCHEMA_VERSIONS:
                        raise ExperimentError("archive manifest schema_version is invalid")
                    if manifest.get("archive_id") != snapshot.name:
                        raise ExperimentError("archive_id does not match snapshot directory")
                    if manifest.get("experiment_id") != experiment_dir.name:
                        raise ExperimentError("manifest experiment_id does not match collection")
                    files = manifest.get("files")
                    if not isinstance(files, list) or not files:
                        raise ExperimentError("archive manifest files are missing")
                    tree = manifest.get("tree_sha256")
                    if not isinstance(tree, str) or len(tree) != 64:
                        raise ExperimentError("archive manifest tree_sha256 is invalid")
                if manifest.get("experiment_id") != experiment_dir.name:
                    raise ExperimentError("manifest experiment_id does not match collection")
                if (
                    manifest.get("schema_version") == "1.1"
                    and manifest.get("previous_tree_sha256") != previous_tree
                ):
                    raise ExperimentError("snapshot history link does not match previous tree")
                record = {
                    "archive_id": snapshot.name,
                    "snapshot": str(snapshot.resolve()),
                    "tree_sha256": manifest["tree_sha256"],
                    "file_count": manifest["file_count"],
                    "total_bytes": manifest["total_bytes"],
                    "archive_manifest_sha256": sha256_file(snapshot / ARCHIVE_MANIFEST),
                    "payload_verified": verify_payloads,
                    "is_latest": False,
                }
                snapshot_records.append(record)
                if verify_payloads:
                    verified_snapshots += 1
            except (ArchiveError, ExperimentError, KeyError, OSError) as exc:
                issues.append({
                    "code": "invalid_snapshot", "path": str(snapshot), "error": str(exc)
                })
            finally:
                if declared_tree is not None:
                    previous_tree = declared_tree

        latest_path = experiment_dir / "latest.json"
        if not latest_path.is_file():
            issues.append({"code": "missing_latest", "path": str(experiment_dir)})
            continue
        try:
            latest = load_json(latest_path)
            if (
                not isinstance(latest, dict)
                or latest.get("document_type") != RECEIPT_DOCUMENT_TYPE
                or not latest.get("verified")
            ):
                raise ExperimentError("latest receipt is not verified")
            if latest.get("experiment_id") != experiment_dir.name:
                raise ExperimentError("latest receipt experiment_id does not match collection")
            snapshot = Path(str(latest["snapshot"])).expanduser()
            resolved_snapshot = snapshot.resolve()
            if resolved_snapshot.parent != snapshots_dir.resolve() or snapshot.is_symlink():
                raise ExperimentError("latest snapshot is outside its experiment snapshots directory")
            matching = next(
                (item for item in snapshot_records if Path(item["snapshot"]) == resolved_snapshot),
                None,
            )
            if matching is None:
                raise ExperimentError("latest receipt does not name a valid audited snapshot")
            manifest_path = resolved_snapshot / ARCHIVE_MANIFEST
            expected_manifest_path = Path(str(latest.get("archive_manifest", ""))).resolve()
            if expected_manifest_path != manifest_path.resolve():
                raise ExperimentError("latest archive_manifest path does not match snapshot")
            if latest.get("archive_manifest_sha256") != matching["archive_manifest_sha256"]:
                raise ExperimentError("latest archive manifest hash is stale")
            for field in ("tree_sha256", "file_count", "total_bytes"):
                if latest.get(field) != matching[field]:
                    raise ExperimentError(f"latest receipt {field} does not match manifest")
            matching["is_latest"] = True
            experiments.append(
                {
                    "experiment_id": experiment_dir.name,
                    "snapshot": matching["snapshot"],
                    "tree_sha256": matching["tree_sha256"],
                    "file_count": matching["file_count"],
                    "total_bytes": matching["total_bytes"],
                    "payload_verified": matching["payload_verified"],
                    "snapshot_count": len(completed_snapshots),
                    "verified_count": sum(
                        bool(item["payload_verified"]) for item in snapshot_records
                    ),
                    "snapshots": snapshot_records,
                }
            )
        except (ArchiveError, ExperimentError, KeyError, OSError) as exc:
            issues.append({"code": "invalid_archive", "path": str(experiment_dir), "error": str(exc)})

    pending_dir = (pending_root or default_pending_root()).expanduser().resolve() / "queue"
    pending_records = []
    if pending_dir.is_dir():
        for path in sorted(pending_dir.glob("*.json")):
            record = load_json(path)
            if isinstance(record, dict) and record.get("status") == "pending":
                pending_records.append(str(path))
                issues.append({"code": "pending_archive", "path": str(path)})
    report = {
        "document_type": AUDIT_DOCUMENT_TYPE,
        "schema_version": SCHEMA_VERSION,
        "audited_at": utc_now(),
        "nas_root": str(nas_root),
        "verify_payloads": verify_payloads,
        "experiment_count": len(experiments),
        "snapshot_count": total_snapshots,
        "verified_snapshot_count": verified_snapshots,
        "experiments": experiments,
        "pending_count": len(pending_records),
        "issues": issues,
        "passed": not issues,
    }
    return report, not issues


def restore_experiment(snapshot: Path, destination: Path) -> dict[str, Any]:
    snapshot = snapshot.expanduser().resolve()
    destination = destination.expanduser().resolve()
    if destination.exists():
        raise ExperimentError(f"restore destination already exists: {destination}")
    if not destination.parent.is_dir():
        raise ExperimentError(f"restore destination parent does not exist: {destination.parent}")
    manifest = verify_snapshot(snapshot)
    staging = destination.with_name(f".{destination.name}.restore-{uuid.uuid4().hex}")
    try:
        staging.mkdir()
        payload = snapshot / "payload"
        for record in manifest["files"]:
            relative = Path(record["path"])
            source = payload / relative
            target = staging / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            file_stat = target.lstat()
            if not stat.S_ISREG(file_stat.st_mode) or file_stat.st_size != record["size"]:
                raise ExperimentError(f"restored member size/type mismatch: {target}")
            if sha256_file(target) != record["sha256"]:
                raise ExperimentError(f"restored member SHA-256 mismatch: {target}")
        receipt = {
            "document_type": RESTORE_DOCUMENT_TYPE,
            "schema_version": SCHEMA_VERSION,
            "restored_at": utc_now(),
            "snapshot": str(snapshot),
            "destination": str(destination),
            "tree_sha256": manifest["tree_sha256"],
            "file_count": manifest["file_count"],
            "total_bytes": manifest["total_bytes"],
            "verified": True,
        }
        metadata = staging / LOCAL_RECEIPT.parent
        write_json_atomic(metadata / "restore-receipt.json", receipt)
        shutil.copy2(snapshot / ARCHIVE_MANIFEST, metadata / ARCHIVE_MANIFEST)
        os.rename(staging, destination)
    except Exception as exc:
        if staging.parent == destination.parent and staging.name.startswith(
            f".{destination.name}.restore-"
        ):
            shutil.rmtree(staging, ignore_errors=True)
        if isinstance(exc, (ArchiveError, ExperimentError)):
            raise
        raise ExperimentError(f"restore failed: {exc}") from exc
    return receipt


def _archive_options(parser: argparse.ArgumentParser, *, include_pending: bool = True) -> None:
    parser.add_argument(
        "--nas-root",
        type=Path,
        default=Path(os.environ.get("NU_VIDEO_USE_NAS_ROOT", str(DEFAULT_NAS_ROOT))),
    )
    parser.add_argument(
        "--mount-root",
        type=Path,
        default=Path(os.environ.get("NU_VIDEO_USE_NAS_MOUNT", str(DEFAULT_MOUNT_ROOT))),
    )
    parser.add_argument("--no-mount-check", action="store_true")
    if include_pending:
        parser.add_argument("--pending-root", type=Path, default=default_pending_root())


def parser() -> argparse.ArgumentParser:  # pragma: no cover - clean-wheel CLI smoke
    ap = argparse.ArgumentParser(description=__doc__)
    subparsers = ap.add_subparsers(dest="action", required=True)

    run = subparsers.add_parser("run", help="Run a command and archive success or failure evidence")
    run.add_argument("experiment_dir", type=Path)
    run.add_argument("--experiment-id")
    run.add_argument("--cwd", type=Path)
    _archive_options(run)
    run.add_argument("command", nargs=argparse.REMAINDER)

    finalize = subparsers.add_parser("finalize", help="Archive an existing experiment directory")
    finalize.add_argument("experiment_dir", type=Path)
    finalize.add_argument("--experiment-id")
    _archive_options(finalize)

    retry = subparsers.add_parser("retry", help="Retry every queued NAS archive")
    _archive_options(retry)

    audit = subparsers.add_parser("audit", help="Audit NAS receipts and optional payload hashes")
    _archive_options(audit)
    audit.add_argument("--verify", action="store_true", help="Re-hash every archived payload")

    restore = subparsers.add_parser("restore", help="Verify and restore one immutable snapshot")
    restore.add_argument("snapshot", type=Path)
    restore.add_argument("destination", type=Path)
    return ap


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - clean-wheel CLI smoke
    raw_arguments = list(sys.argv[1:] if argv is None else argv)
    separated_command: list[str] | None = None
    if raw_arguments[:1] == ["run"] and "--" in raw_arguments:
        separator = raw_arguments.index("--")
        separated_command = raw_arguments[separator + 1:]
        raw_arguments = raw_arguments[:separator]
        # ``argparse.REMAINDER`` starts consuming at experiment_dir, including
        # options that follow it.  The documented CLI puts the directory first,
        # so move that one positional behind the run options before parsing.
        if len(raw_arguments) > 1 and not raw_arguments[1].startswith("-"):
            raw_arguments = [
                raw_arguments[0], *raw_arguments[2:], raw_arguments[1]
            ]
    args = parser().parse_args(raw_arguments)
    if separated_command is not None:
        args.command = separated_command
    mount_root = None if getattr(args, "no_mount_check", False) else getattr(args, "mount_root", None)
    try:
        if args.action == "run":
            command = list(args.command)
            if command and command[0] == "--":
                command = command[1:]
            result, exit_code = run_experiment(
                args.experiment_dir,
                command,
                experiment_id=args.experiment_id,
                cwd=args.cwd,
                nas_root=args.nas_root,
                mount_root=mount_root,
                pending_root=args.pending_root,
            )
        elif args.action == "finalize":
            result = finalize_experiment(
                args.experiment_dir,
                experiment_id=args.experiment_id,
                nas_root=args.nas_root,
                mount_root=mount_root,
                pending_root=args.pending_root,
            )
            exit_code = 0 if result["archived"] else 3
        elif args.action == "retry":
            result, passed = retry_pending(
                pending_root=args.pending_root,
                nas_root=args.nas_root,
                mount_root=mount_root,
            )
            exit_code = 0 if passed else 3
        elif args.action == "audit":
            result, passed = audit_archives(
                args.nas_root,
                mount_root=mount_root,
                pending_root=args.pending_root,
                verify_payloads=args.verify,
            )
            exit_code = 0 if passed else 1
        else:
            result = restore_experiment(args.snapshot, args.destination)
            exit_code = 0
    except (ArchiveError, ExperimentError, OSError) as exc:
        print(f"experiment: error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
