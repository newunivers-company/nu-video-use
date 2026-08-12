"""Verify that release evidence is complete, immutable, and traceable on NAS."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

try:
    from archive_experiment import (
        DEFAULT_MOUNT_ROOT,
        DEFAULT_NAS_ROOT,
        ArchiveError,
        sha256_file,
    )
    from experiment import ExperimentError, audit_archives
except ImportError:
    from helpers.archive_experiment import (
        DEFAULT_MOUNT_ROOT,
        DEFAULT_NAS_ROOT,
        ArchiveError,
        sha256_file,
    )
    from helpers.experiment import ExperimentError, audit_archives

REPO_ROOT = Path(__file__).resolve().parent.parent
REPOSITORY_MANIFEST = REPO_ROOT / "datasets" / "release-evidence.json"
PACKAGED_MANIFEST = Path(__file__).resolve().with_name("release-evidence.json")
DEFAULT_MANIFEST = (
    REPOSITORY_MANIFEST
    if (REPO_ROOT / "pyproject.toml").is_file() and REPOSITORY_MANIFEST.is_file()
    else PACKAGED_MANIFEST
)


class EvidenceError(RuntimeError):
    """Release evidence cannot support the claimed release."""


def current_release() -> str:
    pyproject = REPO_ROOT / "pyproject.toml"
    if pyproject.is_file():
        text = pyproject.read_text(encoding="utf-8")
        project = text.split("[project]", 1)
        if len(project) == 2:
            section = project[1].split("\n[", 1)[0]
            match = re.search(r'^version\s*=\s*["\']([^"\']+)["\']', section, re.MULTILINE)
            if match:
                return match.group(1)
    try:
        return importlib.metadata.version("video-use")
    except importlib.metadata.PackageNotFoundError as exc:
        raise EvidenceError("cannot determine installed video-use release") from exc


def load_manifest(path: Path, *, expected_release: str | None = None) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvidenceError(f"cannot read evidence manifest {path}: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("version") != 1:
        raise EvidenceError("evidence manifest must be an object with version=1")
    experiments = payload.get("experiments")
    if not isinstance(experiments, list) or not experiments:
        raise EvidenceError("evidence manifest must declare at least one experiment")
    release = payload.get("release")
    if not isinstance(release, str) or not release:
        raise EvidenceError("evidence manifest must declare a release")
    if expected_release is not None and release != expected_release:
        raise EvidenceError(
            f"evidence release {release} does not match expected release {expected_release}"
        )
    return payload


def assess_evidence(
    manifest: dict[str, Any],
    audit: dict[str, Any],
    *,
    expected_release: str | None = None,
) -> dict[str, Any]:
    issues = list(audit.get("issues") or [])
    archived = {
        item.get("experiment_id"): item
        for item in audit.get("experiments", [])
        if isinstance(item, dict) and isinstance(item.get("experiment_id"), str)
    }
    checked = []
    if expected_release is not None and manifest.get("release") != expected_release:
        issues.append({
            "code": "release_mismatch",
            "expected": expected_release,
            "actual": manifest.get("release"),
        })
    seen: set[str] = set()
    for index, expected in enumerate(manifest.get("experiments", [])):
        if not isinstance(expected, dict):
            issues.append({"code": "manifest_entry", "index": index})
            continue
        experiment_id = expected.get("experiment_id")
        tree = expected.get("tree_sha256")
        if not isinstance(experiment_id, str) or not experiment_id:
            issues.append({"code": "manifest_experiment_id", "index": index})
            continue
        if experiment_id in seen:
            issues.append({"code": "duplicate_experiment", "experiment_id": experiment_id})
            continue
        seen.add(experiment_id)
        collection = archived.get(experiment_id)
        if collection is None:
            issues.append({"code": "missing_experiment", "experiment_id": experiment_id})
            continue
        if not isinstance(collection.get("snapshots"), list) and not collection.get(
            "payload_verified"
        ):
            issues.append({"code": "payload_not_verified", "experiment_id": experiment_id})
        if (
            not isinstance(tree, str)
            or len(tree) != 64
            or any(character not in "0123456789abcdef" for character in tree)
        ):
            issues.append({"code": "manifest_tree_sha256", "experiment_id": experiment_id})
            continue
        candidates = collection.get("snapshots")
        if not isinstance(candidates, list):
            candidates = [collection]
        actual = next(
            (
                item for item in candidates
                if isinstance(item, dict) and item.get("tree_sha256") == tree
            ),
            None,
        )
        if actual is None:
            issues.append({
                "code": "tree_sha256_mismatch",
                "experiment_id": experiment_id,
                "expected": tree,
                "actual": [
                    item.get("tree_sha256") for item in candidates if isinstance(item, dict)
                ],
            })
            continue
        if not actual.get("payload_verified"):
            issues.append({"code": "payload_not_verified", "experiment_id": experiment_id})
        checked.append({
            "experiment_id": experiment_id,
            "tree_sha256": actual.get("tree_sha256"),
            "snapshot": actual.get("snapshot"),
            "payload_verified": actual.get("payload_verified"),
        })
    return {
        "document_type": "nu_video_use_release_evidence_report",
        "schema_version": "1.0",
        "release": manifest.get("release"),
        "checked": checked,
        "pending_count": audit.get("pending_count"),
        "audited_snapshot_count": audit.get("snapshot_count"),
        "verified_snapshot_count": audit.get("verified_snapshot_count"),
        "issues": issues,
        "passed": not issues,
    }


def parser() -> argparse.ArgumentParser:  # pragma: no cover - clean-wheel CLI smoke
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument(
        "--nas-root",
        type=Path,
        default=Path(os.environ.get("NU_VIDEO_USE_NAS_ROOT", str(DEFAULT_NAS_ROOT))),
    )
    ap.add_argument(
        "--mount-root",
        type=Path,
        default=Path(os.environ.get("NU_VIDEO_USE_NAS_MOUNT", str(DEFAULT_MOUNT_ROOT))),
    )
    ap.add_argument("--pending-root", type=Path, default=None)
    ap.add_argument("--no-mount-check", action="store_true")
    ap.add_argument("--json", type=Path, default=None, help="Also write the report")
    return ap


def main() -> None:  # pragma: no cover - clean-wheel CLI smoke
    args = parser().parse_args()
    try:
        manifest_path = args.manifest.expanduser().resolve()
        release = current_release()
        manifest = load_manifest(manifest_path, expected_release=release)
        audit, _passed = audit_archives(
            args.nas_root,
            mount_root=None if args.no_mount_check else args.mount_root,
            pending_root=args.pending_root,
            verify_payloads=True,
        )
        report = assess_evidence(manifest, audit, expected_release=release)
        report["evidence_manifest"] = str(manifest_path)
        report["evidence_manifest_sha256"] = sha256_file(manifest_path)
    except (ArchiveError, EvidenceError, ExperimentError, OSError) as exc:
        print(f"release-evidence: error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
