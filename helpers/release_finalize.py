"""Bind release artifacts, source identity, and verified experiment evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from release_evidence import load_manifest
except ImportError:
    from helpers.release_evidence import load_manifest


REPO_ROOT = Path(__file__).resolve().parent.parent


class FinalizeError(RuntimeError):
    """The supplied records do not prove one internally consistent release."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FinalizeError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise FinalizeError(f"JSON root must be an object: {path}")
    return value


def _git(repo_root: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", *args], cwd=repo_root, capture_output=True, text=True
    )
    if completed.returncode != 0:
        raise FinalizeError(f"git {' '.join(args)} failed")
    return completed.stdout.strip()


def _relative_file(repo_root: Path, raw: str) -> Path:
    path = (repo_root / raw).resolve()
    try:
        path.relative_to(repo_root.resolve())
    except ValueError as exc:
        raise FinalizeError(f"release artifact is outside repository: {raw}") from exc
    if not path.is_file() or path.is_symlink():
        raise FinalizeError(f"release artifact is missing or invalid: {path}")
    return path


def _report_record(path: Path, *, expected_type: str) -> dict[str, Any]:
    report = _load(path)
    if report.get("document_type") != expected_type:
        raise FinalizeError(f"unexpected report document_type: {path}")
    if report.get("gate", {}).get("passed") is not True:
        raise FinalizeError(f"quality gate did not pass: {path}")
    return {"path": str(path), "sha256": _sha256(path)} | {
        key: report.get(key) for key in ("profile", "n_runs", "n_common_clips")
        if report.get(key) is not None
    }


def finalize_release(
    repo_root: Path,
    *,
    release_manifest_path: Path,
    evidence_manifest_path: Path,
    evidence_report_path: Path,
    output_path: Path,
    quality_reports: list[Path] | None = None,
    stability_reports: list[Path] | None = None,
    require_asr: bool = False,
    require_clean: bool = True,
    current_git_commit: str | None = None,
) -> dict[str, Any]:
    repo_root = repo_root.expanduser().resolve()
    release_manifest_path = release_manifest_path.expanduser().resolve()
    evidence_manifest_path = evidence_manifest_path.expanduser().resolve()
    evidence_report_path = evidence_report_path.expanduser().resolve()
    output_path = output_path.expanduser().resolve()
    if require_clean and _git(repo_root, "status", "--porcelain"):
        raise FinalizeError("release finalization requires a clean worktree")

    release_manifest = _load(release_manifest_path)
    if (
        release_manifest.get("document_type") != "nu_video_use_release_manifest"
        or release_manifest.get("passed") is not True
    ):
        raise FinalizeError("release manifest is not a passing video-use release record")
    release = release_manifest.get("version")
    if not isinstance(release, str) or not release:
        raise FinalizeError("release manifest version is missing")
    commit = current_git_commit or _git(repo_root, "rev-parse", "HEAD")
    if release_manifest.get("git_commit") != commit:
        raise FinalizeError("release manifest commit does not match current HEAD")
    lock_path = repo_root / "uv.lock"
    if release_manifest.get("uv_lock_sha256") != _sha256(lock_path):
        raise FinalizeError("release manifest uv.lock hash is stale")

    artifact_records = []
    for record in release_manifest.get("artifacts", []):
        if not isinstance(record, dict) or not isinstance(record.get("path"), str):
            raise FinalizeError("release manifest contains an invalid artifact record")
        path = _relative_file(repo_root, record["path"])
        actual = {"path": record["path"], "size": path.stat().st_size, "sha256": _sha256(path)}
        if actual != record:
            raise FinalizeError(f"release artifact identity is stale: {path}")
        artifact_records.append(actual)
    if not artifact_records:
        raise FinalizeError("release manifest contains no artifacts")

    evidence_manifest = load_manifest(evidence_manifest_path, expected_release=release)
    evidence_report = _load(evidence_report_path)
    if (
        evidence_report.get("document_type") != "nu_video_use_release_evidence_report"
        or evidence_report.get("passed") is not True
        or evidence_report.get("release") != release
    ):
        raise FinalizeError("release evidence report is not a passing report for this release")
    if evidence_report.get("evidence_manifest_sha256") != _sha256(evidence_manifest_path):
        raise FinalizeError("evidence report is not bound to the supplied evidence manifest")
    expected_trees = {
        (item["experiment_id"], item["tree_sha256"])
        for item in evidence_manifest["experiments"]
    }
    checked_trees = {
        (item.get("experiment_id"), item.get("tree_sha256"))
        for item in evidence_report.get("checked", [])
        if isinstance(item, dict) and item.get("payload_verified") is True
    }
    if expected_trees != checked_trees:
        raise FinalizeError("evidence report does not verify every required experiment tree")

    quality = [
        _report_record(
            path.expanduser().resolve(), expected_type="nu_video_use_asr_quality_report"
        )
        for path in (quality_reports or [])
    ]
    stability = [
        _report_record(
            path.expanduser().resolve(), expected_type="nu_video_use_asr_stability_report"
        )
        for path in (stability_reports or [])
    ]
    if require_asr and (not quality or not stability):
        raise FinalizeError("ASR release finalization requires quality and stability reports")

    attestation = {
        "document_type": "nu_video_use_release_attestation",
        "schema_version": "1.0",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "release": release,
        "git_commit": commit,
        "release_manifest": {
            "path": str(release_manifest_path),
            "sha256": _sha256(release_manifest_path),
        },
        "evidence_manifest": {
            "path": str(evidence_manifest_path),
            "sha256": _sha256(evidence_manifest_path),
        },
        "evidence_report": {
            "path": str(evidence_report_path),
            "sha256": _sha256(evidence_report_path),
        },
        "artifacts": artifact_records,
        "experiment_trees": [
            {"experiment_id": experiment_id, "tree_sha256": tree}
            for experiment_id, tree in sorted(expected_trees)
        ],
        "asr_quality_reports": quality,
        "asr_stability_reports": stability,
        "passed": True,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    try:
        temporary.write_text(
            json.dumps(attestation, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, output_path)
    finally:
        temporary.unlink(missing_ok=True)
    return attestation


def parser() -> argparse.ArgumentParser:  # pragma: no cover - clean-wheel CLI smoke
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    ap.add_argument("--release-manifest", type=Path, default=Path("dist/release-manifest.json"))
    ap.add_argument("--evidence-manifest", type=Path, default=Path("datasets/release-evidence.json"))
    ap.add_argument(
        "--evidence-report", type=Path, default=Path("dist/release-evidence-report.json")
    )
    ap.add_argument("--quality-report", action="append", type=Path, default=[])
    ap.add_argument("--stability-report", action="append", type=Path, default=[])
    ap.add_argument("--require-asr", action="store_true")
    ap.add_argument("--output", type=Path, default=Path("dist/release-attestation.json"))
    return ap


def main() -> None:  # pragma: no cover - clean-wheel CLI smoke
    args = parser().parse_args()
    repo_root = args.repo_root.expanduser().resolve()

    def resolve(path: Path) -> Path:
        return path if path.is_absolute() else repo_root / path

    try:
        result = finalize_release(
            repo_root,
            release_manifest_path=resolve(args.release_manifest),
            evidence_manifest_path=resolve(args.evidence_manifest),
            evidence_report_path=resolve(args.evidence_report),
            output_path=resolve(args.output),
            quality_reports=[resolve(path) for path in args.quality_report],
            stability_reports=[resolve(path) for path in args.stability_report],
            require_asr=args.require_asr,
        )
    except (FinalizeError, OSError) as exc:
        print(f"release-finalize: error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
