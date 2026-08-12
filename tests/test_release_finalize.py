from __future__ import annotations

import json

import pytest
import release_finalize
import video_use


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def test_release_finalize_is_exposed_by_unified_cli():
    assert video_use.COMMANDS["release-finalize"] == "release_finalize.py"


def test_finalize_binds_release_artifacts_and_evidence(tmp_path):
    (tmp_path / "uv.lock").write_text("locked", encoding="utf-8")
    artifact = tmp_path / "dist/package.whl"
    artifact.parent.mkdir()
    artifact.write_bytes(b"wheel")
    evidence_manifest = write_json(tmp_path / "evidence.json", {
        "version": 1,
        "release": "1.2.3",
        "experiments": [{"experiment_id": "quality", "tree_sha256": "a" * 64}],
    })
    evidence_report = write_json(tmp_path / "evidence-report.json", {
        "document_type": "nu_video_use_release_evidence_report",
        "release": "1.2.3",
        "passed": True,
        "evidence_manifest_sha256": release_finalize._sha256(evidence_manifest),
        "checked": [{
            "experiment_id": "quality", "tree_sha256": "a" * 64,
            "payload_verified": True,
        }],
    })
    release_manifest = write_json(tmp_path / "dist/release-manifest.json", {
        "document_type": "nu_video_use_release_manifest",
        "passed": True,
        "version": "1.2.3",
        "git_commit": "b" * 40,
        "uv_lock_sha256": release_finalize._sha256(tmp_path / "uv.lock"),
        "artifacts": [{
            "path": "dist/package.whl", "size": artifact.stat().st_size,
            "sha256": release_finalize._sha256(artifact),
        }],
    })
    output = tmp_path / "dist/attestation.json"

    result = release_finalize.finalize_release(
        tmp_path,
        release_manifest_path=release_manifest,
        evidence_manifest_path=evidence_manifest,
        evidence_report_path=evidence_report,
        output_path=output,
        require_clean=False,
        current_git_commit="b" * 40,
    )

    assert result["passed"]
    assert result["release"] == "1.2.3"
    assert result["experiment_trees"] == [{
        "experiment_id": "quality", "tree_sha256": "a" * 64,
    }]
    assert json.loads(output.read_text())["artifacts"][0]["sha256"] == (
        release_finalize._sha256(artifact)
    )


def test_finalize_rejects_stale_artifact(tmp_path):
    (tmp_path / "uv.lock").write_text("locked", encoding="utf-8")
    artifact = tmp_path / "dist/package.whl"
    artifact.parent.mkdir()
    artifact.write_bytes(b"changed")
    release_manifest = write_json(tmp_path / "release.json", {
        "document_type": "nu_video_use_release_manifest",
        "passed": True,
        "version": "1.2.3",
        "git_commit": "b" * 40,
        "uv_lock_sha256": release_finalize._sha256(tmp_path / "uv.lock"),
        "artifacts": [{"path": "dist/package.whl", "size": 1, "sha256": "a" * 64}],
    })

    with pytest.raises(release_finalize.FinalizeError, match="artifact identity"):
        release_finalize.finalize_release(
            tmp_path,
            release_manifest_path=release_manifest,
            evidence_manifest_path=tmp_path / "missing",
            evidence_report_path=tmp_path / "missing",
            output_path=tmp_path / "attestation.json",
            require_clean=False,
            current_git_commit="b" * 40,
        )
