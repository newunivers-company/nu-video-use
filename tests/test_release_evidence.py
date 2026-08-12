from __future__ import annotations

import json

import pytest
import release_evidence
import video_use


def test_release_evidence_is_exposed_by_unified_cli():
    assert video_use.COMMANDS["release-evidence"] == "release_evidence.py"


def test_manifest_requires_version_and_experiments(tmp_path):
    path = tmp_path / "evidence.json"
    path.write_text(json.dumps({"version": 1, "experiments": []}), encoding="utf-8")
    with pytest.raises(release_evidence.EvidenceError, match="at least one"):
        release_evidence.load_manifest(path)


def test_packaged_manifest_matches_repository_manifest():
    repository = release_evidence.load_manifest(release_evidence.REPOSITORY_MANIFEST)
    packaged = release_evidence.load_manifest(release_evidence.PACKAGED_MANIFEST)
    assert packaged == repository


def test_evidence_passes_only_for_verified_matching_snapshots():
    tree = "a" * 64
    report = release_evidence.assess_evidence(
        {
            "version": 1,
            "release": "0.3.0",
            "experiments": [{"experiment_id": "quality", "tree_sha256": tree}],
        },
        {
            "issues": [],
            "pending_count": 0,
            "experiments": [{
                "experiment_id": "quality",
                "tree_sha256": tree,
                "snapshot": "/nas/quality/snapshot",
                "payload_verified": True,
                "snapshots": [{
                    "tree_sha256": tree,
                    "snapshot": "/nas/quality/snapshot",
                    "payload_verified": True,
                }],
            }],
        },
    )
    assert report["passed"]
    assert report["checked"][0]["experiment_id"] == "quality"


def test_evidence_can_pin_a_verified_historical_tree():
    old_tree = "a" * 64
    new_tree = "b" * 64
    report = release_evidence.assess_evidence(
        {
            "version": 1,
            "release": "0.3.0",
            "experiments": [{"experiment_id": "quality", "tree_sha256": old_tree}],
        },
        {
            "issues": [],
            "experiments": [{
                "experiment_id": "quality",
                "tree_sha256": new_tree,
                "payload_verified": True,
                "snapshots": [
                    {"tree_sha256": old_tree, "payload_verified": True, "snapshot": "/old"},
                    {"tree_sha256": new_tree, "payload_verified": True, "snapshot": "/new"},
                ],
            }],
        },
        expected_release="0.3.0",
    )

    assert report["passed"]
    assert report["checked"][0]["snapshot"] == "/old"


def test_evidence_rejects_release_mismatch():
    report = release_evidence.assess_evidence(
        {"version": 1, "release": "0.2.0", "experiments": []},
        {"issues": [], "experiments": []},
        expected_release="0.3.0",
    )

    assert not report["passed"]
    assert report["issues"] == [{
        "code": "release_mismatch", "expected": "0.3.0", "actual": "0.2.0",
    }]


def test_evidence_rejects_audit_issues_missing_and_mismatched_experiments():
    report = release_evidence.assess_evidence(
        {
            "version": 1,
            "experiments": [
                {"experiment_id": "missing", "tree_sha256": "a" * 64},
                {"experiment_id": "changed", "tree_sha256": "b" * 64},
            ],
        },
        {
            "issues": [{"code": "stale_staging", "path": "/nas/staging"}],
            "pending_count": 1,
            "experiments": [{
                "experiment_id": "changed",
                "tree_sha256": "c" * 64,
                "snapshot": "/nas/changed",
                "payload_verified": False,
            }],
        },
    )
    codes = {issue["code"] for issue in report["issues"]}
    assert not report["passed"]
    assert codes >= {
        "stale_staging", "missing_experiment", "payload_not_verified",
        "tree_sha256_mismatch",
    }


def test_evidence_rejects_non_hex_tree_identity():
    report = release_evidence.assess_evidence(
        {
            "version": 1,
            "experiments": [{"experiment_id": "quality", "tree_sha256": "z" * 64}],
        },
        {
            "issues": [],
            "pending_count": 0,
            "experiments": [{
                "experiment_id": "quality",
                "tree_sha256": "z" * 64,
                "payload_verified": True,
            }],
        },
    )
    assert not report["passed"]
    assert report["issues"] == [{
        "code": "manifest_tree_sha256", "experiment_id": "quality",
    }]
