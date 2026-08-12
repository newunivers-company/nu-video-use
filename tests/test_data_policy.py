from __future__ import annotations

import json

import data_policy


def _write(tmp_path, **overrides):
    payload = {
        "version": 1,
        "rights_confirmed": True,
        "consent_status": "confirmed",
        "external_processing": "allowed",
        "retention": "Delete raw sources after 30 days; retain final output.",
    }
    payload.update(overrides)
    path = tmp_path / "dataset-policy.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_valid_policy_allows_hosted_asr(tmp_path):
    assert data_policy.validate_data_policy(_write(tmp_path), engine="scribe")["passed"]


def test_local_only_policy_blocks_scribe_but_allows_local_asr(tmp_path):
    policy = _write(tmp_path, external_processing="local_only")
    hosted = data_policy.validate_data_policy(policy, engine="scribe")
    assert not hosted["passed"]
    assert any(issue["code"] == "egress_blocked" for issue in hosted["issues"])
    assert data_policy.validate_data_policy(policy, engine="local")["passed"]

    quality = data_policy.validate_data_policy(policy, engine="quality")
    assert not quality["passed"]
    assert any(issue["code"] == "egress_blocked" for issue in quality["issues"])


def test_unconfirmed_rights_and_consent_fail(tmp_path):
    report = data_policy.validate_data_policy(
        _write(tmp_path, rights_confirmed=False, consent_status="unconfirmed"),
        engine="local",
    )
    assert not report["passed"]
    assert {issue["code"] for issue in report["issues"]} >= {
        "rights_unconfirmed", "consent_unconfirmed",
    }


def test_policy_path_is_inferred_from_edit_directory_parent(tmp_path):
    policy = _write(tmp_path)
    edit_dir = tmp_path / "edit"
    assert data_policy.resolve_data_policy_path(None, edit_dir) == policy
    assert data_policy.resolve_data_policy_path(policy, edit_dir) == policy


def test_require_policy_raises_before_hosted_processing(tmp_path):
    policy = _write(tmp_path, external_processing="local_only")
    try:
        data_policy.require_data_policy(policy, engine="scribe")
    except data_policy.DataPolicyError as exc:
        assert "uploads audio" in str(exc)
    else:
        raise AssertionError("local_only policy did not block hosted processing")
