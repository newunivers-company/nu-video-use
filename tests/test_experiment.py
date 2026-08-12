from __future__ import annotations

import json
import sys
from pathlib import Path

import archive_experiment
import experiment
import pytest
import video_use


def test_run_archives_success_logs_and_manifest(tmp_path):
    source = tmp_path / "run"
    result, exit_code = experiment.run_experiment(
        source,
        [sys.executable, "-c", "print('measured output')"],
        experiment_id="successful-run",
        cwd=tmp_path,
        nas_root=tmp_path / "nas",
        mount_root=None,
        pending_root=tmp_path / "pending",
    )

    assert exit_code == 0
    assert result["run"]["status"] == "passed"
    assert result["archive"]["archived"] is True
    assert (source / "logs/command.stdout.log").read_text().strip() == "measured output"
    manifest = json.loads((source / experiment.RUN_MANIFEST).read_text())
    assert manifest["exit_code"] == 0
    snapshot = Path(result["archive"]["receipt"]["snapshot"])
    assert (snapshot / "payload/experiment-run.json").is_file()
    assert (snapshot / "payload/logs/command.stdout.log").is_file()


def test_failed_command_is_archived_and_preserves_exit_code(tmp_path):
    source = tmp_path / "failed"
    result, exit_code = experiment.run_experiment(
        source,
        [sys.executable, "-c", "import sys; print('failure evidence'); sys.exit(7)"],
        experiment_id="failed-run",
        cwd=tmp_path,
        nas_root=tmp_path / "nas",
        mount_root=None,
        pending_root=tmp_path / "pending",
    )

    assert exit_code == 7
    assert result["run"]["status"] == "failed"
    assert result["archive"]["archived"] is True
    assert Path(result["archive"]["receipt"]["snapshot"]).is_dir()


def test_nas_failure_creates_verified_pending_copy_then_retries(tmp_path):
    source = tmp_path / "run"
    source.mkdir()
    (source / "result.json").write_text('{"passed": true}\n', encoding="utf-8")
    pending_root = tmp_path / "pending"
    unavailable_mount = tmp_path / "not-mounted"

    queued = experiment.finalize_experiment(
        source,
        experiment_id="queued-run",
        nas_root=unavailable_mount / "nas",
        mount_root=unavailable_mount,
        pending_root=pending_root,
    )

    assert queued["status"] == "queued"
    pending = queued["pending"]
    assert Path(pending["pending_payload"]).is_dir()
    assert Path(pending["queue_record"]).is_file()
    (tmp_path / "empty-nas").mkdir()
    audit, passed = experiment.audit_archives(
        tmp_path / "empty-nas",
        mount_root=None,
        pending_root=pending_root,
    )
    assert passed is False
    assert audit["pending_count"] == 1

    retry, passed = experiment.retry_pending(
        pending_root=pending_root,
        nas_root=tmp_path / "restored-nas",
        mount_root=None,
    )

    assert passed is True
    assert retry["results"][0]["status"] == "completed"
    assert retry["results"][0]["receipt"]["verified"] is True


def test_audit_and_restore_round_trip(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "nested").mkdir()
    (source / "nested/result.bin").write_bytes(b"verified experiment result")
    nas_root = tmp_path / "nas"
    finalized = experiment.finalize_experiment(
        source,
        experiment_id="restore-run",
        nas_root=nas_root,
        mount_root=None,
        pending_root=tmp_path / "pending",
    )
    snapshot = Path(finalized["receipt"]["snapshot"])

    audit, passed = experiment.audit_archives(
        nas_root,
        mount_root=None,
        pending_root=tmp_path / "pending",
        verify_payloads=True,
    )
    assert passed is True
    assert audit["experiment_count"] == 1
    assert audit["experiments"][0]["payload_verified"] is True

    destination = tmp_path / "restored"
    receipt = experiment.restore_experiment(snapshot, destination)
    assert receipt["verified"] is True
    assert (destination / "nested/result.bin").read_bytes() == b"verified experiment result"
    assert (destination / ".nas-archive/restore-receipt.json").is_file()

    with pytest.raises(experiment.ExperimentError, match="already exists"):
        experiment.restore_experiment(snapshot, destination)


def test_audit_rejects_interrupted_staging_even_without_latest(tmp_path):
    nas_root = tmp_path / "nas"
    staging = nas_root / "interrupted/snapshots/.staging-injected"
    staging.mkdir(parents=True)
    (staging / "partial.bin").write_bytes(b"partial")

    report, passed = experiment.audit_archives(
        nas_root,
        mount_root=None,
        pending_root=tmp_path / "pending",
        verify_payloads=True,
    )

    assert passed is False
    assert {issue["code"] for issue in report["issues"]} == {
        "stale_staging",
        "missing_latest",
    }


def test_audit_verifies_every_historical_snapshot(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    nas_root = tmp_path / "nas"
    (source / "result.txt").write_text("first", encoding="utf-8")
    first = archive_experiment.archive_experiment(
        source, nas_root, experiment_id="history", mount_root=None
    )
    (source / "result.txt").write_text("second", encoding="utf-8")
    second = archive_experiment.archive_experiment(
        source, nas_root, experiment_id="history", mount_root=None
    )
    (Path(first["snapshot"]) / "payload/result.txt").write_text(
        "tampered", encoding="utf-8"
    )

    report, passed = experiment.audit_archives(
        nas_root,
        mount_root=None,
        pending_root=tmp_path / "pending",
        verify_payloads=True,
    )

    assert passed is False
    assert report["snapshot_count"] == 2
    assert report["verified_snapshot_count"] == 1
    assert any(issue["code"] == "invalid_snapshot" for issue in report["issues"])
    assert report["experiments"][0]["snapshot"] == second["snapshot"]


def test_audit_rejects_latest_pointer_outside_experiment_collection(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "result.txt").write_text("valid external payload", encoding="utf-8")
    external = archive_experiment.archive_experiment(
        source, tmp_path / "external", experiment_id="actual", mount_root=None
    )
    claimed = tmp_path / "nas/claimed"
    (claimed / "snapshots").mkdir(parents=True)
    (claimed / "latest.json").write_text(json.dumps(external), encoding="utf-8")

    report, passed = experiment.audit_archives(
        tmp_path / "nas",
        mount_root=None,
        pending_root=tmp_path / "pending",
        verify_payloads=True,
    )

    assert passed is False
    assert report["experiments"] == []
    assert any(issue["code"] == "invalid_archive" for issue in report["issues"])


def test_command_redaction_keeps_model_but_removes_secrets():
    assert experiment.redact_command(
        ["probe", "--model", "qwen3", "--api-key", "secret", "--token=value"]
    ) == [
        "probe",
        "--model",
        "qwen3",
        "--api-key",
        "***REDACTED***",
        "--token=***REDACTED***",
    ]


def test_experiment_commands_are_exposed_by_unified_cli():
    assert video_use.COMMANDS["experiment"] == "experiment.py"
    assert video_use.COMMANDS["archive-audit"] == "archive_audit.py"
    assert video_use.COMMANDS["restore-experiment"] == "restore_experiment.py"


def test_run_cli_accepts_options_after_experiment_dir_before_separator(
    monkeypatch, tmp_path
):
    seen = {}

    def fake_run(source_root, command, **kwargs):
        seen["source_root"] = source_root
        seen["command"] = command
        seen["experiment_id"] = kwargs["experiment_id"]
        seen["cwd"] = kwargs["cwd"]
        return {"run": {"status": "passed"}, "archive": {"archived": True}}, 0

    monkeypatch.setattr(experiment, "run_experiment", fake_run)
    source = tmp_path / "experiment"
    code = experiment.main([
        "run", str(source),
        "--experiment-id", "documented-order",
        "--cwd", str(tmp_path),
        "--no-mount-check",
        "--", sys.executable, "-c", "print('ok')",
    ])

    assert code == 0
    assert seen == {
        "source_root": source,
        "command": [sys.executable, "-c", "print('ok')"],
        "experiment_id": "documented-order",
        "cwd": tmp_path,
    }
