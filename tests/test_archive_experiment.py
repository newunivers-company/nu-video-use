from __future__ import annotations

import json
from pathlib import Path

import archive_experiment
import pytest
import video_use


def _write_source(root: Path) -> None:
    (root / "reports").mkdir(parents=True)
    (root / "reports/result.json").write_text(
        json.dumps({"passed": True, "score": 0.97}), encoding="utf-8"
    )
    (root / "sample.bin").write_bytes(b"experiment-media\x00\x01")


def test_archive_is_verified_and_identical_content_is_deduplicated(tmp_path):
    source = tmp_path / "run"
    source.mkdir()
    _write_source(source)
    nas_root = tmp_path / "nas"

    first = archive_experiment.archive_experiment(
        source,
        nas_root,
        experiment_id="asr-live-20260812",
        mount_root=None,
    )
    second = archive_experiment.archive_experiment(
        source,
        nas_root,
        experiment_id="asr-live-20260812",
        mount_root=None,
    )

    assert first["status"] == "archived"
    assert second["status"] == "already_archived"
    assert first["snapshot"] == second["snapshot"]
    assert first["tree_sha256"] == second["tree_sha256"]
    assert len(list((nas_root / "asr-live-20260812/snapshots").iterdir())) == 1
    manifest = archive_experiment.verify_snapshot(Path(first["snapshot"]))
    assert manifest["file_count"] == 2
    assert manifest["total_bytes"] == first["total_bytes"]
    assert (source / ".nas-archive/latest.json").is_file()
    assert (nas_root / "asr-live-20260812/latest.json").is_file()


def test_changed_source_creates_new_snapshot_without_replacing_old_one(tmp_path):
    source = tmp_path / "run"
    source.mkdir()
    _write_source(source)
    nas_root = tmp_path / "nas"
    first = archive_experiment.archive_experiment(
        source, nas_root, experiment_id="vision-e2e", mount_root=None
    )

    (source / "reports/result.json").write_text('{"passed": false}\n', encoding="utf-8")
    second = archive_experiment.archive_experiment(
        source, nas_root, experiment_id="vision-e2e", mount_root=None
    )

    assert first["snapshot"] != second["snapshot"]
    assert Path(first["snapshot"]).is_dir()
    assert Path(second["snapshot"]).is_dir()
    assert archive_experiment.verify_snapshot(Path(first["snapshot"]))["tree_sha256"] == (
        first["tree_sha256"]
    )
    assert archive_experiment.verify_snapshot(Path(second["snapshot"]))["tree_sha256"] == (
        second["tree_sha256"]
    )


def test_verification_rejects_tampered_payload(tmp_path):
    source = tmp_path / "run"
    source.mkdir()
    _write_source(source)
    receipt = archive_experiment.archive_experiment(
        source, tmp_path / "nas", experiment_id="tamper-check", mount_root=None
    )
    snapshot = Path(receipt["snapshot"])
    (snapshot / "payload/sample.bin").write_bytes(b"tampered")

    with pytest.raises(archive_experiment.ArchiveError, match="mismatch"):
        archive_experiment.verify_snapshot(snapshot)


def test_archive_rejects_symlinks(tmp_path):
    source = tmp_path / "run"
    source.mkdir()
    (source / "actual.txt").write_text("result", encoding="utf-8")
    (source / "linked.txt").symlink_to(source / "actual.txt")

    with pytest.raises(archive_experiment.ArchiveError, match="symlink"):
        archive_experiment.archive_experiment(
            source, tmp_path / "nas", experiment_id="unsafe", mount_root=None
        )


def test_archive_requires_the_configured_mount(tmp_path):
    source = tmp_path / "run"
    source.mkdir()
    (source / "result.txt").write_text("result", encoding="utf-8")

    with pytest.raises(archive_experiment.ArchiveError, match="not mounted"):
        archive_experiment.archive_experiment(
            source,
            tmp_path / "mount/nas",
            experiment_id="mount-check",
            mount_root=tmp_path / "mount",
        )


def test_copy_failure_removes_private_staging_directory(monkeypatch, tmp_path):
    source = tmp_path / "run"
    source.mkdir()
    _write_source(source)
    nas_root = tmp_path / "nas"

    def fail_copy(*_args, **_kwargs):
        raise OSError("injected copy interruption")

    monkeypatch.setattr(archive_experiment.shutil, "copy2", fail_copy)

    with pytest.raises(archive_experiment.ArchiveError, match="copy interruption"):
        archive_experiment.archive_experiment(
            source, nas_root, experiment_id="interrupted-copy", mount_root=None
        )

    snapshots = nas_root / "interrupted-copy/snapshots"
    assert snapshots.is_dir()
    assert list(snapshots.iterdir()) == []
    assert not (nas_root / "interrupted-copy/latest.json").exists()


def test_archive_command_is_exposed_by_unified_cli():
    assert video_use.COMMANDS["archive-experiment"] == "archive_experiment.py"


def test_verify_mode_prints_machine_readable_result(tmp_path, capsys):
    source = tmp_path / "run"
    source.mkdir()
    (source / "result.txt").write_text("ok", encoding="utf-8")
    receipt = archive_experiment.archive_experiment(
        source, tmp_path / "nas", experiment_id="verify-cli", mount_root=None
    )

    assert archive_experiment.main(["--verify", receipt["snapshot"]]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["status"] == "verified"
    assert output["tree_sha256"] == receipt["tree_sha256"]
