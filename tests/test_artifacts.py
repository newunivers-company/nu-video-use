from __future__ import annotations

import pytest

from helpers.artifacts import ProjectBusyError, exclusive_lock, publish_file, staging_directory


def test_exclusive_lock_rejects_a_concurrent_operation(tmp_path):
    with exclusive_lock(tmp_path, "render"):
        with pytest.raises(ProjectBusyError):
            with exclusive_lock(tmp_path, "project"):
                pass


def test_publish_file_replaces_only_with_a_complete_stage(tmp_path):
    destination = tmp_path / "final.mp4"
    destination.write_bytes(b"last-good")
    with pytest.raises(FileNotFoundError):
        publish_file(tmp_path / "missing.mp4", destination)
    assert destination.read_bytes() == b"last-good"

    staged = tmp_path / "staged.mp4"
    staged.write_bytes(b"new-good")
    publish_file(staged, destination)
    assert destination.read_bytes() == b"new-good"
    assert not staged.exists()


def test_staging_directory_is_removed_on_failure(tmp_path):
    created = None
    with pytest.raises(RuntimeError):
        with staging_directory(tmp_path, prefix=".stage-") as created:
            (created / "partial.mp4").write_bytes(b"partial")
            raise RuntimeError("render failed")
    assert created is not None and not created.exists()
