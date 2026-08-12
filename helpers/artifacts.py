"""Concurrency and atomic-publication primitives for project artifacts."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator


class ProjectBusyError(RuntimeError):
    """Another process owns an incompatible project operation."""


def _lock_file(handle) -> None:
    if os.name == "nt":
        import msvcrt

        handle.seek(0)
        handle.write("0")
        handle.flush()
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise ProjectBusyError("project operation is already running") from exc
    else:
        import fcntl

        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ProjectBusyError("project operation is already running") from exc


def _unlock_file(handle) -> None:
    if os.name == "nt":
        import msvcrt

        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
    else:
        import fcntl

        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


@contextmanager
def exclusive_lock(edit_dir: Path, operation: str) -> Iterator[Path]:
    """Fail fast when any mutating operation already owns this project."""
    edit_dir = edit_dir.resolve()
    edit_dir.mkdir(parents=True, exist_ok=True)
    lock_path = edit_dir / ".video-use.lock"
    with lock_path.open("a+", encoding="utf-8") as handle:
        _lock_file(handle)
        try:
            handle.seek(0)
            handle.truncate()
            handle.write(json.dumps({
                "pid": os.getpid(),
                "operation": operation,
                "started_at": datetime.now(timezone.utc).isoformat(),
            }))
            handle.flush()
            os.fsync(handle.fileno())
            yield lock_path
        finally:
            _unlock_file(handle)
    # Keep the inode in place. Unlinking after unlock creates a race where a
    # second process holds the old inode while a third process locks a newly
    # created path with the same name.


@contextmanager
def staging_directory(parent: Path, *, prefix: str) -> Iterator[Path]:
    """Create a same-filesystem workspace and remove it on every exit path."""
    parent.mkdir(parents=True, exist_ok=True)
    path = Path(tempfile.mkdtemp(prefix=prefix, dir=parent))
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def publish_file(staged: Path, destination: Path) -> None:
    """Durably replace destination only after staged is a complete regular file."""
    if not staged.is_file():
        raise FileNotFoundError(f"staged artifact does not exist: {staged}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with staged.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(staged, destination)
    if os.name != "nt":
        directory_fd = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
