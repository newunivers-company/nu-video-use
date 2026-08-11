"""Shared, non-executing dotenv lookup for checkout and wheel installs."""

from __future__ import annotations

import os
from pathlib import Path


def _dotenv_value(path: Path, name: str) -> str | None:
    try:
        lines = path.expanduser().read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, value = line.split("=", 1)
        if key.strip() == name:
            value = value.strip().strip('"').strip("'")
            return value or None
    return None


def env_file_candidates(repo_root: Path | None = None) -> list[Path]:
    candidates: list[Path] = []
    override = os.environ.get("VIDEO_USE_ENV_FILE", "").strip()
    if override:
        candidates.append(Path(override))
    if repo_root is not None:
        candidates.append(repo_root / ".env")
    candidates.append(Path.home() / ".config" / "video-use" / ".env")
    candidates.append(Path.cwd() / ".env")

    unique: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate.expanduser().absolute())
        if key not in seen:
            seen.add(key)
            unique.append(candidate)
    return unique


def load_env_value(name: str, *, repo_root: Path | None = None) -> str | None:
    exported = os.environ.get(name, "").strip()
    if exported:
        return exported
    for candidate in env_file_candidates(repo_root):
        value = _dotenv_value(candidate, name)
        if value:
            return value
    return None
