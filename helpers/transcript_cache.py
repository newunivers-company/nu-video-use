"""Source-aware, atomic transcript cache helpers.

Transcript JSON is expensive to recreate and is also the edit's timing source of
truth.  A filename-exists check is therefore insufficient: it cannot tell that
the source changed, that another ASR engine produced the file, or that a write
was interrupted.  Every new transcript carries a small `_video_use` block with
the source fingerprint and transcription configuration.

Legacy transcripts without metadata are intentionally reused.  Re-transcribing
one may spend hosted credits, so callers require an explicit ``--refresh`` to
replace a legacy cache entry.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any


CACHE_SCHEMA_VERSION = 1
FINGERPRINT_SAMPLE_BYTES = 128 * 1024


@dataclass(frozen=True)
class CacheStatus:
    state: str  # missing | valid | legacy | source_changed | config_changed | invalid
    reason: str

    @property
    def reusable(self) -> bool:
        return self.state in {"valid", "legacy"}


def atomic_write_json(path: Path, payload: Any, *, indent: int | None = 2) -> None:
    """Write JSON completely, fsync it, then atomically replace the destination."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=indent)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def source_fingerprint(path: Path) -> dict[str, Any]:
    """Cheaply fingerprint a large media file without hashing every byte.

    Size + nanosecond mtime catches normal replacements.  Hashing both ends also
    catches copied files whose metadata was preserved and costs a fixed 256 KiB
    of I/O even for multi-gigabyte footage.
    """
    resolved = path.resolve()
    stat = resolved.stat()
    digest = hashlib.sha256()
    digest.update(str(stat.st_size).encode("ascii"))
    with resolved.open("rb") as handle:
        digest.update(handle.read(FINGERPRINT_SAMPLE_BYTES))
        if stat.st_size > FINGERPRINT_SAMPLE_BYTES:
            handle.seek(max(0, stat.st_size - FINGERPRINT_SAMPLE_BYTES))
            digest.update(handle.read(FINGERPRINT_SAMPLE_BYTES))
    return {
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "sample_sha256": digest.hexdigest(),
    }


def transcription_config(
    engine: str,
    *,
    model: str | None = None,
    language: str | None = None,
    num_speakers: int | None = None,
    separate: bool = False,
    **extra: Any,
) -> dict[str, Any]:
    config: dict[str, Any] = {
        "engine": engine,
        "model": model,
        "language": language,
        "num_speakers": num_speakers,
        "separate": bool(separate),
    }
    config.update(extra)
    return config


def attach_cache_metadata(
    payload: dict,
    source: Path,
    source_id: str,
    config: dict[str, Any],
) -> dict:
    payload["_video_use"] = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "source_id": source_id,
        "source_path": str(source.resolve()),
        "source_fingerprint": source_fingerprint(source),
        "transcription": config,
    }
    return payload


def read_transcript(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("transcript root must be an object")
    return payload


def cache_status(path: Path, source: Path, config: dict[str, Any]) -> CacheStatus:
    if not path.exists():
        return CacheStatus("missing", "no transcript exists")
    try:
        payload = read_transcript(path)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        return CacheStatus("invalid", f"cached JSON is unreadable: {exc}")

    metadata = payload.get("_video_use")
    if not isinstance(metadata, dict):
        return CacheStatus("legacy", "legacy transcript has no source metadata")

    try:
        current = source_fingerprint(source)
    except OSError as exc:
        return CacheStatus("invalid", f"source cannot be fingerprinted: {exc}")
    if metadata.get("source_fingerprint") != current:
        return CacheStatus("source_changed", "source fingerprint changed")
    if metadata.get("transcription") != config:
        return CacheStatus("config_changed", "ASR configuration changed")
    return CacheStatus("valid", "source and ASR configuration match")


def _safe_suffix(path: Path) -> str:
    value = re.sub(r"[^0-9A-Za-z]+", "_", path.suffix.lower().lstrip("."))
    return value or "media"


def assign_source_ids(sources: list[Path], edit_dir: Path | None = None) -> dict[Path, str]:
    """Assign readable IDs while disambiguating files that share a stem.

    Existing IDs in ``sources.json`` win, so adding ``take.mov`` later does not
    rename an already-cached ``take.mp4`` transcript from ``take`` to
    ``take_mp4`` and accidentally trigger a paid re-transcription.
    """
    grouped: dict[str, list[Path]] = {}
    for source in sources:
        grouped.setdefault(source.stem.casefold(), []).append(source)

    result: dict[Path, str] = {}
    used: set[str] = set()
    if edit_dir is not None:
        manifest = edit_dir / "sources.json"
        try:
            previous = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            previous = {}
        previous_sources = previous.get("sources") or {}
        if not isinstance(previous_sources, dict):
            previous_sources = {}
        by_path = {
            str(Path(entry["path"]).resolve()): source_id
            for source_id, entry in previous_sources.items()
            if isinstance(entry, dict) and isinstance(entry.get("path"), str)
        }
        for source in sources:
            source_id = by_path.get(str(source.resolve()))
            if source_id and source_id not in used:
                result[source] = source_id
                used.add(source_id)

    for source in sources:
        if source in result:
            continue
        candidates = grouped[source.stem.casefold()]
        source_id = source.stem
        if len(candidates) > 1 or source_id in used:
            source_id = f"{source.stem}_{_safe_suffix(source)}"
        if source_id in used:
            digest = hashlib.sha256(str(source.resolve()).encode("utf-8")).hexdigest()[:8]
            source_id = f"{source_id}_{digest}"
        used.add(source_id)
        result[source] = source_id
    return result


def write_sources_manifest(edit_dir: Path, mapping: dict[Path, str]) -> Path:
    path = edit_dir / "sources.json"
    payload = {
        "version": 1,
        "sources": {
            source_id: {
                "path": str(source.resolve()),
                "fingerprint": source_fingerprint(source),
            }
            for source, source_id in mapping.items()
        },
    }
    atomic_write_json(path, payload)
    return path


def source_id_from_manifest(video: Path, edit_dir: Path) -> str | None:
    manifest = edit_dir / "sources.json"
    if not manifest.exists():
        return None
    try:
        payload = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    target = video.resolve()
    sources = payload.get("sources") or {}
    if not isinstance(sources, dict):
        return None
    for source_id, entry in sources.items():
        try:
            if Path(entry["path"]).resolve() == target:
                return source_id
        except (KeyError, TypeError, OSError):
            continue
    return None


def needs_diarization(path: Path, num_speakers: int | None) -> bool:
    try:
        metadata = read_transcript(path).get("_diarization")
    except (OSError, json.JSONDecodeError, ValueError):
        return True
    if not isinstance(metadata, dict):
        return True
    if num_speakers is None:
        return False
    requested = metadata.get("requested_num_speakers")
    actual = metadata.get("n_speakers")
    return requested != num_speakers and actual != num_speakers


def needs_event_detection(path: Path, threshold: float = 0.30) -> bool:
    try:
        metadata = read_transcript(path).get("_events")
    except (OSError, json.JSONDecodeError, ValueError):
        return True
    if not isinstance(metadata, dict):
        return True
    try:
        return abs(float(metadata.get("threshold")) - threshold) > 1e-9
    except (TypeError, ValueError):
        return True
