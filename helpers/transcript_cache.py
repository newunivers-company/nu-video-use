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

try:
    from asr_contract import canonical_language_code
except ImportError:
    from helpers.asr_contract import canonical_language_code

CACHE_SCHEMA_VERSION = 2
FINGERPRINT_SAMPLE_BYTES = 128 * 1024


@dataclass(frozen=True)
class CacheStatus:
    state: str  # missing | valid | legacy | source_changed | config_changed | invalid
    reason: str

    @property
    def reusable(self) -> bool:
        return self.state in {"valid", "legacy"}


def atomic_write_text(path: Path, text: str) -> None:
    """Write text completely, fsync it, then atomically replace the destination."""
    path.parent.mkdir(parents=True, exist_ok=True)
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


def atomic_write_json(path: Path, payload: Any, *, indent: int | None = 2) -> None:
    """Serialize JSON and atomically replace the destination."""
    atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=indent))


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


def fingerprints_match(left: Any, right: Any) -> bool:
    """Compare content identity while allowing mtime changes after a project copy."""
    if not isinstance(left, dict) or not isinstance(right, dict):
        return False
    return (
        left.get("size") == right.get("size")
        and left.get("sample_sha256") == right.get("sample_sha256")
    )


def portable_path(path: Path, base_dir: Path) -> str:
    """Return a path relative to a project directory whenever possible."""
    resolved = path.expanduser().resolve()
    base = base_dir.expanduser().resolve()
    try:
        return os.path.relpath(resolved, base)
    except ValueError:
        # Windows paths on different drives cannot be made relative.
        return str(resolved)


def resolve_portable_path(value: str, base_dir: Path) -> Path:
    """Resolve new relative and legacy absolute manifest paths."""
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def read_sources_manifest(edit_dir: Path) -> dict[str, dict[str, Any]]:
    """Read a sources manifest, returning only well-formed source entries."""
    manifest = edit_dir / "sources.json"
    try:
        payload = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    sources = payload.get("sources") if isinstance(payload, dict) else None
    if not isinstance(sources, dict):
        return {}
    return {
        source_id: entry
        for source_id, entry in sources.items()
        if isinstance(source_id, str) and isinstance(entry, dict)
        and isinstance(entry.get("path"), str)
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
        "language": canonical_language_code(language),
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
    *,
    base_dir: Path | None = None,
) -> dict:
    payload["_video_use"] = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "source_id": source_id,
        "source_path": (
            portable_path(source, base_dir) if base_dir is not None else str(source.resolve())
        ),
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
    if not fingerprints_match(metadata.get("source_fingerprint"), current):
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
        previous_sources = read_sources_manifest(edit_dir)
        by_path = {
            str(resolve_portable_path(entry["path"], edit_dir)): source_id
            for source_id, entry in previous_sources.items()
        }
        for source in sources:
            source_id = by_path.get(str(source.resolve()))
            if source_id:
                result[source] = source_id
                used.add(source_id)
        # IDs belonging to sources outside this batch are reserved as well.  A
        # second batch must merge into the inventory, not steal and overwrite
        # an ID from the first batch.
        used.update(previous_sources)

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


def write_sources_manifest(
    edit_dir: Path,
    mapping: dict[Path, str],
    *,
    merge: bool = True,
    prune: bool = False,
    metadata: dict[Path, dict[str, Any]] | None = None,
) -> Path:
    """Merge sources into the canonical, portable project inventory.

    Earlier versions replaced ``sources.json`` on every batch and stored
    absolute paths.  That lost sources when local and downloaded media were
    transcribed separately and broke when a project directory moved.
    """
    path = edit_dir / "sources.json"
    edit_dir = edit_dir.resolve()
    previous = read_sources_manifest(edit_dir) if merge else {}
    merged = {source_id: dict(entry) for source_id, entry in previous.items()}
    if prune:
        keep = set(mapping.values())
        merged = {source_id: entry for source_id, entry in merged.items() if source_id in keep}

    # Remove an older ID for the exact same path if a caller intentionally
    # supplies a replacement ID.
    incoming_paths = {str(source.resolve()): source_id for source, source_id in mapping.items()}
    for old_id, entry in list(merged.items()):
        old_path = str(resolve_portable_path(entry["path"], edit_dir))
        replacement = incoming_paths.get(old_path)
        if replacement is not None and replacement != old_id:
            del merged[old_id]

    for source, source_id in mapping.items():
        prior = dict(merged.get(source_id, {}))
        prior.update({
            "path": portable_path(source, edit_dir),
            "fingerprint": source_fingerprint(source),
        })
        if metadata and source in metadata:
            prior.update(metadata[source])
        merged[source_id] = prior

    payload = {
        "version": 2,
        "path_base": "edit_dir",
        "sources": dict(sorted(merged.items())),
    }
    atomic_write_json(path, payload)
    return path


def source_id_from_manifest(video: Path, edit_dir: Path) -> str | None:
    target = video.resolve()
    for source_id, entry in read_sources_manifest(edit_dir).items():
        try:
            if resolve_portable_path(entry["path"], edit_dir) == target:
                return source_id
        except (KeyError, TypeError, OSError, ValueError):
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
