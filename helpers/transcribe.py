"""Transcribe a video with ElevenLabs Scribe.

Extracts mono 16kHz audio via ffmpeg, uploads to Scribe with verbatim +
diarize + audio events + word-level timestamps, writes the full response
to <edit_dir>/transcripts/<video_stem>.json.

Cached: if the output file already exists, the upload is skipped.

Usage:
    python helpers/transcribe.py <video_path>
    python helpers/transcribe.py <video_path> --edit-dir /custom/edit
    python helpers/transcribe.py <video_path> --language en
    python helpers/transcribe.py <video_path> --num-speakers 2
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import tempfile
import time
import wave
from datetime import datetime, timezone
from pathlib import Path

import requests

try:
    from asr_contract import (
        canonical_language_code,
        normalize_transcript_language,
        normalize_zero_width_punctuation,
        validate_word_timestamps,
    )
except ImportError:
    from helpers.asr_contract import (
        canonical_language_code,
        normalize_transcript_language,
        normalize_zero_width_punctuation,
        validate_word_timestamps,
    )

try:
    from data_policy import DataPolicyError, require_data_policy, resolve_data_policy_path
except ImportError:
    from helpers.data_policy import (
        DataPolicyError,
        require_data_policy,
        resolve_data_policy_path,
    )

try:
    from credentials import load_env_value
except ImportError:
    from helpers.credentials import load_env_value

try:
    from transcript_cache import (
        atomic_write_json,
        attach_cache_metadata,
        cache_status,
        transcription_config,
    )
except ImportError:
    from helpers.transcript_cache import (
        atomic_write_json,
        attach_cache_metadata,
        cache_status,
        transcription_config,
    )


SCRIBE_URL = "https://api.elevenlabs.io/v1/speech-to-text"
SCRIBE_RETRY_STATUSES = {408, 409, 429, 500, 502, 503, 504}
SCRIBE_MAX_ATTEMPTS = 5


def wav_duration(path: Path) -> float | None:
    try:
        with wave.open(str(path), "rb") as handle:
            rate = handle.getframerate()
            return handle.getnframes() / rate if rate else None
    except (OSError, EOFError, wave.Error):
        return None


def response_request_id(headers: object) -> str | None:
    if not hasattr(headers, "get"):
        return None
    for name in ("request-id", "x-request-id", "xi-request-id"):
        value = headers.get(name)  # type: ignore[union-attr]
        if value:
            return str(value)
    return None


def response_trace_id(headers: object) -> str | None:
    if not hasattr(headers, "get"):
        return None
    value = headers.get("x-trace-id")  # type: ignore[union-attr]
    return str(value) if value else None


def load_api_key() -> str:
    value = load_env_value(
        "ELEVENLABS_API_KEY", repo_root=Path(__file__).resolve().parent.parent)
    if not value:
        sys.exit(
            "ELEVENLABS_API_KEY not found in the environment, VIDEO_USE_ENV_FILE, "
            "the checkout .env, or ~/.config/video-use/.env"
        )
    return value


def extract_audio(video_path: Path, dest: Path) -> None:
    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
        str(dest),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def call_scribe(
    audio_path: Path,
    api_key: str,
    language: str | None = None,
    num_speakers: int | None = None,
    max_attempts: int = SCRIBE_MAX_ATTEMPTS,
) -> dict:
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")
    data: dict[str, str] = {
        "model_id": "scribe_v1",
        "diarize": "true",
        "tag_audio_events": "true",
        "timestamps_granularity": "word",
    }
    if language:
        data["language_code"] = language
    if num_speakers:
        data["num_speakers"] = str(num_speakers)

    requested_at = datetime.now(timezone.utc).isoformat()
    wall_started = time.perf_counter()
    request_s = 0.0
    retry_wait_s = 0.0
    retry_statuses: list[int] = []
    resp = None
    for attempt in range(1, max_attempts + 1):
        started = time.perf_counter()
        with open(audio_path, "rb") as f:
            resp = requests.post(
                SCRIBE_URL,
                headers={"xi-api-key": api_key},
                files={"file": (audio_path.name, f, "audio/wav")},
                data=data,
                timeout=1800,
            )
        request_s += time.perf_counter() - started
        if resp.status_code == 200:
            break
        if resp.status_code not in SCRIBE_RETRY_STATUSES or attempt == max_attempts:
            request_id = response_request_id(getattr(resp, "headers", {}))
            suffix = f" request_id={request_id}" if request_id else ""
            raise RuntimeError(
                f"Scribe returned {resp.status_code} after {attempt} attempt(s){suffix}: "
                f"{resp.text[:500]}"
            )
        retry_statuses.append(resp.status_code)
        retry_after = getattr(resp, "headers", {}).get("Retry-After")
        try:
            provider_wait = max(0.0, float(retry_after))
        except (TypeError, ValueError):
            provider_wait = 0.0
        fingerprint = hashlib.sha256(
            f"{audio_path.name}:{attempt}".encode()
        ).digest()
        jitter = int.from_bytes(fingerprint[:2], "big") / 65535 * 0.75
        delay = max(provider_wait, min(30.0, 2 ** (attempt - 1)) + jitter)
        time.sleep(delay)
        retry_wait_s += delay

    assert resp is not None

    payload = resp.json()
    if not isinstance(payload, dict):
        raise RuntimeError("Scribe returned a non-object JSON response")

    raw_language = payload.get("language_code")
    normalize_transcript_language(payload)
    normalize_zero_width_punctuation(payload)
    validate_word_timestamps(payload, "elevenlabs-scribe-v1")
    engine = payload.setdefault("_engine", {})
    if not isinstance(engine, dict):
        engine = {}
        payload["_engine"] = engine
    response_content = getattr(resp, "content", b"")
    duration = wav_duration(audio_path)
    engine.update({
        "name": "elevenlabs-scribe-v1",
        "provider": "elevenlabs",
        "model": "scribe_v1",
        "requested_language": canonical_language_code(language),
        "provider_language_code": raw_language,
        "request_id": response_request_id(getattr(resp, "headers", {})),
        "trace_id": response_trace_id(getattr(resp, "headers", {})),
        "requested_at": requested_at,
        "request_s": round(request_s, 3),
        "request_wall_s": round(time.perf_counter() - wall_started, 3),
        "request_attempts": 1 + len(retry_statuses),
        "retry_count": len(retry_statuses),
        "retry_wait_s": round(retry_wait_s, 3),
        "retry_statuses": retry_statuses,
        "http_status": resp.status_code,
        "submitted_audio_s": round(duration, 3) if duration is not None else None,
        "submitted_audio_bytes": audio_path.stat().st_size,
        "response_bytes": len(response_content),
        "billing": {
            "actual_cost": None,
            "currency": None,
            "status": "not_returned_by_provider",
            "basis": "submitted_audio_duration",
            "billable_audio_s": round(duration, 3) if duration is not None else None,
        },
    })
    return payload


def transcribe_one(
    video: Path,
    edit_dir: Path,
    api_key: str,
    language: str | None = None,
    num_speakers: int | None = None,
    verbose: bool = True,
    source_id: str | None = None,
    refresh: bool = False,
) -> Path:
    """Transcribe a single video. Returns path to transcript JSON.

    Cached: returns existing path immediately if the transcript already exists.
    """
    transcripts_dir = edit_dir / "transcripts"
    transcripts_dir.mkdir(parents=True, exist_ok=True)
    source_id = source_id or video.stem
    out_path = transcripts_dir / f"{source_id}.json"
    config = transcription_config(
        "scribe", model="scribe_v1", language=language, num_speakers=num_speakers)

    status = cache_status(out_path, video, config)
    if not refresh and status.reusable:
        if verbose:
            print(f"cached: {out_path.name} ({status.state})")
        return out_path
    if verbose and status.state != "missing":
        action = "refresh requested" if refresh else status.reason
        print(f"  invalidating {out_path.name}: {action}")

    if verbose:
        print(f"  extracting audio from {video.name}", flush=True)

    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        audio = Path(tmp) / f"{video.stem}.wav"
        extract_started = time.perf_counter()
        extract_audio(video, audio)
        extract_s = time.perf_counter() - extract_started
        size_mb = audio.stat().st_size / (1024 * 1024)
        if verbose:
            print(f"  uploading {video.stem}.wav ({size_mb:.1f} MB)", flush=True)
        payload = call_scribe(audio, api_key, language, num_speakers)

    engine = payload.setdefault("_engine", {})
    if isinstance(engine, dict):
        engine["extract_s"] = round(extract_s, 3)
        engine["pipeline_wall_s"] = round(time.time() - t0, 3)

    attach_cache_metadata(payload, video, source_id, config, base_dir=edit_dir)
    atomic_write_json(out_path, payload)
    dt = time.time() - t0

    if verbose:
        kb = out_path.stat().st_size / 1024
        print(f"  saved: {out_path.name} ({kb:.1f} KB) in {dt:.1f}s")
        if isinstance(payload, dict) and "words" in payload:
            print(f"    words: {len(payload['words'])}")

    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Transcribe a video with ElevenLabs Scribe")
    ap.add_argument("video", type=Path, help="Path to video file")
    ap.add_argument(
        "--edit-dir",
        type=Path,
        default=None,
        help="Edit output directory (default: <video_parent>/edit)",
    )
    ap.add_argument(
        "--policy",
        type=Path,
        default=None,
        help="dataset-policy.json; inferred from the project root when present",
    )
    ap.add_argument(
        "--allow-unmanaged-egress",
        action="store_true",
        help="Exception: allow hosted ASR without a policy; requires --egress-reason",
    )
    ap.add_argument("--egress-reason", default=None)
    ap.add_argument(
        "--language",
        type=str,
        default=None,
        help="Optional ISO language code (e.g., 'en'). Omit to auto-detect.",
    )
    ap.add_argument(
        "--num-speakers",
        type=int,
        default=None,
        help="Optional number of speakers when known. Improves diarization accuracy.",
    )
    ap.add_argument(
        "--refresh",
        action="store_true",
        help="Replace a cached transcript even when its source metadata matches.",
    )
    args = ap.parse_args()

    video = args.video.resolve()
    if not video.exists():
        sys.exit(f"video not found: {video}")

    edit_dir = (args.edit_dir or (video.parent / "edit")).resolve()
    policy_path = resolve_data_policy_path(args.policy, edit_dir)
    try:
        require_data_policy(
            policy_path,
            engine="scribe",
            allow_unmanaged_egress=args.allow_unmanaged_egress,
            unmanaged_reason=args.egress_reason,
        )
    except DataPolicyError as exc:
        sys.exit(f"data policy failed: {exc}")
    api_key = load_api_key()

    transcribe_one(
        video=video,
        edit_dir=edit_dir,
        api_key=api_key,
        language=args.language,
        num_speakers=args.num_speakers,
        refresh=args.refresh,
    )


if __name__ == "__main__":
    main()
