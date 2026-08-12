"""Build deterministic, provenance-friendly ASR regression audio variants.

The source speech is never synthesized or transcribed here.  This helper only
normalizes licensed human recordings, adds a measured acoustic bed, or joins
recordings with a declared silence.  Every command prints a JSON receipt with
input/output hashes so the exact benchmark media can be reproduced and audited.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_mono_pcm(path: Path) -> np.ndarray:
    process = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1",
            "-ar", str(SAMPLE_RATE), "-f", "s16le", "-",
        ],
        check=True,
        capture_output=True,
    )
    return np.frombuffer(process.stdout, dtype="<i2").astype(np.float64) / 32768.0


def write_mono_pcm(path: Path, samples: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(samples, -1.0, 1.0 - 1 / 32768.0)
    pcm = np.rint(clipped * 32768.0).astype("<i2")
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".wav", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with wave.open(str(temporary), "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(SAMPLE_RATE)
            output.writeframes(pcm.tobytes())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(samples)))) if samples.size else 0.0


def normalize(source: Path, output: Path) -> dict:
    samples = read_mono_pcm(source)
    write_mono_pcm(output, samples)
    return _receipt("normalize", [source], output, samples, {})


def mix_white_noise(
    source: Path,
    output: Path,
    *,
    snr_db: float = 12.0,
    seed: int = 20260812,
) -> dict:
    samples = read_mono_pcm(source)
    if not samples.size or _rms(samples) == 0:
        raise ValueError("source must contain non-silent audio")
    generator = np.random.default_rng(seed)
    noise = generator.standard_normal(samples.size)
    noise *= _rms(samples) / (10 ** (snr_db / 20.0) * _rms(noise))
    mixed = samples + noise
    peak = float(np.max(np.abs(mixed)))
    gain = min(1.0, 0.98 / peak) if peak else 1.0
    mixed *= gain
    write_mono_pcm(output, mixed)
    return _receipt(
        "white_noise_mix",
        [source],
        output,
        mixed,
        {"target_snr_db": snr_db, "seed": seed, "peak_guard_gain": round(gain, 8)},
    )


def mix_harmonic_music_bed(
    source: Path,
    output: Path,
    *,
    snr_db: float = 8.0,
) -> dict:
    samples = read_mono_pcm(source)
    if not samples.size or _rms(samples) == 0:
        raise ValueError("source must contain non-silent audio")
    time_axis = np.arange(samples.size, dtype=np.float64) / SAMPLE_RATE
    # A reproducible triad with slow amplitude movement.  It is intentionally
    # simple: the experiment isolates masking by a tonal bed, not music taste.
    bed = (
        np.sin(2 * math.pi * 261.6256 * time_axis)
        + 0.7 * np.sin(2 * math.pi * 329.6276 * time_axis + 0.4)
        + 0.5 * np.sin(2 * math.pi * 391.9954 * time_axis + 0.8)
    )
    bed *= 0.72 + 0.28 * np.sin(2 * math.pi * 0.42 * time_axis)
    bed *= _rms(samples) / (10 ** (snr_db / 20.0) * _rms(bed))
    mixed = samples + bed
    peak = float(np.max(np.abs(mixed)))
    gain = min(1.0, 0.98 / peak) if peak else 1.0
    mixed *= gain
    write_mono_pcm(output, mixed)
    return _receipt(
        "harmonic_music_bed",
        [source],
        output,
        mixed,
        {
            "target_snr_db": snr_db,
            "frequencies_hz": [261.6256, 329.6276, 391.9954],
            "peak_guard_gain": round(gain, 8),
        },
    )


def _fit_background(samples: np.ndarray, size: int, offset_samples: int) -> np.ndarray:
    if not samples.size or _rms(samples) == 0:
        raise ValueError("background must contain non-silent audio")
    if offset_samples < 0:
        raise ValueError("background offset must be non-negative")
    offset_samples %= samples.size
    repetitions = math.ceil((size + offset_samples) / samples.size)
    return np.tile(samples, repetitions)[offset_samples:offset_samples + size]


def mix_recorded_background(
    source: Path,
    background: Path,
    output: Path,
    *,
    snr_db: float,
    offset_s: float = 0.0,
    background_role: str = "recorded_background",
) -> dict:
    """Mix speech with a real recording at a measured full-clip SNR.

    The background loops when it is shorter than the speech.  A declared
    offset makes different variants reproducible without pretending that the
    same five-second excerpt is independent source material.
    """
    samples = read_mono_pcm(source)
    if not samples.size or _rms(samples) == 0:
        raise ValueError("source must contain non-silent audio")
    if offset_s < 0:
        raise ValueError("offset_s must be non-negative")
    recorded = read_mono_pcm(background)
    bed = _fit_background(recorded, samples.size, round(offset_s * SAMPLE_RATE))
    bed *= _rms(samples) / (10 ** (snr_db / 20.0) * _rms(bed))
    mixed = samples + bed
    peak = float(np.max(np.abs(mixed)))
    gain = min(1.0, 0.98 / peak) if peak else 1.0
    mixed *= gain
    write_mono_pcm(output, mixed)
    return _receipt(
        "recorded_background_mix",
        [source, background],
        output,
        mixed,
        {
            "target_snr_db": snr_db,
            "background_offset_s": offset_s,
            "background_role": background_role,
            "background_looped": recorded.size < samples.size,
            "peak_guard_gain": round(gain, 8),
        },
    )


def concatenate(sources: list[Path], output: Path, *, silence_s: float) -> dict:
    if len(sources) < 2:
        raise ValueError("concatenate requires at least two sources")
    if silence_s < 0:
        raise ValueError("silence_s must be non-negative")
    silence = np.zeros(round(silence_s * SAMPLE_RATE), dtype=np.float64)
    chunks: list[np.ndarray] = []
    for index, source in enumerate(sources):
        if index:
            chunks.append(silence)
        chunks.append(read_mono_pcm(source))
    samples = np.concatenate(chunks)
    write_mono_pcm(output, samples)
    return _receipt(
        "concatenate_with_silence",
        sources,
        output,
        samples,
        {"silence_s": silence_s},
    )


def overlap_speech(
    sources: list[Path],
    output: Path,
    *,
    overlap_s: float,
) -> dict:
    """Mix two human recordings with an exact simultaneous-speech overlap."""
    if len(sources) != 2:
        raise ValueError("overlap_speech requires exactly two sources")
    if overlap_s <= 0:
        raise ValueError("overlap_s must be positive")
    first, second = (read_mono_pcm(source) for source in sources)
    overlap_samples = round(overlap_s * SAMPLE_RATE)
    if not first.size or not second.size:
        raise ValueError("sources must contain audio")
    if overlap_samples >= min(first.size, second.size):
        raise ValueError("overlap_s must be shorter than both sources")
    second_start = first.size - overlap_samples
    mixed = np.zeros(max(first.size, second_start + second.size), dtype=np.float64)
    mixed[:first.size] += first
    mixed[second_start:second_start + second.size] += second
    peak = float(np.max(np.abs(mixed)))
    gain = min(1.0, 0.98 / peak) if peak else 1.0
    mixed *= gain
    write_mono_pcm(output, mixed)
    return _receipt(
        "overlap_speech",
        sources,
        output,
        mixed,
        {
            "overlap_s": overlap_s,
            "second_source_start_s": round(second_start / SAMPLE_RATE, 6),
            "peak_guard_gain": round(gain, 8),
        },
    )


def _receipt(
    operation: str,
    sources: list[Path],
    output: Path,
    samples: np.ndarray,
    parameters: dict,
) -> dict:
    return {
        "operation": operation,
        "sources": [
            {"path": str(source.resolve()), "sha256": sha256_file(source)}
            for source in sources
        ],
        "output": str(output.resolve()),
        "output_sha256": sha256_file(output),
        "sample_rate": SAMPLE_RATE,
        "channels": 1,
        "duration_s": round(samples.size / SAMPLE_RATE, 6),
        "parameters": parameters,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, help="Also write the transformation receipt")
    subparsers = parser.add_subparsers(dest="operation", required=True)

    normalize_parser = subparsers.add_parser("normalize")
    normalize_parser.add_argument("source", type=Path)
    normalize_parser.add_argument("output", type=Path)

    noise_parser = subparsers.add_parser("noise")
    noise_parser.add_argument("source", type=Path)
    noise_parser.add_argument("output", type=Path)
    noise_parser.add_argument("--snr-db", type=float, default=12.0)
    noise_parser.add_argument("--seed", type=int, default=20260812)

    music_parser = subparsers.add_parser("music")
    music_parser.add_argument("source", type=Path)
    music_parser.add_argument("output", type=Path)
    music_parser.add_argument("--snr-db", type=float, default=8.0)

    recorded_parser = subparsers.add_parser("recorded-background")
    recorded_parser.add_argument("source", type=Path)
    recorded_parser.add_argument("background", type=Path)
    recorded_parser.add_argument("output", type=Path)
    recorded_parser.add_argument("--snr-db", type=float, required=True)
    recorded_parser.add_argument("--offset-s", type=float, default=0.0)
    recorded_parser.add_argument("--background-role", default="recorded_background")

    concat_parser = subparsers.add_parser("concat")
    concat_parser.add_argument("output", type=Path)
    concat_parser.add_argument("sources", nargs="+", type=Path)
    concat_parser.add_argument("--silence-s", type=float, required=True)

    overlap_parser = subparsers.add_parser("overlap")
    overlap_parser.add_argument("output", type=Path)
    overlap_parser.add_argument("sources", nargs="+", type=Path)
    overlap_parser.add_argument("--overlap-s", type=float, required=True)

    args = parser.parse_args()
    if args.operation == "normalize":
        receipt = normalize(args.source, args.output)
    elif args.operation == "noise":
        receipt = mix_white_noise(
            args.source, args.output, snr_db=args.snr_db, seed=args.seed
        )
    elif args.operation == "music":
        receipt = mix_harmonic_music_bed(
            args.source, args.output, snr_db=args.snr_db
        )
    elif args.operation == "recorded-background":
        receipt = mix_recorded_background(
            args.source,
            args.background,
            args.output,
            snr_db=args.snr_db,
            offset_s=args.offset_s,
            background_role=args.background_role,
        )
    elif args.operation == "concat":
        receipt = concatenate(args.sources, args.output, silence_s=args.silence_s)
    else:
        receipt = overlap_speech(args.sources, args.output, overlap_s=args.overlap_s)
    rendered = json.dumps(receipt, ensure_ascii=False, indent=2)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
