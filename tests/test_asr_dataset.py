import wave
from pathlib import Path

import asr_dataset
import numpy as np


def write_tone(path: Path, *, frequency: float, duration: float = 0.25) -> None:
    time_axis = np.arange(round(duration * asr_dataset.SAMPLE_RATE)) / asr_dataset.SAMPLE_RATE
    samples = 0.2 * np.sin(2 * np.pi * frequency * time_axis)
    asr_dataset.write_mono_pcm(path, samples)


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as handle:
        return handle.getnframes() / handle.getframerate()


def test_noise_mix_is_deterministic_and_hash_receipted(tmp_path):
    source = tmp_path / "source.wav"
    first = tmp_path / "first.wav"
    second = tmp_path / "second.wav"
    write_tone(source, frequency=330)

    receipt = asr_dataset.mix_white_noise(source, first, snr_db=10, seed=7)
    asr_dataset.mix_white_noise(source, second, snr_db=10, seed=7)

    assert first.read_bytes() == second.read_bytes()
    assert receipt["output_sha256"] == asr_dataset.sha256_file(first)
    assert receipt["parameters"]["target_snr_db"] == 10


def test_music_bed_and_concat_preserve_declared_duration(tmp_path):
    first = tmp_path / "first.wav"
    second = tmp_path / "second.wav"
    music = tmp_path / "music.wav"
    joined = tmp_path / "joined.wav"
    write_tone(first, frequency=220, duration=0.2)
    write_tone(second, frequency=440, duration=0.3)

    music_receipt = asr_dataset.mix_harmonic_music_bed(first, music, snr_db=8)
    concat_receipt = asr_dataset.concatenate(
        [first, second], joined, silence_s=0.5
    )

    assert wav_duration(music) == wav_duration(first)
    assert abs(wav_duration(joined) - 1.0) < 1 / asr_dataset.SAMPLE_RATE
    assert music_receipt["operation"] == "harmonic_music_bed"
    assert concat_receipt["parameters"] == {"silence_s": 0.5}


def test_recorded_background_loops_deterministically_at_declared_snr(tmp_path):
    speech = tmp_path / "speech.wav"
    background = tmp_path / "rain.wav"
    first = tmp_path / "first.wav"
    second = tmp_path / "second.wav"
    write_tone(speech, frequency=330, duration=0.8)
    write_tone(background, frequency=110, duration=0.2)

    receipt = asr_dataset.mix_recorded_background(
        speech,
        background,
        first,
        snr_db=7,
        offset_s=0.05,
        background_role="environmental_noise",
    )
    asr_dataset.mix_recorded_background(
        speech,
        background,
        second,
        snr_db=7,
        offset_s=0.05,
        background_role="environmental_noise",
    )

    assert first.read_bytes() == second.read_bytes()
    assert wav_duration(first) == wav_duration(speech)
    assert receipt["operation"] == "recorded_background_mix"
    assert receipt["parameters"]["background_looped"] is True
    assert receipt["parameters"]["background_role"] == "environmental_noise"
    assert len(receipt["sources"]) == 2


def test_overlap_speech_has_exact_overlap_and_peak_guard(tmp_path):
    first = tmp_path / "first.wav"
    second = tmp_path / "second.wav"
    mixed = tmp_path / "overlap.wav"
    write_tone(first, frequency=220, duration=1.0)
    write_tone(second, frequency=440, duration=0.8)

    receipt = asr_dataset.overlap_speech(
        [first, second], mixed, overlap_s=0.3
    )
    samples = asr_dataset.read_mono_pcm(mixed)

    assert abs(wav_duration(mixed) - 1.5) < 1 / asr_dataset.SAMPLE_RATE
    assert receipt["parameters"]["overlap_s"] == 0.3
    assert receipt["parameters"]["second_source_start_s"] == 0.7
    assert np.max(np.abs(samples)) <= 0.981


def test_overlap_speech_rejects_non_overlap_and_too_long_overlap(tmp_path):
    first = tmp_path / "first.wav"
    second = tmp_path / "second.wav"
    write_tone(first, frequency=220, duration=0.2)
    write_tone(second, frequency=440, duration=0.2)

    import pytest

    with pytest.raises(ValueError, match="positive"):
        asr_dataset.overlap_speech([first, second], tmp_path / "zero.wav", overlap_s=0)
    with pytest.raises(ValueError, match="shorter"):
        asr_dataset.overlap_speech([first, second], tmp_path / "long.wav", overlap_s=0.2)
