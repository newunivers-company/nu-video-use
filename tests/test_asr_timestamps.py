from __future__ import annotations

import wave

import asr_local
import asr_qwen_worker
import pytest


def _payload(words):
    return {
        "words": [
            {"type": "word", "text": text, "start": start, "end": end}
            for text, start, end in words
        ]
    }


def test_qwen_repairs_zero_width_token_without_reordering_successor():
    words = [
        {"text": "is", "start": 1.36, "end": 1.52},
        {"text": "a", "start": 1.52, "end": 1.52},
        {"text": "short", "start": 1.52, "end": 1.84},
    ]

    repaired = asr_qwen_worker.repair_degenerate_word_times(words)

    assert repaired == 1
    assert words[1]["end"] == pytest.approx(1.56)
    assert words[2]["start"] == pytest.approx(1.56)
    asr_local.require_safe_word_timestamps(
        _payload([(w["text"], w["start"], w["end"]) for w in words]), "qwen-test"
    )


def test_qwen_repairs_zero_width_final_token_from_audio_tail():
    words = [
        {"text": "끝", "start": 1.96, "end": 1.96},
    ]

    repaired = asr_qwen_worker.repair_degenerate_word_times(
        words, audio_duration=2.0
    )

    assert repaired == 1
    assert words[0]["start"] == 1.96
    assert words[0]["end"] == 2.0


def test_qwen_repairs_zero_width_final_token_from_predecessor_at_audio_end():
    words = [
        {"text": "마지막", "start": 1.70, "end": 2.0},
        {"text": "음", "start": 2.0, "end": 2.0},
    ]

    repaired = asr_qwen_worker.repair_degenerate_word_times(
        words, audio_duration=2.0
    )

    assert repaired == 1
    assert words[0]["end"] == pytest.approx(1.96)
    assert words[1]["start"] == pytest.approx(1.96)
    assert words[1]["end"] == 2.0
    asr_local.require_safe_word_timestamps(
        _payload([(w["text"], w["start"], w["end"]) for w in words]), "qwen-test"
    )


@pytest.mark.parametrize(
    "words",
    [
        [("zero", 1.0, 1.0)],
        [("negative", -0.1, 0.2)],
        [("later", 2.0, 2.2), ("backwards", 1.0, 1.2)],
    ],
)
def test_parent_rejects_unsafe_local_word_timestamps(words):
    with pytest.raises(RuntimeError, match="unsafe|monotonic"):
        asr_local.require_safe_word_timestamps(_payload(words), "test")


def test_qwen_worker_measures_pcm_wav_duration(tmp_path):
    audio = tmp_path / "two-seconds.wav"
    with wave.open(str(audio), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\0\0" * 32000)

    assert asr_qwen_worker.wav_duration(audio) == pytest.approx(2.0)
