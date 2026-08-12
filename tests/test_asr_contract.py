from __future__ import annotations

import json
import re
from copy import deepcopy
from pathlib import Path

import asr_contract
import asr_local
import pytest
import transcript_cache


def test_language_codes_are_canonicalized_for_comparison_and_routing():
    assert asr_contract.canonical_language_code("eng") == "en"
    assert asr_contract.canonical_language_code("EN_us") == "en"
    assert asr_contract.canonical_language_code("jpn") == "ja"
    assert asr_contract.canonical_language_code("zho-Hans") == "zh"
    assert asr_contract.canonical_language_code("yue") == "yue"
    assert asr_local.select_engine("jpn") == "qwen3"


def test_payload_retains_provider_language_when_canonicalizing():
    payload = {"language_code": "eng", "words": []}
    assert asr_contract.normalize_transcript_language(payload) == "en"
    assert payload["language_code"] == "en"
    assert payload["_engine"]["provider_language_code"] == "eng"


def test_actual_hosted_japanese_zero_width_punctuation_is_merged():
    fixture = Path(__file__).with_name("fixtures").joinpath(
        "hosted_scribe_ja_zero_width_excerpt.json"
    )
    payload = json.loads(fixture.read_text(encoding="utf-8"))
    original_text = payload["text"]

    assert asr_contract.normalize_zero_width_punctuation(payload) == 4
    words = asr_contract.validate_word_timestamps(payload, "hosted-regression")

    assert payload["text"] == original_text
    assert [word["text"] for word in words] == [
        "で", "「敵", "ス」", "と、", "お", "で", "う。"
    ]
    assert payload["_engine"]["zero_width_punctuation_repairs"] == 4


def test_zero_width_lexical_word_still_fails_closed():
    payload = {
        "words": [{"type": "word", "text": "語", "start": 1.0, "end": 1.0}]
    }
    before = deepcopy(payload)
    assert asr_contract.normalize_zero_width_punctuation(payload) == 0
    assert payload == before
    with pytest.raises(RuntimeError, match="unsafe timestamps"):
        asr_contract.validate_word_timestamps(payload, "hosted-regression")


def test_cache_configuration_uses_canonical_language():
    config = transcript_cache.transcription_config("scribe", language="KOR")
    assert config["language"] == "ko"


def test_torchaudio_aligners_are_versioned_in_the_model_contract():
    contract = json.loads(
        Path(asr_local.__file__).with_name("asr_models.json").read_text(encoding="utf-8"))
    aligners = contract["whisperx_torchaudio_aligners"]
    assert aligners["en"]["bundle"] == "WAV2VEC2_ASR_BASE_960H"
    assert all(re.fullmatch(r"\d+\.\d+\.\d+", spec["version"]) for spec in aligners.values())

    schema = json.loads(
        Path(asr_local.__file__).parents[1].joinpath(
            "datasets/asr/reference.schema.json").read_text(encoding="utf-8"))
    clip_required = schema["properties"]["clips"]["additionalProperties"]["required"]
    assert {"speech_origin", "conditions"}.issubset(clip_required)


def test_explicit_worker_preserves_reproducibility_metadata(monkeypatch, tmp_path):
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"wav")

    monkeypatch.setattr(asr_local, "resolve_worker_python", lambda *_: Path("/worker/python"))

    def fake_run(cmd, **_kwargs):
        result = Path(cmd[cmd.index("--out") + 1])
        result.write_text(json.dumps({
            "language_code": "eng",
            "text": "hello",
            "words": [{"type": "word", "text": "hello", "start": 0.0, "end": 0.5}],
            "_engine": {
                "name": "worker-name", "aligned": True, "load_s": 1.2,
                "asr_s": 0.3, "align_s": 0.2, "audio_s": 1.0, "rtf": 0.5,
                "model_revision": "a" * 40, "align_revision": "b" * 40,
                "align_backend": "huggingface",
            },
        }), encoding="utf-8")
        return type("Completed", (), {"returncode": 0, "stderr": ""})()

    monkeypatch.setattr(asr_local.subprocess, "run", fake_run)
    payload, stats = asr_local._run_worker(
        "whisperx", audio, "medium", None, "cpu", "int8", None)

    assert payload["language_code"] == "en"
    assert stats["provider_language_code"] == "eng"
    assert stats["model_revision"] == "a" * 40
    assert stats["align_revision"] == "b" * 40
    assert stats["align_backend"] == "huggingface"
    assert stats["audio_s"] == 1.0
    assert stats["rtf"] == 0.5
