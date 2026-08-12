from __future__ import annotations

import json
import sys

import asr_local
import pytest
import transcribe
import transcribe_batch


def test_cached_transcript_can_receive_diarization_later(monkeypatch, tmp_path):
    video = tmp_path / "take.mp4"
    video.write_bytes(b"synthetic-media")
    transcript = tmp_path / "edit" / "transcripts" / "take.json"
    transcript.parent.mkdir(parents=True)
    transcript.write_text(json.dumps({"words": []}), encoding="utf-8")

    called = {}

    def fake_diarize(sources, transcript_paths, **kwargs):
        called["sources"] = sources
        called["transcripts"] = transcript_paths
        return len(sources)

    monkeypatch.setattr(asr_local, "diarize_many", fake_diarize)
    monkeypatch.setattr(
        sys,
        "argv",
        ["transcribe_batch.py", str(tmp_path), "--engine", "local", "--diarize",
         "--num-speakers", "2"],
    )
    transcribe_batch.main()

    assert called["sources"] == [video]
    assert called["transcripts"] == [transcript]


def test_mixed_case_video_extensions_are_discovered(tmp_path):
    (tmp_path / "a.Mp4").write_bytes(b"x")
    (tmp_path / "b.WEBM").write_bytes(b"x")
    assert [p.name for p in transcribe_batch.find_videos(tmp_path)] == ["a.Mp4", "b.WEBM"]


def test_nested_downloads_and_audio_are_discovered_but_generated_edit_media_is_not(tmp_path):
    edit = tmp_path / "edit"
    downloaded = edit / "downloads" / "remote.MP4"
    audio = tmp_path / "camera-a" / "dialogue.m4a"
    generated = edit / "clips_preview" / "seg_00.mp4"
    for path in (downloaded, audio, generated):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")

    found = transcribe_batch.find_videos(tmp_path, edit_dir=edit)
    assert downloaded.resolve() in found
    assert audio.resolve() in found
    assert generated.resolve() not in found


def test_non_recursive_discovery_remains_available(tmp_path):
    top = tmp_path / "top.mxf"
    nested = tmp_path / "day-1" / "nested.mts"
    top.write_bytes(b"x")
    nested.parent.mkdir()
    nested.write_bytes(b"x")
    assert transcribe_batch.find_videos(tmp_path, recursive=False) == [top.resolve()]


def test_quality_provider_checkpoint_is_source_and_language_aware(tmp_path):
    source = tmp_path / "ja.wav"
    source.write_bytes(b"human audio")
    checkpoint = tmp_path / "edit" / ".quality-provider-cache" / "ja.json"
    payload = {
        "text": "有効な転写",
        "_engine": {"name": "elevenlabs-scribe-v1", "request_id": "req-1"},
    }

    transcribe_batch.write_quality_provider_cache(
        checkpoint, source, "ja", "ja", payload
    )

    assert transcribe_batch.read_quality_provider_cache(
        checkpoint, source, "ja"
    ) == payload
    assert transcribe_batch.read_quality_provider_cache(
        checkpoint, source, "zh"
    ) is None
    source.write_bytes(b"changed audio")
    assert transcribe_batch.read_quality_provider_cache(
        checkpoint, source, "ja"
    ) is None


def test_hosted_batch_with_explicit_language_does_not_enter_auto_route(
    monkeypatch, tmp_path
):
    source = tmp_path / "ko.wav"
    source.write_bytes(b"audio")
    calls = []

    def fake_transcribe_one(**kwargs):
        calls.append(kwargs)
        output = kwargs["edit_dir"] / "transcripts" / f"{kwargs['source_id']}.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("{}", encoding="utf-8")
        return output

    monkeypatch.setattr(transcribe_batch, "load_api_key", lambda: "secret")
    monkeypatch.setattr(transcribe_batch, "transcribe_one", fake_transcribe_one)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "transcribe_batch.py", str(tmp_path), "--engine", "scribe",
            "--language", "ko", "--workers", "1", "--allow-unmanaged-egress",
            "--egress-reason", "synthetic test media",
        ],
    )

    transcribe_batch.main()

    assert len(calls) == 1
    assert calls[0]["language"] == "ko"


def test_direct_batch_honors_inferred_local_only_policy(monkeypatch, tmp_path):
    (tmp_path / "take.wav").write_bytes(b"audio")
    (tmp_path / "dataset-policy.json").write_text(json.dumps({
        "version": 1,
        "rights_confirmed": True,
        "consent_status": "confirmed",
        "external_processing": "local_only",
        "retention": "retain for regression testing",
    }), encoding="utf-8")
    monkeypatch.setattr(
        transcribe_batch,
        "load_api_key",
        lambda: (_ for _ in ()).throw(AssertionError("API key must not be loaded")),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["transcribe_batch.py", str(tmp_path), "--engine", "scribe"],
    )

    with pytest.raises(SystemExit, match="data policy failed"):
        transcribe_batch.main()
    assert not (tmp_path / "edit" / "transcripts").exists()


def test_direct_single_transcribe_honors_inferred_local_only_policy(
    monkeypatch, tmp_path
):
    source = tmp_path / "take.wav"
    source.write_bytes(b"audio")
    (tmp_path / "dataset-policy.json").write_text(json.dumps({
        "version": 1,
        "rights_confirmed": True,
        "consent_status": "confirmed",
        "external_processing": "local_only",
        "retention": "retain for regression testing",
    }), encoding="utf-8")
    monkeypatch.setattr(
        transcribe,
        "load_api_key",
        lambda: (_ for _ in ()).throw(AssertionError("API key must not be loaded")),
    )
    monkeypatch.setattr(sys, "argv", ["transcribe.py", str(source)])

    with pytest.raises(SystemExit, match="data policy failed"):
        transcribe.main()


def test_local_auto_route_detects_each_source_before_publishing(monkeypatch, tmp_path):
    sources = [tmp_path / "ko.mp4", tmp_path / "ja.mp4", tmp_path / "zh.mp4"]
    for source in sources:
        source.write_bytes(b"media")
    outputs = [tmp_path / "edit" / "transcripts" / f"{source.stem}.json"
               for source in sources]
    calls = []

    def fake_transcribe_many(batch, out_paths, *, engine, language, **kwargs):
        calls.append({
            "engine": engine,
            "language": language,
            "sources": [source.name for source in batch],
            "languages": kwargs.get("languages"),
            "transcripts": kwargs.get("transcripts"),
        })
        detected_by_source = {"ko": "ko", "ja": "ja", "zh": "zh"}
        for index, (source, out) in enumerate(zip(batch, out_paths, strict=True)):
            detected = (
                kwargs["languages"][index]
                if kwargs.get("languages") is not None
                else language or detected_by_source[source.stem]
            )
            text = (
                kwargs["transcripts"][index]
                if kwargs.get("transcripts") is not None
                else source.stem
            )
            payload = {
                "language_code": detected,
                "text": text,
                "words": [{"type": "word", "text": text,
                           "start": 0.0, "end": 0.5}],
                "_engine": {
                    "aligned": True,
                    "name": engine,
                    "model_revision": "whisper-revision",
                    "language_detection_revision": "whisper-revision",
                    "language_probability": 0.98,
                    "align_revision": "qwen-align-revision" if engine == "qwen3" else None,
                    "text_source": "whisperx" if engine == "qwen3" else None,
                },
            }
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(payload), encoding="utf-8")
        return list(out_paths)

    monkeypatch.setattr(asr_local, "transcribe_many", fake_transcribe_many)
    written = asr_local.transcribe_many_auto_routed(
        sources, outputs, source_ids=["ko", "ja", "zh"])

    assert written == outputs
    assert len(calls) == 2
    assert calls[0]["engine"] == "whisperx"
    assert calls[0]["sources"] == ["ko.mp4", "ja.mp4", "zh.mp4"]
    assert calls[1] == {
        "engine": "qwen3",
        "language": None,
        "sources": ["ja.mp4", "zh.mp4"],
        "languages": ["ja", "zh"],
        "transcripts": ["ja", "zh"],
    }
    ko = json.loads(outputs[0].read_text(encoding="utf-8"))
    ja = json.loads(outputs[1].read_text(encoding="utf-8"))
    zh = json.loads(outputs[2].read_text(encoding="utf-8"))
    assert ko["_video_use"]["route"]["selected_engine"] == "whisperx"
    assert ja["_video_use"]["route"]["selected_engine"] == "qwen3"
    assert zh["_video_use"]["route"]["selected_engine"] == "qwen3"
    assert ja["_video_use"]["route"]["hybrid_text_source"] == "whisperx"
    assert ja["_video_use"]["route"]["language_probability"] == 0.98
    assert ja["_video_use"]["route"]["selected_model_revision"] == "qwen-align-revision"


def test_spoken_text_only_preserves_spaces_for_korean_alignment():
    text, excluded = asr_local.spoken_text_only({
        "language_code": "ko",
        "text": "첫 문장 둘째 문장 [음악]",
        "words": [
            {"text": "첫", "type": "word"},
            {"text": "문장", "type": "word"},
            {"text": "[음악]", "type": "audio_event"},
            {"text": "둘째", "type": "word"},
            {"text": "문장", "type": "word"},
        ],
    })

    assert text == "첫 문장 둘째 문장"
    assert excluded == 1


def test_local_auto_route_does_not_publish_cjk_fallback_when_qwen_fails(
    monkeypatch, tmp_path
):
    source = tmp_path / "ja.mp4"
    source.write_bytes(b"media")
    output = tmp_path / "edit" / "transcripts" / "ja.json"

    def fake_transcribe_many(batch, out_paths, *, engine, language, **kwargs):
        if engine == "qwen3":
            return []
        for out in out_paths:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({
                "language_code": "ja", "text": "仮",
                "words": [{"type": "word", "text": "仮", "start": 0.0, "end": 0.5}],
                "_engine": {"aligned": True},
            }), encoding="utf-8")
        return list(out_paths)

    monkeypatch.setattr(asr_local, "transcribe_many", fake_transcribe_many)
    with pytest.raises(RuntimeError, match="Qwen3 reroute"):
        asr_local.transcribe_many_auto_routed([source], [output])
    assert not output.exists()


def test_quality_route_uses_hosted_cjk_text_before_qwen_alignment(
    monkeypatch, tmp_path
):
    sources = [tmp_path / "ko.wav", tmp_path / "ja.wav", tmp_path / "zh.wav"]
    outputs = [tmp_path / "edit" / "transcripts" / f"{source.stem}.json"
               for source in sources]
    for source in sources:
        source.write_bytes(b"media")
    qwen_call = {}

    def fake_transcribe_many(batch, out_paths, *, engine, language, **kwargs):
        detected = {"ko": "ko", "ja": "ja", "zh": "zh"}
        if engine == "qwen3":
            qwen_call["transcripts"] = kwargs["transcripts"]
            qwen_call["sources"] = kwargs["transcript_sources"]
        for index, (source, out) in enumerate(zip(batch, out_paths, strict=True)):
            lang = (
                kwargs["languages"][index]
                if kwargs.get("languages") is not None else detected[source.stem]
            )
            text = (
                kwargs["transcripts"][index]
                if kwargs.get("transcripts") is not None else f"local-{source.stem}"
            )
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({
                "language_code": lang,
                "text": text,
                "words": [{"type": "word", "text": text, "start": 0.0, "end": 0.5}],
                "_engine": {
                    "aligned": True,
                    "name": engine,
                    "language_probability": 0.99,
                    "language_detection_revision": "whisper-revision",
                    "model_revision": "model-revision",
                    "align_revision": "align-revision",
                    "text_source": (
                        kwargs["transcript_sources"][index]
                        if kwargs.get("transcript_sources") else None
                    ),
                },
            }), encoding="utf-8")
        return list(out_paths)

    def hosted_provider(batch, source_ids, languages):
        assert [source.stem for source in batch] == ["ko", "ja", "zh"]
        assert source_ids == ["ko", "ja", "zh"]
        assert languages == ["ko", "ja", "zh"]
        return [
            {
                "text": f"hosted-{language} [music]",
                "words": [
                    {"text": f"hosted-{language}", "type": "word"},
                    {"text": "[music]", "type": "audio_event"},
                ],
                "_engine": {
                    "name": "elevenlabs-scribe-v1",
                    "provider": "elevenlabs",
                    "request_id": f"request-{language}",
                },
            }
            for language in languages
        ]

    monkeypatch.setattr(asr_local, "transcribe_many", fake_transcribe_many)
    written = asr_local.transcribe_many_auto_routed(
        sources,
        outputs,
        source_ids=["ko", "ja", "zh"],
        cjk_text_provider=hosted_provider,
    )

    assert written == outputs
    assert qwen_call == {
        "transcripts": ["hosted-ko", "hosted-ja", "hosted-zh"],
        "sources": [
            "elevenlabs-scribe-v1", "elevenlabs-scribe-v1",
            "elevenlabs-scribe-v1",
        ],
    }
    ko = json.loads(outputs[0].read_text(encoding="utf-8"))
    ja = json.loads(outputs[1].read_text(encoding="utf-8"))
    assert ja["text"] == "hosted-ja"
    assert ja["_video_use"]["route"]["hybrid_text_source"] == "elevenlabs-scribe-v1"
    assert ja["_video_use"]["route"]["text_provider"] == "elevenlabs-scribe-v1"
    assert ko["text"] == "hosted-ko"
    assert ko["_video_use"]["route"]["selected_engine"] == "qwen3"
    assert ja["_video_use"]["route"]["text_provider_metadata"]["request_id"] == "request-ja"
    assert (
        ja["_video_use"]["route"]["text_provider_metadata"]["excluded_audio_events"]
        == 1
    )
