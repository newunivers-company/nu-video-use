from __future__ import annotations

import wave

import pytest
import transcribe


def _wav(path, seconds=1.0):
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\0\0" * int(16000 * seconds))


def test_scribe_records_request_telemetry_without_credentials(monkeypatch, tmp_path):
    audio = tmp_path / "clip.wav"
    _wav(audio, 1.25)

    class Response:
        status_code = 200
        text = "ok"
        content = b'{"language_code":"eng"}'
        headers = {"request-id": "req_live_123", "x-trace-id": "trace_live_456"}

        @staticmethod
        def json():
            return {"language_code": "eng", "text": "hello", "words": []}

    seen = {}

    def fake_post(_url, *, headers, **_kwargs):
        seen.update(headers)
        return Response()

    monkeypatch.setattr(transcribe.requests, "post", fake_post)
    payload = transcribe.call_scribe(audio, "top-secret", language="EN-us")

    assert payload["language_code"] == "en"
    meta = payload["_engine"]
    assert meta["provider_language_code"] == "eng"
    assert meta["requested_language"] == "en"
    assert meta["request_id"] == "req_live_123"
    assert meta["trace_id"] == "trace_live_456"
    assert meta["submitted_audio_s"] == pytest.approx(1.25)
    assert meta["submitted_audio_bytes"] == audio.stat().st_size
    assert meta["billing"]["status"] == "not_returned_by_provider"
    assert meta["billing"]["billable_audio_s"] == pytest.approx(1.25)
    assert meta["request_attempts"] == 1
    assert meta["retry_count"] == 0
    assert meta["retry_statuses"] == []
    assert "top-secret" not in repr(payload)
    assert seen == {"xi-api-key": "top-secret"}


def test_scribe_retries_transient_busy_response_and_honors_retry_after(
    monkeypatch, tmp_path
):
    audio = tmp_path / "clip.wav"
    _wav(audio)

    class Response:
        text = "busy"
        content = b"{}"

        def __init__(self, status_code, headers=None):
            self.status_code = status_code
            self.headers = headers or {}

        @staticmethod
        def json():
            return {"language_code": "ja", "text": "成功", "words": []}

    responses = [
        Response(429, {"Retry-After": "2.5", "request-id": "busy-1"}),
        Response(503),
        Response(200, {"request-id": "ok-3"}),
    ]
    sleeps = []
    monkeypatch.setattr(
        transcribe.requests,
        "post",
        lambda *_args, **_kwargs: responses.pop(0),
    )
    monkeypatch.setattr(transcribe.time, "sleep", sleeps.append)

    payload = transcribe.call_scribe(audio, "secret", language="ja")

    meta = payload["_engine"]
    assert meta["request_id"] == "ok-3"
    assert meta["request_attempts"] == 3
    assert meta["retry_count"] == 2
    assert meta["retry_statuses"] == [429, 503]
    assert sleeps[0] >= 2.5
    assert sleeps[1] >= 2.0
    assert meta["retry_wait_s"] == pytest.approx(sum(sleeps), abs=0.001)


def test_scribe_does_not_retry_permanent_client_error(monkeypatch, tmp_path):
    audio = tmp_path / "clip.wav"
    _wav(audio)

    class Response:
        status_code = 400
        text = "bad language"
        content = b"{}"
        headers = {"request-id": "bad-1"}

    calls = []
    monkeypatch.setattr(
        transcribe.requests,
        "post",
        lambda *_args, **_kwargs: calls.append(True) or Response(),
    )

    with pytest.raises(RuntimeError, match="after 1 attempt.*request_id=bad-1"):
        transcribe.call_scribe(audio, "secret", language="xx")
    assert calls == [True]
