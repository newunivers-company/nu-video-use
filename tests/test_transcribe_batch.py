from __future__ import annotations

import json
import sys

import asr_local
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
