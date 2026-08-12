from __future__ import annotations

import json
import os
from pathlib import Path

import transcribe
import transcript_cache


def _config(**extra):
    return transcript_cache.transcription_config(
        "scribe", model="scribe_v1", language="ko", **extra)


def test_atomic_write_json_replaces_complete_payload(tmp_path):
    out = tmp_path / "nested" / "t.json"
    transcript_cache.atomic_write_json(out, {"text": "안녕"})
    assert json.loads(out.read_text(encoding="utf-8")) == {"text": "안녕"}
    assert not list(out.parent.glob(f".{out.name}.*.tmp"))


def test_cache_is_valid_when_source_and_config_match(tmp_path):
    source = tmp_path / "a.mp4"
    source.write_bytes(b"video-a")
    out = tmp_path / "a.json"
    config = _config()
    payload = transcript_cache.attach_cache_metadata(
        {"words": []}, source, "a", config)
    transcript_cache.atomic_write_json(out, payload)
    assert transcript_cache.cache_status(out, source, config).state == "valid"


def test_cache_detects_source_change(tmp_path):
    source = tmp_path / "a.mp4"
    source.write_bytes(b"video-a")
    out = tmp_path / "a.json"
    config = _config()
    transcript_cache.atomic_write_json(
        out, transcript_cache.attach_cache_metadata({"words": []}, source, "a", config))
    source.write_bytes(b"video-b-that-is-different")
    assert transcript_cache.cache_status(out, source, config).state == "source_changed"


def test_cache_detects_configuration_change(tmp_path):
    source = tmp_path / "a.mp4"
    source.write_bytes(b"video")
    out = tmp_path / "a.json"
    transcript_cache.atomic_write_json(
        out,
        transcript_cache.attach_cache_metadata({"words": []}, source, "a", _config()),
    )
    assert transcript_cache.cache_status(
        out, source, _config(num_speakers=2)).state == "config_changed"


def test_cache_survives_mtime_change_when_sampled_content_matches(tmp_path):
    source = tmp_path / "a.mp4"
    source.write_bytes(b"same-content")
    out = tmp_path / "a.json"
    config = _config()
    transcript_cache.atomic_write_json(
        out, transcript_cache.attach_cache_metadata({"words": []}, source, "a", config))
    stat = source.stat()
    os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    assert transcript_cache.cache_status(out, source, config).state == "valid"


def test_legacy_cache_is_reused_without_spending_credits(tmp_path):
    source = tmp_path / "a.mp4"
    source.write_bytes(b"video")
    out = tmp_path / "a.json"
    out.write_text('{"words": []}', encoding="utf-8")
    status = transcript_cache.cache_status(out, source, _config())
    assert status.state == "legacy" and status.reusable


def test_corrupt_cache_is_not_reused(tmp_path):
    source = tmp_path / "a.mp4"
    source.write_bytes(b"video")
    out = tmp_path / "a.json"
    out.write_text("{", encoding="utf-8")
    assert transcript_cache.cache_status(out, source, _config()).state == "invalid"


def test_duplicate_stems_receive_distinct_source_ids(tmp_path):
    mov = tmp_path / "take.mov"
    mp4 = tmp_path / "take.mp4"
    mov.write_bytes(b"mov")
    mp4.write_bytes(b"mp4")
    ids = transcript_cache.assign_source_ids([mov, mp4])
    assert ids[mov] != ids[mp4]
    assert ids[mov].startswith("take_") and ids[mp4].startswith("take_")


def test_source_manifest_round_trips_path_to_id(tmp_path):
    video = tmp_path / "take.mp4"
    video.write_bytes(b"video")
    edit = tmp_path / "edit"
    transcript_cache.write_sources_manifest(edit, {video: "take_mp4"})
    assert transcript_cache.source_id_from_manifest(video, edit) == "take_mp4"
    payload = json.loads((edit / "sources.json").read_text(encoding="utf-8"))
    assert not Path(payload["sources"]["take_mp4"]["path"]).is_absolute()


def test_source_manifest_merges_separate_batches(tmp_path):
    a = tmp_path / "local" / "a.mp4"
    b = tmp_path / "edit" / "downloads" / "b.mp4"
    a.parent.mkdir()
    b.parent.mkdir(parents=True)
    a.write_bytes(b"a")
    b.write_bytes(b"b")
    edit = tmp_path / "edit"

    transcript_cache.write_sources_manifest(edit, {a: "a"})
    transcript_cache.write_sources_manifest(edit, {b: "b"})

    sources = transcript_cache.read_sources_manifest(edit)
    assert set(sources) == {"a", "b"}
    assert transcript_cache.source_id_from_manifest(a, edit) == "a"
    assert transcript_cache.source_id_from_manifest(b, edit) == "b"


def test_new_batch_cannot_steal_an_existing_source_id(tmp_path):
    first = tmp_path / "one" / "take.mp4"
    second = tmp_path / "two" / "take.mp4"
    first.parent.mkdir()
    second.parent.mkdir()
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    edit = tmp_path / "edit"
    transcript_cache.write_sources_manifest(edit, {first: "take"})

    ids = transcript_cache.assign_source_ids([second], edit)
    assert ids[second] != "take"
    transcript_cache.write_sources_manifest(edit, ids)
    assert set(transcript_cache.read_sources_manifest(edit)) == {"take", ids[second]}


def test_relative_manifest_survives_project_move(tmp_path):
    original = tmp_path / "original"
    video = original / "sources" / "take.mp4"
    edit = original / "edit"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"video")
    transcript_cache.write_sources_manifest(edit, {video: "take"})

    moved = tmp_path / "moved"
    original.rename(moved)
    assert transcript_cache.source_id_from_manifest(
        moved / "sources" / "take.mp4", moved / "edit") == "take"


def test_existing_source_id_stays_stable_when_duplicate_stem_is_added(tmp_path):
    mp4 = tmp_path / "take.mp4"
    mov = tmp_path / "take.mov"
    mp4.write_bytes(b"mp4")
    mov.write_bytes(b"mov")
    edit = tmp_path / "edit"
    transcript_cache.write_sources_manifest(edit, {mp4: "take"})

    ids = transcript_cache.assign_source_ids([mov, mp4], edit)
    assert ids[mp4] == "take"
    assert ids[mov] != "take"


def test_postprocess_metadata_prevents_repeated_expensive_passes(tmp_path):
    transcript = tmp_path / "a.json"
    transcript_cache.atomic_write_json(transcript, {
        "words": [],
        "_diarization": {"n_speakers": 2, "requested_num_speakers": 2},
        "_events": {"threshold": 0.30},
    })
    assert transcript_cache.needs_diarization(transcript, 2) is False
    assert transcript_cache.needs_diarization(transcript, 3) is True
    assert transcript_cache.needs_event_detection(transcript, 0.30) is False
    assert transcript_cache.needs_event_detection(transcript, 0.45) is True


def test_transcribe_one_reuses_matching_cache_without_api_call(monkeypatch, tmp_path):
    source = tmp_path / "take.mp4"
    source.write_bytes(b"video")
    edit = tmp_path / "edit"
    out = edit / "transcripts" / "take.json"
    config = transcript_cache.transcription_config(
        "scribe", model="scribe_v1", language="ko", num_speakers=None)
    transcript_cache.atomic_write_json(
        out,
        transcript_cache.attach_cache_metadata({"words": []}, source, "take", config),
    )
    monkeypatch.setattr(
        transcribe,
        "call_scribe",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("API should not be called")),
    )
    assert transcribe.transcribe_one(source, edit, "secret", language="ko") == out


def test_transcribe_one_refreshes_when_source_changes(monkeypatch, tmp_path):
    source = tmp_path / "take.mp4"
    source.write_bytes(b"old-video")
    edit = tmp_path / "edit"
    out = edit / "transcripts" / "take.json"
    config = transcript_cache.transcription_config(
        "scribe", model="scribe_v1", language="ko", num_speakers=None)
    transcript_cache.atomic_write_json(
        out,
        transcript_cache.attach_cache_metadata(
            {"text": "old", "words": []}, source, "take", config),
    )
    source.write_bytes(b"new-video-content")
    monkeypatch.setattr(
        transcribe, "extract_audio", lambda _src, dest: dest.write_bytes(b"wav"))
    monkeypatch.setattr(
        transcribe,
        "call_scribe",
        lambda *a, **k: {"text": "new", "words": []},
    )
    transcribe.transcribe_one(source, edit, "secret", language="ko", verbose=False)
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["text"] == "new"
    assert payload["_engine"]["extract_s"] >= 0
    assert payload["_engine"]["pipeline_wall_s"] >= 0
