from __future__ import annotations

import json

import inventory
import rebase_project
import transcript_cache
from conftest import make_clip


def test_inventory_probes_nested_media_and_writes_portable_manifest(tmp_path):
    sources = tmp_path / "sources"
    clip = make_clip(sources / "day-1" / "take.mp4", duration=1.0)
    edit = tmp_path / "edit"
    report = inventory.build_inventory(sources, edit)
    assert report["passed"]
    assert report["n_sources"] == 1
    row = report["sources"][0]
    assert row["kind"] == "video"
    assert row["video"]["width"] == 320
    payload = json.loads((edit / "sources.json").read_text(encoding="utf-8"))
    entry = next(iter(payload["sources"].values()))
    assert entry["path"] == "../sources/day-1/take.mp4"
    assert entry["media"]["duration_s"] == row["duration_s"]
    assert transcript_cache.source_id_from_manifest(clip, edit) is not None


def test_inventory_marks_unreadable_supported_media_as_failure(tmp_path):
    sources = tmp_path / "sources"
    sources.mkdir()
    (sources / "broken.mp4").write_bytes(b"not-video")
    report = inventory.build_inventory(sources, tmp_path / "edit")
    assert not report["passed"]
    assert report["errors"][0]["source_id"] == "broken"


def test_rebase_converts_legacy_absolute_paths_across_project_files(tmp_path):
    old_root = tmp_path / "old"
    new_root = tmp_path / "new"
    edit = new_root / "edit"
    edit.mkdir(parents=True)
    legacy_source = old_root / "sources" / "take.mp4"
    (edit / "sources.json").write_text(json.dumps({
        "version": 1,
        "sources": {"take": {"path": str(legacy_source), "fingerprint": {}}},
    }), encoding="utf-8")
    (edit / "transcripts").mkdir()
    (edit / "transcripts" / "take.json").write_text(json.dumps({
        "words": [],
        "_video_use": {"schema_version": 1, "source_path": str(legacy_source)},
    }), encoding="utf-8")
    (edit / "edl.json").write_text(json.dumps({
        "version": 1, "sources": {"take": str(legacy_source)}, "ranges": [],
    }), encoding="utf-8")

    report = rebase_project.rebase_project(edit, old_root, new_root)
    assert report["n_changes"] == 3
    manifest = json.loads((edit / "sources.json").read_text(encoding="utf-8"))
    assert manifest["sources"]["take"]["path"] == "../sources/take.mp4"
    transcript = json.loads((edit / "transcripts" / "take.json").read_text(encoding="utf-8"))
    assert transcript["_video_use"]["source_path"] == "../sources/take.mp4"
    edl = json.loads((edit / "edl.json").read_text(encoding="utf-8"))
    assert edl["sources"]["take"] == "../sources/take.mp4"
