from __future__ import annotations

import json
from importlib.resources import files

import transcript_cache
import validate_edl
from conftest import make_clip, make_transcript


def _edl(source, **extra):
    body = {
        "version": 1,
        "sources": {"A": str(source)},
        "ranges": [{"source": "A", "start": 0.1, "end": 1.1}],
        "grade": "none",
    }
    body.update(extra)
    return body


def test_valid_edl_passes_with_word_padding(edit_dir, landscape_clip):
    make_transcript(
        [("hello", 0.2, 0.5), ("world", 0.6, 1.0)],
        edit_dir / "transcripts" / "A.json",
    )
    report = validate_edl.validate_edl(_edl(landscape_clip), edit_dir)
    assert report.passed, report.to_dict()


def test_cut_inside_word_is_rejected(edit_dir, landscape_clip):
    make_transcript(
        [("hello", 0.2, 0.5), ("world", 0.6, 1.0)],
        edit_dir / "transcripts" / "A.json",
    )
    body = _edl(landscape_clip)
    body["ranges"][0]["start"] = 0.3
    report = validate_edl.validate_edl(body, edit_dir)
    assert any(i.code == "cut_inside_word" for i in report.errors)


def test_out_of_window_padding_is_rejected_but_can_be_accepted(edit_dir, landscape_clip):
    make_transcript(
        [("hello", 0.2, 0.5), ("world", 0.6, 1.0)],
        edit_dir / "transcripts" / "A.json",
    )
    body = _edl(landscape_clip)
    body["ranges"][0]["end"] = 1.5
    report = validate_edl.validate_edl(body, edit_dir)
    assert any(i.code == "cut_padding" for i in report.errors)

    body["accept"] = ["cut_padding"]
    accepted = validate_edl.validate_edl(body, edit_dir)
    assert not any(i.code == "cut_padding" for i in accepted.errors)
    assert any(i.code == "cut_padding" for i in accepted.warnings)


def test_range_overrun_is_rejected_before_render(edit_dir, landscape_clip):
    body = _edl(landscape_clip)
    body["ranges"][0]["end"] = 99.0
    report = validate_edl.validate_edl(body, edit_dir)
    assert any(i.code == "range_overruns_source" for i in report.errors)


def test_relative_paths_are_resolved_from_edl_directory(edit_dir, landscape_clip):
    overlay = edit_dir / "animations" / "slot_1" / "render.mp4"
    overlay.parent.mkdir(parents=True)
    overlay.write_bytes(b"placeholder")
    subtitle = edit_dir / "master.srt"
    subtitle.write_text("", encoding="utf-8")
    body = _edl(
        landscape_clip,
        overlays=[{"file": "animations/slot_1/render.mp4", "start_in_output": 0.1,
                   "duration": 0.5}],
        subtitles="master.srt",
    )
    report = validate_edl.validate_edl(body, edit_dir)
    assert not any(i.code in {"overlay_missing", "subtitle_missing"} for i in report.issues)


def test_render_output_must_stay_in_edit_directory(edit_dir, landscape_clip, tmp_path):
    report = validate_edl.validate_edl(
        _edl(landscape_clip), edit_dir, output_path=tmp_path / "outside.mp4")
    assert any(i.code == "output_location" for i in report.errors)


def test_accept_cannot_bypass_output_location_rule(edit_dir, landscape_clip, tmp_path):
    body = _edl(landscape_clip, accept=["output_location"])
    report = validate_edl.validate_edl(
        body, edit_dir, output_path=tmp_path / "outside.mp4")
    assert any(i.code == "output_location" for i in report.errors)


def test_fractional_output_fps_is_valid(edit_dir, landscape_clip):
    report = validate_edl.validate_edl(
        _edl(landscape_clip, output={"fps": "30000/1001"}), edit_dir)
    assert not any(i.code == "output_spec" for i in report.errors)


def test_invalid_transcript_json_fails_preflight(edit_dir, landscape_clip):
    (edit_dir / "transcripts" / "A.json").write_text("{", encoding="utf-8")
    report = validate_edl.validate_edl(_edl(landscape_clip), edit_dir)
    assert any(i.code == "transcript_invalid" for i in report.errors)


def test_missing_transcript_is_a_hard_error_by_default(edit_dir, landscape_clip):
    report = validate_edl.validate_edl(_edl(landscape_clip), edit_dir)
    assert any(i.code == "transcript_missing" for i in report.errors)
    assert not report.passed


def test_untranscribed_broll_requires_explicit_edl_opt_out(edit_dir, landscape_clip):
    body = _edl(landscape_clip, allow_untranscribed=True)
    report = validate_edl.validate_edl(body, edit_dir)
    assert report.passed
    assert any(i.code == "transcript_missing" for i in report.warnings)


def test_subtitle_file_check_can_be_disabled_for_build_or_no_subtitles(edit_dir, landscape_clip):
    body = _edl(landscape_clip, subtitles="not-built-yet.srt")
    strict = validate_edl.validate_edl(body, edit_dir)
    assert any(i.code == "subtitle_missing" for i in strict.errors)
    skipped = validate_edl.validate_edl(body, edit_dir, check_subtitles=False)
    assert not any(i.code == "subtitle_missing" for i in skipped.errors)


def test_declared_total_must_match_ranges(edit_dir, landscape_clip):
    report = validate_edl.validate_edl(
        _edl(landscape_clip, total_duration_s=4.0), edit_dir)
    assert any(i.code == "total_duration" for i in report.errors)


def test_json_report_is_serializable(edit_dir, landscape_clip):
    report = validate_edl.validate_edl(_edl(landscape_clip), edit_dir)
    json.dumps(report.to_dict())


def test_edl_source_must_match_canonical_inventory(edit_dir, landscape_clip, landscape_clip_b):
    transcript_cache.write_sources_manifest(edit_dir, {landscape_clip: "A"})
    make_transcript(
        [("hello", 0.2, 0.5), ("world", 0.6, 1.0)],
        edit_dir / "transcripts" / "A.json",
    )
    report = validate_edl.validate_edl(_edl(landscape_clip_b), edit_dir)
    assert any(i.code == "source_inventory" for i in report.errors)


def test_source_change_after_inventory_is_rejected(edit_dir, tmp_path):
    source = make_clip(tmp_path / "take.mp4", duration=1.5)
    transcript_cache.write_sources_manifest(edit_dir, {source: "A"})
    source.write_bytes(source.read_bytes() + b"changed")
    report = validate_edl.validate_edl(_edl(source), edit_dir)
    assert any(i.code == "source_fingerprint" for i in report.errors)


def test_speed_controls_output_duration(edit_dir, landscape_clip):
    body = _edl(
        landscape_clip,
        allow_untranscribed=True,
        total_duration_s=2.0,
    )
    body["ranges"][0]["speed"] = 0.5
    report = validate_edl.validate_edl(body, edit_dir)
    assert report.passed, report.to_dict()


def test_invalid_speed_and_crop_bounds_are_rejected(edit_dir, landscape_clip):
    body = _edl(landscape_clip, allow_untranscribed=True)
    body["ranges"][0].update({
        "speed": 8,
        "crop": {"x": 300, "y": 0, "width": 100, "height": 100},
    })
    report = validate_edl.validate_edl(body, edit_dir)
    assert any(i.code == "range_speed" for i in report.errors)
    assert any(i.code == "range_crop" and "bounds" in i.message for i in report.errors)


def test_range_audio_controls_are_typed_and_bounded(edit_dir, landscape_clip):
    body = _edl(landscape_clip, allow_untranscribed=True)
    body["ranges"][0].update({"audio_gain_db": 40, "mute": "yes"})
    report = validate_edl.validate_edl(body, edit_dir)
    assert len([i for i in report.errors if i.code == "range_audio"]) == 2


def test_external_audio_track_is_validated(edit_dir, landscape_clip, landscape_clip_b):
    body = _edl(
        landscape_clip,
        allow_untranscribed=True,
        audio_tracks=[{
            "file": str(landscape_clip_b),
            "start_in_output": 0.0,
            "source_start": 0.5,
            "duration": 0.5,
            "gain_db": -9,
        }],
    )
    report = validate_edl.validate_edl(body, edit_dir)
    assert report.passed, report.to_dict()


def test_external_audio_cannot_overrun_source(edit_dir, landscape_clip, landscape_clip_b):
    body = _edl(
        landscape_clip,
        allow_untranscribed=True,
        audio_tracks=[{
            "file": str(landscape_clip_b),
            "start_in_output": 0.0,
            "source_start": 5.8,
            "duration": 0.5,
        }],
    )
    report = validate_edl.validate_edl(body, edit_dir)
    assert any(i.code == "audio_track_overrun" for i in report.errors)


def test_packaged_edl_schema_describes_editor_extensions():
    schema = json.loads(files("helpers").joinpath("edl.schema.json").read_text(encoding="utf-8"))
    range_properties = schema["properties"]["ranges"]["items"]["properties"]
    assert {"speed", "crop", "audio_gain_db", "mute", "transition"} <= range_properties.keys()
    assert "audio_tracks" in schema["properties"]


def test_crossfade_reduces_declared_timeline_duration(edit_dir, landscape_clip):
    body = {
        "version": 1,
        "sources": {"A": str(landscape_clip)},
        "ranges": [
            {
                "source": "A", "start": 0.0, "end": 1.0,
                "transition": {"type": "crossfade", "duration": 0.25},
            },
            {"source": "A", "start": 2.0, "end": 3.0},
        ],
        "allow_untranscribed": True,
        "total_duration_s": 1.75,
    }
    report = validate_edl.validate_edl(body, edit_dir)
    assert report.passed, report.to_dict()


def test_crossfade_is_rejected_on_final_range(edit_dir, landscape_clip):
    body = _edl(landscape_clip, allow_untranscribed=True)
    body["ranges"][0]["transition"] = {"type": "crossfade", "duration": 0.2}
    report = validate_edl.validate_edl(body, edit_dir)
    assert any(i.code == "transition" and "final" in i.message for i in report.errors)
