from __future__ import annotations

import json

from conftest import make_transcript

import validate_edl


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
