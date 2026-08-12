"""Hard Rules 1-4 from SKILL.md, asserted against the ffmpeg commands we build.

Every rule here fails *silently* in production — the render succeeds, the file
plays, and the defect only shows up when a human watches closely. That is
exactly the class of bug a regression suite has to own.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import render

# -------- Rule 1: subtitles are applied LAST --------------------------------


def _filter_complex(cmd: list[str]) -> str:
    return cmd[cmd.index("-filter_complex") + 1]


def test_rule1_subtitles_come_after_every_overlay(recorder, tmp_path):
    """Subtitles burned before an overlay get hidden by it. Silent failure."""
    subs = tmp_path / "master.srt"
    subs.write_text("1\n00:00:00,000 --> 00:00:01,000\nHELLO\n\n")

    render.build_final_composite(
        base_path=tmp_path / "base.mp4",
        overlays=[
            {"file": "a.mp4", "start_in_output": 1.0, "duration": 2.0},
            {"file": "b.mp4", "start_in_output": 5.0, "duration": 2.0},
        ],
        subtitles_path=subs,
        out_path=tmp_path / "final.mp4",
        edit_dir=tmp_path,
    )

    fc = _filter_complex(recorder.find("-filter_complex"))
    assert "subtitles=" in fc, "subtitle filter missing entirely"
    last_overlay = fc.rfind("overlay=")
    subtitle_pos = fc.find("subtitles=")
    assert subtitle_pos > last_overlay, (
        "subtitles filter must come after the last overlay filter — "
        "otherwise overlays paint over the captions"
    )


def test_rule1_subtitles_consume_the_last_overlay_output(recorder, tmp_path):
    """Ordering in the string is not enough — the subtitle filter must actually
    be chained onto the final overlay's output label, not onto the raw base."""
    subs = tmp_path / "master.srt"
    subs.write_text("1\n00:00:00,000 --> 00:00:01,000\nHELLO\n\n")

    render.build_final_composite(
        base_path=tmp_path / "base.mp4",
        overlays=[
            {"file": "a.mp4", "start_in_output": 1.0, "duration": 2.0},
            {"file": "b.mp4", "start_in_output": 5.0, "duration": 2.0},
        ],
        subtitles_path=subs,
        out_path=tmp_path / "final.mp4",
        edit_dir=tmp_path,
    )

    fc = _filter_complex(recorder.find("-filter_complex"))
    # Two overlays produce [v1] then [v2]; subtitles must read [v2].
    assert "[v2]subtitles=" in fc, f"subtitles not chained onto last overlay: {fc}"


def test_rule1_subtitles_without_overlays_read_the_base(recorder, tmp_path):
    subs = tmp_path / "master.srt"
    subs.write_text("1\n00:00:00,000 --> 00:00:01,000\nHELLO\n\n")

    render.build_final_composite(
        base_path=tmp_path / "base.mp4",
        overlays=[],
        subtitles_path=subs,
        out_path=tmp_path / "final.mp4",
        edit_dir=tmp_path,
    )

    fc = _filter_complex(recorder.find("-filter_complex"))
    assert "[0:v]subtitles=" in fc


# -------- Rule 2: per-segment extract, lossless concat ----------------------


def test_rule2_concat_stream_copies_the_video(recorder, tmp_path):
    """Re-encoding video here means every segment is compressed twice."""
    segs = [tmp_path / "seg_00.mkv", tmp_path / "seg_01.mkv"]
    render.concat_segments(segs, tmp_path / "base.mp4", tmp_path)

    cmd = recorder.find("concat")
    assert "-f" in cmd and recorder.arg_after(cmd, "-f") == "concat"
    assert recorder.arg_after(cmd, "-c:v") == "copy", (
        "video must be stream-copied through the concat"
    )


def test_rule2_concat_encodes_audio_rather_than_copying_pcm(recorder, tmp_path):
    """Segments carry PCM so their durations stay sample-exact; the concat is
    where that becomes one continuous AAC stream."""
    segs = [tmp_path / "seg_00.mkv", tmp_path / "seg_01.mkv"]
    render.concat_segments(segs, tmp_path / "base.mp4", tmp_path)

    cmd = recorder.find("concat")
    assert recorder.arg_after(cmd, "-c:a") == "aac"
    assert recorder.arg_after(cmd, "-ar") == "48000"


def test_rule2_concat_list_covers_every_segment(monkeypatch, recorder, tmp_path):
    """A dropped segment shortens the video silently — the render still succeeds."""
    segs = [tmp_path / "seg_00.mp4", tmp_path / "seg_01.mp4", tmp_path / "seg_02.mp4"]
    written: dict[str, str] = {}
    real_write = Path.write_text

    def spy(self, data, *a, **kw):
        written[self.name] = data
        return real_write(self, data, *a, **kw)

    monkeypatch.setattr(Path, "write_text", spy)
    render.concat_segments(segs, tmp_path / "base.mp4", tmp_path)

    listing = written["_concat.txt"]
    for s in segs:
        assert s.name in listing, f"{s.name} missing from the concat list"


def test_rule2_concat_path_escapes_apostrophes(tmp_path):
    path = tmp_path / "editor's cut" / "seg.mkv"
    quoted = render._ffconcat_quote(path)
    assert quoted.endswith("editor'\\''s cut/seg.mkv")


def test_crossfade_uses_video_and_audio_transition_filters(recorder, tmp_path):
    ranges = [
        {
            "source": "A", "start": 0.0, "end": 2.0,
            "transition": {"type": "crossfade", "duration": 0.25},
        },
        {"source": "B", "start": 0.0, "end": 1.5},
    ]
    render.assemble_segments(
        [tmp_path / "a.mkv", tmp_path / "b.mkv"],
        ranges,
        tmp_path / "base.mp4",
        tmp_path,
        fps=24,
    )

    cmd = recorder.find("xfade=")
    fc = _filter_complex(cmd)
    assert "xfade=transition=fade:duration=0.250000:offset=1.750000" in fc
    assert "acrossfade=d=0.250000:c1=tri:c2=tri" in fc
    assert recorder.arg_after(cmd, "-c:v") == "libx264"


# -------- Rule 3: 30ms audio fades at every segment boundary ----------------


def test_rule3_thirty_ms_fades_on_both_edges(recorder, tmp_path):
    """Hard cuts at segment boundaries produce an audible pop."""
    render.extract_segment(
        source=tmp_path / "src.mp4",
        seg_start=10.0,
        duration=4.0,
        grade_filter="",
        out_path=tmp_path / "seg_00.mp4",
    )

    cmd = recorder.find("afade")
    af = recorder.arg_after(cmd, "-af")
    assert "afade=t=in:st=0:d=0.03" in af, f"missing fade-in: {af}"
    assert "afade=t=out:st=3.970:d=0.03" in af, (
        f"fade-out must start 30ms before the segment ends: {af}"
    )


def test_segment_intermediate_uses_exact_mov_timescale_without_shortest(
    recorder, tmp_path
):
    """A millisecond Matroska clock made stream-copy joins advertise 120fps."""
    render.extract_segment(
        source=tmp_path / "src.mp4",
        seg_start=0.25,
        duration=1.2,
        grade_filter="",
        out_path=tmp_path / "seg_00.mov",
        fps=24,
    )

    cmd = recorder.find("-video_track_timescale")
    assert recorder.arg_after(cmd, "-video_track_timescale") == "12288"
    assert "-shortest" not in cmd
    assert "tpad=stop_mode=clone" in recorder.arg_after(cmd, "-vf")
    assert "apad=pad_dur=" in recorder.arg_after(cmd, "-af")


def test_rule3_fade_out_never_goes_negative(recorder, tmp_path):
    """A segment shorter than the fade must not emit a negative start time."""
    render.extract_segment(
        source=tmp_path / "src.mp4",
        seg_start=0.0,
        duration=0.01,
        grade_filter="",
        out_path=tmp_path / "seg_00.mp4",
    )

    af = recorder.arg_after(recorder.find("afade"), "-af")
    assert "st=-" not in af, f"negative fade-out start: {af}"


def test_speed_changes_video_audio_and_fade_timeline(recorder, tmp_path, landscape_clip):
    render.extract_segment(
        source=landscape_clip,
        seg_start=0.0,
        duration=2.0,
        grade_filter="",
        out_path=tmp_path / "slow.mkv",
        speed=0.5,
    )

    cmd = recorder.find("setpts=PTS/0.5")
    assert "setpts=PTS/0.5" in recorder.arg_after(cmd, "-vf")
    af = recorder.arg_after(cmd, "-af")
    assert "atempo=0.5" in af
    assert "apad" not in af, "FFmpeg 8 does not terminate when finite apad follows atempo"
    assert "afade=t=out:st=3.970:d=0.03" in af
    assert cmd.index("-t") < cmd.index("-i"), "source trim must happen before speed filters"


def test_crop_and_range_audio_controls_are_baked_per_segment(
    recorder, tmp_path, landscape_clip
):
    render.extract_segment(
        source=landscape_clip,
        seg_start=0.0,
        duration=1.0,
        grade_filter="",
        out_path=tmp_path / "crop.mkv",
        crop={"x": 10, "y": 12, "width": 200, "height": 100},
        audio_gain_db=-6.0,
    )

    cmd = recorder.find("crop=200:100:10:12")
    assert recorder.arg_after(cmd, "-vf").startswith("crop=200:100:10:12,")
    assert "volume=-6.000dB" in recorder.arg_after(cmd, "-af")


def test_external_audio_is_trimmed_shifted_and_mixed(recorder, tmp_path):
    render.build_final_composite(
        base_path=tmp_path / "base.mp4",
        overlays=[],
        subtitles_path=None,
        out_path=tmp_path / "final.mp4",
        edit_dir=tmp_path,
        audio_tracks=[{
            "file": "music.wav",
            "start_in_output": 1.25,
            "source_start": 0.5,
            "duration": 2.0,
            "gain_db": -12.0,
        }],
    )

    fc = _filter_complex(recorder.find("atrim="))
    assert "atrim=start=0.500000:duration=2.000000" in fc
    assert "asetpts=PTS-STARTPTS+1.250000/TB" in fc
    assert "volume=-12.000dB" in fc
    assert "[outa]" in fc


# -------- Rule 4: overlays are PTS-shifted to their window start ------------


def test_rule4_overlay_pts_shifted_to_window_start(recorder, tmp_path):
    """Without the shift you see the middle of the animation, not its start."""
    render.build_final_composite(
        base_path=tmp_path / "base.mp4",
        overlays=[{"file": "a.mp4", "start_in_output": 2.5, "duration": 3.0}],
        subtitles_path=None,
        out_path=tmp_path / "final.mp4",
        edit_dir=tmp_path,
    )

    fc = _filter_complex(recorder.find("-filter_complex"))
    assert "setpts=PTS-STARTPTS+2.5/TB" in fc, (
        f"overlay frame 0 must be shifted to its window start: {fc}"
    )


def test_rule4_overlay_enable_window_matches_duration(recorder, tmp_path):
    render.build_final_composite(
        base_path=tmp_path / "base.mp4",
        overlays=[{"file": "a.mp4", "start_in_output": 2.5, "duration": 3.0}],
        subtitles_path=None,
        out_path=tmp_path / "final.mp4",
        edit_dir=tmp_path,
    )

    fc = _filter_complex(recorder.find("-filter_complex"))
    assert "between(t,2.500,5.500)" in fc, f"wrong overlay window: {fc}"


# -------- HDR handling (not a numbered rule, but the same failure class) ----


def test_hdr_source_is_tone_mapped(recorder, tmp_path, hdr_clip):
    """HLG/PQ sources downconverted without tone mapping look blown out
    everywhere except the local QuickTime preview."""
    assert render.is_hdr_source(hdr_clip) is True, "fixture is not tagged HLG"

    render.extract_segment(
        source=hdr_clip,
        seg_start=0.0,
        duration=1.0,
        grade_filter="",
        out_path=tmp_path / "seg_00.mp4",
    )

    vf = recorder.arg_after(recorder.find("-vf"), "-vf")
    assert "tonemap=" in vf, f"HDR source not tone-mapped: {vf}"
    assert vf.startswith(render.TONEMAP_CHAIN), (
        f"tone map must lead the chain, before any scaling: {vf}"
    )


def test_sdr_source_is_not_tone_mapped(recorder, tmp_path, landscape_clip):
    assert render.is_hdr_source(landscape_clip) is False

    render.extract_segment(
        source=landscape_clip,
        seg_start=0.0,
        duration=1.0,
        grade_filter="",
        out_path=tmp_path / "seg_00.mp4",
    )

    vf = recorder.arg_after(recorder.find("-vf"), "-vf")
    assert "tonemap" not in vf, "SDR source should not be tone-mapped"


# -------- Grade resolution ---------------------------------------------------


@pytest.mark.parametrize(
    "field,expected",
    [
        (None, ""),
        ("", ""),
        ("auto", "__AUTO__"),
        ("none", ""),
        ("eq=contrast=1.5", "eq=contrast=1.5"),
    ],
)
def test_resolve_grade_filter(field, expected):
    assert render.resolve_grade_filter(field) == expected


def test_resolve_grade_filter_expands_preset_names():
    assert render.resolve_grade_filter("warm_cinematic").startswith("eq=contrast=1.12")


def test_unknown_preset_name_falls_through_as_raw_filter():
    """A typo must not silently drop the grade — it is passed to ffmpeg, which
    fails loudly, rather than being swallowed."""
    assert render.resolve_grade_filter("nosuchpreset") == "nosuchpreset"
