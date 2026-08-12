"""The output canvas is what makes the lossless concat safe.

Rule 2 concatenates with `-c copy`. The concat demuxer does not reconcile
mismatched resolutions or frame rates — it emits a file that plays back wrong
instead of failing. So every segment has to be pinned to one canvas before it
reaches the encoder, and that pinning needs tests of its own.
"""

from __future__ import annotations

import pytest
import render

# -------- Canvas derivation --------------------------------------------------


def test_landscape_source_gives_a_landscape_canvas(edit_dir, landscape_clip):
    edl = {
        "sources": {"A": str(landscape_clip)},
        "ranges": [{"source": "A", "start": 0.0, "end": 1.0}],
    }
    w, h, _ = render.resolve_output_spec(edl, edit_dir)
    assert (w, h) == (1920, 1080)


def test_portrait_source_gives_a_portrait_canvas(edit_dir, portrait_clip):
    edl = {
        "sources": {"P": str(portrait_clip)},
        "ranges": [{"source": "P", "start": 0.0, "end": 1.0}],
    }
    w, h, _ = render.resolve_output_spec(edl, edit_dir)
    assert (w, h) == (1080, 1920)


def test_fps_follows_the_source_by_default(edit_dir, landscape_clip):
    """A 30fps screen recording conformed to 24fps judders. The old hardcoded
    `-r 24` did exactly that, silently."""
    edl = {
        "sources": {"A": str(landscape_clip)},
        "ranges": [{"source": "A", "start": 0.0, "end": 1.0}],
    }
    _, _, fps = render.resolve_output_spec(edl, edit_dir)
    assert fps == 30


def test_fractional_ntsc_fps_is_not_rounded():
    fps = render.parse_fps("30000/1001")
    assert str(fps) == "30000/1001"
    assert float(fps) == pytest.approx(29.97002997)


def test_ntsc_mov_timescale_stays_exact_without_exceeding_the_safe_mux_range():
    fps = render.parse_fps("30000/1001")
    timescale = render.video_track_timescale(fps)
    assert timescale == fps.numerator
    assert render.video_track_timescale(render.parse_fps(24)) == 12_288


def test_edl_output_block_overrides_everything(edit_dir, landscape_clip):
    edl = {
        "sources": {"A": str(landscape_clip)},
        "ranges": [{"source": "A", "start": 0.0, "end": 1.0}],
        "output": {"width": 1080, "height": 1080, "fps": 25},
    }
    assert render.resolve_output_spec(edl, edit_dir) == (1080, 1080, 25)


def test_partial_output_block_fills_the_rest_from_the_source(edit_dir, landscape_clip):
    edl = {
        "sources": {"A": str(landscape_clip)},
        "ranges": [{"source": "A", "start": 0.0, "end": 1.0}],
        "output": {"fps": 60},
    }
    assert render.resolve_output_spec(edl, edit_dir) == (1920, 1080, 60)


def test_unreadable_source_falls_back_to_1080p24(edit_dir):
    edl = {
        "sources": {"A": "/nonexistent/nope.mp4"},
        "ranges": [{"source": "A", "start": 0.0, "end": 1.0}],
    }
    assert render.resolve_output_spec(edl, edit_dir) == (1920, 1080, render.DEFAULT_FPS)


def test_draft_shrinks_the_canvas_but_keeps_aspect(edit_dir, portrait_clip):
    edl = {
        "sources": {"P": str(portrait_clip)},
        "ranges": [{"source": "P", "start": 0.0, "end": 1.0}],
    }
    w, h, _ = render.resolve_output_spec(edl, edit_dir, draft=True)
    assert max(w, h) == 1280
    assert h > w, "draft must not flip a portrait edit to landscape"
    assert w / h == pytest.approx(1080 / 1920, abs=0.01)


@pytest.mark.parametrize(
    "size,expected",
    [
        ((1920, 1080), (1280, 720)),
        ((1080, 1920), (720, 1280)),
        ((1280, 720), (1280, 720)),   # already small enough — untouched
        ((640, 360), (640, 360)),
        ((3840, 2160), (1280, 720)),
    ],
)
def test_draft_canvas_scaling(size, expected):
    assert render.scale_canvas_for_draft(*size) == expected


def test_canvas_dimensions_are_always_even(edit_dir, landscape_clip):
    """yuv420p cannot encode odd dimensions — an odd canvas is a hard failure."""
    edl = {
        "sources": {"A": str(landscape_clip)},
        "ranges": [{"source": "A", "start": 0.0, "end": 1.0}],
        "output": {"width": 1081, "height": 607},
    }
    w, h, _ = render.resolve_output_spec(edl, edit_dir)
    assert w % 2 == 0 and h % 2 == 0


# -------- Scale filter shape -------------------------------------------------


def test_scale_filter_fits_and_pads_rather_than_stretching():
    f = render.build_scale_filter(1920, 1080)
    assert "force_original_aspect_ratio=decrease" in f, (
        "a source with a different aspect must be letterboxed, not distorted"
    )
    assert "pad=1920:1080" in f, "output must fill the canvas exactly"
    assert f.endswith("setsar=1"), "a non-1 SAR survives concat and skews playback"


def test_scale_filter_is_a_no_op_for_matching_aspect(recorder, tmp_path, landscape_clip):
    """The common single-orientation case must not gain black bars."""
    render.extract_segment(
        source=landscape_clip,
        seg_start=0.0,
        duration=1.0,
        grade_filter="",
        out_path=tmp_path / "seg.mp4",
        canvas=(1920, 1080),
        fps=30,
    )
    vf = recorder.arg_after(recorder.find("-vf"), "-vf")
    assert "scale=1920:1080:force_original_aspect_ratio=decrease" in vf


def test_extract_uses_the_requested_fps(recorder, tmp_path, landscape_clip):
    render.extract_segment(
        source=landscape_clip,
        seg_start=0.0,
        duration=1.0,
        grade_filter="",
        out_path=tmp_path / "seg.mp4",
        canvas=(1920, 1080),
        fps=30,
    )
    cmd = recorder.find("libx264")
    assert recorder.arg_after(cmd, "-r") == "30"


def test_grade_filter_runs_after_the_scale(recorder, tmp_path, landscape_clip):
    """Grading after the downscale is cheaper and matches what the QC preview
    shows; grading before it would analyze different pixels than ship."""
    render.extract_segment(
        source=landscape_clip,
        seg_start=0.0,
        duration=1.0,
        grade_filter="eq=contrast=1.05",
        out_path=tmp_path / "seg.mp4",
        canvas=(1920, 1080),
        fps=30,
    )
    vf = recorder.arg_after(recorder.find("-vf"), "-vf")
    assert vf.index("scale=") < vf.index("eq=contrast=1.05")


# -------- Silent sources -----------------------------------------------------


def test_silent_source_gets_a_generated_audio_track(recorder, tmp_path, silent_clip):
    """B-roll with no audio used to abort the render at `-map 0:a`."""
    assert render.has_audio_stream(silent_clip) is False

    render.extract_segment(
        source=silent_clip,
        seg_start=0.0,
        duration=1.0,
        grade_filter="",
        out_path=tmp_path / "seg.mp4",
        canvas=(1920, 1080),
        fps=30,
    )
    cmd = recorder.find("anullsrc")
    assert "1:a:0" in cmd, "the generated silence must be the mapped audio track"


def test_source_with_audio_maps_its_own_track(recorder, tmp_path, landscape_clip):
    assert render.has_audio_stream(landscape_clip) is True

    render.extract_segment(
        source=landscape_clip,
        seg_start=0.0,
        duration=1.0,
        grade_filter="",
        out_path=tmp_path / "seg.mp4",
        canvas=(1920, 1080),
        fps=30,
    )
    cmd = recorder.find("libx264")
    assert "anullsrc" not in " ".join(cmd)
    assert "0:a:0" in cmd
    assert recorder.arg_after(cmd, "-ac") == "2"
