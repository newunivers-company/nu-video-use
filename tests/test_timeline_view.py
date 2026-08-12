"""The visual drill-down tool, including the project-level `--edl` view.

`--edl` is what the self-eval pass uses to check every cut in one look, so it
has to survive the messy cases: a missing source, a zero-length tail, a single
segment with no cuts at all.
"""

from __future__ import annotations

import json
import subprocess
import sys

import pytest
import timeline_view as tv
from conftest import HELPERS, make_transcript
from PIL import Image

pytestmark = pytest.mark.e2e


# -------- Segment flattening -------------------------------------------------


def test_load_edl_segments_accumulates_output_offsets(tmp_path):
    edl = {
        "sources": {"A": "/x/a.mp4", "B": "/x/b.mp4"},
        "ranges": [
            {"source": "A", "start": 10.0, "end": 12.5, "beat": "HOOK"},
            {"source": "B", "start": 30.0, "end": 31.0, "beat": "CTA"},
        ],
    }
    segs = tv.load_edl_segments(edl, tmp_path)

    assert [s["duration"] for s in segs] == [2.5, 1.0]
    assert [s["offset"] for s in segs] == [0.0, 2.5]
    assert segs[0]["beat"] == "HOOK"


def test_load_edl_segments_resolves_relative_source_paths(tmp_path):
    edl = {
        "sources": {"A": "media/a.mp4"},
        "ranges": [{"source": "A", "start": 0.0, "end": 1.0}],
    }
    segs = tv.load_edl_segments(edl, tmp_path)
    assert segs[0]["source_path"] == (tmp_path / "media" / "a.mp4").resolve()


def test_load_edl_segments_overlaps_crossfade_offsets(tmp_path):
    edl = {
        "sources": {"A": "/x/a.mp4", "B": "/x/b.mp4"},
        "ranges": [
            {
                "source": "A", "start": 0.0, "end": 2.0,
                "transition": {"type": "crossfade", "duration": 0.25},
            },
            {"source": "B", "start": 0.0, "end": 1.0},
        ],
    }
    segs = tv.load_edl_segments(edl, tmp_path)
    assert segs[0]["transition_after"] == pytest.approx(0.25)
    assert segs[1]["offset"] == pytest.approx(1.75)


# -------- Project view -------------------------------------------------------


@pytest.fixture
def three_segment_edl(edit_dir, landscape_clip, landscape_clip_b):
    edl = {
        "allow_untranscribed": True,
        "sources": {"A": str(landscape_clip), "B": str(landscape_clip_b)},
        "ranges": [
            {"source": "A", "start": 0.0, "end": 2.0, "beat": "HOOK"},
            {"source": "B", "start": 1.0, "end": 2.5, "beat": "PROBLEM"},
            {"source": "A", "start": 3.0, "end": 4.0, "beat": "CTA"},
        ],
        "grade": "none",
    }
    path = edit_dir / "edl.json"
    path.write_text(json.dumps(edl), encoding="utf-8")
    return edl, path, edit_dir


def test_edl_view_renders_every_cut_boundary(three_segment_edl):
    edl, _, edit_dir = three_segment_edl
    out = edit_dir / "verify" / "edl_timeline.png"

    tv.render_edl_timeline(edl, edit_dir, out)

    assert out.exists()
    with Image.open(out) as img:
        assert img.width == 1920
        # head + 2 cuts + tail must all fit; a collapsed layout would be tiny
        assert img.height > 250, f"suspiciously short canvas: {img.height}"


def test_edl_view_reads_the_rendered_output_when_given_one(
    three_segment_edl, landscape_clip
):
    """Self-eval has to inspect the file that shipped, not the plan."""
    edl, edl_path, edit_dir = three_segment_edl

    from conftest import run_render

    final = edit_dir / "final.mp4"
    proc = run_render(edl_path, final, "--draft", "--no-loudnorm")
    assert proc.returncode == 0, proc.stderr

    out = edit_dir / "verify" / "rendered_timeline.png"
    tv.render_edl_timeline(edl, edit_dir, out, rendered=final)

    assert out.exists()
    with Image.open(out) as img:
        assert img.width == 1920


def test_edl_view_survives_a_missing_source(edit_dir):
    """A source that moved must degrade to a placeholder panel, not abort the
    self-eval pass mid-render."""
    edl = {
        "sources": {"GONE": "/nonexistent/missing.mp4"},
        "ranges": [
            {"source": "GONE", "start": 0.0, "end": 1.0},
            {"source": "GONE", "start": 2.0, "end": 3.0},
        ],
    }
    out = edit_dir / "verify" / "missing.png"
    tv.render_edl_timeline(edl, edit_dir, out)

    assert out.exists(), "render must still produce an image"


def test_edl_view_handles_a_single_segment_with_no_cuts(edit_dir, landscape_clip):
    edl = {
        "sources": {"A": str(landscape_clip)},
        "ranges": [{"source": "A", "start": 0.0, "end": 2.0}],
    }
    out = edit_dir / "verify" / "single.png"
    tv.render_edl_timeline(edl, edit_dir, out)

    assert out.exists()


def test_grab_frame_clamps_past_duration_to_last_decodable_pts(tmp_path, landscape_clip):
    limit = tv.frame_sample_limit(landscape_clip)
    assert limit is not None and limit > 0

    out = tmp_path / "tail.jpg"
    result = tv.grab_frame(landscape_clip, limit + 10.0, out)

    assert result == out
    assert out.is_file() and out.stat().st_size > 0


def test_edl_view_rejects_an_empty_edl(edit_dir):
    with pytest.raises(SystemExit):
        tv.render_edl_timeline({"sources": {}, "ranges": []}, edit_dir, edit_dir / "x.png")


def test_edl_cli_writes_a_default_path(three_segment_edl):
    _, edl_path, edit_dir = three_segment_edl
    proc = subprocess.run(
        [sys.executable, str(HELPERS / "timeline_view.py"), "--edl", str(edl_path)],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert (edit_dir / "verify" / "edl_timeline.png").exists()


def test_edl_cli_errors_on_a_missing_rendered_file(three_segment_edl):
    _, edl_path, edit_dir = three_segment_edl
    proc = subprocess.run(
        [sys.executable, str(HELPERS / "timeline_view.py"),
         "--edl", str(edl_path), "--rendered", str(edit_dir / "nope.mp4")],
        capture_output=True, text=True,
    )
    assert proc.returncode != 0
    assert "not found" in (proc.stdout + proc.stderr).lower()


# -------- Range mode ---------------------------------------------------------


def test_range_mode_composites_filmstrip_and_waveform(edit_dir, landscape_clip):
    make_transcript(
        [("hello", 0.2, 0.6), ("world", 1.5, 2.0)],
        edit_dir / "transcripts" / "land.json",
    )
    out = edit_dir / "verify" / "range.png"

    tv.render_timeline(
        video=landscape_clip,
        start=0.0,
        end=3.0,
        out_path=out,
        n_frames=6,
        transcript=edit_dir / "transcripts" / "land.json",
    )

    assert out.exists()
    with Image.open(out) as img:
        assert img.width >= 1400


def test_envelope_is_normalized_and_finite(landscape_clip):
    env = tv.compute_envelope(landscape_clip, 0.0, 2.0, samples=500)
    assert len(env) == 500
    assert env.min() >= 0.0
    assert env.max() <= 1.0 + 1e-6


def test_envelope_on_a_silent_source_is_flat(silent_clip):
    env = tv.compute_envelope(silent_clip, 0.0, 2.0, samples=200)
    assert len(env) == 200
    assert float(env.max()) == pytest.approx(0.0, abs=1e-6)


def test_silence_detection_finds_the_gap():
    words = [
        {"type": "word", "start": 0.0, "end": 0.4},
        {"type": "word", "start": 2.0, "end": 2.4},
    ]
    gaps = tv.find_silences(words, 0.0, 3.0, threshold=0.4)
    assert (0.4, 2.0) in gaps, gaps
