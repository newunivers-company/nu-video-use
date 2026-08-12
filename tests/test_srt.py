"""Hard Rule 5: master SRT times live on the OUTPUT timeline.

`output_time = word.start - segment_start + segment_offset`

Get this wrong and every caption after the first cut drifts. The video still
renders, still plays, and the drift grows silently with each segment — which
is why it needs a test rather than an eyeball.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import render
from conftest import make_transcript


def parse_srt(path: Path) -> list[tuple[float, float, str]]:
    """Parse an SRT into (start_s, end_s, text) tuples."""

    def to_seconds(stamp: str) -> float:
        h, m, rest = stamp.split(":")
        s, ms = rest.split(",")
        return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0

    cues: list[tuple[float, float, str]] = []
    blocks = [b for b in path.read_text(encoding="utf-8").split("\n\n") if b.strip()]
    for block in blocks:
        lines = [ln for ln in block.splitlines() if ln.strip()]
        if len(lines) < 3:
            continue
        m = re.match(r"(\S+) --> (\S+)", lines[1])
        assert m, f"malformed timing line: {lines[1]}"
        cues.append((to_seconds(m.group(1)), to_seconds(m.group(2)), " ".join(lines[2:])))
    return cues


@pytest.fixture
def two_segment_project(edit_dir):
    """Two sources, one segment each, with words at known absolute times.

    A     : words at 10.0-10.4 and 10.5-10.9   (segment 10.0-12.0, 2.0s long)
    B     : words at 30.0-30.4 and 30.5-30.9   (segment 30.0-32.0)
    Output: segment A occupies 0.0-2.0, segment B occupies 2.0-4.0
    """
    make_transcript(
        [("Alpha", 10.0, 10.4), ("Bravo", 10.5, 10.9)],
        edit_dir / "transcripts" / "A.json",
    )
    make_transcript(
        [("Charlie", 30.0, 30.4), ("Delta", 30.5, 30.9)],
        edit_dir / "transcripts" / "B.json",
    )
    edl = {
        "version": 1,
        "sources": {"A": "/nonexistent/A.mp4", "B": "/nonexistent/B.mp4"},
        "ranges": [
            {"source": "A", "start": 10.0, "end": 12.0},
            {"source": "B", "start": 30.0, "end": 32.0},
        ],
    }
    return edl, edit_dir


def test_rule5_second_segment_offsets_onto_output_timeline(two_segment_project):
    edl, edit_dir = two_segment_project
    out = edit_dir / "master.srt"
    render.build_master_srt(edl, edit_dir, out)

    cues = parse_srt(out)
    assert len(cues) == 2, f"expected one 2-word chunk per segment, got {cues}"

    # Segment A: word at absolute 10.0 → output 0.0
    assert cues[0][0] == pytest.approx(0.0, abs=0.01)
    assert cues[0][2] == "ALPHA BRAVO"

    # Segment B: word at absolute 30.0, segment starts at 30.0, offset 2.0s
    # → output 2.0. NOT 30.0, and NOT 0.0.
    assert cues[1][0] == pytest.approx(2.0, abs=0.01), (
        "second segment's captions must be shifted by the running output offset"
    )
    assert cues[1][2] == "CHARLIE DELTA"


def test_rule5_offset_advances_even_when_a_transcript_is_missing(edit_dir):
    """A source without a transcript must still consume its slot on the output
    timeline, or every later caption slides early by that segment's length."""
    make_transcript(
        [("Later", 5.0, 5.4), ("Words", 5.5, 5.9)],
        edit_dir / "transcripts" / "B.json",
    )
    edl = {
        "allow_untranscribed": True,
        "sources": {"A": "/nonexistent/A.mp4", "B": "/nonexistent/B.mp4"},
        "ranges": [
            {"source": "A", "start": 0.0, "end": 3.0},   # no transcript on disk
            {"source": "B", "start": 5.0, "end": 8.0},
        ],
    }
    out = edit_dir / "master.srt"
    render.build_master_srt(edl, edit_dir, out)

    cues = parse_srt(out)
    assert len(cues) == 1
    assert cues[0][0] == pytest.approx(3.0, abs=0.01), (
        "captions after an untranscribed segment must start at 3.0s, not 0.0s"
    )


def test_words_outside_the_cut_range_are_dropped(edit_dir):
    """Words the editor cut out must not reappear as captions."""
    make_transcript(
        [("Keep", 5.0, 5.4), ("This", 5.5, 5.9), ("DropMe", 9.0, 9.5)],
        edit_dir / "transcripts" / "A.json",
    )
    edl = {
        "sources": {"A": "/nonexistent/A.mp4"},
        "ranges": [{"source": "A", "start": 5.0, "end": 6.0}],
    }
    out = edit_dir / "master.srt"
    render.build_master_srt(edl, edit_dir, out)

    text = out.read_text(encoding="utf-8")
    assert "KEEP THIS" in text
    assert "DROPME" not in text


def test_chunks_are_two_words_uppercase(edit_dir):
    make_transcript(
        [("one", 0.0, 0.2), ("two", 0.3, 0.5), ("three", 0.6, 0.8), ("four", 0.9, 1.1)],
        edit_dir / "transcripts" / "A.json",
    )
    edl = {
        "sources": {"A": "/nonexistent/A.mp4"},
        "ranges": [{"source": "A", "start": 0.0, "end": 2.0}],
    }
    out = edit_dir / "master.srt"
    render.build_master_srt(edl, edit_dir, out)

    cues = parse_srt(out)
    assert [c[2] for c in cues] == ["ONE TWO", "THREE FOUR"]


def test_chunk_breaks_early_on_punctuation(edit_dir):
    """A sentence boundary mid-chunk reads badly on screen — break there."""
    make_transcript(
        [("Stop.", 0.0, 0.2), ("New", 0.3, 0.5), ("line", 0.6, 0.8)],
        edit_dir / "transcripts" / "A.json",
    )
    edl = {
        "sources": {"A": "/nonexistent/A.mp4"},
        "ranges": [{"source": "A", "start": 0.0, "end": 2.0}],
    }
    out = edit_dir / "master.srt"
    render.build_master_srt(edl, edit_dir, out)

    cues = parse_srt(out)
    assert cues[0][2] == "STOP."
    assert cues[1][2] == "NEW LINE"


@pytest.mark.parametrize(
    ("tokens", "expected"),
    [
        (["今日", "は", "いい", "天気", "です", "。"], "今日はいい天気です。"),
        (["今", "天", "天", "气", "很", "好", "。"], "今天天气很好。"),
        (["오늘은", "날씨가", "좋습니다", "."], "오늘은 날씨가 좋습니다."),
        (["AI", "モデル", "を", "使う", "。"], "AIモデルを使う。"),
    ],
)
def test_cjk_caption_spacing_is_script_aware(edit_dir, tokens, expected):
    make_transcript(
        [(token, index * 0.2, index * 0.2 + 0.15) for index, token in enumerate(tokens)],
        edit_dir / "transcripts" / "A.json",
    )
    edl = {
        "sources": {"A": "/nonexistent/A.mp4"},
        "ranges": [{"source": "A", "start": 0.0, "end": 3.0}],
        "subtitle_style": {"max_words": 20, "max_chars": 40},
    }
    out = edit_dir / "master.srt"

    render.build_master_srt(edl, edit_dir, out)

    assert parse_srt(out)[0][2] == expected


def test_cue_times_are_monotonic_and_non_degenerate(two_segment_project):
    edl, edit_dir = two_segment_project
    out = edit_dir / "master.srt"
    render.build_master_srt(edl, edit_dir, out)

    cues = parse_srt(out)
    for start, end, text in cues:
        assert end > start, f"zero/negative-length cue: {text}"
    starts = [c[0] for c in cues]
    assert starts == sorted(starts), "cues must be ordered on the output timeline"


def test_caption_times_follow_range_speed(edit_dir):
    make_transcript(
        [("Slow", 0.5, 1.0), ("Words", 1.2, 1.6), ("Next", 3.0, 3.4)],
        edit_dir / "transcripts" / "A.json",
    )
    edl = {
        "sources": {"A": "/nonexistent/A.mp4"},
        "ranges": [
            {"source": "A", "start": 0.0, "end": 2.0, "speed": 0.5},
            {"source": "A", "start": 3.0, "end": 4.0},
        ],
    }
    out = edit_dir / "master.srt"
    render.build_master_srt(edl, edit_dir, out)

    cues = parse_srt(out)
    assert cues[0][0] == pytest.approx(1.0, abs=0.01)
    assert cues[0][1] == pytest.approx(3.2, abs=0.01)
    assert cues[1][0] == pytest.approx(4.0, abs=0.01)


def test_caption_offsets_and_tail_follow_crossfade_overlap(edit_dir):
    make_transcript(
        [("First", 1.2, 1.5), ("Tail", 1.6, 1.9)],
        edit_dir / "transcripts" / "A.json",
    )
    make_transcript(
        [("Second", 0.0, 0.3), ("Starts", 0.4, 0.7)],
        edit_dir / "transcripts" / "B.json",
    )
    edl = {
        "sources": {"A": "/nonexistent/A.mp4", "B": "/nonexistent/B.mp4"},
        "ranges": [
            {
                "source": "A", "start": 0.0, "end": 2.0,
                "transition": {"type": "crossfade", "duration": 0.25},
            },
            {"source": "B", "start": 0.0, "end": 1.0},
        ],
    }
    out = edit_dir / "master.srt"
    render.build_master_srt(edl, edit_dir, out)

    cues = parse_srt(out)
    assert cues[0][1] == pytest.approx(1.75, abs=0.01)
    assert cues[1][0] == pytest.approx(1.75, abs=0.01)
