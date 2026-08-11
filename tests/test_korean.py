"""Korean (and CJK generally) caption support.

Two failure modes this guards against, both of which produce a file that
renders successfully and looks broken:

  1. Helvetica has no Hangul coverage, so captions burn in as tofu boxes.
  2. Two Korean 어절 are far wider on screen than two English words, so the
     shipped 2-word rule overflows the frame.

The Latin path must come through all of this byte-identical — the English
launch-video style is what ships today and is not up for renegotiation.
"""

from __future__ import annotations

import json

import pytest

import render
from conftest import make_transcript
from test_srt import parse_srt


KOREAN = [
    ("안녕하세요", 0.0, 0.5),
    ("반갑습니다", 0.6, 1.1),
    ("여러분", 1.2, 1.6),
    ("오늘은", 1.7, 2.1),
    ("영상편집에", 2.2, 2.8),
    ("대해서", 2.9, 3.3),
]

ENGLISH = [
    ("Ninety", 0.0, 0.4),
    ("percent", 0.5, 0.9),
    ("of", 1.0, 1.2),
    ("what", 1.3, 1.6),
]


# -------- Script detection ---------------------------------------------------


@pytest.mark.parametrize(
    "text,expected",
    [
        ("안녕하세요 반갑습니다", "cjk"),
        ("Ninety percent of what a web agent does", "latin"),
        ("", "latin"),
        ("12345 !@#$%", "latin"),
        ("こんにちは皆さん", "cjk"),
        ("我们今天讨论视频编辑", "cjk"),
        # A borrowed word or product name must not flip an English edit.
        ("We shipped it in Seoul 서울 last week for the team", "latin"),
        # A Korean sentence with an embedded English product name stays CJK.
        ("오늘은 video-use 라는 도구를 소개합니다", "cjk"),
    ],
)
def test_detect_script(text, expected):
    assert render.detect_script(text) == expected


# -------- Font resolution ----------------------------------------------------


def test_latin_keeps_the_shipped_font():
    assert render.resolve_subtitle_font("latin") == "Helvetica"


def test_cjk_resolves_to_an_installed_korean_family():
    family = render.resolve_subtitle_font("cjk")
    assert family != "Helvetica", "Helvetica cannot render Hangul"
    assert isinstance(family, str) and family


def test_cjk_font_resolution_survives_missing_fontconfig(monkeypatch):
    """macOS ships no fontconfig — the family name must still be plausible."""
    monkeypatch.setattr(render, "_installed_families", lambda lang=None: set())
    family = render.resolve_subtitle_font("cjk")
    assert family in set(render.PLATFORM_CJK_FALLBACK.values()) | {"Noto Sans CJK KR"}


def test_installed_families_returns_empty_when_fc_list_is_absent(monkeypatch):
    def boom(*a, **kw):
        raise FileNotFoundError("fc-list")

    monkeypatch.setattr(render.subprocess, "run", boom)
    assert render._installed_families("ko") == set()


# -------- Style resolution ---------------------------------------------------


def test_latin_style_defaults_are_the_shipped_ones():
    style = render.resolve_subtitle_style("latin")
    assert style["case"] == "upper"
    assert style["max_words"] == 2
    assert style["margin_v"] == 90
    assert style["font"] == "Helvetica"


def test_cjk_style_uses_a_character_budget_and_natural_case():
    style = render.resolve_subtitle_style("cjk")
    assert style["case"] == "none", "uppercasing is meaningless for Hangul"
    assert style["max_chars"] == 14, "Korean broadcast practice caps ~13-16 per line"
    assert style["max_words"] > 2


def test_edl_overrides_beat_the_script_defaults():
    style = render.resolve_subtitle_style(
        "cjk", {"max_chars": 20, "font": "NanumGothic", "margin_v": 120}
    )
    assert style["max_chars"] == 20
    assert style["font"] == "NanumGothic"
    assert style["margin_v"] == 120
    assert style["case"] == "none", "unspecified keys keep the script default"


def test_none_valued_overrides_are_ignored():
    style = render.resolve_subtitle_style("cjk", {"font": None, "max_chars": None})
    assert style["font"] != "Helvetica"
    assert style["max_chars"] == 14


def test_force_style_carries_the_font_and_safe_zone_margin():
    fs = render.build_force_style(render.resolve_subtitle_style("cjk"))
    assert "MarginV=90" in fs, "the safe-zone rule applies to every script"
    assert "FontName=" in fs
    assert "Helvetica" not in fs


def test_latin_force_style_matches_the_shipped_constant():
    fs = render.build_force_style(render.resolve_subtitle_style("latin"))
    assert fs == render.SUB_FORCE_STYLE, (
        "the English style must be unchanged from what ships today"
    )


# -------- Chunking -----------------------------------------------------------


def _words(spec):
    return [w for w in make_transcript(spec)["words"] if w["type"] != "spacing"]


def test_korean_chunks_respect_the_character_budget():
    chunks = render._chunk_words(_words(KOREAN), max_words=4, max_chars=14)
    for chunk in chunks:
        line = " ".join(w["text"] for w in chunk)
        assert len(line) <= 14, f"caption line too wide: {line!r} ({len(line)})"


def test_korean_chunks_are_not_one_word_per_cue():
    """A character budget must not collapse into single-word flicker."""
    chunks = render._chunk_words(_words(KOREAN), max_words=4, max_chars=14)
    assert max(len(c) for c in chunks) >= 2


def test_english_chunking_is_still_two_words():
    chunks = render._chunk_words(_words(ENGLISH), max_words=2, max_chars=28)
    assert [len(c) for c in chunks] == [2, 2]


def test_chunking_still_breaks_on_punctuation():
    chunks = render._chunk_words(
        _words([("끝.", 0.0, 0.3), ("다음", 0.4, 0.7), ("문장", 0.8, 1.1)]),
        max_words=4, max_chars=14,
    )
    assert [w["text"] for w in chunks[0]] == ["끝."]


def test_a_single_overlong_word_still_emits_a_cue():
    chunks = render._chunk_words(
        _words([("가" * 30, 0.0, 1.0)]), max_words=4, max_chars=14
    )
    assert len(chunks) == 1, "a word longer than the budget must not vanish"


# -------- End-to-end SRT -----------------------------------------------------


@pytest.fixture
def korean_project(edit_dir):
    make_transcript(KOREAN, edit_dir / "transcripts" / "KR.json")
    edl = {
        "sources": {"KR": "/nonexistent/kr.mp4"},
        "ranges": [{"source": "KR", "start": 0.0, "end": 4.0}],
    }
    return edl, edit_dir


def test_korean_srt_is_not_uppercased_and_keeps_its_text(korean_project):
    edl, edit_dir = korean_project
    out = edit_dir / "master.srt"
    style = render.build_master_srt(edl, edit_dir, out)

    assert style["script"] == "cjk"
    body = out.read_text(encoding="utf-8")
    assert "안녕하세요" in body
    for line, _, _ in [(c[2], c[0], c[1]) for c in parse_srt(out)]:
        assert len(line) <= 14


def test_korean_srt_still_uses_output_timeline_offsets(edit_dir):
    """Hard Rule 5 does not get a pass for being in another language."""
    make_transcript(KOREAN, edit_dir / "transcripts" / "KR.json")
    edl = {
        "sources": {"KR": "/nonexistent/kr.mp4"},
        "ranges": [
            {"source": "KR", "start": 0.0, "end": 2.0},
            {"source": "KR", "start": 2.0, "end": 4.0},
        ],
    }
    out = edit_dir / "master.srt"
    render.build_master_srt(edl, edit_dir, out)

    cues = parse_srt(out)
    assert cues[0][0] == pytest.approx(0.0, abs=0.05)
    assert any(c[0] >= 2.0 for c in cues), "second segment never got its offset"


def test_english_srt_output_is_unchanged(edit_dir):
    """Regression fence around the shipped English behavior."""
    make_transcript(ENGLISH, edit_dir / "transcripts" / "EN.json")
    edl = {
        "sources": {"EN": "/nonexistent/en.mp4"},
        "ranges": [{"source": "EN", "start": 0.0, "end": 2.0}],
    }
    out = edit_dir / "master.srt"
    style = render.build_master_srt(edl, edit_dir, out)

    assert style["script"] == "latin"
    assert [c[2] for c in parse_srt(out)] == ["NINETY PERCENT", "OF WHAT"]


def test_force_style_for_an_existing_korean_srt(edit_dir):
    """EDLs that point at a hand-written SRT still need a font that covers it."""
    srt = edit_dir / "hand.srt"
    srt.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\n안녕하세요 반갑습니다\n\n",
        encoding="utf-8",
    )
    fs = render.force_style_for_srt(srt)
    assert "Helvetica" not in fs


def test_force_style_for_an_existing_english_srt(edit_dir):
    srt = edit_dir / "hand.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nHELLO WORLD\n\n", encoding="utf-8")
    assert render.force_style_for_srt(srt) == render.SUB_FORCE_STYLE


def test_force_style_falls_back_when_the_srt_is_unreadable(edit_dir):
    assert render.force_style_for_srt(edit_dir / "nope.srt") == render.SUB_FORCE_STYLE


# -------- Rendered output ----------------------------------------------------


@pytest.mark.e2e
def test_korean_subtitles_burn_in(edit_dir, landscape_clip):
    from conftest import probe_duration, run_render, write_edl

    make_transcript(KOREAN, edit_dir / "transcripts" / "land.json")
    edl = write_edl(edit_dir, {
        "sources": {"land": str(landscape_clip)},
        # Last word ends at 3.3s; retain the maximum allowed 200ms cut padding.
        "ranges": [{"source": "land", "start": 0.0, "end": 3.5}],
        "grade": "none",
    })
    out = edit_dir / "final.mp4"

    proc = run_render(edl, out, "--draft", "--no-loudnorm", "--build-subtitles")
    assert proc.returncode == 0, proc.stderr
    assert "script: cjk" in proc.stdout, proc.stdout
    assert out.exists() and probe_duration(out) == pytest.approx(3.5, abs=0.25)


@pytest.mark.e2e
def test_timeline_view_renders_korean_word_labels(edit_dir, landscape_clip):
    """The drill-down view is most needed on footage you cannot skim — it must
    not degrade to tofu boxes there."""
    import timeline_view as tv

    tr = edit_dir / "transcripts" / "land.json"
    make_transcript(KOREAN, tr)
    out = edit_dir / "verify" / "kr.png"

    tv.render_timeline(
        video=landscape_clip, start=0.0, end=4.0,
        out_path=out, n_frames=4, transcript=tr,
    )
    assert out.exists()


def test_has_cjk_detection():
    import timeline_view as tv

    assert tv.has_cjk("안녕하세요") is True
    assert tv.has_cjk("hello world") is False
