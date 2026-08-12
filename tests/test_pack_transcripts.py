"""`takes_packed.md` is the LLM's primary reading view of the footage.

If phrase grouping breaks, the editor sub-agent picks cuts from wrong time
ranges — and the resulting EDL looks perfectly plausible. There is no visual
signal that anything went wrong until you watch the render.
"""

from __future__ import annotations

import pack_transcripts as pt
import pytest
import transcript_cache
from conftest import make_transcript


def phrases_of(spec, silence_threshold: float = 0.5):
    return pt.group_into_phrases(make_transcript(spec)["words"], silence_threshold)


# -------- Phrase grouping ----------------------------------------------------


def test_short_gaps_stay_in_one_phrase():
    phrases = phrases_of([("one", 0.0, 0.3), ("two", 0.4, 0.7), ("three", 0.8, 1.1)])
    assert len(phrases) == 1
    assert phrases[0]["text"] == "one two three"
    assert phrases[0]["start"] == pytest.approx(0.0)
    assert phrases[0]["end"] == pytest.approx(1.1)


def test_long_silence_breaks_the_phrase():
    phrases = phrases_of([("before", 0.0, 0.3), ("after", 2.0, 2.3)])
    assert len(phrases) == 2, "a 1.7s gap must split the phrase"
    assert phrases[0]["text"] == "before"
    assert phrases[1]["text"] == "after"
    assert phrases[1]["start"] == pytest.approx(2.0)


def test_gap_exactly_at_threshold_breaks():
    """Boundary condition — the rule is >= threshold, not > threshold."""
    phrases = phrases_of([("a", 0.0, 0.5), ("b", 1.0, 1.5)], silence_threshold=0.5)
    assert len(phrases) == 2


def test_speaker_change_breaks_the_phrase_even_without_a_gap():
    """Interview footage cuts on speaker handoffs; the packed view has to show
    them as separate phrases or the editor cannot address them."""
    phrases = phrases_of(
        [("hello", 0.0, 0.3, "speaker_0"), ("hi", 0.35, 0.6, "speaker_1")]
    )
    assert len(phrases) == 2
    assert phrases[0]["speaker_id"] == "speaker_0"
    assert phrases[1]["speaker_id"] == "speaker_1"


def test_audio_events_are_preserved_and_parenthesized():
    """`(laughs)` marks a beat — Cut craft says extend past it, so it has to
    survive into the packed view."""
    phrases = phrases_of([("funny", 0.0, 0.4), ("(laughs)", 0.5, 1.0)])
    assert "(laughs)" in phrases[0]["text"]


def test_punctuation_spacing_is_normalized():
    phrases = phrases_of([("Hello", 0.0, 0.3), (",", 0.3, 0.31), ("world", 0.35, 0.6)])
    assert phrases[0]["text"] == "Hello, world"


def test_empty_transcript_produces_no_phrases():
    assert pt.group_into_phrases([], 0.5) == []


# -------- Script-aware token joining -----------------------------------------


def test_chinese_tokens_join_without_spaces():
    """CJK ASR emits one 'word' per character. Joining with spaces turns
    老公我来看你了 into 老 公 我 来 看 你 了 — the LLM reads this file to pick cuts."""
    phrases = phrases_of([(c, i * 0.2, i * 0.2 + 0.15)
                          for i, c in enumerate("老公我来看你了")])
    assert phrases[0]["text"] == "老公我来看你了"


def test_japanese_tokens_join_without_spaces():
    phrases = phrases_of([(c, i * 0.2, i * 0.2 + 0.15)
                          for i, c in enumerate("生きてるよな")])
    assert phrases[0]["text"] == "生きてるよな"


def test_korean_keeps_spaces():
    """Hangul orthography does use spaces — do not strip them."""
    phrases = phrases_of([("안녕하세요", 0.0, 0.5), ("반갑습니다", 0.6, 1.1)])
    assert phrases[0]["text"] == "안녕하세요 반갑습니다"


def test_latin_keeps_spaces():
    phrases = phrases_of([("hello", 0.0, 0.3), ("world", 0.35, 0.6)])
    assert phrases[0]["text"] == "hello world"


def test_mixed_script_with_latin_majority_keeps_spaces():
    """A Chinese product name inside an English line must not collapse it."""
    phrases = phrases_of([("we", 0.0, 0.2), ("shipped", 0.25, 0.5),
                          ("小米", 0.55, 0.8), ("today", 0.85, 1.1)])
    assert phrases[0]["text"] == "we shipped 小米 today"


# -------- Markdown rendering -------------------------------------------------


def test_packed_markdown_carries_time_ranges_and_speaker_tags(tmp_path):
    edit_dir = tmp_path / "edit"
    make_transcript(
        [("Ninety", 2.52, 2.9, "speaker_0"), ("percent", 2.95, 3.4, "speaker_0")],
        edit_dir / "transcripts" / "C0103.json",
    )

    entries = [pt.pack_one_file(edit_dir / "transcripts" / "C0103.json", 0.5)]
    md = pt.render_markdown(entries, 0.5)

    assert "## C0103" in md
    assert "[002.52-003.40] S0 Ninety percent" in md, md


def test_packed_output_is_utf8_and_round_trips_korean(tmp_path):
    """Regression for the cp1252 encoding crash (upstream #10), and the
    baseline requirement for editing Korean footage at all."""
    edit_dir = tmp_path / "edit"
    make_transcript(
        [("안녕하세요", 0.0, 0.6), ("반갑습니다", 0.7, 1.4), ("—", 1.5, 1.6)],
        edit_dir / "transcripts" / "KR.json",
    )

    entries = [pt.pack_one_file(edit_dir / "transcripts" / "KR.json", 0.5)]
    md = pt.render_markdown(entries, 0.5)
    out = edit_dir / "takes_packed.md"
    out.write_text(md, encoding="utf-8")

    reread = out.read_text(encoding="utf-8")
    assert "안녕하세요 반갑습니다" in reread
    assert "≥" in reread, "the header's ≥ glyph must survive the write"


def test_manifest_audit_excludes_orphans_and_reports_missing_transcripts(tmp_path):
    edit = tmp_path / "edit"
    source_a = tmp_path / "a.mp4"
    source_b = tmp_path / "b.mp4"
    source_a.write_bytes(b"a")
    source_b.write_bytes(b"b")
    transcript_cache.write_sources_manifest(edit, {source_a: "a", source_b: "b"})
    make_transcript([("정상", 0.0, 0.4)], edit / "transcripts" / "a.json")
    make_transcript([("고아", 0.0, 0.4)], edit / "transcripts" / "orphan.json")

    selected, issues = pt.audit_transcripts(edit)
    assert [path.stem for path in selected] == ["a"]
    assert any(i["code"] == "transcript_missing" and i["source_id"] == "b"
               and i["severity"] == "error" for i in issues)
    assert any(i["code"] == "orphan_transcript" for i in issues)


def test_manifest_audit_rejects_stale_transcript_fingerprint(tmp_path):
    edit = tmp_path / "edit"
    source = tmp_path / "take.mp4"
    source.write_bytes(b"before")
    transcript_cache.write_sources_manifest(edit, {source: "take"})
    config = transcript_cache.transcription_config("scribe", model="scribe_v1")
    payload = transcript_cache.attach_cache_metadata(
        make_transcript([("대사", 0.0, 0.4)]), source, "take", config, base_dir=edit)
    transcript_cache.atomic_write_json(edit / "transcripts" / "take.json", payload)
    source.write_bytes(b"after-and-different")

    selected, issues = pt.audit_transcripts(edit)
    assert selected == []
    assert any(i["code"] in {"inventory_stale", "transcript_stale"} for i in issues)


def test_packed_header_calls_duration_a_speech_span(tmp_path):
    transcript = tmp_path / "take.json"
    make_transcript([("안녕", 2.0, 2.5), ("하세요", 3.0, 3.5)], transcript)
    markdown = pt.render_markdown([pt.pack_one_file(transcript, 0.5)], 0.5)
    assert "speech span:" in markdown
    assert "duration:" not in markdown


# -------- Duration formatting ------------------------------------------------


@pytest.mark.parametrize(
    "seconds,expected",
    [(0.0, "0.0s"), (43.0, "43.0s"), (59.9, "59.9s"), (60.0, "1m 00.0s"), (125.5, "2m 05.5s")],
)
def test_duration_formatting(seconds, expected):
    assert pt.format_duration(seconds) == expected


def test_time_formatting_is_fixed_width_for_alignment():
    assert pt.format_time(2.52) == "002.52"
    assert pt.format_time(123.456) == "123.46"
    assert len(pt.format_time(2.52)) == len(pt.format_time(123.456))
