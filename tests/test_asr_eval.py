"""평가 하네스의 순수 함수 — 엔진 판단의 근거가 되는 계산이므로 고정한다."""

from __future__ import annotations

import json

import numpy as np
import pytest

import asr_eval as ev
from conftest import make_transcript


# -------- CER ----------------------------------------------------------------


def test_identical_text_scores_zero():
    assert ev.cer("안녕하세요 반갑습니다", "안녕하세요 반갑습니다") == 0.0


def test_punctuation_and_spacing_do_not_count_as_errors():
    """ASR 마다 구두점 습관이 다르다. 그대로 비교하면 오류가 아니라 취향을 잰다."""
    assert ev.cer("가지 마요. 민영 선생님.", "가지 마요, 민영 선생님") == 0.0
    assert ev.cer("혁준씨가 좋아하겠지", "혁준 씨가 좋아하겠지.") == 0.0


def test_single_character_substitution():
    # 이승 → 이숭 : 6자 중 1자
    assert ev.cer("이승인가", "이숭인가") == pytest.approx(0.25)


def test_cer_is_relative_to_reference_length():
    assert ev.cer("가", "가나다라마") == pytest.approx(4 / 5)


def test_empty_reference_returns_none():
    assert ev.cer("무언가", "") is None
    assert ev.cer("무언가", "！？…") is None


def test_edit_distance_is_symmetric():
    a, b = "정 붙이면", "정부팀면"
    assert ev.edit_distance(a, b) == ev.edit_distance(b, a)


def test_normalize_strips_only_whitespace_and_punctuation():
    """숫자는 남긴다 — 잘못 받아쓴 숫자는 취향이 아니라 오류다."""
    assert ev.normalize_for_cer("A b, 다! 3") == "Ab다3"
    assert ev.normalize_for_cer("한 발 → 한 벌") == "한발한벌"


# -------- 신호 지표 -----------------------------------------------------------


@pytest.fixture
def synthetic_signal():
    """0.5s 무음 → 1.0s 톤 → 0.5s 무음 → 1.0s 톤."""
    sr = ev.SR
    t = np.arange(int(sr * 1.0)) / sr
    tone = (0.3 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    quiet = np.zeros(int(sr * 0.5), dtype=np.float32)
    return np.concatenate([quiet, tone, quiet, tone])


def test_gap_metric_rewards_a_correctly_placed_silence(synthetic_signal):
    """0.5~1.5s 와 2.0~3.0s 가 발화, 1.5~2.0s 가 무음인 전사본."""
    payload = make_transcript([("a", 0.5, 1.5), ("b", 2.0, 3.0)])
    rms = ev.frame_rms(synthetic_signal)
    gap_db, n = ev.m_gap(payload, rms)
    assert n == 1
    assert gap_db is not None and gap_db > 20, \
        f"진짜 무음을 가리키는데 대비가 낮다: {gap_db}"


def test_gap_metric_punishes_a_silence_that_is_not_silent(synthetic_signal):
    """무음이라 주장한 구간(1.0~1.4s)에 실제로는 톤이 있다."""
    payload = make_transcript([("a", 0.5, 1.0), ("b", 1.4, 2.4)])
    rms = ev.frame_rms(synthetic_signal)
    gap_db, n = ev.m_gap(payload, rms)
    assert n == 1
    assert gap_db is not None and gap_db < 6, \
        f"소리가 있는 구간을 무음으로 봤는데 대비가 높다: {gap_db}"


def test_no_gaps_reports_zero(synthetic_signal):
    """CJK 정렬기가 간격을 0개 내는 상황 — 컷 후보가 존재하지 않는다."""
    payload = make_transcript([("a", 0.5, 1.5), ("b", 1.5, 2.5)])
    rms = ev.frame_rms(synthetic_signal)
    _, n = ev.m_gap(payload, rms)
    assert n == 0


def test_onset_metric_is_higher_when_word_starts_on_the_tone(synthetic_signal):
    rms = ev.frame_rms(synthetic_signal)
    aligned = ev.m_onset(make_transcript([("a", 0.5, 1.5)]), rms)
    early = ev.m_onset(make_transcript([("a", 0.2, 1.5)]), rms)
    assert aligned is not None and early is not None
    assert aligned > early, f"정렬된 쪽이 더 높아야 한다: {aligned} vs {early}"


def test_repetition_detects_a_hallucination_loop():
    loop = "감사합니다 감사합니다 감사합니다 감사합니다"
    assert ev.m_repetition(loop) > 0.5
    assert ev.m_repetition("왜 자꾸 무리해요 죽고 싶어요") < 0.15


def test_repetition_ignores_very_short_text():
    assert ev.m_repetition("네") == 0.0


# -------- 집계 ---------------------------------------------------------------


def test_summarize_skips_missing_values():
    rows = [
        {"clip": "a", "n_words": 5, "onset": 2.0, "gap_db": 10.0, "n_gaps": 2,
         "coverage": 0.8, "repetition": 0.0, "cer": 0.10},
        {"clip": "b", "n_words": 3, "onset": None, "gap_db": None, "n_gaps": 0,
         "coverage": None, "repetition": 0.0},
    ]
    s = ev.summarize(rows)
    assert s["n_clips"] == 2
    assert s["n_words"] == 8
    assert s["onset_db"] == 2.0        # None 은 평균에서 제외
    assert s["n_gaps_total"] == 2
    assert s["n_scored"] == 1          # cer 이 있는 행만


def test_event_tagging_ignores_stems(monkeypatch, tmp_path):
    """이벤트 태깅은 스템이 있어도 믹스를 써야 한다.

    music_coverage 는 '재생되는 오디오에 음악이 깔려 있다' 를 경고하려고 있는
    값이다. 음악을 제거한 스템에서 재면 항상 0% 가 나와 신호가 죽는다. 실제로
    그렇게 측정한 탓에 음악-간격 상관이 r=-0.169 로 나왔고, 믹스로 바로잡자
    r=-0.585 가 됐다.
    """
    import asr_local

    seen = {}

    def fake(worker_name, sources, transcript_paths, worker_python, extra, label,
             stems=None):
        seen["stems"] = stems
        return len(sources)

    monkeypatch.setattr(asr_local, "_postprocess_many", fake)
    src, tr = tmp_path / "a.mp4", tmp_path / "a.json"
    asr_local.tag_events_many([src], [tr], stems={src: tmp_path / "a.vocals.wav"})
    assert seen["stems"] is None, "이벤트 태깅에 스템이 전달됐습니다"


def test_diarization_does_use_stems(monkeypatch, tmp_path):
    """반대로 화자 분리는 스템이 도움이 된다 — 음악이 임베딩을 흐린다."""
    import asr_local

    seen = {}

    def fake(worker_name, sources, transcript_paths, worker_python, extra, label,
             stems=None):
        seen["stems"] = stems
        return len(sources)

    monkeypatch.setattr(asr_local, "_postprocess_many", fake)
    src = tmp_path / "a.mp4"
    stem = tmp_path / "a.vocals.wav"
    asr_local.diarize_many([src], [tmp_path / "a.json"], stems={src: stem})
    assert seen["stems"] == {src: stem}


def test_evaluate_reads_reference_confidence(tmp_path):
    tr = tmp_path / "transcripts"
    tr.mkdir()
    payload = make_transcript([("가", 0.0, 0.3), ("나", 0.4, 0.7)])
    payload["text"] = "가 나"
    (tr / "c1.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    ref = tmp_path / "ref.json"
    ref.write_text(json.dumps({"clips": {
        "c1": {"text": "가 나", "confidence": "reviewed"},
        "c2": {"text": None, "confidence": "excluded"},
    }}, ensure_ascii=False), encoding="utf-8")

    rows = ev.evaluate(tr, tmp_path, ref)
    assert len(rows) == 1
    assert rows[0]["cer"] == 0.0
    assert rows[0]["ref_confidence"] == "reviewed"
