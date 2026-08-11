"""오디오 이벤트 필터 — 정밀도를 지키는 규칙을 고정한다.

측정으로 밝혀진 실패 모드: AudioSet 분류기가 창 단위로 돌면 검출의 85% 가
전사된 말과 겹쳤고, 스펙트럼 평탄도가 말소리와 구분되지 않았다. 즉 대부분
말소리에 반응한 것이었다. 겹침 필터를 넣자 평탄도 비가 1.1배에서 2.2배로 올라
비로소 비언어음의 서명을 갖게 됐다.
"""

from __future__ import annotations

import pytest

import asr_events_worker as ev


# -------- 겹침 필터 -----------------------------------------------------------


def test_event_overlapping_speech_is_dropped():
    spans = [(1.0, 2.0, "sighs", 0.5)]
    spoken = [(1.5, 2.5)]
    assert ev.drop_overlapping_speech(spans, spoken) == []


def test_event_in_a_silence_survives():
    spans = [(3.0, 4.0, "sighs", 0.5)]
    spoken = [(1.0, 2.0), (5.0, 6.0)]
    assert len(ev.drop_overlapping_speech(spans, spoken)) == 1


def test_event_touching_a_word_edge_is_not_an_overlap():
    """경계가 맞닿는 것은 겹침이 아니다 — 안 그러면 말 직후의 한숨을 전부 잃는다."""
    spans = [(2.0, 3.0, "sighs", 0.5)]
    spoken = [(1.0, 2.0), (3.0, 4.0)]
    assert len(ev.drop_overlapping_speech(spans, spoken)) == 1


def test_partial_overlap_is_still_dropped():
    spans = [(1.0, 2.0, "gasp", 0.4)]
    spoken = [(1.9, 3.0)]
    assert ev.drop_overlapping_speech(spans, spoken) == []


def test_no_speech_keeps_everything():
    spans = [(1.0, 2.0, "applause", 0.6), (5.0, 6.0, "laughs", 0.7)]
    assert len(ev.drop_overlapping_speech(spans, [])) == 2


def test_filter_preserves_span_contents():
    spans = [(3.0, 4.0, "laughs", 0.62)]
    out = ev.drop_overlapping_speech(spans, [(1.0, 2.0)])
    assert out == spans


# -------- 인접 병합 -----------------------------------------------------------


def test_adjacent_same_label_windows_merge():
    """창을 1초씩 밀며 보므로 같은 이벤트가 여러 창에 걸쳐 중복 검출된다."""
    spans = [(1.0, 3.0, "laughs", 0.5), (2.0, 4.0, "laughs", 0.7)]
    out = ev.merge_spans(spans)
    assert len(out) == 1
    assert out[0][0] == 1.0 and out[0][1] == 4.0
    assert out[0][3] == 0.7, "병합 시 신뢰도는 최대값을 취한다"


def test_different_labels_do_not_merge():
    spans = [(1.0, 3.0, "laughs", 0.5), (2.0, 4.0, "applause", 0.6)]
    assert len(ev.merge_spans(spans)) == 2


def test_distant_same_label_windows_do_not_merge():
    spans = [(1.0, 2.0, "sighs", 0.5), (9.0, 10.0, "sighs", 0.5)]
    assert len(ev.merge_spans(spans)) == 2


def test_merged_output_is_time_ordered():
    spans = [(9.0, 10.0, "gasp", 0.5), (1.0, 2.0, "laughs", 0.5)]
    out = ev.merge_spans(spans)
    assert [s for s, _, _, _ in out] == sorted(s for s, _, _, _ in out)


# -------- 라벨 매핑 -----------------------------------------------------------


def test_beat_labels_collapse_to_editorial_names():
    """AudioSet 은 웃음을 여러 클래스로 나누지만 편집자에게는 하나면 된다."""
    for src in ("Laughter", "Giggle", "Chuckle, chortle", "Belly laugh"):
        assert ev.BEAT_EVENTS[src] == "laughs"
    for src in ("Crying, sobbing", "Whimper", "Baby cry, infant cry"):
        assert ev.BEAT_EVENTS[src] == "crying"


def test_background_classes_are_not_beats():
    """Music/Speech/Silence 는 배경이지 비트가 아니다."""
    for src in ("Music", "Speech", "Silence"):
        assert src not in ev.BEAT_EVENTS
