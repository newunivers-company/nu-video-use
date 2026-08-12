"""평가 하네스의 순수 함수 — 엔진 판단의 근거가 되는 계산이므로 고정한다."""

from __future__ import annotations

import hashlib
import json

import asr_eval as ev
import numpy as np
import pytest
from conftest import make_transcript

# -------- CER ----------------------------------------------------------------


def test_identical_text_scores_zero():
    assert ev.cer("안녕하세요 반갑습니다", "안녕하세요 반갑습니다") == 0.0


def test_punctuation_and_spacing_do_not_count_as_errors():
    """ASR 마다 구두점 습관이 다르다. 그대로 비교하면 오류가 아니라 취향을 잰다."""
    assert ev.cer("가지 마요. 민영 선생님.", "가지 마요, 민영 선생님") == 0.0
    assert ev.cer("혁준씨가 좋아하겠지", "혁준 씨가 좋아하겠지.") == 0.0


def test_case_differences_do_not_count_as_recognition_errors():
    assert ev.cer("Hello world, this is ASR.", "Hello world. This is asr") == 0.0


def test_single_character_substitution():
    # 이승 → 이숭 : 6자 중 1자
    assert ev.cer("이승인가", "이숭인가") == pytest.approx(0.25)


def test_cer_is_relative_to_reference_length():
    assert ev.cer("가", "가나다라마") == pytest.approx(4 / 5)


def test_empty_reference_returns_none():
    assert ev.cer("무언가", "") is None
    assert ev.cer("무언가", "！？…") is None


def test_best_cer_accepts_either_overlap_speaker_order():
    primary = "첫 번째 화자 두 번째 화자"
    reverse = "두 번째 화자 첫 번째 화자"

    score, variant = ev.best_cer(reverse, primary, [reverse])

    assert score == 0.0
    assert variant == 1


def test_lexical_hypothesis_excludes_typed_audio_events():
    payload = {
        "text": "场景被点亮 [神秘的音乐]",
        "words": [
            {"text": "场景", "type": "word"},
            {"text": "[神秘的音乐]", "type": "audio_event"},
            {"text": "被点亮", "type": "word"},
        ],
    }

    assert ev.lexical_hypothesis(payload) == "场景被点亮"


def test_edit_distance_is_symmetric():
    a, b = "정 붙이면", "정부팀면"
    assert ev.edit_distance(a, b) == ev.edit_distance(b, a)


def test_normalize_casefolds_and_strips_whitespace_and_punctuation():
    """숫자는 남긴다 — 잘못 받아쓴 숫자는 취향이 아니라 오류다."""
    assert ev.normalize_for_cer("A b, 다! 3") == "ab다3"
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


def test_each_gap_is_routed_to_auto_or_review(synthetic_signal):
    rms = ev.frame_rms(synthetic_signal)
    strong = ev.gap_decisions(
        make_transcript([("a", 0.5, 1.5), ("b", 2.0, 3.0)]), rms
    )
    weak = ev.gap_decisions(
        make_transcript([("a", 0.5, 1.0), ("b", 1.4, 2.4)]), rms
    )

    assert len(strong) == 1
    assert strong[0]["decision"] == "auto"
    assert strong[0]["duration_s"] == 0.5
    assert strong[0]["contrast_db"] >= ev.AUTO_GAP_MIN_CONTRAST_DB
    assert strong[0]["right_onset_db"] >= ev.AUTO_GAP_MIN_RIGHT_ONSET_DB
    assert weak[0]["decision"] == "review"
    assert {"contrast", "right_onset"} & set(weak[0]["review_reasons"])


def test_adaptive_vad_does_not_mark_constant_room_noise_as_speech():
    rng = np.random.default_rng(20260812)
    sample_count = int(ev.SR * 3.0)
    signal = rng.normal(0.0, 0.02, sample_count).astype(np.float32)
    t = np.arange(int(ev.SR * 0.7)) / ev.SR
    tone = (0.15 * np.sin(2 * np.pi * 260 * t)).astype(np.float32)
    signal[int(ev.SR * 0.5):int(ev.SR * 1.2)] += tone
    signal[int(ev.SR * 1.8):int(ev.SR * 2.5)] += tone

    rms = ev.frame_rms(signal)
    mask = ev.speech_mask(rms)
    payload = make_transcript([("a", 0.5, 1.2), ("b", 1.8, 2.5)])

    assert 0.35 < mask.mean() < 0.75
    assert ev.m_coverage(payload, mask) >= 0.85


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


def test_evaluate_subtracts_repetition_already_present_in_reference(
    monkeypatch, tmp_path
):
    transcripts = tmp_path / "transcripts"
    transcripts.mkdir()
    repeated = "감사합니다 감사합니다 감사합니다 감사합니다"
    (transcripts / "clip.json").write_text(
        json.dumps({"text": repeated, "words": []}), encoding="utf-8"
    )
    reference = tmp_path / "reference.json"
    reference.write_text(
        json.dumps({"clips": {"clip": {"text": repeated}}}), encoding="utf-8"
    )
    monkeypatch.setattr(ev, "find_media", lambda *_: None)

    [row] = ev.evaluate(transcripts, tmp_path, reference)

    assert row["repetition"] > 0.5
    assert row["reference_repetition"] == row["repetition"]
    assert row["repetition_excess"] == 0.0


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


def test_quality_gate_passes_human_ground_truth_within_thresholds():
    rows = [
        {"clip": "a", "n_words": 5, "repetition": 0.02, "cer": 0.04},
        {"clip": "b", "n_words": 4, "repetition": 0.03, "cer": 0.08},
    ]
    gate = ev.quality_gate(
        rows,
        {
            "kind": "human_ground_truth", "annotators": 2,
            "adjudicated_at": "2026-08-11", "license": "CC BY 4.0",
        },
        max_cer=0.10,
        min_scored=2,
        require_human_ground_truth=True,
    )
    assert gate["passed"]


def test_quality_gate_rejects_model_consensus_reference_and_hallucination_loop():
    rows = [{"clip": "a", "n_words": 5, "repetition": 0.60, "cer": 0.02}]
    gate = ev.quality_gate(
        rows,
        {"kind": "reviewed_consensus"},
        require_human_ground_truth=True,
    )
    assert not gate["passed"]
    assert any("human_ground_truth" in issue for issue in gate["issues"])
    assert any("repetition" in issue for issue in gate["issues"])


def test_quality_gate_enforces_cut_signal_thresholds():
    rows = [{
        "clip": "a", "n_words": 5, "repetition": 0.01, "cer": 0.02,
        "gap_db": -0.5, "n_gaps": 0, "onset": -0.2, "coverage": 0.1,
    }]
    gate = ev.quality_gate(
        rows,
        {},
        min_gap_db=1.0,
        min_gaps_total=1,
        min_onset_db=0.0,
        min_coverage=0.2,
    )
    assert not gate["passed"]
    assert any("gap contrast" in issue for issue in gate["issues"])
    assert any("cut-candidate" in issue for issue in gate["issues"])
    assert any("onset contrast" in issue for issue in gate["issues"])
    assert any("speech coverage" in issue for issue in gate["issues"])


def test_quality_gate_requires_individually_qualified_auto_gaps():
    rows = [{
        "clip": "a", "n_words": 5, "repetition": 0.01, "cer": 0.02,
        "gap_db": 8.0, "n_gaps": 2, "n_auto_gaps": 0, "n_review_gaps": 2,
    }]
    gate = ev.quality_gate(rows, {}, min_auto_gaps_total=1)
    assert not gate["passed"]
    assert any("auto-cut-qualified" in issue for issue in gate["issues"])


def test_quality_gate_rejects_bad_clip_and_language_hidden_by_mean():
    rows = [
        {
            "clip": "ja_clean", "n_words": 10, "repetition": 0.0,
            "cer": 0.0, "reference_language": "ja",
        },
        {
            "clip": "ko_clean", "n_words": 10, "repetition": 0.0,
            "cer": 0.02, "reference_language": "ko",
        },
        {
            "clip": "zh_noise", "n_words": 10, "repetition": 0.0,
            "cer": 0.31, "reference_language": "zh",
        },
    ]

    gate = ev.quality_gate(
        rows,
        {},
        max_cer=0.15,
        max_clip_cer=0.25,
        max_language_cer=0.20,
    )

    assert not gate["passed"]
    assert any("clip zh_noise CER" in issue for issue in gate["issues"])
    assert any("language zh mean CER" in issue for issue in gate["issues"])
    assert not any("mean CER" in issue and "language" not in issue for issue in gate["issues"])


def test_quality_gate_rejects_bad_condition_hidden_by_other_conditions():
    rows = [
        {
            "clip": "clean", "n_words": 10, "repetition": 0.0, "cer": 0.0,
            "reference_conditions": ["clean"],
        },
        {
            "clip": "overlap", "n_words": 10, "repetition": 0.0, "cer": 0.31,
            "reference_conditions": ["overlap_speech"],
        },
    ]

    gate = ev.quality_gate(
        rows,
        {},
        max_cer=0.20,
        max_clip_cer=None,
        max_condition_cer=0.25,
    )

    assert not gate["passed"]
    assert any("condition overlap_speech mean CER" in issue for issue in gate["issues"])


def test_summary_reports_p95_and_language_condition_strata():
    rows = [
        {
            "clip": f"ko_noise_{index}",
            "n_words": 10,
            "repetition": 0.0,
            "cer": cer,
            "n_gaps": 2,
            "n_auto_gaps": 1,
            "reference_language": "ko",
            "reference_conditions": ["noise"],
        }
        for index, cer in enumerate([0.01, 0.02, 0.03, 0.04, 0.20], 1)
    ]

    summary = ev.summarize(rows)

    assert summary["p95_clip_cer"] == 0.20
    assert summary["language_condition_strata"]["ko/noise"] == {
        "n_scored": 5,
        "cer": 0.06,
        "n_gaps": 10,
        "n_auto_gaps": 5,
    }


def test_quality_gate_enforces_complete_strata_and_tail_quality():
    rows = [{
        "clip": "ko_noise",
        "n_words": 10,
        "repetition": 0.0,
        "cer": 0.18,
        "n_gaps": 0,
        "n_auto_gaps": 0,
        "reference_language": "ko",
        "reference_conditions": ["noise"],
    }]

    gate = ev.quality_gate(
        rows,
        {},
        max_clip_cer=None,
        max_p95_clip_cer=0.15,
        max_stratum_cer=0.15,
        min_stratum_scored=2,
        min_gaps_per_stratum=1,
        min_auto_gaps_per_stratum=1,
        required_languages=("ja", "ko"),
        required_conditions=("noise",),
    )

    assert not gate["passed"]
    assert any("P95 clip CER" in issue for issue in gate["issues"])
    assert any("required language-condition stratum is missing: ja/noise" in issue
               for issue in gate["issues"])
    assert any("stratum ko/noise mean CER" in issue for issue in gate["issues"])
    assert any("stratum ko/noise has 0 auto gap" in issue for issue in gate["issues"])


def test_release_quality_profile_has_material_regression_margin():
    profile = ev.QUALITY_PROFILES["release"]
    assert profile["max_cer"] == 0.05
    assert profile["max_p95_clip_cer"] == 0.15
    assert profile["min_scored"] == 90
    assert profile["min_auto_gaps_total"] == 80


def test_human_reference_validates_media_hash_and_provenance(tmp_path):
    media = tmp_path / "media"
    media.mkdir()
    clip = media / "c1.webm"
    clip.write_bytes(b"immutable regression media")
    digest = hashlib.sha256(clip.read_bytes()).hexdigest()
    reference = tmp_path / "reference.json"
    reference.write_text(json.dumps({
        "_about": {
            "kind": "human_ground_truth", "language": "ko", "license": "CC BY 4.0",
            "annotators": 2, "adjudicated_at": "2026-08-11",
        },
        "clips": {"c1": {
            "text": "사람이 확인한 문장", "confidence": "human_adjudicated",
            "source_uri": "https://example.test/c1", "media_sha256": digest,
            "consent_or_provenance": "CC-licensed public source",
            "speech_origin": "human", "language": "ko", "conditions": ["clean"],
        }},
    }), encoding="utf-8")

    assert ev.validate_reference(
        reference, media, require_human_ground_truth=True) == []
    clip.write_bytes(b"tampered")
    issues = ev.validate_reference(reference, media, require_human_ground_truth=True)
    assert any("does not match" in issue for issue in issues)


def test_reference_gate_enforces_language_and_recording_condition_coverage(tmp_path):
    media = tmp_path / "media"
    media.mkdir()
    clips = {}
    specs = {
        "ko_clean": ("ko", ["clean"], {}),
        "ja_noisy": ("ja", ["noise", "long_pause"], {"longest_pause_s": 0.7}),
        "zh_music": ("zh", ["music", "multi_speaker"], {"speaker_count": 2}),
    }
    for clip_id, (language, conditions, extra) in specs.items():
        source = media / f"{clip_id}.wav"
        source.write_bytes(clip_id.encode())
        clips[clip_id] = {
            "text": f"reference {clip_id}",
            "confidence": "human_adjudicated",
            "source_uri": f"https://example.test/{clip_id}",
            "media_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "consent_or_provenance": "licensed test fixture",
            "speech_origin": "human",
            "language": language,
            "conditions": conditions,
            **extra,
        }
    reference = tmp_path / "reference.json"
    reference.write_text(json.dumps({
        "_about": {
            "kind": "human_ground_truth", "language": "multilingual",
            "license": "CC BY 4.0", "annotators": 2,
            "adjudicated_at": "2026-08-12",
        },
        "clips": clips,
    }), encoding="utf-8")

    assert ev.validate_reference(
        reference,
        media,
        require_human_ground_truth=True,
        required_languages=("ja", "ko", "zh"),
        required_conditions=("clean", "long_pause", "multi_speaker", "music", "noise"),
    ) == []
    assert ev.reference_coverage(reference) == {
        "languages": {"ja": 1, "ko": 1, "zh": 1},
        "conditions": {
            "clean": 1, "long_pause": 1, "multi_speaker": 1, "music": 1, "noise": 1,
        },
        "speech_origins": {"human": 3},
    }

    issues = ev.validate_reference(
        reference,
        media,
        require_human_ground_truth=True,
        required_languages=("en", "ko"),
        required_conditions=("clean", "studio_echo"),
    )
    assert any("missing required language(s): en" in issue for issue in issues)
    assert any("unsupported required condition(s): studio_echo" in issue for issue in issues)


def test_verified_gate_accepts_independently_validated_corpus_reference(tmp_path):
    media = tmp_path / "media"
    media.mkdir()
    clip = media / "ko_noise.wav"
    clip.write_bytes(b"derived but immutable corpus audio")
    reference = tmp_path / "reference.json"
    reference.write_text(json.dumps({
        "_about": {
            "kind": "validated_corpus_ground_truth",
            "language": "multilingual",
            "license": "CC BY 4.0",
            "source_dataset": "google/fleurs",
            "dataset_revision": "70bb2e84b976b7e960aa89f1c648e09c59f894dd",
            "validation_protocol_uri": "https://arxiv.org/abs/2205.12446",
            "native_recordings_per_sentence": 3,
            "independent_validation": True,
        },
        "clips": {"ko_noise": {
            "text": "검증된 공개 코퍼스 문장",
            "confidence": "corpus_validated_derived",
            "source_uri": "https://huggingface.co/datasets/google/fleurs",
            "media_sha256": hashlib.sha256(clip.read_bytes()).hexdigest(),
            "consent_or_provenance": "CC BY 4.0 FLEURS test recording",
            "speech_origin": "human",
            "language": "ko",
            "conditions": ["noise"],
            "transformation": "deterministic white-noise mix at 12 dB SNR",
        }},
    }), encoding="utf-8")

    assert ev.validate_reference(
        reference,
        media,
        require_verified_ground_truth=True,
        required_languages=("ko",),
        required_conditions=("noise",),
    ) == []
    gate = ev.quality_gate(
        [{"clip": "ko_noise", "n_words": 4, "repetition": 0.0, "cer": 0.02}],
        ev.reference_metadata(reference),
        min_scored=1,
        require_verified_ground_truth=True,
    )
    assert gate["passed"]


def test_verified_gate_rejects_unvalidated_or_untracked_corpus_reference(tmp_path):
    media = tmp_path / "media"
    media.mkdir()
    clip = media / "c.wav"
    clip.write_bytes(b"audio")
    reference = tmp_path / "reference.json"
    reference.write_text(json.dumps({
        "_about": {
            "kind": "licensed_dataset_reference",
            "language": "ko",
            "license": "CC BY 4.0",
        },
        "clips": {"c": {
            "text": "문장",
            "confidence": "reviewed",
            "media_sha256": hashlib.sha256(clip.read_bytes()).hexdigest(),
        }},
    }), encoding="utf-8")

    issues = ev.validate_reference(
        reference, media, require_verified_ground_truth=True
    )
    assert any("validated_corpus_ground_truth" in issue for issue in issues)
    assert any("source_uri" in issue for issue in issues)


def test_derived_validated_corpus_reference_requires_transformation(tmp_path):
    media = tmp_path / "media"
    media.mkdir()
    clip = media / "c.wav"
    clip.write_bytes(b"audio")
    reference = tmp_path / "reference.json"
    reference.write_text(json.dumps({
        "_about": {
            "kind": "validated_corpus_ground_truth",
            "language": "ko",
            "license": "CC BY 4.0",
            "source_dataset": "google/fleurs",
            "dataset_revision": "revision",
            "validation_protocol_uri": "https://arxiv.org/abs/2205.12446",
            "native_recordings_per_sentence": 3,
            "independent_validation": True,
        },
        "clips": {"c": {
            "text": "문장",
            "confidence": "corpus_validated_derived",
            "source_uri": "https://example.test/corpus/c",
            "media_sha256": hashlib.sha256(clip.read_bytes()).hexdigest(),
            "consent_or_provenance": "licensed corpus",
            "speech_origin": "human",
            "conditions": ["noise"],
        }},
    }), encoding="utf-8")

    issues = ev.validate_reference(
        reference, media, require_verified_ground_truth=True
    )
    assert any("requires transformation" in issue for issue in issues)


def test_overlap_reference_requires_measured_overlap_and_alternative_order(tmp_path):
    media = tmp_path / "media"
    media.mkdir()
    clip = media / "c.wav"
    clip.write_bytes(b"overlapping speech")
    base = {
        "_about": {
            "kind": "validated_corpus_ground_truth",
            "language": "ko",
            "license": "CC BY 4.0",
            "source_dataset": "google/fleurs",
            "dataset_revision": "revision",
            "validation_protocol_uri": "https://arxiv.org/abs/2205.12446",
            "native_recordings_per_sentence": 3,
            "independent_validation": True,
        },
        "clips": {"c": {
            "text": "화자 하나 화자 둘",
            "confidence": "corpus_validated_derived",
            "source_uri": "https://example.test/corpus/c",
            "media_sha256": hashlib.sha256(clip.read_bytes()).hexdigest(),
            "consent_or_provenance": "licensed corpus",
            "speech_origin": "human",
            "language": "ko",
            "conditions": ["overlap_speech"],
            "speaker_count": 2,
            "transformation": "two recordings mixed with exact overlap",
        }},
    }
    reference = tmp_path / "reference.json"
    reference.write_text(json.dumps(base), encoding="utf-8")

    issues = ev.validate_reference(
        reference,
        media,
        require_verified_ground_truth=True,
        required_conditions=("overlap_speech",),
    )
    assert any("overlap_s >= 0.3" in issue for issue in issues)
    assert any("requires text_alternatives" in issue for issue in issues)

    base["clips"]["c"]["overlap_s"] = 0.7
    base["clips"]["c"]["text_alternatives"] = ["화자 둘 화자 하나"]
    reference.write_text(json.dumps(base), encoding="utf-8")
    assert ev.validate_reference(
        reference,
        media,
        require_verified_ground_truth=True,
        required_conditions=("overlap_speech",),
    ) == []
