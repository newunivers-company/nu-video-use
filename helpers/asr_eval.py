"""ASR 엔진 평가 하네스 — 엔진을 바꿀 때 근거를 숫자로 남긴다.

공개 벤치마크가 이 프로젝트에 전이되지 않는다는 것을 반복해서 확인했다.
Qwen3 논문은 한국어 CommonVoice WER 5.88 로 Whisper 를 앞선다고 하지만, 실제
짧은 구어 대사에서는 `시골 열아`(→식 올려라) 같은 오류를 냈다. 반대로 이
프로젝트에 정말 중요했던 지표 — **단어 사이 간격을 만들어내는가** — 는 어떤
공개 벤치마크에도 없다. WhisperX 가 중국어에서 컷 후보를 0개 낸다는 사실은
WER 로는 절대 보이지 않는다.

그래서 엔진 판단 근거를 여기에 둔다. 두 종류를 잰다.

**정답 없이 재는 것** (오디오 신호에서 직접):
  onset      단어 시작이 실제 발화 시작에 붙어 있는 정도 (dB). 모든 컷이 단어
             경계에 스냅되므로(Hard Rule 6) 직접적이다.
  gap_db     전사본이 무음이라 주장한 구간이 실제로 조용한 정도 (dB). 컷 후보의
             신뢰도 그 자체다(Hard Rule 6·7).
  n_gaps     ≥300ms 간격 개수. 0 이면 컷 후보가 아예 없다는 뜻이다.
  coverage   실제 발화 구간 중 단어 스팬이 덮은 비율. 누락 탐지.
  repetition 3-gram 반복률. Whisper 계열의 환각 루프 탐지.

**기준본이 있을 때 재는 것**:
  CER        문자 오류율. 한국어·중국어·일본어는 단어 경계가 모호해 WER 대신
             CER 을 쓴다.

             **CER 로 엔진을 고르지 마라.** 기준본을 다중 엔진 합의로 만들면
             다수를 이루는 계열이 자기 출력으로 채점받는다. 실측: 전체 항목에서는
             whisperx-medium 이 3.1% 로 1위였지만, 합의로 정해진 항목을 빼고
             unbiased 항목만 보면 4.8~5.2% 로 세 엔진이 구분되지 않았다.
             whisperx-medium 은 biased 항목에서 CER 0.0% 였다 — 그 항목들이
             그 엔진의 출력으로 정해졌기 때문이다.

             엔진 선택은 위의 신호 기반 지표로 하라. 그쪽은 기준본과 무관하고
             차이도 크다 (간격 생성 수 35 대 28, 온셋 5.75dB 대 4.24dB).

Usage:
    python helpers/asr_eval.py --transcripts <dir> --media <dir>
    python helpers/asr_eval.py --transcripts <dir> --media <dir> --reference ref.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
import unicodedata
import wave
from collections import Counter
from pathlib import Path

import numpy as np

try:
    from asr_contract import canonical_language_code
except ImportError:
    from helpers.asr_contract import canonical_language_code

SR = 16000
HOP = 0.01
MEDIA_EXTENSIONS = (
    ".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi", ".mts", ".m2ts",
    ".mxf", ".ts", ".wav", ".m4a", ".mp3", ".flac", ".aac", ".ogg", ".opus",
)
REFERENCE_CONDITIONS = {
    "clean", "noise", "music", "multi_speaker", "long_pause", "overlap_speech",
}
VERIFIED_REFERENCE_KINDS = {"human_ground_truth", "validated_corpus_ground_truth"}

QUALITY_PROFILES = {
    "standard": {
        "max_cer": 0.15,
        "max_clip_cer": 0.25,
        "max_language_cer": 0.20,
        "max_condition_cer": 0.25,
        "max_p95_clip_cer": None,
        "max_stratum_cer": None,
        "max_repetition": 0.25,
        "min_scored": 1,
        "min_gap_db": 1.0,
        "min_gaps_total": 1,
        "min_auto_gaps_total": 1,
        "min_onset_db": 0.0,
        "min_coverage": 0.20,
        "min_stratum_scored": None,
        "min_gaps_per_stratum": None,
        "min_auto_gaps_per_stratum": None,
    },
    "release": {
        "max_cer": 0.05,
        "max_clip_cer": 0.23,
        "max_language_cer": 0.08,
        "max_condition_cer": 0.08,
        "max_p95_clip_cer": 0.15,
        "max_stratum_cer": 0.15,
        "max_repetition": 0.10,
        "min_scored": 90,
        "min_gap_db": 8.0,
        "min_gaps_total": 280,
        "min_auto_gaps_total": 80,
        "min_onset_db": 0.5,
        "min_coverage": 0.65,
        "min_stratum_scored": 5,
        "min_gaps_per_stratum": 1,
        "min_auto_gaps_per_stratum": 1,
    },
}
REVIEW_GAP_MIN_S = 0.30
AUTO_GAP_MIN_S = 0.50
AUTO_GAP_MIN_CONTRAST_DB = 6.0
AUTO_GAP_MIN_RIGHT_ONSET_DB = 3.0


# -------- 오디오 -------------------------------------------------------------


def load_pcm(path: Path) -> np.ndarray:
    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "a.wav"
        r = subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(path), "-vn",
             "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", str(wav)],
            capture_output=True)
        if r.returncode != 0 or not wav.exists():
            return np.zeros(0)
        with wave.open(str(wav), "rb") as f:
            return np.frombuffer(f.readframes(f.getnframes()),
                                 dtype=np.int16).astype(np.float32) / 32768.0


def frame_rms(pcm: np.ndarray) -> np.ndarray:
    n = int(SR * HOP)
    usable = (len(pcm) // n) * n
    if usable == 0:
        return np.zeros(1)
    return np.sqrt(np.mean(pcm[:usable].reshape(-1, n) ** 2, axis=1) + 1e-12)


def speech_mask(rms: np.ndarray, margin_db: float | None = None) -> np.ndarray:
    """Noise-adaptive energy VAD with hysteresis and a short hangover.

    The old ``p95 - 25 dB`` rule marked almost every frame as speech whenever
    room noise sat within 25 dB of dialogue. This detector estimates the noise
    floor from low-energy frames, requires a recording-relative SNR to start,
    and uses a lower continuation threshold to avoid chopping syllables.

    ``margin_db`` remains accepted for API compatibility but is intentionally
    ignored: an absolute percentile margin is the failure mode this replaces.
    """
    if rms.size == 0:
        return np.zeros(0, dtype=bool)
    db = 20 * np.log10(np.maximum(rms, 1e-12))
    noise_db = float(np.percentile(db, 20))
    speech_db = float(np.percentile(db, 95))
    dynamic_db = max(0.0, speech_db - noise_db)
    start_snr = max(6.0, min(12.0, dynamic_db * 0.55))
    continue_snr = max(3.0, min(8.0, dynamic_db * 0.35))
    start_threshold = noise_db + start_snr
    continue_threshold = noise_db + continue_snr

    active = np.zeros(len(db), dtype=bool)
    speaking = False
    hangover_frames = max(1, int(round(0.08 / HOP)))
    remaining = 0
    for index, level in enumerate(db):
        if not speaking and level >= start_threshold:
            speaking = True
        if speaking:
            if level >= continue_threshold:
                remaining = hangover_frames
            elif remaining > 0:
                remaining -= 1
            else:
                speaking = False
        active[index] = speaking

    # Keep a small pre-roll so the coverage score does not punish consonant
    # attacks immediately before an energy crossing.
    preroll_frames = max(1, int(round(0.03 / HOP)))
    if active.any():
        original = active.copy()
        for offset in range(1, preroll_frames + 1):
            active[:-offset] |= original[offset:]
    return active


# -------- 정답 없이 재는 지표 -------------------------------------------------


def words_of(payload: dict) -> list[dict]:
    return [w for w in payload.get("words", []) if w.get("type") == "word"]


def m_onset(payload: dict, rms: np.ndarray, win: float = 0.12) -> float | None:
    ws = words_of(payload)
    if not ws:
        return None
    k = max(1, int(win / HOP))
    deltas = []
    for w in ws:
        i = int(w["start"] / HOP)
        a0, a1, b0, b1 = max(0, i - k), i, i, min(len(rms), i + k)
        if a1 <= a0 or b1 <= b0:
            continue
        deltas.append(20 * np.log10(rms[b0:b1].mean() + 1e-12)
                      - 20 * np.log10(rms[a0:a1].mean() + 1e-12))
    return round(float(np.mean(deltas)), 2) if deltas else None


def m_gap(payload: dict, rms: np.ndarray, min_gap: float = 0.30) -> tuple[float | None, int]:
    ws = words_of(payload)
    if len(ws) < 2:
        return None, 0
    sp, gp, n = [], [], 0
    for w in ws:
        a, b = int(w["start"] / HOP), min(int(w["end"] / HOP), len(rms))
        if b > a:
            sp.append(20 * np.log10(rms[a:b].mean() + 1e-12))
    for x, y in zip(ws, ws[1:], strict=False):
        if y["start"] - x["end"] >= min_gap:
            n += 1
            a, b = int(x["end"] / HOP), min(int(y["start"] / HOP), len(rms))
            if b > a:
                gp.append(20 * np.log10(rms[a:b].mean() + 1e-12))
    if not sp or not gp:
        return None, n
    return round(float(np.mean(sp) - np.mean(gp)), 1), n


def gap_decisions(
    payload: dict,
    rms: np.ndarray,
    *,
    review_min_s: float = REVIEW_GAP_MIN_S,
    auto_min_s: float = AUTO_GAP_MIN_S,
    auto_min_contrast_db: float = AUTO_GAP_MIN_CONTRAST_DB,
    auto_min_right_onset_db: float = AUTO_GAP_MIN_RIGHT_ONSET_DB,
) -> list[dict]:
    """Score every cut-candidate gap and classify it as auto-cut or review."""
    words = words_of(payload)
    if len(words) < 2:
        return []

    speech_levels = []
    for word in words:
        start = max(0, int(float(word["start"]) / HOP))
        end = min(len(rms), int(float(word["end"]) / HOP))
        if end > start:
            speech_levels.append(20 * np.log10(rms[start:end].mean() + 1e-12))
    speech_level = float(np.mean(speech_levels)) if speech_levels else None
    onset_frames = max(1, int(round(0.12 / HOP)))
    decisions = []
    for left_index, (left, right) in enumerate(zip(words, words[1:], strict=False)):
        gap_start = float(left["end"])
        gap_end = float(right["start"])
        duration = gap_end - gap_start
        if duration + 1e-9 < review_min_s:
            continue
        start = max(0, int(gap_start / HOP))
        end = min(len(rms), int(gap_end / HOP))
        gap_level = (
            float(20 * np.log10(rms[start:end].mean() + 1e-12))
            if end > start else None
        )
        contrast = (
            speech_level - gap_level
            if speech_level is not None and gap_level is not None else None
        )
        right_frame = max(0, min(len(rms), int(gap_end / HOP)))
        before = rms[max(0, right_frame - onset_frames):right_frame]
        after = rms[right_frame:min(len(rms), right_frame + onset_frames)]
        right_onset = (
            float(
                20 * np.log10(after.mean() + 1e-12)
                - 20 * np.log10(before.mean() + 1e-12)
            )
            if before.size and after.size else None
        )
        review_reasons = []
        if duration < auto_min_s:
            review_reasons.append("duration")
        if contrast is None or contrast < auto_min_contrast_db:
            review_reasons.append("contrast")
        if right_onset is None or right_onset < auto_min_right_onset_db:
            review_reasons.append("right_onset")
        decisions.append({
            "left_word_index": left_index,
            "right_word_index": left_index + 1,
            "left_text": str(left.get("text", "")),
            "right_text": str(right.get("text", "")),
            "start": round(gap_start, 3),
            "end": round(gap_end, 3),
            "duration_s": round(duration, 3),
            "speech_level_db": round(speech_level, 2) if speech_level is not None else None,
            "gap_level_db": round(gap_level, 2) if gap_level is not None else None,
            "contrast_db": round(contrast, 2) if contrast is not None else None,
            "right_onset_db": round(right_onset, 2) if right_onset is not None else None,
            "decision": "auto" if not review_reasons else "review",
            "review_reasons": review_reasons,
        })
    return decisions


def m_coverage(payload: dict, mask: np.ndarray) -> float | None:
    cov = np.zeros_like(mask)
    for w in words_of(payload):
        a, b = int(w["start"] / HOP), min(int(w["end"] / HOP), len(mask))
        if b > a:
            cov[a:b] = True
    s = mask.sum()
    return round(float((cov & mask).sum() / s), 3) if s else None


def m_repetition(text: str) -> float:
    t = re.sub(r"[\s.,!?。、]+", "", text)
    if len(t) < 12:
        return 0.0
    grams = [t[i:i + 3] for i in range(len(t) - 2)]
    c = Counter(grams)
    return round(sum(v - 1 for v in c.values() if v > 1) / len(grams), 3)


# -------- CER ----------------------------------------------------------------


def normalize_for_cer(s: str) -> str:
    """구두점·공백을 제거한다. ASR 마다 구두점 습관이 달라서, 그대로 비교하면
    실제 오류가 아니라 문장부호·대소문자 취향을 측정하게 된다."""
    s = unicodedata.normalize("NFC", s).casefold()
    return "".join(c for c in s
                   if not c.isspace() and unicodedata.category(c)[0] not in ("P", "S"))


def edit_distance(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(hypothesis: str, reference: str) -> float | None:
    ref = normalize_for_cer(reference)
    if not ref:
        return None
    return round(edit_distance(normalize_for_cer(hypothesis), ref) / len(ref), 4)


def best_cer(
    hypothesis: str,
    reference: str,
    alternatives: list[str] | None = None,
) -> tuple[float | None, int]:
    """Score against every valid transcript order and return the best match."""
    candidates = [reference, *(alternatives or [])]
    scores = [cer(hypothesis, candidate) for candidate in candidates]
    valid = [(value, index) for index, value in enumerate(scores) if value is not None]
    return min(valid, default=(None, 0), key=lambda item: item[0])


def lexical_hypothesis(payload: dict) -> str:
    """Exclude separately typed audio events from lexical error scoring."""
    words = payload.get("words")
    if not isinstance(words, list):
        return str(payload.get("text") or "")
    spoken = [
        str(item.get("text") or "")
        for item in words
        if isinstance(item, dict) and item.get("type") == "word"
    ]
    return "".join(spoken) if spoken else str(payload.get("text") or "")


# -------- 실행 ---------------------------------------------------------------


def find_media(media: Path, stem: str) -> Path | None:
    return next(
        (media / f"{stem}{extension}" for extension in MEDIA_EXTENSIONS
         if (media / f"{stem}{extension}").exists()),
        None,
    )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_reference(
    reference: Path | None,
    media: Path,
    *,
    require_human_ground_truth: bool = False,
    require_verified_ground_truth: bool = False,
    required_languages: tuple[str, ...] = (),
    required_conditions: tuple[str, ...] = (),
) -> list[str]:
    """Validate the executable provenance contract, including media hashes."""
    strict_reference = require_human_ground_truth or require_verified_ground_truth
    if reference is None or not reference.exists():
        return ["reference file is required"] if strict_reference else []
    try:
        payload = json.loads(reference.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"reference is unreadable: {exc}"]
    if not isinstance(payload, dict):
        return ["reference root must be an object"]
    about = payload.get("_about")
    clips = payload.get("clips")
    issues: list[str] = []
    if not isinstance(about, dict):
        issues.append("reference _about must be an object")
        about = {}
    if not isinstance(clips, dict) or not clips:
        issues.append("reference clips must be a non-empty object")
        return issues

    reference_kind = about.get("kind")
    human = reference_kind == "human_ground_truth"
    validated_corpus = reference_kind == "validated_corpus_ground_truth"
    if require_human_ground_truth and not human:
        issues.append("reference is not marked kind=human_ground_truth")
    if require_verified_ground_truth and reference_kind not in VERIFIED_REFERENCE_KINDS:
        issues.append(
            "reference is not marked kind=human_ground_truth or "
            "kind=validated_corpus_ground_truth"
        )
    if human or validated_corpus or strict_reference:
        if not isinstance(about.get("language"), str) or not about.get("language", "").strip():
            issues.append("verified reference requires _about.language")
        if not isinstance(about.get("license"), str) or not about.get("license", "").strip():
            issues.append("verified reference requires _about.license")
    if human or require_human_ground_truth:
        if not isinstance(about.get("annotators"), int) or about.get("annotators", 0) < 2:
            issues.append("human reference requires at least two annotators")
        if not isinstance(about.get("adjudicated_at"), str) or not re.fullmatch(
            r"\d{4}-\d{2}-\d{2}", about.get("adjudicated_at", "")
        ):
            issues.append("human reference requires adjudicated_at in YYYY-MM-DD format")
    if validated_corpus or (
        require_verified_ground_truth and reference_kind == "validated_corpus_ground_truth"
    ):
        for field in ("source_dataset", "dataset_revision", "validation_protocol_uri"):
            if not isinstance(about.get(field), str) or not about.get(field, "").strip():
                issues.append(f"validated corpus reference requires _about.{field}")
        if not isinstance(about.get("native_recordings_per_sentence"), int) or about.get(
            "native_recordings_per_sentence", 0
        ) < 1:
            issues.append(
                "validated corpus reference requires native_recordings_per_sentence >= 1"
            )
        if not isinstance(about.get("independent_validation"), bool) or not about.get(
            "independent_validation"
        ):
            issues.append("validated corpus reference requires independent_validation=true")

    covered_languages: set[str] = set()
    covered_conditions: set[str] = set()
    about_language = str(about.get("language", "")).strip().casefold()
    for clip_id, entry in clips.items():
        prefix = f"clip {clip_id}:"
        if not isinstance(entry, dict):
            issues.append(f"{prefix} entry must be an object")
            continue
        if not isinstance(entry.get("text"), str) or not entry.get("text", "").strip():
            issues.append(f"{prefix} text is required")
        if human or require_human_ground_truth:
            if entry.get("confidence") != "human_adjudicated":
                issues.append(f"{prefix} confidence must be human_adjudicated")
        if validated_corpus or (
            require_verified_ground_truth and reference_kind == "validated_corpus_ground_truth"
        ):
            confidence = entry.get("confidence")
            if confidence not in {"corpus_validated", "corpus_validated_derived"}:
                issues.append(
                    f"{prefix} confidence must be corpus_validated or "
                    "corpus_validated_derived"
                )
            if confidence == "corpus_validated_derived" and (
                not isinstance(entry.get("transformation"), str)
                or not entry.get("transformation", "").strip()
            ):
                issues.append(f"{prefix} derived corpus media requires transformation")
        if human or validated_corpus or strict_reference:
            if not isinstance(entry.get("source_uri"), str) or not entry.get("source_uri", "").strip():
                issues.append(f"{prefix} source_uri is required")
            if not isinstance(entry.get("consent_or_provenance"), str) or not entry.get(
                "consent_or_provenance", ""
            ).strip():
                issues.append(f"{prefix} consent_or_provenance is required")
            if entry.get("speech_origin") != "human":
                issues.append(f"{prefix} speech_origin must be human")
            conditions = entry.get("conditions")
            if not isinstance(conditions, list) or not conditions:
                issues.append(f"{prefix} conditions must be a non-empty array")
                conditions = []
            invalid_conditions = sorted({
                str(condition) for condition in conditions
                if not isinstance(condition, str) or condition not in REFERENCE_CONDITIONS
            })
            if invalid_conditions:
                issues.append(
                    f"{prefix} unsupported condition(s): {', '.join(invalid_conditions)}"
                )
            covered_conditions.update(
                condition for condition in conditions
                if isinstance(condition, str) and condition in REFERENCE_CONDITIONS
            )
            language = entry.get("language")
            if not isinstance(language, str) or not language.strip():
                language = None if about_language == "multilingual" else about_language
            if not language:
                issues.append(f"{prefix} language is required for a multilingual reference")
            else:
                canonical = canonical_language_code(language)
                if canonical:
                    covered_languages.add(canonical)
            if "multi_speaker" in conditions and (
                not isinstance(entry.get("speaker_count"), int)
                or entry.get("speaker_count", 0) < 2
            ):
                issues.append(f"{prefix} multi_speaker requires speaker_count >= 2")
            if "long_pause" in conditions and (
                not isinstance(entry.get("longest_pause_s"), (int, float))
                or entry.get("longest_pause_s", 0) < 0.4
            ):
                issues.append(f"{prefix} long_pause requires longest_pause_s >= 0.4")
            alternatives = entry.get("text_alternatives")
            if alternatives is not None and (
                not isinstance(alternatives, list)
                or not alternatives
                or any(
                    not isinstance(candidate, str) or not candidate.strip()
                    for candidate in alternatives
                )
            ):
                issues.append(f"{prefix} text_alternatives must contain non-empty strings")
            if "overlap_speech" in conditions:
                if (
                    not isinstance(entry.get("speaker_count"), int)
                    or entry.get("speaker_count", 0) < 2
                ):
                    issues.append(f"{prefix} overlap_speech requires speaker_count >= 2")
                if (
                    not isinstance(entry.get("overlap_s"), (int, float))
                    or entry.get("overlap_s", 0) < 0.3
                ):
                    issues.append(f"{prefix} overlap_speech requires overlap_s >= 0.3")
                if not isinstance(alternatives, list) or not alternatives:
                    issues.append(
                        f"{prefix} overlap_speech requires text_alternatives"
                    )
        expected_hash = entry.get("media_sha256")
        if human or validated_corpus or strict_reference or expected_hash is not None:
            if not isinstance(expected_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_hash):
                issues.append(f"{prefix} media_sha256 must be 64 lowercase hex characters")
                continue
            source = find_media(media, str(clip_id))
            if source is None:
                issues.append(f"{prefix} media file is missing")
            elif file_sha256(source) != expected_hash:
                issues.append(f"{prefix} media_sha256 does not match {source.name}")
    invalid_required = sorted(set(required_conditions) - REFERENCE_CONDITIONS)
    if invalid_required:
        issues.append(f"unsupported required condition(s): {', '.join(invalid_required)}")
    missing_languages = sorted(set(required_languages) - covered_languages)
    if missing_languages:
        issues.append(f"reference is missing required language(s): {', '.join(missing_languages)}")
    missing_conditions = sorted(set(required_conditions) - covered_conditions)
    if missing_conditions:
        issues.append(
            f"reference is missing required condition(s): {', '.join(missing_conditions)}"
        )
    return issues


def reference_coverage(reference: Path | None) -> dict[str, dict[str, int]]:
    """Summarize declared language and recording-condition coverage."""
    if reference is None or not reference.exists():
        return {"languages": {}, "conditions": {}, "speech_origins": {}}
    try:
        payload = json.loads(reference.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"languages": {}, "conditions": {}, "speech_origins": {}}
    if not isinstance(payload, dict) or not isinstance(payload.get("clips"), dict):
        return {"languages": {}, "conditions": {}, "speech_origins": {}}
    about = payload.get("_about") if isinstance(payload.get("_about"), dict) else {}
    default_language = str(about.get("language", "")).strip().casefold()
    languages: Counter = Counter()
    conditions: Counter = Counter()
    origins: Counter = Counter()
    for entry in payload["clips"].values():
        if not isinstance(entry, dict):
            continue
        language = entry.get("language") or (
            default_language if default_language != "multilingual" else None
        )
        if isinstance(language, str) and language.strip():
            canonical = canonical_language_code(language)
            if canonical:
                languages[canonical] += 1
        declared_conditions = entry.get("conditions", [])
        if not isinstance(declared_conditions, list):
            declared_conditions = []
        for condition in declared_conditions:
            if isinstance(condition, str):
                conditions[condition] += 1
        origin = entry.get("speech_origin")
        if isinstance(origin, str):
            origins[origin] += 1
    return {
        "languages": dict(sorted(languages.items())),
        "conditions": dict(sorted(conditions.items())),
        "speech_origins": dict(sorted(origins.items())),
    }


def evaluate(transcripts: Path, media: Path,
             reference: Path | None = None) -> list[dict]:
    ref_data = {}
    if reference and reference.exists():
        raw = json.loads(reference.read_text(encoding="utf-8"))
        ref_data = {k: v for k, v in raw.get("clips", raw).items()
                    if isinstance(v, dict) and v.get("text")}

    rows = []
    for p in sorted(transcripts.glob("*.json")):
        payload = json.loads(p.read_text(encoding="utf-8"))
        src = find_media(media, p.stem)
        row: dict = {"clip": p.stem, "n_words": len(words_of(payload))}
        if src is not None:
            pcm = load_pcm(src)
            if pcm.size:
                rms = frame_rms(pcm)
                row["onset"] = m_onset(payload, rms)
                gap_db, n_gaps = m_gap(payload, rms)
                row["gap_db"] = gap_db
                row["n_gaps"] = n_gaps
                gaps = gap_decisions(payload, rms)
                row["gaps"] = gaps
                row["n_auto_gaps"] = sum(
                    gap["decision"] == "auto" for gap in gaps
                )
                row["n_review_gaps"] = sum(
                    gap["decision"] == "review" for gap in gaps
                )
                vad = speech_mask(rms)
                row["vad_active_ratio"] = round(float(vad.mean()), 3)
                row["coverage"] = m_coverage(payload, vad)
        row["repetition"] = m_repetition(payload.get("text", ""))
        if p.stem in ref_data:
            reference_entry = ref_data[p.stem]
            alternatives = reference_entry.get("text_alternatives")
            if not isinstance(alternatives, list):
                alternatives = []
            row["cer"], row["cer_reference_variant"] = best_cer(
                lexical_hypothesis(payload),
                reference_entry["text"],
                alternatives,
            )
            reference_variants = [reference_entry["text"], *alternatives]
            reference_repetition = m_repetition(
                reference_variants[row["cer_reference_variant"]]
            )
            row["reference_repetition"] = reference_repetition
            row["repetition_excess"] = round(
                max(0.0, row["repetition"] - reference_repetition), 3
            )
            row["n_reference_variants"] = 1 + len(alternatives)
            row["ref_confidence"] = reference_entry.get("confidence")
            row["reference_language"] = reference_entry.get("language")
            row["reference_conditions"] = reference_entry.get("conditions", [])
        rows.append(row)
    return rows


def summarize(rows: list[dict]) -> dict:
    def avg(key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return round(sum(vals) / len(vals), 3) if vals else None

    scored = [r for r in rows if r.get("cer") is not None]
    language_cer: dict[str, list[float]] = {}
    condition_cer: dict[str, list[float]] = {}
    strata: dict[str, dict[str, float | int]] = {}
    for row in scored:
        language = canonical_language_code(row.get("reference_language"))
        if language:
            language_cer.setdefault(language, []).append(float(row["cer"]))
        conditions = row.get("reference_conditions", [])
        if isinstance(conditions, list):
            for condition in conditions:
                if isinstance(condition, str):
                    condition_cer.setdefault(condition, []).append(float(row["cer"]))
                    if language:
                        key = f"{language}/{condition}"
                        item = strata.setdefault(key, {
                            "n_scored": 0,
                            "cer_total": 0.0,
                            "n_gaps": 0,
                            "n_auto_gaps": 0,
                        })
                        item["n_scored"] += 1
                        item["cer_total"] += float(row["cer"])
                        item["n_gaps"] += int(row.get("n_gaps", 0))
                        item["n_auto_gaps"] += int(row.get("n_auto_gaps", 0))
    worst = max(scored, key=lambda row: float(row["cer"]), default=None)
    sorted_cers = sorted(float(row["cer"]) for row in scored)
    p95_cer = (
        sorted_cers[max(0, math.ceil(len(sorted_cers) * 0.95) - 1)]
        if sorted_cers else None
    )
    return {
        "n_clips": len(rows),
        "n_words": sum(r["n_words"] for r in rows),
        "onset_db": avg("onset"),
        "gap_db": avg("gap_db"),
        "n_gaps_total": sum(r.get("n_gaps", 0) for r in rows),
        "n_auto_gaps_total": sum(r.get("n_auto_gaps", 0) for r in rows),
        "n_review_gaps_total": sum(r.get("n_review_gaps", 0) for r in rows),
        "vad_active_ratio": avg("vad_active_ratio"),
        "coverage": avg("coverage"),
        "repetition": avg("repetition"),
        "repetition_excess": avg("repetition_excess"),
        "cer": avg("cer"),
        "max_clip_cer": float(worst["cer"]) if worst is not None else None,
        "max_clip_cer_clip": worst.get("clip") if worst is not None else None,
        "p95_clip_cer": p95_cer,
        "cer_by_language": {
            language: round(sum(values) / len(values), 4)
            for language, values in sorted(language_cer.items())
        },
        "cer_by_condition": {
            condition: round(sum(values) / len(values), 4)
            for condition, values in sorted(condition_cer.items())
        },
        "language_condition_strata": {
            key: {
                "n_scored": int(item["n_scored"]),
                "cer": round(float(item["cer_total"]) / int(item["n_scored"]), 4),
                "n_gaps": int(item["n_gaps"]),
                "n_auto_gaps": int(item["n_auto_gaps"]),
            }
            for key, item in sorted(strata.items())
        },
        "n_scored": len(scored),
    }


def reference_metadata(reference: Path | None) -> dict:
    if reference is None or not reference.exists():
        return {}
    try:
        payload = json.loads(reference.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    about = payload.get("_about") if isinstance(payload, dict) else None
    return about if isinstance(about, dict) else {}


def quality_gate(
    rows: list[dict],
    reference_about: dict,
    *,
    max_cer: float = 0.15,
    max_clip_cer: float | None = 0.25,
    max_language_cer: float | None = 0.20,
    max_condition_cer: float | None = 0.25,
    max_p95_clip_cer: float | None = None,
    max_stratum_cer: float | None = None,
    max_repetition: float = 0.25,
    min_scored: int = 1,
    require_human_ground_truth: bool = False,
    require_verified_ground_truth: bool = False,
    min_gap_db: float | None = None,
    min_gaps_total: int | None = None,
    min_auto_gaps_total: int | None = None,
    min_onset_db: float | None = None,
    min_coverage: float | None = None,
    min_stratum_scored: int | None = None,
    min_gaps_per_stratum: int | None = None,
    min_auto_gaps_per_stratum: int | None = None,
    reference_issues: list[str] | None = None,
    required_languages: tuple[str, ...] = (),
    required_conditions: tuple[str, ...] = (),
) -> dict:
    summary = summarize(rows)
    issues: list[str] = []
    if summary["n_scored"] < min_scored:
        issues.append(
            f"only {summary['n_scored']} reference-scored clip(s); need at least {min_scored}"
        )
    if summary["cer"] is not None and summary["cer"] > max_cer:
        issues.append(f"mean CER {summary['cer']:.1%} exceeds {max_cer:.1%}")
    if (
        max_clip_cer is not None
        and summary["max_clip_cer"] is not None
        and summary["max_clip_cer"] > max_clip_cer
    ):
        issues.append(
            f"clip {summary['max_clip_cer_clip']} CER "
            f"{summary['max_clip_cer']:.1%} exceeds {max_clip_cer:.1%}"
        )
    if max_language_cer is not None:
        for language, value in summary["cer_by_language"].items():
            if value > max_language_cer:
                issues.append(
                    f"language {language} mean CER {value:.1%} exceeds "
                    f"{max_language_cer:.1%}"
                )
    if max_condition_cer is not None:
        for condition, value in summary["cer_by_condition"].items():
            if value > max_condition_cer:
                issues.append(
                    f"condition {condition} mean CER {value:.1%} exceeds "
                    f"{max_condition_cer:.1%}"
                )
    if (
        max_p95_clip_cer is not None
        and summary["p95_clip_cer"] is not None
        and summary["p95_clip_cer"] > max_p95_clip_cer
    ):
        issues.append(
            f"P95 clip CER {summary['p95_clip_cer']:.1%} exceeds "
            f"{max_p95_clip_cer:.1%}"
        )
    expected_strata = {
        f"{language}/{condition}"
        for language in required_languages
        for condition in required_conditions
    }
    observed_strata = summary["language_condition_strata"]
    for key in sorted(expected_strata or observed_strata.keys()):
        item = observed_strata.get(key)
        if item is None:
            issues.append(f"required language-condition stratum is missing: {key}")
            continue
        if min_stratum_scored is not None and item["n_scored"] < min_stratum_scored:
            issues.append(
                f"stratum {key} has {item['n_scored']} scored clip(s); "
                f"need at least {min_stratum_scored}"
            )
        if max_stratum_cer is not None and item["cer"] > max_stratum_cer:
            issues.append(
                f"stratum {key} mean CER {item['cer']:.1%} exceeds "
                f"{max_stratum_cer:.1%}"
            )
        if min_gaps_per_stratum is not None and item["n_gaps"] < min_gaps_per_stratum:
            issues.append(
                f"stratum {key} has {item['n_gaps']} gap(s); "
                f"need at least {min_gaps_per_stratum}"
            )
        if (
            min_auto_gaps_per_stratum is not None
            and item["n_auto_gaps"] < min_auto_gaps_per_stratum
        ):
            issues.append(
                f"stratum {key} has {item['n_auto_gaps']} auto gap(s); "
                f"need at least {min_auto_gaps_per_stratum}"
            )
    # Natural repeated phrases in the verified reference are not hallucinations.
    # For unscored/legacy rows, retain the historical raw-repetition behavior.
    worst_raw_repetition = max(
        (row.get("repetition", 0.0) for row in rows), default=0.0
    )
    worst_repetition = max(
        (row.get("repetition_excess", row.get("repetition", 0.0)) for row in rows),
        default=0.0,
    )
    if worst_repetition > max_repetition:
        issues.append(
            f"worst excess repetition {worst_repetition:.3f} exceeds "
            f"{max_repetition:.3f}"
        )
    for key, threshold, label in (
        ("gap_db", min_gap_db, "mean gap contrast"),
        ("onset_db", min_onset_db, "mean onset contrast"),
        ("coverage", min_coverage, "mean speech coverage"),
    ):
        if threshold is None:
            continue
        value = summary.get(key)
        if value is None:
            issues.append(f"{label} is unavailable; media-backed signal scoring is required")
        elif value < threshold:
            issues.append(f"{label} {value:.3f} is below {threshold:.3f}")
    if min_gaps_total is not None and summary["n_gaps_total"] < min_gaps_total:
        issues.append(
            f"only {summary['n_gaps_total']} cut-candidate gap(s); need at least {min_gaps_total}")
    if (
        min_auto_gaps_total is not None
        and summary["n_auto_gaps_total"] < min_auto_gaps_total
    ):
        issues.append(
            f"only {summary['n_auto_gaps_total']} auto-cut-qualified gap(s); "
            f"need at least {min_auto_gaps_total}"
        )
    issues.extend(reference_issues or [])
    reference_kind = reference_about.get("kind")
    if require_human_ground_truth:
        if reference_kind != "human_ground_truth":
            issues.append(
                "reference is not marked kind=human_ground_truth; reviewed/model-consensus text cannot satisfy this gate"
            )
        if not isinstance(reference_about.get("annotators"), int) or reference_about.get("annotators", 0) < 2:
            issues.append("human ground truth requires at least two recorded annotators")
        if not reference_about.get("adjudicated_at"):
            issues.append("human ground truth requires an adjudicated_at date")
        if not reference_about.get("license"):
            issues.append("human ground truth requires a recorded license")
    if require_verified_ground_truth:
        if reference_kind not in VERIFIED_REFERENCE_KINDS:
            issues.append(
                "reference is not verified ground truth; expected human_ground_truth "
                "or validated_corpus_ground_truth"
            )
        if reference_kind == "validated_corpus_ground_truth":
            for field in ("source_dataset", "dataset_revision", "validation_protocol_uri"):
                if not reference_about.get(field):
                    issues.append(f"validated corpus ground truth requires {field}")
            if not reference_about.get("independent_validation"):
                issues.append(
                    "validated corpus ground truth requires independent_validation=true"
                )
    return {
        "passed": not issues,
        "issues": issues,
        "thresholds": {
            "max_cer": max_cer,
            "max_clip_cer": max_clip_cer,
            "max_language_cer": max_language_cer,
            "max_condition_cer": max_condition_cer,
            "max_p95_clip_cer": max_p95_clip_cer,
            "max_stratum_cer": max_stratum_cer,
            "max_repetition": max_repetition,
            "min_scored": min_scored,
            "require_human_ground_truth": require_human_ground_truth,
            "require_verified_ground_truth": require_verified_ground_truth,
            "min_gap_db": min_gap_db,
            "min_gaps_total": min_gaps_total,
            "min_auto_gaps_total": min_auto_gaps_total,
            "min_onset_db": min_onset_db,
            "min_coverage": min_coverage,
            "min_stratum_scored": min_stratum_scored,
            "min_gaps_per_stratum": min_gaps_per_stratum,
            "min_auto_gaps_per_stratum": min_auto_gaps_per_stratum,
            "required_languages": list(required_languages),
            "required_conditions": list(required_conditions),
        },
        "reference_kind": reference_kind,
        "worst_repetition": worst_repetition,
        "worst_raw_repetition": worst_raw_repetition,
        "repetition_metric": "hypothesis_minus_best_reference",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate ASR output for video-use")
    ap.add_argument("--transcripts", type=Path, required=True)
    ap.add_argument("--media", type=Path, required=True)
    ap.add_argument("--reference", type=Path, default=None)
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--gate", action="store_true", help="Exit non-zero when regression thresholds fail")
    ap.add_argument(
        "--profile",
        choices=sorted(QUALITY_PROFILES),
        default="standard",
        help="Named threshold set; explicit threshold flags override profile values",
    )
    ap.add_argument("--max-cer", type=float, default=None)
    ap.add_argument(
        "--max-clip-cer",
        type=float,
        default=None,
        help="Fail when any scored clip exceeds this CER",
    )
    ap.add_argument(
        "--max-language-cer",
        type=float,
        default=None,
        help="Fail when a reference language's mean CER exceeds this value",
    )
    ap.add_argument(
        "--max-condition-cer",
        type=float,
        default=None,
        help="Fail when a recording condition's mean CER exceeds this value",
    )
    ap.add_argument("--max-p95-clip-cer", type=float, default=None)
    ap.add_argument("--max-stratum-cer", type=float, default=None)
    ap.add_argument("--max-repetition", type=float, default=None)
    ap.add_argument("--min-scored", type=int, default=None)
    ap.add_argument("--min-stratum-scored", type=int, default=None)
    ap.add_argument("--min-gaps-per-stratum", type=int, default=None)
    ap.add_argument("--min-auto-gaps-per-stratum", type=int, default=None)
    ap.add_argument("--require-human-ground-truth", action="store_true")
    ap.add_argument(
        "--require-verified-ground-truth",
        action="store_true",
        help=(
            "Accept either project-adjudicated human_ground_truth or an independently "
            "validated public corpus reference; model consensus never qualifies"
        ),
    )
    ap.add_argument("--min-gap-db", type=float, default=None)
    ap.add_argument("--min-gaps-total", type=int, default=None)
    ap.add_argument(
        "--min-auto-gaps-total",
        type=int,
        default=None,
        help=(
            "Require gaps that individually satisfy >=500ms, >=6dB contrast, "
            "and >=3dB right-onset thresholds"
        ),
    )
    ap.add_argument("--min-onset-db", type=float, default=None)
    ap.add_argument("--min-coverage", type=float, default=None)
    ap.add_argument(
        "--require-languages",
        default="",
        help="Comma-separated reference languages required by the gate, e.g. ko,ja,zh",
    )
    ap.add_argument(
        "--require-conditions",
        default="",
        help=(
            "Comma-separated conditions: clean,noise,music,multi_speaker,"
            "long_pause,overlap_speech"
        ),
    )
    args = ap.parse_args()

    for name, value in QUALITY_PROFILES[args.profile].items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    if args.profile == "release":
        args.require_verified_ground_truth = True
        if not args.require_languages:
            args.require_languages = "ja,ko,zh"
        if not args.require_conditions:
            args.require_conditions = (
                "clean,noise,music,multi_speaker,long_pause,overlap_speech"
            )

    required_languages = tuple(sorted({
        canonical_language_code(value)
        for value in args.require_languages.split(",") if value.strip()
    } - {None}))
    required_conditions = tuple(sorted({
        value.strip().casefold()
        for value in args.require_conditions.split(",") if value.strip()
    }))

    if not args.transcripts.is_dir():
        sys.exit(f"not a directory: {args.transcripts}")

    rows = evaluate(args.transcripts.resolve(), args.media.resolve(), args.reference)
    if not rows:
        sys.exit("no transcripts found")

    print(f"{'클립':<20}{'단어':>6}{'온셋dB':>8}{'간격dB':>8}{'간격':>6}"
          f"{'자동':>6}{'검토':>6}{'커버':>8}{'반복':>7}{'CER':>8}")
    print("-" * 88)
    for r in rows:
        def f(k, spec=".1f", pct=False, row=r):
            v = row.get(k)
            if v is None:
                return "  -  "
            return format(v, ".1%") if pct else format(v, spec)
        print(f"{r['clip'][:19]:<20}{r['n_words']:>6}{f('onset'):>8}{f('gap_db'):>8}"
              f"{r.get('n_gaps', 0):>6}{r.get('n_auto_gaps', 0):>6}"
              f"{r.get('n_review_gaps', 0):>6}{f('coverage', pct=True):>8}"
              f"{f('repetition', '.2f'):>7}{f('cer', pct=True):>8}")

    s = summarize(rows)
    print("-" * 76)
    print("요약")
    for k, v in s.items():
        print(f"  {k:<16} {v}")
    about = reference_metadata(args.reference)
    if s["cer"] is not None:
        if about.get("kind") == "human_ground_truth":
            print("\n  CER 기준: 사람이 청취하고 교차 검수한 human_ground_truth")
        elif about.get("kind") == "validated_corpus_ground_truth":
            print("\n  CER 기준: 독립 검증 절차가 기록된 validated_corpus_ground_truth")
        else:
            print("\n  주의: human_ground_truth 표시가 없는 CER 기준본이다.")
            print("        모델 합의/언어 검수본이면 절대값이 아니라 상대 비교로만 읽어라.")

    reference_issues = validate_reference(
        args.reference,
        args.media.resolve(),
        require_human_ground_truth=args.require_human_ground_truth,
        require_verified_ground_truth=args.require_verified_ground_truth,
        required_languages=required_languages,
        required_conditions=required_conditions,
    ) if args.gate else []
    gate = quality_gate(
        rows,
        about,
        max_cer=args.max_cer,
        max_clip_cer=args.max_clip_cer,
        max_language_cer=args.max_language_cer,
        max_condition_cer=args.max_condition_cer,
        max_p95_clip_cer=args.max_p95_clip_cer,
        max_stratum_cer=args.max_stratum_cer,
        max_repetition=args.max_repetition,
        min_scored=args.min_scored,
        require_human_ground_truth=args.require_human_ground_truth,
        require_verified_ground_truth=args.require_verified_ground_truth,
        min_gap_db=args.min_gap_db,
        min_gaps_total=args.min_gaps_total,
        min_auto_gaps_total=args.min_auto_gaps_total,
        min_onset_db=args.min_onset_db,
        min_coverage=args.min_coverage,
        min_stratum_scored=args.min_stratum_scored,
        min_gaps_per_stratum=args.min_gaps_per_stratum,
        min_auto_gaps_per_stratum=args.min_auto_gaps_per_stratum,
        reference_issues=reference_issues,
        required_languages=required_languages,
        required_conditions=required_conditions,
    ) if args.gate else None
    if gate is not None:
        print(f"\n회귀 게이트: {'PASS' if gate['passed'] else 'FAIL'}")
        for issue in gate["issues"]:
            print(f"  - {issue}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({
            "document_type": "nu_video_use_asr_quality_report",
            "schema_version": "1.0",
            "profile": args.profile,
            "rows": rows, "summary": s, "reference": about,
            "reference_coverage": reference_coverage(args.reference),
            "reference_issues": reference_issues, "gate": gate,
        },
                                        ensure_ascii=False, indent=1), encoding="utf-8")
    if gate is not None and not gate["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
