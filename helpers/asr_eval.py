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
import json
import re
import subprocess
import sys
import tempfile
import unicodedata
import wave
from collections import Counter
from pathlib import Path

import numpy as np

SR = 16000
HOP = 0.01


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


def speech_mask(rms: np.ndarray, margin_db: float = 25.0) -> np.ndarray:
    db = 20 * np.log10(rms + 1e-12)
    return db > (np.percentile(db, 95) - margin_db)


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
    for x, y in zip(ws, ws[1:]):
        if y["start"] - x["end"] >= min_gap:
            n += 1
            a, b = int(x["end"] / HOP), min(int(y["start"] / HOP), len(rms))
            if b > a:
                gp.append(20 * np.log10(rms[a:b].mean() + 1e-12))
    if not sp or not gp:
        return None, n
    return round(float(np.mean(sp) - np.mean(gp)), 1), n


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
    실제 오류가 아니라 문장부호 취향을 측정하게 된다."""
    s = unicodedata.normalize("NFC", s)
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


# -------- 실행 ---------------------------------------------------------------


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
        src = next((media / f"{p.stem}{ext}"
                    for ext in (".mp4", ".mov", ".mkv", ".wav")
                    if (media / f"{p.stem}{ext}").exists()), None)
        row: dict = {"clip": p.stem, "n_words": len(words_of(payload))}
        if src is not None:
            pcm = load_pcm(src)
            if pcm.size:
                rms = frame_rms(pcm)
                row["onset"] = m_onset(payload, rms)
                gap_db, n_gaps = m_gap(payload, rms)
                row["gap_db"] = gap_db
                row["n_gaps"] = n_gaps
                row["coverage"] = m_coverage(payload, speech_mask(rms))
        row["repetition"] = m_repetition(payload.get("text", ""))
        if p.stem in ref_data:
            row["cer"] = cer(payload.get("text", ""), ref_data[p.stem]["text"])
            row["ref_confidence"] = ref_data[p.stem].get("confidence")
        rows.append(row)
    return rows


def summarize(rows: list[dict]) -> dict:
    def avg(key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return round(sum(vals) / len(vals), 3) if vals else None

    scored = [r for r in rows if r.get("cer") is not None]
    return {
        "n_clips": len(rows),
        "n_words": sum(r["n_words"] for r in rows),
        "onset_db": avg("onset"),
        "gap_db": avg("gap_db"),
        "n_gaps_total": sum(r.get("n_gaps", 0) for r in rows),
        "coverage": avg("coverage"),
        "repetition": avg("repetition"),
        "cer": avg("cer"),
        "n_scored": len(scored),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate ASR output for video-use")
    ap.add_argument("--transcripts", type=Path, required=True)
    ap.add_argument("--media", type=Path, required=True)
    ap.add_argument("--reference", type=Path, default=None)
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    if not args.transcripts.is_dir():
        sys.exit(f"not a directory: {args.transcripts}")

    rows = evaluate(args.transcripts.resolve(), args.media.resolve(), args.reference)
    if not rows:
        sys.exit("no transcripts found")

    print(f"{'클립':<20}{'단어':>6}{'온셋dB':>8}{'간격dB':>8}{'간격':>6}"
          f"{'커버':>8}{'반복':>7}{'CER':>8}")
    print("-" * 76)
    for r in rows:
        def f(k, spec=".1f", pct=False):
            v = r.get(k)
            if v is None:
                return "  -  "
            return format(v, ".1%") if pct else format(v, spec)
        print(f"{r['clip'][:19]:<20}{r['n_words']:>6}{f('onset'):>8}{f('gap_db'):>8}"
              f"{r.get('n_gaps', 0):>6}{f('coverage', pct=True):>8}"
              f"{f('repetition', '.2f'):>7}{f('cer', pct=True):>8}")

    s = summarize(rows)
    print("-" * 76)
    print("요약")
    for k, v in s.items():
        print(f"  {k:<16} {v}")
    if s["cer"] is not None:
        print("\n  주의: CER 의 기준본은 정답이 아니라 다중 엔진 합의 + 언어 검수로")
        print("        만든 검수본이다. 절대값이 아니라 엔진 간 상대 비교로 읽어라.")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"rows": rows, "summary": s},
                                        ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
