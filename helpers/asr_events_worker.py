"""오디오 이벤트 태깅 워커 — 전사본에 (웃음)(박수) 같은 비언어 신호를 넣는다.

SKILL.md 는 오디오 이벤트를 **비트 신호**로 쓴다: "(laughs)(sighs)(applause) 는
비트를 표시한다. 웃음 자체가 비트이므로 그 뒤까지 늘려라." 로컬 ASR 엔진은
어느 것도 이걸 내주지 않아서 Scribe 대비 유일하게 남아 있던 결손이었다.

AudioSet 527 클래스로 학습된 AST 분류기를 창 단위로 밀어서 채운다. 게이트가
없고 Laughter / Applause / Sigh / Gasp / Cheering / Crying / Screaming 이 모두
클래스에 있다.

한계:
  - 창 단위(기본 2초)라 시작·끝이 그 해상도만큼 뭉툭하다. 컷을 이 경계에 직접
    붙이지 말고 근처 단어 경계로 스냅해야 한다(Hard Rule 6).
  - 배경음악이 크면 이벤트가 묻힌다.
  - 말과 겹친 웃음은 잡히지 않는 경우가 많다.

Usage:
    <qwen-python> helpers/asr_events_worker.py <audio.wav> \
        --transcript t.json --out t.json [--threshold 0.3]
"""

from __future__ import annotations

import argparse
import json
import sys
import wave
from pathlib import Path

import numpy as np


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def model_revision(model: str) -> str | None:
    contract = json.loads(
        Path(__file__).resolve().with_name("asr_models.json").read_text(encoding="utf-8"))
    return contract.get("postprocess_models", {}).get(model)


# 편집에서 비트로 쓸 만한 것만. Music/Speech/Silence 는 비트가 아니라 배경이라 뺀다.
BEAT_EVENTS = {
    "Laughter": "laughs",
    "Giggle": "laughs",
    "Chuckle, chortle": "laughs",
    "Belly laugh": "laughs",
    "Snicker": "laughs",
    "Applause": "applause",
    "Cheering": "cheering",
    "Crying, sobbing": "crying",
    "Sobbing": "crying",
    "Whimper": "crying",
    "Baby cry, infant cry": "crying",
    "Sigh": "sighs",
    "Gasp": "gasp",
    "Screaming": "scream",
    "Shout": "shout",
    "Whispering": "whisper",
}


def read_wav16k(path: str) -> np.ndarray:
    with wave.open(path, "rb") as f:
        if f.getframerate() != 16000:
            raise SystemExit(f"expected 16kHz, got {f.getframerate()}Hz")
        n_ch = f.getnchannels()
        pcm = np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16)
    pcm = pcm.astype(np.float32) / 32768.0
    if n_ch > 1:
        pcm = pcm.reshape(-1, n_ch).mean(axis=1)
    return pcm


def drop_overlapping_speech(
    spans: list[tuple[float, float, str, float]],
    spoken: list[tuple[float, float]],
) -> list[tuple[float, float, str, float]]:
    """전사된 단어와 겹치는 이벤트를 버린다.

    측정: 필터 없이 돌리면 검출된 이벤트의 **85% 가 단어와 겹쳤고**, 이벤트 구간의
    스펙트럼 평탄도(0.040)가 말소리(0.036)와 사실상 같았다. 진짜 한숨·숨소리는
    광대역 잡음이라 평탄도가 훨씬 높아야 한다 — 분류기가 대부분 말소리에 반응하고
    있었다는 뜻이다. 임계값을 0.20→0.60 으로 올려도 겹침 비율은 81~85% 로 줄지
    않아, 임계로는 해결되지 않는 실패 모드였다.

    필터를 적용하면 이벤트 수는 26 → 4 로 줄지만 남은 것들의 평탄도가 0.067 로
    말소리(0.030)의 2.2배가 되어, 비로소 비언어음의 서명을 갖는다.

    video-use 는 이벤트를 **비트 신호**로 쓴다("웃음 자체가 비트다"). 대사 위에
    찍힌 가짜 비트는 편집을 오도하므로 재현율보다 정밀도를 택한다.
    """
    def overlaps(a: float, b: float) -> bool:
        return any(not (we <= a or ws >= b) for ws, we in spoken)

    return [(s, e, lab, sc) for s, e, lab, sc in spans if not overlaps(s, e)]


def merge_spans(spans: list[tuple[float, float, str, float]],
                gap: float = 0.35) -> list[tuple[float, float, str, float]]:
    """같은 라벨이 이어지면 하나로 합친다. 창을 밀며 보므로 중복이 많다."""
    out: list[list] = []
    for s, e, label, score in sorted(spans, key=lambda x: (x[2], x[0])):
        if out and out[-1][2] == label and s - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], e)
            out[-1][3] = max(out[-1][3], score)
        else:
            out.append([s, e, label, score])
    return [tuple(x) for x in sorted(out, key=lambda x: x[0])]


def main() -> None:
    ap = argparse.ArgumentParser(description="Audio event tagging")
    ap.add_argument("audio", nargs="?")
    ap.add_argument("--transcript")
    ap.add_argument("--out")
    ap.add_argument("--manifest",
                    help="배치 모드. [{audio,transcript,out}] JSON. AST 로드가 "
                         "파일마다 반복되면 후처리가 전사보다 12배 비싸진다.")
    ap.add_argument("--window", type=float, default=2.0)
    ap.add_argument("--hop", type=float, default=1.0)
    ap.add_argument("--threshold", type=float, default=0.30,
                    help="시그모이드 확률 임계. 낮추면 오탐이 늘고, 오탐은 "
                         "존재하지 않는 비트를 만들어 편집을 오도한다.")
    ap.add_argument("--model", default="MIT/ast-finetuned-audioset-10-10-0.4593")
    args = ap.parse_args()

    if args.manifest:
        jobs = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    elif args.audio and args.transcript and args.out:
        jobs = [{"audio": args.audio, "transcript": args.transcript, "out": args.out}]
    else:
        ap.error("단일 파일 모드는 audio + --transcript + --out, "
                 "배치 모드는 --manifest 가 필요합니다")

    import torch
    from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

    # 모델은 한 번만 로드한다. 파일마다 다시 만들면 후처리가 전사보다 12배 비싸진다.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    revision = model_revision(args.model)
    fe = AutoFeatureExtractor.from_pretrained(args.model, revision=revision)
    model = AutoModelForAudioClassification.from_pretrained(
        args.model, revision=revision).to(device).eval()
    id2label = model.config.id2label
    log(f"[events] classifier loaded on {device} ({len(jobs)} job(s))")

    for job_i, job in enumerate(jobs, start=1):
        _tag_one(job, fe, model, id2label, torch, device, args, job_i, len(jobs))


def _tag_one(job, fe, model, id2label, torch, device, args, job_i, n_jobs) -> None:
    payload = json.loads(Path(job["transcript"]).read_text(encoding="utf-8"))
    pcm = read_wav16k(job["audio"])
    sr = 16000
    duration = len(pcm) / sr

    win_n, hop_n = int(args.window * sr), int(args.hop * sr)
    starts = list(range(0, max(1, len(pcm) - win_n + 1), hop_n)) or [0]

    music_idx = next((i for i, label in id2label.items() if label == "Music"), None)

    spans: list[tuple[float, float, str, float]] = []
    music_probs: list[float] = []
    for i in starts:
        chunk = pcm[i:i + win_n]
        if len(chunk) < sr * 0.4:
            continue
        inputs = fe(chunk, sampling_rate=sr, return_tensors="pt").to(device)
        with torch.no_grad():
            logits = model(**inputs).logits[0]
        # AudioSet 은 다중 라벨이라 softmax 가 아니라 sigmoid 로 읽는다.
        probs = torch.sigmoid(logits).cpu().numpy()
        if music_idx is not None:
            music_probs.append(float(probs[int(music_idx)]))
        for idx in np.argsort(probs)[::-1][:8]:
            label = id2label[int(idx)]
            if label in BEAT_EVENTS and probs[idx] >= args.threshold:
                spans.append((i / sr, min((i + win_n) / sr, duration),
                              BEAT_EVENTS[label], float(probs[idx])))

    merged = merge_spans(spans)
    spoken = [(w["start"], w["end"]) for w in payload["words"] if w["type"] == "word"]
    kept = drop_overlapping_speech(merged, spoken)
    dropped = len(merged) - len(kept)

    events = [{"text": f"({lab})", "start": round(s, 3), "end": round(e, 3),
               "type": "audio_event", "speaker_id": None, "confidence": round(sc, 3)}
              for s, e, lab, sc in kept]

    # 기존 엔트리와 시간순으로 병합한다. pack_transcripts 는 audio_event 를
    # 구문 텍스트에 포함시키므로 순서가 곧 읽는 순서가 된다.
    words = payload["words"] + events
    words.sort(key=lambda w: (w["start"], 0 if w["type"] != "audio_event" else 1))
    payload["words"] = words
    # 배경음악 커버리지. video-use 의 컷 후보는 단어 사이 침묵에서 나오는데
    # (Hard Rule 6·7), 음악이 깔린 소재에서는 그 "침묵"이 실제로는 조용하지
    # 않아 전제가 무너진다. 측정해 보면 이 데이터셋의 드라마 클립은 거의 모든
    # 창에서 Music 이 최상위였다. 편집자가 이걸 모르고 침묵 기반 컷을 신뢰하면
    # 잘못된 지점에서 자르게 되므로, 진단값으로 남긴다.
    music_ratio = (sum(1 for p in music_probs if p >= 0.5) / len(music_probs)
                   if music_probs else 0.0)
    payload["_events"] = {
        "model": args.model,
        "model_revision": model_revision(args.model),
        "window_s": args.window,
        "hop_s": args.hop,
        "threshold": args.threshold,
        "n_events": len(events),
        "n_dropped_overlapping_speech": dropped,
        "labels": sorted({e["text"] for e in events}),
        "music_coverage": round(music_ratio, 2),
        "music_note": ("배경음악이 우세합니다 — 침묵 기반 컷 후보를 신뢰하지 마세요"
                       if music_ratio >= 0.5 else None),
    }
    Path(job["out"]).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    log(f"[events] [{job_i}/{n_jobs}] {Path(job['audio']).name} "
        f"{len(events)} event(s) {sorted({e['text'] for e in events})} music={music_ratio:.0%}")


if __name__ == "__main__":
    main()
