"""Qwen3-ASR 워커 — Qwen3 전용 환경 안에서 실행되는 어댑터.

WhisperX 워커와 같은 이유로 분리되어 있다. 이쪽은 transformers 5.x + torch
cu128 을 쓰고, WhisperX 는 torch 2.8 을 강제하므로 한 환경에 공존할 수 없다.

이 엔진이 필요한 이유는 속도도 정확도도 아니라 **컷 후보** 때문이다. 중국어와
일본어는 정서법에 띄어쓰기가 없어서 wav2vec2 강제정렬(WhisperX)이 단어 사이
시간을 전부 글자 안으로 흡수해 버린다 — 측정 결과 중국어 163단어에서 간격이
0개였다. 간격이 없으면 침묵 기반 컷 후보가 성립하지 않고(Hard Rule 6·7),
takes_packed.md 도 끊기지 않은 한 덩어리가 된다. Qwen3 의 ForcedAligner 는
같은 소재에서 25개의 간격을 만들고 그 간격은 실제로 6.2dB 조용하다.

2단 구성이다:
  1. Qwen3-ASR         → 텍스트
  2. Qwen3-ForcedAligner → 그 텍스트의 단어별 타임스탬프

Usage:
    <qwen-python> helpers/asr_qwen_worker.py <audio.wav> --out r.json --language ko
    <qwen-python> helpers/asr_qwen_worker.py --manifest jobs.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

MIN_GAP = 0.02

# ForcedAligner 는 언어를 영문 이름으로 받는다.
LANG_NAME = {
    "ko": "Korean", "en": "English", "zh": "Chinese", "ja": "Japanese",
    "yue": "Cantonese", "fr": "French", "de": "German", "it": "Italian",
    "pt": "Portuguese", "ru": "Russian", "es": "Spanish",
}
# 위 11개가 ForcedAligner 지원 언어의 전부다. 그 밖의 언어는 ASR 은 되지만
# 타임스탬프가 없어서 video-use 에는 쓸 수 없다.
ALIGNABLE = set(LANG_NAME)


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def to_scribe(words: list[dict], text: str, lang: str | None) -> dict:
    out: list[dict] = []
    prev_end: float | None = None
    for w in words:
        t = (w.get("text") or "").strip()
        if not t:
            continue
        s, e = float(w["start"]), float(w["end"])
        if prev_end is not None and s - prev_end >= MIN_GAP:
            out.append({"text": " ", "start": round(prev_end, 3),
                        "end": round(s, 3), "type": "spacing"})
        out.append({"text": t, "start": round(s, 3), "end": round(e, 3),
                    "type": "word", "speaker_id": None})
        prev_end = e
    return {"language_code": lang, "text": text.strip(), "words": out}


def main() -> None:
    ap = argparse.ArgumentParser(description="Qwen3-ASR worker")
    ap.add_argument("audio", nargs="?")
    ap.add_argument("--out")
    ap.add_argument("--manifest", help="배치 모드. [{audio,out,language}]")
    ap.add_argument("--model", default="Qwen/Qwen3-ASR-1.7B-hf")
    ap.add_argument("--aligner", default="Qwen/Qwen3-ForcedAligner-0.6B-hf")
    ap.add_argument("--language", default=None)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    args = ap.parse_args()

    if args.manifest:
        jobs = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    elif args.audio and args.out:
        jobs = [{"audio": args.audio, "out": args.out, "language": args.language}]
    else:
        ap.error("단일 파일 모드는 audio + --out, 배치 모드는 --manifest 가 필요합니다")

    import torch
    from transformers import (AutoModelForMultimodalLM,
                              AutoModelForTokenClassification, AutoProcessor)

    t0 = time.time()
    proc = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.model, device_map="auto", dtype=torch.float16)
    al_proc = AutoProcessor.from_pretrained(args.aligner)
    # 정렬기는 반드시 float32. fp16 으로 올리면 오디오 특징(float32)과 가중치가
    # 어긋나 "Input type (float) and bias type (c10::Half)" 로 죽는다. 0.6B 라
    # 메모리 부담도 없다.
    al_model = AutoModelForTokenClassification.from_pretrained(
        args.aligner, device_map="auto", dtype=torch.float32)
    load_s = time.time() - t0
    log(f"[worker] models loaded in {load_s:.1f}s  ({len(jobs)} job(s))")

    for idx, job in enumerate(jobs, start=1):
        audio_path = job["audio"]
        lang = job.get("language") or args.language
        lang_name = LANG_NAME.get(lang, lang)

        t0 = time.time()
        inputs = proc.apply_transcription_request(
            audio=audio_path, language=lang_name).to(model.device, model.dtype)
        out_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens)
        gen = out_ids[:, inputs["input_ids"].shape[1]:]
        text = proc.decode(gen, return_format="transcription_only")[0]
        asr_s = time.time() - t0

        words: list[dict] = []
        aligned, align_s = False, 0.0
        if lang in ALIGNABLE and text.strip():
            try:
                t0 = time.time()
                ai, word_lists = al_proc.prepare_forced_aligner_inputs(
                    audio=audio_path, transcript=text, language=lang_name)
                ai = ai.to(al_model.device)
                with torch.no_grad():
                    logits = al_model(**ai).logits
                stamps = al_proc.decode_forced_alignment(
                    logits=logits, input_ids=ai["input_ids"], word_lists=word_lists,
                    timestamp_token_id=al_model.config.timestamp_token_id)[0]
                align_s = time.time() - t0
                for w in stamps:
                    words.append({"text": w["text"], "start": float(w["start_time"]),
                                  "end": float(w["end_time"])})
                aligned = True
            except Exception as e:  # noqa: BLE001
                log(f"[worker] alignment failed for '{lang}': {type(e).__name__}: {e}")
        elif lang not in ALIGNABLE:
            log(f"[worker] '{lang}' is outside the aligner's 11 supported languages "
                f"— no word timestamps will be produced")

        payload = to_scribe(words, text, lang)
        payload["_engine"] = {
            "name": f"qwen3-{args.model.split('/')[-1]}",
            "aligned": aligned,
            "load_s": round(load_s, 2),
            "asr_s": round(asr_s, 2),
            "align_s": round(align_s, 2),
            "rtf": None,
        }
        out = Path(job["out"])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        log(f"[worker] [{idx}/{len(jobs)}] {Path(audio_path).name} lang={lang} "
            f"words={len(words)} asr={asr_s:.1f}s align={align_s:.1f}s → {out.name}")


if __name__ == "__main__":
    main()
