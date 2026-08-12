"""WhisperX 워커 — WhisperX 전용 환경 안에서 실행되는 어댑터.

이 파일은 프로젝트 venv 가 아니라 **WhisperX 가 설치된 별도 인터프리터**로
실행된다. WhisperX 가 `torch==2.8` 을 강제해서 다른 엔진과 한 환경에 공존할 수
없기 때문이다. `asr_local.py` 가 이 스크립트를 서브프로세스로 띄우고 stdout 의
JSON 만 받아간다.

의존성을 프로젝트 밖에 두는 대가로 얻는 것: 프로젝트 venv 는 94MB 로 유지되고,
Scribe 만 쓰는 세션은 아무것도 추가 설치하지 않아도 된다.

출력은 `--out` 으로 지정한 파일에 쓴다. stdout 으로 넘기지 않는 이유는
whisperx 와 pyannote 가 자체 로거로 stdout 에 진행 상황을 찍기 때문이다 —
스트림을 파싱하면 그 로그가 섞여 JSON 이 깨진다.

Usage (직접 실행할 일은 거의 없다):
    <whisperx-python> helpers/asr_whisperx_worker.py <audio.wav> \
        --out result.json --language ko --model medium
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

MIN_GAP = 0.02


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def model_contract() -> dict:
    path = Path(__file__).resolve().with_name("asr_models.json")
    return json.loads(path.read_text(encoding="utf-8"))


def pinned_snapshot(repo: str, revision: str) -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id=repo, revision=revision)


def to_scribe(words: list[dict], text: str, lang: str | None) -> dict:
    """[{text,start,end}] → Scribe 스키마. spacing 엔트리를 사이에 끼운다.

    spacing 은 장식이 아니다. pack_transcripts 가 여기서 구문을 끊고,
    컷 후보가 이 간격에서 나온다.
    """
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
        entry = {"text": t, "start": round(s, 3), "end": round(e, 3),
                 "type": "word", "speaker_id": w.get("speaker_id")}
        if w.get("score") is not None:
            entry["align_score"] = round(float(w["score"]), 4)
        out.append(entry)
        prev_end = e
    return {"language_code": lang, "text": text.strip(), "words": out}


def main() -> None:
    ap = argparse.ArgumentParser(description="WhisperX worker (Scribe schema on stdout)")
    ap.add_argument("audio", nargs="?", help="단일 파일 모드의 오디오 경로")
    ap.add_argument("--out", help="단일 파일 모드의 결과 JSON 경로")
    ap.add_argument("--manifest",
                    help="배치 모드. [{audio,out,language}] JSON 파일. 모델을 한 번만 "
                         "로드하므로 파일당 10초가 넘는 로드 비용을 한 번으로 줄인다.")
    ap.add_argument("--model", default="medium")
    ap.add_argument("--language", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compute-type", default="float16")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--no-align", action="store_true",
                    help="강제정렬 생략. 단어 경계 정확도가 떨어지므로 진단용으로만.")
    args = ap.parse_args()

    import torch
    import torchaudio
    import whisperx
    from whisperx.asr import N_SAMPLES, log_mel_spectrogram

    # "auto" is the caller-side default; whisperx wants a concrete torch device
    # string and raises on anything else. Resolve it here, where torch exists.
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = args.compute_type
    if device == "cpu" and compute_type == "float16":
        compute_type = "int8"   # no fp16 path on CPU
    log(f"[worker] device={device} compute_type={compute_type}")

    if args.manifest:
        jobs = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    elif args.audio and args.out:
        jobs = [{"audio": args.audio, "out": args.out, "language": args.language}]
    else:
        ap.error("단일 파일 모드는 audio + --out, 배치 모드는 --manifest 가 필요합니다")

    contract = model_contract()
    model_spec = contract.get("whisperx_models", {}).get(args.model)
    model_ref = (
        pinned_snapshot(model_spec["repo"], model_spec["revision"])
        if isinstance(model_spec, dict) else args.model
    )
    t0 = time.time()
    model = whisperx.load_model(model_ref, device, compute_type=compute_type)
    load_s = time.time() - t0
    log(f"[worker] model loaded in {load_s:.1f}s  ({len(jobs)} job(s))")

    # 정렬 모델은 언어마다 하나씩만 로드해 재사용한다. 로드가 4초쯤 걸려서
    # 파일마다 다시 만들면 배치 전체가 그만큼 느려진다.
    align_cache: dict[str, tuple] = {}

    def detect_language(audio) -> tuple[str, float]:
        """Run WhisperX's detector while retaining the probability it discards."""
        model_n_mels = model.model.feat_kwargs.get("feature_size")
        segment = log_mel_spectrogram(
            audio[:N_SAMPLES],
            n_mels=model_n_mels if model_n_mels is not None else 80,
            padding=0 if audio.shape[0] >= N_SAMPLES else N_SAMPLES - audio.shape[0],
        )
        encoder_output = model.model.encode(segment)
        language_token, probability = model.model.model.detect_language(
            encoder_output
        )[0][0]
        return language_token[2:-2], float(probability)

    for idx, job in enumerate(jobs, start=1):
        audio_path = job["audio"]
        lang_req = job.get("language") or args.language
        audio = whisperx.load_audio(audio_path)
        duration = len(audio) / 16000.0

        detection_s = 0.0
        language_probability = None
        if lang_req:
            language = lang_req
        else:
            detection_started = time.time()
            language, language_probability = detect_language(audio)
            detection_s = time.time() - detection_started

        t0 = time.time()
        result = model.transcribe(audio, batch_size=args.batch_size, language=language)
        asr_s = time.time() - t0

        words: list[dict] = []
        aligned, align_s = False, 0.0
        if not args.no_align:
            try:
                t0 = time.time()
                if language not in align_cache:
                    align_spec = contract.get("whisperx_aligners", {}).get(language)
                    torchaudio_spec = contract.get(
                        "whisperx_torchaudio_aligners", {}).get(language)
                    if isinstance(torchaudio_spec, dict):
                        expected = str(torchaudio_spec["version"])
                        actual = torchaudio.__version__.split("+", 1)[0]
                        if actual != expected:
                            raise RuntimeError(
                                f"torchaudio {actual} does not match ASR contract {expected}"
                            )
                    align_ref = (
                        pinned_snapshot(align_spec["repo"], align_spec["revision"])
                        if isinstance(align_spec, dict) else None
                    )
                    align_cache[language] = whisperx.load_align_model(
                        language_code=language, device=device, model_name=align_ref)
                am, meta = align_cache[language]
                a = whisperx.align(result["segments"], am, meta, audio, device,
                                   return_char_alignments=False)
                align_s = time.time() - t0
                for seg in a["segments"]:
                    for w in seg.get("words", []):
                        if w.get("start") is None or w.get("end") is None:
                            continue
                        words.append({"text": w["word"], "start": float(w["start"]),
                                      "end": float(w["end"]), "score": w.get("score")})
                aligned = True
            except Exception as e:  # noqa: BLE001 - 정렬 없이라도 결과를 낸다
                log(f"[worker] alignment unavailable for '{language}': "
                    f"{type(e).__name__}: {e}")

        if not words:
            # 정렬 실패 시 세그먼트 단위로라도 내보내되, aligned=False 로 표시한다.
            for seg in result["segments"]:
                words.append({"text": seg["text"].strip(), "start": float(seg["start"]),
                              "end": float(seg["end"])})

        text = "".join(s["text"] for s in result["segments"])
        payload = to_scribe(words, text, language)
        align_spec = contract.get("whisperx_aligners", {}).get(language)
        torchaudio_spec = contract.get("whisperx_torchaudio_aligners", {}).get(language)
        payload["_engine"] = {
            "name": f"whisperx-{args.model}",
            "aligned": aligned,
            "detected_language": language,
            "language_probability": (
                round(language_probability, 6)
                if language_probability is not None else None
            ),
            "language_detection_s": round(detection_s, 3),
            "language_detection_revision": (
                model_spec.get("revision") if isinstance(model_spec, dict) else None
            ),
            "load_s": round(load_s, 2),
            "asr_s": round(asr_s, 2),
            "align_s": round(align_s, 2),
            "audio_s": round(duration, 2),
            "rtf": round((asr_s + align_s) / max(duration, 1e-6), 3),
            "model_revision": model_spec.get("revision") if isinstance(model_spec, dict) else None,
            "align_revision": (
                align_spec.get("revision") if isinstance(align_spec, dict)
                else (
                    f"torchaudio=={torchaudio_spec['version']}:{torchaudio_spec['bundle']}"
                    if isinstance(torchaudio_spec, dict) else None
                )
            ),
            "align_backend": (
                "huggingface" if isinstance(align_spec, dict)
                else ("torchaudio" if isinstance(torchaudio_spec, dict) else None)
            ),
        }
        out = Path(job["out"])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        log(f"[worker] [{idx}/{len(jobs)}] {Path(audio_path).name} "
            f"{duration:.1f}s lang={language} words={len(words)} "
            f"asr={asr_s:.1f}s align={align_s:.1f}s → {out.name}")


if __name__ == "__main__":
    main()
