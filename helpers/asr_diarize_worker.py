"""화자 분리 워커 — 전사본에 speaker_id 를 채워 넣는 후처리.

왜 직접 만드는가: pyannote 는 HuggingFace 게이트 모델이라 토큰과 약관 동의가
필요하다. 반면 video-use 가 화자 정보로 실제로 하는 일은 두 가지뿐이다.

  1. pack_transcripts 가 화자가 바뀌는 지점에서 구문을 끊는다
  2. 화자 전환 컷에 여백을 준다 (SKILL.md: 보통 400~600ms)

둘 다 **구문 단위**로 "누가 말하는지"만 알면 된다. 겹쳐 말하기 처리나 DER
최적화가 필요한 문제가 아니다. 그래서 게이트 없는 SpeechBrain ECAPA 임베딩과
응집 군집화로 그 수준까지만 푼다.

측정된 성능. 배정이 확인된 구문들을 오려 붙여 **화자 수를 아는 오디오**를 만들고
(1명 / 2명 / 3명), 그 위에서 임계값을 훑었다:

      케이스   정답   0.45  0.55  0.65  0.75  0.85
      truth1    1      1     1     1     1     1
      truth2    2      3     3     3     2     2
      truth3    3      4     4     4     2     2

      평균절대오차       0.67  0.67  0.67  0.33  0.33

  **군집화 자체는 정확하다.** 같은 오디오에 --num-speakers 를 주면 1/2/3 을
  전부 맞췄다(3/3). 실제 클립에서도 배정이 정확했다:
      speaker_0: 왜 자꾸 무리해요? 죽고 싶어요?
      speaker_1: 아니, 죽고 싶지 않습니다

  **자동 화자 수 추정은 여전히 신뢰할 수 없다.** 임계를 올리면 과분할은 줄지만
  3명을 2명으로 합쳐 버린다 — 어떤 값도 3명을 맞추지 못했다. 구문이 1초 안팎이면
  ECAPA 임베딩이 화자보다 발화 내용에 흔들리기 때문이다.

  => **화자 수를 알면 반드시 --num-speakers 로 넘겨라.** 모르면 2명까지는 그럭저럭
     맞지만 3명 이상은 기대하지 마라. 화자 정확도가 편집 품질을 좌우하는 작업이면
     Scribe 를 쓰는 게 맞다.

  (합성 케이스 3개는 작은 표본이다. 절대 수치가 아니라 임계값 선택의 근거로만 읽어라.)

그 밖의 한계:
  - 겹쳐 말하기를 다루지 못한다. 한 구문에 화자 하나만 배정된다.
  - 구문이 0.6초 미만이면 임베딩을 건너뛰고 이웃 구문의 화자를 물려받는다.

Usage:
    <qwen-python> helpers/asr_diarize_worker.py <audio.wav> \
        --transcript t.json --out t.json [--num-speakers 2]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


MIN_PHRASE_S = 0.6      # 이보다 짧은 구문은 임베딩이 불안정해 이웃에 위임
SILENCE_BREAK = 0.5     # pack_transcripts 와 같은 기준


def phrases_from_words(words: list[dict]) -> list[dict]:
    """단어 목록을 침묵 기준으로 구문으로 묶는다 (pack_transcripts 와 동일 규칙)."""
    phrases: list[dict] = []
    cur: list[dict] = []
    prev_end: float | None = None
    for w in words:
        if w["type"] != "word":
            continue
        if prev_end is not None and w["start"] - prev_end >= SILENCE_BREAK and cur:
            phrases.append({"start": cur[0]["start"], "end": cur[-1]["end"], "words": cur})
            cur = []
        cur.append(w)
        prev_end = w["end"]
    if cur:
        phrases.append({"start": cur[0]["start"], "end": cur[-1]["end"], "words": cur})
    return phrases


def main() -> None:
    ap = argparse.ArgumentParser(description="Phrase-level speaker labelling")
    ap.add_argument("audio", nargs="?")
    ap.add_argument("--transcript")
    ap.add_argument("--out")
    ap.add_argument("--manifest",
                    help="배치 모드. [{audio,transcript,out}] JSON. ECAPA 로드가 "
                         "파일마다 반복되면 후처리가 전사보다 6배 비싸진다.")
    ap.add_argument("--num-speakers", type=int, default=None,
                    help="아는 경우 지정. 생략하면 코사인 거리 임계로 추정한다.")
    ap.add_argument("--threshold", type=float, default=0.75,
                    help="응집 군집화 코사인 거리 임계. 낮을수록 잘게 나눈다. "
                         "0.75 는 합성 정답 실험에서 평균절대오차가 가장 낮았다 "
                         "(0.65 의 0.67 대비 0.33). 이전 기본값 0.65 는 2명을 "
                         "3명으로 쪼갰다.")
    ap.add_argument("--max-speakers", type=int, default=6)
    args = ap.parse_args()

    if args.manifest:
        jobs = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    elif args.audio and args.transcript and args.out:
        jobs = [{"audio": args.audio, "transcript": args.transcript, "out": args.out}]
    else:
        ap.error("단일 파일 모드는 audio + --transcript + --out, "
                 "배치 모드는 --manifest 가 필요합니다")

    import torch
    from sklearn.cluster import AgglomerativeClustering
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import FetchConfig

    # 모델은 한 번만 로드한다. 파일마다 다시 만들면 후처리가 전사보다 6배 비싸진다.
    source = "speechbrain/spkrec-ecapa-voxceleb"
    contract = json.loads(
        Path(__file__).resolve().with_name("asr_models.json").read_text(encoding="utf-8"))
    revision = contract.get("postprocess_models", {}).get(source)
    encoder = EncoderClassifier.from_hparams(
        source=source,
        savedir=str(Path.home() / "asr-lab/results/_sb_ecapa"),
        fetch_config=FetchConfig(revision=revision),
        run_opts={"device": "cuda" if torch.cuda.is_available() else "cpu"})
    args.model_revision = revision
    log(f"[diarize] encoder loaded ({len(jobs)} job(s))")

    for job_i, job in enumerate(jobs, start=1):
        _label_one(job, encoder, torch, AgglomerativeClustering, args, job_i, len(jobs))


def _label_one(job, encoder, torch, AgglomerativeClustering, args, job_i, n_jobs) -> None:
    payload = json.loads(Path(job["transcript"]).read_text(encoding="utf-8"))
    phrases = phrases_from_words(payload["words"])
    if not phrases:
        log(f"[diarize] [{job_i}/{n_jobs}] no words — nothing to label")
        Path(job["out"]).write_text(json.dumps(payload, ensure_ascii=False),
                                    encoding="utf-8")
        return

    # torchaudio.load now routes through torchcodec, which needs a matching
    # FFmpeg build and is not reliably installable here. The caller always
    # hands us 16kHz mono PCM, so the stdlib reader is enough — and removes a
    # fragile dependency from the chain.
    import wave as wavemod

    with wavemod.open(job["audio"], "rb") as f:
        sr = f.getframerate()
        n_ch = f.getnchannels()
        raw = f.readframes(f.getnframes())
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if n_ch > 1:
        pcm = pcm.reshape(-1, n_ch).mean(axis=1)
    if sr != 16000:
        raise SystemExit(f"expected 16kHz audio, got {sr}Hz")
    wav = torch.from_numpy(pcm).unsqueeze(0)

    embs, usable = [], []
    for i, ph in enumerate(phrases):
        a, b = int(ph["start"] * sr), int(ph["end"] * sr)
        seg = wav[:, max(0, a):min(wav.shape[1], b)]
        if seg.shape[1] < MIN_PHRASE_S * sr:
            continue
        with torch.no_grad():
            e = encoder.encode_batch(seg).squeeze().cpu().numpy()
        embs.append(e / (np.linalg.norm(e) + 1e-9))
        usable.append(i)

    if len(usable) < 2:
        # 화자를 나눌 근거가 없다. 전부 한 명으로 둔다.
        labels_by_phrase = {i: 0 for i in range(len(phrases))}
        n_spk = 1
    else:
        X = np.vstack(embs)
        if args.num_speakers:
            clus = AgglomerativeClustering(
                n_clusters=min(args.num_speakers, len(X)), metric="cosine",
                linkage="average")
        else:
            clus = AgglomerativeClustering(
                n_clusters=None, distance_threshold=args.threshold,
                metric="cosine", linkage="average")
        labels = clus.fit_predict(X)

        if not args.num_speakers and len(set(labels)) > args.max_speakers:
            clus = AgglomerativeClustering(n_clusters=args.max_speakers,
                                           metric="cosine", linkage="average")
            labels = clus.fit_predict(X)

        labels_by_phrase = {
            phrase_index: int(label)
            for phrase_index, label in zip(usable, labels, strict=True)
        }
        # 임베딩하기엔 짧았던 구문은 시간상 가장 가까운 구문의 화자를 물려받는다.
        for i in range(len(phrases)):
            if i in labels_by_phrase:
                continue
            near = min(labels_by_phrase,
                       key=lambda j: abs(phrases[j]["start"] - phrases[i]["start"]),
                       default=None)
            labels_by_phrase[i] = labels_by_phrase[near] if near is not None else 0
        n_spk = len(set(labels_by_phrase.values()))

    for i, ph in enumerate(phrases):
        spk = f"speaker_{labels_by_phrase[i]}"
        for w in ph["words"]:
            w["speaker_id"] = spk

    payload["_diarization"] = {
        "method": "speechbrain-ecapa + agglomerative",
        "requested_num_speakers": args.num_speakers,
        "n_speakers": n_spk,
        "n_phrases": len(phrases),
        "threshold": args.threshold,
        "model": "speechbrain/spkrec-ecapa-voxceleb",
        "model_revision": args.model_revision,
        "note": "phrase-level; no overlap handling",
    }
    Path(job["out"]).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    log(f"[diarize] [{job_i}/{n_jobs}] {Path(job['audio']).name} "
        f"{len(phrases)} phrases ({len(usable)} embedded) → {n_spk} speaker(s)")


if __name__ == "__main__":
    main()
