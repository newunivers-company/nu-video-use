"""보컬 분리 워커 — 배경음악을 걷어낸 스템을 만든다. 분석 전용.

**측정 결과: 컷 후보 품질에는 도움이 되지 않았다. 기본으로 켜지 마라.**

동기는 이랬다. video-use 의 컷 후보는 단어 사이 침묵에서 나오는데(Hard Rule
6·7), 스코어링된 소재에서는 그 "침묵" 이 조용하지 않다. 음악을 걷어내면
전제가 복원될 것으로 봤다.

첫 측정은 극적으로 보였다 — 같은 전사본의 간격을 믹스에서 재면 2.6dB,
보컬 스템에서 재면 14.3dB. 그런데 이건 **같은 구간을 다른 오디오로 잰 동어
반복**이다. 음악을 지웠으니 음악이 차 있던 구간이 조용해지는 건 당연하고,
컷의 품질과는 무관하다. 컷은 어차피 믹스에서 일어난다.

공정한 비교 — 중국어 13클립, qwen3, **실제 재생되는 믹스 기준**:

    전사 소스     믹스 기준 무음Δ    ≥400ms 컷 후보
    믹스 전사        5.5dB              149
    스템 전사        6.0dB              136

**+0.5dB 를 벌고 컷 후보 13개를 잃는다.** 게다가 믹스 전사본의 간격을 스템에서
재보면 13.3dB 로, 스템 전사본(13.5dB)과 사실상 같다 — 믹스 전사가 이미 간격
위치를 제대로 찾고 있었다는 뜻이다. 음악이 채우고 있었을 뿐이다.

전사 정확도에도 영향이 없었다(단어 1072 → 1068).

그래서 이 기능은 **남겨두되 옵트인**이다. 아직 검증하지 않은 용도가 있다:
음악에 묻힌 오디오 이벤트 검출, 그리고 음악이 대사를 실제로 가리는 극단적인
소재. 그런 소재가 생기면 다시 재보라 — 이 파일의 숫자는 이 데이터셋 기준이다.

**출력물에는 절대 쓰지 않는다.** 분리된 보컬은 아티팩트가 있고 음악이 빠져
있어 그대로 렌더하면 작품이 망가진다. 렌더는 언제나 원본 오디오로 한다.

스템은 캐시한다. 분리가 비싸다(클립당 5초 안팎).

Usage:
    <qwen-python> helpers/asr_separate_worker.py --manifest jobs.json
    <qwen-python> helpers/asr_separate_worker.py <in.wav> --out vocals.wav
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def separate_one(src: str, out: str, model: str, device: str) -> bool:
    """HTDemucs 로 보컬 스템을 뽑아 16kHz 모노 WAV 로 쓴다."""
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        # demucs 는 44.1kHz 스테레오를 기대한다. ASR 용 16k 모노를 그대로 넣으면
        # 품질이 크게 떨어진다.
        mix = work / "mix.wav"
        r = subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", src,
             "-vn", "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le", str(mix)],
            capture_output=True)
        if r.returncode != 0:
            log(f"[separate] audio extract failed for {src}")
            return False

        r = subprocess.run(
            [sys.executable, "-m", "demucs", "--two-stems", "vocals",
             "-n", model, "-o", str(work), "--device", device, str(mix)],
            capture_output=True, text=True)
        if r.returncode != 0:
            log(f"[separate] demucs failed: {r.stderr[-300:]}")
            return False

        try:
            vocals = next(work.rglob("vocals.wav"))
        except StopIteration:
            log("[separate] demucs produced no vocals stem")
            return False

        r = subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(vocals),
             "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(out_path)],
            capture_output=True)
        return r.returncode == 0 and out_path.exists()


def main() -> None:
    ap = argparse.ArgumentParser(description="Vocal stem separation (analysis only)")
    ap.add_argument("audio", nargs="?")
    ap.add_argument("--out")
    ap.add_argument("--manifest", help="배치 모드. [{audio,out}] JSON")
    ap.add_argument("--model", default="htdemucs")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    if args.manifest:
        jobs = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    elif args.audio and args.out:
        jobs = [{"audio": args.audio, "out": args.out}]
    else:
        ap.error("단일 파일 모드는 audio + --out, 배치 모드는 --manifest 가 필요합니다")

    ok = 0
    for i, job in enumerate(jobs, start=1):
        if Path(job["out"]).exists():
            log(f"[separate] [{i}/{len(jobs)}] cached: {Path(job['out']).name}")
            ok += 1
            continue
        if separate_one(job["audio"], job["out"], args.model, args.device):
            ok += 1
            log(f"[separate] [{i}/{len(jobs)}] {Path(job['audio']).name} → "
                f"{Path(job['out']).name}")
    log(f"[separate] {ok}/{len(jobs)} done")
    sys.exit(0 if ok == len(jobs) else 1)


if __name__ == "__main__":
    main()
