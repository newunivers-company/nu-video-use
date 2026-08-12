"""렌더 결과를 기계 판정한다 — SKILL.md 7단계(자체 검증)의 자동화 버전.

이 파이프라인의 버그는 예외 없이 **"성공적으로 렌더된, 재생되는 파일"** 을
만든다. ffmpeg 는 거의 에러를 내지 않고 뭔가를 만들어 낸다. 실제로 이 저장소에서
찾은 결함 일곱 건이 전부 그랬다: 컷마다 26.67ms 씩 밀리는 오디오, 필러박스가
어긋난 캔버스, 24fps 로 강제된 30fps 소재, 플랫폼 UI 에 가린 자막. 어느 것도
종료 코드로는 드러나지 않는다.

그래서 검증을 사람의 주의력에 맡기면 안 된다. `timeline_view --edl --rendered`
는 이미지를 만들어 주지만 **누군가 그걸 봐야** 한다. 실제로 "마지막 컷이 검은
화면으로 끝난다" 는 문제도 그렇게밖에 못 잡았다. 이 파일은 같은 판정을 숫자로
내려서 pass/fail 로 만든다.

Usage:
    python helpers/verify.py <edl.json> --rendered final.mp4
    python helpers/verify.py <edl.json> --rendered final.mp4 --json report.json
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import wave
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np

try:
    from edl import range_timeline_duration, transition_duration_after
    from validate_edl import validate_edl
except ImportError:
    from helpers.edl import range_timeline_duration, transition_duration_after
    from helpers.validate_edl import validate_edl

SR = 48000
MAX_AV_DRIFT_MS = 60.0


# -------- 결과 표현 -----------------------------------------------------------


@dataclass
class Finding:
    check: str
    severity: str          # fail | warn | accepted | inconclusive | skipped
    message: str
    at: float | None = None


@dataclass
class Report:
    findings: list[Finding] = field(default_factory=list)
    measures: dict = field(default_factory=dict)
    # EDL 의 `accept` 목록에 있는 점검은 실패가 아니라 인지된 선택으로 낮춘다.
    # 모든 지적이 결함인 것은 아니다 — 예컨대 소스가 페이드아웃 위에 내레이션을
    # 얹어 끝나면, 검은 프레임은 물려받은 의도이지 실수가 아니다. 그렇다고 점검을
    # 지워 버리면 다음 편집에서 진짜 실수를 놓친다. 그래서 **EDL 에 기록으로**
    # 남기게 한다: "봤고, 의도한 것이다".
    accepted: set[str] = field(default_factory=set)
    strict_inconclusive: bool = False

    def fail(self, check: str, msg: str, at: float | None = None) -> None:
        sev = "accepted" if check in self.accepted else "fail"
        if sev == "accepted":
            msg = f"(EDL 에서 인지됨) {msg}"
        self.findings.append(Finding(check, sev, msg, at))

    def warn(self, check: str, msg: str, at: float | None = None) -> None:
        self.findings.append(Finding(check, "warn", msg, at))

    def inconclusive(self, check: str, msg: str, at: float | None = None) -> None:
        self.findings.append(Finding(check, "inconclusive", msg, at))

    def skipped(self, check: str, msg: str) -> None:
        self.findings.append(Finding(check, "skipped", msg))

    @property
    def failed(self) -> bool:
        return any(
            f.severity == "fail"
            or (self.strict_inconclusive and f.severity == "inconclusive")
            for f in self.findings
        )


# -------- 측정 유틸 -----------------------------------------------------------


def probe(path: Path, entries: str, stream: str | None = None) -> dict:
    cmd = ["ffprobe", "-v", "error"]
    if stream:
        cmd += ["-select_streams", stream]
    cmd += ["-show_entries", entries, "-of", "json", str(path)]
    return json.loads(subprocess.run(cmd, capture_output=True, text=True,
                                     check=True).stdout)


def decode_audio(path: Path) -> np.ndarray:
    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "a.wav"
        r = subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(path),
             "-vn", "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", str(wav)],
            capture_output=True)
        if r.returncode != 0 or not wav.exists():
            return np.zeros(0)
        with wave.open(str(wav), "rb") as f:
            return np.frombuffer(f.readframes(f.getnframes()),
                                 dtype=np.int16).astype(np.float64) / 32768.0


def decoded_video_timing(path: Path, expected_fps: float | None = None) -> dict:
    """Measure the displayed frame timeline without trusting rate headers.

    ``r_frame_rate`` is an ffprobe heuristic. Millisecond-quantized concat
    timestamps made a real 24fps edit advertise 120fps, so frame-count/rate
    reported a 3.6s render as 0.7s. Stream frame timestamps keep memory bounded
    while measuring the duration and cadence a player actually displays.
    """
    process = subprocess.Popen(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_frames", "-show_entries",
            "frame=best_effort_timestamp_time,duration_time",
            "-of", "csv=p=0", str(path),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    first = previous = last = None
    last_duration = 0.0
    frame_count = 0
    max_period_error = 0.0
    target_period = 1.0 / expected_fps if expected_fps and expected_fps > 0 else None
    assert process.stdout is not None
    for raw in process.stdout:
        parts = raw.strip().split(",")
        try:
            timestamp = float(parts[0])
        except (IndexError, ValueError):
            continue
        try:
            duration = float(parts[1]) if len(parts) > 1 and parts[1] else 0.0
        except ValueError:
            duration = 0.0
        if first is None:
            first = timestamp
        if previous is not None and target_period is not None:
            max_period_error = max(max_period_error, abs(timestamp - previous - target_period))
        previous = last = timestamp
        last_duration = duration or last_duration
        frame_count += 1
    if process.wait() != 0 or first is None or last is None or frame_count == 0:
        raise RuntimeError(f"could not measure decoded video timing: {path}")
    if last_duration <= 0 and frame_count > 1:
        last_duration = (last - first) / (frame_count - 1)
    duration_s = max(0.0, last - first + last_duration)
    return {
        "duration_s": duration_s,
        "frame_count": frame_count,
        "average_fps": frame_count / duration_s if duration_s > 0 else 0.0,
        "max_period_error_ms": max_period_error * 1000.0,
    }


def frame_stats(path: Path, t: float) -> tuple[float, float, float] | None:
    """한 프레임의 (평균 밝기, 표준편차, 어두운 픽셀 비율) — 밝기는 0..1 정규화.

    어두운 픽셀 비율을 따로 내는 이유: 자막이 얹힌 검은 프레임은 글자 때문에
    표준편차가 올라가 "단색이 아니다" 로 통과해 버린다. 실측하면 정상 프레임은
    어두운 픽셀이 8~25%, 검게 페이드된 꼬리는 92~98% 였다 — 이쪽이 훨씬 잘 갈린다.
    """
    with tempfile.TemporaryDirectory() as td:
        png = Path(td) / "f.png"
        r = subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
             "-ss", f"{max(0.0, t):.3f}", "-i", str(path), "-frames:v", "1",
             "-vf", "scale=160:-2,format=gray", str(png)],
            capture_output=True)
        if r.returncode != 0 or not png.exists():
            return None
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(png), "-f", "rawvideo",
             "-pix_fmt", "gray", "-"],
            capture_output=True).stdout
    if not raw:
        return None
    a = np.frombuffer(raw, dtype=np.uint8).astype(np.float64) / 255.0
    return float(a.mean()), float(a.std()), float((a < 0.06).mean())


def parse_srt(path: Path) -> list[tuple[float, float, str]]:
    def secs(stamp: str) -> float:
        h, m, rest = stamp.split(":")
        s, ms = rest.split(",")
        return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0

    cues = []
    for block in path.read_text(encoding="utf-8").split("\n\n"):
        lines = [x for x in block.splitlines() if x.strip()]
        if len(lines) < 3:
            continue
        m = re.match(r"(\S+) --> (\S+)", lines[1])
        if m:
            cues.append((secs(m.group(1)), secs(m.group(2)), " ".join(lines[2:])))
    return cues


# -------- 개별 점검 -----------------------------------------------------------


def boundaries_of(edl: dict, fps: float) -> tuple[list[float], float]:
    """프레임 양자화된 출력 타임라인상의 컷 경계와 총 길이."""
    boundaries, t = [], 0.0
    ranges = edl["ranges"]
    for index, r in enumerate(ranges):
        t += range_timeline_duration(r, fps)
        overlap = transition_duration_after(r) if index < len(ranges) - 1 else 0.0
        if index < len(ranges) - 1:
            # A cut is its edge; a crossfade is best sampled at its midpoint.
            boundaries.append(t - overlap / 2)
        t -= overlap
    return boundaries, t


def check_ranges_within_sources(edl: dict, edit_dir: Path, rep: Report) -> None:
    """EDL 의 각 구간이 소스 길이 안에 있는지.

    소스 끝을 넘겨 요청하면 ffmpeg 는 에러 없이 **짧은 세그먼트**를 낸다. 그러면
    그 뒤 모든 컷 경계가 앞으로 밀리고, 자막 오프셋도 함께 어긋난다. 컨테이너
    길이만 보면 잡히지 않는다 — 실제로 이 검증기가 처음 잡은 것도 "경계에 페이드가
    없다" 라는 **증상** 이었고, 원인은 여기였다. 원인을 직접 본다.
    """
    sources = edl.get("sources", {})
    cache: dict[str, float | None] = {}
    for i, r in enumerate(edl.get("ranges", [])):
        name = r["source"]
        if name not in cache:
            p = Path(sources[name])
            p = p if p.is_absolute() else (edit_dir / p)
            try:
                cache[name] = float(probe(p, "format=duration")["format"]["duration"])
            except Exception:
                cache[name] = None
        dur = cache[name]
        if dur is None:
            rep.inconclusive("source_missing", f"[{i}] {name}: 소스를 읽을 수 없습니다")
            continue
        end = float(r["end"])
        if end > dur + 0.02:
            rep.fail("range_overruns_source",
                     f"[{i}] {name}: {end:.2f}s 를 요청했는데 소스는 {dur:.2f}s 입니다 "
                     f"({end - dur:+.2f}s) — 세그먼트가 잘리고 이후 경계가 전부 밀립니다")


def check_duration(out: Path, expected: float, rep: Report, tol: float = 0.25) -> None:
    d = float(probe(out, "format=duration")["format"]["duration"])
    rep.measures["duration_s"] = round(d, 3)
    rep.measures["duration_expected_s"] = round(expected, 3)
    if abs(d - expected) > tol:
        rep.fail("duration",
                 f"길이 {d:.2f}s, EDL 기대값 {expected:.2f}s "
                 f"({d - expected:+.2f}s) — 세그먼트가 누락·중복됐을 수 있습니다")


def check_av_sync(
    out: Path,
    rep: Report,
    tol_ms: float = MAX_AV_DRIFT_MS,
    expected_fps: float | None = None,
) -> None:
    """디코드된 오디오와 영상의 길이 차. 컷마다 누적되면 립싱크가 무너진다."""
    timing = decoded_video_timing(out, expected_fps)
    vid_s = timing["duration_s"]
    rep.measures["video_frame_count"] = timing["frame_count"]
    rep.measures["video_average_fps"] = round(timing["average_fps"], 4)
    rep.measures["cadence_max_error_ms"] = round(timing["max_period_error_ms"], 3)
    if expected_fps and timing["max_period_error_ms"] > max(0.1, 1000 / expected_fps / 1000):
        rep.fail(
            "output_spec",
            f"프레임 간격이 {expected_fps:g}fps CFR 에서 최대 "
            f"{timing['max_period_error_ms']:.3f}ms 벗어납니다",
        )
    aud = decode_audio(out)
    aud_s = len(aud) / SR
    drift_ms = (aud_s - vid_s) * 1000
    rep.measures["av_drift_ms"] = round(drift_ms, 1)
    if abs(drift_ms) > tol_ms:
        rep.fail("av_sync",
                 f"오디오가 영상보다 {drift_ms:+.0f}ms — 컷 수에 비례해 커지면 "
                 f"세그먼트 중간본 코덱 문제입니다")


def check_black_frames(out: Path, boundaries: list[float], total: float,
                       rep: Report) -> None:
    """컷 경계와 시작·끝이 검거나 단색인지. 의도한 페이드가 아니면 편집 실수다."""
    # 끝은 두 지점을 본다. 소스 말미의 페이드아웃을 그대로 물려받은 편집은
    # 마지막 100ms 안에서만 검어지는 경우가 있어, -0.15s 한 곳만 보면 놓친다.
    # 실제로 이 검증기가 PASS 를 낸 편집을 눈으로 보고서야 발견한 사각지대였다.
    probes = [("시작", 0.05), ("끝 -0.15s", max(0.0, total - 0.15)),
              ("끝 -0.04s", max(0.0, total - 0.04))]
    for b in boundaries:
        probes.append((f"컷 직전 {b:.2f}s", max(0.0, b - 0.10)))
        probes.append((f"컷 직후 {b:.2f}s", b + 0.10))
    flagged = []
    missing_samples = []
    for label, t in probes:
        st = frame_stats(out, t)
        if st is None:
            missing_samples.append((label, t))
            continue
        mean, std, dark = st
        if dark >= 0.85:
            flagged.append((label, t, mean, dark))
        elif std < 0.012:
            rep.warn("uniform_frame",
                     f"{label}: 단색에 가까운 프레임 (표준편차 {std:.3f})", t)
    for label, t, mean, dark in flagged:
        rep.fail("black_frame",
                 f"{label}: 화면의 {dark:.0%} 가 검습니다 (평균 밝기 {mean:.3f}) — "
                 f"소스 말미의 페이드아웃을 물려받았을 수 있습니다", t)
    if missing_samples:
        rep.inconclusive(
            "black_frame_measurement",
            f"{len(missing_samples)}개 경계 프레임을 디코드할 수 없어 블랙 프레임 검사가 불완전합니다",
        )
    rep.measures["black_frames"] = len(flagged)


def check_audio_pops(out: Path, boundaries: list[float], rep: Report,
                     ratio_limit: float = 0.35) -> None:
    """컷 경계에 30ms 페이드가 실제로 걸렸는지 (Hard Rule 3).

    경계 최근접 5ms 의 진폭을 페이드 구간 밖 참조 진폭과 비교한다. 페이드가
    걸렸다면 크게 낮아야 하고, 그렇지 않으면 하드 컷이라 팝이 들린다.
    """
    pcm = decode_audio(out)
    if pcm.size == 0:
        rep.inconclusive("audio_pop_measurement", "오디오를 디코드할 수 없어 팝 검사를 수행하지 못했습니다")
        return
    k = SR // 200  # 5ms
    worst = 0.0
    for b in boundaries:
        c = int(b * SR)
        if c - 20 * k < 0 or c + 20 * k > len(pcm):
            continue
        near_before = np.abs(pcm[c - k:c]).max()
        near_after = np.abs(pcm[c:c + k]).max()
        ref_before = np.abs(pcm[c - 20 * k:c - 6 * k]).max()
        ref_after = np.abs(pcm[c + 6 * k:c + 20 * k]).max()
        for near, ref, side in ((near_before, ref_before, "직전"),
                                (near_after, ref_after, "직후")):
            if ref < 1e-4:
                continue
            r = near / ref
            worst = max(worst, r)
            if r > ratio_limit:
                rep.fail("audio_pop",
                         f"{b:.2f}s {side}: 경계 진폭이 참조의 {r:.0%} — "
                         f"30ms 페이드가 걸리지 않았을 수 있습니다", b)
    rep.measures["worst_boundary_ratio"] = round(worst, 3)


def caption_band_pixels(path: Path, t: float) -> np.ndarray | None:
    """Decode the expected caption band as normalized grayscale pixels."""

    result = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-ss", f"{max(0.0, t):.6f}", "-i", str(path),
            "-frames:v", "1",
            "-vf", "crop=iw:ih/6:0:ih*0.62,scale=240:-2,format=gray",
            "-f", "rawvideo", "-pix_fmt", "gray", "-",
        ],
        capture_output=True,
    )
    if result.returncode != 0 or not result.stdout:
        return None
    return np.frombuffer(result.stdout, dtype=np.uint8).astype(np.float64) / 255.0


def _evenly_sampled_cues(
    cues: list[tuple[float, float, str]], limit: int = 12
) -> list[tuple[int, float, float, str]]:
    if len(cues) <= limit:
        return [(index, *cue) for index, cue in enumerate(cues, start=1)]
    indexes = np.linspace(0, len(cues) - 1, num=limit, dtype=int)
    return [(int(index) + 1, *cues[int(index)]) for index in indexes]


def find_caption_reference(edit_dir: Path, rendered: Path) -> Path | None:
    """Find the subtitle-free base corresponding to a project render."""

    stem = rendered.stem.lower()
    preferred = []
    if "preview" in stem:
        preferred.append("base_preview.mp4")
    elif "draft" in stem:
        preferred.append("base_draft.mp4")
    else:
        preferred.append("base.mp4")
    preferred.extend(name for name in ("base_draft.mp4", "base_preview.mp4", "base.mp4")
                     if name not in preferred)
    for name in preferred:
        candidate = edit_dir / name
        if candidate.is_file() and candidate.resolve() != rendered.resolve():
            return candidate
    return None


def check_caption_visibility(
    out: Path,
    srt: Path | None,
    rep: Report,
    *,
    reference: Path | None = None,
) -> None:
    """자막이 실제로 화면에 나타나는지.

    Hard Rule 1 위반(오버레이가 자막을 덮음)은 렌더가 성공하고 파일도 재생되므로
    프레임을 봐야만 드러난다. 가능하면 subtitle-free base와 cue별 하단 띠를
    비교한다. 그러면 장면 자체의 질감과 움직임을 자막 증거로 오인하지 않는다.
    base가 없는 외부 렌더는 cue/on-gap 분산 비교로 제한적으로 판정한다.
    """
    if srt is None or not srt.exists():
        rep.inconclusive("caption_visibility", "자막 파일이 없어 가시성을 측정하지 못했습니다")
        return
    cues = parse_srt(srt)
    if not cues:
        rep.inconclusive("caption_visibility", "자막 cue가 없어 가시성을 측정하지 못했습니다")
        return

    sampled = _evenly_sampled_cues(cues)
    rep.measures["caption_cues_total"] = len(cues)
    rep.measures["caption_cues_sampled"] = len(sampled)

    if reference is not None and reference.is_file():
        evidence: list[dict[str, float | int]] = []
        for cue_index, start, end, _text in sampled:
            t = (start + end) / 2
            rendered_band = caption_band_pixels(out, t)
            base_band = caption_band_pixels(reference, t)
            if (
                rendered_band is None
                or base_band is None
                or rendered_band.shape != base_band.shape
            ):
                continue
            difference = np.abs(rendered_band - base_band)
            evidence.append(
                {
                    "cue": cue_index,
                    "at": round(t, 3),
                    "mean_abs_diff": round(float(difference.mean()), 5),
                    "changed_ratio": round(float((difference >= 0.08).mean()), 5),
                }
            )
        if not evidence:
            rep.inconclusive("caption_visibility", "자막/base 프레임을 비교할 수 없습니다")
            return
        visible = [
            item
            for item in evidence
            if item["mean_abs_diff"] >= 0.003 and item["changed_ratio"] >= 0.002
        ]
        ratio = len(visible) / len(evidence)
        missing = [int(item["cue"]) for item in evidence if item not in visible]
        rep.measures["caption_reference"] = str(reference)
        rep.measures["caption_cues_compared"] = len(evidence)
        rep.measures["caption_cues_visible"] = len(visible)
        rep.measures["caption_visibility_ratio"] = round(ratio, 3)
        rep.measures["caption_cue_evidence"] = evidence
        if ratio < 0.8:
            rep.fail(
                "caption_visibility",
                f"샘플 cue {len(evidence)}개 중 {len(visible)}개만 base와 충분히 "
                f"다릅니다 — 누락/가림 의심 cue: {missing}",
            )
        elif missing:
            rep.warn(
                "caption_visibility",
                f"일부 cue의 자막 증거가 약합니다 — 검토 cue: {missing}",
            )
        return

    on = [caption_band_pixels(out, (a + b) / 2) for _, a, b, _ in sampled]
    on_std = [float(pixels.std()) for pixels in on if pixels is not None]
    gaps = []
    for (_a1, b1, _), (a2, _, _) in zip(cues, cues[1:], strict=False):
        if a2 - b1 > 0.4:
            gaps.append((b1 + a2) / 2)
    off = [caption_band_pixels(out, t) for t in gaps[:6]]
    off_std = [float(pixels.std()) for pixels in off if pixels is not None]

    # Dense subtitles may have no 400ms internal gap. Try the clean head/tail
    # instead of silently declaring the check inconclusive.
    if not off_std:
        duration = float(probe(out, "format=duration")["format"]["duration"])
        fallback_times = []
        if cues[0][0] >= 0.20:
            fallback_times.append(max(0.02, cues[0][0] / 2))
        if duration - cues[-1][1] >= 0.20:
            fallback_times.append((duration + cues[-1][1]) / 2)
        off = [caption_band_pixels(out, t) for t in fallback_times[:2]]
        off_std = [float(pixels.std()) for pixels in off if pixels is not None]

    if not on_std:
        rep.inconclusive("caption_visibility", "자막 구간 프레임을 샘플링할 수 없습니다")
        return
    rep.measures["caption_band_std_on"] = round(float(np.mean(on_std)), 4)
    if off_std:
        rep.measures["caption_band_std_off"] = round(float(np.mean(off_std)), 4)
        if np.mean(on_std) <= np.mean(off_std) * 1.05:
            rep.fail("caption_visibility",
                     f"자막 구간의 하단 띠 분산({np.mean(on_std):.3f})이 무자막 구간"
                     f"({np.mean(off_std):.3f})과 다르지 않습니다 — 자막이 그려지지 "
                     f"않았거나 오버레이에 가렸을 수 있습니다")
    else:
        rep.inconclusive(
            "caption_visibility",
            "비교할 무자막 프레임이 없어 자막 가시성 판정이 제한적입니다",
        )


def check_stream_consistency(out: Path, edl: dict, rep: Report) -> None:
    s = probe(
        out,
        "stream=width,height,r_frame_rate,avg_frame_rate,codec_type,codec_name,pix_fmt,"
        "sample_aspect_ratio,sample_rate,channels",
    )["streams"]
    v = next((x for x in s if x["codec_type"] == "video"), None)
    a = next((x for x in s if x["codec_type"] == "audio"), None)
    if v:
        rep.measures["size"] = f"{v['width']}x{v['height']}"
        def rate(field: str) -> float:
            num, _, den = (v.get(field) or "0/1").partition("/")
            return float(num) / float(den or 1)

        fps = round(rate("r_frame_rate"), 2)
        average_fps = rate("avg_frame_rate")
        rep.measures["fps"] = fps
        rep.measures["avg_fps"] = round(average_fps, 4)
        spec = edl.get("output") or {}
        if spec.get("width") and int(spec["width"]) != v["width"]:
            rep.fail("output_spec",
                     f"EDL 은 폭 {spec['width']} 를 요구했는데 결과는 {v['width']}")
        if spec.get("height") and int(spec["height"]) != v["height"]:
            rep.fail("output_spec",
                     f"EDL 은 높이 {spec['height']} 를 요구했는데 결과는 {v['height']}")
        if spec.get("fps"):
            try:
                expected_fps = float(Fraction(str(spec["fps"])))
            except (ValueError, ZeroDivisionError):
                expected_fps = -1.0
            if abs(expected_fps - fps) > 0.02 or abs(expected_fps - average_fps) > 0.02:
                rep.fail(
                    "output_spec",
                    f"EDL 은 {spec['fps']}fps CFR 를 요구했는데 결과는 "
                    f"r={fps:g}, avg={average_fps:.4f}",
                )
        if v.get("sample_aspect_ratio") not in (None, "1:1"):
            rep.fail("output_spec", f"픽셀 종횡비가 1:1 이 아닙니다: {v['sample_aspect_ratio']}")
        if v.get("pix_fmt") != "yuv420p":
            rep.fail("output_spec", f"배포 픽셀 포맷이 yuv420p 가 아닙니다: {v.get('pix_fmt')}")
        if v.get("codec_name") != "h264":
            rep.warn("video_codec", f"배포 영상 코덱이 H.264 가 아닙니다: {v.get('codec_name')}")
    if a is None:
        rep.inconclusive("audio_stream", "출력에 오디오 스트림이 없습니다")
    else:
        sample_rate = int(a.get("sample_rate") or 0)
        channels = int(a.get("channels") or 0)
        rep.measures["audio_spec"] = f"{sample_rate}Hz/{channels}ch/{a.get('codec_name')}"
        if sample_rate != SR or channels != 2:
            rep.fail(
                "audio_spec",
                f"배포 오디오는 {SR}Hz/2ch 이어야 하는데 {sample_rate}Hz/{channels}ch 입니다",
            )
        if a.get("codec_name") != "aac":
            rep.warn("audio_codec", f"배포 오디오 코덱이 AAC 가 아닙니다: {a.get('codec_name')}")


def check_loudness(out: Path, rep: Report, target: float = -14.0,
                   tol: float = 2.5) -> None:
    proc = subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-nostats", "-i", str(out),
         "-af", "loudnorm=I=-14:TP=-1:LRA=11:print_format=json", "-vn", "-f", "null", "-"],
        capture_output=True, text=True)
    m = re.search(r'"input_i"\s*:\s*"(-?[\d.]+|-inf)"', proc.stderr)
    if not m:
        rep.inconclusive(
            "loudness_measurement",
            f"ffmpeg loudness 측정 결과를 해석할 수 없습니다 (exit={proc.returncode})",
        )
        return
    if m.group(1) == "-inf":
        rep.measures["loudness_lufs"] = None
        rep.warn("loudness", "오디오가 완전 무음입니다")
        return
    lufs = float(m.group(1))
    rep.measures["loudness_lufs"] = lufs
    if abs(lufs - target) > tol:
        rep.warn("loudness",
                 f"{lufs:.1f} LUFS — 소셜 타깃 {target} 에서 {lufs - target:+.1f} 벗어남")


# -------- 실행 ---------------------------------------------------------------


def verify(
    edl_path: Path,
    rendered: Path,
    subtitles: Path | None = None,
    *,
    check_subtitles: bool = True,
    profile: str = "preview",
) -> Report:
    edl = json.loads(edl_path.read_text(encoding="utf-8"))
    edit_dir = edl_path.parent
    if profile not in {"preview", "final"}:
        raise ValueError(f"unknown verification profile: {profile}")
    rep = Report(
        accepted=set(edl.get("accept") or []),
        strict_inconclusive=profile == "final",
    )
    rep.measures["profile"] = profile

    preflight = validate_edl(
        edl,
        edit_dir,
        check_files=True,
        check_transcripts=True,
        check_subtitles=check_subtitles,
    )
    for issue in preflight.issues:
        if issue.severity == "error":
            rep.fail(issue.code, issue.message)
        else:
            rep.warn(issue.code, issue.message)

    if not isinstance(edl.get("ranges"), list) or not edl.get("ranges"):
        return rep

    spec = edl.get("output") or {}
    try:
        if spec.get("fps"):
            expected_fps = float(Fraction(str(spec["fps"])))
        else:
            stream = probe(rendered, "stream=r_frame_rate", "v:0")["streams"][0]
            expected_fps = float(Fraction(stream["r_frame_rate"]))
    except (KeyError, IndexError, ValueError, ZeroDivisionError):
        expected_fps = 24.0

    boundaries, total = boundaries_of(edl, expected_fps)
    rep.measures["n_segments"] = len(edl["ranges"])
    rep.measures["n_cuts"] = len(boundaries)

    if check_subtitles and subtitles is None:
        cand = edit_dir / "master.srt"
        if edl.get("subtitles"):
            p = Path(edl["subtitles"])
            cand = p if p.is_absolute() else (edit_dir / p)
        subtitles = cand if cand.exists() else None

    check_ranges_within_sources(edl, edit_dir, rep)
    check_stream_consistency(rendered, edl, rep)
    check_duration(rendered, total, rep)
    check_av_sync(rendered, rep, expected_fps=expected_fps)
    check_black_frames(rendered, boundaries, total, rep)
    check_audio_pops(rendered, boundaries, rep)
    if check_subtitles:
        check_caption_visibility(
            rendered,
            subtitles,
            rep,
            reference=find_caption_reference(edit_dir, rendered),
        )
    else:
        rep.skipped("caption_visibility", "자막 검사가 명시적으로 비활성화되었습니다")
    check_loudness(rendered, rep)
    return rep


def main() -> None:  # pragma: no cover - clean-wheel CLI smoke
    ap = argparse.ArgumentParser(description="Machine-check a rendered edit")
    ap.add_argument("edl", type=Path)
    ap.add_argument("--rendered", type=Path, required=True)
    ap.add_argument("--subtitles", type=Path, default=None)
    ap.add_argument("--no-subtitles", action="store_true", help="Skip caption visibility checks")
    ap.add_argument("--profile", choices=["preview", "final"], default="preview")
    ap.add_argument("--json", type=Path, default=None, help="리포트를 JSON 으로 저장")
    args = ap.parse_args()

    if not args.edl.exists():
        sys.exit(f"edl not found: {args.edl}")
    if not args.rendered.exists():
        sys.exit(f"rendered file not found: {args.rendered}")

    rep = verify(
        args.edl.resolve(), args.rendered.resolve(), args.subtitles,
        check_subtitles=not args.no_subtitles,
        profile=args.profile,
    )

    print("측정값")
    for k, v in rep.measures.items():
        print(f"  {k:<26} {v}")
    print()
    if not rep.findings:
        print("PASS — 지적 사항 없음")
    else:
        fails = [f for f in rep.findings if f.severity == "fail"]
        warns = [f for f in rep.findings if f.severity == "warn"]
        accepted = [f for f in rep.findings if f.severity == "accepted"]
        inconclusive = [f for f in rep.findings if f.severity == "inconclusive"]
        skipped = [f for f in rep.findings if f.severity == "skipped"]
        print(
            f"{'FAIL' if rep.failed else 'PASS'} — 실패 {len(fails)}건, "
            f"경고 {len(warns)}건, 인지 {len(accepted)}건, "
            f"판정불가 {len(inconclusive)}건, 건너뜀 {len(skipped)}건"
        )
        for f in rep.findings:
            at = f" @{f.at:.2f}s" if f.at is not None else ""
            print(f"  [{f.severity.upper()}] {f.check}{at}: {f.message}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(
            {"measures": rep.measures,
             "findings": [vars(f) for f in rep.findings],
             "passed": not rep.failed}, ensure_ascii=False, indent=1), encoding="utf-8")

    sys.exit(1 if rep.failed else 0)


if __name__ == "__main__":
    main()
