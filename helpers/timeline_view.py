"""Filmstrip + waveform composite PNG for a time range of a video.

The only visual drill-down tool. Given a video and a [start, end] range,
extracts N evenly spaced frames via ffmpeg, composites them into a
horizontal filmstrip, and renders a waveform ribbon below with word
labels overlaid from the transcript (if available) and silence gaps
shaded.

Use this at decision points — ambiguous pauses, retake disambiguation,
cut-point sanity checks. Do NOT call it in a scan loop over every
utterance; it's an on-demand drill-down, not a background index.

There is also a project-level mode: `--edl <edl.json>` renders every cut
boundary in one image — the last frame before each cut beside the first frame
after it — which is what the self-eval pass actually needs. Pointing it at the
rendered output with `--rendered final.mp4` checks the cuts as they shipped,
rather than as they were planned.

Usage:
    python helpers/timeline_view.py <video> <start> <end>
    python helpers/timeline_view.py <video> <start> <end> -o out.png
    python helpers/timeline_view.py <video> <start> <end> --n-frames 12
    python helpers/timeline_view.py <video> <start> <end> --transcript <path>
    python helpers/timeline_view.py --edl <edl.json>
    python helpers/timeline_view.py --edl <edl.json> --rendered final.mp4
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    from edl import range_speed, range_timeline_duration, transition_duration_after
except ImportError:
    from helpers.edl import range_speed, range_timeline_duration, transition_duration_after

try:
    from transcript_cache import source_id_from_manifest
except ImportError:
    from helpers.transcript_cache import source_id_from_manifest


# -------- Frame extraction ---------------------------------------------------


def extract_frames(video: Path, start: float, end: float, n: int, dest_dir: Path) -> list[Path]:
    """Extract N frames evenly spaced across [start, end]. Returns paths in order."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    if n < 1:
        n = 1
    if n == 1:
        times = [(start + end) / 2.0]
    else:
        step = (end - start) / (n - 1)
        times = [start + i * step for i in range(n)]

    paths: list[Path] = []
    for i, t in enumerate(times):
        out = dest_dir / f"f_{i:03d}.jpg"
        cmd = [
            "ffmpeg", "-y",
            "-ss", f"{t:.3f}",
            "-i", str(video),
            "-frames:v", "1",
            "-q:v", "4",
            "-vf", "scale=320:-2",
            str(out),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        paths.append(out)
    return paths


# -------- Audio envelope (librosa if available, ffmpeg fallback) ------------


def compute_envelope(video: Path, start: float, end: float, samples: int = 2000) -> np.ndarray:
    """Extract the audio segment and return an RMS envelope of length `samples`.

    Uses ffmpeg to dump mono 16kHz PCM to a temp wav, then computes a
    windowed RMS. Falls back gracefully if the source has no audio.
    """
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        wav = Path(f.name)
    try:
        cmd = [
            "ffmpeg", "-y",
            "-ss", f"{start:.3f}",
            "-i", str(video),
            "-t", f"{(end - start):.3f}",
            "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
            str(wav),
        ]
        r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if r.returncode != 0 or not wav.exists() or wav.stat().st_size == 0:
            return np.zeros(samples)

        # Read the WAV manually — avoid librosa as a hard dep
        import wave
        with wave.open(str(wav), "rb") as w:
            frames = w.readframes(w.getnframes())
        pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        if pcm.size == 0:
            return np.zeros(samples)

        # Windowed RMS → envelope of length `samples`
        n = pcm.size
        window = max(1, n // samples)
        usable = (n // window) * window
        reshaped = pcm[:usable].reshape(-1, window)
        env = np.sqrt(np.mean(reshaped ** 2, axis=1))
        if env.size < samples:
            env = np.pad(env, (0, samples - env.size))
        elif env.size > samples:
            env = env[:samples]
        # Normalize to [0, 1]
        if env.max() > 0:
            env = env / env.max()
        return env
    finally:
        wav.unlink(missing_ok=True)


# -------- Transcript word overlays ------------------------------------------


def words_in_range(transcript_path: Path, start: float, end: float) -> list[dict]:
    if not transcript_path.exists():
        return []
    data = json.loads(transcript_path.read_text())
    out: list[dict] = []
    for w in data.get("words", []):
        if w.get("type", "word") != "word":
            continue
        ws = w.get("start")
        we = w.get("end")
        if ws is None or we is None:
            continue
        if we <= start or ws >= end:
            continue
        out.append(w)
    return out


def find_silences(words: list[dict], start: float, end: float, threshold: float = 0.4) -> list[tuple[float, float]]:
    """Find gaps >= threshold seconds inside [start, end] between kept tokens."""
    gaps: list[tuple[float, float]] = []
    prev_end = start
    for w in words:
        if w.get("type") == "spacing":
            continue
        ws = max(start, w.get("start", start))
        if ws - prev_end >= threshold:
            gaps.append((prev_end, ws))
        prev_end = max(prev_end, w.get("end", ws))
    if end - prev_end >= threshold:
        gaps.append((prev_end, end))
    return gaps


# -------- Font loading -------------------------------------------------------


FONT_CANDIDATES = [
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/SFNSMono.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
]

# Word labels are drawn from the transcript, so on Korean/Japanese/Chinese
# footage the mono fonts above render every label as tofu boxes — which
# silently makes the drill-down view useless on exactly the material that
# needs the most careful cut inspection.
CJK_FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
    "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
    "C:/Windows/Fonts/malgun.ttf",
]

CJK_RANGES = (
    (0x1100, 0x11FF), (0x3040, 0x30FF), (0x3130, 0x318F),
    (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xA960, 0xA97F),
    (0xAC00, 0xD7A3), (0xD7B0, 0xD7FF), (0xF900, 0xFAFF),
)


def has_cjk(text: str) -> bool:
    return any(
        any(lo <= ord(ch) <= hi for lo, hi in CJK_RANGES)
        for ch in text
    )


def _fc_match_cjk() -> str | None:
    """Ask fontconfig for a Korean-capable font file, if it is available."""
    try:
        out = subprocess.run(
            ["fc-match", "-f", "%{file}", ":lang=ko"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, OSError):
        return None
    return out or None


def load_font(size: int, cjk: bool = False) -> ImageFont.ImageFont:
    candidates = list(FONT_CANDIDATES)
    if cjk:
        discovered = _fc_match_cjk()
        preferred = list(CJK_FONT_CANDIDATES)
        if discovered:
            preferred.insert(0, discovered)
        candidates = preferred + candidates

    for fp in candidates:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                continue
    return ImageFont.load_default()


# -------- Composite ----------------------------------------------------------


BG = (18, 18, 22)
FG = (235, 235, 235)
DIM = (110, 110, 120)
ACCENT = (255, 140, 60)
SILENCE = (50, 80, 120, 120)  # muted blue, semi-transparent
WAVE = (140, 180, 255)


def render_timeline(
    video: Path,
    start: float,
    end: float,
    out_path: Path,
    n_frames: int,
    transcript: Path | None,
) -> None:
    # Frame extraction
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        print(f"extracting {n_frames} frames from {start:.2f}s to {end:.2f}s")
        frame_paths = extract_frames(video, start, end, n_frames, tmp_dir)

        # Layout metrics
        canvas_width = 1920
        frame_h = 180
        filmstrip_y = 50
        filmstrip_h = frame_h
        wave_y = filmstrip_y + filmstrip_h + 20
        wave_h = 220
        label_y = wave_y + wave_h + 10
        canvas_height = label_y + 60

        # Load + resize frames to uniform height and compute total width
        imgs: list[Image.Image] = []
        for fp in frame_paths:
            img = Image.open(fp).convert("RGB")
            aspect = img.width / img.height
            new_w = int(frame_h * aspect)
            imgs.append(img.resize((new_w, frame_h), Image.LANCZOS))

        total_frame_w = sum(img.width for img in imgs) + (len(imgs) - 1) * 4
        content_w = max(1400, total_frame_w)
        canvas_width = max(canvas_width, content_w + 100)

        canvas = Image.new("RGB", (canvas_width, canvas_height), BG)
        draw = ImageDraw.Draw(canvas, "RGBA")

        header_font = load_font(22)
        label_font = load_font(14)
        small_font = load_font(12)

        # Header — time range
        draw.text(
            (50, 12),
            f"{video.name}   {start:.2f}s → {end:.2f}s   ({(end - start):.2f}s, {n_frames} frames)",
            fill=FG,
            font=header_font,
        )

        # Filmstrip
        strip_width = canvas_width - 100
        if total_frame_w <= strip_width:
            cursor = 50
            for img in imgs:
                canvas.paste(img, (cursor, filmstrip_y))
                cursor += img.width + 4
            draw_width = cursor - 50
        else:
            scale = strip_width / total_frame_w
            new_h = int(frame_h * scale)
            cursor = 50
            for img in imgs:
                new_w = int(img.width * scale)
                scaled = img.resize((new_w, new_h), Image.LANCZOS)
                canvas.paste(scaled, (cursor, filmstrip_y + (filmstrip_h - new_h) // 2))
                cursor += new_w + max(2, int(4 * scale))
            draw_width = cursor - 50

        strip_x0 = 50
        strip_x1 = 50 + draw_width
        strip_span = strip_x1 - strip_x0

        def time_to_x(t: float) -> int:
            frac = (t - start) / max(1e-6, (end - start))
            return int(strip_x0 + frac * strip_span)

        # Waveform background
        draw.rectangle((strip_x0, wave_y, strip_x1, wave_y + wave_h), fill=(28, 28, 34))

        # Silence shading (under the waveform)
        words = words_in_range(transcript, start, end) if transcript else []
        silences = find_silences(words, start, end, threshold=0.4) if words else []

        # Word labels come from the transcript — swap in a CJK-capable face if
        # the speech is not Latin, otherwise every label renders as tofu.
        if words and has_cjk(" ".join((w.get("text") or "") for w in words)):
            small_font = load_font(12, cjk=True)
        for a, b in silences:
            xa = time_to_x(a)
            xb = time_to_x(b)
            draw.rectangle((xa, wave_y, xb, wave_y + wave_h), fill=SILENCE)

        # Waveform envelope
        env = compute_envelope(video, start, end, samples=max(strip_span, 200))
        mid_y = wave_y + wave_h // 2
        max_amp = wave_h // 2 - 8
        points_top: list[tuple[int, int]] = []
        points_bot: list[tuple[int, int]] = []
        for i, v in enumerate(env):
            xi = strip_x0 + int(i * strip_span / max(1, len(env) - 1))
            a = int(v * max_amp)
            points_top.append((xi, mid_y - a))
            points_bot.append((xi, mid_y + a))
        if points_top:
            draw.line(points_top, fill=WAVE, width=1, joint="curve")
            draw.line(points_bot, fill=WAVE, width=1, joint="curve")
            # Fill between
            poly = points_top + list(reversed(points_bot))
            draw.polygon(poly, fill=(*WAVE, 60))

        # Word labels above the waveform (only words lasting ≥ 120ms to avoid clutter)
        last_label_x = -9999
        for w in words:
            if w.get("type") != "word":
                continue
            ws = w.get("start")
            we = w.get("end")
            text = (w.get("text") or "").strip()
            if not text or ws is None or we is None:
                continue
            if (we - ws) < 0.05:
                continue
            cx = (time_to_x(ws) + time_to_x(we)) // 2
            if cx - last_label_x < 28:
                continue
            # Tiny tick on the waveform
            draw.line((cx, wave_y - 4, cx, wave_y), fill=DIM, width=1)
            # Text above the waveform
            draw.text((cx + 2, wave_y - 18), text, fill=FG, font=small_font)
            last_label_x = cx

        # Time ruler below waveform
        ruler_y = wave_y + wave_h + 2
        n_ticks = 6
        for i in range(n_ticks + 1):
            frac = i / n_ticks
            t = start + frac * (end - start)
            xi = strip_x0 + int(frac * strip_span)
            draw.line((xi, ruler_y, xi, ruler_y + 6), fill=DIM, width=1)
            draw.text((xi - 20, ruler_y + 8), f"{t:.2f}s", fill=DIM, font=label_font)

        # Silences legend if any
        if silences:
            txt = f"shaded bands = silences ≥ 400ms ({len(silences)} gap(s))"
            draw.text((strip_x0, label_y + 30), txt, fill=DIM, font=label_font)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out_path, "PNG", optimize=True)
        print(f"saved: {out_path}  ({out_path.stat().st_size // 1024} KB)")


# -------- Project-level view (--edl) ----------------------------------------
#
# The self-eval pass in SKILL.md has to inspect EVERY cut boundary. Doing that
# one `timeline_view` call at a time costs a round trip per cut. This mode puts
# all of them in one image: for each boundary, the last frame before the cut
# beside the first frame after it. A visual jump, a flash, or a mismatched
# grade shows up as an obvious discontinuity across the divider.

CUT_MARK = (255, 90, 60)
PANEL_BG = (28, 28, 34)


def resolve_edl_path(maybe_path: str, base: Path) -> Path:
    p = Path(maybe_path)
    return p if p.is_absolute() else (base / p).resolve()


def load_edl_segments(edl: dict, edit_dir: Path) -> list[dict]:
    """Flatten an EDL into segments carrying both source and output timings."""
    sources = edl.get("sources", {})
    spec = edl.get("output") or {}
    fps_value = spec.get("fps")
    if not fps_value and edl.get("ranges"):
        first = edl["ranges"][0]
        first_path = resolve_edl_path(sources[first["source"]], edit_dir)
        try:
            fps_value = subprocess.run(
                [
                    "ffprobe", "-v", "error", "-select_streams", "v:0",
                    "-show_entries", "stream=r_frame_rate",
                    "-of", "default=noprint_wrappers=1:nokey=1", str(first_path),
                ],
                capture_output=True, text=True, check=True,
            ).stdout.strip()
        except subprocess.CalledProcessError:
            fps_value = None
    try:
        output_fps = Fraction(str(fps_value or 24))
    except (ValueError, ZeroDivisionError):
        output_fps = Fraction(24, 1)
    segments: list[dict] = []
    offset = 0.0
    for i, r in enumerate(edl.get("ranges", [])):
        start = float(r["start"])
        end = float(r["end"])
        duration = max(0.0, range_timeline_duration(r, output_fps))
        segments.append({
            "index": i,
            "source_name": r["source"],
            "source_path": resolve_edl_path(sources[r["source"]], edit_dir),
            "start": start,
            "end": end,
            "duration": duration,
            "speed": range_speed(r),
            "offset": offset,
            "transition_after": transition_duration_after(r),
            "beat": r.get("beat") or r.get("note") or "",
        })
        offset += duration - transition_duration_after(r)
    return segments


def frame_sample_limit(video: Path) -> float | None:
    """Return the latest CFR timestamp expected to decode a displayed frame."""

    try:
        result = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=r_frame_rate,duration:format=duration",
                "-of", "json", str(video),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(result.stdout)
        stream = (payload.get("streams") or [{}])[0]
        duration_raw = stream.get("duration") or (payload.get("format") or {}).get("duration")
        duration = float(duration_raw)
        fps = Fraction(str(stream.get("r_frame_rate") or "0/1"))
        if duration <= 0 or fps <= 0:
            return None
        return max(0.0, duration - 1.0 / float(fps))
    except (IndexError, KeyError, OSError, ValueError, ZeroDivisionError,
            subprocess.CalledProcessError, json.JSONDecodeError):
        return None


def grab_frame(
    video: Path,
    t: float,
    dest: Path,
    *,
    last_frame_time: float | None = None,
) -> Path | None:
    """Extract one frame after clamping a tail request to the last CFR PTS."""

    if last_frame_time is None:
        last_frame_time = frame_sample_limit(video)
    sample_time = max(0.0, t)
    if last_frame_time is not None:
        sample_time = min(sample_time, last_frame_time)
    cmd = [
        "ffmpeg", "-y", "-ss", f"{sample_time:.6f}", "-i", str(video),
        "-frames:v", "1", "-q:v", "3", "-vf", "scale=320:-2", str(dest),
    ]
    r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if r.returncode != 0 or not dest.exists() or dest.stat().st_size == 0:
        return None
    return dest


def _fit(img: Image.Image, height: int) -> Image.Image:
    return img.resize((max(1, int(height * img.width / img.height)), height), Image.LANCZOS)


def render_edl_timeline(
    edl: dict,
    edit_dir: Path,
    out_path: Path,
    rendered: Path | None = None,
    edge_pad: float = 0.04,
) -> None:
    """One image showing every cut boundary in the edit.

    With `rendered`, frames come from the finished file at output-timeline
    positions — that is the only way to catch a defect introduced by the render
    itself (a mis-timed overlay, a grade that shifted, a subtitle sitting under
    an animation). Without it, frames come from the sources and the view shows
    what the EDL *intends*.
    """
    segments = load_edl_segments(edl, edit_dir)
    if not segments:
        raise SystemExit("EDL has no ranges")

    total = segments[-1]["offset"] + segments[-1]["duration"]

    # Checkpoints: the head of the edit, every internal cut, and the tail.
    # Each is (label, [(caption, video, timestamp), ...]).
    checkpoints: list[tuple[str, list[tuple[str, Path, float]]]] = []

    def out_time(seg: dict, local: float) -> float:
        return seg["offset"] + local

    def frame_ref(seg: dict, local: float) -> tuple[Path, float]:
        if rendered is not None:
            return rendered, out_time(seg, local)
        return seg["source_path"], seg["start"] + local * seg["speed"]

    first = segments[0]
    checkpoints.append((
        "IN  @ 0.00s",
        [(f"{first['source_name']} {first['beat']}".strip(), *frame_ref(first, edge_pad))],
    ))

    for a, b in zip(segments, segments[1:], strict=False):
        overlap = a["transition_after"]
        t = out_time(b, overlap / 2 if overlap else 0.0)
        label = "CROSSFADE" if overlap else "CUT"
        if overlap:
            a_local = max(0.0, a["duration"] - overlap / 2 - edge_pad)
            b_local = min(b["duration"], overlap / 2 + edge_pad)
        else:
            a_local = max(0.0, a["duration"] - edge_pad)
            b_local = edge_pad
        checkpoints.append((
            f"{label} @ {t:.2f}s",
            [
                (f"{a['source_name']} out", *frame_ref(a, a_local)),
                (f"{b['source_name']} in", *frame_ref(b, b_local)),
            ],
        ))

    last = segments[-1]
    checkpoints.append((
        f"OUT @ {total:.2f}s",
        [(f"{last['source_name']} {last['beat']}".strip(),
          *frame_ref(last, max(0.0, last["duration"] - edge_pad)))],
    ))

    thumb_h = 150
    margin = 40
    gap = 22
    canvas_w = 1920
    header_h = 96
    bar_h = 46
    caption_h = 40

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        print(f"rendering {len(checkpoints)} checkpoint(s) from "
              f"{'rendered output' if rendered else 'sources'}")

        # Pull every frame first so the layout can be measured before drawing.
        panels: list[tuple[str, list[tuple[str, Image.Image | None]]]] = []
        frame_limits: dict[Path, float | None] = {}
        for ci, (label, refs) in enumerate(checkpoints):
            shots: list[tuple[str, Image.Image | None]] = []
            for si, (caption, video, t) in enumerate(refs):
                if video not in frame_limits:
                    frame_limits[video] = frame_sample_limit(video)
                path = grab_frame(
                    video,
                    t,
                    tmp_dir / f"c{ci:03d}_{si}.jpg",
                    last_frame_time=frame_limits[video],
                )
                img = _fit(Image.open(path).convert("RGB"), thumb_h) if path else None
                shots.append((caption, img))
            panels.append((label, shots))

        def panel_width(shots) -> int:
            widths = [img.width if img else int(thumb_h * 16 / 9) for _, img in shots]
            return sum(widths) + (len(widths) - 1) * 6

        # Wrap panels into rows that fit the canvas.
        rows: list[list[int]] = [[]]
        used = 0
        for i, (_, shots) in enumerate(panels):
            w = panel_width(shots)
            if rows[-1] and used + gap + w > canvas_w - 2 * margin:
                rows.append([])
                used = 0
            rows[-1].append(i)
            used += w + (gap if len(rows[-1]) > 1 else 0)

        row_h = thumb_h + caption_h + 26
        canvas_h = header_h + bar_h + 30 + len(rows) * row_h + margin
        canvas = Image.new("RGB", (canvas_w, canvas_h), BG)
        draw = ImageDraw.Draw(canvas, "RGBA")

        header_font = load_font(22)
        label_font = load_font(14)
        small_font = load_font(12)

        title = (
            f"EDL — {len(segments)} segment(s), {total:.2f}s total"
            f"   ·   frames from {'RENDERED OUTPUT' if rendered else 'sources'}"
        )
        draw.text((margin, 20), title, fill=FG, font=header_font)
        draw.text(
            (margin, 50),
            "each CUT panel shows the last frame before the cut beside the first frame after it",
            fill=DIM,
            font=label_font,
        )

        # Proportional segment bar — where the time actually goes.
        bar_y = header_h
        bar_w = canvas_w - 2 * margin
        x = margin
        for i, seg in enumerate(segments):
            w = int(bar_w * seg["duration"] / total) if total else bar_w
            shade = PANEL_BG if i % 2 == 0 else (40, 40, 48)
            draw.rectangle((x, bar_y, x + w, bar_y + bar_h), fill=shade)
            draw.line((x, bar_y, x, bar_y + bar_h), fill=CUT_MARK, width=2)
            tag = f"{seg['source_name']} {seg['duration']:.1f}s"
            if w > 90:
                draw.text((x + 6, bar_y + 6), tag, fill=FG, font=small_font)
                if seg["beat"] and w > 160:
                    draw.text((x + 6, bar_y + 24), seg["beat"][:24], fill=DIM, font=small_font)
            x += w
        draw.line((x, bar_y, x, bar_y + bar_h), fill=CUT_MARK, width=2)

        # Checkpoint panels.
        y = header_h + bar_h + 30
        for row in rows:
            cursor = margin
            for pi in row:
                label, shots = panels[pi]
                is_cut = label.startswith("CUT")
                draw.text((cursor, y), label, fill=CUT_MARK if is_cut else DIM, font=label_font)
                sy = y + 20
                sx = cursor
                for si, (caption, img) in enumerate(shots):
                    if si > 0:
                        # The divider IS the cut — a discontinuity reads across it.
                        draw.rectangle((sx, sy, sx + 4, sy + thumb_h), fill=CUT_MARK)
                        sx += 6
                    if img is None:
                        w = int(thumb_h * 16 / 9)
                        draw.rectangle((sx, sy, sx + w, sy + thumb_h), fill=PANEL_BG)
                        draw.text((sx + 8, sy + thumb_h // 2), "frame unavailable",
                                  fill=DIM, font=small_font)
                    else:
                        canvas.paste(img, (sx, sy))
                        w = img.width
                    # 캡션은 썸네일 폭 안에서 잘라낸다. 세로 소스는 썸네일이
                    # 좁아서 고정 글자수로 자르면 옆 패널 위로 넘쳐 겹친다.
                    label_text = caption
                    while (label_text and
                           draw.textlength(label_text, font=small_font) > w - 4):
                        label_text = label_text[:-1]
                    if label_text != caption and len(label_text) > 1:
                        label_text = label_text[:-1] + "…"
                    draw.text((sx + 2, sy + thumb_h + 4), label_text, fill=DIM, font=small_font)
                    sx += w
                cursor = sx + gap
            y += row_h

        out_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out_path, "PNG", optimize=True)
        print(f"saved: {out_path}  ({out_path.stat().st_size // 1024} KB)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Filmstrip + waveform composite for a video range")
    ap.add_argument("video", type=Path, nargs="?", help="Source video")
    ap.add_argument("start", type=float, nargs="?", help="Start time in seconds")
    ap.add_argument("end", type=float, nargs="?", help="End time in seconds")
    ap.add_argument("-o", "--output", type=Path, default=None, help="Output PNG path")
    ap.add_argument("--n-frames", type=int, default=10, help="Number of frames in the filmstrip (default 10)")
    ap.add_argument(
        "--transcript",
        type=Path,
        default=None,
        help="Path to transcript.json for word labels + silence shading. "
             "If omitted, will auto-resolve to <video_parent>/edit/transcripts/<video_stem>.json",
    )
    ap.add_argument(
        "--edl",
        type=Path,
        default=None,
        help="Render every cut boundary in an EDL as one image (project view)",
    )
    ap.add_argument(
        "--rendered",
        type=Path,
        default=None,
        help="With --edl, pull frames from this finished render at output-timeline "
             "positions instead of from the sources. This is the self-eval view.",
    )
    args = ap.parse_args()

    if args.edl:
        edl_path = args.edl.resolve()
        if not edl_path.exists():
            sys.exit(f"edl not found: {edl_path}")
        edl = json.loads(edl_path.read_text())
        edit_dir = edl_path.parent

        rendered = args.rendered.resolve() if args.rendered else None
        if rendered is not None and not rendered.exists():
            sys.exit(f"rendered output not found: {rendered}")

        out_path = args.output or (edit_dir / "verify" / "edl_timeline.png")
        render_edl_timeline(edl, edit_dir, out_path, rendered=rendered)
        return

    if not args.video or args.start is None or args.end is None:
        ap.error("video, start, and end are required")

    video = args.video.resolve()
    if not video.exists():
        sys.exit(f"video not found: {video}")

    if args.end <= args.start:
        sys.exit("end must be > start")

    # Auto-resolve transcript if not given
    transcript = args.transcript
    if transcript is None:
        auto_edit = video.parent / "edit"
        source_id = source_id_from_manifest(video, auto_edit) or video.stem
        auto = auto_edit / "transcripts" / f"{source_id}.json"
        if auto.exists():
            transcript = auto

    out_path = args.output
    if out_path is None:
        out_dir = video.parent / "edit" / "verify"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{video.stem}_{args.start:.2f}-{args.end:.2f}.png"

    render_timeline(
        video=video,
        start=args.start,
        end=args.end,
        out_path=out_path,
        n_frames=args.n_frames,
        transcript=transcript,
    )


if __name__ == "__main__":
    main()
