"""Render a video from an EDL.

Implements the HEURISTICS render pipeline in the correct order:

  1. Per-segment extract with color grade + 30ms audio fades baked in
  2. Lossless -c copy concat into base.mp4
  3. If overlays or subtitles: single filter graph that overlays animations
     (with PTS shift so frame 0 lands at the overlay window start)
     and applies `subtitles` filter LAST → final.mp4

Optionally builds a master SRT from the per-source transcripts + EDL
output-timeline offsets, applies the proven force_style (2-word
UPPERCASE chunks, Helvetica 18 Bold, MarginV=90).

Usage:
    python helpers/render.py <edl.json> -o final.mp4
    python helpers/render.py <edl.json> -o preview.mp4 --preview
    python helpers/render.py <edl.json> -o final.mp4 --build-subtitles
    python helpers/render.py <edl.json> -o final.mp4 --no-subtitles
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from contextlib import nullcontext
from fractions import Fraction
from pathlib import Path

try:
    from grade import auto_grade_for_clip, get_preset  # direct script execution
except ImportError:
    from helpers.grade import auto_grade_for_clip, get_preset  # installed package

try:
    from validate_edl import EdlValidationError, require_valid_edl
except ImportError:  # imported as helpers.render by the installed CLI
    from helpers.validate_edl import EdlValidationError, require_valid_edl

try:
    from artifacts import ProjectBusyError, exclusive_lock, publish_file, staging_directory
except ImportError:
    from helpers.artifacts import (
        ProjectBusyError,
        exclusive_lock,
        publish_file,
        staging_directory,
    )

try:
    from edl import (
        frame_quantized_duration,
        range_output_duration,
        range_speed,
        range_timeline_duration,
        transition_duration_after,
    )
except ImportError:
    from helpers.edl import (
        frame_quantized_duration,
        range_output_duration,
        range_speed,
        range_timeline_duration,
        transition_duration_after,
    )

try:
    from transcript_cache import atomic_write_json, fingerprints_match, source_fingerprint
except ImportError:
    from helpers.transcript_cache import atomic_write_json, fingerprints_match, source_fingerprint


# -------- Subtitle style (bold-overlay, proven at 1920×1080 and 1080×1920) --
#
# MarginV is NOT taste — it is a platform safe-zone rule.
# TikTok / IG Reels / Shorts UI (caption, username, music, right-rail actions)
# covers roughly the bottom ~25–30% of a 1080×1920 frame. Captions placed near
# the bottom edge get clipped or obscured by the UI. libass auto-scales the
# render canvas relative to PlayResY=288, so MarginV=90 lands the caption
# baseline roughly 30% up from the bottom on any aspect — clear of the UI on
# every major vertical-video platform. Do not drop this below ~75 without a
# specific reason.
SUB_FORCE_STYLE = (
    "FontName=Helvetica,FontSize=18,Bold=1,"
    "PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BackColour=&H00000000,"
    "BorderStyle=1,Outline=2,Shadow=0,"
    "Alignment=2,MarginV=90"
)

# -------- Helpers ------------------------------------------------------------


def run(cmd: list[str], quiet: bool = False) -> None:
    if not quiet:
        print(f"  $ {' '.join(str(c) for c in cmd[:6])}{' …' if len(cmd) > 6 else ''}")
    subprocess.run(cmd, check=True)


def resolve_grade_filter(grade_field: str | None) -> str:
    """The EDL's 'grade' field can be a preset name, a raw ffmpeg filter, or 'auto'.

    Returns the filter string to embed into the per-segment -vf chain.
    For 'auto', returns the sentinel "__AUTO__" which is resolved per-segment.
    """
    if not grade_field:
        return ""
    if grade_field == "auto":
        return "__AUTO__"
    # Preset names are short identifiers, filter strings contain '=' or ','.
    if re.fullmatch(r"[a-zA-Z0-9_\-]+", grade_field):
        try:
            return get_preset(grade_field)
        except KeyError:
            print(f"warning: unknown preset '{grade_field}', using as raw filter")
            return grade_field
    return grade_field


def resolve_path(maybe_path: str, base: Path) -> Path:
    """Resolve a path that may be absolute or relative to `base`."""
    p = Path(maybe_path)
    if p.is_absolute():
        return p
    return (base / p).resolve()


# -------- HDR → SDR tone mapping (HLG / PQ sources) --------------------------
#
# iPhone defaults to HLG HDR in Rec.2020 (and many mirrorless cameras ship PQ).
# If the source is HDR and we only downconvert bit depth (yuv420p10le → yuv420p)
# without tone-mapping, the output is 8-bit but still carries HLG/PQ transfer
# metadata. Players that honor the metadata (screen recorders, most social
# upload re-encodes) interpret 8-bit values in an HDR container and the result
# looks oversaturated / blown out. QuickTime on macOS can hide this locally —
# screen recording and uploaded renders cannot.
#
# Fix: detect HDR via color_transfer and prepend a zscale+tonemap chain to the
# vf graph so the output is clean Rec.709 SDR.

HDR_TRANSFERS = {"smpte2084", "arib-std-b67"}  # PQ (HDR10) and HLG

TONEMAP_CHAIN = (
    "zscale=t=linear:npl=100,"
    "format=gbrpf32le,"
    "zscale=p=bt709,"
    "tonemap=tonemap=hable:desat=0,"
    "zscale=t=bt709:m=bt709:r=tv,"
    "format=yuv420p"
)


def is_hdr_source(video: Path) -> bool:
    """Return True if the source uses a PQ or HLG transfer function."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=color_transfer",
             "-of", "default=noprint_wrappers=1:nokey=1", str(video)],
            capture_output=True, text=True, check=True,
        )
        return out.stdout.strip() in HDR_TRANSFERS
    except subprocess.CalledProcessError:
        return False


def probe_dimensions(video: Path) -> tuple[int, int] | None:
    """Return (width, height) of the first video stream, or None if unreadable."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height",
             "-of", "csv=p=0", str(video)],
            capture_output=True, text=True, check=True,
        )
        w, h = map(int, out.stdout.strip().split(","))
        return w, h
    except Exception:
        return None


def is_portrait_source(video: Path) -> bool:
    """Return True if the video's height > width (portrait / vertical)."""
    dims = probe_dimensions(video)
    return bool(dims and dims[1] > dims[0])


def parse_fps(value: str | int | float | Fraction) -> Fraction:
    """Parse a decimal or rational frame rate without losing NTSC rates."""
    fps = value if isinstance(value, Fraction) else Fraction(str(value))
    if not 0 < fps <= 480:
        raise ValueError(f"invalid frame rate: {value!r}")
    return fps


def probe_fps(video: Path) -> Fraction | None:
    """Return the exact video stream frame rate, or None if unreadable."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=r_frame_rate",
             "-of", "default=noprint_wrappers=1:nokey=1", str(video)],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        return parse_fps(out)
    except Exception:
        return None


def has_audio_stream(video: Path) -> bool:
    """Return True if the file carries at least one audio stream.

    B-roll, screen captures and exported animations frequently have none, and
    an unconditional `-map 0:a` turns that into a hard ffmpeg failure.
    """
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a",
             "-show_entries", "stream=index", "-of", "csv=p=0", str(video)],
            capture_output=True, text=True, check=True,
        )
        return bool(out.stdout.strip())
    except Exception:
        return False


# -------- Output canvas ------------------------------------------------------
#
# Every segment must be encoded onto the SAME canvas at the SAME frame rate.
# The concat step is a stream copy (Rule 2), and the concat demuxer does not
# reconcile mismatched resolutions or timebases — it produces a file that
# plays back wrong rather than an error. So a single vertical insert dropped
# into a landscape edit, or one 30fps screen recording among 24fps camera
# takes, silently corrupts the render unless the canvas is pinned up front.

DEFAULT_FPS = Fraction(24, 1)
DRAFT_LONG_EDGE = 1280
SEGMENT_CACHE_SCHEMA = 5


def _even(n: int) -> int:
    """h264 + yuv420p require even dimensions."""
    return n if n % 2 == 0 else n + 1


def scale_canvas_for_draft(width: int, height: int) -> tuple[int, int]:
    """Shrink the canvas so its long edge is 1280, preserving aspect."""
    long_edge = max(width, height)
    if long_edge <= DRAFT_LONG_EDGE:
        return width, height
    factor = DRAFT_LONG_EDGE / long_edge
    return _even(round(width * factor)), _even(round(height * factor))


def resolve_output_spec(
    edl: dict, edit_dir: Path, draft: bool = False
) -> tuple[int, int, Fraction]:
    """Decide the (width, height, fps) every segment gets encoded to.

    The EDL's optional `output` block wins. Otherwise the canvas is derived
    from the first source's orientation (1920×1080 or 1080×1920) and the frame
    rate from the first source, so a 30fps screen recording is not silently
    conformed to 24fps judder.
    """
    spec = edl.get("output") or {}
    ranges = edl.get("ranges") or []

    width = height = None
    fps: Fraction | None = None
    if ranges:
        first = resolve_path(edl["sources"][ranges[0]["source"]], edit_dir)
        dims = probe_dimensions(first)
        if dims:
            width, height = (1080, 1920) if dims[1] > dims[0] else (1920, 1080)
        fps = probe_fps(first)

    width = int(spec.get("width") or width or 1920)
    height = int(spec.get("height") or height or 1080)
    out_fps = parse_fps(spec.get("fps") or fps or DEFAULT_FPS)

    if draft:
        width, height = scale_canvas_for_draft(width, height)

    return _even(width), _even(height), out_fps


def build_scale_filter(width: int, height: int) -> str:
    """Fit inside the canvas, then pad to fill it exactly.

    Fitting (rather than stretching) preserves each source's aspect ratio, so a
    4:3 insert pillarboxes instead of distorting; padding guarantees every
    segment leaves the encoder at identical dimensions, which is what makes the
    lossless concat safe.
    """
    return (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black,"
        f"setsar=1"
    )


def build_atempo_filter(speed: float) -> str:
    """Build a legal FFmpeg atempo chain for the supported 0.25x..4x range."""
    factors: list[float] = []
    remaining = speed
    while remaining < 0.5 - 1e-9:
        factors.append(0.5)
        remaining /= 0.5
    while remaining > 2.0 + 1e-9:
        factors.append(2.0)
        remaining /= 2.0
    if abs(remaining - 1.0) > 1e-9 or not factors:
        factors.append(remaining)
    return ",".join(f"atempo={factor:.6g}" for factor in factors)


def video_track_timescale(fps: Fraction) -> int:
    """Return a MOV timescale that represents every output frame exactly.

    Matroska normally stores timestamps at millisecond precision. A 24fps
    stream therefore alternates between 41ms and 42ms packet steps; after a
    stream-copy concat FFmpeg reports that cadence as 120fps. MOV supports the
    PCM intermediates we need and lets us pin a rational timescale, so one
    frame is always an integer number of ticks, including NTSC rates. Keep the
    optional precision multiplier below FFmpeg's practical MOV ceiling: using
    30000/1001 * 512 produced a 15,360,000 Hz codec timebase which FFmpeg 8
    warns is too high and can leave a short segment mux waiting indefinitely.
    """
    # Integer frame rates keep the extra clock precision used by the existing
    # 24/30/60fps concat path. A fractional rate already has an exact natural
    # MOV clock: at N/D fps, a timescale of N makes every frame exactly D ticks.
    # Multiplying that clock adds no accuracy and is what made NTSC unsafe.
    return fps.numerator if fps.denominator != 1 else fps.numerator * 512


# -------- Per-segment extraction (Rule 2 + Rule 3) --------------------------


def extract_segment(
    source: Path,
    seg_start: float,
    duration: float,
    grade_filter: str,
    out_path: Path,
    preview: bool = False,
    draft: bool = False,
    canvas: tuple[int, int] | None = None,
    fps: str | int | float | Fraction | None = None,
    speed: float = 1.0,
    crop: dict | None = None,
    audio_gain_db: float = 0.0,
    mute: bool = False,
) -> None:
    """Extract a cut range as its own MP4 with grade + 30ms audio fades baked in.

    `-ss` before `-i` for fast accurate seeking. Every segment is fitted and
    padded onto the same `canvas` at the same `fps` so the downstream concat
    can stream-copy safely. When `canvas`/`fps` are omitted they are derived
    from this source alone, which is only correct for a single-source edit.

    A source with no audio track gets a generated silent one, so mixing
    B-roll or exported animations into a talking-head edit does not fail.

    Quality ladder:
      - final (default): full canvas, libx264 fast CRF 20
      - preview:         full canvas, libx264 medium CRF 22 (evaluable for QC)
      - draft:           1280 long edge, libx264 ultrafast CRF 28 (cuts only)
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if canvas is None:
        width, height = (1080, 1920) if is_portrait_source(source) else (1920, 1080)
        if draft:
            width, height = scale_canvas_for_draft(width, height)
    else:
        width, height = canvas
    out_fps = parse_fps(fps or DEFAULT_FPS)
    output_duration = duration / speed
    frame_duration = 1.0 / float(out_fps)
    quantized_duration = frame_quantized_duration(output_duration, out_fps)

    vf_parts: list[str] = []
    if is_hdr_source(source):
        vf_parts.append(TONEMAP_CHAIN)
    if crop:
        vf_parts.append(
            f"crop={int(crop['width'])}:{int(crop['height'])}:"
            f"{int(crop['x'])}:{int(crop['y'])}")
    vf_parts.append(build_scale_filter(width, height))
    if grade_filter:
        vf_parts.append(grade_filter)
    if abs(speed - 1.0) > 1e-9:
        vf_parts.append(f"setpts=PTS/{speed:.9g}")
    # ``-r`` alone can duplicate an extra frame when a 30fps source is trimmed
    # at a non-frame-aligned timestamp and conformed to 24fps. Normalize the
    # display timeline in the filter graph first; the encoder-side ``-r`` then
    # only declares the already exact cadence.
    vf_parts.extend([
        f"fps=fps={out_fps}:start_time=0",
        f"tpad=stop_mode=clone:stop_duration={frame_duration:.9f}",
        f"trim=duration={quantized_duration:.9f}",
        "setpts=PTS-STARTPTS",
    ])
    vf = ",".join(vf_parts)

    # 30ms audio fades at both edges (Rule 3) — prevent pops
    fade_out_start = max(0.0, min(output_duration, quantized_duration) - 0.03)
    af_parts = []
    if abs(speed - 1.0) > 1e-9:
        af_parts.append(build_atempo_filter(speed))
    if mute:
        af_parts.append("volume=0")
    elif abs(audio_gain_db) > 1e-9:
        af_parts.append(f"volume={audio_gain_db:.3f}dB")
    af_parts.extend([
        "afade=t=in:st=0:d=0.03",
        f"afade=t=out:st={fade_out_start:.3f}:d=0.03",
    ])
    pad_duration = max(0.0, quantized_duration - output_duration)
    # At normal speed this short pad makes the PCM edge cover a video range
    # rounded up to the nearest frame and prevents a pop at stream-copy joins.
    # Do not put apad after atempo: on FFmpeg 8 every finite apad form kept the
    # combined MOV/PCM graph alive indefinitely (reproduced at 30000/1001 with
    # a 0.4s range at 2x). atempo can leave only a sub-frame audio tail
    # difference, which the decoded-sample A/V gate measures. PCM still avoids
    # AAC priming.
    if abs(speed - 1.0) <= 1e-9 and pad_duration > 1e-9:
        af_parts.append(f"apad=pad_dur={pad_duration:.9f}")
    af_parts.extend([
        f"atrim=duration={quantized_duration:.9f}",
        "asetpts=PTS-STARTPTS",
    ])
    af = ",".join(af_parts)

    if draft:
        preset, crf = "ultrafast", "28"
    elif preview:
        preset, crf = "medium", "22"
    else:
        preset, crf = "fast", "20"

    # Limit the *input* before the speed filters. An output-side ``-t`` would
    # truncate slow-motion clips: 2 seconds of source at 0.5x is 4 seconds on
    # the output timeline, not 2 seconds.
    cmd = [
        "ffmpeg", "-y", "-ss", f"{seg_start:.3f}",
        "-t", f"{duration:.3f}", "-i", str(source),
    ]

    silent_source = not has_audio_stream(source)
    if silent_source:
        cmd += [
            "-t", f"{output_duration:.3f}", "-f", "lavfi", "-i",
            "anullsrc=channel_layout=stereo:sample_rate=48000",
        ]

    cmd += [
        "-map", "0:v:0",
        "-map", "1:a:0" if silent_source else "0:a:0",
        "-vf", vf,
        "-af", af,
        "-c:v", "libx264", "-preset", preset, "-crf", crf,
        "-pix_fmt", "yuv420p", "-r", str(out_fps),
        # Segment audio stays uncompressed. AAC is a lapped transform: every
        # independently encoded segment carries priming and padding samples
        # that the concat demuxer keeps, so an AAC intermediate makes the
        # audio run 26.67ms long PER SEGMENT and the error accumulates into
        # visible lip-sync failure. PCM has no priming, so segment durations
        # stay sample-exact; the MOV frame clock below keeps the remaining
        # video-frame quantization bounded instead of turning it into VFR gaps.
        "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2",
        "-video_track_timescale", str(video_track_timescale(out_fps)),
        str(out_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def extract_all_segments(
    edl: dict,
    edit_dir: Path,
    preview: bool,
    draft: bool = False,
) -> list[Path]:
    """Extract every EDL range into edit_dir/clips_graded/seg_NN.mov.
    Returns the ordered list of segment paths.

    If the EDL `grade` is "auto", analyze each segment range with
    `auto_grade_for_clip` and apply a per-segment subtle correction.
    Otherwise, apply the same preset/raw filter to every segment.
    """
    resolved = resolve_grade_filter(edl.get("grade"))
    is_auto = resolved == "__AUTO__"
    clips_dir = edit_dir / (
        "clips_draft" if draft else ("clips_preview" if preview else "clips_graded")
    )
    clips_dir.mkdir(parents=True, exist_ok=True)

    ranges = edl["ranges"]
    sources = edl["sources"]
    width, height, fps = resolve_output_spec(edl, edit_dir, draft=draft)

    seg_paths: list[Path] = []
    print(f"extracting {len(ranges)} segment(s) → {clips_dir.name}/")
    print(f"  canvas: {width}x{height} @ {fps}fps")
    if is_auto:
        print("  (auto-grade per segment: analyzing each range)")

    # Mixed orientations still render — every segment is fitted and padded onto
    # the same canvas — but the letterboxing is a decision the editor should
    # make knowingly, not discover in the preview.
    orientations = {
        "portrait" if is_portrait_source(resolve_path(sources[r["source"]], edit_dir))
        else "landscape"
        for r in ranges
    }
    if len(orientations) > 1:
        print(f"  note: sources mix {' and '.join(sorted(orientations))} orientations — "
              f"the minority will be padded to fit {width}x{height}")

    for i, r in enumerate(ranges):
        src_name = r["source"]
        src_path = resolve_path(sources[src_name], edit_dir)
        start = float(r["start"])
        end = float(r["end"])
        duration = end - start
        speed = range_speed(r)
        output_duration = range_output_duration(r)
        # MOV, not MP4: the intermediates carry PCM audio (see extract_segment)
        # and need an exact rational video timescale. Matroska's default 1/1000
        # clock turns 24fps into alternating 41/42ms timestamps; stream-copying
        # those packets into MP4 produced a false 120fps header and non-CFR
        # joins. Do not add -shortest in extract_segment: allowing the final
        # video frame to cover its full period makes every concat offset land on
        # the next exact frame, while PCM remains sample-exact.
        out_path = clips_dir / f"seg_{i:02d}_{src_name}.mov"

        note = r.get("beat") or r.get("note") or ""
        speed_note = f" → {output_duration:.2f}s @{speed:g}x" if speed != 1.0 else ""
        print(f"  [{i:02d}] {src_name}  {start:7.2f}-{end:7.2f}  "
              f"({duration:5.2f}s{speed_note})  {note}")
        cache_payload = {
            "schema": SEGMENT_CACHE_SCHEMA,
            "source": source_fingerprint(src_path),
            "source_id": src_name,
            "start": start,
            "end": end,
            "grade": edl.get("grade"),
            "range_transform": {
                key: r.get(key)
                for key in ("crop", "position", "speed", "audio_gain_db", "mute")
                if key in r
            },
            "canvas": [width, height],
            "fps": str(fps),
            "preview": preview,
            "draft": draft,
        }
        cache_key = hashlib.sha256(json.dumps(
            cache_payload, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")).hexdigest()
        cache_path = out_path.with_suffix(".cache.json")
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            cached = {}
        cached_output = cached.get("output")
        if (
            out_path.is_file()
            and cached.get("key") == cache_key
            and isinstance(cached_output, dict)
            and fingerprints_match(source_fingerprint(out_path), cached_output)
        ):
            print("        cached segment")
            seg_paths.append(out_path)
            continue

        if is_auto:
            seg_filter, _stats = auto_grade_for_clip(
                src_path, start=start, duration=duration, verbose=False)
            print(f"        grade: {seg_filter or '(none)'}")
        else:
            seg_filter = resolved
        with staging_directory(clips_dir, prefix=f".seg-{i:02d}-") as workspace:
            staged_segment = workspace / out_path.name
            extract_segment(
                src_path, start, duration, seg_filter, staged_segment,
                preview=preview, draft=draft, canvas=(width, height), fps=fps,
                speed=speed,
                crop=r.get("crop"),
                audio_gain_db=float(r.get("audio_gain_db", 0.0)),
                mute=bool(r.get("mute", False)),
            )
            publish_file(staged_segment, out_path)
        atomic_write_json(cache_path, {
            "key": cache_key,
            "inputs": cache_payload,
            "resolved_grade": seg_filter,
            "output": source_fingerprint(out_path),
        })
        seg_paths.append(out_path)

    return seg_paths


# -------- Lossless concat ----------------------------------------------------


def _ffconcat_quote(path: Path) -> str:
    """Quote one absolute path for ffconcat's single-quoted file syntax."""
    return str(path.resolve()).replace("'", r"'\''")


def concat_segments(segment_paths: list[Path], out_path: Path, edit_dir: Path) -> None:
    """Concat the segments: video stream-copied, audio re-encoded once.

    The video copy is Hard Rule 2 — it is what stops every segment being
    compressed twice when overlays are added later.

    The audio is encoded here, once, from the segments' PCM. It is the only
    AAC generation before loudness normalization, so this costs nothing in
    quality relative to encoding it per segment — and it is what keeps the
    output sample-exact.

    Measured on a 2s-per-segment edit, audio length minus video length:

        segments      1       2       4       8      12
        AAC parts   +27ms   +53ms  +107ms  +213ms  +320ms
        PCM parts     0ms     0ms     0ms     0ms     0ms

    Past roughly 100ms that is visible lip-sync failure, and a normal
    talking-head edit has far more than twelve cuts.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    concat_list = edit_dir / "_concat.txt"
    # ffconcat uses shell-like single quoting. A footage directory containing an
    # apostrophe otherwise turns into a syntactically valid list that points at
    # the wrong file.
    concat_list.write_text(
        "".join(f"file '{_ffconcat_quote(path)}'\n" for path in segment_paths),
        encoding="utf-8",
    )

    cmd = [
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0",
        "-i", str(concat_list),
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        "-movflags", "+faststart",
        str(out_path),
    ]
    print(f"concat → {out_path.name}")
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    concat_list.unlink(missing_ok=True)


def assemble_segments(
    segment_paths: list[Path],
    ranges: list[dict],
    out_path: Path,
    edit_dir: Path,
    *,
    preview: bool = False,
    draft: bool = False,
    fps: str | int | float | Fraction = DEFAULT_FPS,
) -> None:
    """Preserve lossless concat for cuts; render one graph for crossfades."""
    overlaps = [transition_duration_after(item) for item in ranges[:-1]]
    if not any(overlaps):
        concat_segments(segment_paths, out_path, edit_dir)
        return

    inputs = [value for path in segment_paths for value in ("-i", str(path))]
    filters: list[str] = []
    current_video = "[0:v]"
    current_audio = "[0:a]"
    current_duration = range_timeline_duration(ranges[0], fps)

    for index in range(1, len(segment_paths)):
        overlap = transition_duration_after(ranges[index - 1])
        video_label = f"[joinv{index}]"
        audio_label = f"[joina{index}]"
        if overlap > 0:
            offset = current_duration - overlap
            filters.append(
                f"{current_video}[{index}:v]xfade=transition=fade:"
                f"duration={overlap:.6f}:offset={offset:.6f}{video_label}"
            )
            filters.append(
                f"{current_audio}[{index}:a]acrossfade=d={overlap:.6f}:"
                f"c1=tri:c2=tri{audio_label}"
            )
            current_duration += range_timeline_duration(ranges[index], fps) - overlap
        else:
            filters.append(
                f"{current_video}{current_audio}[{index}:v][{index}:a]"
                f"concat=n=2:v=1:a=1{video_label}{audio_label}"
            )
            current_duration += range_timeline_duration(ranges[index], fps)
        current_video, current_audio = video_label, audio_label

    if draft:
        preset, crf = "ultrafast", "28"
    elif preview:
        preset, crf = "medium", "22"
    else:
        preset, crf = "fast", "18"
    cmd = [
        "ffmpeg", "-y", *inputs,
        "-filter_complex", ";".join(filters),
        "-map", current_video, "-map", current_audio,
        "-c:v", "libx264", "-preset", preset, "-crf", crf,
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        "-movflags", "+faststart", str(out_path),
    ]
    print(f"transition composite → {out_path.name} ({len(overlaps)} boundary/boundaries)")
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


# -------- Master SRT (Rule 5) ------------------------------------------------


PUNCT_BREAK = set(".,!?;:。！？；：")
NO_SPACE_BEFORE = set(",.!?;:%)]}、。，！？；：％）］｝」』】〉》")
NO_SPACE_AFTER = set("([{（［｛「『【〈《")


# -------- Script-aware subtitle styling -------------------------------------
#
# The shipped `bold-overlay` style — 2-word UPPERCASE chunks in Helvetica — is
# built around Latin text and breaks in two ways on Korean, Japanese or
# Chinese footage:
#
#   1. Helvetica has no Hangul or Han coverage, so libass falls back to
#      whatever it can find and frequently renders tofu boxes.
#   2. Chunking by word count ignores that CJK glyphs are full-width and carry
#      far more meaning per character. Two Korean 어절 can run twice the
#      on-screen width of two English words, so a fixed 2-word rule produces
#      lines that overflow the frame.
#
# So the caption style is derived from the script of the transcript itself,
# and any of it can be overridden per-project via the EDL's `subtitle_style`.

CJK_RANGES = (
    (0x1100, 0x11FF),   # Hangul Jamo
    (0x3040, 0x30FF),   # Hiragana + Katakana
    (0x3130, 0x318F),   # Hangul Compatibility Jamo
    (0x3400, 0x4DBF),   # CJK Unified Ideographs Extension A
    (0x4E00, 0x9FFF),   # CJK Unified Ideographs
    (0xA960, 0xA97F),   # Hangul Jamo Extended-A
    (0xAC00, 0xD7A3),   # Hangul Syllables
    (0xD7B0, 0xD7FF),   # Hangul Jamo Extended-B
    (0xF900, 0xFAFF),   # CJK Compatibility Ideographs
)

# Ordered by preference. Korean-specific families first: the pan-CJK fallback
# renders Hangul correctly but picks Japanese glyph variants for shared Han
# characters, which looks subtly wrong in Korean captions.
CJK_FAMILY_PREFERENCES = (
    "Noto Sans CJK KR",
    "Noto Sans KR",
    "NanumGothic",
    "NanumBarunGothic",
    "Source Han Sans KR",
    "Apple SD Gothic Neo",
    "AppleGothic",
    "Malgun Gothic",
    "Noto Sans CJK JP",
)

# Last-resort family names when fontconfig is unavailable (macOS ships none).
PLATFORM_CJK_FALLBACK = {
    "darwin": "Apple SD Gothic Neo",
    "win32": "Malgun Gothic",
}

# Per-script caption defaults.
#
# `max_chars` for CJK is 14: Korean and Japanese broadcast subtitle practice
# caps a line around 13-16 full-width characters, beyond which the viewer
# cannot read it inside a two-second cue. For Latin it is a generous safety
# valve rather than the primary rule — the 2-word count almost always fires
# first, and 28 characters only trips on unusually long pairs.
SCRIPT_DEFAULTS: dict[str, dict] = {
    "latin": {"case": "upper", "max_words": 2, "max_chars": 28},
    "cjk": {"case": "none", "max_words": 4, "max_chars": 14},
}


def _is_cjk_char(ch: str) -> bool:
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in CJK_RANGES)


def _is_unspaced_cjk_char(ch: str) -> bool:
    """Return whether a glyph belongs to Han/Kana scripts without word spaces.

    Hangul deliberately is not included: Korean provider tokens normally map
    to eojeol and require spaces between tokens, while Japanese and Chinese
    tokenizers often return one character or short morpheme per token.
    """

    cp = ord(ch)
    return any(
        lo <= cp <= hi
        for lo, hi in (
            (0x3040, 0x30FF),
            (0x3400, 0x4DBF),
            (0x4E00, 0x9FFF),
            (0xF900, 0xFAFF),
        )
    )


def _join_caption_tokens(words: list[dict]) -> str:
    """Join provider tokens using script-aware East Asian spacing rules."""

    pieces: list[str] = []
    for word in words:
        token = re.sub(r"\s+", " ", str(word.get("text") or "")).strip()
        if not token:
            continue
        if not pieces:
            pieces.append(token)
            continue
        left = pieces[-1][-1]
        right = token[0]
        needs_space = not (
            right in NO_SPACE_BEFORE
            or left in NO_SPACE_AFTER
            or _is_unspaced_cjk_char(left)
            or _is_unspaced_cjk_char(right)
        )
        pieces.append((" " if needs_space else "") + token)
    return "".join(pieces)


def detect_script(text: str) -> str:
    """Classify text as 'cjk' or 'latin' by the share of CJK characters.

    A threshold rather than "any CJK character" so a single borrowed word or
    a stray symbol in an English transcript does not flip the whole style.
    """
    meaningful = [c for c in text if c.isalpha() or _is_cjk_char(c)]
    if not meaningful:
        return "latin"
    cjk = sum(1 for c in meaningful if _is_cjk_char(c))
    return "cjk" if cjk / len(meaningful) >= 0.2 else "latin"


def _installed_families(lang: str | None = None) -> set[str]:
    """Font families fontconfig reports as installed, optionally for a language.

    Returns an empty set when fontconfig is missing, which is the normal case
    on macOS — callers fall back to a platform default family name and let
    libass resolve it.
    """
    cmd = ["fc-list"]
    if lang:
        cmd.append(f":lang={lang}")
    cmd.append("family")
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    except (subprocess.CalledProcessError, OSError):
        return set()

    families: set[str] = set()
    for line in out.splitlines():
        for alias in line.split(","):
            alias = alias.strip()
            if alias:
                families.add(alias)
    return families


def resolve_subtitle_font(script: str) -> str:
    """Pick a caption font family that can actually render the script."""
    if script != "cjk":
        return "Helvetica"

    installed = _installed_families("ko")
    for family in CJK_FAMILY_PREFERENCES:
        if family in installed:
            return family
    if installed:
        return sorted(installed)[0]
    return PLATFORM_CJK_FALLBACK.get(sys.platform, "Noto Sans CJK KR")


def resolve_subtitle_style(script: str, overrides: dict | None = None) -> dict:
    """Merge script defaults with the EDL's optional `subtitle_style` block."""
    style = {
        "font": resolve_subtitle_font(script),
        "font_size": 18,
        "bold": True,
        "outline": 2,
        "margin_v": 90,
        "script": script,
        **SCRIPT_DEFAULTS.get(script, SCRIPT_DEFAULTS["latin"]),
    }
    for key, value in (overrides or {}).items():
        if value is not None:
            style[key] = value
    return style


def build_force_style(style: dict) -> str:
    """Render a style dict into an ffmpeg `subtitles=force_style` string.

    MarginV stays a platform safe-zone rule (see SUB_FORCE_STYLE) regardless
    of script — it is about where the platform UI sits, not about the font.
    """
    return (
        f"FontName={style['font']},"
        f"FontSize={int(style['font_size'])},"
        f"Bold={1 if style.get('bold', True) else 0},"
        "PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BackColour=&H00000000,"
        f"BorderStyle=1,Outline={int(style.get('outline', 2))},Shadow=0,"
        f"Alignment=2,MarginV={int(style['margin_v'])}"
    )


def _chunk_words(words: list[dict], max_words: int, max_chars: int) -> list[list[dict]]:
    """Group words into caption chunks bounded by word count AND line length.

    Breaks early on sentence-ending punctuation: a cue that straddles a
    sentence boundary reads as a stumble on screen.
    """
    chunks: list[list[dict]] = []
    current: list[dict] = []

    for w in words:
        text = (w.get("text") or "").strip()
        if not text:
            continue

        projected = len(_join_caption_tokens([*current, w]))
        if current and (len(current) >= max_words or projected > max_chars):
            chunks.append(current)
            current = []

        current.append(w)

        if text[-1] in PUNCT_BREAK:
            chunks.append(current)
            current = []

    if current:
        chunks.append(current)
    return chunks


def _srt_timestamp(seconds: float) -> str:
    total_ms = int(round(seconds * 1000))
    h, rem = divmod(total_ms, 3600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _words_in_range(transcript: dict, t_start: float, t_end: float) -> list[dict]:
    out: list[dict] = []
    for w in transcript.get("words", []):
        if w.get("type") != "word":
            continue
        ws = w.get("start")
        we = w.get("end")
        if ws is None or we is None:
            continue
        if we <= t_start or ws >= t_end:
            continue
        out.append(w)
    return out


def build_master_srt(edl: dict, edit_dir: Path, out_path: Path) -> dict:
    """Build an output-timeline SRT from per-source transcripts.

    - Chunk size and casing come from the transcript's script (Latin gets the
      shipped 2-word UPPERCASE style; CJK gets character-budgeted natural case)
    - Output times computed as word.start - segment_start + segment_offset

    Returns the resolved subtitle style so the caller can build a matching
    `force_style` for the burn-in pass.
    """
    transcripts_dir = edit_dir / "transcripts"
    # Detect the script once, from the whole edit — a caption style that
    # changed partway through the video would read as a mistake.
    sampled: list[str] = []
    for name in {r["source"] for r in edl["ranges"]}:
        tr_path = transcripts_dir / f"{name}.json"
        if tr_path.exists():
            data = json.loads(tr_path.read_text(encoding="utf-8"))
            sampled.append(data.get("text") or "")
    script = detect_script(" ".join(sampled))
    style = resolve_subtitle_style(script, edl.get("subtitle_style"))
    max_words = int(style["max_words"])
    max_chars = int(style["max_chars"])
    uppercase = style.get("case") == "upper"

    entries: list[tuple[float, float, str]] = []
    seg_offset = 0.0
    _, _, output_fps = resolve_output_spec(edl, edit_dir)

    for r in edl["ranges"]:
        src_name = r["source"]
        seg_start = float(r["start"])
        seg_end = float(r["end"])
        speed = range_speed(r)
        output_duration = range_timeline_duration(r, output_fps)
        transition_overlap = transition_duration_after(r)
        caption_end = seg_offset + output_duration - transition_overlap

        tr_path = transcripts_dir / f"{src_name}.json"
        if not tr_path.exists():
            if not edl.get("allow_untranscribed", False):
                raise FileNotFoundError(
                    f"required transcript is missing for {src_name}: {tr_path}"
                )
            print(f"  no transcript for {src_name}, skipping captions for this segment")
            seg_offset += output_duration - transition_overlap
            continue

        transcript = json.loads(tr_path.read_text(encoding="utf-8"))
        words_in_seg = _words_in_range(transcript, seg_start, seg_end)
        chunks = _chunk_words(words_in_seg, max_words, max_chars)

        for chunk in chunks:
            local_start = max(seg_start, chunk[0].get("start", seg_start))
            local_end = min(seg_end, chunk[-1].get("end", seg_end))
            out_start = max(0.0, local_start - seg_start) / speed + seg_offset
            out_end = max(0.0, local_end - seg_start) / speed + seg_offset
            if transition_overlap:
                out_end = min(out_end, caption_end)
            if out_end <= out_start:
                continue
            text = _join_caption_tokens(chunk)
            # Strip trailing separators for a cleaner caption line
            text = text.rstrip(",;:")
            if uppercase:
                text = text.upper()
            entries.append((out_start, out_end, text))

        seg_offset += output_duration - transition_overlap

    # Sort and write as SRT
    entries.sort(key=lambda e: e[0])
    lines: list[str] = []
    for i, (a, b, t) in enumerate(entries, start=1):
        lines.append(str(i))
        lines.append(f"{_srt_timestamp(a)} --> {_srt_timestamp(b)}")
        lines.append(t)
        lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"master SRT → {out_path.name} ({len(entries)} cues)")
    print(f"  script: {script}  font: {style['font']}  "
          f"chunk: ≤{max_words} words / ≤{max_chars} chars  case: {style['case']}")
    return style


# -------- Loudness normalization (social-ready audio) -----------------------


# Social-media standard: -14 LUFS integrated, -1 dBTP peak, LRA 11 LU.
# Matches YouTube / Instagram / TikTok / X / LinkedIn normalization targets.
LOUDNORM_I = -14.0
LOUDNORM_TP = -1.0
LOUDNORM_LRA = 11.0


def measure_loudness(video_path: Path) -> dict[str, str] | None:
    """Run ffmpeg loudnorm first pass and parse the JSON measurement.

    Returns a dict with measured_i, measured_tp, measured_lra, measured_thresh,
    target_offset, or None if measurement failed.
    """
    filter_str = (
        f"loudnorm=I={LOUDNORM_I}:TP={LOUDNORM_TP}:LRA={LOUDNORM_LRA}:print_format=json"
    )
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-nostats",
        "-i", str(video_path),
        "-af", filter_str,
        "-vn", "-f", "null", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    # loudnorm prints the JSON to stderr at the end of the run
    stderr = proc.stderr

    # Find the JSON block — loudnorm output contains a `{ ... }` block
    start = stderr.rfind("{")
    end = stderr.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        data = json.loads(stderr[start : end + 1])
    except json.JSONDecodeError:
        return None
    needed = {"input_i", "input_tp", "input_lra", "input_thresh", "target_offset"}
    if not needed.issubset(data.keys()):
        return None

    # A silent track measures as `-inf` LUFS with `inf` target_offset. Those
    # strings are valid JSON but ffmpeg rejects them as filter arguments, so
    # feeding the measurement straight into pass 2 aborts the whole render
    # (exit 222). Digital silence is not exotic — a fully silent B-roll edit,
    # or a source whose audio track exists but carries nothing, both land here.
    # Treat a non-finite measurement as a failed measurement.
    for key in needed:
        try:
            if not math.isfinite(float(data[key])):
                return None
        except (TypeError, ValueError):
            return None
    return data


SILENCE_FLOOR_DB = -60.0


def audio_is_silent(video_path: Path, floor_db: float = SILENCE_FLOOR_DB) -> bool:
    """True if the audio track carries nothing above `floor_db`.

    Loudness normalization of digital silence is undefined: the measured level
    is -inf, so the gain needed to reach -14 LUFS is +inf, and applying it
    produces NaN samples that the AAC encoder rejects outright (`Error
    submitting audio frame`). Both the two-pass and the one-pass path hit this,
    so the only safe answer is to detect silence up front and skip.

    This is not a corner case: silent B-roll gets a generated silent track by
    design, and rendered demos and screen captures frequently ship an AAC track
    carrying nothing at all.
    """
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(video_path),
         "-af", "volumedetect", "-vn", "-f", "null", "-"],
        capture_output=True, text=True,
    )
    m = re.search(r"max_volume:\s*(-?[\d.]+) dB", proc.stderr)
    if not m:
        # No audio stream at all, or the probe failed — nothing to normalize.
        return True
    return float(m.group(1)) <= floor_db


def apply_loudnorm_two_pass(
    input_path: Path,
    output_path: Path,
    preview: bool = False,
) -> bool:
    """Run two-pass loudnorm on input_path, write normalized copy to output_path.

    Returns True on success, False if measurement failed (caller should fall
    back to copying the input unchanged).

    In preview mode, skips the measurement pass and uses a one-pass approximation
    for speed. Final mode always does the proper two-pass.
    """
    if audio_is_silent(input_path):
        print("  audio is silent — skipping loudness normalization")
        subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-nostats", "-i", str(input_path),
             "-c", "copy", "-movflags", "+faststart", str(output_path)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )
        return True

    if preview:
        # One-pass approximation — faster, slightly less accurate.
        filter_str = f"loudnorm=I={LOUDNORM_I}:TP={LOUDNORM_TP}:LRA={LOUDNORM_LRA}"
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-nostats",
            "-i", str(input_path),
            "-c:v", "copy",
            "-af", filter_str,
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
            "-movflags", "+faststart",
            str(output_path),
        ]
        print(f"  loudnorm (1-pass preview) → {output_path.name}")
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        return True

    # Full two-pass
    print(f"  loudnorm pass 1: measuring {input_path.name}")
    measurement = measure_loudness(input_path)
    if measurement is None:
        print("  loudnorm measurement failed — falling back to 1-pass")
        return apply_loudnorm_two_pass(input_path, output_path, preview=True)

    print(f"    measured: I={measurement['input_i']} LUFS  "
          f"TP={measurement['input_tp']}  LRA={measurement['input_lra']}")

    filter_str = (
        f"loudnorm=I={LOUDNORM_I}:TP={LOUDNORM_TP}:LRA={LOUDNORM_LRA}"
        f":measured_I={measurement['input_i']}"
        f":measured_TP={measurement['input_tp']}"
        f":measured_LRA={measurement['input_lra']}"
        f":measured_thresh={measurement['input_thresh']}"
        f":offset={measurement['target_offset']}"
        f":linear=true"
    )
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-nostats",
        "-i", str(input_path),
        "-c:v", "copy",
        "-af", filter_str,
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        "-movflags", "+faststart",
        str(output_path),
    ]
    print(f"  loudnorm pass 2: normalizing → {output_path.name}")
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    return True


# -------- Final compositing (Rule 1 + Rule 4) -------------------------------


def force_style_for_srt(srt_path: Path, overrides: dict | None = None) -> str:
    """Derive a burn-in style from an SRT's own text.

    Used when the EDL points at a subtitle file we did not generate — the
    caption font still has to cover whatever script is actually in it.
    """
    try:
        raw = srt_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return SUB_FORCE_STYLE
    # Drop cue numbers and timing lines so only caption text is classified.
    text = " ".join(
        line for line in raw.splitlines()
        if "-->" not in line and not line.strip().isdigit()
    )
    return build_force_style(resolve_subtitle_style(detect_script(text), overrides))


def build_final_composite(
    base_path: Path,
    overlays: list[dict],
    subtitles_path: Path | None,
    out_path: Path,
    edit_dir: Path,
    force_style: str | None = None,
    audio_tracks: list[dict] | None = None,
) -> None:
    """Final pass: base → overlays (PTS-shifted) → subtitles LAST → out.

    If there are no overlays and no subtitles, just copy base to out.
    """
    has_overlays = bool(overlays)
    has_subs = subtitles_path is not None and subtitles_path.exists()
    audio_tracks = audio_tracks or []
    has_audio_tracks = bool(audio_tracks)

    if not has_overlays and not has_subs and not has_audio_tracks:
        # Nothing to do — just rename/copy base to final name
        run(["ffmpeg", "-y", "-i", str(base_path), "-c", "copy", str(out_path)], quiet=True)
        return

    inputs: list[str] = ["-i", str(base_path)]
    for ov in overlays:
        ov_path = resolve_path(ov["file"], edit_dir)
        inputs += ["-i", str(ov_path)]
    for track in audio_tracks:
        inputs += ["-i", str(resolve_path(track["file"], edit_dir))]

    filter_parts: list[str] = []
    # PTS-shift every overlay so its frame 0 lands at start_in_output
    for idx, ov in enumerate(overlays, start=1):
        t = float(ov["start_in_output"])
        filter_parts.append(f"[{idx}:v]setpts=PTS-STARTPTS+{t}/TB[a{idx}]")

    # Chain overlays on top of base
    current = "[0:v]"
    for idx, ov in enumerate(overlays, start=1):
        t = float(ov["start_in_output"])
        dur = float(ov["duration"])
        end = t + dur
        next_label = f"[v{idx}]"
        filter_parts.append(
            f"{current}[a{idx}]overlay=enable='between(t,{t:.3f},{end:.3f})'{next_label}"
        )
        current = next_label

    # Subtitles LAST — Rule 1
    if has_subs:
        subs_abs = str(subtitles_path.resolve()).replace(":", r"\:").replace("'", r"\'")
        style = force_style or SUB_FORCE_STYLE
        filter_parts.append(
            f"{current}subtitles='{subs_abs}':force_style='{style}'[outv]"
        )
        out_label = "[outv]"
    else:
        # Rename the last overlay output to [outv] for consistency
        if has_overlays:
            filter_parts.append(f"{current}null[outv]")
            out_label = "[outv]"
        else:
            # With an audio-only filter graph the base video is not a filter
            # output label; map the input stream directly (``0:v``). FFmpeg 8
            # rejects ``[0:v]`` here as a nonexistent filter output.
            out_label = "0:v"

    audio_labels: list[str] = []
    base_has_audio = has_audio_stream(base_path)
    if base_has_audio:
        audio_labels.append("[0:a]")
    audio_input_start = 1 + len(overlays)
    for index, track in enumerate(audio_tracks):
        input_index = audio_input_start + index
        source_start = float(track.get("source_start", 0.0))
        duration = float(track["duration"])
        output_start = float(track["start_in_output"])
        gain = float(track.get("gain_db", 0.0))
        label = f"[mix{index}]"
        filter_parts.append(
            f"[{input_index}:a]atrim=start={source_start:.6f}:duration={duration:.6f},"
            f"asetpts=PTS-STARTPTS+{output_start:.6f}/TB,volume={gain:.3f}dB{label}"
        )
        audio_labels.append(label)

    audio_out_label: str | None = None
    if has_audio_tracks and audio_labels:
        if len(audio_labels) == 1:
            filter_parts.append(f"{audio_labels[0]}anull[outa]")
        else:
            filter_parts.append(
                f"{''.join(audio_labels)}amix=inputs={len(audio_labels)}:"
                "duration=first:dropout_transition=0,alimiter=limit=0.95[outa]"
            )
        audio_out_label = "[outa]"

    filter_complex = ";".join(filter_parts)

    cmd = [
        "ffmpeg", "-y",
        *inputs,
        "-filter_complex", filter_complex,
        "-map", out_label,
    ]
    # The base normally has audio because extract_segment guarantees it, but a
    # hand-assembled base must not turn into a hard ffmpeg failure here.
    if audio_out_label is not None:
        cmd += ["-map", audio_out_label, "-c:a", "aac", "-b:a", "192k",
                "-ar", "48000", "-ac", "2"]
    elif base_has_audio:
        cmd += ["-map", "0:a", "-c:a", "copy"]
    else:
        print("  note: base has no audio track — rendering video only")

    cmd += [
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(out_path),
    ]
    print(f"compositing → {out_path.name}")
    print(f"  overlays: {len(overlays)}, audio tracks: {len(audio_tracks)}, "
          f"subtitles: {'yes' if has_subs else 'no'}")
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


# -------- Main ---------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="Render a video from an EDL")
    ap.add_argument("edl", type=Path, help="Path to edl.json")
    ap.add_argument("-o", "--output", type=Path, required=True, help="Output video path")
    ap.add_argument(
        "--preview",
        action="store_true",
        help="Preview mode: 1080p, medium, CRF 22 — evaluable for QC, faster than final.",
    )
    ap.add_argument(
        "--draft",
        action="store_true",
        help="Draft mode: 720p, ultrafast, CRF 28 — cut-point verification only.",
    )
    ap.add_argument(
        "--build-subtitles",
        action="store_true",
        help="Build master.srt from transcripts + EDL offsets before compositing",
    )
    ap.add_argument(
        "--no-subtitles",
        action="store_true",
        help="Skip subtitles even if the EDL references one",
    )
    ap.add_argument(
        "--no-loudnorm",
        action="store_true",
        help="Skip audio loudness normalization. Default is on (-14 LUFS, -1 dBTP, LRA 11).",
    )
    ap.add_argument("--lock-held", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    edl_path = args.edl.resolve()
    if not edl_path.exists():
        sys.exit(f"edl not found: {edl_path}")

    try:
        edl = json.loads(edl_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        sys.exit(f"invalid EDL JSON: {exc}")
    edit_dir = edl_path.parent
    out_path = args.output.resolve()

    try:
        require_valid_edl(
            edl,
            edit_dir,
            output_path=out_path,
            check_subtitles=not (args.no_subtitles or args.build_subtitles),
        )
    except EdlValidationError:
        sys.exit(2)

    try:
        lock_context = nullcontext() if args.lock_held else exclusive_lock(edit_dir, "render")
        with lock_context:
            with staging_directory(out_path.parent, prefix=".video-use-render-") as workspace:
                staged_out = workspace / out_path.name

                # 1. Extract per-segment (auto-grade per range if EDL grade is "auto")
                segment_paths = extract_all_segments(
                    edl, edit_dir, preview=args.preview, draft=args.draft
                )

                # 2. Concat → base
                if args.draft:
                    base_name = "base_draft.mp4"
                elif args.preview:
                    base_name = "base_preview.mp4"
                else:
                    base_name = "base.mp4"
                base_path = edit_dir / base_name
                _, _, output_fps = resolve_output_spec(
                    edl, edit_dir, draft=args.draft
                )
                assemble_segments(
                    segment_paths, edl["ranges"], base_path, edit_dir,
                    preview=args.preview, draft=args.draft, fps=output_fps,
                )

                # 3. Subtitles: build if requested, resolve final path + burn-in style
                subs_path: Path | None = None
                force_style: str | None = None
                if not args.no_subtitles:
                    if args.build_subtitles:
                        subs_path = edit_dir / "master.srt"
                        force_style = build_force_style(
                            build_master_srt(edl, edit_dir, subs_path))
                    elif edl.get("subtitles"):
                        subs_path = resolve_path(edl["subtitles"], edit_dir)
                        if not subs_path.exists():
                            print(f"warning: subtitles path in EDL does not exist: {subs_path}")
                            subs_path = None
                        else:
                            force_style = force_style_for_srt(
                                subs_path, edl.get("subtitle_style"))

                # 4. Composite and normalize inside the workspace. The user's
                # previous output is replaced only after every ffmpeg command succeeds.
                overlays = edl.get("overlays") or []
                audio_tracks = edl.get("audio_tracks") or []
                if args.no_loudnorm:
                    build_final_composite(
                        base_path, overlays, subs_path, staged_out, edit_dir,
                        force_style=force_style, audio_tracks=audio_tracks,
                    )
                else:
                    tmp_composite = workspace / f"{out_path.stem}.prenorm.mp4"
                    build_final_composite(
                        base_path, overlays, subs_path, tmp_composite, edit_dir,
                        force_style=force_style, audio_tracks=audio_tracks,
                    )
                    print("loudness normalization → social-ready (-14 LUFS / -1 dBTP / LRA 11)")
                    apply_loudnorm_two_pass(
                        tmp_composite, staged_out, preview=args.preview or args.draft
                    )

                size_mb = staged_out.stat().st_size / (1024 * 1024)
                publish_file(staged_out, out_path)
                print(f"\ndone: {out_path} ({size_mb:.1f} MB)")
    except ProjectBusyError as exc:
        sys.exit(f"render refused: {exc}")


if __name__ == "__main__":
    main()
