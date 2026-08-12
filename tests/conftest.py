"""Shared fixtures for the video-use regression harness.

Everything here is synthetic. Clips come from ffmpeg's `lavfi` sources and
transcripts are hand-built dicts in Scribe's schema, so **no test in this
suite calls the ElevenLabs API or spends a credit.** That is deliberate: the
Hard Rules in SKILL.md all fail silently (hidden captions, drifted SRT,
audio pops), and a suite that costs money per run never gets run.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
HELPERS = REPO_ROOT / "helpers"

# Keep direct script imports working in tests exactly as agent invocations do.
if str(HELPERS) not in sys.path:
    sys.path.insert(0, str(HELPERS))


# -------- Synthetic media ----------------------------------------------------


def make_clip(
    path: Path,
    *,
    width: int = 320,
    height: int = 180,
    duration: float = 4.0,
    fps: int | str = 30,
    freq: int = 440,
    hdr: bool = False,
    silent: bool = False,
) -> Path:
    """Render a small synthetic test clip with ffmpeg.

    `hdr=True` tags the stream as HLG/Rec.2020 so `is_hdr_source` detects it
    without needing real HDR footage.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi",
        "-i", f"testsrc2=size={width}x{height}:rate={fps}:duration={duration}",
    ]
    if not silent:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency={freq}:duration={duration}"]

    cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"]
    if hdr:
        # `-color_trc` alone does not reach the H.264 VUI through libx264, so the
        # muxed file comes back as color_transfer=unknown. Writing the VUI
        # directly via x264 params is what actually tags the stream as HLG.
        cmd += [
            "-x264-params", "transfer=arib-std-b67:colorprim=bt2020:colormatrix=bt2020nc",
            "-colorspace", "bt2020nc",
        ]
    if not silent:
        cmd += ["-c:a", "aac", "-b:a", "128k", "-ar", "48000", "-shortest"]

    cmd += [str(path)]
    subprocess.run(cmd, check=True, capture_output=True)
    return path


def probe(video: Path, entries: str, stream: str = "v:0") -> str:
    """Thin ffprobe wrapper returning raw stdout for the requested entries."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", stream,
         "-show_entries", entries, "-of", "default=noprint_wrappers=1:nokey=1",
         str(video)],
        capture_output=True, text=True, check=True,
    )
    return out.stdout.strip()


def probe_duration(video: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(video)],
        capture_output=True, text=True, check=True,
    )
    return float(out.stdout.strip())


def has_audio_stream(video: Path) -> bool:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
         "stream=index", "-of", "csv=p=0", str(video)],
        capture_output=True, text=True, check=True,
    )
    return bool(out.stdout.strip())


# -------- Synthetic Scribe transcripts --------------------------------------


def make_transcript(spec: list[tuple], path: Path | None = None) -> dict:
    """Build a Scribe-shaped transcript from `(text, start, end[, speaker])` tuples.

    Inserts a `spacing` entry for every inter-word gap, which is what
    `pack_transcripts.group_into_phrases` reads to detect silences.
    """
    words: list[dict] = []
    prev_end: float | None = None
    for item in spec:
        text, start, end = item[0], float(item[1]), float(item[2])
        speaker = item[3] if len(item) > 3 else "speaker_0"
        if prev_end is not None and start > prev_end:
            words.append(
                {"text": " ", "start": prev_end, "end": start, "type": "spacing"}
            )
        words.append(
            {
                "text": text,
                "start": start,
                "end": end,
                "type": "audio_event" if text.startswith("(") else "word",
                "speaker_id": speaker,
            }
        )
        prev_end = end

    payload = {"language_code": "eng", "text": " ".join(s[0] for s in spec), "words": words}
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


# -------- ffmpeg command capture --------------------------------------------


class CommandRecorder:
    """Records ffmpeg invocations instead of running them.

    Used for the Hard Rules that are properties of the *command we build*
    (filter ordering, PTS shift, fade placement) rather than of the pixels.

    `ffprobe` calls pass through to the real binary — the probes that decide
    HDR tone-mapping and portrait scaling read actual stream metadata, and
    stubbing them out would test a fiction.
    """

    def __init__(self) -> None:
        self.commands: list[list[str]] = []
        self._real_run = subprocess.run

    def __call__(self, cmd, *args, **kwargs):  # mimics subprocess.run
        cmd_list = [str(c) for c in cmd]
        if cmd_list and Path(cmd_list[0]).name.startswith("ffprobe"):
            return self._real_run(cmd, *args, **kwargs)
        self.commands.append(cmd_list)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    def find(self, needle: str) -> list[str]:
        """Return the first recorded command containing `needle` in any argument."""
        for cmd in self.commands:
            if any(needle in arg for arg in cmd):
                return cmd
        raise AssertionError(
            f"no recorded command contained {needle!r}. "
            f"Recorded {len(self.commands)} command(s)."
        )

    @staticmethod
    def arg_after(cmd: list[str], flag: str) -> str:
        return cmd[cmd.index(flag) + 1]


@pytest.fixture
def recorder(monkeypatch) -> CommandRecorder:
    """Patch out ffmpeg execution in render.py and record the commands."""
    import render

    rec = CommandRecorder()
    monkeypatch.setattr(render.subprocess, "run", rec)
    return rec


# -------- Session-scoped clips ----------------------------------------------


@pytest.fixture(scope="session")
def media_dir(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("media")


@pytest.fixture(scope="session")
def landscape_clip(media_dir) -> Path:
    return make_clip(media_dir / "land.mp4", width=320, height=180, duration=6.0)


@pytest.fixture(scope="session")
def landscape_clip_b(media_dir) -> Path:
    return make_clip(media_dir / "land_b.mp4", width=320, height=180, duration=6.0, freq=660)


@pytest.fixture(scope="session")
def portrait_clip(media_dir) -> Path:
    return make_clip(media_dir / "port.mp4", width=180, height=320, duration=6.0)


@pytest.fixture(scope="session")
def hdr_clip(media_dir) -> Path:
    return make_clip(media_dir / "hdr.mp4", width=320, height=180, duration=4.0, hdr=True)


@pytest.fixture(scope="session")
def silent_clip(media_dir) -> Path:
    return make_clip(media_dir / "silent.mp4", width=320, height=180, duration=4.0, silent=True)


@pytest.fixture(scope="session")
def overlay_clip(media_dir) -> Path:
    """A short silent clip standing in for a rendered animation slot."""
    return make_clip(media_dir / "overlay.mp4", width=320, height=180, duration=2.0, silent=True)


# -------- EDL construction ---------------------------------------------------


@pytest.fixture
def edit_dir(tmp_path) -> Path:
    d = tmp_path / "edit"
    (d / "transcripts").mkdir(parents=True)
    return d


def write_edl(edit_dir: Path, edl: dict) -> Path:
    # Most render E2E cases exercise codec/canvas/audio behavior with synthetic
    # tone clips and intentionally have no speech transcript. Production EDLs
    # are strict by default; these fixtures opt out explicitly.
    edl.setdefault("allow_untranscribed", True)
    path = edit_dir / "edl.json"
    path.write_text(json.dumps(edl, indent=2), encoding="utf-8")
    return path


def run_render(edl_path: Path, out: Path, *extra: str) -> subprocess.CompletedProcess:
    """Invoke render.py as a subprocess, the way the skill actually calls it."""
    cmd = [
        sys.executable, str(HELPERS / "render.py"),
        str(edl_path), "-o", str(out), *extra,
    ]
    return subprocess.run(cmd, capture_output=True, text=True)
