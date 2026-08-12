"""End-to-end renders against real ffmpeg.

These are the slow tests. They exist because the command-level tests can all
pass while the pipeline still produces a broken file — a concat that silently
drops segments, an orientation flip, an audio track that never got written.
Everything here runs in `--draft` (720p ultrafast) to keep the suite usable.
"""

from __future__ import annotations

import json
import subprocess
from types import SimpleNamespace

import pytest
import verify
from conftest import (
    has_audio_stream,
    make_transcript,
    probe,
    probe_duration,
    run_render,
    write_edl,
)

pytestmark = pytest.mark.e2e


def test_two_segments_concat_to_the_expected_duration(
    edit_dir, landscape_clip, landscape_clip_b
):
    edl = write_edl(edit_dir, {
        "version": 1,
        "sources": {"A": str(landscape_clip), "B": str(landscape_clip_b)},
        "ranges": [
            {"source": "A", "start": 0.5, "end": 2.0},   # 1.5s
            {"source": "B", "start": 1.0, "end": 3.0},   # 2.0s
        ],
        "grade": "none",
    })
    out = edit_dir / "final.mp4"

    proc = run_render(edl, out, "--draft", "--no-loudnorm")
    assert proc.returncode == 0, proc.stderr

    assert out.exists()
    assert probe_duration(out) == pytest.approx(3.5, abs=0.2)
    assert has_audio_stream(out), "output lost its audio track"


def test_segments_are_not_silently_dropped(edit_dir, landscape_clip):
    """Four one-second ranges must yield four seconds, not one."""
    edl = write_edl(edit_dir, {
        "sources": {"A": str(landscape_clip)},
        "ranges": [
            {"source": "A", "start": float(i), "end": float(i) + 1.0}
            for i in range(4)
        ],
        "grade": "none",
    })
    out = edit_dir / "final.mp4"

    proc = run_render(edl, out, "--draft", "--no-loudnorm")
    assert proc.returncode == 0, proc.stderr
    assert probe_duration(out) == pytest.approx(4.0, abs=0.25)


def test_portrait_source_keeps_its_orientation(edit_dir, portrait_clip):
    """Regression for upstream #29 — scaling by width flips vertical footage
    into a letterboxed landscape frame."""
    edl = write_edl(edit_dir, {
        "sources": {"P": str(portrait_clip)},
        "ranges": [{"source": "P", "start": 0.0, "end": 2.0}],
        "grade": "none",
    })
    out = edit_dir / "final.mp4"

    proc = run_render(edl, out, "--draft", "--no-loudnorm")
    assert proc.returncode == 0, proc.stderr

    w, h = (int(x) for x in probe(out, "stream=width,height").split())
    assert h > w, f"portrait source rendered as {w}x{h}"


def test_landscape_source_keeps_its_orientation(edit_dir, landscape_clip):
    edl = write_edl(edit_dir, {
        "sources": {"L": str(landscape_clip)},
        "ranges": [{"source": "L", "start": 0.0, "end": 2.0}],
        "grade": "none",
    })
    out = edit_dir / "final.mp4"

    proc = run_render(edl, out, "--draft", "--no-loudnorm")
    assert proc.returncode == 0, proc.stderr

    w, h = (int(x) for x in probe(out, "stream=width,height").split())
    assert w > h, f"landscape source rendered as {w}x{h}"


def test_build_subtitles_produces_cues_and_burns_them(edit_dir, landscape_clip):
    make_transcript(
        [("hello", 0.2, 0.6), ("world", 0.7, 1.2), ("again", 1.3, 1.8)],
        edit_dir / "transcripts" / "A.json",
    )
    edl = write_edl(edit_dir, {
        "sources": {"A": str(landscape_clip)},
        "ranges": [{"source": "A", "start": 0.0, "end": 2.0}],
        "grade": "none",
    })
    out = edit_dir / "final.mp4"

    proc = run_render(edl, out, "--draft", "--no-loudnorm", "--build-subtitles")
    assert proc.returncode == 0, proc.stderr

    srt = edit_dir / "master.srt"
    assert srt.exists()
    body = srt.read_text(encoding="utf-8")
    assert "HELLO WORLD" in body
    assert out.exists() and out.stat().st_size > 0

    report = verify.Report()
    verify.check_caption_visibility(
        out,
        srt,
        report,
        reference=edit_dir / "base_draft.mp4",
    )
    assert report.measures["caption_visibility_ratio"] == 1.0
    assert not report.failed


def test_overlay_composites_without_changing_duration(
    edit_dir, landscape_clip, overlay_clip
):
    edl = write_edl(edit_dir, {
        "sources": {"A": str(landscape_clip)},
        "ranges": [{"source": "A", "start": 0.0, "end": 4.0}],
        "grade": "none",
        "overlays": [
            {"file": str(overlay_clip), "start_in_output": 1.0, "duration": 2.0}
        ],
    })
    out = edit_dir / "final.mp4"

    proc = run_render(edl, out, "--draft", "--no-loudnorm")
    assert proc.returncode == 0, proc.stderr
    assert probe_duration(out) == pytest.approx(4.0, abs=0.25), (
        "an overlay must not extend or truncate the base timeline"
    )


def test_auto_grade_runs_per_segment(edit_dir, landscape_clip):
    """`grade: auto` analyzes each range separately; it must not crash on a
    multi-segment EDL and must still produce a playable file."""
    edl = write_edl(edit_dir, {
        "sources": {"A": str(landscape_clip)},
        "ranges": [
            {"source": "A", "start": 0.0, "end": 1.5},
            {"source": "A", "start": 3.0, "end": 4.5},
        ],
        "grade": "auto",
    })
    out = edit_dir / "final.mp4"

    proc = run_render(edl, out, "--draft", "--no-loudnorm")
    assert proc.returncode == 0, proc.stderr
    assert "auto-grade" in proc.stdout or "grade:" in proc.stdout
    assert probe_duration(out) == pytest.approx(3.0, abs=0.25)


def test_loudness_normalization_hits_the_social_target(edit_dir, landscape_clip):
    """-14 LUFS is what YouTube/TikTok/Reels normalize to. Shipping louder just
    means the platform turns it down and the mix loses headroom."""
    import render

    edl = write_edl(edit_dir, {
        "sources": {"A": str(landscape_clip)},
        "ranges": [{"source": "A", "start": 0.0, "end": 3.0}],
        "grade": "none",
    })
    out = edit_dir / "final.mp4"

    proc = run_render(edl, out, "--draft")  # loudnorm on by default
    assert proc.returncode == 0, proc.stderr

    measured = render.measure_loudness(out)
    assert measured is not None, "could not measure output loudness"
    assert float(measured["input_i"]) == pytest.approx(render.LOUDNORM_I, abs=2.0), (
        f"output integrated loudness {measured['input_i']} LUFS is off target"
    )


def test_mixed_orientation_sources_render_to_one_canvas(
    edit_dir, landscape_clip, portrait_clip
):
    """Before the canvas was pinned, a vertical insert in a horizontal edit
    produced segments of different sizes and the `-c copy` concat emitted a
    file that plays back wrong rather than failing."""
    edl = write_edl(edit_dir, {
        "sources": {"L": str(landscape_clip), "P": str(portrait_clip)},
        "ranges": [
            {"source": "L", "start": 0.0, "end": 1.5},
            {"source": "P", "start": 0.0, "end": 1.5},
            {"source": "L", "start": 2.0, "end": 3.5},
        ],
        "grade": "none",
    })
    out = edit_dir / "final.mp4"

    proc = run_render(edl, out, "--draft", "--no-loudnorm")
    assert proc.returncode == 0, proc.stderr
    assert "mix" in proc.stdout, "mixed orientation should be reported to the editor"
    assert probe_duration(out) == pytest.approx(4.5, abs=0.3), (
        "a dropped or mis-sized segment shows up here as a wrong duration"
    )

    w, h = (int(x) for x in probe(out, "stream=width,height").split())
    assert w > h, "canvas should follow the first source (landscape)"


def test_silent_source_does_not_abort_the_render(edit_dir, landscape_clip, silent_clip):
    """Mixing B-roll into a talking-head edit used to fail at `-map 0:a`."""
    edl = write_edl(edit_dir, {
        "sources": {"A": str(landscape_clip), "B": str(silent_clip)},
        "ranges": [
            {"source": "A", "start": 0.0, "end": 1.5},
            {"source": "B", "start": 0.0, "end": 1.5},
        ],
        "grade": "none",
    })
    out = edit_dir / "final.mp4"

    proc = run_render(edl, out, "--draft", "--no-loudnorm")
    assert proc.returncode == 0, proc.stderr
    assert has_audio_stream(out), "silent B-roll must not drop the audio track"
    assert probe_duration(out) == pytest.approx(3.0, abs=0.25)


def test_output_fps_follows_the_source(edit_dir, landscape_clip):
    """The 30fps source must not be silently conformed to 24."""
    edl = write_edl(edit_dir, {
        "sources": {"A": str(landscape_clip)},
        "ranges": [{"source": "A", "start": 0.0, "end": 2.0}],
        "grade": "none",
    })
    out = edit_dir / "final.mp4"

    proc = run_render(edl, out, "--draft", "--no-loudnorm")
    assert proc.returncode == 0, proc.stderr

    num, _, den = probe(out, "stream=r_frame_rate").partition("/")
    assert float(num) / float(den or 1) == pytest.approx(30.0, abs=0.1)


def test_fractional_ntsc_fps_survives_render(edit_dir, tmp_path):
    from conftest import make_clip

    ntsc = make_clip(
        tmp_path / "ntsc.mp4", width=320, height=180, duration=2.0,
        fps="30000/1001",
    )
    edl = write_edl(edit_dir, {
        "sources": {"N": str(ntsc)},
        "ranges": [{"source": "N", "start": 0.0, "end": 1.5}],
        "grade": "none",
    })
    out = edit_dir / "ntsc-final.mp4"
    proc = run_render(edl, out, "--draft", "--no-loudnorm")
    assert proc.returncode == 0, proc.stderr

    rate = probe(out, "stream=r_frame_rate")
    assert rate == "30000/1001"


def test_edl_output_block_drives_the_render(edit_dir, landscape_clip):
    edl = write_edl(edit_dir, {
        "sources": {"A": str(landscape_clip)},
        "ranges": [{"source": "A", "start": 0.0, "end": 2.0}],
        "grade": "none",
        "output": {"width": 720, "height": 720, "fps": 25},
    })
    out = edit_dir / "final.mp4"

    proc = run_render(edl, out, "--no-loudnorm")
    assert proc.returncode == 0, proc.stderr

    w, h = (int(x) for x in probe(out, "stream=width,height").split())
    assert (w, h) == (720, 720), "explicit square delivery was not honored"
    num, _, den = probe(out, "stream=r_frame_rate").partition("/")
    assert float(num) / float(den or 1) == pytest.approx(25.0, abs=0.1)


def test_preview_skips_the_loudnorm_measurement_pass(edit_dir, landscape_clip):
    """A QC preview should not pay for the two-pass measurement."""
    edl = write_edl(edit_dir, {
        "sources": {"A": str(landscape_clip)},
        "ranges": [{"source": "A", "start": 0.0, "end": 1.5}],
        "grade": "none",
    })
    out = edit_dir / "preview.mp4"

    proc = run_render(edl, out, "--preview")
    assert proc.returncode == 0, proc.stderr
    assert "loudnorm pass 1" not in proc.stdout, proc.stdout
    assert "1-pass preview" in proc.stdout


def test_final_render_uses_the_two_pass_measurement(edit_dir, landscape_clip):
    edl = write_edl(edit_dir, {
        "sources": {"A": str(landscape_clip)},
        "ranges": [{"source": "A", "start": 0.0, "end": 1.5}],
        "grade": "none",
    })
    out = edit_dir / "final.mp4"

    proc = run_render(edl, out)
    assert proc.returncode == 0, proc.stderr
    assert "loudnorm pass 1" in proc.stdout
    assert "loudnorm pass 2" in proc.stdout


def _decoded_audio_seconds(path) -> float:
    """Length of the audio as a player actually decodes it, not as the
    container advertises. The two disagree exactly when this bug is present."""
    import tempfile
    import wave

    with tempfile.TemporaryDirectory() as td:
        wav = f"{td}/a.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(path),
             "-vn", "-ac", "1", "-ar", "48000", "-c:a", "pcm_s16le", wav],
            check=True, capture_output=True,
        )
        with wave.open(wav, "rb") as w:
            return w.getnframes() / 48000.0


def _decoded_video_seconds(path, fps: float) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=nb_read_frames", "-of", "default=nk=1:nw=1", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return int(out) / fps


@pytest.mark.parametrize("n_segments", [1, 4, 8])
def test_audio_does_not_drift_from_video_across_cuts(edit_dir, landscape_clip, n_segments):
    """Encoding each segment to AAC and stream-copying the concat leaves every
    segment's encoder priming in the stream, so the audio runs ~26.67ms long
    per segment and the error accumulates — 8 cuts put it past 200ms, which is
    visible lip-sync failure. The drift must not scale with the cut count."""
    seg = 0.5
    edl = write_edl(edit_dir, {
        "sources": {"A": str(landscape_clip)},
        "ranges": [{"source": "A", "start": i * seg, "end": (i + 1) * seg}
                   for i in range(n_segments)],
        "grade": "none",
        "output": {"fps": 30},
    })
    out = edit_dir / "final.mp4"

    proc = run_render(edl, out, "--draft", "--no-loudnorm")
    assert proc.returncode == 0, proc.stderr

    a = _decoded_audio_seconds(out)
    v = _decoded_video_seconds(out, 30.0)
    drift_ms = abs(a - v) * 1000

    assert drift_ms < 40, (
        f"{n_segments} segment(s): audio is {drift_ms:.1f}ms off the video. "
        "This scales with cut count when segment audio is AAC."
    )


def test_misaligned_hard_cuts_remain_true_cfr_after_stream_copy(
    edit_dir, tmp_path
):
    """Three 1.2s cuts used to become r=120 and avg≈23.6 after concat."""
    from conftest import make_clip

    source_24fps = make_clip(
        tmp_path / "source-24fps.mp4", width=320, height=180,
        duration=6.0, fps=24,
    )
    edl = write_edl(edit_dir, {
        "sources": {"A": str(source_24fps)},
        "ranges": [
            {"source": "A", "start": 0.25, "end": 1.45},
            {"source": "A", "start": 2.20, "end": 3.40},
            {"source": "A", "start": 4.30, "end": 5.50},
        ],
        "grade": "none",
        "output": {"fps": 24},
    })
    out = edit_dir / "misaligned-hard-cuts.mp4"

    proc = run_render(edl, out, "--draft", "--no-loudnorm")
    assert proc.returncode == 0, proc.stderr
    probed = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-count_frames", "-show_entries",
            "stream=r_frame_rate,avg_frame_rate,nb_read_frames,duration",
            "-of", "json", str(out),
        ],
        capture_output=True, text=True, check=True,
    )
    stream = json.loads(probed.stdout)["streams"][0]
    assert stream["r_frame_rate"] == "24/1"
    assert stream["avg_frame_rate"] == "24/1"
    assert int(stream["nb_read_frames"]) == 87
    assert float(stream["duration"]) == pytest.approx(3.625, abs=0.001)

    frames = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_frames", "-show_entries", "frame=best_effort_timestamp_time",
            "-of", "csv=p=0", str(out),
        ],
        capture_output=True, text=True, check=True,
    ).stdout.splitlines()
    timestamps = [float(line.split(",", 1)[0]) for line in frames if line.strip()]
    assert timestamps
    assert all(
        (right - left) == pytest.approx(1 / 24, abs=0.000002)
        for left, right in zip(timestamps, timestamps[1:], strict=False)
    )
    assert abs(_decoded_audio_seconds(out) - _decoded_video_seconds(out, 24)) < 0.060
    import verify

    report = verify.verify(edl, out, check_subtitles=False)
    assert not any(
        finding.severity == "fail" and finding.check == "audio_pop"
        for finding in report.findings
    ), [(finding.check, finding.message) for finding in report.findings]


def test_mixed_duration_silent_insert_keeps_cfr_and_av_alignment(
    edit_dir, landscape_clip, silent_clip
):
    """1.1/1.2/1.3s mixed-source cuts exposed a gap after a short last frame."""
    edl = write_edl(edit_dir, {
        "sources": {"A": str(landscape_clip), "B": str(silent_clip)},
        "ranges": [
            {"source": "A", "start": 0.2, "end": 1.3},
            {"source": "B", "start": 0.4, "end": 1.6},
            {"source": "A", "start": 2.3, "end": 3.6},
        ],
        "grade": "none",
        "output": {"fps": 24},
    })
    out = edit_dir / "mixed-duration-silent-insert.mp4"

    proc = run_render(edl, out, "--draft", "--no-loudnorm")
    assert proc.returncode == 0, proc.stderr
    values = probe(out, "stream=r_frame_rate,avg_frame_rate").splitlines()
    assert values == ["24/1", "24/1"]
    assert _decoded_video_seconds(out, 24) == pytest.approx(86 / 24, abs=0.001)
    assert abs(_decoded_audio_seconds(out) - _decoded_video_seconds(out, 24)) < 0.040


def test_silent_audio_does_not_crash_the_loudnorm_pass(edit_dir, silent_clip):
    """A fully silent edit measures as -inf LUFS with an inf target offset.
    Feeding that into loudnorm pass 2 aborts ffmpeg with exit 222, so the
    render dies at the very last step — after all the expensive work."""
    edl = write_edl(edit_dir, {
        "sources": {"S": str(silent_clip)},
        "ranges": [{"source": "S", "start": 0.0, "end": 2.0}],
        "grade": "none",
    })
    out = edit_dir / "final.mp4"

    proc = run_render(edl, out)  # loudnorm ON — this is the crash path
    assert proc.returncode == 0, proc.stderr
    assert out.exists() and probe_duration(out) == pytest.approx(2.0, abs=0.25)
    assert has_audio_stream(out)


def test_silent_track_with_content_free_audio_also_survives(edit_dir, landscape_clip, tmp_path):
    """Same failure, different cause: a real AAC track carrying digital
    silence. Common in rendered demos and screen captures."""
    muted = tmp_path / "muted.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
         "-i", str(landscape_clip), "-af", "volume=0",
         "-c:v", "copy", "-c:a", "aac", str(muted)],
        check=True, capture_output=True,
    )
    edl = write_edl(edit_dir, {
        "sources": {"M": str(muted)},
        "ranges": [{"source": "M", "start": 0.0, "end": 2.0}],
        "grade": "none",
    })
    out = edit_dir / "final.mp4"

    proc = run_render(edl, out)
    assert proc.returncode == 0, proc.stderr
    assert out.exists()


def test_audio_is_silent_distinguishes_content_from_silence(
    landscape_clip, silent_clip, tmp_path
):
    import render

    assert render.audio_is_silent(silent_clip) is True, "no audio track = nothing to normalize"
    assert render.audio_is_silent(landscape_clip) is False, "a 440Hz sine is not silence"

    muted = tmp_path / "muted.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
         "-i", str(landscape_clip), "-af", "volume=0",
         "-c:v", "copy", "-c:a", "aac", str(muted)],
        check=True, capture_output=True,
    )
    assert render.audio_is_silent(muted) is True, (
        "an AAC track carrying digital silence must be treated as silent"
    )


def test_measure_loudness_rejects_non_finite_values(monkeypatch, tmp_path):
    import render

    silent_report = (
        'x\n{ "input_i" : "-inf", "input_tp" : "-inf", "input_lra" : "0.00", '
        '"input_thresh" : "-70.00", "target_offset" : "inf" }'
    )
    monkeypatch.setattr(
        render.subprocess, "run",
        lambda *a, **kw: SimpleNamespace(returncode=0, stdout="", stderr=silent_report),
    )
    assert render.measure_loudness(tmp_path / "any.mp4") is None, (
        "a -inf measurement must be reported as a failed measurement, not "
        "passed through to the filter string"
    )


def test_measure_loudness_accepts_a_normal_report(monkeypatch, tmp_path):
    import render

    report = (
        'x\n{ "input_i" : "-22.52", "input_tp" : "-17.85", "input_lra" : "0.40", '
        '"input_thresh" : "-32.60", "target_offset" : "0.05" }'
    )
    monkeypatch.setattr(
        render.subprocess, "run",
        lambda *a, **kw: SimpleNamespace(returncode=0, stdout="", stderr=report),
    )
    got = render.measure_loudness(tmp_path / "any.mp4")
    assert got is not None and got["input_i"] == "-22.52"


def test_missing_edl_fails_loudly(edit_dir):
    out = edit_dir / "final.mp4"
    proc = run_render(edit_dir / "nope.json", out)
    assert proc.returncode != 0
    assert "not found" in (proc.stdout + proc.stderr).lower()


def test_intermediate_prenorm_file_is_cleaned_up(edit_dir, landscape_clip):
    edl = write_edl(edit_dir, {
        "sources": {"A": str(landscape_clip)},
        "ranges": [{"source": "A", "start": 0.0, "end": 2.0}],
        "grade": "none",
    })
    out = edit_dir / "final.mp4"

    proc = run_render(edl, out, "--draft")
    assert proc.returncode == 0, proc.stderr
    assert not out.with_suffix(".prenorm.mp4").exists(), "temp file left behind"


@pytest.mark.parametrize(("speed", "expected"), [(0.5, 4.0), (2.0, 1.0)])
def test_range_speed_changes_the_real_output_duration(
    edit_dir, landscape_clip, speed, expected
):
    edl = write_edl(edit_dir, {
        "sources": {"A": str(landscape_clip)},
        "ranges": [{"source": "A", "start": 0.0, "end": 2.0, "speed": speed}],
        "grade": "none",
    })
    out = edit_dir / f"speed-{speed}.mp4"

    proc = run_render(edl, out, "--draft", "--no-loudnorm")
    assert proc.returncode == 0, proc.stderr
    assert probe_duration(out) == pytest.approx(expected, abs=0.25)


def test_external_audio_track_renders_with_the_base(edit_dir, landscape_clip, landscape_clip_b):
    edl = write_edl(edit_dir, {
        "sources": {"A": str(landscape_clip)},
        "ranges": [{"source": "A", "start": 0.0, "end": 3.0}],
        "grade": "none",
        "audio_tracks": [{
            "file": str(landscape_clip_b),
            "start_in_output": 0.5,
            "source_start": 1.0,
            "duration": 1.5,
            "gain_db": -12,
        }],
    })
    out = edit_dir / "mixed-audio.mp4"

    proc = run_render(edl, out, "--draft", "--no-loudnorm")
    assert proc.returncode == 0, proc.stderr
    assert has_audio_stream(out)
    assert probe_duration(out) == pytest.approx(3.0, abs=0.25)


def test_crossfade_renders_video_audio_and_overlap_duration(
    edit_dir, landscape_clip, landscape_clip_b
):
    edl = write_edl(edit_dir, {
        "sources": {"A": str(landscape_clip), "B": str(landscape_clip_b)},
        "ranges": [
            {
                "source": "A", "start": 0.0, "end": 2.0,
                "transition": {"type": "crossfade", "duration": 0.25},
            },
            {"source": "B", "start": 1.0, "end": 3.0},
        ],
        "grade": "none",
        "total_duration_s": 3.75,
    })
    out = edit_dir / "crossfade.mp4"

    proc = run_render(edl, out, "--draft", "--no-loudnorm")
    assert proc.returncode == 0, proc.stderr
    assert "transition composite" in proc.stdout
    assert has_audio_stream(out)
    assert probe_duration(out) == pytest.approx(3.75, abs=0.25)
    import verify

    report = verify.verify(edl, out)
    assert not any(
        finding.severity == "fail" and finding.check in {"duration", "av_sync"}
        for finding in report.findings
    )


def test_failed_ffmpeg_composite_preserves_previous_output(edit_dir, landscape_clip):
    broken_overlay = edit_dir / "broken-overlay.mp4"
    broken_overlay.write_bytes(b"not media")
    edl = write_edl(edit_dir, {
        "sources": {"A": str(landscape_clip)},
        "ranges": [{"source": "A", "start": 0.0, "end": 1.0}],
        "grade": "none",
        "overlays": [{
            "file": str(broken_overlay), "start_in_output": 0.0, "duration": 0.5,
        }],
    })
    out = edit_dir / "final.mp4"
    out.write_bytes(b"last-good")

    proc = run_render(edl, out, "--draft", "--no-loudnorm")
    assert proc.returncode != 0
    assert out.read_bytes() == b"last-good"
    assert not list(edit_dir.glob(".video-use-render-*"))
