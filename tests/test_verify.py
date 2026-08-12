"""검증기가 실제로 결함을 잡는지 — 음성 테스트.

PASS 만 내는 검증기는 없느니만 못하다. 이 파일은 이 저장소에서 실제로 발생했던
결함들을 의도적으로 재현해, 각 점검이 그것을 잡아내는지 확인한다.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import verify
from conftest import write_edl

pytestmark = pytest.mark.e2e

REPO = Path(__file__).resolve().parent.parent
RENDER = REPO / "helpers" / "render.py"


def test_boundaries_follow_rendered_frame_quantization():
    edl = {
        "ranges": [
            {"source": "A", "start": 0.0, "end": 1.2},
            {"source": "A", "start": 2.0, "end": 3.2},
            {"source": "A", "start": 4.0, "end": 5.2},
        ]
    }

    boundaries, total = verify.boundaries_of(edl, 24)

    assert boundaries == pytest.approx([29 / 24, 58 / 24])
    assert total == pytest.approx(87 / 24)


def _render(edit_dir: Path, clip: Path, ranges: list[tuple[float, float]],
            extra: list[str] | None = None) -> tuple[Path, Path]:
    edl = write_edl(edit_dir, {
        "sources": {"A": str(clip)},
        "ranges": [{"source": "A", "start": a, "end": b} for a, b in ranges],
        "grade": "none",
        "output": {"fps": 30},
    })
    out = edit_dir / "out.mp4"
    import sys
    proc = subprocess.run(
        [sys.executable, str(RENDER), str(edl), "-o", str(out),
         "--draft", "--no-loudnorm", *(extra or [])],
        capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-1500:]
    return edl, out


@pytest.fixture
def good_render(edit_dir, landscape_clip):
    return _render(edit_dir, landscape_clip, [(0.0, 1.5), (2.0, 3.5), (4.0, 5.5)])


# -------- 정상 케이스는 통과해야 한다 ----------------------------------------


def test_clean_render_passes(good_render):
    edl, out = good_render
    rep = verify.verify(edl, out)
    fails = [f for f in rep.findings if f.severity == "fail"]
    assert not fails, f"정상 렌더에 오탐: {[(f.check, f.message) for f in fails]}"


# -------- 각 결함을 실제로 잡는가 --------------------------------------------


def test_detects_truncated_output(good_render, tmp_path):
    """세그먼트가 누락되면 길이가 EDL 기대값과 어긋난다."""
    edl, out = good_render
    short = tmp_path / "short.mp4"
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(out), "-t", "2.0", "-c", "copy", str(short)],
                   check=True, capture_output=True)

    rep = verify.verify(edl, short)
    assert any(f.check == "duration" and f.severity == "fail" for f in rep.findings), \
        f"길이 결함을 놓쳤습니다: {rep.measures}"


def test_detects_black_tail(edit_dir, landscape_clip, tmp_path):
    """소스 말미의 페이드아웃을 그대로 물려받아 검은 화면으로 끝나는 편집.
    실제로 이 저장소의 첫 한국어 편집에서 발생했다."""
    black = tmp_path / "black.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
         "-f", "lavfi", "-i", "color=c=black:size=320x180:rate=30:duration=3",
         "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
         "-t", "3", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
         "-c:a", "aac", str(black)], check=True, capture_output=True)

    edl = write_edl(edit_dir, {
        "sources": {"A": str(landscape_clip), "B": str(black)},
        "ranges": [{"source": "A", "start": 0.0, "end": 1.5},
                   {"source": "B", "start": 0.5, "end": 2.0}],
        "grade": "none", "output": {"fps": 30},
    })
    out = edit_dir / "out.mp4"
    import sys
    proc = subprocess.run(
        [sys.executable, str(RENDER), str(edl), "-o", str(out),
         "--draft", "--no-loudnorm"], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-1000:]

    rep = verify.verify(edl, out)
    assert any(f.check == "black_frame" for f in rep.findings), \
        f"검은 프레임을 놓쳤습니다: {rep.measures}"


def test_detects_av_drift(good_render, tmp_path):
    """오디오만 길게 만들어 립싱크 붕괴를 재현한다. 실제 버그는 세그먼트
    중간본을 AAC 로 두었을 때 컷마다 26.67ms 씩 누적됐다."""
    edl, out = good_render
    drifted = tmp_path / "drift.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(out),
         "-af", "adelay=300|300", "-c:v", "copy", "-c:a", "aac", str(drifted)],
        check=True, capture_output=True)

    rep = verify.verify(edl, drifted)
    assert any(f.check == "av_sync" for f in rep.findings), \
        f"A/V 드리프트를 놓쳤습니다: drift={rep.measures.get('av_drift_ms')}ms"


def test_detects_missing_audio_fades(edit_dir, landscape_clip, tmp_path):
    """페이드 없이 이어붙이면 경계에 팝이 남는다 (Hard Rule 3)."""
    segs = []
    for i, (a, b) in enumerate([(0.0, 1.5), (2.0, 3.5)]):
        p = tmp_path / f"seg{i}.mkv"
        subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
             "-ss", str(a), "-i", str(landscape_clip), "-t", str(b - a),
             "-vf", "scale=640:360,setsar=1",
             "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
             "-r", "30", "-c:a", "pcm_s16le", "-ar", "48000", str(p)],
            check=True, capture_output=True)   # 페이드 없음 — 의도적
        segs.append(p)

    lst = tmp_path / "l.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in segs))
    out = edit_dir / "nofade.mp4"
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-c:v", "copy", "-c:a", "aac", "-ar", "48000", str(out)],
                   check=True, capture_output=True)

    edl = write_edl(edit_dir, {
        "sources": {"A": str(landscape_clip)},
        "ranges": [{"source": "A", "start": 0.0, "end": 1.5},
                   {"source": "A", "start": 2.0, "end": 3.5}],
        "grade": "none", "output": {"fps": 30},
    })
    rep = verify.verify(edl, out)
    assert any(f.check == "audio_pop" for f in rep.findings), \
        f"페이드 누락을 놓쳤습니다: ratio={rep.measures.get('worst_boundary_ratio')}"


def test_detects_range_past_end_of_source(edit_dir, landscape_clip):
    """소스 끝을 넘겨 요청하면 ffmpeg 는 조용히 짧은 세그먼트를 낸다. 그러면 그
    뒤 모든 컷 경계가 앞으로 밀린다. 실제로 이 검증기가 처음 잡았을 때는
    '페이드가 없다' 는 증상으로 나타났고, 원인은 여기였다."""
    dur = float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nk=1:nw=1", str(landscape_clip)],
        capture_output=True, text=True, check=True).stdout.strip())

    edl = write_edl(edit_dir, {
        "sources": {"A": str(landscape_clip)},
        "ranges": [{"source": "A", "start": 0.0, "end": 1.0},
                   {"source": "A", "start": dur - 0.5, "end": dur + 1.5}],
        "grade": "none", "output": {"fps": 30},
    })
    out = edit_dir / "out.mp4"
    import sys
    proc = subprocess.run(
        [sys.executable, str(RENDER), str(edl), "-o", str(out),
         "--draft", "--no-loudnorm"], capture_output=True, text=True)
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert "range_overruns_source" in proc.stdout
    assert not out.exists(), "invalid EDL must fail before ffmpeg writes an output"


def test_range_exactly_at_source_end_is_fine(edit_dir, landscape_clip):
    """경계값에서 오탐이 나면 안 된다."""
    dur = float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nk=1:nw=1", str(landscape_clip)],
        capture_output=True, text=True, check=True).stdout.strip())
    edl, out = _render(edit_dir, landscape_clip, [(0.0, 1.0), (dur - 1.0, dur - 0.01)])
    rep = verify.verify(edl, out)
    assert not any(f.check == "range_overruns_source" for f in rep.findings)


def test_detects_output_spec_violation(edit_dir, landscape_clip):
    """EDL 이 요구한 해상도·fps 와 결과가 다르면 잡아야 한다."""
    edl, out = _render(edit_dir, landscape_clip, [(0.0, 1.5)])
    data = json.loads(edl.read_text(encoding="utf-8"))
    data["output"] = {"width": 720, "height": 720, "fps": 25}
    edl.write_text(json.dumps(data), encoding="utf-8")

    rep = verify.verify(edl, out)
    assert any(f.check == "output_spec" for f in rep.findings)


def test_detects_height_only_violation(edit_dir, landscape_clip):
    edl, out = _render(edit_dir, landscape_clip, [(0.0, 1.5)])
    data = json.loads(edl.read_text(encoding="utf-8"))
    data["output"] = {"width": 1280, "height": 800, "fps": 30}
    edl.write_text(json.dumps(data), encoding="utf-8")

    rep = verify.verify(edl, out)
    assert any(
        f.check == "output_spec" and "높이" in f.message for f in rep.findings
    )


# -------- 리포트 형태 ---------------------------------------------------------


def test_edl_can_accept_a_known_finding(edit_dir, landscape_clip, tmp_path):
    """모든 지적이 결함은 아니다. 소스가 페이드아웃 위에 내레이션을 얹어 끝나면
    검은 프레임은 물려받은 의도다. 점검을 지우는 대신 EDL 에 기록하게 한다."""
    black = tmp_path / "black.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
         "-f", "lavfi", "-i", "color=c=black:size=320x180:rate=30:duration=3",
         "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
         "-t", "3", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
         "-c:a", "aac", str(black)], check=True, capture_output=True)

    body = {
        "sources": {"A": str(landscape_clip), "B": str(black)},
        "ranges": [{"source": "A", "start": 0.0, "end": 1.5},
                   {"source": "B", "start": 0.5, "end": 2.0}],
        "grade": "none", "output": {"fps": 30},
    }
    edl = write_edl(edit_dir, body)
    out = edit_dir / "out.mp4"
    import sys
    subprocess.run([sys.executable, str(RENDER), str(edl), "-o", str(out),
                    "--draft", "--no-loudnorm"], check=True, capture_output=True)

    rep = verify.verify(edl, out)
    assert any(f.check == "black_frame" and f.severity == "fail"
               for f in rep.findings), "인지 전에는 실패여야 한다"

    body["accept"] = ["black_frame"]
    edl.write_text(json.dumps(body), encoding="utf-8")
    rep2 = verify.verify(edl, out)

    assert not any(f.check == "black_frame" and f.severity == "fail"
                   for f in rep2.findings), "인지 후에는 실패가 아니어야 한다"
    assert any(f.check == "black_frame" and f.severity == "accepted"
               for f in rep2.findings), "인지해도 흔적은 남아야 한다"
    # 인지는 그 점검에만 적용된다 — 다른 결함까지 덮으면 안 된다.
    others_before = {f.check for f in rep.findings
                     if f.severity == "fail" and f.check != "black_frame"}
    others_after = {f.check for f in rep2.findings if f.severity == "fail"}
    assert others_before == others_after, "인지가 다른 점검까지 덮었습니다"


def test_report_exposes_measures(good_render):
    edl, out = good_render
    rep = verify.verify(edl, out)
    for key in ("n_segments", "n_cuts", "duration_s", "av_drift_ms", "size", "fps"):
        assert key in rep.measures, f"{key} 측정값 누락"


def test_failed_property_reflects_severity(good_render):
    edl, out = good_render
    rep = verify.verify(edl, out)
    assert rep.failed is False
    rep.warn("x", "경고만")
    assert rep.failed is False, "경고는 실패가 아니다"
    rep.fail("y", "실패")
    assert rep.failed is True
