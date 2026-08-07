"""Auto-grade must stay inside its clamps and never apply a creative look.

The whole promise of auto mode is "clean, not graded". A regression that lets
it drift into hue shifts or heavy contrast would quietly restyle every video
the skill produces, and nobody would notice until a client did.
"""

from __future__ import annotations

import re

import pytest

import grade
from conftest import make_clip


# -------- Presets ------------------------------------------------------------


def test_every_preset_is_a_valid_looking_filter_or_empty():
    for name, value in grade.PRESETS.items():
        if name == "none":
            assert value == ""
        else:
            assert value, f"preset {name} is unexpectedly empty"
            assert "=" in value


def test_unknown_preset_raises():
    with pytest.raises(KeyError):
        grade.get_preset("does_not_exist")


def test_none_preset_is_empty_string():
    assert grade.get_preset("none") == ""


def test_subtle_is_the_conservative_floor():
    """`subtle` is what auto falls back to; it must stay imperceptible."""
    assert grade.get_preset("subtle") == "eq=contrast=1.03:saturation=0.98"


# -------- Auto grade ---------------------------------------------------------


def _eq_params(filter_string: str) -> dict[str, float]:
    """Pull the eq=k=v:k=v parameters out of an auto-grade filter."""
    if not filter_string:
        return {}
    assert filter_string.startswith("eq="), filter_string
    body = filter_string[len("eq="):]
    return {k: float(v) for k, v in (p.split("=") for p in body.split(":"))}


@pytest.mark.parametrize("brightness", ["0.05", "0.5", "0.95"])
def test_auto_grade_stays_within_clamps(tmp_path, brightness):
    """Feed deliberately dark / mid / blown clips; every axis must stay bounded."""
    clip = tmp_path / f"c_{brightness}.mp4"
    grade.subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
         "-f", "lavfi", "-i", f"color=c=gray:size=320x180:rate=10:duration=2",
         "-vf", f"eq=brightness={float(brightness) - 0.5:.2f}",
         "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(clip)],
        check=True, capture_output=True,
    )

    filter_string, stats = grade.auto_grade_for_clip(clip)
    params = _eq_params(filter_string)

    assert set(params) <= {"contrast", "gamma", "saturation"}, (
        f"auto grade emitted an unexpected axis: {params}"
    )
    assert params.get("contrast", 1.0) <= 1.08 + 1e-9
    assert params.get("contrast", 1.0) >= 0.94 - 1e-9
    assert params.get("gamma", 1.0) <= 1.10 + 1e-9
    assert params.get("gamma", 1.0) >= 0.94 - 1e-9
    assert params.get("saturation", 1.0) <= 1.06 + 1e-9
    assert params.get("saturation", 1.0) >= 0.94 - 1e-9
    assert 0.0 <= stats["y_mean"] <= 1.0


def test_auto_grade_never_applies_a_creative_look(landscape_clip):
    """No hue shift, no film curve — those are opt-in presets, not automatic."""
    filter_string, _ = grade.auto_grade_for_clip(landscape_clip, start=0.0, duration=2.0)
    for banned in ("colorbalance", "curves", "colorchannelmixer", "lut3d", "hue"):
        assert banned not in filter_string, (
            f"auto grade must not apply {banned}: {filter_string}"
        )


def test_auto_grade_lifts_a_dark_clip(tmp_path):
    """The one thing auto mode exists for: a too-dark take gets gamma lifted."""
    dark = tmp_path / "dark.mp4"
    grade.subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
         "-f", "lavfi", "-i", "color=c=#202020:size=320x180:rate=10:duration=2",
         "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(dark)],
        check=True, capture_output=True,
    )

    filter_string, stats = grade.auto_grade_for_clip(dark)
    assert stats["y_mean"] < 0.42, "fixture is not actually dark"
    params = _eq_params(filter_string)
    assert params.get("gamma", 1.0) > 1.0, (
        f"underexposed clip should get a gamma lift, got {filter_string}"
    )


def test_auto_grade_survives_an_unreadable_clip(tmp_path):
    """Analysis failure must degrade to neutral defaults, not crash a render."""
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")

    filter_string, stats = grade.auto_grade_for_clip(broken)
    assert isinstance(filter_string, str)
    assert stats["y_mean"] == pytest.approx(0.5)


def test_bit_depth_normalization_is_applied(tmp_path):
    """signalstats reports in native bit depth. A 10-bit source must not be
    read as pitch black just because the values run 0-1023 instead of 0-255."""
    ten_bit = tmp_path / "ten.mp4"
    grade.subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
         "-f", "lavfi", "-i", "color=c=gray:size=320x180:rate=10:duration=2",
         "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p10le",
         str(ten_bit)],
        check=True, capture_output=True,
    )

    _, stats = grade.auto_grade_for_clip(ten_bit)
    assert 0.3 < stats["y_mean"] < 0.75, (
        f"mid-gray 10-bit source read as y_mean={stats['y_mean']:.3f} — "
        "bit-depth normalization is broken"
    )
