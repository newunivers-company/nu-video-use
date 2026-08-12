"""Shared EDL timing semantics used by validation, rendering, and QC."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any


def range_speed(item: dict[str, Any]) -> float:
    value = item.get("speed", 1.0)
    try:
        return float(value)
    except (TypeError, ValueError):
        return 1.0


def range_source_duration(item: dict[str, Any]) -> float:
    return float(item["end"]) - float(item["start"])


def range_output_duration(item: dict[str, Any]) -> float:
    return range_source_duration(item) / range_speed(item)


def frame_quantized_duration(
    duration: float,
    fps: str | int | float | Fraction,
) -> float:
    """Return the duration the CFR segment renderer can actually produce.

    Segment extraction rounds the requested output duration to the nearest
    frame (half up), with a one-frame minimum.  Every output-timeline consumer
    must use the same value: otherwise verification, subtitles, transition
    offsets, and cut contact sheets inspect the planned floating-point edge
    instead of the rendered frame edge.
    """
    rate = fps if isinstance(fps, Fraction) else Fraction(str(fps))
    if rate <= 0:
        raise ValueError(f"invalid frame rate: {fps!r}")
    frames = max(1, math.floor(float(duration) * float(rate) + 0.5))
    return frames / float(rate)


def range_timeline_duration(
    item: dict[str, Any],
    fps: str | int | float | Fraction,
) -> float:
    """Return a range's rendered duration on a CFR output timeline."""
    return frame_quantized_duration(range_output_duration(item), fps)


def transition_duration_after(item: dict[str, Any]) -> float:
    """Return overlap removed after this range for a validated transition."""
    transition = item.get("transition")
    if not isinstance(transition, dict) or transition.get("type") != "crossfade":
        return 0.0
    try:
        return float(transition["duration"])
    except (KeyError, TypeError, ValueError):
        return 0.0


def timeline_duration(ranges: list[dict[str, Any]]) -> float:
    return sum(
        range_output_duration(item) - transition_duration_after(item)
        for item in ranges
    )
