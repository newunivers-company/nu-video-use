#!/usr/bin/env python3
"""Compatibility entry point for `video-use restore-experiment`."""

from __future__ import annotations

import sys

try:
    from .experiment import main
except ImportError:
    from experiment import main


if __name__ == "__main__":
    raise SystemExit(main(["restore", *sys.argv[1:]]))
