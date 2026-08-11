# Changelog

This project follows Semantic Versioning. Dates use ISO 8601.

## 0.2.0 — 2026-08-11

- Add EDL preflight validation for source ranges, word-boundary cuts, cut
  padding, relative paths, overlay timing, and output location.
- Preserve rational frame rates such as 30000/1001 through rendering.
- Add source-aware transcript cache metadata, atomic JSON writes, collision-safe
  source IDs, and a generated `sources.json` manifest.
- Allow cached local transcripts to receive diarization and audio-event passes
  without repeating ASR.
- Standardize delivery audio at 48 kHz stereo and expand render verification to
  height, SAR, pixel format, codec, and audio stream properties.
- Add the `video-use` CLI, `doctor` diagnostics, and GitHub Actions coverage.

## 0.1.0

- Original Browser Use conversation-driven editing skill and ffmpeg helpers.
