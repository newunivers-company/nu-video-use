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
- Add `video-use ingest`, a bounded `yt-dlp` wrapper with private-network URL
  blocking, section-aware duplicate handling, and atomic provenance manifests.
- Validate hosted and local Korean ASR routes against a real CC-licensed,
  two-speaker interview segment; record the decision in the pilot report.
- Support wheel-safe credential lookup through `VIDEO_USE_ENV_FILE` and
  `~/.config/video-use/.env`, shared by `doctor` and Scribe transcription.

## 0.1.0

- Original Browser Use conversation-driven editing skill and ffmpeg helpers.
