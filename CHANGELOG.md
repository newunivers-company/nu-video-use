# Changelog

This project follows Semantic Versioning. Dates use ISO 8601.

## 0.3.0 — 2026-08-12

- Verify every historical NAS snapshot, reject collection escapes and forged
  latest pointers, link new snapshot history, and allow release evidence to pin
  an exact historical experiment tree.
- Add commit/artifact/evidence-bound `release-finalize` attestations, normalized
  sdist install checks, and ratcheted coverage floors for critical modules.
- Enforce three unique, identical-set, 18-clip runs in the ASR release stability
  profile instead of relying on operator convention.
- Add strategy/EDL hash approvals, explicit editorial preview review, final-mode
  state transitions, three-attempt verification limits, and atomic project
  memory records.
- Make hosted ASR policy fail closed by default and represent unavailable render
  measurements as `inconclusive`, which blocks final verification.

- Add release-grade ASR profiles with verified-reference, P95, complete
  language/condition-stratum, per-stratum editability, and three-run stability
  gates; score hallucinated repetition as excess over the best verified
  reference rather than penalizing natural repeated phrases.
- Enforce dataset egress policy in direct transcription commands, add
  route-specific doctor readiness that fails when required CUDA or hosted
  credentials are unavailable, and add immutable release-evidence manifests.
- Raise branch-coverage floors from 51% to 57% for fast checks and 65% across
  the complete FFmpeg suite, add archive interruption fault injection, and make
  wheel/sdist artifacts byte-reproducible with a commit-bound release manifest.
- Recover and revalidate the interrupted 90-clip final experiment, run two new
  Hosted+Qwen stability measurements, preserve the partial staging as a
  forensic snapshot, and return the full NAS audit to zero issues.

- Add deterministic ASR condition-dataset generation, independently validated
  corpus references, worst-clip/per-language CER gates, and a measured
  `quality` route combining Hosted Scribe JA/ZH/KO text with Qwen alignment while
  retaining WhisperX for other languages.
- Expand the ASR quality corpus to 90 human-speech clips with real CC-BY
  environmental audio, public-domain music, real waveform overlap, exact
  transformation receipts, overlap-order references, and source-grounded
  parenthetical Latin-gloss alternatives.
- Add per-condition CER gates and a three-run stability gate covering lexical
  repeatability, cut-topology stability, CER drift, provider latency, retries,
  submitted duration, and billing availability.
- Make Hosted quality batches resilient to 429/5xx responses with staggered
  exponential backoff and per-source provider checkpoints, exclude audio-event
  labels from lexical alignment, and repair zero-width Qwen final tokens from a
  bounded audio-tail or predecessor slice.

- Add required NAS retention for experiment evidence through immutable,
  content-addressed snapshots, per-file SHA-256 verification, deduplication,
  mount validation, and local/NAS archive receipts.
- Add an experiment lifecycle wrapper that archives passing and failing runs,
  a verified local pending queue with retry, NAS archive audits, and
  hash-verified non-overwriting restores.
- Add a reproducible local `video-use release-check` command and restore
  server-side Python 3.10/3.13, Ruff, coverage, FFmpeg E2E, and clean-wheel CI.
- Add recursive media inventory for nested camera folders and `edit/downloads`,
  including common professional video and audio formats, while excluding
  generated edit outputs.
- Make `sources.json` a mergeable, relative-path project inventory with ffprobe
  metadata, stable IDs across batches, move-safe lookup, legacy path rebasing,
  and EDL fingerprint checks.
- Preserve distinct online source sections in provenance manifests and merge
  downloaded assets into the canonical source inventory.
- Fail EDL validation and subtitle generation when a used transcript is
  missing unless the EDL explicitly declares `allow_untranscribed: true`.
- Audit transcripts against source IDs and fingerprints before packing, exclude
  orphan transcripts, label speech-span duration accurately, and write the
  packed view atomically.
- Add `video-use project run` for stateful prepare/render/verify gates,
  `video-use inventory`, `video-use rebase`, enhanced `doctor --deep`, optional
  dataset-policy enforcement, and thresholded Korean ASR regression checks.
- Route language-unspecified local ASR per source, using WhisperX for language
  detection and rerouting unspaced CJK transcripts through Qwen3 before any
  reusable cache entry is published.
- Restore required server-side unit, FFmpeg E2E, and clean-wheel release gates
  while retaining the reproducible local `video-use release-check` command.
- Publish final renders atomically under per-project locks, preserve the prior
  artifact after failed FFmpeg or verification stages, and cache unchanged
  segment extracts by source fingerprint and render settings.
- Resume unchanged inventory, transcription, and pack stages automatically
  from signed `project-run.json` stage inputs.
- Add the packaged EDL v1 schema and range speed, crop, gain, mute, cut/crossfade
  transitions, and independently placed audio-track rendering with preflight
  and real-FFmpeg regression coverage.
- Pin local ASR package environments and Hugging Face model/aligner revisions;
  require media hashes and provenance for strict human-ground-truth ASR gates.
- Add Ruff and a 51% branch-coverage floor to both local and CI release gates.
- Validate every local word timestamp before cache publication. Repair Qwen
  aligner's quantized zero-width tokens by borrowing at most 40 ms from the
  following token, record the repair count, and fail closed when repair is not
  possible; this path was verified with live WhisperX and Qwen3 inference.
- Canonicalize provider language codes, make CER case-insensitive, retain local
  model and aligner revisions plus Qwen duration/RTF telemetry, and record
  Hosted Scribe request/trace identifiers when returned, latency, submitted
  audio, and explicit billing-availability metadata without storing credentials.
- Extend the strict human ASR regression contract with real-human speech,
  language, noise, music, multi-speaker, and long-pause coverage gates.
- Preserve true CFR cadence through lossless hard-cut concat by replacing
  millisecond-timestamp Matroska/PCM intermediates with frame-exact MOV/PCM,
  aligning each segment's cloned final frame and faded PCM tail to the same
  nearest-frame duration, and verifying displayed timestamps instead of dividing
  by `r_frame_rate`.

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
