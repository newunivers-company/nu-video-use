# Experiment results — 2026-08-12

This report records the measured result of the priority improvement run. All
listed experiment artifacts are retained below
`/mnt/newunivers-sdb/nu-video-use/experiments` as immutable, SHA-256-verified
snapshots.

## Dataset and reference contract

The benchmark contains five FLEURS-derived human recordings covering Japanese,
Mandarin Chinese, and Korean plus all required acoustic conditions: clean,
deterministic 12 dB-SNR white noise, deterministic 8 dB-SNR harmonic music,
0.8-second long pause, and two distinct speakers. FLEURS records each sentence
from native speakers and has additional workers validate the recording against
the prompted text. The reference is therefore recorded as
`validated_corpus_ground_truth`, not as project-adjudicated
`human_ground_truth`.

The strict executable contract verifies the dataset revision, published
validation protocol, license, speech origin, transformation receipt, condition
coverage, source URI, and exact media SHA-256. Model consensus does not satisfy
this gate.

## Three-run ASR comparison

| Candidate | Repeats | Mean CER | Worst observed clip | Gaps | Auto-qualified gaps | Wall time |
|---|---:|---:|---:|---:|---:|---:|
| Hosted Scribe | 3 | 1.4–1.7% | 3.0% | 4 | 0 | 3.5–4.1s |
| Forced WhisperX | 3 | 7.8% | Chinese noise 30.4% | 6 | 2 | 16.1–83.8s |
| Local hybrid: WhisperX text + Qwen alignment for CJK | 3 | 7.8% | Chinese noise 30.4% | 11 | 3 | 29.8–31.6s |
| Quality route: Scribe CJK text + Qwen alignment, WhisperX elsewhere | 3 | 1.7% | Korean music 3.03% | 11 | 3 | 28.9–38.7s |

The original aggregate-CER gate incorrectly allowed the 30.4% Chinese failure
because the other four clips lowered the mean. The gate now has independent
aggregate, worst-clip, and per-language limits (15%, 25%, and 20% in this run).
Forced WhisperX and the local hybrid consequently fail the corrected text gate.

Hosted Scribe was text-accurate but produced no individually safe automatic cut
gap. Qwen alignment recovered CJK gaps. Combining Hosted text with Qwen timing
preserved Hosted accuracy and the local hybrid's editability, so `--engine
quality` is the selected quality-first route. It is explicitly treated as paid
hosted egress by the data-policy gate.

The three quality-route repeats issued six paid CJK requests covering 62.46
submitted audio seconds. ElevenLabs returned latency and billing-basis evidence
but no request ID or exact monetary charge in the response, so those fields are
reported as unavailable rather than estimated.

## Full video E2E

The selected route was exercised again on five 360x640 source videos, followed
by packing, word-safe EDL validation, a five-range final render, subtitles,
verification, and rendered-output timeline generation.

- Output: 720x1280 H.264 + 48 kHz stereo AAC, 30 fps CFR
- Duration: 46.0s for a 45.9s expected EDL duration
- Video frames: 1,377; maximum cadence error: 0.001ms
- A/V drift: 9.3ms; black frames: 0
- Subtitle cues: 37; evenly sampled cues visibly present: 12/12
- Last sampled subtitle: cue 37 at 45.635s
- Final two-pass loudness: -14.33 LUFS, with no verification findings

The draft one-pass loudness result was -17.98 LUFS and generated a warning. The
final two-pass path corrected it to -14.33 LUFS, confirming that draft audio
must not be treated as delivery loudness evidence.

## Release and retention evidence

The final local release gate passed in 101.8 seconds:

- 291 unit/integration tests passed
- 62 real-FFmpeg E2E tests passed
- branch coverage 56.75% (required 51%)
- lock, compile, Ruff, working/staged diff checks passed
- sdist and wheel built; clean environment install/import and all public CLI
  probes passed

An initial E2E rerun under `/tmp` hit that tmpfs user's disk quota after 50
passes. Repeating all 62 tests with `TMPDIR` on `/dev/shm` passed, proving the
failure environmental rather than functional.

The final 136,055,859-byte E2E snapshot was restored to a separate directory,
all 51 files were rehashed, five EDL paths were rebased to portable relative
paths, and the restored delivery independently passed the same video and
caption checks. A full NAS audit then rehashed the latest payload of all 11
pre-audit experiments with zero pending archives or integrity issues. The audit
itself is retained as `nas-full-audit-after-priorities-20260812`.
