<p align="center">
  <img src="static/video-use-banner.png" alt="video-use" width="100%">
</p>

# NU video-use

**NU video-use** is the NewUnivers hardened fork of Browser Use's open-source
conversation-driven video editor. Drop footage in a folder, work with any
shell-capable agent, and get a validated `final.mp4` back.

It supports talking heads, montages, tutorials, travel, interviews, and
multilingual short-form material without a preset-driven UI. This fork adds
offline language-routed ASR, Korean/CJK handling, source-aware caches, EDL
preflight, machine render verification, and a regression-tested ffmpeg path.

The original project is [browser-use/video-use](https://github.com/browser-use/video-use).

## What it does

- **Cuts out filler words** (`umm`, `uh`, false starts) and dead space between takes
- **Auto color grades** every segment (warm cinematic, neutral punch, or any custom ffmpeg chain)
- **30ms audio fades** at every cut so you never hear a pop
- **Burns subtitles** in your style — 2-word UPPERCASE chunks by default, fully customizable
- **Generates animation overlays** via [HyperFrames](https://github.com/heygen-com/hyperframes), [Remotion](https://www.remotion.dev/), [Manim](https://www.manim.community/), or PIL — spawned in parallel sub-agents, one per animation
- **Self-evaluates the rendered output** at every cut boundary before showing you anything
- **Persists session memory** in `project.md` so next week's session picks up where you left off

## Setup prompt

Paste into Claude Code, Codex, Hermes, Openclaw, or any agent with shell access:

```text
Set up https://github.com/newunivers-company/nu-video-use for me.

Read install.md first to install this repo, wire up ffmpeg, register the skill with whichever agent you're running under, and set up the ElevenLabs API key — ask me to paste it when you need it. Then read SKILL.md for daily usage, and always read helpers/ because that's where the editing scripts live. After install, don't transcribe anything on your own — just tell me it's ready and wait for me to drop footage into a folder.
```

The agent handles the clone, dependencies, skill registration, and prompts you once for your ElevenLabs API key (grab one at [elevenlabs.io/app/settings/api-keys](https://elevenlabs.io/app/settings/api-keys)).

Then point your agent at a folder of raw takes:

```bash
cd /path/to/your/videos
claude    # or codex, hermes, etc.
```

For always-on editing from your own VPS or Telegram, run the agent through [Browser Use Box](https://browser-use.com/bux). [Watch the 15-second demo](https://www.tiktok.com/@browser_use/video/7639824093721758989).

And in the session:

> edit these into a launch video

It inventories the sources, proposes a strategy, waits for your OK, then produces `edit/final.mp4` next to your sources. All outputs live in `<videos_dir>/edit/` — the skill directory stays clean.

## Manual install

If you'd rather do it by hand:

```bash
# 1. Clone and symlink into your agent's skills directory
git clone https://github.com/newunivers-company/nu-video-use ~/Developer/video-use
ln -sfn ~/Developer/video-use ~/.claude/skills/video-use        # Claude Code
# ln -sfn ~/Developer/video-use ~/.codex/skills/video-use       # Codex

# 2. Install deps
cd ~/Developer/video-use
uv sync                         # or: pip install -e .
brew install ffmpeg             # required
brew install yt-dlp             # optional, for downloading online sources

# 3. Add your ElevenLabs API key
cp .env.example .env
$EDITOR .env                    # ELEVENLABS_API_KEY=...
```

Wheel installs can instead keep the key in `~/.config/video-use/.env`, or set
`VIDEO_USE_ENV_FILE=/secure/path/video-use.env`. An exported
`ELEVENLABS_API_KEY` always takes precedence.

Installation also provides a single command-line front door:

```bash
video-use doctor
video-use doctor --route scribe       # fail unless this exact route is ready
video-use doctor --route quality      # hosted credential + both GPU environments
video-use ingest 'https://example.com/video' --output-dir /path/to/videos/edit/downloads
video-use inventory /path/to/videos --edit-dir /path/to/videos/edit
video-use transcribe /path/to/videos --language ko
video-use transcribe /path/to/videos --engine quality  # billed JA/ZH/KO text + local alignment
video-use pack --edit-dir /path/to/videos/edit
video-use validate /path/to/videos/edit/edl.json
video-use render /path/to/videos/edit/edl.json -o /path/to/videos/edit/final.mp4
video-use verify /path/to/videos/edit/edl.json --rendered /path/to/videos/edit/final.mp4
video-use archive-experiment /path/to/experiment --experiment-id stable-experiment-name
video-use experiment run /path/to/experiment --experiment-id stable-experiment-name -- command args
```

For a stateful production run, use the project gate. The first invocation
inventories, transcribes, and packs the dataset. If `edl.json` does not exist it
stops with status `awaiting_edl`. Preview and final renders require a
content-bound `approval.json` for both `strategy.json` and `edl.json`; modifying
either file invalidates approval. Final additionally requires an unchanged,
machine-passing preview and a named editorial-review receipt. Successful
preparation stages remain signature-checked and reusable.

```bash
video-use project run /path/to/videos \
  --edit-dir /path/to/videos/edit \
  --engine local --language ko --diarize --num-speakers 2

video-use project approve /path/to/videos/edit --approved-by <operator>
video-use project run /path/to/videos \
  --edit-dir /path/to/videos/edit \
  --engine local --language ko --diarize --num-speakers 2 --mode preview
video-use project review /path/to/videos/edit --reviewed-by <operator>
video-use project run /path/to/videos \
  --edit-dir /path/to/videos/edit \
  --engine local --language ko --mode final
```

Renders use an edit-directory lock and a same-filesystem staging area. A failed
FFmpeg, verification, or timeline step leaves the previous public output
untouched. Per-segment extracts are fingerprinted and reused when their source,
range, grade, transform, canvas, frame rate, and quality profile are unchanged.

Media discovery is recursive by default and includes nested camera folders,
`edit/downloads`, MTS/M2TS/MXF/TS, and common audio formats. Generated media
inside `edit/` is excluded. `sources.json` is merged across batches and stores
paths relative to the edit directory, so moving a complete project preserves
source IDs and transcript caches. Use `video-use rebase` only for legacy
projects containing absolute paths.

Copy `datasets/project-policy.example.json` to
`<project>/dataset-policy.json` before using hosted ASR. Scribe and `quality`
fail closed when the policy is absent, and a `local_only` policy blocks them. The
policy is enforced by both `project run` and direct `transcribe`/
`transcribe-one` entry points; direct commands infer it from the edit directory
or accept `--policy /path/to/dataset-policy.json` explicitly.
An exceptional unmanaged upload requires both `--allow-unmanaged-egress` and a
non-empty `--egress-reason`; the exception and reason are retained in project
state. Local-only engines remain usable without a policy, with a warning that
rights and retention were not machine-checked.
`--engine quality` is also a hosted-egress route: it detects each source with
WhisperX, then uses Scribe lexical text with local Qwen forced alignment for
Japanese, Mandarin Chinese, and Korean. Other detected languages remain on
WhisperX. It therefore requires the same policy permission and API key as
`--engine scribe`.

The original `python helpers/<name>.py` commands remain supported for agents.

The wheel is the headless CLI distribution. Clone or archive the repository
when installing the complete agent skill because `SKILL.md`, animation
templates, and visual assets are intentionally repository-level resources.

`video-use ingest` wraps `yt-dlp` with bounded playlists, a 1080p/2 GB default,
optional time-section downloads, private-network URL blocking, duplicate
archives, and an atomic `ingest-manifest.json` containing source and license
metadata. Use `--audio-only` for M4A extraction and `--help` for the complete
safe subset.

`video-use doctor --deep --project-dir /path/to/project` additionally checks
the FFmpeg filters/encoders used by the renderer, free project storage, local
ASR imports, and CUDA visibility. Use `--route scribe`, `--route local`, or
`--route quality` for an actionable route-ready exit code: a present Python
environment without CUDA is not considered ready. Multilingual ASR candidates
can be release-gated against verified references using the stricter release
profiles:

```bash
video-use asr-eval --profile release --gate \
  --transcripts <dir> --media <dir> --reference <reference.json>
video-use asr-stability --profile release \
  --run baseline <report> <transcripts> \
  --run run-2 <report> <transcripts> \
  --run run-3 <report> <transcripts> --json <stability.json>
```

The quality profile requires 90 verified-reference clips, complete JA/KO/ZH ×
six-condition strata, P95 and worst-clip bounds, and per-stratum editability.
The stability profile requires three uniquely identified runs with identical
clip sets and at least 18 common clips, at least 75% exact normalized text, 100%
cut topology, at most 0.5 percentage points of mean-CER drift, and at most four
points per clip. See `datasets/asr/README.md`.

New transcript JSON normalizes provider language aliases to a stable primary
code and records operational `_engine` metadata. Local runs retain immutable
model/aligner identities, duration, and RTF; Hosted Scribe runs retain latency,
submitted duration, billing availability, and request/trace IDs when supplied.

## Experiment archives

Every benchmark, provider probe, paid hosted call, actual-model inference, and
pipeline smoke/E2E experiment must use a dedicated result directory and end by
archiving that complete directory. This applies to failed and partially
completed runs too: failure evidence is part of the result. The default archive
root is `/mnt/newunivers-sdb/nu-video-use/experiments` and the mount must be the
actual `/mnt/newunivers-sdb` filesystem, preventing an unmounted local directory
from silently accepting the copy.

```bash
video-use archive-experiment /path/to/experiment \
  --experiment-id <stable-experiment-id>
```

The command writes immutable content-addressed snapshots under
`<experiment-id>/snapshots/`, verifies every copied file with SHA-256, and
updates both the NAS `latest.json` and the source directory's
`.nas-archive/latest.json` receipt. Repeating it with identical content returns
`already_archived`; changed results create a new snapshot without replacing the
old one. Verification occurs in NAS staging before a same-filesystem atomic
rename publishes the snapshot. A required archive error means the experiment is
not complete. Verify an existing snapshot independently with:

```bash
video-use archive-experiment --verify /mnt/newunivers-sdb/nu-video-use/experiments/<id>/snapshots/<snapshot>
```

`NU_VIDEO_USE_NAS_ROOT` and `NU_VIDEO_USE_NAS_MOUNT` may override the defaults
for another approved NAS. `--no-mount-check` is only for deliberate local test
archives. Ordinary production project folders are not uploaded automatically;
archive them only when they are explicitly being used as experiment evidence or
the operator has authorized that data transfer.

For new experiments, prefer the lifecycle wrapper so passing and failing
commands both retain their command, exit code, stdout, stderr, and result files:

```bash
video-use experiment run /path/to/experiment \
  --experiment-id <stable-experiment-id> -- <command> <args...>
```

If the NAS is unavailable, the wrapper creates a hash-verified local pending
snapshot under `~/.local/state/nu-video-use/pending` and exits non-zero so the
run cannot be mistaken for fully archived. Retry and inspect the queue with:

```bash
video-use experiment retry
video-use archive-audit
video-use archive-audit --verify
video-use release-evidence --json /path/to/evidence-report.json
```

`archive-audit --verify` enumerates and re-hashes every historical NAS snapshot,
checks every snapshot stays inside its experiment collection, validates history
links, and cross-checks the latest receipt and manifest hash. The default
metadata audit applies the same identity/path checks without payload re-hashing.
`release-evidence` can bind any verified historical `(experiment_id, tree_sha256)`
in `datasets/release-evidence.json`; a newer snapshot does not erase older
release evidence. A
restore refuses to overwrite an existing directory and verifies
both the NAS snapshot and every restored file before publishing the result:

```bash
video-use restore-experiment <snapshot> /path/to/new-restore-directory
```

After package and NAS checks, create the final release attestation. It rejects
stale artifact, lockfile, commit, release-version, evidence-manifest, report, or
experiment-tree identities. ASR releases can require their quality and
stability reports as additional hashed inputs.

```bash
video-use release-finalize --require-asr \
  --quality-report <quality.json> --stability-report <stability.json>
```

## Tests

```bash
uv sync --extra dev
uv run pytest                  # everything
uv run pytest -m "not e2e" --cov=helpers --cov-report=term
uv run pytest -m e2e          # real ffmpeg renders, about 65s
uv run video-use release-check # complete local release gate
```

The fast unit/integration gate has a 57% branch-coverage floor. The release
gate appends the real-FFmpeg E2E execution and requires at least 65% aggregate
coverage. It builds twice under the commit timestamp, normalizes source-archive
metadata, requires byte-identical wheel and sdist hashes, and writes
`dist/release-manifest.json` with the commit, lockfile, checks, sizes, and
artifact SHA-256 values.

Clips are synthesized with ffmpeg's `lavfi` sources and transcripts are hand-built in Scribe's schema, so the suite never calls the ElevenLabs API or spends a credit. It covers the Hard Rules that fail silently — subtitle ordering, lossless concat, frame-exact MOV/PCM intermediates, CFR cadence across non-frame-aligned cuts, 30ms fades, overlay PTS shift, output-timeline SRT offsets and word-safe EDL ranges — plus transcript cache invalidation, fractional FPS, delivery streams, the output canvas, auto-grade bounds, and HDR tone mapping.

EDL v1 also supports range-level `speed` (0.25–4.0), bounded `crop`,
`audio_gain_db`, and `mute`, plus independent `audio_tracks` with source trim,
output placement, and gain. The packaged [`edl.schema.json`](helpers/edl.schema.json)
is the machine-readable contract; preflight additionally checks media bounds,
audio streams, and source durations. `transition` accepts an explicit `cut` or
`{"type": "crossfade", "duration": 0.25}`. Crossfade overlaps are reflected
in video, audio, subtitles, timeline views, verification boundaries, and total
duration; unsupported transition types fail before render.

## How it works

The LLM never watches the video. It **reads** it — through two layers that together give it everything it needs to cut with word-boundary precision.

<p align="center">
  <img src="static/timeline-view.svg" alt="timeline_view composite — filmstrip + speaker track + waveform + word labels + silence-gap cut candidates" width="100%">
</p>

**Layer 1 — Audio transcript (always loaded).** Hosted Scribe or a local
WhisperX/Qwen3 route gives word-level timestamps. Optional local passes add
speaker labels and audio events (`(laughter)`, `(applause)`, `(sigh)`). All
takes pack into one `takes_packed.md` — the LLM's primary reading view.

```
## C0103  (speech span: 43.0s, 8 phrases)
  [002.52-005.36] S0 Ninety percent of what a web agent does is completely wasted.
  [006.08-006.74] S0 We fixed this.
```

**Layer 2 — Visual composite (on demand).** `timeline_view` produces a filmstrip + waveform + word labels PNG for any time range. Called only at decision points — ambiguous pauses, retake comparisons, cut-point sanity checks.

> Naive approach: 30,000 frames × 1,500 tokens = **45M tokens of noise**.
> Video Use: **12KB text + a handful of PNGs**.

Same idea as browser-use giving an LLM a structured DOM instead of a screenshot — but for video.

## Pipeline

```
Transcribe ──> Pack ──> LLM Reasons ──> EDL ──> Preflight ──> Render ──> Self-Eval
                                                                           │
                                                                           └─ fix + retry (max 3)
```

The self-eval loop runs `timeline_view` on the _rendered output_ at every cut boundary — catches visual jumps, audio pops, hidden subtitles. You see the preview only after it passes.

## Design principles

1. **Text + on-demand visuals.** No frame-dumping. The transcript is the surface.
2. **Audio is primary, visuals follow.** Cuts come from speech boundaries and silence gaps.
3. **Ask → confirm → execute → self-eval → persist.** Never touch the cut without strategy approval.
4. **Zero assumptions about content type.** Look, ask, then edit.
5. **12 hard rules, artistic freedom elsewhere.** Production-correctness is non-negotiable. Taste isn't.

See [`SKILL.md`](./SKILL.md) for the full production rules and editing craft.
