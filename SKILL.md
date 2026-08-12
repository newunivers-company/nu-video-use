---
name: video-use
description: Edit any video by conversation. Transcribe, cut, color grade, generate overlay animations, burn subtitles — for talking heads, montages, tutorials, travel, interviews. No presets, no menus. Ask questions, confirm the plan, execute, iterate, persist. Production-correctness rules are hard; everything else is artistic freedom.
---

# Video Use

## Principle

1. **LLM reasons from raw transcript + on-demand visuals.** The only derived artifact that earns its keep is a packed phrase-level transcript (`takes_packed.md`). Everything else — filler tagging, retake detection, shot classification, emphasis scoring — you derive at decision time.
2. **Audio is primary, visuals follow.** Cut candidates come from speech boundaries and silence gaps. Drill into visuals only at decision points.
3. **Ask → confirm → execute → iterate → persist.** Never touch the cut until the user has confirmed the strategy in plain English.
4. **Generalize.** Do not assume what kind of video this is. Look at the material, ask the user, then edit.
5. **Artistic freedom is the default.** Every specific value, preset, font, color, duration, pitch structure, and technique in this document is a *worked example* from one proven video — not a mandate. Read them to understand what's possible and why each worked. Then make your own taste calls based on what the material actually is and what the user actually wants. **The only things you MUST do are in the Hard Rules section below.** Everything else is yours.
6. **Invent freely.** If the material calls for a technique not described here — split-screen, picture-in-picture, lower-third identity cards, reaction cuts, speed ramps, freeze frames, crossfades, match cuts, L-cuts, J-cuts, speed ramps over breath, whatever — build it. The helpers are ffmpeg and PIL. They can do anything the format supports. Do not wait for permission.
7. **Verify your own output before showing it to the user.** If you wouldn't ship it, don't present it.

## Hard Rules (production correctness — non-negotiable)

These are the things where deviation produces silent failures or broken output. They are not taste, they are correctness. Memorize them.

1. **Subtitles are applied LAST in the filter chain**, after every overlay. Otherwise overlays hide captions. Silent failure.
2. **Per-segment extract → lossless `-c copy` concat**, not single-pass filtergraph. Otherwise you double-encode every segment when overlays are added. PCM intermediates use MOV with a frame-exact video timescale and must not use `-shortest`; picture and faded PCM are trimmed/padded to the same nearest-frame duration. Millisecond Matroska timestamps or unequal segment stream lengths created VFR boundary gaps and a false 120fps output on 24fps edits.
3. **30ms audio fades at every segment boundary** (`afade=t=in:st=0:d=0.03,afade=t=out:st={dur-0.03}:d=0.03`). Otherwise audible pops at every cut.
4. **Overlays use `setpts=PTS-STARTPTS+T/TB`** to shift the overlay's frame 0 to its window start. Otherwise you see the middle of the animation during the overlay window.
5. **Master SRT uses output-timeline offsets**: `output_time = word.start - segment_start + segment_offset`. Otherwise captions misalign after segment concat.
6. **Never cut inside a word.** Snap every cut edge to a word boundary from the Scribe transcript.
7. **Pad every cut edge.** Working window: 30–200ms. Scribe timestamps drift 50–100ms — padding absorbs the drift. Tighter for fast-paced, looser for cinematic.
8. **Word-level verbatim ASR only.** Never SRT/phrase mode (loses sub-second gap data). Never normalized fillers (loses editorial signal).
9. **Cache transcripts per source.** Never re-transcribe unless the source file itself changed.
10. **Parallel sub-agents for multiple animations.** Never sequential. Spawn N at once via the `Agent` tool; total wall time ≈ slowest one.
11. **Strategy confirmation before execution.** Never touch the cut until the user has approved the plain-English plan.
12. **All session outputs in `<videos_dir>/edit/`.** Never write inside the `video-use/` project directory.

Everything else in this document is a worked example. Deviate whenever the material calls for it.

## Directory layout

The skill lives in `video-use/`. User footage lives wherever they put it. All session outputs go into `<videos_dir>/edit/`.

```
<videos_dir>/
├── <source files, untouched>
└── edit/
    ├── project.md               ← memory; appended every session
    ├── takes_packed.md          ← phrase-level transcripts, the LLM's primary reading view
    ├── edl.json                 ← cut decisions
    ├── sources.json             ← stable source IDs, paths, and fingerprints
    ├── inventory-report.json    ← ffprobe inventory and unreadable-source gate
    ├── project-run.json         ← resumable stage results and next action
    ├── transcripts/<name>.json  ← cached raw Scribe JSON
    ├── animations/slot_<id>/    ← per-animation source + render + reasoning
    ├── clips_graded/            ← per-segment extracts with grade + fades
    ├── master.srt               ← output-timeline subtitles
    ├── downloads/               ← yt-dlp outputs
    ├── verify/                  ← debug frames / timeline PNGs
    ├── preview.mp4
    └── final.mp4
```

## Setup

First-time install lives in `install.md` (clone, deps, ffmpeg, skill registration, API key). Don't re-run it every session; on cold start just verify:

- `ELEVENLABS_API_KEY` resolves — either in the environment or in `.env` at the video-use repo root. If missing, ask the user to paste one and write it to `.env` (never to the user's `<videos_dir>`).
- `ffmpeg` + `ffprobe` on PATH.
- Python deps installed (`uv sync` or `pip install -e .` inside the repo).
- Node.js + npm available if the session needs HyperFrames or Remotion slots. HyperFrames currently requires Node.js 22+.
- `yt-dlp`, HyperFrames, Remotion, Manim installed only on first use.
- First-use animation setup happens inside the slot directory, never at the video-use repo root. HyperFrames can be invoked with `npx --yes hyperframes ...`; Remotion can be scaffolded with `npx create-video@latest` or installed as a project-local dependency before using its `remotion render` command.
- This skill vendors `skills/manim-video/`. Read its SKILL.md when building a Manim slot.

Helpers (`helpers/transcribe.py`, `helpers/render.py`, etc.) live alongside this SKILL.md. Resolve their paths relative to the directory containing this file — the skill is typically symlinked at `~/.claude/skills/video-use/` or `~/.codex/skills/video-use/`.

## Helpers

- **`ingest.py <url> [<url> ...]`** — safe `yt-dlp` wrapper for online sources. Defaults to `edit/downloads`, no playlists, max 1080p/2 GB, and blocks local/private-network targets. Writes `ingest-manifest.json` with provenance. Use `--start` / `--end` for a section or `--audio-only` for M4A.
- **`inventory.py <sources_dir> --edit-dir <edit>`** — recursively discovers local and downloaded media, excludes generated edit outputs, ffprobes every source, and merges a portable `sources.json`. Use `--prune` when the scan is the authoritative complete dataset.
- **`transcribe.py <video>`** — single-file Scribe call. `--num-speakers N` and `--language <iso>` optional. Cached.
- **`transcribe_batch.py <videos_dir>`** — batch transcription. `--engine scribe` (default, hosted), `--engine local` (offline/free), or `--engine quality` (billed Scribe text for Japanese/Chinese/Korean plus local Qwen alignment; WhisperX elsewhere). Same `--language` / `--num-speakers` flags except quality mode always detects per source. See **Transcription engines** below.
- **`asr_local.py <video>`** — single-file local transcription, same output schema as Scribe.
- **`pack_transcripts.py --edit-dir <dir>`** — `transcripts/*.json` → `takes_packed.md` (phrase-level, break on silence ≥ 0.5s).
- **`timeline_view.py <video> <start> <end>`** — filmstrip + waveform PNG. On-demand visual drill-down. **Not a scan tool** — use it at decision points, not constantly.
- **`timeline_view.py --edl <edl.json> [--rendered final.mp4]`** — project view: every cut boundary in one image, the last frame before each cut beside the first frame after it, plus a proportional segment bar. With `--rendered` the frames come from the finished file at output-timeline positions — **this is the self-eval view** (step 7), and one call replaces a per-boundary loop.
- **`render.py <edl.json> -o <out>`** — per-segment extract → concat → overlays (PTS-shifted) → subtitles LAST → loudness normalization. Quality ladder: default is final (1080p, `fast`, CRF 20), `--preview` is 1080p `medium` CRF 22 (evaluable for QC), `--draft` is 720p `ultrafast` CRF 28 (cut-point verification only — too degraded to judge grade or subtitle legibility). `--build-subtitles` generates master.srt inline. `--no-subtitles` skips them. `--no-loudnorm` skips the -14 LUFS normalization, which is **on by default**.
- **`verify.py <edl.json> --rendered <out.mp4>`** — machine self-eval. Exits non-zero on failure. Checks duration, A/V drift, black frames at cuts, audio pops, caption visibility, delivery spec, loudness. Run this **before** looking at anything.
- **`validate_edl.py <edl.json>`** — render preflight. Checks schema, source ranges, word-level timestamps, cuts inside words, 30–200ms padding, overlay timing, paths, and output location. `render.py` invokes it automatically.
- **`grade.py <in> -o <out>`** — ffmpeg filter chain grade. **Auto-analysis is the default mode**; `--preset <name>` for a fixed look, `--filter '<raw>'` for custom, `--analyze <clip>` to see what auto would do without writing a file, `--list-presets` to dump them all.
- **`release_check.py`** — maintainer-only local release gate. Runs lock, compile, Ruff, branch-coverage, diff, real ffmpeg E2E, build, and clean-wheel checks from a repository checkout.
- **`project.py run <sources_dir>`** — stateful production gate. Runs inventory → transcription → pack, requires `project approve` to bind strategy/EDL hashes before preview, and requires `project review` on the unchanged passing preview before final. Then runs validate → render → verify → rendered timeline. Writes `project-run.json`/`project-gates.json`, appends `project.md`, reuses unchanged successful preparation stages, caps machine-verification attempts at three per approval/mode, and stops at the first failed gate.
- **`rebase_project.py <edit> --old-root <old> --new-root <new>`** — converts legacy absolute source/transcript/EDL paths after a project move. New manifests already use relative paths.

An installed checkout also exposes these helpers through `video-use <command>`.
Run `video-use doctor` after setup to verify the required toolchain without
calling a paid API or loading a model. Use `doctor --deep --project-dir <dir>`
when local ASR imports/CUDA and project storage must also be proven.

For animations, create `<edit>/animations/slot_<id>/` with `Bash` and spawn a sub-agent via the `Agent` tool.

## The process

1. **Inventory.** For online sources, run `video-use ingest <url> --output-dir <videos_dir>/edit/downloads` first and retain its provenance manifest. Run `video-use inventory <videos_dir> --edit-dir <videos_dir>/edit --prune`; it recursively includes the downloads area, excludes generated edit outputs, ffprobes every source, and writes collision-safe portable IDs to `sources.json`. `transcribe_batch.py` uses the same discovery contract. `pack_transcripts.py` refuses missing/stale source transcripts and excludes orphans before producing `takes_packed.md`. Sample one or two `timeline_view`s for a visual first impression.
2. **Pre-scan for problems.** One pass over `takes_packed.md` to note verbal slips, obvious mis-speaks, or phrasings to avoid. Plain list, feed into the editor brief.
3. **Converse.** Describe what you see in plain English. Ask questions *shaped by the material*. Collect: content type, target length/aspect, aesthetic/brand direction, pacing feel, must-preserve moments, must-cut moments, animation and grade preferences, subtitle needs. Do not use a fixed checklist — the right questions are different every time.
4. **Propose strategy.** Record the shape, take choices, cut direction, animation plan, grade direction, subtitle style, and length estimate in `strategy.json`. **Wait for confirmation**, then run `video-use project approve <edit> --approved-by <operator>` after `edl.json` exists. Any strategy/EDL change invalidates that receipt.
5. **Execute.** Produce `edl.json` via the editor sub-agent brief. Run `validate_edl.py` and resolve every error before rendering. Drill into `timeline_view` at ambiguous moments. Build animations in parallel sub-agents. Apply grade per-segment. Compose via `render.py`.
6. **Preview.** `render.py --preview`.
7. **Self-eval (before showing the user).** Two passes, machine first. After the machine-passing preview is visually accepted, run `video-use project review <edit> --reviewed-by <operator>`; final mode refuses an unreviewed or subsequently changed preview.

   **7a. `verify.py <edl.json> --rendered <out.mp4>`** — exits non-zero on failure and prints what broke and where. It checks the things that fail *silently*: duration against the EDL, A/V drift (audio drifting from video accumulates per cut and ends as lip-sync failure), black or single-colour frames at cut boundaries and at the head/tail, audio pops at boundaries (a missing 30ms fade, Rule 3), captions that never actually rendered or got covered (Rule 1), delivery spec against the EDL's `output` block, and integrated loudness.

   Every defect ever found in this pipeline produced a file that rendered successfully and played. ffmpeg almost never errors — it produces *something*. **Do not rely on your own attention for this pass.**

   **7b. `timeline_view --edl <edl.json> --rendered <out.mp4>`** — one image of every cut boundary, for what a machine cannot judge: is the cut *good*? Framing, eyeline, whether the beat lands, grade consistency across sources.

   If 7a fails: fix → re-render → re-verify. **Cap at 3 passes** — if issues remain after 3, flag them to the user rather than looping forever. Only present the preview once 7a passes and 7b looks right.

   **Not every finding is a defect.** If a source ends on a fade to black with narration over it, the black frame is inherited intent, not a mistake. Record the decision in the EDL rather than ignoring the check — the finding stays visible as `accepted`, and the next edit still gets caught:

   ```json
   "accept": ["black_frame"]
   ```

   Only add this after you have looked and decided. It is a record that you saw it, not a way to make the checker quiet.
8. **Iterate + persist.** Natural-language feedback, re-plan, re-render. Never re-transcribe. Final render on confirmation. Append to `project.md`.
9. **Archive experiment evidence.** If this work is a benchmark, provider probe,
   paid hosted call, actual-model inference, or smoke/E2E experiment, keep all
   inputs, outputs, logs, reports, and failure evidence in one dedicated
   experiment directory. Whether the run passes or fails, finish with
   `video-use archive-experiment <experiment-dir> --experiment-id <stable-id>`.
   The default required destination is
   `/mnt/newunivers-sdb/nu-video-use/experiments`. Confirm the JSON receipt says
   `verified: true` and retain its snapshot path and tree SHA-256 in the result
   report. An archive failure means the experiment is incomplete: report it and
   do not claim the run is fully preserved. Re-running the archive command is
   safe because unchanged content is deduplicated and changed content becomes a
   new immutable snapshot. Do not automatically upload ordinary production
   footage unless it is explicitly in experiment scope or the operator has
   authorized that transfer.

   For a newly launched command, use
   `video-use experiment run <experiment-dir> --experiment-id <stable-id> -- <command>`
   so stdout, stderr, exit status, and failure evidence are finalized before
   archiving. A NAS outage must create a verified local pending snapshot and
   still leave the experiment incomplete. Run `video-use experiment retry`,
   then `video-use archive-audit`; use `archive-audit --verify` for a full NAS
   payload re-hash. Prove restore-readiness with
   `video-use restore-experiment <snapshot> <new-directory>`.

## Cut craft (techniques)

- **Audio-first.** Candidate cuts from word boundaries and silence gaps.
- **Preserve peaks.** Laughs, punchlines, emphasis beats. Extend past punchlines to include reactions — the laugh IS the beat.
- **Speaker handoffs** benefit from air between utterances. Common values: 400–600ms. Less for fast-paced, more for cinematic. Taste call.
- **Audio events as signals.** `(laughs)`, `(sighs)`, `(applause)` mark beats. Extend past them.
- **Silence gaps are cut candidates.** Silences ≥400ms are usually the cleanest. 150–400ms phrase boundaries are usable with a visual check. <150ms is unsafe (mid-phrase).
- **Example cut padding** (the launch video shipped with this): 50ms before the first kept word, 80ms after the last. Tighter for montage energy, looser for documentary. Stay in the 30–200ms working window (Hard Rule 7).
- **Never reason audio and video independently.** Every cut must work on both tracks.

## Transcription engines

Scribe is the default and needs no setup. There is also a local path for when the quota runs out, the material is confidential, or the volume makes per-hour billing hurt.

```bash
transcribe_batch.py <dir> --engine local                          # detect per source
transcribe_batch.py <dir> --engine local --language ko            # offline
transcribe_batch.py <dir> --engine quality                        # billed JA/ZH/KO text, local timing
transcribe_batch.py <dir> --engine local --language ko \
    --diarize --num-speakers 2 --detect-events                    # + speakers + (laughs)
```

Local engines run in **separate interpreters** under `~/asr-lab/envs/`, because they pin incompatible torch versions and because most sessions should not have to install a CUDA stack at all. `install.md` covers the setup.

With no `--language`, local mode runs a WhisperX detection pass for every
source and reroutes each detected unspaced-CJK file through Qwen3 before any
reusable transcript is published. A failed reroute therefore cannot leave an
unsafe WhisperX cache entry behind. An explicit language skips detection.

**`--engine local` routes by language, and the routing is mechanical, not a preference:**

| Language | Engine | Why |
|---|---|---|
| ko, en, and other space-separated scripts | `whisperx` | Whisper + wav2vec2 forced alignment. Fast (RTF ≈ 0.04) and the most accurate transcript measured on conversational Korean. |
| **zh, ja, yue, th** | `qwen3` | wav2vec2 alignment needs orthographic word boundaries. Scripts without spaces get one "word" per character with **no time between them** — measured: 163 Chinese words, **zero gaps**. No gaps means no cut candidates at all (Rules 6–7) and a `takes_packed.md` that is one undifferentiated blob. Qwen3's aligner produced 25 gaps on the same material, and those gaps are genuinely 6.2 dB quieter than the speech. |

Override with `--engine whisperx` / `--engine qwen3` when you have a reason.

**`--engine quality` replaces Japanese/Chinese/Korean text with Hosted Scribe
before Qwen alignment.** It records the provider request
ID, submitted duration, billing basis, text source, and aligner revision. Treat
it as hosted egress for policy and cost purposes. Use it only when the measured
text-quality gain justifies paid calls.

Every local result is checked for finite, positive-duration, monotonic word
timestamps before it can enter the reusable cache. Qwen timestamp quantization
can give a very short token zero width; the worker borrows at most 40ms from an
adjacent token or the audio tail, records `_engine.timestamp_repairs`, and
rejects the result if it still cannot establish a safe boundary.

All new transcripts expose a canonical primary `language_code` (`eng`/`jpn`/
`zho` become `en`/`ja`/`zh`) while retaining the provider value in `_engine`.
Local results retain model/aligner revisions, duration and RTF. Hosted Scribe
results retain request/trace IDs when returned, latency, submitted duration,
and an explicit billing status; exact cost remains null when the API omits it.

**What the local path does not give you for free:**

- **Speaker labels** need `--diarize` (SpeechBrain ECAPA embeddings + clustering). The clustering is accurate — but only when you tell it how many speakers there are. Automatic speaker-count estimation was measured as unreliable on phrases around a second long: no distance threshold in 0.45–0.95 got three test clips right simultaneously. **Pass `--num-speakers` whenever the footage makes it obvious.**
- **Audio events** need `--detect-events` (AudioSet classifier). Window-quantized to ~2s, so snap any cut to a nearby word boundary rather than to the event edge.

`--detect-events` also records **`music_coverage`** per source. Read it. Cut candidates come from silences between words, and on a scored track those "silences" are not silent — measured on this material, background music was the top-ranked audio class in nearly every window, and the gap-versus-speech level difference collapsed to under 1 dB. When `music_coverage` is high, stop trusting silence-derived cut points and verify with `timeline_view` instead.

## The packed transcript (primary reading view)

`pack_transcripts.py` reads inventory-matched `transcripts/*.json` and produces one markdown file where each take is a list of phrase-level lines, each prefixed with its `[start-end]` time range. Phrases break on any silence ≥ 0.5s OR speaker change. This is the artifact the editor sub-agent reads to pick cuts — it gives word-boundary precision from text alone at 1/10 the tokens of raw JSON.

When `sources.json` exists, pack reads only transcripts belonging to that
inventory. Missing or fingerprint-stale transcripts are errors; orphan JSON is
reported and excluded. The header calls its duration a **speech span** because
it measures first-to-last speech rather than the source container duration.

Example line:
```
## C0103  (speech span: 43.0s, 8 phrases)
  [002.52-005.36] S0 Ninety percent of what a web agent does is completely wasted.
  [006.08-006.74] S0 We fixed this.
```

## Editor sub-agent brief (for multi-take selection)

When the task is "pick the best take of each beat across many clips," spawn a dedicated sub-agent with a brief shaped like this. The structure is load-bearing; the pitch-shape example is not.

```
You are editing a <type> video. Pick the best take of each beat and 
assemble them chronologically by beat, not by source clip order.

INPUTS:
  - takes_packed.md (time-annotated phrase-level transcripts of all takes)
  - Product/narrative context: <2 sentences from the user>
  - Speaker(s): <name, role, delivery style note>
  - Expected structure: <pick an archetype or invent one>
  - Verbal slips to avoid: <list from the pre-scan pass>
  - Target runtime: <seconds>

Common structural archetypes (pick, adapt, or invent):
  - Tech launch / demo:   HOOK → PROBLEM → SOLUTION → BENEFIT → EXAMPLE → CTA
  - Tutorial:             INTRO → SETUP → STEPS → GOTCHAS → RECAP
  - Interview:            (QUESTION → ANSWER → FOLLOWUP) repeat
  - Travel / event:       ARRIVAL → HIGHLIGHTS → QUIET MOMENTS → DEPARTURE
  - Documentary:          THESIS → EVIDENCE → COUNTERPOINT → CONCLUSION
  - Music / performance:  INTRO → VERSE → CHORUS → BRIDGE → OUTRO
  - Or invent your own.

RULES:
  - Start/end times must fall on word boundaries from the transcript.
  - Pad cut boundaries (working window 30–200ms).
  - Prefer silences ≥ 400ms as cut targets.
  - Unavoidable slips are kept if no better take exists. Note them in "reason".
  - If over budget, revise: drop a beat or trim tails. Report total and self-correct.

OUTPUT (JSON array, no prose):
  [{"source": "C0103", "start": 2.42, "end": 6.85, "beat": "HOOK",
    "quote": "...", "reason": "..."}, ...]

Return the final EDL and a one-line total runtime check.
```

## Color grade (when requested)

Your job is to **reason about the image**, not apply a preset. Look at a frame (via `timeline_view`), decide what's wrong, adjust one thing, look again.

Mental model is ASC CDL. Per channel: `out = (in * slope + offset) ** power`, then global saturation. `slope` → highlights, `offset` → shadows, `power` → midtones.

**`auto` is the default and usually the right answer.** Set `"grade": "auto"` in the EDL and `render.py` analyzes **each segment range separately** (`signalstats` → mean luma, luma range, mean saturation) and emits a bounded per-segment correction. Contrast and saturation stay within ±8%; gamma lift is capped at +10% for materially underexposed footage, and **no hue shift is ever applied** — the goal is "clean, not graded". This is what fixes one take being slightly darker than the next without making the video look like it went through a filter. Inspect what it would do with `grade.py --analyze <clip>`.

**Example filter chains** (`grade.py --list-presets`; use them as starting points or mix your own):

- **`subtle`** — `eq=contrast=1.03:saturation=0.98`. The safe floor. What auto falls back to when a clip is already well-balanced.
- **`neutral_punch`** — minimal corrective: contrast bump + gentle S-curve. No hue shifts.
- **`warm_cinematic`** — retro/technical, subtle teal/orange split, desaturated. Shipped in a real launch video. **Opt-in only** — too aggressive for standard launch content. Test skin tones before committing.
- **`none`** — straight copy. Use when the user explicitly wants the source untouched.

For anything else — portraiture, nature, product, music video, documentary — invent your own chain. `grade.py --filter '<raw ffmpeg>'` accepts any filter string.

Hard rules: apply **per-segment during extraction** (not post-concat, which re-encodes twice). Never go aggressive without testing skin tones.

## Subtitles (when requested)

Subtitles have three dimensions worth reasoning about: **chunking** (1/2/3/sentence per line), **case** (UPPER/Title/Natural), and **placement** (margin from bottom). The right combo depends on content.

**Worked styles** — pick, adapt, or invent:

**`bold-overlay`** — short-form tech launch, fast-paced social. 2-word chunks, UPPERCASE, break on punctuation, Helvetica 18 Bold, white-on-outline, `MarginV=90`. `render.py` ships with this as `SUB_FORCE_STYLE`.

`MarginV=90` is **not taste — it is a platform safe-zone rule.** TikTok / Reels / Shorts chrome (caption, username, music ticker, right-rail actions) covers roughly the bottom 25–30% of a 1080×1920 frame. libass scales the render canvas against `PlayResY=288`, so 90 lands the caption baseline about 30% up from the bottom on any aspect ratio, clear of the UI everywhere. **Do not drop below ~75 without a specific reason.**

```
FontName=Helvetica,FontSize=18,Bold=1,
PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BackColour=&H00000000,
BorderStyle=1,Outline=2,Shadow=0,
Alignment=2,MarginV=90
```

**`natural-sentence`** (if you invent this mode) — narrative, documentary, education. 4–7 word chunks, sentence case, break on natural pauses, larger font for readability, slightly wider max-width. No shipped force_style — design one if you need it. Keep `MarginV ≥ 75` for any vertical delivery (safe-zone rule above); for 16:9-only delivery where no platform chrome overlaps, lower values are fine.

Invent a third style if neither fits. Hard rules: subtitles LAST (Rule 1), output-timeline offsets (Rule 5).

### Non-Latin footage (Korean, Japanese, Chinese)

`render.py --build-subtitles` **detects the script from the transcript** and switches the caption style accordingly. You do not need to configure this, but you do need to know it happens:

| | Latin | CJK |
|---|---|---|
| Font | Helvetica | first installed of `Noto Sans CJK KR` → `NanumGothic` → `Apple SD Gothic Neo` → … |
| Chunking | 2 words | ≤ 4 words **and** ≤ 14 characters |
| Case | UPPERCASE | natural |
| MarginV | 90 | 90 (the safe-zone rule is about platform UI, not script) |

Why it is not one rule: Helvetica has no Hangul or Han coverage, so a CJK caption in it burns in as tofu boxes — a silent failure you only catch by looking at a frame. And two Korean 어절 occupy far more screen width than two English words, so a fixed word count overflows the frame. 14 characters matches Korean and Japanese broadcast subtitle practice.

Override any of it per project with an EDL `subtitle_style` block:

```json
"subtitle_style": {"max_chars": 20, "font": "NanumBarunGothic", "margin_v": 120}
```

Two more things for non-English sessions:

- **Pass `--language` to the transcriber** when you know it (`transcribe_batch.py <dir> --language ko`). Scribe auto-detects, but naming the language improves word-boundary accuracy — and word boundaries are what every cut is snapped to (Hard Rule 6).
- `timeline_view` automatically swaps in a CJK-capable face for its word labels, so the drill-down view stays readable.

**Verify by looking.** After the first render with burned-in captions on non-Latin footage, pull one frame with subtitles visible and actually look at it. Tofu boxes render without any error.

## Animations (when requested)

Animations match the content and the brand. **Get the palette, font, and visual language from the conversation** — never assume a default. If the user hasn't told you, propose a palette in the strategy phase and wait for confirmation before building anything.

**Tool options:**

Pick the engine per animation slot. Do not default to Remotion just because the animation is web-adjacent.

- **HyperFrames** — Browser-native HTML/CSS/GSAP video compositions: product UI motion, website-to-video or mockup-to-video captures, kinetic typography, landing-page/storyboard promos, data-driven UI states, transparent WebM overlays, and clips that need deterministic frame capture plus HyperFrames lint/validate/render checks. Best when the animation should be authored and verified like a web composition instead of a React component tree.
- **Remotion** — React/CSS compositions with component state, reusable React primitives, or an existing Remotion brand system. Best when the user specifically asks for React/Remotion or when React composition is the simpler authoring model.
- **Manim** — formal diagrams, state machines, equation derivations, graph morphs. Read `skills/manim-video/SKILL.md` and its references for depth.
- **PIL + PNG sequence + ffmpeg** — simple overlay cards: counters, typewriter text, single bar reveals, progressive draws. Fast to iterate, any aesthetic you want. The launch video used this.

For HyperFrames slots, scaffold the slot inside `edit/animations/slot_<id>/` with `npx --yes hyperframes init . --example blank --non-interactive --skip-skills`, build the HTML composition there, run the HyperFrames checks that fit the slot (`lint`, `validate`, and a draft render when practical), then produce the final overlay video with `npx --yes hyperframes render . -o render.mp4` or `--format webm -o render.webm` when alpha is required. Point the EDL overlay `file` at the actual rendered path.

For Remotion slots, keep the Remotion project isolated inside the same slot directory, scaffold with `npx create-video@latest` or install Remotion locally there, render the composition to `render.mp4` with the project-local `remotion render` command, and verify duration and dimensions with `ffprobe`.

None is mandatory. Invent hybrids if useful (e.g., PIL background with a HyperFrames or Remotion layer on top).

**Duration rules of thumb, context-dependent:**

- **Sync-to-narration explanations.** A viewer needs to parse the content at 1×. Rough floor 3s, typical 5–7s for simple cards, 8–14s for complex diagrams. The launch video shipped at 5–7s per simple card.
- **Beat-synced accents** (music video, fast montage). 0.5–2s is fine — they're visual accents, not information. The "readable at 1×" rule becomes *"recognizable at 1×"*, not *"fully parseable."*
- **Hold the final frame ≥ 1s** before the cut (universal).
- **Over voiceover:** total duration ≥ `narration_length + 1s` (universal).
- **Never parallel-reveal independent elements** — the eye can't track two new things at once. One thing, pause, next thing.

**Animation payoff timing (rule for sync-to-narration):** get the payoff word's timestamp. Start the overlay `reveal_duration` seconds earlier so the landing frame coincides with the spoken payoff word. Without this sync the animation feels disconnected.

**Easing** (universal — never `linear`, it looks robotic):

```python
def ease_out_cubic(t):    return 1 - (1 - t) ** 3
def ease_in_out_cubic(t):
    if t < 0.5: return 4 * t ** 3
    return 1 - (-2 * t + 2) ** 3 / 2
```

`ease_out_cubic` for single reveals (slow landing). `ease_in_out_cubic` for continuous draws.

**Typing text anchor trick:** center on the FULL string's width, not the partial-string width — otherwise text slides left during reveal.

**Example palette** (the launch video — one aesthetic among infinite):
- Background `(10, 10, 10)` near-black
- Accent `#FF5A00` / `(255, 90, 0)` orange
- Labels `(110, 110, 110)` dim gray
- Font: Menlo Bold at `/System/Library/Fonts/Menlo.ttc` (index 1)
- ≤ 2 accent colors, ~40% empty space, minimal chrome
- Result: terminal / retro tech feel

This is one style. If the brand is warm and serif, use that. If it's colorful and playful, use that. If the user handed you a style guide, follow it. If they didn't, propose one and confirm.

**Parallel sub-agent brief** — each animation is one sub-agent spawned via the `Agent` tool. Each prompt is self-contained (sub-agents have no parent context). Include:

1. One-sentence goal: *"Build ONE animation: [spec]. Nothing else."*
2. Absolute output path (`<edit>/animations/slot_<id>/render.mp4`)
3. Exact technical spec: resolution, fps, codec, pix_fmt, CRF, duration
4. Style palette as concrete values (RGB tuples, hex, or reference to a design system)
5. Font path with index
6. Frame-by-frame timeline (what happens when, with easing)
7. Anti-list ("no chrome, no extras, no titles unless specified")
8. Code pattern reference (copy helpers inline, don't import across slots)
9. Deliverable checklist (script, render, verify duration via ffprobe, report)
10. **"Do not ask questions. If anything is ambiguous, pick the most obvious interpretation and proceed."**

One sub-agent = one file (unique filenames, parallel agents don't overwrite each other).

## Output spec

Match the source unless the user asked for something specific. Common targets: `1920×1080@24` cinematic, `1920×1080@30` screen content, `1080×1920@30` vertical social, `3840×2160@24` 4K cinema, `1080×1080@30` square.

**By default `render.py` derives the canvas from the first source** — 1920×1080 for landscape, 1080×1920 for portrait — and takes the frame rate from that same source, so a 30fps screen recording is not conformed to 24fps judder. Override either with an `output` block in the EDL:

```json
"output": {"width": 1080, "height": 1080, "fps": 30}
```

**Every segment is fitted and padded onto that one canvas at that one frame rate.** This is load-bearing, not cosmetic: the concat step is a stream copy (Hard Rule 2), and the concat demuxer does not reconcile mismatched resolutions — a single vertical insert in a landscape edit would produce a file that plays back wrong instead of erroring. Sources whose aspect differs from the canvas are letterboxed or pillarboxed, never stretched, and `render.py` prints a note when the EDL mixes orientations. If you see that note, decide deliberately: pick the canvas that matches the majority, or crop the odd one out.

Sources with no audio track (B-roll, screen captures, exported animations) get a generated silent track so they can be mixed into a talking-head edit freely. Worth asking the user which delivery format matters before the final render.

## EDL format

```json
{
  "version": 1,
  "sources": {"C0103": "/abs/path/C0103.MP4", "C0108": "/abs/path/C0108.MP4"},
  "ranges": [
    {"source": "C0103", "start": 2.42, "end": 6.85,
     "speed": 1.0, "crop": {"x": 0, "y": 0, "width": 1920, "height": 1080},
     "audio_gain_db": -2.0, "transition": {"type": "cut"},
     "beat": "HOOK", "quote": "...", "reason": "Cleanest delivery, stops before slip at 38.46."},
    {"source": "C0108", "start": 14.30, "end": 28.90,
     "beat": "SOLUTION", "quote": "...", "reason": "Only take without the false start."}
  ],
  "grade": "auto",
  "output": {"width": 1920, "height": 1080, "fps": 30},
  "subtitle_style": {"max_chars": 20},
  "overlays": [
    {"file": "animations/slot_1/render.mp4", "start_in_output": 0.0, "duration": 5.0}
  ],
  "audio_tracks": [
    {"file": "audio/music.wav", "source_start": 3.0,
     "start_in_output": 0.0, "duration": 20.0, "gain_db": -14.0}
  ],
  "subtitles": "master.srt",
  "total_duration_s": 87.4
}
```

`grade` is `"auto"` (default, per-segment analysis), a preset name, or a raw ffmpeg filter. `output` is optional — omit it to inherit the first source's orientation and frame rate. Range `speed` is 0.25–4.0 and changes both image, audio, subtitle timing, and output duration. `crop` is validated against the source dimensions; `audio_gain_db` and `mute` are baked into the segment. `audio_tracks` independently trim, place, and mix music or narration. `subtitle_style` is optional — omit it to let the script of the transcript pick the font, chunking and case. `overlays` are rendered animation clips. `subtitles` is optional and applied LAST. `transition` accepts `{ "type": "cut" }` or `{ "type": "crossfade", "duration": 0.25 }`; the latter overlaps video and audio and reduces total duration by its bounded 0.05–2.0 second duration. Unsupported transitions fail preflight instead of silently degrading.

All relative paths are resolved from the directory containing `edl.json`. Since
the normal EDL lives at `<videos_dir>/edit/edl.json`, use `animations/...` and
`master.srt` rather than prefixing those paths with another `edit/`.

`validate_edl.py` refuses structural errors. A deliberately long reaction or
ambience tail may acknowledge only the padding finding with
`"accept": ["cut_padding"]`; source overruns, cuts inside words, and outputs
outside `edit/` can never be accepted away.

Every source used by a range requires a matching transcript by default. A
genuinely untranscribed visual/B-roll segment must declare the decision at the
EDL root with `"allow_untranscribed": true`; this produces a visible warning
and permits subtitle generation to skip only those segments. When
`sources.json` exists, EDL IDs, paths, and fingerprints must match it.

## Memory — `project.md`

Append one section per session at `<edit>/project.md`:

```markdown
## Session N — YYYY-MM-DD

**Strategy:** one paragraph describing the approach
**Decisions:** take choices, cuts, grades, animations + why
**Reasoning log:** one-line rationale for non-obvious decisions
**Outstanding:** deferred items
```

On startup, read `project.md` if it exists and summarize the last session in one sentence before asking whether to continue.

## Anti-patterns

Things that consistently fail regardless of style:

- **Hierarchical pre-computed codec formats** with USABILITY / tone tags / shot layers. Over-engineering. Derive from the transcript at decision time.
- **Hand-tuned moment-scoring functions.** The LLM picks better than any heuristic you'll write.
- **Whisper SRT / phrase-level output.** Loses sub-second gap data. Always word-level verbatim.
- **Running Whisper locally on CPU.** Slow and it normalizes fillers. Use hosted Scribe.
- **Burning subtitles into base before compositing overlays.** Overlays hide them. (Hard Rule 1.)
- **Single-pass filtergraph when you have overlays.** Double re-encodes. Use per-segment extract → concat.
- **Linear animation easing.** Looks robotic. Always cubic.
- **Hard audio cuts at segment boundaries.** Audible pops. (Hard Rule 3.)
- **Typing text centered on the partial string.** Text slides left as it grows.
- **Sequential sub-agents for multiple animations.** Always parallel.
- **Editing before confirming the strategy.** Never.
- **Re-transcribing cached sources.** Immutable outputs of immutable inputs.
- **Assuming what kind of video it is.** Look first, ask second, edit last.

<!-- nu-skill-execution-contract:v1 -->

## Verification

- Confirm every required deliverable is present, non-empty, and matches its declared format or schema.
- Check referenced paths, commands, and claims against the captured evidence.
- Distinguish dry-run, mock, sandbox, and live evidence; record commands and exit status when execution occurs.
- Do not mark the task complete while required evidence or review remains missing.
