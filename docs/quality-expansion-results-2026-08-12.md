# ASR quality expansion results — 2026-08-12

## Outcome

The expanded quality route passed the strict 90-clip release gate. Mean CER was
2.70%, the worst clip was 22.78%, and every language and acoustic-condition
mean stayed below its independent threshold. The route produced 349 editable
gaps, including 114 that independently qualified for automatic cuts.

The experiment used actual Hosted ElevenLabs Scribe requests, actual WhisperX
language inference, and actual Qwen3 ForcedAligner inference. Synthetic ASR
outputs were not used.

## Corpus design and rights

The corpus contains 30 clips each in Japanese, Mandarin Chinese, and Korean.
Each language has five clips in each of six conditions:

- clean human speech;
- speech mixed with real ESC-10 environmental recordings;
- speech mixed with a real public-domain music recording;
- two utterances separated by 0.5–1.3 seconds of silence;
- sequential male/female speakers; and
- male/female speech with 0.4–1.2 seconds of real waveform overlap.

Speech comes from the immutable FLEURS revision
`70bb2e84b976b7e960aa89f1c648e09c59f894dd` under CC BY 4.0. Environmental
recordings are only from the ESC-10 CC BY subset at revision
`33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6`. The music bed is the Wikimedia
Commons public-domain recording `Air (Bach).ogg`. Every derived clip records
all input hashes, output hash, SNR or temporal transform, source URI, and
license/provenance.

The final dataset contains 90 media files, 135 selected human source files, 90
transformation receipts, and no provenance/hash validation findings. Its media
tree identity is
`f017d30906c98988f962667056abf603d1948b23be9048b55d2525516353fc51`.

## Failures found and fixes made

The first 90-clip run exposed a Hosted API resilience bug. Six concurrent
requests triggered `429 system_busy`, and one transient response aborted the
whole batch. Scribe now retries 408/409/429/5xx responses up to five attempts,
honors `Retry-After`, applies staggered exponential backoff, and records retry
telemetry. Every successful provider result is immediately checkpointed with
the source fingerprint and language, so a later failure cannot cause paid work
to be repeated. The successful runs used three Hosted workers and required no
retries.

The next run exposed a Qwen final-token timestamp of `25.840–25.840s`. The
repair now allocates at most 40ms from the audio tail or predecessor when no
successor exists, while retaining the fail-closed monotonic timestamp gate.

Further full-corpus analysis found three quality defects:

1. Scribe audio-event labels such as `[神秘的音乐]` were entering the lexical
   transcript and forced alignment. Events remain in the original provider
   checkpoint but are excluded from lexical alignment and CER.
2. The old quality route left Korean on WhisperX. It omitted an entire speaker
   in three difficult clips (51.0%, 50.6%, and 52.0% CER). On the ten Korean
   multi-speaker/overlap clips, direct Scribe achieved 0.75% mean CER and 5.0%
   worst-clip CER. Combining that text with Qwen alignment produced 50 gaps and
   22 auto-qualified gaps, compared with direct Scribe's 21 and 1. The quality
   route therefore now uses Hosted text plus Qwen alignment for JA, ZH, and KO.
3. Some FLEURS prompts contain a native-script name plus its Latin spelling in
   parentheses, although the name is spoken only once. Alternatives are now
   generated only from those source-declared parenthetical Latin glosses.
   Ordinary acronyms and non-parenthetical Latin text are never removed.

A separate Hosted batch with `--language ko` also exposed an uninitialized
auto-route flag in the Scribe CLI path; this is fixed and regression-tested.

## Quality progression

| Stage | Mean CER | Worst clip | JA | KO | ZH | Gate |
|---|---:|---:|---:|---:|---:|---:|
| Initial expanded route | 7.70% | 52.00% | 4.65% | 8.12% | 10.29% | Fail |
| Audio-event filtering | 6.60% | 52.00% | 3.58% | 8.12% | 8.08% | Fail |
| Hosted KO + Qwen alignment | 4.50% | 40.00% | 3.58% | 1.85% | 8.08% | Fail |
| Source-grounded orthographic alternatives | **2.70%** | **22.78%** | **3.58%** | **1.49%** | **3.00%** | **Pass** |

The final strict thresholds were mean CER 15%, per-clip CER 25%, per-language
CER 20%, and per-condition CER 25%. Signal gates required at least 30 review
gaps, three auto-qualified gaps, positive onset/gap contrast, 20% speech
coverage, and complete language/condition provenance.

## Final condition results

| Language | Clean | Noise | Music | Long pause | Multi-speaker | Overlap |
|---|---:|---:|---:|---:|---:|---:|
| Japanese | 2.94% | 3.03% | 1.78% | 4.49% | 3.19% | 6.07% |
| Korean | 1.09% | **0.00%** | 1.54% | 4.84% | **0.18%** | 1.32% |
| Mandarin Chinese | 2.02% | 4.68% | 0.71% | 3.57% | 4.12% | 2.92% |
| All languages | 2.02% | 2.57% | 1.34% | 4.30% | 2.49% | 3.44% |

The worst remaining clip is Japanese overlap speech at 22.78%, within the 25%
limit. Aggregate onset contrast was 1.367dB, gap contrast 16.37dB, speech
coverage 76.2%, and repetition 2.2%. There were 3,690 aligned words, 349 gaps,
114 auto gaps, and 235 review gaps. A few single-utterance clips legitimately
contained no internal 300ms gap; the corpus-level editability signal remained
strong.

The SNR rows use different utterances and different environmental recordings,
so they are not a controlled dose-response curve. They should not be used to
claim that one SNR is inherently easier. They do show the expected operational
trend that low-SNR beds reduce usable gap contrast: 3dB music/noise produced no
auto-qualified gaps in this sample.

## Three-run stability

The stability subset chose the highest-CER clip in every language-condition
stratum (18 clips) and issued two additional fresh Hosted+Qwen runs. All three
strict subset gates passed.

| Metric | Baseline | Run 2 | Run 3 |
|---|---:|---:|---:|
| Mean CER | 7.80% | 7.60% | 7.30% |
| Worst clip CER | 22.78% | 21.52% | 20.25% |
| Total gaps | 75 | 75 | 75 |
| Auto gaps | 27 | 27 | 27 |
| Route wall time | 101.1s | 44.2s | 48.0s |

Thirteen of 18 clips (72.22%) had identical normalized lexical text across all
three calls. Mean CER varied by only 0.5 percentage points, and the largest
single-clip range was 3.63 points. All 18 clips had identical review/automatic
gap topology, so cut-topology stability was 100%. The executable stability gate
requires at least 70% exact lexical stability, 100% cut stability, at most a
1-point mean-CER range, and at most a 5-point per-clip range; it passed.

Exact caption wording is still nondeterministic for 27.78% of this deliberately
hard subset. Production should therefore retain the accepted transcript cache
instead of re-calling Hosted ASR after editorial approval. Cut decisions were
stable despite the lexical variations.

## Latency and billing evidence

The final 90 provider checkpoints record 1,722.19 submitted audio seconds and
134.527 cumulative request seconds; the slowest individual successful request
was 2.633s. The two additional stability runs each submitted 348.97 seconds.
Across retained successful evidence there were 126 Hosted calls and 2,420.13
submitted audio seconds (40.34 minutes), with zero retries in the successful
runs. The first pre-checkpoint aborted run also issued requests, but its exact
successful-call count is not recoverable; its one observed 429 is retained in
the failed experiment snapshot.

ElevenLabs returned neither exact monetary cost nor request IDs for these
responses. `actual_cost` therefore remains `null` with status
`not_returned_by_provider`; the report does not fabricate a price estimate.

## Implementation validation

The complete release gate passed 313 non-E2E tests and 62 real-FFmpeg E2E
tests, with 57.10% coverage against a 51% floor. After the two reusable quality
commands were exposed through the public CLI, a second clean-wheel gate rebuilt
the package, re-ran all 313 non-E2E tests, imported both modules from the
installed wheel, and executed `asr-quality-expansion --help` and
`asr-stability --help`. That supplemental gate also passed. The final wheel is
171,540 bytes with SHA-256
`e0e5cb6ccdfbd646215fdaceb1bcf29ca0c73991b4a39e0a6eaca4d58da65103`.

## Acceptance and remaining risk

The expanded quality route is accepted for production-quality JA/ZH/KO text
and cut generation. The strict full-corpus gate and the three-run stability
gate both pass. Remaining operator review should prioritize the Japanese
overlap clip, long-pause clips above 14% CER, and low-SNR material with no
automatic gap. The 72.22% exact-text repeatability result also makes transcript
pinning part of the production contract, even though cut topology was fully
stable.

All complete, failed, and stability experiment directories are retained as
immutable SHA-256-verified NAS snapshots below
`/mnt/newunivers-sdb/nu-video-use/experiments`.
