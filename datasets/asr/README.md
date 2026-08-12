# Multilingual ASR regression dataset contract

`video-use asr-regression` can turn ASR comparison output into a release gate.
Two independently auditable reference tiers are supported:

- `kind: human_ground_truth` is transcribed independently by at least two
  project annotators and adjudicated. It is required by
  `--require-human-ground-truth`.
- `kind: validated_corpus_ground_truth` is a public corpus whose native-speaker
  recordings were independently checked against their prompted text. It must
  record the immutable dataset revision and published validation protocol, and
  is accepted by `--require-verified-ground-truth`.

Model consensus and language-only review are useful for exploration; they are
not ground truth and cannot satisfy either strict gate.

## Required preparation

1. Use media that can legally be retained and redistributed for regression.
2. Cut short, immutable clips and record a SHA-256 for each clip.
3. Have two listeners who understand each clip's language transcribe it
   independently while listening to the audio. Resolve disagreements with a
   third adjudication pass.
4. Record the source URI, license, consent/provenance note, annotator count, and
   adjudication date in the reference file.
5. Mark every clip with `speech_origin: human`, its language, and one or more
   conditions: `clean`, `noise`, `music`, `multi_speaker`, `long_pause`, or
   `overlap_speech`.
   Multi-speaker clips require `speaker_count >= 2`; long-pause clips require
   `longest_pause_s >= 0.4`. Overlap clips require `speaker_count >= 2`,
   `overlap_s >= 0.3`, and `text_alternatives` containing the reverse speaker
   order. Their CER is the minimum over the declared valid orders.
6. Name generated transcript JSON files with the same clip IDs used in
   `clips`. Keep the media and transcripts outside Git when their license or
   consent does not permit redistribution.

Validate a candidate run:

```bash
video-use asr-regression \
  --transcripts /data/asr-run/transcripts \
  --media /data/asr-multilingual/media \
  --reference /data/asr-multilingual/reference.json \
  --gate --require-human-ground-truth \
  --require-languages ko,ja,zh \
  --require-conditions clean,noise,music,multi_speaker,long_pause,overlap_speech \
  --max-cer 0.15 --max-clip-cer 0.25 --max-language-cer 0.20 \
  --max-condition-cer 0.25 \
  --max-repetition 0.25 --min-scored 10 \
  --min-gap-db 1.0 --min-gaps-total 10 --min-auto-gaps-total 1 \
  --min-onset-db 0.0 --min-coverage 0.20 \
  --json /data/asr-run/report.json
```

For a validated corpus benchmark, replace `--require-human-ground-truth` with
`--require-verified-ground-truth`. The corpus `_about` object must include
`source_dataset`, `dataset_revision`, `validation_protocol_uri`,
`native_recordings_per_sentence`, and `independent_validation: true`.
Unmodified clips use `confidence: corpus_validated`; deterministic acoustic
variants use `confidence: corpus_validated_derived` and must declare their exact
`transformation`. This prevents augmented media from being misrepresented as
an untouched recording.

The gate reads and hashes the matching media file for every reference clip.
It fails on missing provenance fields, a media SHA-256 mismatch, absent
media-backed signal metrics, weak gap/onset contrast, insufficient cut
candidates, no individually qualified auto-cut gap, low speech coverage,
synthetic speech, or missing language and
recording-condition coverage. It checks aggregate, worst-clip, and per-language
CER so a strong language cannot hide a severe regression in another. Renaming a different clip to a known ID is
therefore not enough to satisfy the regression contract.

Compare fresh repeated runs after each constituent report passes:

```bash
video-use asr-stability --profile release \
  --run baseline /data/baseline/report.json /data/baseline/transcripts \
  --run repeat-2 /data/repeat-2/report.json /data/repeat-2/transcripts \
  --run repeat-3 /data/repeat-3/report.json /data/repeat-3/transcripts \
  --json /data/stability-report.json
```

The release gate additionally requires three independently identified runs,
identical clip sets, and at least 18 common clips; duplicated report/transcript
trees fail. Its quality thresholds require 75% normalized lexical identity,
100% cut topology identity, at most 0.5 percentage points of mean-CER drift,
and at most four points of per-clip drift. The default stability gate requires
70% normalized lexical identity, 100% cut
topology identity, at most one percentage point of mean-CER drift, at most five
points of per-clip CER drift, and passing quality gates in every run. It also
records provider duration, latency, retries, timestamp repairs, and cost only
when the provider actually returns it.

[`korean_reference.example.json`](./korean_reference.example.json) is a schema
example containing original text only; it is not a scored dataset. The earlier
2026-08-11 pilot remains a reviewed/model-consensus reference and deliberately
cannot pass `--require-human-ground-truth`.
