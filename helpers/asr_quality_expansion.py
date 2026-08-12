"""Build the reproducible 90-clip JA/ZH/KO ASR quality expansion corpus.

The builder uses immutable FLEURS test archives for human speech, CC-BY
ESC-10 recordings for environmental noise, and a public-domain Wikimedia
Commons music recording.  It retains selected originals, transformation
receipts, attribution, hashes, and a strict ASR reference in one directory.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import re
import shutil
import tarfile
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

try:
    from asr_dataset import (
        concatenate,
        mix_recorded_background,
        normalize,
        overlap_speech,
        sha256_file,
    )
except ImportError:
    from helpers.asr_dataset import (
        concatenate,
        mix_recorded_background,
        normalize,
        overlap_speech,
        sha256_file,
    )

FLEURS_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
FLEURS_CONFIGS = {"ja": "ja_jp", "zh": "cmn_hans_cn", "ko": "ko_kr"}
ESC10_REVISION = "33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6"
ESC10_NOISE = (
    ("1-100032-A-0.wav", "dog"),
    ("1-116765-A-41.wav", "chainsaw"),
    ("1-17150-A-12.wav", "crackling_fire"),
    ("1-172649-A-40.wav", "helicopter"),
    ("1-17367-A-10.wav", "rain"),
)
MUSIC_FILENAME = "Air_(Bach).ogg"
MUSIC_URL = (
    "https://upload.wikimedia.org/wikipedia/commons/1/1e/"
    "Air_%28Bach%29.ogg"
)
USER_AGENT = "nu-video-use-quality-expansion/1.0"


@dataclass(frozen=True)
class FleursRow:
    prompt_id: str
    filename: str
    raw_text: str
    text: str
    num_samples: int
    gender: str


def text_variants(row: FleursRow) -> list[str]:
    """Allow omission of source-provided parenthetical Latin glosses.

    FLEURS prompts sometimes show a native-script transliteration followed by
    the original Latin spelling in parentheses.  The recording speaks the
    name once; either written form is acoustically valid.  Only parenthetical
    spans present in the source prompt qualify for this normalization.
    """
    variants = [row.text]
    for match in re.finditer(r"[（(]([^()（）]+)[）)]", row.raw_text):
        gloss = match.group(1)
        if not any(character.isascii() and character.isalpha() for character in gloss):
            continue
        normalized = " ".join(
            "".join(
                character if character.isalnum() else " "
                for character in gloss.casefold()
            ).split()
        )
        if not normalized:
            continue
        for current in list(variants):
            without = re.sub(
                re.escape(normalized), "", current, flags=re.IGNORECASE
            ).strip()
            without = re.sub(r"\s+", " ", without)
            if without and without != current and without not in variants:
                variants.append(without)
    return variants


def combined_text_fields(
    rows: list[FleursRow],
    *,
    allow_reverse_order: bool = False,
) -> dict:
    combinations = list(itertools.product(*(text_variants(row) for row in rows)))
    texts = [" ".join(parts) for parts in combinations]
    if allow_reverse_order:
        texts.extend(" ".join(reversed(parts)) for parts in combinations)
    primary = texts[0]
    alternatives = list(dict.fromkeys(text for text in texts[1:] if text != primary))
    result = {"text": primary}
    if alternatives:
        result["text_alternatives"] = alternatives
    return result


def _download(url: str, output: Path) -> Path:
    if output.exists() and output.stat().st_size:
        return output
    output.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            with temporary.open("wb") as handle:
                shutil.copyfileobj(response, handle, length=1024 * 1024)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def read_fleurs_rows(path: Path) -> list[FleursRow]:
    rows = []
    with path.open(encoding="utf-8", newline="") as handle:
        for values in csv.reader(handle, delimiter="\t"):
            if len(values) < 7:
                continue
            rows.append(FleursRow(
                prompt_id=values[0],
                filename=values[1],
                raw_text=values[2],
                text=values[3],
                num_samples=int(values[5]),
                gender=values[6].strip().upper(),
            ))
    return rows


def select_rows(rows: list[FleursRow]) -> tuple[list[FleursRow], list[FleursRow], list[FleursRow]]:
    """Select 25 single/pause rows plus ten male/female pairs without prompt reuse."""
    singles: list[FleursRow] = []
    used_prompts: set[str] = set()
    for row in rows:
        if row.prompt_id in used_prompts:
            continue
        singles.append(row)
        used_prompts.add(row.prompt_id)
        if len(singles) == 25:
            break
    males: list[FleursRow] = []
    females: list[FleursRow] = []
    for row in rows:
        if row.prompt_id in used_prompts:
            continue
        target = males if row.gender == "MALE" else females if row.gender == "FEMALE" else None
        if target is None or len(target) >= 10:
            continue
        target.append(row)
        used_prompts.add(row.prompt_id)
        if len(males) == len(females) == 10:
            break
    if len(singles) != 25 or len(males) != 10 or len(females) != 10:
        raise ValueError("FLEURS test split lacks the required unique/gender-balanced rows")
    return singles, males, females


def _extract_selected(archive: Path, rows: list[FleursRow], output: Path) -> dict[str, Path]:
    wanted = {row.filename for row in rows}
    extracted: dict[str, Path] = {}
    output.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as source:
        for member in source:
            filename = Path(member.name).name
            if filename not in wanted or not member.isfile():
                continue
            handle = source.extractfile(member)
            if handle is None:
                continue
            target = output / filename
            with target.open("wb") as destination:
                shutil.copyfileobj(handle, destination)
            extracted[filename] = target
    missing = sorted(wanted - extracted.keys())
    if missing:
        raise RuntimeError(f"missing selected FLEURS archive members: {', '.join(missing)}")
    return extracted


def _json_write(path: Path, payload: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _fleurs_urls(config: str) -> tuple[str, str]:
    root = (
        "https://huggingface.co/datasets/google/fleurs/resolve/"
        f"{FLEURS_REVISION}/data/{config}"
    )
    return f"{root}/test.tsv?download=true", f"{root}/audio/test.tar.gz?download=true"


def _base_entry(language: str, rows: list[FleursRow], media: Path) -> dict:
    config = FLEURS_CONFIGS[language]
    return {
        "confidence": "corpus_validated_derived",
        "source_uri": (
            "https://huggingface.co/datasets/google/fleurs/tree/"
            f"{FLEURS_REVISION}/data/{config}"
        ),
        "media_sha256": sha256_file(media),
        "consent_or_provenance": (
            f"FLEURS {config} test human recording(s), CC BY 4.0; "
            "deterministic local acoustic transform"
        ),
        "speech_origin": "human",
        "language": language,
        "corpus_clip_ids": [f"{config}/test/{row.filename}" for row in rows],
        "speaker_genders": [row.gender.casefold() for row in rows],
    }


def build(output: Path, cache: Path) -> dict:
    media_dir = output / "media"
    source_dir = output / "source"
    receipts_dir = output / "receipts"
    for directory in (media_dir, source_dir, receipts_dir):
        directory.mkdir(parents=True, exist_ok=True)

    noise_sources = []
    for filename, category in ESC10_NOISE:
        url = (
            "https://raw.githubusercontent.com/karolpiczak/ESC-50/"
            f"{ESC10_REVISION}/audio/{filename}"
        )
        path = _download(url, source_dir / "esc10" / filename)
        noise_sources.append((path, category, url))
    esc_license_url = (
        "https://raw.githubusercontent.com/karolpiczak/ESC-50/"
        f"{ESC10_REVISION}/LICENSE"
    )
    _download(esc_license_url, source_dir / "esc10" / "LICENSE")
    music = _download(MUSIC_URL, source_dir / "music" / MUSIC_FILENAME)

    clips: dict[str, dict] = {}
    source_assets: list[dict] = []
    all_receipts: list[dict] = []
    snrs = [15.0, 12.0, 9.0, 6.0, 3.0]
    pauses = [0.5, 0.7, 0.9, 1.1, 1.3]
    overlaps = [0.4, 0.6, 0.8, 1.0, 1.2]

    for language, config in FLEURS_CONFIGS.items():
        tsv_url, archive_url = _fleurs_urls(config)
        tsv = _download(tsv_url, cache / f"{config}-test.tsv")
        archive = _download(archive_url, cache / f"{config}-test.tar.gz")
        singles, males, females = select_rows(read_fleurs_rows(tsv))
        selected = [*singles, *males, *females]
        sources = _extract_selected(
            archive,
            selected,
            source_dir / "fleurs" / config,
        )
        source_assets.append({
            "kind": "human_speech",
            "dataset": "google/fleurs",
            "config": config,
            "revision": FLEURS_REVISION,
            "license": "CC BY 4.0",
            "source_uri": archive_url,
            "archive_sha256": sha256_file(archive),
            "selected_files": len(selected),
        })

        def save(clip_id: str, receipt: dict, entry: dict) -> None:
            _json_write(receipts_dir / f"{clip_id}.json", receipt)
            clips[clip_id] = entry
            all_receipts.append(receipt)

        for index, row in enumerate(singles[:5], 1):
            clip_id = f"{language}_clean_{index:02d}"
            target = media_dir / f"{clip_id}.wav"
            receipt = normalize(sources[row.filename], target)
            entry = _base_entry(language, [row], target)
            entry.update({
                **combined_text_fields([row]),
                "confidence": "corpus_validated",
                "conditions": ["clean"],
                "transformation": "16 kHz mono PCM normalization only",
            })
            save(clip_id, receipt, entry)

        for index, (row, background) in enumerate(
            zip(singles[5:10], noise_sources, strict=True), 1
        ):
            clip_id = f"{language}_noise_{index:02d}"
            target = media_dir / f"{clip_id}.wav"
            noise, category, url = background
            receipt = mix_recorded_background(
                sources[row.filename], noise, target,
                snr_db=snrs[index - 1],
                offset_s=(index - 1) * 0.37,
                background_role="environmental_noise",
            )
            entry = _base_entry(language, [row], target)
            entry.update({
                **combined_text_fields([row]),
                "conditions": ["noise"],
                "background_source_uri": url,
                "background_license": "CC BY 3.0 (ESC-10 subset)",
                "background_category": category,
                "target_snr_db": snrs[index - 1],
                "transformation": (
                    "16 kHz mono PCM mixed with a real ESC-10 environmental "
                    f"recording at {snrs[index - 1]:g} dB full-clip SNR"
                ),
            })
            save(clip_id, receipt, entry)

        for index, row in enumerate(singles[10:15], 1):
            clip_id = f"{language}_music_{index:02d}"
            target = media_dir / f"{clip_id}.wav"
            receipt = mix_recorded_background(
                sources[row.filename], music, target,
                snr_db=snrs[index - 1],
                offset_s=(index - 1) * 7.0,
                background_role="music",
            )
            entry = _base_entry(language, [row], target)
            entry.update({
                **combined_text_fields([row]),
                "conditions": ["music"],
                "background_source_uri": MUSIC_URL,
                "background_license": "Public domain",
                "target_snr_db": snrs[index - 1],
                "transformation": (
                    "16 kHz mono PCM mixed with the real public-domain Air "
                    f"(Bach) cylinder recording at {snrs[index - 1]:g} dB full-clip SNR"
                ),
            })
            save(clip_id, receipt, entry)

        for index in range(5):
            pair = singles[15 + index * 2:17 + index * 2]
            clip_id = f"{language}_long_pause_{index + 1:02d}"
            target = media_dir / f"{clip_id}.wav"
            receipt = concatenate(
                [sources[row.filename] for row in pair],
                target,
                silence_s=pauses[index],
            )
            entry = _base_entry(language, pair, target)
            entry.update({
                **combined_text_fields(pair),
                "conditions": ["long_pause"],
                "longest_pause_s": pauses[index],
                "transformation": (
                    "16 kHz mono PCM concatenation with exactly "
                    f"{pauses[index]:g} seconds of digital silence"
                ),
            })
            save(clip_id, receipt, entry)

        pairs = list(zip(males, females, strict=True))
        for index, pair in enumerate(pairs[:5], 1):
            clip_id = f"{language}_multi_speaker_{index:02d}"
            target = media_dir / f"{clip_id}.wav"
            receipt = concatenate(
                [sources[row.filename] for row in pair], target, silence_s=0.35
            )
            entry = _base_entry(language, list(pair), target)
            entry.update({
                **combined_text_fields(list(pair)),
                "conditions": ["multi_speaker"],
                "speaker_count": 2,
                "transformation": (
                    "16 kHz mono PCM sequential concatenation of one male and "
                    "one female FLEURS recording with 0.35 seconds of silence"
                ),
            })
            save(clip_id, receipt, entry)

        for index, pair in enumerate(pairs[5:10], 1):
            clip_id = f"{language}_overlap_speech_{index:02d}"
            target = media_dir / f"{clip_id}.wav"
            receipt = overlap_speech(
                [sources[row.filename] for row in pair],
                target,
                overlap_s=overlaps[index - 1],
            )
            entry = _base_entry(language, list(pair), target)
            entry.update({
                **combined_text_fields(list(pair), allow_reverse_order=True),
                "conditions": ["overlap_speech"],
                "speaker_count": 2,
                "overlap_s": overlaps[index - 1],
                "transformation": (
                    "16 kHz mono PCM waveform mix of one male and one female "
                    f"FLEURS recording with exactly {overlaps[index - 1]:g} "
                    "seconds of simultaneous speech"
                ),
            })
            save(clip_id, receipt, entry)

    source_assets.extend([
        {
            "kind": "environmental_noise",
            "dataset": "ESC-10 subset of ESC-50",
            "revision": ESC10_REVISION,
            "license": "CC BY 3.0",
            "license_uri": "https://github.com/karolpiczak/ESC-50/blob/master/LICENSE",
            "files": [
                {
                    "filename": path.name,
                    "category": category,
                    "source_uri": url,
                    "sha256": sha256_file(path),
                }
                for path, category, url in noise_sources
            ],
        },
        {
            "kind": "music",
            "title": "Air (Bach)",
            "source_uri": MUSIC_URL,
            "metadata_uri": "https://commons.wikimedia.org/wiki/File:Air_(Bach).ogg",
            "license": "Public domain",
            "sha256": sha256_file(music),
        },
    ])
    reference = {
        "_about": {
            "kind": "validated_corpus_ground_truth",
            "language": "multilingual",
            "license": "CC BY 4.0 speech; CC BY 3.0 ESC-10; public-domain music",
            "source_dataset": "google/fleurs",
            "dataset_revision": FLEURS_REVISION,
            "validation_protocol_uri": "https://arxiv.org/abs/2205.12446",
            "native_recordings_per_sentence": 3,
            "independent_validation": True,
            "created_at": "2026-08-12",
            "notes": (
                "90 clips: five clips for each of six conditions in each of "
                "Japanese, Mandarin Chinese, and Korean. All speech is human."
            ),
        },
        "clips": clips,
    }
    _json_write(output / "reference.json", reference)
    _json_write(output / "source-assets.json", source_assets)
    design = {
        "document_type": "nu_video_use_asr_quality_expansion_design",
        "schema_version": "1.0",
        "languages": list(FLEURS_CONFIGS),
        "conditions": [
            "clean", "noise", "music", "long_pause", "multi_speaker", "overlap_speech",
        ],
        "clips_per_language_condition": 5,
        "total_clips": len(clips),
        "noise_and_music_snr_db": snrs,
        "long_pause_s": pauses,
        "overlap_s": overlaps,
        "media_tree_sha256": hashlib.sha256(
            "".join(
                f"{name}:{entry['media_sha256']}\n"
                for name, entry in sorted(clips.items())
            ).encode()
        ).hexdigest(),
        "receipt_count": len(all_receipts),
    }
    _json_write(output / "experiment-design.json", design)
    return design


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.output.resolve(), args.cache.resolve()), indent=2))


if __name__ == "__main__":
    main()
