"""Shared normalization rules for ASR providers and local workers."""

from __future__ import annotations

import math
import unicodedata

LANGUAGE_ALIASES = {
    "chi": "zh",
    "cmn": "zh",
    "deu": "de",
    "eng": "en",
    "fra": "fr",
    "fre": "fr",
    "ger": "de",
    "ita": "it",
    "jpn": "ja",
    "kor": "ko",
    "por": "pt",
    "rus": "ru",
    "spa": "es",
    "tha": "th",
    "zho": "zh",
}


def canonical_language_code(value: object) -> str | None:
    """Return a stable lower-case language code for routing and comparison.

    Providers use a mix of ISO-639-1, ISO-639-2/3, and regional tags. The
    editing pipeline only routes on the primary language, so regional tags are
    intentionally reduced while three-letter languages without a two-letter
    equivalent (for example ``yue``) remain intact.
    """
    if not isinstance(value, str) or not value.strip():
        return None
    normalized = value.strip().casefold().replace("_", "-")
    primary = normalized.split("-", 1)[0]
    return LANGUAGE_ALIASES.get(primary, primary)


def normalize_transcript_language(payload: dict) -> str | None:
    """Canonicalize ``language_code`` while retaining the provider value."""
    raw = payload.get("language_code")
    canonical = canonical_language_code(raw)
    if canonical is None:
        return None
    if raw != canonical:
        engine = payload.setdefault("_engine", {})
        if isinstance(engine, dict):
            engine.setdefault("provider_language_code", raw)
    payload["language_code"] = canonical
    return canonical


_OPENING_PUNCTUATION = frozenset("([{<«‘“‹〈《「『【〔〖〘〚﹙﹛﹝（［｛｟｢")


def _zero_width_punctuation(entry: object) -> bool:
    """Return whether *entry* is a provider punctuation token with no span."""
    if not isinstance(entry, dict) or entry.get("type", "word") != "word":
        return False
    text = entry.get("text")
    if not isinstance(text, str) or not text.strip():
        return False
    try:
        start = float(entry["start"])
        end = float(entry["end"])
    except (KeyError, TypeError, ValueError):
        return False
    characters = [character for character in text if not character.isspace()]
    return (
        math.isfinite(start)
        and math.isfinite(end)
        and end <= start
        and bool(characters)
        and all(unicodedata.category(character).startswith("P") for character in characters)
    )


def normalize_zero_width_punctuation(payload: dict) -> int:
    """Merge zero-duration provider punctuation into an adjacent timed word.

    ElevenLabs Scribe can emit Japanese quote marks and sentence punctuation as
    ``type=word`` entries whose start and end are identical. Those entries are
    unsafe cut anchors, but dropping them changes the visible transcript. This
    normalization attaches opening punctuation to the next timed word and all
    other punctuation to the previous timed word.
    """
    raw_words = payload.get("words")
    if not isinstance(raw_words, list):
        return 0

    normalized: list[object] = []
    pending_prefix = ""
    repairs = 0
    for raw_entry in raw_words:
        if _zero_width_punctuation(raw_entry):
            text = str(raw_entry.get("text", ""))
            stripped = text.strip()
            if stripped and stripped[0] in _OPENING_PUNCTUATION:
                pending_prefix += text
            else:
                target = next(
                    (
                        entry
                        for entry in reversed(normalized)
                        if isinstance(entry, dict) and entry.get("type", "word") == "word"
                    ),
                    None,
                )
                if target is None:
                    pending_prefix += text
                else:
                    target["text"] = str(target.get("text", "")) + text
            repairs += 1
            continue

        entry = dict(raw_entry) if isinstance(raw_entry, dict) else raw_entry
        if (
            pending_prefix
            and isinstance(entry, dict)
            and entry.get("type", "word") == "word"
        ):
            entry["text"] = pending_prefix + str(entry.get("text", ""))
            pending_prefix = ""
        normalized.append(entry)

    if pending_prefix:
        target = next(
            (
                entry
                for entry in reversed(normalized)
                if isinstance(entry, dict) and entry.get("type", "word") == "word"
            ),
            None,
        )
        if target is not None:
            target["text"] = str(target.get("text", "")) + pending_prefix

    payload["words"] = normalized
    if repairs:
        engine = payload.setdefault("_engine", {})
        if isinstance(engine, dict):
            engine["zero_width_punctuation_repairs"] = repairs
    return repairs


def validate_word_timestamps(
    payload: dict,
    context: str,
    *,
    require_words: bool = False,
) -> list[dict]:
    """Validate provider word anchors after contract normalization."""
    raw_words = payload.get("words", [])
    if not isinstance(raw_words, list):
        raise RuntimeError(f"{context}: transcript words must be a list")
    words = [
        word
        for word in raw_words
        if isinstance(word, dict) and word.get("type", "word") == "word"
    ]
    if require_words and not words:
        raise RuntimeError(f"{context}: no word-level timestamps were produced")
    previous_start = -math.inf
    for index, word in enumerate(words):
        try:
            start = float(word["start"])
            end = float(word["end"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(
                f"{context}: word {index} has missing/non-numeric timestamps"
            ) from exc
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
            raise RuntimeError(
                f"{context}: word {index} has unsafe timestamps {start:.6f}-{end:.6f}"
            )
        if start + 1e-6 < previous_start:
            raise RuntimeError(f"{context}: word timestamps are not monotonic at {index}")
        previous_start = start
    return words
