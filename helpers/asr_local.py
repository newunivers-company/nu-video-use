"""Local word-level ASR that emits the same schema as ElevenLabs Scribe.

Why this exists: `transcribe.py` talks to a hosted API that bills per audio
hour and can run out of quota mid-project. Everything downstream —
`pack_transcripts.py`, the cut selection, `render.py --build-subtitles` —
only ever reads five fields, so any engine that can produce them is a drop-in
replacement:

    {"text": ..., "words": [{"text", "start", "end", "type", "speaker_id"}]}

`type` is one of `word`, `spacing` (the silence between two words) or
`audio_event`. The `spacing` entries are not decoration: `pack_transcripts`
breaks phrases on them, and cut candidates come from those gaps.

Hard Rule 8 forbids phrase-level output, so only engines with genuine
word-level timestamps belong here.

Usage:
    python helpers/asr_local.py <audio_or_video> --model large-v3 --language ko
"""

from __future__ import annotations

import argparse
import ctypes
import glob
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

try:
    from transcript_cache import (
        atomic_write_json,
        attach_cache_metadata,
        cache_status,
        read_transcript,
        source_fingerprint,
        transcription_config,
    )
except ImportError:
    from helpers.transcript_cache import (
        atomic_write_json,
        attach_cache_metadata,
        cache_status,
        read_transcript,
        source_fingerprint,
        transcription_config,
    )


# -------- CUDA runtime discovery --------------------------------------------
#
# CTranslate2 links against libcublas/libcudnn at load time. The pip wheels
# ship them inside site-packages/nvidia/, which is not on the loader path, so
# a plain import fails with "Library libcublas.so.12 is not found" even on a
# perfectly good GPU. Preloading them RTLD_GLOBAL fixes it without requiring
# the caller to export LD_LIBRARY_PATH.

def preload_cuda_libraries() -> list[str]:
    loaded: list[str] = []
    for site in sys.path:
        base = Path(site) / "nvidia"
        if not base.is_dir():
            continue
        for pattern in ("*/lib/libcublas.so*", "*/lib/libcublasLt.so*",
                        "*/lib/libcudnn.so*", "*/lib/libnvrtc.so*"):
            for path in sorted(glob.glob(str(base / pattern))):
                try:
                    ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
                    loaded.append(os.path.basename(path))
                except OSError:
                    pass
    return loaded


# -------- Audio extraction ---------------------------------------------------


def extract_audio(src: Path, dest: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000",
         "-c:a", "pcm_s16le", str(dest)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


# -------- Scribe-shaped output ----------------------------------------------


MIN_GAP = 0.02  # below this a "gap" is just tokenizer noise, not silence


def to_scribe_schema(words: list[dict], full_text: str, language: str | None) -> dict:
    """Interleave `spacing` entries between words, matching Scribe's layout."""
    out: list[dict] = []
    prev_end: float | None = None

    for w in words:
        start, end = float(w["start"]), float(w["end"])
        text = (w["text"] or "").strip()
        if not text:
            continue
        if prev_end is not None and start - prev_end >= MIN_GAP:
            out.append({"text": " ", "start": round(prev_end, 3),
                        "end": round(start, 3), "type": "spacing"})
        entry = {"text": text, "start": round(start, 3), "end": round(end, 3),
                 "type": "word", "speaker_id": w.get("speaker_id")}
        if w.get("probability") is not None:
            entry["logprob"] = round(float(w["probability"]), 4)
        out.append(entry)
        prev_end = end

    return {"language_code": language, "text": full_text.strip(), "words": out}


# -------- faster-whisper engine ---------------------------------------------


def transcribe_faster_whisper(
    audio: Path,
    model_name: str = "large-v3",
    language: str | None = None,
    device: str = "auto",
    compute_type: str = "float16",
    beam_size: int = 5,
    vad: bool = True,
    initial_prompt: str | None = None,
    **_ignored,
) -> tuple[dict, dict]:
    """Return (scribe_schema, run_stats)."""
    from faster_whisper import WhisperModel

    if device == "auto":
        try:
            import ctranslate2
            device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        except Exception:
            device = "cpu"
    if device == "cpu" and compute_type == "float16":
        compute_type = "int8"

    t_load = time.time()
    model = WhisperModel(model_name, device=device, compute_type=compute_type)
    load_s = time.time() - t_load

    t0 = time.time()
    segments, info = model.transcribe(
        str(audio),
        language=language,
        word_timestamps=True,          # Hard Rule 8 — never phrase level
        beam_size=beam_size,
        vad_filter=vad,
        condition_on_previous_text=False,  # stops one hallucination poisoning the rest
        initial_prompt=initial_prompt,
    )

    words: list[dict] = []
    texts: list[str] = []
    for seg in segments:                # generator — consuming it does the work
        texts.append(seg.text)
        for w in (seg.words or []):
            words.append({"text": w.word, "start": w.start, "end": w.end,
                          "probability": w.probability})
    infer_s = time.time() - t0

    payload = to_scribe_schema(words, "".join(texts), language or info.language)
    stats = {
        "engine": "faster-whisper",
        "model": model_name,
        "device": device,
        "compute_type": compute_type,
        "load_s": round(load_s, 2),
        "infer_s": round(infer_s, 2),
        "audio_s": round(info.duration, 2),
        "rtf": round(infer_s / max(info.duration, 1e-6), 3),
        "detected_language": info.language,
        "language_probability": round(info.language_probability, 3),
        "n_words": len(words),
    }
    return payload, stats


# -------- WhisperX engine (out-of-process) ----------------------------------
#
# WhisperX pins torch 2.8, which cannot coexist with the other engines in one
# environment, so it runs in its own interpreter and we talk to it over stdout.
# The cost is a process spawn per file; the benefit is that a session using the
# hosted Scribe path installs nothing at all.

OUT_OF_PROCESS = {
    "whisperx": {
        "worker": "asr_whisperx_worker.py",
        "env_var": "VIDEO_USE_WHISPERX_PYTHON",
        "default_python": Path.home() / "asr-lab/envs/whisperx/bin/python",
        "default_model": "medium",
        "setup": ("uv venv --python 3.12 ~/asr-lab/envs/whisperx\n"
                  "  VIRTUAL_ENV=~/asr-lab/envs/whisperx uv pip install whisperx"),
    },
    "qwen3": {
        "worker": "asr_qwen_worker.py",
        "env_var": "VIDEO_USE_QWEN_PYTHON",
        "default_python": Path.home() / "asr-lab/envs/qwen/bin/python",
        "default_model": "Qwen/Qwen3-ASR-1.7B-hf",
        "setup": ("uv venv --python 3.13 ~/asr-lab/envs/qwen\n"
                  "  VIRTUAL_ENV=~/asr-lab/envs/qwen uv pip install torch "
                  "--torch-backend=cu128\n"
                  "  VIRTUAL_ENV=~/asr-lab/envs/qwen uv pip install "
                  "'transformers>=5.13' accelerate soundfile librosa soynlp nagisa"),
    },
}


def resolve_worker_python(engine: str, explicit: str | None = None) -> Path:
    spec = OUT_OF_PROCESS[engine]
    if explicit:
        p = Path(explicit).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"{engine} interpreter not found: {p}")
        return p
    env = os.environ.get(spec["env_var"])
    if env:
        return resolve_worker_python(engine, env)
    if spec["default_python"].exists():
        return spec["default_python"]
    raise FileNotFoundError(
        f"No {engine} interpreter found. Create one with:\n  {spec['setup']}\n"
        f"or point {spec['env_var']} at an existing one."
    )


def resolve_whisperx_python(explicit: str | None = None) -> Path:
    """Back-compat shim for the original single-engine helper."""
    return resolve_worker_python("whisperx", explicit)


def _run_worker(
    engine: str,
    audio: Path,
    model_name: str | None,
    language: str | None,
    device: str,
    compute_type: str,
    worker_python: str | None,
) -> tuple[dict, dict]:
    """Spawn an out-of-process engine and read its result from a file.

    File handoff rather than stdout: whisperx/pyannote and the HuggingFace
    stack all log progress to stdout, so anything parsed off that stream
    arrives corrupted.
    """
    spec = OUT_OF_PROCESS[engine]
    worker = Path(__file__).resolve().parent / spec["worker"]
    python = resolve_worker_python(engine, worker_python)
    model_name = model_name or spec["default_model"]

    with tempfile.TemporaryDirectory() as td:
        result_path = Path(td) / "result.json"
        cmd = [str(python), str(worker), str(audio), "--out", str(result_path),
               "--model", model_name]
        if engine == "whisperx":
            cmd += ["--device", device, "--compute-type", compute_type]
        if language:
            cmd += ["--language", language]

        t0 = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        wall_s = time.time() - t0
        if proc.returncode != 0:
            raise RuntimeError(
                f"{engine} worker failed (exit {proc.returncode}):\n{proc.stderr[-1500:]}")
        if not result_path.exists():
            raise RuntimeError(
                f"{engine} worker exited cleanly but wrote no result.\n"
                f"stderr tail: {proc.stderr[-800:]}")
        payload = json.loads(result_path.read_text(encoding="utf-8"))

    meta = payload.pop("_engine", {})
    n_words = sum(1 for w in payload["words"] if w["type"] == "word")
    stats = {
        "engine": engine,
        "model": model_name,
        "aligned": meta.get("aligned"),
        "audio_s": meta.get("audio_s"),
        "infer_s": round(meta.get("asr_s", 0) + meta.get("align_s", 0), 2),
        "load_s": meta.get("load_s"),
        "wall_s": round(wall_s, 2),
        "rtf": meta.get("rtf"),
        "detected_language": payload.get("language_code"),
        "n_words": n_words,
        "n_gaps": sum(1 for w in payload["words"] if w["type"] == "spacing"),
        "worker_python": str(python),
    }
    return payload, stats


def transcribe_whisperx(
    audio: Path,
    model_name: str = "medium",
    language: str | None = None,
    device: str = "cuda",
    compute_type: str = "float16",
    worker_python: str | None = None,
    **_ignored,
) -> tuple[dict, dict]:
    """Whisper + wav2vec2 forced alignment, in its own interpreter.

    `medium` is the default rather than `large-v3` deliberately: measured on
    this project's material, the two produce *identical* timestamp quality
    (onset 2.6 vs 2.5 dB, gap delta 8.2 vs 8.2, median word 0.233s both),
    because wav2vec2 forced alignment — not the ASR model — sets the word
    boundaries. `medium` is also the more accurate of the two on short
    conversational Korean.

    **Not suitable for Chinese or Japanese.** Those orthographies have no word
    spacing, so the aligner distributes all inter-word time into the characters
    themselves — measured: 163 Chinese "words", zero gaps. No gaps means no cut
    candidates. Use `qwen3` there.
    """
    return _run_worker("whisperx", audio, model_name, language, device,
                       compute_type, worker_python)


def transcribe_qwen3(
    audio: Path,
    model_name: str = "Qwen/Qwen3-ASR-1.7B-hf",
    language: str | None = None,
    worker_python: str | None = None,
    **_ignored,
) -> tuple[dict, dict]:
    """Qwen3-ASR + Qwen3-ForcedAligner, in its own interpreter.

    Slower than whisperx (RTF ~0.18 vs ~0.04) and slightly noisier on Korean
    text, but the only engine measured here that produces usable cut candidates
    in every language — including the CJK scripts where wav2vec2 alignment
    collapses. The aligner covers 11 languages; outside those, the transcript
    comes back without word timestamps and is unusable for cutting.
    """
    return _run_worker("qwen3", audio, model_name, language, "cuda",
                       "float16", worker_python)


# -------- Language → engine routing -----------------------------------------
#
# The split is mechanical, not a preference. wav2vec2 forced alignment needs
# orthographic word boundaries to hang timestamps on. Korean, English and the
# other space-separated languages have them, so WhisperX produces real gaps
# between words — and those gaps are where cut candidates come from.
#
# Chinese and Japanese do not separate words with spaces. The aligner therefore
# emits one "word" per character with no time between them, and every silence
# gets absorbed into a character instead of becoming a gap. Measured on this
# project's material:
#
#     engine        ko gaps    zh gaps    ja gaps
#     whisperx        12          0          0
#     qwen3           12         25          2
#
# Zero gaps means no cut candidates at all (Hard Rule 6/7) and a takes_packed.md
# that is one undifferentiated blob.

NO_WORD_SPACING = {"zh", "ja", "yue", "th", "lo", "my", "km"}


def select_engine(language: str | None) -> str:
    """Pick the engine that can actually produce cut candidates for `language`.

    An unknown language falls back to whisperx: it covers far more languages
    than the Qwen aligner's eleven, and for anything space-separated it is both
    faster and more accurate.
    """
    if language and language.lower() in NO_WORD_SPACING:
        return "qwen3"
    return "whisperx"


def separate_many(
    sources: list[Path],
    cache_dir: Path,
    worker_python: str | None = None,
    cache_names: dict[Path, str] | None = None,
) -> dict[Path, Path]:
    """Produce a vocals-only stem per source, cached. Returns {source: stem}.

    Analysis only — never render from these. The stems carry separation
    artifacts and have the score stripped out; using them as output audio would
    wreck the piece. What they buy is a silence premise that actually holds:
    measured, the level difference between speech and the gaps the transcript
    claims are silent went from 2.6 dB (unusable) to 14.3 dB on scored Chinese
    drama, and 7.3 → 23.2 dB on comparatively clean Korean.
    """
    worker = Path(__file__).resolve().parent / "asr_separate_worker.py"
    python = resolve_worker_python("qwen3", worker_python)
    cache_dir.mkdir(parents=True, exist_ok=True)

    mapping = {}
    for src in sources:
        source_id = (cache_names or {}).get(src, src.stem)
        fingerprint = source_fingerprint(src)["sample_sha256"][:12]
        mapping[src] = cache_dir / f"{source_id}.{fingerprint}.vocals.wav"
    jobs = [{"audio": str(s), "out": str(o)} for s, o in mapping.items()]
    todo = [j for j in jobs if not Path(j["out"]).exists()]
    if todo:
        with tempfile.TemporaryDirectory() as td:
            manifest = Path(td) / "manifest.json"
            manifest.write_text(json.dumps(jobs, ensure_ascii=False), encoding="utf-8")
            proc = subprocess.run([str(python), str(worker), "--manifest", str(manifest)],
                                  capture_output=True, text=True)
            if proc.returncode != 0:
                tail = proc.stderr.strip().splitlines()[-1][:200] if proc.stderr else "?"
                print(f"  separation failed: {tail}")
    return {s: o for s, o in mapping.items() if o.exists()}


def transcribe_many(
    sources: list[Path],
    out_paths: list[Path],
    engine: str = "auto",
    model_name: str | None = None,
    language: str | None = None,
    device: str = "cuda",
    compute_type: str = "float16",
    worker_python: str | None = None,
    stems: dict[Path, Path] | None = None,
    source_ids: list[str] | None = None,
    cache_config: dict | None = None,
) -> list[Path]:
    """Transcribe a whole directory in ONE worker process per engine.

    Loading the ASR model costs ~10s and each alignment model another ~4s.
    Per-file subprocesses pay that every time, which dominates the run for
    short clips — 39 clips would spend nine minutes just loading. One process
    with models cached across files turns that into a single load.
    """
    if engine == "auto":
        engine = select_engine(language)
        print(f"  engine: {engine} (selected for language={language or 'unknown'})")

    spec = OUT_OF_PROCESS[engine]
    worker = Path(__file__).resolve().parent / spec["worker"]
    python = resolve_worker_python(engine, worker_python)
    model_name = model_name or spec["default_model"]

    with tempfile.TemporaryDirectory() as td:
        wav_dir = Path(td)
        jobs = []
        result_paths: list[Path] = []
        ids = source_ids or [src.stem for src in sources]
        for index, (src, out, source_id) in enumerate(zip(sources, out_paths, ids)):
            # A vocals stem, when we have one, replaces the mix for analysis.
            if stems and src in stems:
                wav = stems[src]
            else:
                wav = wav_dir / f"audio_{index:04d}_{source_id}.wav"
                extract_audio(src, wav)
            result = wav_dir / f"result_{index:04d}.json"
            result_paths.append(result)
            jobs.append({"audio": str(wav), "out": str(result), "language": language})

        manifest = wav_dir / "manifest.json"
        manifest.write_text(json.dumps(jobs, ensure_ascii=False), encoding="utf-8")

        cmd = [str(python), str(worker), "--manifest", str(manifest),
               "--model", model_name]
        if engine == "whisperx":
            cmd += ["--device", device, "--compute-type", compute_type]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"{engine} worker failed (exit {proc.returncode}):\n{proc.stderr[-2000:]}")

        config = cache_config or transcription_config(
            engine, model=model_name, language=language)
        for src, out, source_id, result in zip(sources, out_paths, ids, result_paths):
            if not result.exists():
                continue
            payload = read_transcript(result)
            attach_cache_metadata(payload, src, source_id, config)
            atomic_write_json(out, payload)

    written = [p for p in out_paths if p.exists()]
    if len(written) != len(out_paths):
        missing = [p.name for p in out_paths if not p.exists()]
        print(f"warning: {len(missing)} transcript(s) not produced: {missing[:5]}")
    return written


def transcribe_many_whisperx(sources, out_paths, **kwargs) -> list[Path]:
    """Back-compat shim for the original whisperx-only batch helper."""
    return transcribe_many(sources, out_paths, engine="whisperx", **kwargs)


# -------- Optional speaker labelling ----------------------------------------


def diarize_many(
    sources: list[Path],
    transcript_paths: list[Path],
    num_speakers: int | None = None,
    threshold: float = 0.75,
    worker_python: str | None = None,
    stems: dict[Path, Path] | None = None,
) -> int:
    """Fill `speaker_id` on already-written transcripts, in place.

    Separate from transcription because no local ASR engine produces speaker
    labels, and because the quality is conditional: clustering is accurate when
    `num_speakers` is known, but the automatic speaker-count estimate is not
    reliable on phrases around a second long. Pass `num_speakers` whenever the
    footage makes it obvious.
    """
    return _postprocess_many(
        "asr_diarize_worker.py", sources, transcript_paths, worker_python,
        extra=(["--threshold", str(threshold)]
               + (["--num-speakers", str(num_speakers)] if num_speakers else [])),
        label="diarization", stems=stems)


def tag_events_many(
    sources: list[Path],
    transcript_paths: list[Path],
    threshold: float = 0.30,
    worker_python: str | None = None,
    stems: dict[Path, Path] | None = None,
) -> int:
    """Add `(laughs)` / `(applause)` style entries, in place.

    SKILL.md treats these as beat markers — "the laugh IS the beat, extend past
    it" — and no local ASR engine emits them, which was the last thing only
    Scribe could do. Filled here with an AudioSet classifier.

    Always runs on the **mix**, never on a vocals stem, even when one exists.
    Two reasons. The `music_coverage` diagnostic exists to warn that the mix has
    music sitting in the gaps — measuring it on a stem that had the music removed
    reports 0% every time and destroys the signal. And applause or crying often
    live in the ambience the separator strips out.
    """
    if stems:
        print("  (event tagging uses the original mix, not the stems — "
              "music_coverage has to describe what actually plays)")
    return _postprocess_many(
        "asr_events_worker.py", sources, transcript_paths, worker_python,
        extra=["--threshold", str(threshold)], label="event tagging", stems=None)


def _postprocess_many(
    worker_name: str,
    sources: list[Path],
    transcript_paths: list[Path],
    worker_python: str | None,
    extra: list[str],
    label: str,
    stems: dict[Path, Path] | None = None,
) -> int:
    """Run a per-file transcript post-processor in the qwen environment.

    torch, speechbrain and transformers all live there; the project venv has
    none of them and should keep it that way.
    """
    worker = Path(__file__).resolve().parent / worker_name
    python = resolve_worker_python("qwen3", worker_python)

    with tempfile.TemporaryDirectory() as td:
        jobs = []
        for src, tr in zip(sources, transcript_paths):
            if not tr.exists():
                continue
            if stems and src in stems:
                wav = stems[src]
            else:
                wav = Path(td) / f"{tr.stem}.wav"
                extract_audio(src, wav)
            result = Path(td) / f"{tr.stem}.{worker_name}.json"
            jobs.append({"audio": str(wav), "transcript": str(tr), "out": str(result),
                         "final_out": str(tr)})
        if not jobs:
            return 0

        manifest = Path(td) / "manifest.json"
        manifest.write_text(json.dumps(jobs, ensure_ascii=False), encoding="utf-8")
        cmd = [str(python), str(worker), "--manifest", str(manifest), *extra]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            tail = proc.stderr.strip().splitlines()[-1][:200] if proc.stderr else "?"
            print(f"  {label} failed: {tail}")
            return 0
        written = 0
        for job in jobs:
            result = Path(job["out"])
            if not result.exists():
                continue
            atomic_write_json(Path(job["final_out"]), read_transcript(result))
            written += 1
    return written


ENGINES = {
    "faster-whisper": transcribe_faster_whisper,
    "whisperx": transcribe_whisperx,
    "qwen3": transcribe_qwen3,
}


def transcribe_local(
    source: Path,
    out_path: Path | None = None,
    engine: str = "auto",
    **kwargs,
) -> tuple[dict, dict]:
    preload_cuda_libraries()
    if engine == "auto":
        engine = select_engine(kwargs.get("language"))
    if engine not in ENGINES:
        raise KeyError(f"unknown engine '{engine}'. Available: {', '.join(ENGINES)}")

    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "audio.wav"
        extract_audio(source, wav)
        payload, stats = ENGINES[engine](wav, **kwargs)

    payload["_engine"] = stats

    if out_path is not None:
        model_name = kwargs.get("model_name")
        if model_name is None and engine in OUT_OF_PROCESS:
            model_name = OUT_OF_PROCESS[engine]["default_model"]
        config = transcription_config(
            engine,
            model=model_name,
            language=kwargs.get("language"),
            separate=False,
        )
        attach_cache_metadata(payload, source, source.stem, config)
        atomic_write_json(out_path, payload)
    return payload, stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Local word-level ASR in Scribe's schema")
    ap.add_argument("source", type=Path, help="Audio or video file")
    ap.add_argument("-o", "--output", type=Path, default=None,
                    help="Transcript JSON path (default: <parent>/edit/transcripts/<stem>.json)")
    ap.add_argument("--engine", default="auto",
                    choices=["auto"] + sorted(ENGINES),
                    help="auto (default) routes by language: zh/ja use qwen3 because "
                         "wav2vec2 alignment produces no word gaps there; everything "
                         "else uses whisperx.")
    ap.add_argument("--model", default=None,
                    help="Model id. Defaults per engine — medium for whisperx "
                         "(forced alignment, not model size, sets timestamp quality).")
    ap.add_argument("--worker-python", default=None,
                    help="Interpreter for the out-of-process engine. Defaults to "
                         "$VIDEO_USE_WHISPERX_PYTHON / $VIDEO_USE_QWEN_PYTHON or "
                         "~/asr-lab/envs/<engine>/bin/python.")
    ap.add_argument("--language", default=None, help="ISO code, e.g. ko. Omit to auto-detect.")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--compute-type", default="float16")
    ap.add_argument("--beam-size", type=int, default=5)
    ap.add_argument("--no-vad", action="store_true", help="Disable the VAD pre-filter")
    ap.add_argument("--refresh", action="store_true", help="Replace a matching cached transcript")
    args = ap.parse_args()

    src = args.source.resolve()
    if not src.exists():
        sys.exit(f"source not found: {src}")

    out = args.output or (src.parent / "edit" / "transcripts" / f"{src.stem}.json")
    kwargs = dict(
        language=args.language, device=args.device, compute_type=args.compute_type,
        beam_size=args.beam_size, vad=not args.no_vad,
        worker_python=args.worker_python,
    )
    if args.model:
        kwargs["model_name"] = args.model
    selected_engine = select_engine(args.language) if args.engine == "auto" else args.engine
    selected_model = args.model
    if selected_model is None and selected_engine in OUT_OF_PROCESS:
        selected_model = OUT_OF_PROCESS[selected_engine]["default_model"]
    config = transcription_config(
        selected_engine, model=selected_model, language=args.language, separate=False)
    status = cache_status(out, src, config)
    if not args.refresh and status.reusable:
        print(f"cached: {out} ({status.state})")
        return
    if status.state != "missing":
        print(f"invalidating {out.name}: {'refresh requested' if args.refresh else status.reason}")
    payload, stats = transcribe_local(src, out, engine=args.engine, **kwargs)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"saved: {out}  ({len(payload['words'])} entries)")


if __name__ == "__main__":
    main()
