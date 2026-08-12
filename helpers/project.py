"""Orchestrate the production gates around a video-use project.

The editorial decision itself remains human/agent-authored in ``edl.json``.
This command makes every deterministic step before and after that decision
explicit, stateful, and fail-closed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from artifacts import ProjectBusyError, exclusive_lock, publish_file, staging_directory
    from data_policy import validate_data_policy
    from transcribe_batch import find_videos
    from transcript_cache import atomic_write_json, source_fingerprint
except ImportError:
    from helpers.artifacts import (
        ProjectBusyError,
        exclusive_lock,
        publish_file,
        staging_directory,
    )
    from helpers.data_policy import validate_data_policy
    from helpers.transcribe_batch import find_videos
    from helpers.transcript_cache import atomic_write_json, source_fingerprint


HELPERS = Path(__file__).resolve().parent


class ProjectRunError(RuntimeError):
    def __init__(self, stage: str, returncode: int):
        self.stage = stage
        self.returncode = returncode
        super().__init__(f"project stage {stage!r} failed with exit {returncode}")


class ProjectPolicyError(RuntimeError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _run_command(command: list[str]) -> int:
    return subprocess.run(command).returncode


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")).hexdigest()


def _file_digest(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tree_digest(path: Path) -> str | None:
    if not path.is_dir():
        return None
    rows = [
        (str(file.relative_to(path)), _file_digest(file))
        for file in sorted(path.rglob("*")) if file.is_file()
    ]
    return _digest(rows)


def _output_digest(paths: list[Path]) -> str:
    return _digest([
        {
            "path": str(path),
            "kind": "directory" if path.is_dir() else "file",
            "digest": _tree_digest(path) if path.is_dir() else _file_digest(path),
        }
        for path in paths
    ])


def _source_set_digest(
    sources_dir: Path,
    edit_dir: Path,
    *,
    recursive: bool,
) -> str:
    media = find_videos(sources_dir, recursive=recursive, edit_dir=edit_dir)
    return _digest([
        {
            "path": str(source.relative_to(sources_dir)),
            "fingerprint": source_fingerprint(source),
        }
        for source in media
    ])


def _run_project_unlocked(
    *,
    sources_dir: Path,
    edit_dir: Path,
    edl_path: Path,
    output: Path,
    mode: str = "preview",
    engine: str = "scribe",
    language: str | None = None,
    num_speakers: int | None = None,
    workers: int = 4,
    recursive: bool = True,
    diarize: bool = False,
    detect_events: bool = False,
    skip_prepare: bool = False,
    build_subtitles: bool = True,
    policy_path: Path | None = None,
) -> dict[str, Any]:
    sources_dir = sources_dir.resolve()
    edit_dir = edit_dir.resolve()
    edl_path = edl_path.resolve()
    output = output.resolve()
    edit_dir.mkdir(parents=True, exist_ok=True)
    state_path = edit_dir / "project-run.json"
    try:
        previous_state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        previous_state = {}
    if not isinstance(previous_state, dict):
        previous_state = {}
    previous_stages = {
        item.get("name"): item
        for item in previous_state.get("stages", [])
        if isinstance(item, dict) and isinstance(item.get("name"), str)
    } if isinstance(previous_state, dict) else {}
    state: dict[str, Any] = {
        "version": 1,
        "started_at": _now(),
        "updated_at": _now(),
        "status": "running",
        "sources_dir": str(sources_dir),
        "edit_dir": str(edit_dir),
        "edl": str(edl_path),
        "output": str(output),
        "mode": mode,
        "stages": [],
    }
    if previous_state.get("started_at"):
        state["resumed_from"] = previous_state["started_at"]

    def persist() -> None:
        state["updated_at"] = _now()
        atomic_write_json(state_path, state)

    if policy_path is not None:
        policy_report = validate_data_policy(policy_path.resolve(), engine=engine)
        state["data_policy"] = policy_report
        if not policy_report["passed"]:
            state["status"] = "failed"
            state["failed_stage"] = "data_policy"
            persist()
            messages = "; ".join(issue["message"] for issue in policy_report["issues"])
            raise ProjectPolicyError(messages)
    else:
        state["data_policy"] = {
            "passed": None,
            "warning": "No dataset policy supplied; rights, consent, retention, and egress were not machine-checked.",
        }

    def stage(
        name: str,
        command: list[str],
        *,
        signature_inputs: Any = None,
        outputs: list[Path] | None = None,
        cacheable: bool = False,
    ) -> None:
        signature = _digest({"command": command, "inputs": signature_inputs})
        previous = previous_stages.get(name)
        output_paths = outputs or []
        current_output_digest = _output_digest(output_paths)
        if (
            cacheable
            and isinstance(previous, dict)
            and previous.get("returncode") == 0
            and previous.get("signature") == signature
            and all(path.exists() for path in output_paths)
            and previous.get("output_digest") == current_output_digest
        ):
            print(f"\n== {name} (cached) ==")
            item = {
                "name": name,
                "command": command,
                "signature": signature,
                "output_digest": current_output_digest,
                "cached": True,
                "started_at": _now(),
                "finished_at": _now(),
                "returncode": 0,
            }
            state["stages"].append(item)
            persist()
            return
        print(f"\n== {name} ==")
        print(" ".join(command))
        item = {
            "name": name,
            "command": command,
            "signature": signature,
            "cached": False,
            "started_at": _now(),
        }
        state["stages"].append(item)
        persist()
        code = _run_command(command)
        item.update({
            "finished_at": _now(),
            "returncode": code,
            "output_digest": _output_digest(output_paths),
        })
        persist()
        if code != 0:
            state["status"] = "failed"
            state["failed_stage"] = name
            persist()
            raise ProjectRunError(name, code)

    py = sys.executable
    if not skip_prepare:
        source_set = _source_set_digest(
            sources_dir, edit_dir, recursive=recursive)
        inventory_report = edit_dir / "inventory-report.json"
        inventory_cmd = [
            py, str(HELPERS / "inventory.py"), str(sources_dir),
            "--edit-dir", str(edit_dir), "--prune", "--json", str(inventory_report),
        ]
        if not recursive:
            inventory_cmd.append("--no-recursive")
        stage(
            "inventory",
            inventory_cmd,
            signature_inputs={"sources": source_set},
            outputs=[edit_dir / "sources.json", inventory_report],
            cacheable=True,
        )

        transcribe_cmd = [
            py, str(HELPERS / "transcribe_batch.py"), str(sources_dir),
            "--edit-dir", str(edit_dir), "--engine", engine,
            "--workers", str(workers),
        ]
        if not recursive:
            transcribe_cmd.append("--no-recursive")
        if language:
            transcribe_cmd.extend(["--language", language])
        if num_speakers is not None:
            transcribe_cmd.extend(["--num-speakers", str(num_speakers)])
        if diarize:
            transcribe_cmd.append("--diarize")
        if detect_events:
            transcribe_cmd.append("--detect-events")
        stage(
            "transcribe",
            transcribe_cmd,
            signature_inputs={
                "sources": source_set,
                "inventory": _file_digest(edit_dir / "sources.json"),
            },
            outputs=[edit_dir / "transcripts"],
            cacheable=True,
        )

        pack_report = edit_dir / "pack-report.json"
        stage(
            "pack",
            [
                py, str(HELPERS / "pack_transcripts.py"),
                "--edit-dir", str(edit_dir),
                "--report-json", str(pack_report),
            ],
            signature_inputs={
                "inventory": _file_digest(edit_dir / "sources.json"),
                "transcripts": _tree_digest(edit_dir / "transcripts"),
            },
            outputs=[edit_dir / "takes_packed.md", pack_report],
            cacheable=True,
        )

    if not edl_path.is_file():
        state["status"] = "awaiting_edl"
        state["next_action"] = (
            f"Create and approve {edl_path} from takes_packed.md, then rerun this command; "
            "unchanged preparation stages will be reused automatically"
        )
        persist()
        return state

    with staging_directory(edit_dir, prefix=f".video-use-project-{mode}-") as workspace:
        staged_output = workspace / output.name
        stage("validate", [
            py, str(HELPERS / "validate_edl.py"), str(edl_path),
            "--output", str(staged_output),
            "--json", str(edit_dir / "verify" / f"{mode}-validation.json"),
        ])

        render_cmd = [
            py, str(HELPERS / "render.py"), str(edl_path), "-o", str(staged_output),
            "--lock-held",
        ]
        if mode == "preview":
            render_cmd.append("--preview")
        elif mode == "draft":
            render_cmd.append("--draft")
        if build_subtitles:
            render_cmd.append("--build-subtitles")
        else:
            render_cmd.append("--no-subtitles")
        stage("render", render_cmd)

        verify_cmd = [
            py, str(HELPERS / "verify.py"), str(edl_path),
            "--rendered", str(staged_output),
            "--json", str(edit_dir / "verify" / f"{mode}-report.json"),
        ]
        if not build_subtitles:
            verify_cmd.append("--no-subtitles")
        stage("verify", verify_cmd)
        timeline = edit_dir / "verify" / f"{mode}-timeline.png"
        stage("timeline", [
            py, str(HELPERS / "timeline_view.py"),
            "--edl", str(edl_path), "--rendered", str(staged_output), "-o", str(timeline),
        ])
        publish_file(staged_output, output)

    state["status"] = "passed_machine_gates"
    state["completed_at"] = _now()
    state["timeline"] = str(timeline)
    state["next_action"] = "Review the rendered timeline and output for editorial quality."
    persist()
    return state


def run_project(
    *,
    sources_dir: Path,
    edit_dir: Path,
    edl_path: Path,
    output: Path,
    mode: str = "preview",
    engine: str = "scribe",
    language: str | None = None,
    num_speakers: int | None = None,
    workers: int = 4,
    recursive: bool = True,
    diarize: bool = False,
    detect_events: bool = False,
    skip_prepare: bool = False,
    build_subtitles: bool = True,
    policy_path: Path | None = None,
) -> dict[str, Any]:
    """Run one project mutation at a time and preserve the last good output."""
    with exclusive_lock(edit_dir, "project"):
        return _run_project_unlocked(
            sources_dir=sources_dir,
            edit_dir=edit_dir,
            edl_path=edl_path,
            output=output,
            mode=mode,
            engine=engine,
            language=language,
            num_speakers=num_speakers,
            workers=workers,
            recursive=recursive,
            diarize=diarize,
            detect_events=detect_events,
            skip_prepare=skip_prepare,
            build_subtitles=build_subtitles,
            policy_path=policy_path,
        )


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Run the complete project preparation/render gate")
    sub = ap.add_subparsers(dest="action", required=True)
    run = sub.add_parser("run", help="prepare sources and, when edl.json exists, render and verify")
    run.add_argument("sources_dir", type=Path)
    run.add_argument("--edit-dir", type=Path, default=None)
    run.add_argument("--edl", type=Path, default=None)
    run.add_argument("--output", type=Path, default=None)
    run.add_argument("--mode", choices=["draft", "preview", "final"], default="preview")
    run.add_argument(
        "--engine",
        choices=["scribe", "local", "quality", "whisperx", "qwen3"],
        default="scribe",
    )
    run.add_argument("--language", default=None)
    run.add_argument("--num-speakers", type=int, default=None)
    run.add_argument("--workers", type=int, default=4)
    run.add_argument("--diarize", action="store_true")
    run.add_argument("--detect-events", action="store_true")
    run.add_argument("--no-recursive", action="store_true")
    run.add_argument("--skip-prepare", action="store_true")
    run.add_argument("--no-subtitles", action="store_true")
    run.add_argument(
        "--policy", type=Path, default=None,
        help="dataset-policy.json; blocks hosted ASR when external_processing is local_only",
    )
    return ap


def main() -> None:
    args = _parser().parse_args()
    sources_dir = args.sources_dir.resolve()
    if not sources_dir.is_dir():
        sys.exit(f"not a directory: {sources_dir}")
    edit_dir = (args.edit_dir or (sources_dir / "edit")).resolve()
    edl = (args.edl or (edit_dir / "edl.json")).resolve()
    output = (args.output or (edit_dir / ("final.mp4" if args.mode == "final" else f"{args.mode}.mp4"))).resolve()
    policy_path = args.policy
    inferred_policy = edit_dir.parent / "dataset-policy.json"
    if policy_path is None and inferred_policy.is_file():
        policy_path = inferred_policy
    try:
        state = run_project(
            sources_dir=sources_dir,
            edit_dir=edit_dir,
            edl_path=edl,
            output=output,
            mode=args.mode,
            engine=args.engine,
            language=args.language,
            num_speakers=args.num_speakers,
            workers=args.workers,
            recursive=not args.no_recursive,
            diarize=args.diarize,
            detect_events=args.detect_events,
            skip_prepare=args.skip_prepare,
            build_subtitles=not args.no_subtitles,
            policy_path=policy_path,
        )
    except ProjectPolicyError as exc:
        print(f"data policy failed: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    except ProjectRunError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(exc.returncode) from exc
    except ProjectBusyError as exc:
        print(f"project refused: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    if state["status"] == "awaiting_edl":
        print(state["next_action"])
        raise SystemExit(3)
    print(f"project: PASS — {state['output']}")
    print(f"timeline: {state['timeline']}")
    print(state["next_action"])


if __name__ == "__main__":
    main()
