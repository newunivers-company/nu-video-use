"""Orchestrate the production gates around a video-use project.

The editorial decision itself remains human/agent-authored in ``edl.json``.
This command makes every deterministic step before and after that decision
explicit, stateful, and fail-closed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from artifacts import ProjectBusyError, exclusive_lock, publish_file, staging_directory
    from data_policy import DataPolicyError, require_data_policy, resolve_data_policy_path
    from transcribe_batch import find_videos
    from transcript_cache import atomic_write_json, source_fingerprint
except ImportError:
    from helpers.artifacts import (
        ProjectBusyError,
        exclusive_lock,
        publish_file,
        staging_directory,
    )
    from helpers.data_policy import (
        DataPolicyError,
        require_data_policy,
        resolve_data_policy_path,
    )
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


APPROVAL_DOCUMENT_TYPE = "nu_video_use_project_approval"
APPROVAL_FILE = "approval.json"
LEDGER_FILE = "project-gates.json"
MEMORY_FILE = "project.md"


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


def _load_object(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _write_text_atomic(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(value, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _append_project_memory(edit_dir: Path, status: str, detail: str) -> None:
    path = edit_dir / MEMORY_FILE
    try:
        previous = path.read_text(encoding="utf-8")
    except OSError:
        previous = "# Project memory\n"
    entry = f"\n- {_now()} — **{status}**: {detail}\n"
    _write_text_atomic(path, previous.rstrip() + "\n" + entry)


def approve_project(
    edit_dir: Path,
    *,
    strategy_path: Path,
    edl_path: Path,
    approved_by: str,
) -> dict[str, Any]:
    """Create a content-bound approval receipt for one strategy and EDL."""

    edit_dir = edit_dir.expanduser().resolve()
    strategy_path = strategy_path.expanduser().resolve()
    edl_path = edl_path.expanduser().resolve()
    if not approved_by.strip():
        raise ProjectPolicyError("approved_by must identify the approving operator")
    for label, path in (("strategy", strategy_path), ("EDL", edl_path)):
        if _load_object(path) is None:
            raise ProjectPolicyError(f"{label} must be an existing JSON object: {path}")
    approval = {
        "document_type": APPROVAL_DOCUMENT_TYPE,
        "schema_version": "1.0",
        "approved_at": _now(),
        "approved_by": approved_by.strip(),
        "strategy": str(strategy_path),
        "strategy_sha256": _file_digest(strategy_path),
        "edl": str(edl_path),
        "edl_sha256": _file_digest(edl_path),
    }
    atomic_write_json(edit_dir / APPROVAL_FILE, approval)
    _append_project_memory(
        edit_dir,
        "approved",
        f"{approved_by.strip()} approved strategy and EDL {approval['edl_sha256']}",
    )
    return approval


def valid_approval(
    edit_dir: Path, *, strategy_path: Path, edl_path: Path
) -> tuple[dict[str, Any] | None, str | None]:
    approval_path = edit_dir / APPROVAL_FILE
    approval = _load_object(approval_path)
    if approval is None or approval.get("document_type") != APPROVAL_DOCUMENT_TYPE:
        return None, f"Create {approval_path} with `video-use project approve`"
    expected = {
        "strategy": str(strategy_path.resolve()),
        "strategy_sha256": _file_digest(strategy_path),
        "edl": str(edl_path.resolve()),
        "edl_sha256": _file_digest(edl_path),
    }
    for key, value in expected.items():
        if value is None or approval.get(key) != value:
            return None, f"Approval is stale because {key} changed; approve the current strategy/EDL"
    return approval, None


def _load_ledger(edit_dir: Path) -> dict[str, Any]:
    value = _load_object(edit_dir / LEDGER_FILE)
    if value is None:
        return {"version": 1, "verification_attempts": {}, "previews": {}}
    value.setdefault("version", 1)
    value.setdefault("verification_attempts", {})
    value.setdefault("previews", {})
    return value


def review_project(
    edit_dir: Path,
    *,
    strategy_path: Path,
    edl_path: Path,
    reviewed_by: str,
) -> dict[str, Any]:
    """Record human editorial review of the current approved preview."""

    edit_dir = edit_dir.expanduser().resolve()
    strategy_path = strategy_path.expanduser().resolve()
    edl_path = edl_path.expanduser().resolve()
    if not reviewed_by.strip():
        raise ProjectPolicyError("reviewed_by must identify the reviewing operator")
    approval, issue = valid_approval(
        edit_dir, strategy_path=strategy_path, edl_path=edl_path
    )
    if approval is None:
        raise ProjectPolicyError(str(issue))
    approval_digest = _file_digest(edit_dir / APPROVAL_FILE)
    edl_digest = _file_digest(edl_path)
    ledger = _load_ledger(edit_dir)
    preview = ledger["previews"].get(str(edl_digest))
    if not isinstance(preview, dict) or preview.get("passed") is not True:
        raise ProjectPolicyError("a passing preview is required before editorial review")
    if preview.get("approval_sha256") != approval_digest:
        raise ProjectPolicyError("preview was not produced from the current approval")
    output = Path(str(preview.get("output", "")))
    report = Path(str(preview.get("verify_report", "")))
    output_digest = _file_digest(output)
    report_digest = _file_digest(report)
    if (
        output_digest is None
        or report_digest is None
        or output_digest != preview.get("output_sha256")
        or report_digest != preview.get("verify_report_sha256")
    ):
        raise ProjectPolicyError("preview output or verification report changed after publication")
    review = {
        "document_type": "nu_video_use_editorial_review",
        "schema_version": "1.0",
        "reviewed_at": _now(),
        "reviewed_by": reviewed_by.strip(),
        "approval_sha256": approval_digest,
        "edl_sha256": edl_digest,
        "output_sha256": output_digest,
        "verify_report_sha256": report_digest,
    }
    preview["editorial_review"] = review
    atomic_write_json(edit_dir / LEDGER_FILE, ledger)
    _append_project_memory(
        edit_dir,
        "editorial_reviewed",
        f"{reviewed_by.strip()} reviewed preview {output_digest}",
    )
    return review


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
    strategy_path: Path | None = None,
    allow_unmanaged_egress: bool = False,
    egress_reason: str | None = None,
) -> dict[str, Any]:
    sources_dir = sources_dir.resolve()
    edit_dir = edit_dir.resolve()
    edl_path = edl_path.resolve()
    output = output.resolve()
    strategy_path = (strategy_path or (edit_dir / "strategy.json")).resolve()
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
        "strategy": str(strategy_path),
        "output": str(output),
        "mode": mode,
        "stages": [],
    }
    if previous_state.get("started_at"):
        state["resumed_from"] = previous_state["started_at"]

    def persist() -> None:
        state["updated_at"] = _now()
        atomic_write_json(state_path, state)

    def wait(status: str, action: str) -> dict[str, Any]:
        state["status"] = status
        state["next_action"] = action
        persist()
        _append_project_memory(edit_dir, status, action)
        return state

    try:
        policy_report = require_data_policy(
            policy_path.resolve() if policy_path is not None else None,
            engine=engine,
            allow_unmanaged_egress=allow_unmanaged_egress,
            unmanaged_reason=egress_reason,
        )
    except DataPolicyError as exc:
        state["status"] = "failed"
        state["failed_stage"] = "data_policy"
        persist()
        _append_project_memory(edit_dir, "failed", f"data_policy: {exc}")
        raise ProjectPolicyError(str(exc)) from exc
    state["data_policy"] = policy_report or {
        "passed": None,
        "warning": "Local route without dataset policy; rights and retention were not machine-checked.",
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
            _append_project_memory(edit_dir, "failed", f"stage {name} exited with {code}")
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
        if policy_path is not None:
            transcribe_cmd.extend(["--policy", str(policy_path.resolve())])
        elif allow_unmanaged_egress:
            transcribe_cmd.extend([
                "--allow-unmanaged-egress", "--egress-reason", str(egress_reason)
            ])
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
        return wait(
            "awaiting_edl",
            f"Create and approve {edl_path} from takes_packed.md, then rerun this command; "
            "unchanged preparation stages will be reused automatically",
        )

    approval: dict[str, Any] | None = None
    approval_digest: str | None = None
    if mode in {"preview", "final"}:
        approval, approval_issue = valid_approval(
            edit_dir, strategy_path=strategy_path, edl_path=edl_path
        )
        if approval is None:
            return wait("awaiting_approval", str(approval_issue))
        approval_digest = _file_digest(edit_dir / APPROVAL_FILE)
        state["approval"] = approval
        state["approval_sha256"] = approval_digest

    ledger = _load_ledger(edit_dir)
    edl_digest = _file_digest(edl_path)
    if mode == "final":
        preview = ledger["previews"].get(str(edl_digest))
        review = preview.get("editorial_review") if isinstance(preview, dict) else None
        current_preview_output = (
            _file_digest(Path(str(preview.get("output", ""))))
            if isinstance(preview, dict)
            else None
        )
        current_preview_report = (
            _file_digest(Path(str(preview.get("verify_report", ""))))
            if isinstance(preview, dict)
            else None
        )
        if (
            not isinstance(preview, dict)
            or preview.get("approval_sha256") != approval_digest
            or preview.get("passed") is not True
            or not preview.get("output_sha256")
            or not preview.get("verify_report_sha256")
            or not isinstance(review, dict)
            or review.get("approval_sha256") != approval_digest
            or review.get("output_sha256") != current_preview_output
            or review.get("verify_report_sha256") != current_preview_report
        ):
            return wait(
                "awaiting_preview",
                "Run and editorially review a passing preview for the currently approved EDL before final",
            )
    attempt_key = f"{approval_digest}:{mode}"
    attempts = int(ledger["verification_attempts"].get(attempt_key, 0))
    if mode in {"preview", "final"} and attempts >= 3:
        return wait(
            "verification_limit",
            "Three machine-verification attempts were already made for this approval; review and approve a revised strategy/EDL",
        )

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
            "--profile", "final" if mode == "final" else "preview",
        ]
        if not build_subtitles:
            verify_cmd.append("--no-subtitles")
        if mode in {"preview", "final"}:
            ledger["verification_attempts"][attempt_key] = attempts + 1
            atomic_write_json(edit_dir / LEDGER_FILE, ledger)
        stage("verify", verify_cmd)
        timeline = edit_dir / "verify" / f"{mode}-timeline.png"
        stage("timeline", [
            py, str(HELPERS / "timeline_view.py"),
            "--edl", str(edl_path), "--rendered", str(staged_output), "-o", str(timeline),
        ])
        publish_file(staged_output, output)

    if mode == "preview":
        verify_report = edit_dir / "verify" / "preview-report.json"
        ledger["previews"][str(edl_digest)] = {
            "passed": True,
            "completed_at": _now(),
            "approval_sha256": approval_digest,
            "edl_sha256": edl_digest,
            "output": str(output),
            "output_sha256": _file_digest(output),
            "verify_report": str(verify_report),
            "verify_report_sha256": _file_digest(verify_report),
        }
        atomic_write_json(edit_dir / LEDGER_FILE, ledger)

    state["status"] = "passed_machine_gates"
    state["completed_at"] = _now()
    state["timeline"] = str(timeline)
    state["next_action"] = "Review the rendered timeline and output for editorial quality."
    persist()
    _append_project_memory(edit_dir, state["status"], f"{mode} output published at {output}")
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
    strategy_path: Path | None = None,
    allow_unmanaged_egress: bool = False,
    egress_reason: str | None = None,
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
            strategy_path=strategy_path,
            allow_unmanaged_egress=allow_unmanaged_egress,
            egress_reason=egress_reason,
        )


def _parser() -> argparse.ArgumentParser:  # pragma: no cover - clean-wheel CLI smoke
    ap = argparse.ArgumentParser(description="Run the complete project preparation/render gate")
    sub = ap.add_subparsers(dest="action", required=True)
    run = sub.add_parser("run", help="prepare sources and, when edl.json exists, render and verify")
    run.add_argument("sources_dir", type=Path)
    run.add_argument("--edit-dir", type=Path, default=None)
    run.add_argument("--edl", type=Path, default=None)
    run.add_argument("--strategy", type=Path, default=None)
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
    run.add_argument("--allow-unmanaged-egress", action="store_true")
    run.add_argument("--egress-reason", default=None)
    approve = sub.add_parser("approve", help="approve the current strategy and EDL hashes")
    approve.add_argument("edit_dir", type=Path)
    approve.add_argument("--strategy", type=Path, default=None)
    approve.add_argument("--edl", type=Path, default=None)
    approve.add_argument("--approved-by", required=True)
    review = sub.add_parser("review", help="record editorial review of the current preview")
    review.add_argument("edit_dir", type=Path)
    review.add_argument("--strategy", type=Path, default=None)
    review.add_argument("--edl", type=Path, default=None)
    review.add_argument("--reviewed-by", required=True)
    return ap


def main() -> None:  # pragma: no cover - clean-wheel CLI smoke
    args = _parser().parse_args()
    if args.action == "approve":
        edit_dir = args.edit_dir.expanduser().resolve()
        try:
            approval = approve_project(
                edit_dir,
                strategy_path=(args.strategy or (edit_dir / "strategy.json")),
                edl_path=(args.edl or (edit_dir / "edl.json")),
                approved_by=args.approved_by,
            )
        except ProjectPolicyError as exc:
            print(f"project approval failed: {exc}", file=sys.stderr)
            raise SystemExit(2) from exc
        print(json.dumps(approval, ensure_ascii=False, indent=2))
        return
    if args.action == "review":
        edit_dir = args.edit_dir.expanduser().resolve()
        try:
            review = review_project(
                edit_dir,
                strategy_path=(args.strategy or (edit_dir / "strategy.json")),
                edl_path=(args.edl or (edit_dir / "edl.json")),
                reviewed_by=args.reviewed_by,
            )
        except ProjectPolicyError as exc:
            print(f"project review failed: {exc}", file=sys.stderr)
            raise SystemExit(2) from exc
        print(json.dumps(review, ensure_ascii=False, indent=2))
        return
    sources_dir = args.sources_dir.resolve()
    if not sources_dir.is_dir():
        sys.exit(f"not a directory: {sources_dir}")
    edit_dir = (args.edit_dir or (sources_dir / "edit")).resolve()
    edl = (args.edl or (edit_dir / "edl.json")).resolve()
    output = (args.output or (edit_dir / ("final.mp4" if args.mode == "final" else f"{args.mode}.mp4"))).resolve()
    policy_path = resolve_data_policy_path(args.policy, edit_dir)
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
            strategy_path=(args.strategy or (edit_dir / "strategy.json")),
            allow_unmanaged_egress=args.allow_unmanaged_egress,
            egress_reason=args.egress_reason,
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
    if state["status"] in {
        "awaiting_edl", "awaiting_approval", "awaiting_preview", "verification_limit"
    }:
        print(state["next_action"])
        raise SystemExit(3)
    print(f"project: PASS — {state['output']}")
    print(f"timeline: {state['timeline']}")
    print(state["next_action"])


if __name__ == "__main__":
    main()
