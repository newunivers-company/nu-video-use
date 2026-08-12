from __future__ import annotations

import json
from pathlib import Path

import project
import pytest


def approve(edit: Path, edl: Path):
    strategy = edit / "strategy.json"
    strategy.write_text('{"direction": "approved"}', encoding="utf-8")
    return project.approve_project(
        edit, strategy_path=strategy, edl_path=edl, approved_by="test-operator"
    )


def test_project_waits_for_edl_after_successful_preparation(tmp_path, monkeypatch):
    sources = tmp_path / "sources"
    sources.mkdir()
    edit = tmp_path / "edit"
    commands = []
    monkeypatch.setattr(project, "_run_command", lambda command: commands.append(command) or 0)

    state = project.run_project(
        sources_dir=sources,
        edit_dir=edit,
        edl_path=edit / "edl.json",
        output=edit / "preview.mp4",
        engine="local",
        language="ko",
        num_speakers=2,
        diarize=True,
        detect_events=True,
    )

    assert state["status"] == "awaiting_edl"
    assert [stage["name"] for stage in state["stages"]] == ["inventory", "transcribe", "pack"]
    transcribe = commands[1]
    assert "--language" in transcribe and "ko" in transcribe
    assert "--num-speakers" in transcribe and "--diarize" in transcribe
    persisted = json.loads((edit / "project-run.json").read_text(encoding="utf-8"))
    assert persisted["status"] == "awaiting_edl"


def test_project_finish_runs_every_machine_gate_in_order(tmp_path, monkeypatch):
    sources = tmp_path / "sources"
    sources.mkdir()
    edit = tmp_path / "edit"
    edit.mkdir()
    edl = edit / "edl.json"
    edl.write_text("{}", encoding="utf-8")
    approve(edit, edl)
    commands = []
    def run(command):
        commands.append(command)
        if command[1].endswith("render.py"):
            staged = Path(command[command.index("-o") + 1])
            staged.parent.mkdir(parents=True, exist_ok=True)
            staged.write_bytes(b"complete-render")
        elif command[1].endswith("verify.py"):
            report = Path(command[command.index("--json") + 1])
            report.parent.mkdir(parents=True, exist_ok=True)
            report.write_text('{"passed": true}', encoding="utf-8")
        return 0

    monkeypatch.setattr(project, "_run_command", run)

    preview = project.run_project(
        sources_dir=sources,
        edit_dir=edit,
        edl_path=edl,
        output=edit / "preview.mp4",
        engine="local",
        skip_prepare=True,
    )
    assert preview["status"] == "passed_machine_gates"
    review = project.review_project(
        edit,
        strategy_path=edit / "strategy.json",
        edl_path=edl,
        reviewed_by="test-reviewer",
    )
    assert review["reviewed_by"] == "test-reviewer"
    commands.clear()
    state = project.run_project(
        sources_dir=sources,
        edit_dir=edit,
        edl_path=edl,
        output=edit / "final.mp4",
        mode="final",
        engine="local",
        skip_prepare=True,
    )

    assert state["status"] == "passed_machine_gates"
    assert [stage["name"] for stage in state["stages"]] == [
        "validate", "render", "verify", "timeline",
    ]
    render_command = commands[1]
    assert "--preview" not in render_command and "--draft" not in render_command
    assert "--build-subtitles" in render_command
    output = edit / "final.mp4"
    assert output.read_bytes() == b"complete-render"


def test_project_stops_at_first_failed_gate(tmp_path, monkeypatch):
    sources = tmp_path / "sources"
    sources.mkdir()
    edit = tmp_path / "edit"
    edit.mkdir()
    edl = edit / "edl.json"
    edl.write_text("{}", encoding="utf-8")
    approve(edit, edl)
    monkeypatch.setattr(project, "_run_command", lambda command: 2)

    try:
        project.run_project(
            sources_dir=sources,
            edit_dir=edit,
            edl_path=edl,
            output=edit / "preview.mp4",
            engine="local",
            skip_prepare=True,
        )
    except project.ProjectRunError as exc:
        assert exc.stage == "validate"
    else:
        raise AssertionError("project run should fail closed")
    state = json.loads((edit / "project-run.json").read_text(encoding="utf-8"))
    assert state["status"] == "failed"
    assert state["failed_stage"] == "validate"


def test_project_automatically_resumes_unchanged_prepare_stages(tmp_path, monkeypatch):
    sources = tmp_path / "sources"
    sources.mkdir()
    edit = tmp_path / "edit"
    commands = []

    def run(command):
        commands.append(command)
        script = Path(command[1]).name
        edit.mkdir(parents=True, exist_ok=True)
        if script == "inventory.py":
            (edit / "sources.json").write_text('{"sources": {}}', encoding="utf-8")
            report = Path(command[command.index("--json") + 1])
            report.write_text("{}", encoding="utf-8")
        elif script == "transcribe_batch.py":
            (edit / "transcripts").mkdir(exist_ok=True)
            (edit / "transcripts" / "A.json").write_text("{}", encoding="utf-8")
        elif script == "pack_transcripts.py":
            (edit / "takes_packed.md").write_text("packed", encoding="utf-8")
            report = Path(command[command.index("--report-json") + 1])
            report.write_text("{}", encoding="utf-8")
        return 0

    monkeypatch.setattr(project, "_run_command", run)
    kwargs = dict(
        sources_dir=sources,
        edit_dir=edit,
        edl_path=edit / "edl.json",
        output=edit / "preview.mp4",
        engine="local",
    )
    first = project.run_project(**kwargs)
    second = project.run_project(**kwargs)

    assert first["status"] == second["status"] == "awaiting_edl"
    assert len(commands) == 3
    assert all(stage["cached"] for stage in second["stages"])

    (edit / "transcripts" / "A.json").write_text('{"changed": true}', encoding="utf-8")
    third = project.run_project(**kwargs)
    assert Path(commands[-1][1]).name == "transcribe_batch.py"
    assert third["stages"][0]["cached"] is True
    assert third["stages"][1]["cached"] is False
    assert third["stages"][2]["cached"] is True


def test_project_failure_preserves_previous_public_output(tmp_path, monkeypatch):
    sources = tmp_path / "sources"
    sources.mkdir()
    edit = tmp_path / "edit"
    edit.mkdir()
    edl = edit / "edl.json"
    edl.write_text("{}", encoding="utf-8")
    approve(edit, edl)
    output = edit / "final.mp4"
    output.write_bytes(b"last-good")

    def run(command):
        if Path(command[1]).name == "render.py":
            staged = Path(command[command.index("-o") + 1])
            staged.write_bytes(b"partial")
            return 1
        return 0

    monkeypatch.setattr(project, "_run_command", run)
    with pytest.raises(project.ProjectRunError) as raised:
        project.run_project(
            sources_dir=sources,
            edit_dir=edit,
            edl_path=edl,
            output=output,
            engine="local",
            skip_prepare=True,
        )

    assert raised.value.stage == "render"
    assert output.read_bytes() == b"last-good"
    assert not list(edit.glob(".video-use-project-*"))


def test_project_requires_content_bound_approval_and_invalidates_edl_changes(
    tmp_path, monkeypatch
):
    sources = tmp_path / "sources"
    sources.mkdir()
    edit = tmp_path / "edit"
    edit.mkdir()
    edl = edit / "edl.json"
    edl.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(project, "_run_command", lambda command: 0)

    missing = project.run_project(
        sources_dir=sources,
        edit_dir=edit,
        edl_path=edl,
        output=edit / "preview.mp4",
        engine="local",
        skip_prepare=True,
    )
    assert missing["status"] == "awaiting_approval"

    approve(edit, edl)
    edl.write_text('{"changed": true}', encoding="utf-8")
    stale = project.run_project(
        sources_dir=sources,
        edit_dir=edit,
        edl_path=edl,
        output=edit / "preview.mp4",
        engine="local",
        skip_prepare=True,
    )
    assert stale["status"] == "awaiting_approval"
    assert "stale" in stale["next_action"]


def test_final_requires_passing_preview_for_same_approval(tmp_path, monkeypatch):
    sources = tmp_path / "sources"
    sources.mkdir()
    edit = tmp_path / "edit"
    edit.mkdir()
    edl = edit / "edl.json"
    edl.write_text("{}", encoding="utf-8")
    approve(edit, edl)
    monkeypatch.setattr(project, "_run_command", lambda command: 0)

    state = project.run_project(
        sources_dir=sources,
        edit_dir=edit,
        edl_path=edl,
        output=edit / "final.mp4",
        mode="final",
        engine="local",
        skip_prepare=True,
    )

    assert state["status"] == "awaiting_preview"
    assert state["stages"] == []
    assert "awaiting_preview" in (edit / "project.md").read_text(encoding="utf-8")


def test_editorial_review_rejects_changed_preview(tmp_path):
    edit = tmp_path / "edit"
    edit.mkdir()
    edl = edit / "edl.json"
    edl.write_text("{}", encoding="utf-8")
    approve(edit, edl)
    output = edit / "preview.mp4"
    report = edit / "verify/preview-report.json"
    output.write_bytes(b"approved preview")
    report.parent.mkdir()
    report.write_text('{"passed": true}', encoding="utf-8")
    approval_digest = project._file_digest(edit / project.APPROVAL_FILE)
    edl_digest = project._file_digest(edl)
    project.atomic_write_json(edit / project.LEDGER_FILE, {
        "version": 1,
        "verification_attempts": {},
        "previews": {str(edl_digest): {
            "passed": True,
            "approval_sha256": approval_digest,
            "output": str(output),
            "output_sha256": project._file_digest(output),
            "verify_report": str(report),
            "verify_report_sha256": project._file_digest(report),
        }},
    })
    output.write_bytes(b"changed after machine verification")

    with pytest.raises(project.ProjectPolicyError, match="changed after publication"):
        project.review_project(
            edit,
            strategy_path=edit / "strategy.json",
            edl_path=edl,
            reviewed_by="test-reviewer",
        )
