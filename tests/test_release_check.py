from __future__ import annotations

import json
import subprocess
import tarfile

import release_check
import video_use


def test_release_check_is_exposed_by_unified_cli():
    assert video_use.COMMANDS["release-check"] == "release_check.py"


def test_default_plan_contains_every_release_gate():
    checks = release_check.base_checks("/bin/uv", "/bin/git")
    assert [check.name for check in checks] == [
        "working diff",
        "staged diff",
        "lockfile",
        "compile",
        "static analysis",
        "unit/integration + coverage",
        "ffmpeg e2e + coverage",
        "aggregate coverage >=65%",
        "coverage JSON",
        "critical module coverage floors",
        "package build",
    ]
    assert checks[4].command[-3:] == ("check", "helpers", "tests")
    assert "--cov=helpers" in checks[5].command
    assert checks[-1].command == ("/bin/uv", "build", "--clear")


def test_fast_plan_can_skip_e2e_and_build():
    checks = release_check.base_checks("uv", "git", skip_e2e=True, skip_build=True)
    names = {check.name for check in checks}
    assert "ffmpeg e2e" not in names
    assert "ffmpeg e2e + coverage" not in names
    assert "aggregate coverage >=65%" not in names
    assert "coverage JSON" not in names
    assert "critical module coverage floors" not in names
    assert "package build" not in names


def test_run_checks_stops_at_first_failure(tmp_path):
    calls: list[list[str]] = []

    def runner(command, **kwargs):
        calls.append(command)
        returncode = 4 if command[0] == "fail" else 0
        return subprocess.CompletedProcess(command, returncode, stdout="", stderr="")

    checks = [
        release_check.CheckSpec("first", ("ok",)),
        release_check.CheckSpec("second", ("fail",)),
        release_check.CheckSpec("third", ("never",)),
    ]
    results = release_check.run_checks(checks, tmp_path, capture=True, runner=runner)
    assert [result.name for result in results] == ["first", "second"]
    assert calls == [["ok"], ["fail"]]
    assert not results[-1].passed


def test_keep_going_runs_remaining_checks(tmp_path):
    def runner(command, **kwargs):
        return subprocess.CompletedProcess(
            command, 1 if command[0] == "fail" else 0, stdout="", stderr="")

    checks = [
        release_check.CheckSpec("failure", ("fail",)),
        release_check.CheckSpec("after", ("ok",)),
    ]
    results = release_check.run_checks(
        checks, tmp_path, capture=True, keep_going=True, runner=runner)
    assert len(results) == 2
    assert not results[0].passed and results[1].passed


def test_worktree_changes_returns_porcelain_lines(tmp_path):
    def runner(command, **kwargs):
        return subprocess.CompletedProcess(
            command, 0, stdout=" M README.md\n?? new.py\n", stderr="")

    assert release_check.worktree_changes(tmp_path, "git", runner=runner) == [
        " M README.md",
        "?? new.py",
    ]


def test_project_version_reads_project_section(tmp_path):
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "video-use"\nversion = "2.4.6"\n', encoding="utf-8")
    assert release_check.project_version(tmp_path) == "2.4.6"


def test_artifacts_are_version_exact_and_hashed(tmp_path):
    dist = tmp_path / "dist"
    dist.mkdir()
    wheel = dist / "video_use-1.2.3-py3-none-any.whl"
    sdist = dist / "video_use-1.2.3.tar.gz"
    wheel.write_bytes(b"wheel")
    sdist.write_bytes(b"source")
    assert release_check.find_built_artifacts(tmp_path, "1.2.3") == (wheel, sdist)
    assert release_check.artifact_sha256(wheel) == (
        "ba59926159d2aa256eb8739b8da7e2b574b960e1202c6d624cbe981cef996c91")


def test_git_release_identity_uses_commit_and_timestamp(tmp_path):
    def runner(command, **kwargs):
        return subprocess.CompletedProcess(
            command, 0, stdout="a" * 40 + "\n1786500000\n", stderr="")

    assert release_check.git_release_identity(tmp_path, "git", runner=runner) == {
        "git_commit": "a" * 40,
        "source_date_epoch": 1786500000,
    }


def test_reproducibility_result_rejects_changed_hashes():
    first = [{"path": "dist/a.whl", "size": 1, "sha256": "a" * 64}]
    same = release_check.reproducibility_result(first, list(first))
    changed = release_check.reproducibility_result(
        first, [{"path": "dist/a.whl", "size": 1, "sha256": "b" * 64}])
    assert same.passed
    assert not changed.passed
    assert changed.output is not None


def test_sdist_normalization_removes_build_time_metadata(tmp_path):
    first = tmp_path / "first.tar.gz"
    second = tmp_path / "second.tar.gz"

    for path, mtime in ((first, 100), (second, 200)):
        payload = tmp_path / f"payload-{mtime}.txt"
        payload.write_text("same content\n", encoding="utf-8")
        with tarfile.open(path, "w:gz") as archive:
            info = archive.gettarinfo(str(payload), arcname="pkg/payload.txt")
            info.mtime = mtime
            with payload.open("rb") as contents:
                archive.addfile(info, contents)

    release_check.normalize_sdist(first, 1786500000)
    release_check.normalize_sdist(second, 1786500000)

    assert release_check.artifact_sha256(first) == release_check.artifact_sha256(second)


def test_release_manifest_binds_commit_lock_artifacts_and_checks(tmp_path):
    (tmp_path / "dist").mkdir()
    (tmp_path / "uv.lock").write_text("locked", encoding="utf-8")
    result = release_check.CheckResult("unit", ["pytest"], 0, 1.25)
    artifacts = [{"path": "dist/a.whl", "size": 1, "sha256": "a" * 64}]

    path = release_check.write_release_manifest(
        tmp_path,
        version="1.2.3",
        identity={"git_commit": "b" * 40, "source_date_epoch": 1786500000},
        artifacts=artifacts,
        results=[result],
    )

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["version"] == "1.2.3"
    assert payload["git_commit"] == "b" * 40
    assert payload["artifacts"] == artifacts
    assert payload["checks"] == [{"name": "unit", "passed": True, "duration_s": 1.25}]


def test_clean_wheel_plan_checks_imports_and_all_public_entrypoints(tmp_path):
    wheel = tmp_path / "video_use-1.2.3-py3-none-any.whl"
    checks = release_check.wheel_checks("uv", wheel, "1.2.3", tmp_path / "venv")
    assert [check.name for check in checks] == [
        "clean venv",
        "install wheel",
        "wheel imports",
        "wheel version",
        "wheel experiment archive CLI",
        "wheel experiment lifecycle CLI",
        "wheel archive audit CLI",
        "wheel experiment restore CLI",
        "wheel ingest CLI",
        "wheel inventory CLI",
        "wheel project CLI",
        "wheel rebase CLI",
        "wheel release evidence CLI",
        "wheel release finalize CLI",
        "wheel ASR dataset CLI",
        "wheel ASR quality expansion CLI",
        "wheel ASR regression CLI",
        "wheel ASR stability CLI",
        "wheel validate CLI",
        "wheel render CLI",
        "wheel doctor",
    ]


def test_normalized_sdist_is_installed_and_imported(tmp_path):
    sdist = tmp_path / "video_use-1.2.3.tar.gz"
    checks = release_check.sdist_checks("uv", sdist, "1.2.3", tmp_path / "venv")

    assert [check.name for check in checks] == [
        "clean sdist venv",
        "install normalized sdist",
        "sdist imports",
        "sdist version",
    ]
    assert str(sdist) in checks[1].command
