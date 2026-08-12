"""Run the complete video-use release gate from a local checkout."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class CheckSpec:
    name: str
    command: tuple[str, ...]


@dataclass
class CheckResult:
    name: str
    command: list[str]
    returncode: int
    duration_s: float
    output: str | None = None

    @property
    def passed(self) -> bool:
        return self.returncode == 0


Runner = Callable[..., subprocess.CompletedProcess]


def project_version(repo_root: Path) -> str:
    text = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    project = text.split("[project]", 1)
    if len(project) != 2:
        raise RuntimeError("pyproject.toml has no [project] section")
    project_section = project[1].split("\n[", 1)[0]
    match = re.search(
        r'^version\s*=\s*["\']([^"\']+)["\']', project_section, re.MULTILINE)
    if not match:
        raise RuntimeError("pyproject.toml has no project version")
    return match.group(1)


def base_checks(
    uv: str,
    git: str,
    *,
    skip_e2e: bool = False,
    skip_build: bool = False,
) -> list[CheckSpec]:
    checks = [
        CheckSpec("working diff", (git, "diff", "--check")),
        CheckSpec("staged diff", (git, "diff", "--cached", "--check")),
        CheckSpec("lockfile", (uv, "lock", "--check")),
        CheckSpec(
            "compile",
            (uv, "run", "python", "-m", "compileall", "-q", "helpers", "tests"),
        ),
        CheckSpec(
            "static analysis",
            (uv, "run", "ruff", "check", "helpers", "tests"),
        ),
        CheckSpec(
            "unit/integration + coverage",
            (
                uv, "run", "pytest", "-m", "not e2e", "-q",
                "--cov=helpers", "--cov-report=term",
            ),
        ),
    ]
    if not skip_e2e:
        checks.append(CheckSpec("ffmpeg e2e", (uv, "run", "pytest", "-m", "e2e", "-q")))
    if not skip_build:
        checks.append(CheckSpec("package build", (uv, "build")))
    return checks


def run_check(
    spec: CheckSpec,
    repo_root: Path,
    *,
    capture: bool = False,
    runner: Runner = subprocess.run,
) -> CheckResult:
    started = time.monotonic()
    completed = runner(
        list(spec.command),
        cwd=repo_root,
        text=True,
        capture_output=capture,
    )
    output = None
    if capture:
        output = "\n".join(part for part in (completed.stdout, completed.stderr) if part).strip()
    return CheckResult(
        name=spec.name,
        command=list(spec.command),
        returncode=completed.returncode,
        duration_s=round(time.monotonic() - started, 3),
        output=output or None,
    )


def run_checks(
    checks: Sequence[CheckSpec],
    repo_root: Path,
    *,
    capture: bool = False,
    keep_going: bool = False,
    runner: Runner = subprocess.run,
) -> list[CheckResult]:
    results: list[CheckResult] = []
    for spec in checks:
        if not capture:
            print(f"\n[release-check] {spec.name}", flush=True)
        result = run_check(spec, repo_root, capture=capture, runner=runner)
        results.append(result)
        if not result.passed and not keep_going:
            break
    return results


def worktree_changes(repo_root: Path, git: str, runner: Runner = subprocess.run) -> list[str]:
    completed = runner(
        [git, "status", "--porcelain"],
        cwd=repo_root,
        text=True,
        capture_output=True,
    )
    if completed.returncode != 0:
        raise RuntimeError("could not inspect git worktree")
    return [line for line in completed.stdout.splitlines() if line.strip()]


def find_built_artifacts(repo_root: Path, version: str) -> tuple[Path, Path]:
    dist = repo_root / "dist"
    wheel = dist / f"video_use-{version}-py3-none-any.whl"
    sdist = dist / f"video_use-{version}.tar.gz"
    missing = [str(path) for path in (wheel, sdist) if not path.is_file()]
    if missing:
        raise RuntimeError(f"build did not produce expected artifacts: {', '.join(missing)}")
    return wheel, sdist


def artifact_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def wheel_checks(uv: str, wheel: Path, version: str, venv: Path) -> list[CheckSpec]:
    if sys.platform == "win32":
        python = venv / "Scripts" / "python.exe"
        cli = venv / "Scripts" / "video-use.exe"
    else:
        python = venv / "bin" / "python"
        cli = venv / "bin" / "video-use"
    import_probe = (
        "from importlib.metadata import version; "
        "from importlib.resources import files; "
        "import helpers.asr_dataset, helpers.asr_quality_expansion, "
        "helpers.asr_stability, helpers.credentials, helpers.data_policy, "
        "helpers.ingest, helpers.inventory, "
        "helpers.archive_audit, helpers.archive_experiment, helpers.experiment, "
        "helpers.project, helpers.rebase_project, helpers.restore_experiment, "
        "helpers.transcribe, helpers.video_use; "
        f"assert version('video-use') == {version!r}; "
        "assert files('helpers').joinpath('asr_models.json').is_file(); "
        "assert files('helpers').joinpath('edl.schema.json').is_file()"
    )
    return [
        CheckSpec("clean venv", (uv, "venv", "--python", sys.executable, str(venv))),
        CheckSpec(
            "install wheel",
            (uv, "pip", "install", "--link-mode", "copy", "--python", str(python), str(wheel)),
        ),
        CheckSpec("wheel imports", (str(python), "-c", import_probe)),
        CheckSpec("wheel version", (str(cli), "version")),
        CheckSpec("wheel experiment archive CLI", (str(cli), "archive-experiment", "--help")),
        CheckSpec("wheel experiment lifecycle CLI", (str(cli), "experiment", "--help")),
        CheckSpec("wheel archive audit CLI", (str(cli), "archive-audit", "--help")),
        CheckSpec("wheel experiment restore CLI", (str(cli), "restore-experiment", "--help")),
        CheckSpec("wheel ingest CLI", (str(cli), "ingest", "--help")),
        CheckSpec("wheel inventory CLI", (str(cli), "inventory", "--help")),
        CheckSpec("wheel project CLI", (str(cli), "project", "--help")),
        CheckSpec("wheel rebase CLI", (str(cli), "rebase", "--help")),
        CheckSpec("wheel ASR dataset CLI", (str(cli), "asr-dataset", "--help")),
        CheckSpec(
            "wheel ASR quality expansion CLI",
            (str(cli), "asr-quality-expansion", "--help"),
        ),
        CheckSpec("wheel ASR regression CLI", (str(cli), "asr-regression", "--help")),
        CheckSpec("wheel ASR stability CLI", (str(cli), "asr-stability", "--help")),
        CheckSpec("wheel validate CLI", (str(cli), "validate", "--help")),
        CheckSpec("wheel render CLI", (str(cli), "render", "--help")),
        CheckSpec("wheel doctor", (str(cli), "doctor", "--json")),
    ]


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Run the complete local release gate")
    ap.add_argument("--skip-e2e", action="store_true", help="Skip real ffmpeg renders")
    ap.add_argument("--skip-build", action="store_true", help="Skip package and wheel checks")
    ap.add_argument("--allow-dirty", action="store_true", help="Allow uncommitted changes")
    ap.add_argument("--keep-going", action="store_true", help="Run all checks after a failure")
    ap.add_argument("--json", action="store_true", help="Emit one JSON report")
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT, help=argparse.SUPPRESS)
    return ap


def main() -> None:
    args = parser().parse_args()
    repo_root = args.repo_root.expanduser().resolve()
    if not (repo_root / "pyproject.toml").is_file() or not (repo_root / "tests").is_dir():
        raise SystemExit("release-check must run from a video-use repository checkout")

    uv = shutil.which("uv")
    git = shutil.which("git")
    if not uv or not git:
        raise SystemExit("release-check requires uv and git on PATH")

    changes = worktree_changes(repo_root, git)
    if changes and not args.allow_dirty:
        raise SystemExit("release-check requires a clean worktree (or pass --allow-dirty)")
    if changes and not args.json:
        print(f"[release-check] warning: allowing {len(changes)} dirty path(s)")

    version = project_version(repo_root)
    started = time.monotonic()
    results = run_checks(
        base_checks(uv, git, skip_e2e=args.skip_e2e, skip_build=args.skip_build),
        repo_root,
        capture=args.json,
        keep_going=args.keep_going,
    )

    artifacts: list[dict[str, str | int]] = []
    passed = all(result.passed for result in results)
    if passed and not args.skip_build:
        wheel, sdist = find_built_artifacts(repo_root, version)
        with tempfile.TemporaryDirectory(prefix="video-use-release-check-") as temp_dir:
            clean_results = run_checks(
                wheel_checks(uv, wheel, version, Path(temp_dir) / "venv"),
                repo_root,
                capture=args.json,
                keep_going=args.keep_going,
            )
        results.extend(clean_results)
        passed = all(result.passed for result in results)
        artifacts = [
            {"path": str(path.relative_to(repo_root)), "size": path.stat().st_size,
             "sha256": artifact_sha256(path)}
            for path in (wheel, sdist)
        ]

    report = {
        "version": version,
        "passed": passed,
        "dirty_paths": len(changes),
        "duration_s": round(time.monotonic() - started, 3),
        "checks": [asdict(result) | {"passed": result.passed} for result in results],
        "artifacts": artifacts,
    }
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print("\n[release-check] " + ("PASS" if passed else "FAIL"))
        print(f"version={version} checks={len(results)} duration={report['duration_s']}s")
        for artifact in artifacts:
            print(f"{artifact['sha256']}  {artifact['path']}")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
