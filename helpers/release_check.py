"""Run the complete video-use release gate from a local checkout."""

from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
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
        checks.extend([
            CheckSpec(
                "ffmpeg e2e + coverage",
                (
                    uv, "run", "pytest", "-m", "e2e", "-q", "--cov=helpers",
                    "--cov-append", "--cov-report=", "--cov-fail-under=0",
                ),
            ),
            CheckSpec(
                "aggregate coverage >=65%",
                (uv, "run", "coverage", "report", "--fail-under=65"),
            ),
            CheckSpec(
                "coverage JSON",
                (uv, "run", "coverage", "json", "-o", "dist/coverage.json"),
            ),
            CheckSpec(
                "critical module coverage floors",
                (uv, "run", "python", "helpers/coverage_gate.py", "dist/coverage.json"),
            ),
        ])
    if not skip_build:
        checks.append(CheckSpec("package build", (uv, "build", "--clear")))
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


def git_release_identity(
    repo_root: Path,
    git: str,
    runner: Runner = subprocess.run,
) -> dict[str, str | int]:
    completed = runner(
        [git, "show", "-s", "--format=%H%n%ct", "HEAD"],
        cwd=repo_root,
        text=True,
        capture_output=True,
    )
    lines = completed.stdout.strip().splitlines() if completed.returncode == 0 else []
    if len(lines) != 2 or not lines[1].isdigit():
        raise RuntimeError("could not determine release commit identity")
    return {"git_commit": lines[0], "source_date_epoch": int(lines[1])}


def artifact_records(repo_root: Path, paths: Sequence[Path]) -> list[dict[str, str | int]]:
    return [
        {
            "path": str(path.relative_to(repo_root)),
            "size": path.stat().st_size,
            "sha256": artifact_sha256(path),
        }
        for path in paths
    ]


def normalize_sdist(path: Path, source_date_epoch: int) -> None:
    """Rewrite an sdist with stable tar metadata and a stable gzip header."""

    temporary = path.with_suffix(".tar.gz.tmp")
    try:
        with tarfile.open(path, "r:gz") as source, temporary.open("wb") as raw:
            with gzip.GzipFile(
                filename="",
                mode="wb",
                fileobj=raw,
                compresslevel=9,
                mtime=source_date_epoch,
            ) as compressed:
                with tarfile.open(
                    fileobj=compressed, mode="w", format=tarfile.PAX_FORMAT
                ) as target:
                    for original in source.getmembers():
                        member = copy.copy(original)
                        member.mtime = source_date_epoch
                        member.uid = 0
                        member.gid = 0
                        member.uname = ""
                        member.gname = ""
                        member.pax_headers = {}
                        contents = source.extractfile(original) if original.isfile() else None
                        try:
                            target.addfile(member, contents)
                        finally:
                            if contents is not None:
                                contents.close()
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def reproducibility_result(
    before: list[dict[str, str | int]],
    after: list[dict[str, str | int]],
) -> CheckResult:
    passed = before == after
    return CheckResult(
        name="reproducible artifact hashes",
        command=["compare", "artifact", "sha256"],
        returncode=0 if passed else 1,
        duration_s=0.0,
        output=None if passed else json.dumps({"first": before, "second": after}),
    )


def write_release_manifest(
    repo_root: Path,
    *,
    version: str,
    identity: dict[str, str | int],
    artifacts: list[dict[str, str | int]],
    results: Sequence[CheckResult],
) -> Path:
    path = repo_root / "dist" / "release-manifest.json"
    payload = {
        "document_type": "nu_video_use_release_manifest",
        "schema_version": "1.0",
        "version": version,
        **identity,
        "uv_lock_sha256": artifact_sha256(repo_root / "uv.lock"),
        "artifacts": artifacts,
        "checks": [
            {"name": result.name, "passed": result.passed, "duration_s": result.duration_s}
            for result in results
        ],
        "passed": all(result.passed for result in results),
    }
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)
    return path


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
        "helpers.project, helpers.rebase_project, helpers.release_evidence, "
        "helpers.release_finalize, "
        "helpers.restore_experiment, "
        "helpers.transcribe, helpers.video_use; "
        f"assert version('video-use') == {version!r}; "
        "assert helpers.release_evidence.load_manifest("
        "helpers.release_evidence.DEFAULT_MANIFEST)['version'] == 1; "
        "assert files('helpers').joinpath('asr_models.json').is_file(); "
        "assert files('helpers').joinpath('edl.schema.json').is_file(); "
        "assert files('helpers').joinpath('release-evidence.json').is_file()"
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
        CheckSpec("wheel release evidence CLI", (str(cli), "release-evidence", "--help")),
        CheckSpec("wheel release finalize CLI", (str(cli), "release-finalize", "--help")),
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


def sdist_checks(uv: str, sdist: Path, version: str, venv: Path) -> list[CheckSpec]:
    """Prove the normalized source archive still builds and installs cleanly."""

    if sys.platform == "win32":
        python = venv / "Scripts" / "python.exe"
        cli = venv / "Scripts" / "video-use.exe"
    else:
        python = venv / "bin" / "python"
        cli = venv / "bin" / "video-use"
    probe = (
        "from importlib.metadata import version; "
        "import helpers.release_finalize; "
        f"assert version('video-use') == {version!r}"
    )
    return [
        CheckSpec("clean sdist venv", (uv, "venv", "--python", sys.executable, str(venv))),
        CheckSpec(
            "install normalized sdist",
            (uv, "pip", "install", "--link-mode", "copy", "--python", str(python), str(sdist)),
        ),
        CheckSpec("sdist imports", (str(python), "-c", probe)),
        CheckSpec("sdist version", (str(cli), "version")),
    ]


def parser() -> argparse.ArgumentParser:  # pragma: no cover - clean-wheel CLI smoke
    ap = argparse.ArgumentParser(description="Run the complete local release gate")
    ap.add_argument("--skip-e2e", action="store_true", help="Skip real ffmpeg renders")
    ap.add_argument("--skip-build", action="store_true", help="Skip package and wheel checks")
    ap.add_argument("--allow-dirty", action="store_true", help="Allow uncommitted changes")
    ap.add_argument("--keep-going", action="store_true", help="Run all checks after a failure")
    ap.add_argument("--json", action="store_true", help="Emit one JSON report")
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT, help=argparse.SUPPRESS)
    return ap


def main() -> None:  # pragma: no cover - exercised by the complete release gate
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
    identity = git_release_identity(repo_root, git)
    os.environ["SOURCE_DATE_EPOCH"] = str(identity["source_date_epoch"])
    started = time.monotonic()
    results = run_checks(
        base_checks(uv, git, skip_e2e=args.skip_e2e, skip_build=args.skip_build),
        repo_root,
        capture=args.json,
        keep_going=args.keep_going,
    )

    artifacts: list[dict[str, str | int]] = []
    manifest_path: Path | None = None
    passed = all(result.passed for result in results)
    if passed and not args.skip_build:
        wheel, sdist = find_built_artifacts(repo_root, version)
        normalize_sdist(sdist, int(identity["source_date_epoch"]))
        first_artifacts = artifact_records(repo_root, (wheel, sdist))
        rebuild = run_check(
            CheckSpec("reproducible package rebuild", (uv, "build", "--clear")),
            repo_root,
            capture=args.json,
        )
        results.append(rebuild)
        if rebuild.passed:
            wheel, sdist = find_built_artifacts(repo_root, version)
            normalize_sdist(sdist, int(identity["source_date_epoch"]))
            artifacts = artifact_records(repo_root, (wheel, sdist))
            results.append(reproducibility_result(first_artifacts, artifacts))
        if all(result.passed for result in results):
            with tempfile.TemporaryDirectory(prefix="video-use-release-check-") as temp_dir:
                clean_results = run_checks(
                    wheel_checks(uv, wheel, version, Path(temp_dir) / "venv"),
                    repo_root,
                    capture=args.json,
                    keep_going=args.keep_going,
                )
                if all(result.passed for result in clean_results):
                    clean_results.extend(run_checks(
                        sdist_checks(uv, sdist, version, Path(temp_dir) / "sdist-venv"),
                        repo_root,
                        capture=args.json,
                        keep_going=args.keep_going,
                    ))
            results.extend(clean_results)
        passed = all(result.passed for result in results)
        if passed and not changes:
            manifest_path = write_release_manifest(
                repo_root,
                version=version,
                identity=identity,
                artifacts=artifacts,
                results=results,
            )

    report = {
        "version": version,
        "passed": passed,
        "dirty_paths": len(changes),
        "duration_s": round(time.monotonic() - started, 3),
        "checks": [asdict(result) | {"passed": result.passed} for result in results],
        "artifacts": artifacts,
        "release_manifest": (
            str(manifest_path.relative_to(repo_root)) if manifest_path is not None else None
        ),
    }
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print("\n[release-check] " + ("PASS" if passed else "FAIL"))
        print(f"version={version} checks={len(results)} duration={report['duration_s']}s")
        if manifest_path is not None:
            print(f"manifest={manifest_path.relative_to(repo_root)}")
        for artifact in artifacts:
            print(f"{artifact['sha256']}  {artifact['path']}")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
