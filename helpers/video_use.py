"""Unified command-line entry point for video-use.

The individual helpers remain directly executable for agent workflows.  This
front door makes installation verifiable and gives operators one discoverable
command without coupling the helpers into a long-running service.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

try:
    from .credentials import load_env_value
except ImportError:
    from credentials import load_env_value


HELPERS = Path(__file__).resolve().parent
REPO_ROOT = HELPERS.parent

COMMANDS = {
    "archive-audit": "archive_audit.py",
    "archive-experiment": "archive_experiment.py",
    "experiment": "experiment.py",
    "ingest": "ingest.py",
    "inventory": "inventory.py",
    "transcribe": "transcribe_batch.py",
    "transcribe-one": "transcribe.py",
    "asr-local": "asr_local.py",
    "asr-eval": "asr_eval.py",
    "asr-dataset": "asr_dataset.py",
    "asr-quality-expansion": "asr_quality_expansion.py",
    "asr-regression": "asr_eval.py",
    "asr-stability": "asr_stability.py",
    "pack": "pack_transcripts.py",
    "validate": "validate_edl.py",
    "render": "render.py",
    "release-check": "release_check.py",
    "release-evidence": "release_evidence.py",
    "release-finalize": "release_finalize.py",
    "verify": "verify.py",
    "timeline": "timeline_view.py",
    "grade": "grade.py",
    "project": "project.py",
    "rebase": "rebase_project.py",
    "restore-experiment": "restore_experiment.py",
}

MIN_FREE_DISK_BYTES = 10 * 1024 ** 3


def _tool_version(command: str) -> str | None:
    path = shutil.which(command)
    if not path:
        return None
    try:
        proc = subprocess.run(
            [path, "-version" if command in {"ffmpeg", "ffprobe"} else "--version"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    line = (proc.stdout or proc.stderr).strip().splitlines()
    return line[0] if line else path


def _has_api_key() -> bool:
    return bool(load_env_value("ELEVENLABS_API_KEY", repo_root=REPO_ROOT))


def _command_text(command: list[str], timeout: int = 15) -> str | None:
    try:
        proc = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    return (proc.stdout or "") + (proc.stderr or "")


def _ffmpeg_capabilities() -> dict[str, bool]:
    filters = _command_text(["ffmpeg", "-hide_banner", "-filters"]) or ""
    encoders = _command_text(["ffmpeg", "-hide_banner", "-encoders"]) or ""
    return {
        "filter_subtitles": " subtitles " in filters,
        "filter_overlay": " overlay " in filters,
        "filter_loudnorm": " loudnorm " in filters,
        "filter_zscale": " zscale " in filters,
        "filter_tonemap": " tonemap " in filters,
        "filter_crop": " crop " in filters,
        "filter_atempo": " atempo " in filters,
        "filter_amix": " amix " in filters,
        "filter_alimiter": " alimiter " in filters,
        "filter_xfade": " xfade " in filters,
        "filter_acrossfade": " acrossfade " in filters,
        "encoder_libx264": " libx264 " in encoders,
        "encoder_aac": " aac " in encoders,
    }


def _deep_asr_probe(python: Path, modules: list[str]) -> dict:
    if not python.is_file():
        return {
            "available": False,
            "import_ok": None,
            "cuda_available": None,
            "passed": None,
            "detail": "not installed",
        }
    imports = "; ".join(f"import {module}" for module in modules)
    code = (
        f"{imports}; import json, torch; "
        "print(json.dumps({'torch': torch.__version__, "
        "'cuda_available': bool(torch.cuda.is_available())}))"
    )
    output = _command_text([str(python), "-c", code], timeout=30)
    if output is None:
        return {
            "available": True,
            "import_ok": False,
            "cuda_available": None,
            "passed": False,
            "detail": "import/CUDA probe failed",
        }
    try:
        payload = json.loads(output.strip().splitlines()[-1])
        cuda_available = payload.get("cuda_available") is True
        torch_version = str(payload["torch"])
    except (json.JSONDecodeError, KeyError, TypeError):
        return {
            "available": True,
            "import_ok": False,
            "cuda_available": None,
            "passed": False,
            "detail": "probe returned invalid JSON",
        }
    return {
        "available": True,
        "import_ok": True,
        "cuda_available": cuda_available,
        "passed": cuda_available,
        "detail": f"torch={torch_version} cuda_available={cuda_available}",
    }


def doctor(
    *,
    deep: bool = False,
    project_dir: Path | None = None,
    route: str | None = None,
) -> tuple[dict, bool]:
    if route in {"local", "quality", "whisperx", "qwen3"}:
        deep = True
    required_commands = {name: _tool_version(name) for name in ("ffmpeg", "ffprobe")}
    required_packages = {
        name: importlib.util.find_spec(module) is not None
        for name, module in (("requests", "requests"), ("pillow", "PIL"), ("numpy", "numpy"))
    }
    optional_commands = {
        name: _tool_version(name) for name in ("node", "npm", "yt-dlp", "nvidia-smi")
    }

    whisperx = Path(
        os.environ.get(
            "VIDEO_USE_WHISPERX_PYTHON",
            str(Path.home() / "asr-lab/envs/whisperx/bin/python"),
        )
    ).expanduser()
    qwen = Path(
        os.environ.get(
            "VIDEO_USE_QWEN_PYTHON",
            str(Path.home() / "asr-lab/envs/qwen/bin/python"),
        )
    ).expanduser()
    disk_path = (project_dir or Path.cwd()).expanduser().resolve()
    try:
        disk = shutil.disk_usage(disk_path)
        disk_report = {
            "path": str(disk_path),
            "free_bytes": disk.free,
            "free_gib": round(disk.free / 1024 ** 3, 1),
            "minimum_gib": round(MIN_FREE_DISK_BYTES / 1024 ** 3, 1),
            "passed": disk.free >= MIN_FREE_DISK_BYTES,
        }
    except OSError as exc:
        disk_report = {
            "path": str(disk_path), "free_bytes": None, "free_gib": None,
            "minimum_gib": round(MIN_FREE_DISK_BYTES / 1024 ** 3, 1),
            "passed": False, "error": str(exc),
        }

    capabilities = _ffmpeg_capabilities() if all(required_commands.values()) else {}
    deep_asr = None
    if deep:
        deep_asr = {
            "whisperx": _deep_asr_probe(whisperx, ["whisperx"]),
            "qwen": _deep_asr_probe(qwen, ["transformers", "speechbrain"]),
        }

    has_api_key = _has_api_key()
    route_issues: list[str] = []
    if route in {"scribe", "quality"} and not has_api_key:
        route_issues.append("ElevenLabs API key is not configured")
    route_engines = {
        "local": ("whisperx", "qwen"),
        "quality": ("whisperx", "qwen"),
        "whisperx": ("whisperx",),
        "qwen3": ("qwen",),
    }.get(route, ())
    for engine in route_engines:
        item = deep_asr[engine] if deep_asr is not None else None
        if item is None or not item.get("available"):
            route_issues.append(f"{engine} environment is not installed")
        elif not item.get("import_ok"):
            route_issues.append(f"{engine} imports failed")
        elif not item.get("cuda_available"):
            route_issues.append(f"{engine} CUDA is unavailable")
    route_ready = None if route is None else not route_issues

    report = {
        "python": sys.version.split()[0],
        "required_commands": required_commands,
        "required_packages": required_packages,
        "elevenlabs_key": "configured" if has_api_key else "not configured (local ASR still works)",
        "local_asr": {
            "whisperx_python": str(whisperx) if whisperx.is_file() else None,
            "qwen_python": str(qwen) if qwen.is_file() else None,
        },
        "ffmpeg_capabilities": capabilities,
        "storage": disk_report,
        "deep": deep,
        "deep_local_asr": deep_asr,
        "route": route,
        "route_ready": route_ready,
        "route_issues": route_issues,
        "optional_commands": optional_commands,
    }
    deep_failures = (
        deep_asr is not None
        and any(item["available"] and not item["passed"] for item in deep_asr.values())
    )
    healthy = (
        all(required_commands.values())
        and all(required_packages.values())
        and bool(capabilities)
        and all(capabilities.values())
        and disk_report["passed"]
        and not deep_failures
        and route_ready is not False
    )
    return report, healthy


def _print_doctor(report: dict, healthy: bool) -> None:
    print(f"video-use doctor: {'PASS' if healthy else 'FAIL'}")
    print(f"  Python: {report['python']}")
    for name, value in report["required_commands"].items():
        print(f"  {name}: {value or 'MISSING'}")
    for name, value in report["required_packages"].items():
        print(f"  Python package {name}: {'OK' if value else 'MISSING'}")
    print(f"  ElevenLabs: {report['elevenlabs_key']}")
    for name, value in report["ffmpeg_capabilities"].items():
        print(f"  ffmpeg {name}: {'OK' if value else 'MISSING'}")
    storage = report["storage"]
    print(f"  storage: {storage.get('free_gib')} GiB free at {storage['path']} "
          f"({'OK' if storage['passed'] else 'LOW'})")
    for name, value in report["local_asr"].items():
        print(f"  {name}: {value or 'not installed'}")
    for name, value in report["optional_commands"].items():
        print(f"  optional {name}: {value or 'not installed'}")
    if report.get("deep_local_asr"):
        for name, value in report["deep_local_asr"].items():
            status = "OK" if value["passed"] else ("SKIP" if not value["available"] else "FAIL")
            print(f"  deep {name}: {status} — {value['detail']}")
    if report.get("route"):
        print(f"  route {report['route']}: {'READY' if report['route_ready'] else 'NOT READY'}")
        for issue in report["route_issues"]:
            print(f"    - {issue}")


def _usage() -> str:
    commands = "\n".join(f"  {name:<16} {script}" for name, script in COMMANDS.items())
    return f"""usage: video-use <command> [args...]

Commands:
  doctor           verify ffmpeg, Python deps, credentials, and optional tools
  version          print the installed package version
{commands}

Run `video-use <command> --help` for helper-specific options.
"""


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] in {"-h", "--help", "help"}:
        print(_usage())
        return

    command, args = sys.argv[1], sys.argv[2:]
    if command == "version":
        try:
            print(version("video-use"))
        except PackageNotFoundError:
            print("0+unknown")
        return
    if command == "doctor":
        doctor_parser = argparse.ArgumentParser(prog="video-use doctor")
        doctor_parser.add_argument("--json", action="store_true")
        doctor_parser.add_argument("--deep", action="store_true")
        doctor_parser.add_argument("--project-dir", type=Path, default=None)
        doctor_parser.add_argument(
            "--route",
            choices=["scribe", "local", "quality", "whisperx", "qwen3"],
            default=None,
        )
        doctor_args = doctor_parser.parse_args(args)
        report, healthy = doctor(
            deep=doctor_args.deep,
            project_dir=doctor_args.project_dir,
            route=doctor_args.route,
        )
        if doctor_args.json:
            print(json.dumps({**report, "passed": healthy}, ensure_ascii=False, indent=2))
        else:
            _print_doctor(report, healthy)
        raise SystemExit(0 if healthy else 1)

    script = COMMANDS.get(command)
    if not script:
        print(f"unknown command: {command}\n", file=sys.stderr)
        print(_usage(), file=sys.stderr)
        raise SystemExit(2)
    proc = subprocess.run([sys.executable, str(HELPERS / script), *args])
    raise SystemExit(proc.returncode)


if __name__ == "__main__":
    main()
