"""Unified command-line entry point for video-use.

The individual helpers remain directly executable for agent workflows.  This
front door makes installation verifiable and gives operators one discoverable
command without coupling the helpers into a long-running service.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


HELPERS = Path(__file__).resolve().parent
REPO_ROOT = HELPERS.parent

COMMANDS = {
    "transcribe": "transcribe_batch.py",
    "transcribe-one": "transcribe.py",
    "asr-local": "asr_local.py",
    "asr-eval": "asr_eval.py",
    "pack": "pack_transcripts.py",
    "validate": "validate_edl.py",
    "render": "render.py",
    "verify": "verify.py",
    "timeline": "timeline_view.py",
    "grade": "grade.py",
}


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
    if os.environ.get("ELEVENLABS_API_KEY"):
        return True
    dotenv = REPO_ROOT / ".env"
    if not dotenv.exists():
        return False
    try:
        return any(
            line.startswith("ELEVENLABS_API_KEY=") and bool(line.partition("=")[2].strip())
            for line in dotenv.read_text(encoding="utf-8").splitlines()
        )
    except OSError:
        return False


def doctor() -> tuple[dict, bool]:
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
    report = {
        "python": sys.version.split()[0],
        "required_commands": required_commands,
        "required_packages": required_packages,
        "elevenlabs_key": "configured" if _has_api_key() else "not configured (local ASR still works)",
        "local_asr": {
            "whisperx_python": str(whisperx) if whisperx.is_file() else None,
            "qwen_python": str(qwen) if qwen.is_file() else None,
        },
        "optional_commands": optional_commands,
    }
    healthy = all(required_commands.values()) and all(required_packages.values())
    return report, healthy


def _print_doctor(report: dict, healthy: bool) -> None:
    print(f"video-use doctor: {'PASS' if healthy else 'FAIL'}")
    print(f"  Python: {report['python']}")
    for name, value in report["required_commands"].items():
        print(f"  {name}: {value or 'MISSING'}")
    for name, value in report["required_packages"].items():
        print(f"  Python package {name}: {'OK' if value else 'MISSING'}")
    print(f"  ElevenLabs: {report['elevenlabs_key']}")
    for name, value in report["local_asr"].items():
        print(f"  {name}: {value or 'not installed'}")
    for name, value in report["optional_commands"].items():
        print(f"  optional {name}: {value or 'not installed'}")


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
        report, healthy = doctor()
        if "--json" in args:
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
