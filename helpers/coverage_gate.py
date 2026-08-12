"""Enforce ratcheted branch-coverage floors for release-critical modules."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

CRITICAL_COVERAGE_FLOORS = {
    "helpers/archive_experiment.py": 77.0,
    "helpers/experiment.py": 70.0,
    "helpers/release_evidence.py": 66.0,
    "helpers/release_check.py": 87.0,
    "helpers/release_finalize.py": 65.0,
    "helpers/asr_stability.py": 81.0,
    "helpers/project.py": 87.0,
    "helpers/verify.py": 78.0,
}


def assess_coverage(
    payload: dict[str, Any],
    floors: dict[str, float] | None = None,
) -> dict[str, Any]:
    floors = floors or CRITICAL_COVERAGE_FLOORS
    files = payload.get("files")
    issues = []
    checked = []
    if not isinstance(files, dict):
        return {"passed": False, "checked": [], "issues": ["coverage JSON has no files"]}
    for path, floor in floors.items():
        value = files.get(path)
        summary = value.get("summary") if isinstance(value, dict) else None
        percent = summary.get("percent_covered") if isinstance(summary, dict) else None
        if not isinstance(percent, (int, float)):
            issues.append(f"{path}: coverage result is missing")
            continue
        checked.append({"path": path, "percent": round(float(percent), 2), "floor": floor})
        if percent < floor:
            issues.append(f"{path}: {percent:.2f}% is below {floor:.2f}%")
    return {
        "document_type": "nu_video_use_critical_coverage_report",
        "schema_version": "1.0",
        "passed": not issues,
        "checked": checked,
        "issues": issues,
    }


def main() -> None:  # pragma: no cover - release CLI adapter
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("coverage_json", type=Path)
    args = ap.parse_args()
    try:
        payload = json.loads(args.coverage_json.read_text(encoding="utf-8"))
        report = assess_coverage(payload)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"coverage-gate: error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
