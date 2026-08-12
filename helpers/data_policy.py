"""Validate the small project-level rights, consent, and egress contract."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class DataPolicyError(RuntimeError):
    """A project policy explicitly refused the requested processing route."""


HOSTED_ENGINES = {"scribe", "quality"}


def resolve_data_policy_path(explicit: Path | None, edit_dir: Path) -> Path | None:
    """Return an explicit policy or the conventional project policy, if present."""
    if explicit is not None:
        return explicit.expanduser().resolve()
    inferred = edit_dir.expanduser().resolve().parent / "dataset-policy.json"
    return inferred if inferred.is_file() else None


def validate_data_policy(path: Path, *, engine: str) -> dict[str, Any]:
    issues: list[dict[str, str]] = []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "path": str(path), "passed": False, "policy": None,
            "issues": [{"code": "policy_invalid", "message": str(exc)}],
        }
    if not isinstance(payload, dict):
        issues.append({"code": "policy_type", "message": "policy root must be an object"})
        payload = {}
    if payload.get("version") != 1:
        issues.append({"code": "policy_version", "message": "policy version must be 1"})
    if payload.get("rights_confirmed") is not True:
        issues.append({
            "code": "rights_unconfirmed",
            "message": "rights_confirmed must be true before processing",
        })
    if payload.get("consent_status") not in {"confirmed", "not_required"}:
        issues.append({
            "code": "consent_unconfirmed",
            "message": "consent_status must be confirmed or not_required",
        })
    external = payload.get("external_processing")
    if external not in {"allowed", "local_only"}:
        issues.append({
            "code": "external_processing",
            "message": "external_processing must be allowed or local_only",
        })
    if engine in {"scribe", "quality"} and external == "local_only":
        issues.append({
            "code": "egress_blocked",
            "message": (
                f"{engine} uploads audio to Scribe, but this project is marked local_only"
            ),
        })
    if not isinstance(payload.get("retention"), str) or not payload.get("retention", "").strip():
        issues.append({
            "code": "retention_missing",
            "message": "retention must describe how long source and generated data are kept",
        })
    return {
        "path": str(path.resolve()),
        "passed": not issues,
        "policy": payload,
        "issues": issues,
    }


def require_data_policy(
    path: Path | None,
    *,
    engine: str,
    allow_unmanaged_egress: bool = False,
    unmanaged_reason: str | None = None,
) -> dict[str, Any] | None:
    """Validate a discovered policy and raise before any media is processed."""
    if path is None:
        if engine in HOSTED_ENGINES:
            if not allow_unmanaged_egress:
                raise DataPolicyError(
                    f"{engine} is a hosted-egress route and requires dataset-policy.json; "
                    "use --allow-unmanaged-egress with --egress-reason only for an audited exception"
                )
            if not isinstance(unmanaged_reason, str) or not unmanaged_reason.strip():
                raise DataPolicyError(
                    "--allow-unmanaged-egress requires a non-empty --egress-reason"
                )
            return {
                "path": None,
                "passed": True,
                "exception": "unmanaged_egress",
                "reason": unmanaged_reason.strip(),
                "engine": engine,
                "issues": [],
            }
        return None
    report = validate_data_policy(path, engine=engine)
    if not report["passed"]:
        messages = "; ".join(issue["message"] for issue in report["issues"])
        raise DataPolicyError(messages)
    return report
