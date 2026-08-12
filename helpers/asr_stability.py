"""Compare repeated ASR quality reports, lexical outputs, and provider telemetry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    from asr_eval import lexical_hypothesis, normalize_for_cer
except ImportError:
    from helpers.asr_eval import lexical_hypothesis, normalize_for_cer


STABILITY_PROFILES = {
    "standard": {
        "min_text_stability": 0.70,
        "min_cut_stability": 1.0,
        "max_mean_cer_range": 0.01,
        "max_clip_cer_range": 0.05,
    },
    "release": {
        "min_text_stability": 0.75,
        "min_cut_stability": 1.0,
        "max_mean_cer_range": 0.005,
        "max_clip_cer_range": 0.04,
    },
}


def _load(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return payload


def analyze(
    runs: list[tuple[str, Path, Path]],
    *,
    min_text_stability: float = 0.70,
    min_cut_stability: float = 1.0,
    max_mean_cer_range: float = 0.01,
    max_clip_cer_range: float = 0.05,
) -> dict:
    if len(runs) < 2:
        raise ValueError("stability analysis requires at least two runs")
    labels = [label for label, _, _ in runs]
    if len(set(labels)) != len(labels):
        raise ValueError("run labels must be unique")

    run_payloads = []
    clip_sets = []
    for label, report_path, transcripts in runs:
        report = _load(report_path)
        rows = {
            str(row["clip"]): row
            for row in report.get("rows", [])
            if isinstance(row, dict) and row.get("clip")
        }
        clip_sets.append(set(rows))
        lexical = {}
        provider = []
        timestamp_repairs = 0
        for clip_id in rows:
            transcript = _load(transcripts / f"{clip_id}.json")
            lexical[clip_id] = normalize_for_cer(lexical_hypothesis(transcript))
            engine = transcript.get("_engine")
            if isinstance(engine, dict):
                timestamp_repairs += int(engine.get("timestamp_repairs") or 0)
            route = transcript.get("_video_use", {}).get("route", {})
            metadata = route.get("text_provider_metadata") if isinstance(route, dict) else None
            if isinstance(metadata, dict):
                provider.append(metadata)
        costs = [
            metadata.get("billing", {}).get("actual_cost")
            for metadata in provider
            if isinstance(metadata.get("billing"), dict)
            and metadata.get("billing", {}).get("actual_cost") is not None
        ]
        request_walls = [
            float(metadata["request_wall_s"])
            for metadata in provider
            if metadata.get("request_wall_s") is not None
        ]
        route_walls = []
        for clip_id in rows:
            transcript = _load(transcripts / f"{clip_id}.json")
            route = transcript.get("_video_use", {}).get("route", {})
            if isinstance(route, dict) and route.get("route_wall_s") is not None:
                route_walls.append(float(route["route_wall_s"]))
        run_payloads.append({
            "label": label,
            "report_path": str(report_path.resolve()),
            "transcripts": str(transcripts.resolve()),
            "rows": rows,
            "lexical": lexical,
            "summary": report.get("summary", {}),
            "gate_passed": report.get("gate", {}).get("passed"),
            "telemetry": {
                "hosted_calls": len(provider),
                "submitted_audio_s": round(sum(
                    float(metadata.get("submitted_audio_s") or 0) for metadata in provider
                ), 3),
                "request_attempts": sum(
                    int(metadata.get("request_attempts") or 1) for metadata in provider
                ),
                "retry_count": sum(
                    int(metadata.get("retry_count") or 0) for metadata in provider
                ),
                "request_wall_s_sum": round(sum(request_walls), 3),
                "request_wall_s_max": round(max(request_walls), 3) if request_walls else None,
                "route_wall_s": round(max(route_walls), 3) if route_walls else None,
                "timestamp_repairs": timestamp_repairs,
                "actual_cost": round(sum(float(value) for value in costs), 6) if costs else None,
                "actual_cost_status": "returned" if costs else "not_returned_by_provider",
            },
        })

    common = set.intersection(*clip_sets)
    if not common:
        raise ValueError("runs have no common scored clips")
    per_clip = []
    for clip_id in sorted(common):
        texts = [run["lexical"][clip_id] for run in run_payloads]
        cers = [float(run["rows"][clip_id]["cer"]) for run in run_payloads]
        gaps = [int(run["rows"][clip_id].get("n_gaps", 0)) for run in run_payloads]
        auto_gaps = [
            int(run["rows"][clip_id].get("n_auto_gaps", 0)) for run in run_payloads
        ]
        per_clip.append({
            "clip": clip_id,
            "normalized_text_stable": len(set(texts)) == 1,
            "normalized_text_variants": len(set(texts)),
            "cer_by_run": dict(zip(labels, cers, strict=True)),
            "cer_range": round(max(cers) - min(cers), 4),
            "gaps_by_run": dict(zip(labels, gaps, strict=True)),
            "auto_gaps_by_run": dict(zip(labels, auto_gaps, strict=True)),
            "cut_topology_stable": len(set(zip(gaps, auto_gaps, strict=True))) == 1,
        })
    stable = sum(row["normalized_text_stable"] for row in per_clip)
    cut_stable = sum(row["cut_topology_stable"] for row in per_clip)
    public_runs = [
        {
            key: value for key, value in run.items()
            if key not in {"rows", "lexical"}
        }
        for run in run_payloads
    ]
    mean_cers = [float(run.get("summary", {}).get("cer") or 0) for run in run_payloads]
    text_stability_rate = round(stable / len(common), 4)
    cut_stability_rate = round(cut_stable / len(common), 4)
    mean_cer_range = round(max(mean_cers) - min(mean_cers), 4)
    observed_max_clip_range = max(row["cer_range"] for row in per_clip)
    quality_gates_passed = all(run["gate_passed"] is True for run in run_payloads)
    issues = []
    if text_stability_rate < min_text_stability:
        issues.append(
            f"normalized text stability {text_stability_rate:.1%} is below "
            f"{min_text_stability:.1%}"
        )
    if cut_stability_rate < min_cut_stability:
        issues.append(
            f"cut topology stability {cut_stability_rate:.1%} is below "
            f"{min_cut_stability:.1%}"
        )
    if mean_cer_range > max_mean_cer_range:
        issues.append(
            f"mean CER range {mean_cer_range:.1%} exceeds {max_mean_cer_range:.1%}"
        )
    if observed_max_clip_range > max_clip_cer_range:
        issues.append(
            f"max per-clip CER range {observed_max_clip_range:.1%} exceeds "
            f"{max_clip_cer_range:.1%}"
        )
    if not quality_gates_passed:
        issues.append("one or more constituent quality gates failed")
    return {
        "document_type": "nu_video_use_asr_stability_report",
        "schema_version": "1.0",
        "n_runs": len(runs),
        "n_common_clips": len(common),
        "normalized_text_stable_clips": stable,
        "normalized_text_stability_rate": text_stability_rate,
        "cut_topology_stable_clips": cut_stable,
        "cut_topology_stability_rate": cut_stability_rate,
        "mean_cer_by_run": dict(zip(labels, mean_cers, strict=True)),
        "mean_cer_range": mean_cer_range,
        "max_clip_cer_range": observed_max_clip_range,
        "all_gates_passed": quality_gates_passed,
        "gate": {
            "passed": not issues,
            "issues": issues,
            "thresholds": {
                "min_text_stability": min_text_stability,
                "min_cut_stability": min_cut_stability,
                "max_mean_cer_range": max_mean_cer_range,
                "max_clip_cer_range": max_clip_cer_range,
            },
        },
        "runs": public_runs,
        "clips": per_clip,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        nargs=3,
        action="append",
        metavar=("LABEL", "REPORT_JSON", "TRANSCRIPTS_DIR"),
        required=True,
    )
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument(
        "--profile", choices=sorted(STABILITY_PROFILES), default="standard"
    )
    parser.add_argument("--min-text-stability", type=float)
    parser.add_argument("--min-cut-stability", type=float)
    parser.add_argument("--max-mean-cer-range", type=float)
    parser.add_argument("--max-clip-cer-range", type=float)
    args = parser.parse_args()
    thresholds = {
        name: getattr(args, name)
        if getattr(args, name) is not None
        else STABILITY_PROFILES[args.profile][name]
        for name in STABILITY_PROFILES[args.profile]
    }
    result = analyze(
        [
            (label, Path(report), Path(transcripts))
            for label, report, transcripts in args.run
        ],
        **thresholds,
    )
    result["profile"] = args.profile
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        key: result[key] for key in (
            "n_runs", "n_common_clips", "normalized_text_stable_clips",
            "normalized_text_stability_rate", "mean_cer_by_run", "mean_cer_range",
            "max_clip_cer_range", "all_gates_passed",
            "cut_topology_stability_rate", "gate",
        )
    }, indent=2))
    if not result["gate"]["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
