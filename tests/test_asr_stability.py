import json

import asr_stability


def write_run(root, label, text, cer, request_s, profile="release"):
    transcripts = root / label / "transcripts"
    transcripts.mkdir(parents=True)
    (transcripts / "clip.json").write_text(json.dumps({
        "text": text,
        "words": [{"text": text, "type": "word", "start": 0.0, "end": 1.0}],
        "_engine": {"timestamp_repairs": 1},
        "_video_use": {"route": {
            "route_wall_s": 2.0,
            "text_provider_metadata": {
                "submitted_audio_s": 1.0,
                "request_attempts": 1,
                "retry_count": 0,
                "request_wall_s": request_s,
                "billing": {"actual_cost": None},
            },
        }},
    }), encoding="utf-8")
    report = root / label / "report.json"
    report.write_text(json.dumps({
        "profile": profile,
        "rows": [{
            "clip": "clip", "cer": cer, "n_gaps": 2, "n_auto_gaps": 1,
        }],
        "summary": {"cer": cer},
        "gate": {"passed": True},
    }), encoding="utf-8")
    return label, report, transcripts


def test_stability_analysis_compares_text_cer_and_telemetry(tmp_path):
    runs = [
        write_run(tmp_path, "one", "같은 문장", 0.01, 0.5),
        write_run(tmp_path, "two", "같은 문장", 0.03, 0.7),
        write_run(tmp_path, "three", "다른 문장", 0.08, 0.9),
    ]

    result = asr_stability.analyze(
        runs,
        min_text_stability=0.0,
        max_mean_cer_range=0.10,
        max_clip_cer_range=0.10,
    )

    assert result["n_runs"] == 3
    assert result["normalized_text_stability_rate"] == 0.0
    assert result["mean_cer_range"] == 0.07
    assert result["max_clip_cer_range"] == 0.07
    assert result["all_gates_passed"] is True
    assert result["cut_topology_stability_rate"] == 1.0
    assert result["gate"]["passed"] is True
    assert result["runs"][0]["telemetry"]["hosted_calls"] == 1
    assert result["runs"][0]["telemetry"]["timestamp_repairs"] == 1
    assert result["runs"][0]["telemetry"]["actual_cost"] is None


def test_release_profile_is_stricter_than_standard():
    standard = asr_stability.STABILITY_PROFILES["standard"]
    release = asr_stability.STABILITY_PROFILES["release"]

    assert release["min_text_stability"] > standard["min_text_stability"]
    assert release["min_cut_stability"] == 1.0
    assert release["max_mean_cer_range"] < standard["max_mean_cer_range"]
    assert release["max_clip_cer_range"] < standard["max_clip_cer_range"]
    assert release["min_runs"] == 3
    assert release["min_common_clips"] == 18
    assert release["require_identical_clip_sets"] is True
    assert release["require_unique_run_identity"] is True
    assert release["require_quality_profile"] == "release"


def test_release_profile_rejects_two_runs_with_one_common_clip(tmp_path):
    runs = [
        write_run(tmp_path, "one", "같은 문장", 0.01, 0.5),
        write_run(tmp_path, "two", "같은 문장", 0.01, 0.7),
    ]

    result = asr_stability.analyze(
        runs, **asr_stability.STABILITY_PROFILES["release"]
    )

    assert result["gate"]["passed"] is False
    assert "run count 2 is below 3" in result["gate"]["issues"]
    assert "common clip count 1 is below 18" in result["gate"]["issues"]


def test_release_profile_rejects_reused_run_evidence(tmp_path):
    runs = [
        write_run(tmp_path, "one", "같은 문장", 0.01, 0.5),
        write_run(tmp_path, "two", "같은 문장", 0.01, 0.5),
        write_run(tmp_path, "three", "같은 문장", 0.01, 0.5),
    ]

    result = asr_stability.analyze(
        runs,
        **{
            **asr_stability.STABILITY_PROFILES["release"],
            "min_common_clips": 1,
        },
    )

    assert result["gate"]["passed"] is False
    assert any("reuse identical" in issue for issue in result["gate"]["issues"])


def test_release_profile_requires_release_quality_reports(tmp_path):
    runs = [
        write_run(tmp_path, "one", "문장 하나", 0.01, 0.5, profile="standard"),
        write_run(tmp_path, "two", "문장 둘", 0.01, 0.6, profile="release"),
        write_run(tmp_path, "three", "문장 셋", 0.01, 0.7, profile="release"),
    ]

    result = asr_stability.analyze(
        runs,
        **{
            **asr_stability.STABILITY_PROFILES["release"],
            "min_common_clips": 1,
        },
    )

    assert result["gate"]["passed"] is False
    assert any("not 'release' quality reports: one" in issue for issue in result["gate"]["issues"])
