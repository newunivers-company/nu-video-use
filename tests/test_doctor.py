from __future__ import annotations

import json
from types import SimpleNamespace

import video_use


def _healthy_dependencies(monkeypatch):
    monkeypatch.setattr(video_use, "_tool_version", lambda name: f"{name} 1")
    monkeypatch.setattr(video_use.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(video_use, "_ffmpeg_capabilities", lambda: {
        "filter_subtitles": True,
        "filter_loudnorm": True,
        "filter_zscale": True,
        "filter_tonemap": True,
        "encoder_libx264": True,
        "encoder_aac": True,
    })


def test_doctor_checks_ffmpeg_capabilities_and_storage(tmp_path, monkeypatch):
    _healthy_dependencies(monkeypatch)
    monkeypatch.setattr(
        video_use.shutil,
        "disk_usage",
        lambda path: SimpleNamespace(total=100 * 1024 ** 3, used=20, free=80 * 1024 ** 3),
    )
    report, healthy = video_use.doctor(project_dir=tmp_path)
    assert healthy
    assert all(report["ffmpeg_capabilities"].values())
    assert report["storage"]["free_gib"] == 80.0


def test_doctor_fails_when_project_disk_is_too_low(tmp_path, monkeypatch):
    _healthy_dependencies(monkeypatch)
    monkeypatch.setattr(
        video_use.shutil,
        "disk_usage",
        lambda path: SimpleNamespace(total=100, used=99, free=1024 ** 3),
    )
    report, healthy = video_use.doctor(project_dir=tmp_path)
    assert not healthy
    assert not report["storage"]["passed"]


def test_doctor_deep_probe_only_fails_installed_broken_asr(tmp_path, monkeypatch):
    _healthy_dependencies(monkeypatch)
    monkeypatch.setattr(
        video_use.shutil,
        "disk_usage",
        lambda path: SimpleNamespace(total=100, used=0, free=80 * 1024 ** 3),
    )
    monkeypatch.setattr(
        video_use,
        "_deep_asr_probe",
        lambda python, modules: {"available": True, "passed": False, "detail": "broken"},
    )
    _report, healthy = video_use.doctor(deep=True, project_dir=tmp_path)
    assert not healthy


def test_deep_probe_fails_when_imports_work_but_cuda_is_unavailable(
    tmp_path, monkeypatch
):
    python = tmp_path / "python"
    python.write_text("stub", encoding="utf-8")
    monkeypatch.setattr(
        video_use,
        "_command_text",
        lambda command, timeout=15: json.dumps({
            "torch": "2.8.0+cu128", "cuda_available": False,
        }),
    )

    result = video_use._deep_asr_probe(python, ["whisperx"])

    assert result["import_ok"] is True
    assert result["cuda_available"] is False
    assert result["passed"] is False


def test_route_doctor_reports_missing_hosted_credentials(tmp_path, monkeypatch):
    _healthy_dependencies(monkeypatch)
    monkeypatch.setattr(video_use, "_has_api_key", lambda: False)
    monkeypatch.setattr(
        video_use.shutil,
        "disk_usage",
        lambda path: SimpleNamespace(total=100, used=0, free=80 * 1024 ** 3),
    )

    report, healthy = video_use.doctor(route="scribe", project_dir=tmp_path)

    assert not healthy
    assert report["route_ready"] is False
    assert report["route_issues"] == ["ElevenLabs API key is not configured"]
