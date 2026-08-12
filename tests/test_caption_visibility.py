from __future__ import annotations

import numpy as np
import verify


def _write_srt(path) -> None:
    path.write_text(
        "1\n00:00:00,100 --> 00:00:00,900\nFIRST\n\n"
        "2\n00:00:01,100 --> 00:00:01,900\nSECOND\n\n",
        encoding="utf-8",
    )


def test_reference_comparison_reports_every_sampled_cue_visible(tmp_path, monkeypatch):
    rendered = tmp_path / "final.mp4"
    reference = tmp_path / "base.mp4"
    srt = tmp_path / "master.srt"
    rendered.touch()
    reference.touch()
    _write_srt(srt)

    def pixels(path, _time):
        values = np.zeros(100)
        if path == rendered:
            values[:10] = 0.8
        return values

    monkeypatch.setattr(verify, "caption_band_pixels", pixels)
    report = verify.Report()

    verify.check_caption_visibility(rendered, srt, report, reference=reference)

    assert report.measures["caption_cues_visible"] == 2
    assert report.measures["caption_visibility_ratio"] == 1.0
    assert not report.failed


def test_reference_comparison_identifies_the_missing_cue(tmp_path, monkeypatch):
    rendered = tmp_path / "final.mp4"
    reference = tmp_path / "base.mp4"
    srt = tmp_path / "master.srt"
    rendered.touch()
    reference.touch()
    _write_srt(srt)

    def pixels(path, time):
        values = np.zeros(100)
        if path == rendered and time < 1.0:
            values[:10] = 0.8
        return values

    monkeypatch.setattr(verify, "caption_band_pixels", pixels)
    report = verify.Report()

    verify.check_caption_visibility(rendered, srt, report, reference=reference)

    assert report.measures["caption_cues_visible"] == 1
    assert report.measures["caption_visibility_ratio"] == 0.5
    finding = next(item for item in report.findings if item.check == "caption_visibility")
    assert finding.severity == "fail"
    assert "[2]" in finding.message


def test_inconclusive_measurements_fail_only_in_final_profile(tmp_path, monkeypatch):
    rendered = tmp_path / "final.mp4"
    rendered.touch()
    monkeypatch.setattr(
        verify.subprocess,
        "run",
        lambda *args, **kwargs: type("Result", (), {"stderr": "unparseable", "returncode": 1})(),
    )

    preview = verify.Report(strict_inconclusive=False)
    final = verify.Report(strict_inconclusive=True)
    verify.check_loudness(rendered, preview)
    verify.check_loudness(rendered, final)

    assert preview.findings[0].severity == "inconclusive"
    assert preview.failed is False
    assert final.findings[0].severity == "inconclusive"
    assert final.failed is True
