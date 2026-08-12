from __future__ import annotations

import coverage_gate


def test_critical_coverage_gate_reports_missing_and_below_floor():
    report = coverage_gate.assess_coverage(
        {
            "files": {
                "helpers/a.py": {"summary": {"percent_covered": 90.0}},
                "helpers/b.py": {"summary": {"percent_covered": 74.9}},
            }
        },
        {"helpers/a.py": 90.0, "helpers/b.py": 75.0, "helpers/c.py": 50.0},
    )

    assert report["passed"] is False
    assert report["checked"] == [
        {"path": "helpers/a.py", "percent": 90.0, "floor": 90.0},
        {"path": "helpers/b.py", "percent": 74.9, "floor": 75.0},
    ]
    assert any("below" in issue for issue in report["issues"])
    assert any("missing" in issue for issue in report["issues"])


def test_critical_coverage_gate_passes_at_floor():
    report = coverage_gate.assess_coverage(
        {"files": {"helpers/a.py": {"summary": {"percent_covered": 80.0}}}},
        {"helpers/a.py": 80.0},
    )

    assert report["passed"] is True
