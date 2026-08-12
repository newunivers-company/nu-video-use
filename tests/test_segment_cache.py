from __future__ import annotations

import render


def test_unchanged_segment_is_reused_and_range_change_invalidates(
    monkeypatch, tmp_path
):
    edit = tmp_path / "edit"
    edit.mkdir()
    source = tmp_path / "take.mp4"
    source.write_bytes(b"source")
    edl = {
        "sources": {"take": str(source)},
        "ranges": [{"source": "take", "start": 0.0, "end": 1.0}],
        "grade": "none",
        "output": {"width": 320, "height": 180, "fps": 24},
    }
    calls = []

    monkeypatch.setattr(render, "is_portrait_source", lambda path: False)
    monkeypatch.setattr(render, "resolve_output_spec", lambda *args, **kwargs: (320, 180, 24))

    def fake_extract(source, start, duration, grade_filter, out_path, **kwargs):
        calls.append((start, duration))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"encoded")

    monkeypatch.setattr(render, "extract_segment", fake_extract)
    first = render.extract_all_segments(edl, edit, preview=False)
    second = render.extract_all_segments(edl, edit, preview=False)
    assert first == second
    assert calls == [(0.0, 1.0)]

    edl["ranges"][0]["end"] = 1.5
    render.extract_all_segments(edl, edit, preview=False)
    assert calls[-1] == (0.0, 1.5)
    assert len(calls) == 2

    first[0].write_bytes(b"damaged")
    render.extract_all_segments(edl, edit, preview=False)
    assert len(calls) == 3, "a modified cached segment must be rebuilt"
