from __future__ import annotations

import argparse
import json
import socket
import subprocess
from pathlib import Path

import ingest
import pytest
import video_use


def _args(tmp_path: Path, **overrides) -> argparse.Namespace:
    values = {
        "urls": ["https://example.com/watch/123"],
        "output_dir": tmp_path / "downloads",
        "max_height": 1080,
        "max_filesize": "2G",
        "audio_only": False,
        "playlist": False,
        "playlist_limit": 20,
        "start": None,
        "end": None,
        "allow_private_network": False,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def test_ingest_is_exposed_by_unified_cli():
    assert video_use.COMMANDS["ingest"] == "ingest.py"


def test_validate_url_accepts_public_https(monkeypatch):
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *args, **kwargs: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))],
    )
    ingest.validate_url("https://example.com/video")


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "http://localhost/video.mp4",
        "http://127.0.0.1/video.mp4",
        "http://169.254.169.254/latest/meta-data",
        "https://user:secret@example.com/video",
        "https://example.com:bad/video",
    ],
)
def test_validate_url_rejects_unsafe_sources(url):
    with pytest.raises(ingest.IngestError):
        ingest.validate_url(url)


def test_validate_url_rejects_hostname_with_private_answer(monkeypatch):
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *args, **kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.3", 443)),
        ],
    )
    with pytest.raises(ingest.IngestError):
        ingest.validate_url("https://example.com/video")


def test_build_command_has_bounded_safe_defaults(tmp_path):
    args = _args(tmp_path, start=4.5, end=12.0)
    command = ingest.build_command("/tools/yt-dlp", args.urls, tmp_path, args)
    assert "--no-playlist" in command
    assert "--no-overwrites" in command
    assert "--download-archive" in command
    assert "bv*[height<=1080]+ba/b[height<=1080]/b" in command
    assert "*4.5-12" in command
    assert "[section-4.5-12]" in command[command.index("--output") + 1]
    assert command[-1] == args.urls[0]


def test_different_sections_use_different_archives_and_names(tmp_path):
    first = _args(tmp_path, start=0, end=10)
    second = _args(tmp_path, start=10, end=20)
    first_command = ingest.build_command("yt-dlp", first.urls, tmp_path, first)
    second_command = ingest.build_command("yt-dlp", second.urls, tmp_path, second)
    first_archive = first_command[first_command.index("--download-archive") + 1]
    second_archive = second_command[second_command.index("--download-archive") + 1]
    first_template = first_command[first_command.index("--output") + 1]
    second_template = second_command[second_command.index("--output") + 1]
    assert first_archive != second_archive
    assert first_template != second_template


def test_playlist_is_explicit_and_capped(tmp_path):
    args = _args(tmp_path, playlist=True, playlist_limit=7)
    command = ingest.build_command("yt-dlp", args.urls, tmp_path, args)
    end_index = command.index("--playlist-end")
    assert "--yes-playlist" in command
    assert command[end_index + 1] == "7"


def test_audio_only_uses_m4a(tmp_path):
    args = _args(tmp_path, audio_only=True)
    command = ingest.build_command("yt-dlp", args.urls, tmp_path, args)
    assert "--extract-audio" in command
    assert command[command.index("--audio-format") + 1] == "m4a"
    assert "--merge-output-format" not in command


def test_invalid_option_combinations_fail(tmp_path):
    with pytest.raises(ingest.IngestError):
        ingest.validate_options(_args(tmp_path, start=10, end=9))
    with pytest.raises(ingest.IngestError):
        ingest.validate_options(_args(tmp_path, playlist_limit=101))
    with pytest.raises(ingest.IngestError):
        ingest.validate_options(_args(tmp_path, max_filesize="lots"))


def test_ingest_writes_atomic_provenance_manifest(tmp_path, monkeypatch):
    args = _args(tmp_path)
    output_dir = args.output_dir.resolve()
    media = output_dir / "Interview [abc123].mp4"
    info = output_dir / "Interview [abc123].info.json"

    monkeypatch.setattr(ingest, "validate_url", lambda *args, **kwargs: None)
    monkeypatch.setattr(ingest.shutil, "which", lambda command: "/tools/yt-dlp")

    def fake_run(command, capture_output, text):
        output_dir.mkdir(parents=True, exist_ok=True)
        media.write_bytes(b"synthetic-media")
        info.write_text(
            json.dumps({
                "id": "abc123",
                "title": "Interview",
                "extractor_key": "Example",
                "webpage_url": args.urls[0],
                "duration": 30.0,
                "section_start": 3.0,
                "section_end": 8.0,
                "uploader": "Example Publisher",
                "license": "CC BY 4.0",
                "format_id": "1080p",
            }),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(command, 0, stdout=f"{media}\n", stderr="")

    monkeypatch.setattr(ingest.subprocess, "run", fake_run)
    paths, manifest_path = ingest.ingest(args)

    assert paths == [media]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["version"] == 1
    assert len(manifest["items"]) == 1
    item = manifest["items"][0]
    assert item["webpage_url"] == args.urls[0]
    assert item["source_duration"] == 30.0
    assert item["section_start"] == 3.0
    assert item["section_end"] == 8.0
    assert item["path"] == media.name
    assert item["fingerprint"]["size"] == len(b"synthetic-media")


def test_manifest_keeps_distinct_sections_from_the_same_url(tmp_path):
    output = tmp_path / "downloads"
    output.mkdir()
    media_paths = []
    for name, start, end in (("section-a.mp4", 0.0, 10.0), ("section-b.mp4", 10.0, 20.0)):
        media = output / name
        media.write_bytes(name.encode())
        media.with_suffix(".info.json").write_text(json.dumps({
            "id": "same",
            "webpage_url": "https://example.com/watch/same",
            "section_start": start,
            "section_end": end,
            "format_id": "1080p",
        }), encoding="utf-8")
        media_paths.append(media)
        ingest.update_manifest(output, [media])

    payload = json.loads((output / "ingest-manifest.json").read_text(encoding="utf-8"))
    assert {item["path"] for item in payload["items"]} == {path.name for path in media_paths}


def test_edit_downloads_are_registered_in_project_inventory(tmp_path, monkeypatch):
    edit = tmp_path / "edit"
    args = _args(tmp_path, output_dir=edit / "downloads")
    media = args.output_dir / "remote.mp4"
    info = media.with_suffix(".info.json")
    monkeypatch.setattr(ingest, "validate_url", lambda *args, **kwargs: None)
    monkeypatch.setattr(ingest.shutil, "which", lambda command: "/tools/yt-dlp")

    def fake_run(command, capture_output, text):
        media.parent.mkdir(parents=True, exist_ok=True)
        media.write_bytes(b"remote")
        info.write_text(json.dumps({
            "id": "remote", "webpage_url": args.urls[0]
        }), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, stdout=f"{media}\n", stderr="")

    monkeypatch.setattr(ingest.subprocess, "run", fake_run)
    ingest.ingest(args)
    payload = json.loads((edit / "sources.json").read_text(encoding="utf-8"))
    assert len(payload["sources"]) == 1
    entry = next(iter(payload["sources"].values()))
    assert entry["path"] == "downloads/remote.mp4"


def test_missing_yt_dlp_has_install_hint(tmp_path, monkeypatch):
    args = _args(tmp_path)
    monkeypatch.setattr(ingest, "validate_url", lambda *args, **kwargs: None)
    monkeypatch.setattr(ingest.shutil, "which", lambda command: None)
    with pytest.raises(ingest.IngestError, match="uv tool install yt-dlp"):
        ingest.ingest(args)
