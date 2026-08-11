from __future__ import annotations

from pathlib import Path

import credentials
import transcribe
import video_use


def _clear(monkeypatch):
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    monkeypatch.delenv("VIDEO_USE_ENV_FILE", raising=False)


def test_exported_value_has_highest_priority(tmp_path, monkeypatch):
    _clear(monkeypatch)
    (tmp_path / ".env").write_text("ELEVENLABS_API_KEY=file-key\n", encoding="utf-8")
    monkeypatch.setenv("ELEVENLABS_API_KEY", "exported-key")
    assert credentials.load_env_value("ELEVENLABS_API_KEY", repo_root=tmp_path) == "exported-key"


def test_explicit_env_file_works_for_wheel_install(tmp_path, monkeypatch):
    _clear(monkeypatch)
    env_file = tmp_path / "release.env"
    env_file.write_text("ELEVENLABS_API_KEY='wheel-key'\n", encoding="utf-8")
    monkeypatch.setenv("VIDEO_USE_ENV_FILE", str(env_file))
    assert credentials.load_env_value("ELEVENLABS_API_KEY") == "wheel-key"


def test_user_config_is_a_stable_install_location(tmp_path, monkeypatch):
    _clear(monkeypatch)
    config = tmp_path / ".config" / "video-use" / ".env"
    config.parent.mkdir(parents=True)
    config.write_text("export ELEVENLABS_API_KEY=config-key\n", encoding="utf-8")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.chdir(tmp_path / ".config")
    assert credentials.load_env_value("ELEVENLABS_API_KEY") == "config-key"


def test_blank_values_are_ignored(tmp_path, monkeypatch):
    _clear(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text("ELEVENLABS_API_KEY=\n", encoding="utf-8")
    monkeypatch.setenv("VIDEO_USE_ENV_FILE", str(env_file))
    monkeypatch.chdir(tmp_path)
    assert credentials.load_env_value("ELEVENLABS_API_KEY") is None


def test_transcribe_and_doctor_share_lookup(tmp_path, monkeypatch):
    _clear(monkeypatch)
    env_file = tmp_path / "video-use.env"
    env_file.write_text("ELEVENLABS_API_KEY=shared-key\n", encoding="utf-8")
    monkeypatch.setenv("VIDEO_USE_ENV_FILE", str(env_file))
    assert transcribe.load_api_key() == "shared-key"
    assert video_use._has_api_key()
