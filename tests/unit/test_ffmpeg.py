"""The pinned FFmpeg is selected for imageio unless the user chose one (gap G1)."""

from __future__ import annotations

from afterslip import ffmpeg


def test_pinned_executable_is_selected(tmp_path, monkeypatch):
    monkeypatch.delenv(ffmpeg.ENV_VAR, raising=False)
    exe = ffmpeg.pinned_ffmpeg_path(str(tmp_path))
    exe.parent.mkdir()
    exe.write_text("")
    assert ffmpeg.use_pinned_ffmpeg(str(tmp_path)) == str(exe)
    assert ffmpeg.os.environ[ffmpeg.ENV_VAR] == str(exe)


def test_an_explicit_choice_is_respected(tmp_path, monkeypatch):
    monkeypatch.setenv(ffmpeg.ENV_VAR, "/somewhere/ffmpeg")
    assert ffmpeg.use_pinned_ffmpeg(str(tmp_path)) == "/somewhere/ffmpeg"


def test_nothing_is_selected_without_a_pinned_executable(tmp_path, monkeypatch):
    monkeypatch.delenv(ffmpeg.ENV_VAR, raising=False)
    assert ffmpeg.use_pinned_ffmpeg(str(tmp_path)) is None
    assert ffmpeg.ENV_VAR not in ffmpeg.os.environ


def test_verification_checks_content_not_path(tmp_path, monkeypatch):
    exe = tmp_path / "ffmpeg"
    exe.write_bytes(b"not the pinned build")
    pinned = ffmpeg.PinnedFFmpeg("url", "wheel", "member", ffmpeg.sha256_of(exe))
    monkeypatch.setattr(ffmpeg, "pinned_for_this_platform", lambda: pinned)
    assert ffmpeg.is_verified(exe)
    exe.write_bytes(b"replaced at the same path")
    assert not ffmpeg.is_verified(exe)
    assert not ffmpeg.is_verified(tmp_path / "missing")
