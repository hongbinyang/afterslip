"""Which FFmpeg executable encodes our videos, and whether it is the pinned one (gap G1).

`make setup` installs a pinned FFmpeg as `<env>/bin/ffmpeg` (scripts/install_ffmpeg.py): the
executable from the official imageio-ffmpeg 0.6.0 wheel for the platform, checked against the
wheel's and the executable's sha256 below. Only the executable is used; the 0.6.0 package
requires Python 3.9 or later. imageio-ffmpeg would otherwise prefer its own bundled build
(Linux) or one on the PATH (macOS), so `use_pinned_ffmpeg` points it at the pinned one through
`IMAGEIO_FFMPEG_EXE`. An explicit `IMAGEIO_FFMPEG_EXE` set by the user is respected.

Standard library only: the install script imports this module.
"""

from __future__ import annotations

import hashlib
import os
import platform
import sys
from pathlib import Path
from typing import NamedTuple

ENV_VAR = "IMAGEIO_FFMPEG_EXE"
_WHEELS = "https://files.pythonhosted.org/packages"


class PinnedFFmpeg(NamedTuple):
    wheel_url: str
    wheel_sha256: str
    member: str  # path of the executable inside the wheel
    sha256: str  # of the executable itself


# (platform.system(), platform.machine()) -> the pinned build (ARTIFACTS.md §4).
PINNED = {
    ("Darwin", "arm64"): PinnedFFmpeg(
        f"{_WHEELS}/40/5c/f3d8a657d362cc93b81aab8feda487317da5b5d31c0e1fdfd5e986e55d17/"
        "imageio_ffmpeg-0.6.0-py3-none-macosx_11_0_arm64.whl",
        "b1ae3173414b5fc5f538a726c4e48ea97edc0d2cdc11f103afee655c463fa742",
        "imageio_ffmpeg/binaries/ffmpeg-macos-aarch64-v7.1",
        "6d175a4743ca50256e89a8cdd731100f9cee33bd79aeea46894d209410dc6617",
    ),
    ("Linux", "x86_64"): PinnedFFmpeg(
        f"{_WHEELS}/a0/2d/43c8522a2038e9d0e7dbdf3a61195ecc31ca576fb1527a528c877e87d973/"
        "imageio_ffmpeg-0.6.0-py3-none-manylinux2014_x86_64.whl",
        "c7e46fcec401dd990405049d2e2f475e2b397779df2519b544b8aab515195282",
        "imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2",
        "e7e7fb30477f717e6f55f9180a70386c62677ef8a4d4d1a5d948f4098aa3eb99",
    ),
}


def pinned_for_this_platform() -> PinnedFFmpeg | None:
    return PINNED.get((platform.system(), platform.machine()))


def sha256_of(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def is_verified(path: str | Path) -> bool:
    """True only if the file's content matches the pinned executable for this platform."""
    pinned = pinned_for_this_platform()
    try:
        return pinned is not None and sha256_of(path) == pinned.sha256
    except OSError:
        return False


def pinned_ffmpeg_path(prefix: str = sys.prefix) -> Path:
    """Where `make setup` installs the pinned executable in an env."""
    return Path(prefix) / "bin" / "ffmpeg"


def use_pinned_ffmpeg(prefix: str = sys.prefix) -> str | None:
    """Select the pinned FFmpeg for imageio unless the user chose one; return the choice.

    Selection is by path only; `is_verified` checks the content. Returns None when neither is
    available; imageio-ffmpeg then falls back to its own search.
    """
    chosen = os.environ.get(ENV_VAR)
    if chosen:
        return chosen
    pinned = pinned_ffmpeg_path(prefix)
    if pinned.is_file():
        os.environ[ENV_VAR] = str(pinned)
        return str(pinned)
    return None
