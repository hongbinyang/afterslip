"""Install the pinned FFmpeg executable into the conda env (ARTIFACTS.md §4, gap G1).

Downloads the platform's wheel listed in `afterslip.ffmpeg.PINNED`, checks the wheel's sha256,
extracts the executable, checks its sha256, and installs it as `<env>/bin/ffmpeg`. Nothing is
installed if either hash differs.

Usage (from `make ffmpeg`):  python scripts/install_ffmpeg.py <env prefix>
"""

from __future__ import annotations

import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from afterslip.ffmpeg import pinned_for_this_platform, sha256_of


def install(prefix: Path) -> Path:
    pinned = pinned_for_this_platform()
    if pinned is None:
        sys.exit("No pinned FFmpeg for this platform (supported: macOS arm64, Linux x86-64)")
    target = prefix / "bin" / "ffmpeg"
    if target.is_file() and sha256_of(target) == pinned.sha256:
        print(f"FFmpeg already installed and verified: {target}")
        return target
    with tempfile.TemporaryDirectory() as tmp:
        wheel = Path(tmp) / pinned.wheel_url.rsplit("/", 1)[1]
        urllib.request.urlretrieve(pinned.wheel_url, wheel)
        if sha256_of(wheel) != pinned.wheel_sha256:
            sys.exit(f"Wheel hash mismatch for {wheel.name}; nothing installed")
        with zipfile.ZipFile(wheel) as archive:
            extracted = Path(archive.extract(pinned.member, tmp))
        if sha256_of(extracted) != pinned.sha256:
            sys.exit(f"Executable hash mismatch for {pinned.member}; nothing installed")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(extracted, target)
        target.chmod(0o755)
    print(f"Installed pinned FFmpeg ({pinned.member.rsplit('/', 1)[1]}): {target}")
    return target


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    install(Path(sys.argv[1]))
