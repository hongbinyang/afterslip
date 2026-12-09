"""Self-recording runs: every long run writes its own record into its run folder (FR-TRK-01).

    manifest.json  at the start: code revision, command, config, device, seed, input files
                   with their sha256, hardware, versions, machine, and the system components
                   outside the locks (ARTIFACTS.md §4, gap G4)
    console.log    everything the run prints (stdout and stderr), as it happens
    summary.json   at the end: status ("complete", "interrupted" or "failed"), result, duration

Usage:

    with RunRecord(folder, kind="finetuning", config=cfg_dict, device="mps",
                   seed=300000, inputs={"base_policy": checkpoint_path}) as record:
        ...                          # the run
        record.finish(result_dict)   # what summary.json reports as the result

If the block ends without `finish` (Ctrl-C or an error), summary.json still records the
status, the error and the last `record.progress(...)`, and the exception continues to
propagate.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, TextIO

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("torch", "numpy", "mujoco", "robosuite", "robomimic")
# System packages outside the locks (ARTIFACTS.md §4; docs/setup.md §6.2): on Linux only the
# build tools for egl-probe; rendering libraries and FFmpeg are pinned (conda lock, `make ffmpeg`).
APT_PACKAGES = ("build-essential", "cmake")


def _git(*args: str, cwd: Path = REPO_ROOT) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def code_revision() -> dict[str, Any]:
    """Commit of the checkout and of the upstream submodule, and whether either was modified."""
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {
        "commit": _git("rev-parse", "HEAD"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "modified": None if status is None else bool(status),
        "reinflow_commit": _git("rev-parse", "HEAD", cwd=REPO_ROOT / "third_party" / "ReinFlow"),
    }


def versions() -> dict[str, str | None]:
    found: dict[str, str | None] = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    return found


def _run(*command: str) -> str | None:
    try:
        out = subprocess.run(command, capture_output=True, text=True, timeout=10, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def _cpu_model() -> str | None:
    if sys.platform == "darwin":
        return _run("sysctl", "-n", "machdep.cpu.brand_string")
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return None


def _memory_bytes() -> int | None:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError):
        return None


def _accelerators() -> dict[str, Any]:
    """CUDA device names and MPS availability; None where torch could not be asked."""
    found: dict[str, Any] = {"cuda": None, "mps": None}
    try:
        import torch

        if torch.cuda.is_available():
            found["cuda"] = [
                torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
            ]
        else:
            found["cuda"] = []
    except (ImportError, AttributeError, RuntimeError):
        pass
    try:
        import torch

        found["mps"] = bool(torch.backends.mps.is_available())
    except (ImportError, AttributeError, RuntimeError):
        pass
    return found


def system_components() -> dict[str, Any]:
    """FFmpeg and rendering settings in use, and versions of what the locks do not pin (gap G4).

    Never fails: anything that cannot be determined is recorded as None.
    """
    import os

    from afterslip.ffmpeg import is_verified, use_pinned_ffmpeg

    # `verified`: the executable's sha256 matches the pinned build for this platform; the path
    # alone proves nothing (ARTIFACTS.md §4, G1).
    ffmpeg: dict[str, Any] = {"path": None, "version": None, "verified": None}
    try:
        import imageio_ffmpeg

        use_pinned_ffmpeg()
        ffmpeg["path"] = imageio_ffmpeg.get_ffmpeg_exe()
        ffmpeg["version"] = imageio_ffmpeg.get_ffmpeg_version()
        ffmpeg["verified"] = is_verified(ffmpeg["path"])
    except Exception:  # recording must never stop a run
        pass
    found: dict[str, Any] = {
        "ffmpeg": ffmpeg,
        "mujoco_gl": os.environ.get("MUJOCO_GL"),
        "pyopengl_platform": os.environ.get("PYOPENGL_PLATFORM"),
    }
    if sys.platform.startswith("linux"):
        packages = {}
        for name in APT_PACKAGES:
            packages[name] = _run("dpkg-query", "-W", "-f=${Version}", name)
        found["apt"] = packages
    elif sys.platform == "darwin":
        found["macos"] = platform.mac_ver()[0] or None
    return found


def file_sha256(path: str | Path) -> str:
    """SHA-256 of a file, read in 1 MiB blocks (checkpoints and datasets can be large)."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def hardware() -> dict[str, Any]:
    """The machine the run used, best effort: anything that cannot be determined is None.

    Keys: "cpu" (model name), "logical_cpus", "memory_bytes", and "accelerators", a dict with
    "cuda" (list of device names; [] when torch sees no CUDA) and "mps" (bool).
    """
    return {
        "cpu": _cpu_model(),
        "logical_cpus": os.cpu_count(),
        "memory_bytes": _memory_bytes(),
        "accelerators": _accelerators(),
    }


class _Tee:
    """Writes to the original stream and to the run's console log."""

    def __init__(self, stream: TextIO, log: TextIO) -> None:
        self._stream, self._log = stream, log

    def write(self, text: str) -> int:
        self._log.write(text)
        self._log.flush()
        return self._stream.write(text)

    def flush(self) -> None:
        self._stream.flush()
        self._log.flush()

    def isatty(self) -> bool:
        return self._stream.isatty()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


class RunRecord:
    def __init__(
        self,
        folder: str | Path,
        kind: str,
        config: dict | None = None,
        device: str | None = None,
        seed: int | None = None,
        inputs: dict[str, str | Path] | None = None,
    ) -> None:
        self.folder = Path(folder)
        self.seed = seed
        self.inputs = inputs or {}
        self.kind = kind
        self.config = config
        self.device = device
        self._result: dict | None = None
        self._progress: dict | None = None
        self._start = 0.0

    def __enter__(self) -> RunRecord:
        # Never write into an existing run: earlier evidence must survive. An existing
        # empty folder is accepted; anything in it stops the run before any file is written.
        if self.folder.exists() and any(self.folder.iterdir()):
            raise FileExistsError(f"{self.folder} is not empty; choose a new run folder")
        # Hashed before the folder exists: a missing input stops the run with nothing written.
        inputs = {
            name: {"path": str(Path(path).resolve()), "sha256": file_sha256(path)}
            for name, path in self.inputs.items()
        }
        self.folder.mkdir(parents=True, exist_ok=True)
        self._start = time.monotonic()
        manifest = {
            "kind": self.kind,
            "started": _now(),
            "command": sys.argv,
            "code": code_revision(),
            "config": self.config,
            "device": self.device,
            "versions": versions(),
            "system": system_components(),
            "machine": {"platform": platform.platform(), "processor": platform.processor()},
            "seed": self.seed,
            "inputs": inputs,
            "hardware": hardware(),
        }
        self._write("manifest.json", manifest)
        self._log = open(self.folder / "console.log", "a", buffering=1)
        self._streams = (sys.stdout, sys.stderr)
        sys.stdout = _Tee(sys.stdout, self._log)  # type: ignore[assignment]
        sys.stderr = _Tee(sys.stderr, self._log)  # type: ignore[assignment]
        return self

    def progress(self, partial: dict) -> None:
        """What has been done so far; kept in summary.json if the run stops early."""
        self._progress = partial

    def finish(self, result: dict) -> None:
        self._result = result

    def __exit__(self, exc_type, exc, tb) -> None:
        sys.stdout, sys.stderr = self._streams
        self._log.close()
        if exc_type is None and self._result is not None:
            status, error = "complete", None
        elif exc_type is KeyboardInterrupt:
            status, error = "interrupted", "stopped by the user (Ctrl-C)"
        elif exc_type is None:
            status, error = "failed", "the run ended without a result"
        else:
            status, error = "failed", f"{exc_type.__name__}: {exc}"
        self._write(
            "summary.json",
            {
                "kind": self.kind,
                "status": status,
                "error": error,
                "finished": _now(),
                "duration_s": round(time.monotonic() - self._start, 1),
                "result": self._result,
                "progress": None if status == "complete" else self._progress,
            },
        )

    def _write(self, name: str, data: dict) -> None:
        (self.folder / name).write_text(json.dumps(data, indent=2, default=str) + "\n")
