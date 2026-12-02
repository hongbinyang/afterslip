"""The Linux smoke copies its run record back without overwriting evidence (milestone 0.4)."""

from __future__ import annotations

import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "linux_smoke" / "copy_back.sh"


def _run(source: Path, dest: Path) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(SCRIPT), str(source), str(dest)], capture_output=True)


def test_new_run_folders_are_copied(tmp_path):
    source, dest = tmp_path / "container", tmp_path / "host"
    (source / "2026-12-02_10-00-00").mkdir(parents=True)
    (source / "2026-12-02_10-00-00" / "summary.json").write_text("new")
    dest.mkdir()
    assert _run(source, dest).returncode == 0
    assert (dest / "2026-12-02_10-00-00" / "summary.json").read_text() == "new"


def test_an_existing_run_folder_is_never_overwritten(tmp_path):
    source, dest = tmp_path / "container", tmp_path / "host"
    for name in ("2026-12-02_10-00-00", "2026-12-02_11-00-00"):
        (source / name).mkdir(parents=True)
        (source / name / "summary.json").write_text("from the container")
    (dest / "2026-12-02_10-00-00").mkdir(parents=True)
    (dest / "2026-12-02_10-00-00" / "summary.json").write_text("earlier evidence")
    result = _run(source, dest)
    assert result.returncode == 1
    assert b"already exists" in result.stderr
    assert (dest / "2026-12-02_10-00-00" / "summary.json").read_text() == "earlier evidence"
    assert sorted(p.name for p in (dest / "2026-12-02_10-00-00").iterdir()) == ["summary.json"]
    # The other folder is still copied.
    assert (dest / "2026-12-02_11-00-00" / "summary.json").read_text() == "from the container"
