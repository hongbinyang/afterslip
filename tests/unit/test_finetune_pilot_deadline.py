"""The fine-tuning pilot's outer deadline stops a hanging run and its children (0.7)."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "compute" / "finetune_pilot.py"
spec = importlib.util.spec_from_file_location("finetune_pilot", SCRIPT)
assert spec is not None and spec.loader is not None
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)

pytestmark = pytest.mark.unit

# A run that hangs in "startup": it starts a child that would outlive it, records the
# child's pid, and never finishes.
HANGING = """
import subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
open(sys.argv[1], "w").write(str(child.pid))
time.sleep(600)
"""


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_a_hanging_run_and_its_children_are_stopped_with_a_failed_record(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "KILL_WAIT_S", 2)
    pid_file = tmp_path / "child.pid"
    folder = tmp_path / "cpu-10env"
    start = time.monotonic()
    code, ended = pilot.run_bounded(
        [sys.executable, "-c", HANGING, str(pid_file)], deadline_s=3, folder=folder
    )
    assert code is None and "outer deadline" in ended
    assert time.monotonic() - start < 15
    child = int(pid_file.read_text())
    for _ in range(50):  # the child is reaped by init shortly after the kill
        if not _alive(child):
            break
        time.sleep(0.1)
    assert not _alive(child), "the run's child process survived the deadline"
    record = json.loads((folder / "outer-deadline.json").read_text())
    assert record["status"] == "failed"


# The run's parent exits on SIGTERM, but its child ignores SIGTERM and keeps running.
STUBBORN_CHILD = """
import signal, subprocess, sys, time
code = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(600)"
child = subprocess.Popen([sys.executable, "-c", code])
open(sys.argv[1], "w").write(str(child.pid))
time.sleep(600)
"""


def test_a_child_that_ignores_sigterm_is_killed_after_its_parent_exits(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "KILL_WAIT_S", 2)
    pid_file = tmp_path / "child.pid"
    code, _ended = pilot.run_bounded(
        [sys.executable, "-c", STUBBORN_CHILD, str(pid_file)],
        deadline_s=3,
        folder=tmp_path / "run",
    )
    assert code is None
    child = int(pid_file.read_text())
    for _ in range(50):
        if not _alive(child):
            break
        time.sleep(0.1)
    assert not _alive(child), "a child ignoring SIGTERM survived the deadline"


@pytest.mark.parametrize(
    ("code", "summary", "status"),
    [
        (0, {"status": "complete"}, "complete"),
        (None, {"status": "complete"}, "failed"),  # wrote "complete", then hung in cleanup
        (1, {"status": "complete"}, "failed"),  # wrote "complete", then exited nonzero
        (0, {}, "failed"),  # no record
        (1, {"status": "failed", "error": "time limit"}, "failed"),
    ],
)
def test_only_a_clean_exit_with_a_complete_record_counts(code, summary, status):
    assert pilot.classify(code, "killed at the outer deadline", summary)[0] == status


def test_an_existing_record_is_never_overwritten(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "KILL_WAIT_S", 2)
    folder = tmp_path / "cpu-1env"
    folder.mkdir()
    (folder / "summary.json").write_text("the run's own record")
    code, _ended = pilot.run_bounded(
        [sys.executable, "-c", "import time; time.sleep(600)"], deadline_s=1, folder=folder
    )
    assert code is None
    assert (folder / "summary.json").read_text() == "the run's own record"
    assert not (folder / "outer-deadline.json").exists()


def test_a_run_that_finishes_in_time_keeps_its_exit_code(tmp_path):
    code, ended = pilot.run_bounded(
        [sys.executable, "-c", "raise SystemExit(3)"], deadline_s=30, folder=tmp_path / "x"
    )
    assert (code, ended) == (3, "exited")
