"""Self-recording runs (afterslip.runs): manifest, console log and summary."""

from __future__ import annotations

import hashlib
import json
import os

import pytest

from afterslip import runs
from afterslip.evaluation.nominal import wilson_interval
from afterslip.runs import RunRecord

pytestmark = pytest.mark.unit


def _read(folder, name):
    return json.loads((folder / name).read_text())


def test_complete_run_writes_manifest_console_and_summary(tmp_path):
    with RunRecord(tmp_path, kind="test", config={"a": 1}, device="cpu") as record:
        print("hello from the run")
        record.finish({"value": 3})
    manifest = _read(tmp_path, "manifest.json")
    assert manifest["kind"] == "test" and manifest["config"] == {"a": 1}
    assert {"commit", "modified", "reinflow_commit"} <= set(manifest["code"])
    assert manifest["versions"]["python"]
    assert "version" in manifest["system"]["ffmpeg"]  # None when absent (gap G4)
    assert "hello from the run" in (tmp_path / "console.log").read_text()
    summary = _read(tmp_path, "summary.json")
    assert summary["status"] == "complete" and summary["result"] == {"value": 3}


def test_system_components_never_stop_a_run(monkeypatch):
    # A missing tool is recorded as None, never raised (ARTIFACTS.md gap G4).
    def missing(*command, **kwargs):
        raise FileNotFoundError(command[0])

    monkeypatch.setattr(runs.subprocess, "run", missing)
    found = runs.system_components()
    assert "ffmpeg" in found and "mujoco_gl" in found
    for table in ("apt",):
        if table in found:
            assert all(value is None for value in found[table].values())


def test_interrupted_run_records_its_status_and_progress(tmp_path):
    with pytest.raises(KeyboardInterrupt), RunRecord(tmp_path, kind="test") as record:
        record.progress({"episodes_completed": 4})
        raise KeyboardInterrupt
    summary = _read(tmp_path, "summary.json")
    assert summary["status"] == "interrupted"
    assert summary["progress"] == {"episodes_completed": 4} and summary["result"] is None


def test_failed_run_records_the_error(tmp_path):
    with pytest.raises(ValueError), RunRecord(tmp_path, kind="test"):
        raise ValueError("boom")
    summary = _read(tmp_path, "summary.json")
    assert summary["status"] == "failed" and "boom" in summary["error"]


def test_a_run_never_writes_into_a_folder_with_files(tmp_path):
    earlier = tmp_path / "summary.json"
    earlier.write_text('{"status": "complete"}')
    with pytest.raises(FileExistsError), RunRecord(tmp_path, kind="test"):
        pass
    assert earlier.read_text() == '{"status": "complete"}'
    assert sorted(p.name for p in tmp_path.iterdir()) == ["summary.json"]


def test_manifest_records_the_seed_the_inputs_and_the_hardware(tmp_path):
    data = tmp_path / "data.npz"
    data.write_bytes(b"demonstrations")
    out = tmp_path / "run"
    with RunRecord(out, kind="test", seed=300000, inputs={"training_data": data}) as record:
        record.finish({})
    manifest = _read(out, "manifest.json")
    assert manifest["seed"] == 300000
    assert manifest["inputs"] == {
        "training_data": {
            "path": str(data.resolve()),
            "sha256": hashlib.sha256(b"demonstrations").hexdigest(),
        }
    }
    assert set(manifest["hardware"]) == {"cpu", "logical_cpus", "memory_bytes", "accelerators"}
    # Existing readers keep working.
    assert "platform" in manifest["machine"] and "config" in manifest


def test_a_run_without_a_seed_or_inputs_says_so_explicitly(tmp_path):
    with RunRecord(tmp_path, kind="test") as record:
        record.finish({})
    manifest = _read(tmp_path, "manifest.json")
    assert "seed" in manifest and manifest["seed"] is None
    assert manifest["inputs"] == {}


def test_a_missing_input_stops_the_run_before_any_file_is_written(tmp_path):
    out = tmp_path / "run"
    with pytest.raises(FileNotFoundError), RunRecord(
        out, kind="test", inputs={"policy": tmp_path / "absent.pt"}
    ):
        pass
    assert not out.exists() or not any(out.iterdir())


def test_hardware_describes_this_machine():
    found = runs.hardware()
    assert found["logical_cpus"] == os.cpu_count()
    assert found["memory_bytes"] is None or found["memory_bytes"] > 2**30
    assert set(found["accelerators"]) == {"cuda", "mps"}


def test_hardware_probes_never_stop_a_run(monkeypatch):
    # Each unknown value is None; nothing is guessed and nothing is raised. The errors are
    # the ones each probe raises in practice: a missing tool or file, an unknown sysconf
    # name, a torch build without the backend.
    import torch

    def fails_with(error):
        def probe(*args, **kwargs):
            raise error

        return probe

    monkeypatch.setattr(runs.subprocess, "run", fails_with(FileNotFoundError("sysctl")))
    monkeypatch.setattr(os, "sysconf", fails_with(ValueError("unrecognized")))
    monkeypatch.setattr(runs.Path, "read_text", fails_with(OSError("no /proc/cpuinfo")))
    monkeypatch.setattr(torch.cuda, "is_available", fails_with(RuntimeError("no CUDA")))
    monkeypatch.setattr(torch.backends.mps, "is_available", fails_with(RuntimeError("no MPS")))
    found = runs.hardware()
    assert found["cpu"] is None and found["memory_bytes"] is None
    assert found["accelerators"] == {"cuda": None, "mps": None}


def test_a_torch_build_without_the_mps_backend_does_not_stop_a_run(monkeypatch):
    # Older or minimal torch builds have no torch.backends.mps at all.
    import torch

    monkeypatch.delattr(torch.backends, "mps")
    assert runs.hardware()["accelerators"]["mps"] is None


@pytest.mark.parametrize(
    "successes,n,expected",
    [(180, 200, (0.8506, 0.9343)), (0, 3, (0.0, 0.5615)), (200, 200, (0.9812, 1.0))],
)
def test_wilson_interval_matches_known_values(successes, n, expected):
    low, high = wilson_interval(successes, n)
    assert (round(low, 4), round(high, 4)) == expected
