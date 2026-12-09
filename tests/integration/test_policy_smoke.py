"""CPU smoke check with a policy and a fixture state (milestone 0.4, T0.10).

Uses the tiny checkpoint trained in conftest.py, never the real policy, and fixture seeds
only. Checks the record, the state identities, and that a broken restore is detected.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from afterslip import seeds as seed_ranges
from afterslip.evaluation import nominal, smoke
from afterslip.tasks.robosuite_can import RobosuiteCanTask

pytestmark = pytest.mark.integration


def test_smoke_run_writes_the_record_and_holds_both_identities(tiny_run, tmp_path):
    result = smoke.smoke(tiny_run, tmp_path, device="cpu")
    assert result["passed"] is True
    state = result["state_check"]
    assert state["restore_identity"] and state["replay_identity"]
    assert state["restore_differences"] == []
    assert state["first_divergent_step"] is None
    episodes = [json.loads(line) for line in (tmp_path / "episodes.jsonl").read_text().splitlines()]
    assert len(episodes) == len(smoke.EPISODE_SEEDS) + 1
    assert all(e["seed"] in seed_ranges.FIXTURE and e["error"] is None for e in episodes)
    assert episodes[-1]["bank_state_id"].endswith("in-memory")
    # The restored run ends exactly as the uninterrupted reference.
    assert episodes[-1]["steps"] == state["reference"]["steps"]
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["status"] == "complete" and summary["kind"] == "smoke"
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert "platform" in manifest["machine"]
    assert manifest["seed"] is None and set(manifest["inputs"]) == {"policy", "normalization"}


def test_a_broken_restore_fails_the_check(tiny_run, tmp_path, monkeypatch):
    restore = RobosuiteCanTask.set_state

    def off_by_a_little(self, snapshot):
        obs = restore(self, snapshot)
        self.benchmark_env.sim.data.qvel[0] += 1e-3  # the physics no longer matches
        return obs

    monkeypatch.setattr(RobosuiteCanTask, "set_state", off_by_a_little)
    result = smoke.smoke(tiny_run, tmp_path, device="cpu")
    assert result["passed"] is False
    assert result["state_check"]["replay_identity"] is False
    assert result["state_check"]["first_divergent_step"] == smoke.STATE_STEP + 1


def test_restore_identity_checks_state_the_replay_does_not_reach(tiny_run, tmp_path, monkeypatch):
    # The global NumPy RNG is only drawn at reset, so a replay to the end of the episode
    # cannot notice a wrong RNG state; reading the restored state back does.
    restore = RobosuiteCanTask.set_state

    def forgets_the_rng(self, snapshot):
        obs = restore(self, snapshot)
        np.random.seed(12345)
        return obs

    monkeypatch.setattr(RobosuiteCanTask, "set_state", forgets_the_rng)
    result = smoke.smoke(tiny_run, tmp_path, device="cpu")
    assert result["passed"] is False
    assert result["state_check"]["restore_identity"] is False
    assert result["state_check"]["restore_differences"] == ["rng"]
    assert result["state_check"]["replay_identity"] is True


def test_an_episode_ending_before_the_state_step_stops_the_check(tiny_run, tmp_path, monkeypatch):
    monkeypatch.setattr(smoke, "STATE_STEP", 400)  # beyond the horizon (300)
    with pytest.raises(RuntimeError, match="before the state step"):
        smoke.smoke(tiny_run, tmp_path, device="cpu")
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["status"] == "failed" and summary["result"] is None


def test_a_changed_checkpoint_stops_before_any_folder(tiny_run, tmp_path):
    out = tmp_path / "smoke"
    with pytest.raises(nominal.ProvenanceError):
        smoke.smoke(tiny_run, out, expected_checkpoint="0" * 64)
    assert not out.exists()


def test_smoke_never_uses_validation_or_final_test_seeds():
    used = (*smoke.EPISODE_SEEDS, smoke.STATE_SEED, smoke.RESTORE_INTO_SEED)
    assert all(s in seed_ranges.FIXTURE for s in used)
    assert smoke.STATE_STEP % 4 == 0  # restores at a chunk boundary
    assert np.unique(used).size == len(used)
