"""The frozen state set of action divergence (milestone 1.8).

collect_states runs here on a fake task and policy, so its stepping can be checked exactly;
on the real task it is in tests/integration/test_divergence.py.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from afterslip.evaluation import divergence, nominal
from afterslip.runs import file_sha256

pytestmark = pytest.mark.unit


class FakeTask:
    """Observations count env steps; the episode ends after `end` steps (success or timeout)."""

    def __init__(self, end: int, success: bool = True, fail_at: int | None = None):
        self.end, self.success, self.fail_at = end, success, fail_at

    def reset(self, seed):
        self.t = 0
        return {"t": 0}

    def step(self, action):
        self.t += 1
        if self.t == self.fail_at:
            raise RuntimeError("simulation unstable")
        done = self.t == self.end
        return SimpleNamespace(
            observation={"t": self.t},
            success=done and self.success,
            timeout=done and not self.success,
        )


class FakePolicy:
    """Chunks of 4 zero actions; draws one number from the generator for each chunk."""

    def __init__(self):
        self.draws = []

    def chunk(self, raw, generator):
        self.draws.append(torch.rand(1, generator=generator).item())
        return np.zeros((4, 7))


@pytest.fixture
def step_vectors(monkeypatch):
    """The observation vector of a fake observation is its env step."""
    monkeypatch.setattr(divergence, "observation_vector", lambda raw: np.array([raw["t"]], float))


# --- collect_states --------------------------------------------------------------------------


def test_a_state_is_recorded_before_every_chunk(step_vectors):
    episode = divergence.collect_states(FakeTask(end=10), FakePolicy(), seed=7)

    assert episode.steps.tolist() == [0, 4, 8]  # the third chunk is cut short at step 10
    assert episode.states[:, 0].tolist() == [0, 4, 8]
    assert (episode.length, episode.success) == (10, True)


def test_an_episode_ending_on_a_chunk_boundary_has_no_state_after_it(step_vectors):
    episode = divergence.collect_states(FakeTask(end=8, success=False), FakePolicy(), seed=7)

    assert episode.steps.tolist() == [0, 4]  # ceil(8 / 4) states
    assert (episode.length, episode.success) == (8, False)


def test_the_policy_draws_from_one_stream_seeded_as_in_the_evaluation(step_vectors):
    policy = FakePolicy()
    divergence.collect_states(FakeTask(end=10), policy, seed=7)

    # One generator for the whole episode, seeded as nominal.run_episode seeds it: successive
    # chunks continue its stream (a generator re-seeded each chunk would repeat the first draw).
    stream = torch.Generator().manual_seed(7 + nominal.POLICY_SEED_OFFSET)
    assert policy.draws == [torch.rand(1, generator=stream).item() for _ in range(3)]


def test_a_broken_episode_is_not_a_state_set(step_vectors):
    with pytest.raises(RuntimeError, match="unstable"):
        divergence.collect_states(FakeTask(end=10, fail_at=6), FakePolicy(), seed=7)


# --- build_state_set: refusals before anything is loaded or written --------------------------


@pytest.mark.parametrize("seed_set, episodes", [("final-test", 20), ("validation", 0)])
def test_other_seeds_are_refused_before_anything_is_written(tmp_path, seed_set, episodes):
    out = tmp_path / "states"
    with pytest.raises(ValueError):
        divergence.build_state_set(tmp_path / "no-such.pt", out, episodes, seed_set)
    assert not out.exists()


# --- load_state_set --------------------------------------------------------------------------


def make_state_set(folder, status="complete", kind="divergence-states"):
    folder.mkdir()
    states = np.arange(12.0).reshape(3, 4)
    np.savez(folder / "states.npz", states=states, seeds=[5, 5, 6], steps=[0, 4, 0])
    result = {"n_states": 3, "states_sha256": file_sha256(folder / "states.npz")}
    summary = {"kind": kind, "status": status, "result": result}
    (folder / "summary.json").write_text(json.dumps(summary))
    return folder


def test_a_state_set_is_read_back(tmp_path):
    found = divergence.load_state_set(make_state_set(tmp_path / "s"))

    assert found.states.tolist() == np.arange(12.0).reshape(3, 4).tolist()
    assert found.seeds.tolist() == [5, 5, 6]
    assert found.steps.tolist() == [0, 4, 0]
    assert found.record["n_states"] == 3


def test_a_changed_state_file_is_refused(tmp_path):
    folder = make_state_set(tmp_path / "s")
    np.savez(folder / "states.npz", states=np.zeros((3, 4)), seeds=[5, 5, 6], steps=[0, 4, 0])

    with pytest.raises(divergence.StateSetError, match="sha256"):
        divergence.load_state_set(folder)


@pytest.mark.parametrize(
    "status, kind", [("failed", "divergence-states"), ("complete", "evaluation")]
)
def test_only_a_complete_state_set_is_used(tmp_path, status, kind):
    folder = make_state_set(tmp_path / "s", status=status, kind=kind)
    with pytest.raises(divergence.StateSetError, match="not a complete state set"):
        divergence.load_state_set(folder)


def test_a_folder_without_a_summary_is_refused(tmp_path):
    (tmp_path / "s").mkdir()
    with pytest.raises(divergence.StateSetError, match="no summary"):
        divergence.load_state_set(tmp_path / "s")
