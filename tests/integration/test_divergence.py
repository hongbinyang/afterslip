"""Action divergence from pi_0 on the real task, with the tiny checkpoint (milestone 1.8)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch

from afterslip.data.can_demos import observation_vector
from afterslip.evaluation import divergence, nominal
from afterslip.runs import file_sha256

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def tiny_policy(tiny_run):
    return nominal.Policy(tiny_run / "checkpoint" / "last.pt")


# --- The policy's batched, normalized chunks -------------------------------------------------


def test_a_chunk_is_a_normalized_chunk_in_environment_units(tiny_policy):
    from afterslip.tasks.robosuite_can import CanTaskConfig, RobosuiteCanTask

    raw = RobosuiteCanTask(CanTaskConfig()).reset(seed=3)
    chunk = tiny_policy.chunk(raw, torch.Generator().manual_seed(11))
    z = torch.randn((1, 4, 7), generator=torch.Generator().manual_seed(11))
    normalized = tiny_policy.normalized_chunks(observation_vector(raw)[None], z)

    p = tiny_policy
    assert normalized.shape == (1, 4, 7) and np.abs(normalized).max() <= 1
    assert np.array_equal(chunk, (normalized[0] + 1) / 2 * (p.act_max - p.act_min) + p.act_min)


def test_chunks_of_a_batch_are_those_of_each_state(tiny_policy):
    states = np.random.default_rng(0).normal(size=(5, 23))
    z = torch.randn((5, 4, 7), generator=torch.Generator().manual_seed(1))

    batch = tiny_policy.normalized_chunks(states, z)
    one_by_one = [
        tiny_policy.normalized_chunks(states[i : i + 1], z[i : i + 1])[0] for i in range(5)
    ]
    assert np.allclose(batch, np.stack(one_by_one), atol=1e-6)


def test_the_noise_is_left_as_it_was(tiny_policy):
    # Upstream's sampler adds to its noise in place; paired noise must survive the first call.
    z = torch.randn((3, 4, 7), generator=torch.Generator().manual_seed(2))
    before = z.clone()
    first = tiny_policy.normalized_chunks(np.zeros((3, 23)), z)

    assert torch.equal(z, before)
    assert np.array_equal(first, tiny_policy.normalized_chunks(np.zeros((3, 23)), z))


# --- The state set ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def state_set(tiny_run, tmp_path_factory):
    out = tmp_path_factory.mktemp("divergence") / "states"
    divergence.build_state_set(tiny_run / "checkpoint" / "last.pt", out, 2, "fixture")
    return out


def test_the_state_set_holds_the_evaluations_own_episodes(tiny_run, tiny_policy, state_set):
    from afterslip.tasks.robosuite_can import CanTaskConfig, RobosuiteCanTask

    found = divergence.load_state_set(state_set)
    task = RobosuiteCanTask(CanTaskConfig())
    for seed, recorded in zip(nominal.TRIAL_SEEDS[:2], found.record["episodes"]):
        # The evaluator's own episode on this seed: same length, same outcome.
        episode = nominal.run_episode(task, tiny_policy, seed, "trial", "h", "c")
        mine = found.seeds == seed
        assert (recorded["steps"], recorded["success"]) == (episode.steps, episode.success)
        assert mine.sum() == recorded["states"] == math.ceil(episode.steps / 4)
        assert found.steps[mine].tolist() == list(range(0, 4 * mine.sum(), 4))
        assert np.array_equal(found.states[mine][0], observation_vector(task.reset(seed=seed)))


def test_the_state_set_records_what_it_was_built_from(tiny_run, state_set):
    record = divergence.load_state_set(state_set).record

    assert record["checkpoint_sha256"] == file_sha256(tiny_run / "checkpoint" / "last.pt")
    assert record["seed_set"] == "fixture"
    assert record["seeds"] == [nominal.TRIAL_SEEDS[0], nominal.TRIAL_SEEDS[1]]
    assert record["n_states"] == sum(e["states"] for e in record["episodes"])
    assert sorted(p.name for p in state_set.iterdir()) == [
        "console.log",
        "manifest.json",
        "states.npz",
        "summary.json",
    ]


def test_building_again_gives_the_same_states(tiny_run, state_set, tmp_path):
    again = tmp_path / "again"
    divergence.build_state_set(tiny_run / "checkpoint" / "last.pt", again, 2, "fixture")

    first, second = divergence.load_state_set(state_set), divergence.load_state_set(again)
    assert np.array_equal(first.states, second.states)
    assert np.array_equal(first.seeds, second.seeds)
    assert np.array_equal(first.steps, second.steps)


# --- The metric on the real network ----------------------------------------------------------


def test_pi_0_against_itself_has_zero_divergence(tiny_policy, state_set):
    found_set = divergence.load_state_set(state_set)
    found = divergence.divergence(
        tiny_policy.normalized_chunks,
        tiny_policy.normalized_chunks,
        found_set.states,
        found_set.seeds,
    )
    assert found.msd == 0 and found.energy == 0


def test_a_fine_tuned_checkpoint_has_moved_away_from_pi_0(tiny_policy, tiny_finetuning, state_set):
    tuned = nominal.Policy(tiny_finetuning / "checkpoints" / "final_step_000000120.pt")
    found_set = divergence.load_state_set(state_set)
    found = divergence.divergence(
        tiny_policy.normalized_chunks, tuned.normalized_chunks, found_set.states, found_set.seeds
    )

    assert found.msd > 0 and found.rms == pytest.approx(found.msd**0.5)
    assert found.msd_interval[0] <= found.msd <= found.msd_interval[1]
    assert found.n_states == len(found_set.states) and found.n_episodes == 2


# --- The command and its run record ----------------------------------------------------------


@pytest.fixture(scope="module")
def measured(tiny_finetuning, state_set, tmp_path_factory):
    out = tmp_path_factory.mktemp("divergence") / "measured"
    return out, divergence.measure(tiny_finetuning, state_set, out, draws=4)


def test_the_measurement_is_recorded_with_what_it_compared(tiny_run, tiny_finetuning, measured):
    out, result = measured
    checkpoint = tiny_finetuning / "checkpoints" / "final_step_000000120.pt"
    manifest = json.loads((out / "manifest.json").read_text())
    summary = json.loads((out / "summary.json").read_text())

    assert manifest["kind"] == "divergence" and summary["status"] == "complete"
    assert summary["result"] == json.loads(json.dumps(result))
    assert result["reference_sha256"] == file_sha256(tiny_run / "checkpoint" / "last.pt")
    assert result["checkpoint_sha256"] == file_sha256(checkpoint)  # the run's latest
    assert result["progress"]["env_steps"] == 120 and result["draws"] == 4
    assert set(manifest["inputs"]) == {"reference", "checkpoint", "states", "normalization"}
    assert result["msd"] > 0 and len(result["msd_per_component"]) == 7


def test_the_same_noise_seed_gives_the_same_numbers(tiny_finetuning, state_set, measured, tmp_path):
    _, first = measured
    again = divergence.measure(tiny_finetuning, state_set, tmp_path / "again", draws=4)
    other = divergence.measure(
        tiny_finetuning, state_set, tmp_path / "other", draws=4, noise_seed=1
    )

    assert again["msd"] == first["msd"] and again["energy"] == first["energy"]
    assert other["msd"] != first["msd"]  # a second block of noise: the K check of design 7.3


def test_refusals_write_nothing(tiny_run, tiny_finetuning, state_set, tmp_path):
    out = tmp_path / "refused"
    with pytest.raises(divergence.PairError, match="pretraining checkpoint"):
        divergence.measure(tiny_run / "checkpoint" / "last.pt", state_set, out)
    with pytest.raises(divergence.PairError, match="not this state set's pi_0"):
        divergence.measure(
            tiny_finetuning,
            state_set,
            out,
            reference=tiny_finetuning / "checkpoints" / "final_step_000000120.pt",
        )
    with pytest.raises(ValueError, match="at least 2 draws"):
        divergence.measure(tiny_finetuning, state_set, out, draws=1)
    assert not out.exists()


def test_the_command_prints_the_result_and_the_record(tiny_finetuning, state_set, tmp_path, capsys):
    out = tmp_path / "command"
    divergence.main(
        [
            "measure",
            "--checkpoint",
            str(tiny_finetuning),
            "--states",
            str(state_set),
            "--draws",
            "2",
            "--out",
            str(out),
        ]
    )
    printed = capsys.readouterr().out

    assert "paired MSD" in printed and "energy distance" in printed
    assert f"Run record: {out}" in printed and (out / "summary.json").is_file()
