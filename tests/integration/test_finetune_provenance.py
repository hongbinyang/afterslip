"""The fine-tuning config against its provenance record and the pinned upstream files (1.9).

Needs the ReinFlow submodule, no simulator.
"""

from __future__ import annotations

import re

import pytest

from afterslip import checkpoints
from afterslip.upstream import provenance

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def record():
    return provenance.load_record()


def test_the_record_pins_full_commits_of_the_checked_out_submodule(record):
    commit = provenance.submodule_commit()
    for source in record.sources.values():
        assert re.fullmatch(r"[0-9a-f]{40}", source.commit)
        assert source.commit == commit


def test_the_finetuning_config_agrees_with_its_record(record):
    config = provenance.load_flat(provenance.CONFIG)
    assert provenance.check(config, provenance.load_sources(record), record) == []


def test_one_iteration_collects_upstreams_15000_chunks():
    config = provenance.load_flat(provenance.CONFIG)
    chunks = config["train.n_steps"] * config["env.n_envs"]
    assert chunks == 50 * 300  # upstream Can: 50 environments x 300 chunks
    per_iteration = checkpoints.env_steps_per_iteration(
        config["train.n_steps"], config["env.n_envs"], config["act_steps"]
    )
    assert per_iteration == 60_000
    interval = config["train.checkpoint_every_env_steps"]
    assert checkpoints.check_interval(interval, per_iteration) == 10 * per_iteration


def test_one_update_makes_upstreams_nominal_100_optimizer_steps_of_7500_samples():
    """Nominal counts: before the KL early stop and without the critic-only warm-up."""
    config = provenance.load_flat(provenance.CONFIG)
    assert config["train.batch_size"] == 7_500
    assert config["train.update_epochs"] == 5
    assert config["train.repeat_samples"] is True
    chunks = config["train.n_steps"] * config["env.n_envs"]
    repeats = 10  # the state agent's minibatch_generator_repeat (train_ppo_flow_agent.py)
    samples = chunks * repeats * config["train.update_epochs"]
    steps = samples // config["train.batch_size"]
    assert (samples, steps) == (750_000, 100)
    # upstream Can, image agent: 15,000 chunks x 5 repeats x 10 epochs, one optimizer step
    # per 500 x grad_accumulate 15 samples
    assert (15_000 * 5 * 10, 15_000 * 5 * 10 // (500 * 15)) == (750_000, 100)


def test_the_command_prints_the_table(capsys):
    provenance.main([])
    out = capsys.readouterr().out
    assert "`train.n_steps`" in out and provenance.load_record().sources["can"].commit in out
