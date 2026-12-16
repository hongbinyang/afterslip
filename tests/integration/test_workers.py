"""The worker count changes the speed, not any environment's results (1.5b, T1.5, FR-ENV-06)."""

from __future__ import annotations

import numpy as np
import pytest

from afterslip.upstream import finetune, workers
from afterslip.upstream.pretrain import load_config

pytestmark = pytest.mark.integration

SEEDS = [11, 12, 13]  # fixture seeds (docs/seeds.md)
EPISODE_CHUNKS = 5  # a short step limit, so the replay crosses an episode boundary
CHUNKS = 8


@pytest.fixture(scope="module")
def cfg():
    # Without normalization, so that the test needs no downloaded data.
    act_steps = 4
    return load_config(
        finetune.CONFIG,
        ["normalization_path=null", f"env.max_episode_steps={EPISODE_CHUNKS * act_steps}"],
    )


def _replay(cfg, seeds):
    actions = np.stack(
        [workers.fixed_actions(s, CHUNKS, cfg.act_steps, cfg.action_dim) for s in seeds]
    )
    venv = workers.make_workers(cfg, len(seeds))
    try:
        return workers.replay(venv, seeds, actions)
    finally:
        venv.close()


@pytest.fixture(scope="module")
def together(cfg):
    return dict(zip(SEEDS, _replay(cfg, SEEDS)))


def test_a_trace_covers_an_episode_boundary_and_the_next_reset(cfg, together):
    for trace in together.values():
        assert trace.observations.shape == (CHUNKS + 1, cfg.obs_dim)
        assert trace.rewards.shape == (CHUNKS,)
        assert np.flatnonzero(trace.truncated).tolist() == [EPISODE_CHUNKS - 1]
        assert not trace.terminated.any()
        # The observation after the last chunk is the next episode's reset: a new can position.
        first, second = trace.observations[0], trace.observations[EPISODE_CHUNKS]
        assert not np.array_equal(first, second)


def test_different_seeds_give_different_episodes(together):
    """Otherwise equal traces below would not show that each worker kept its own seed."""
    for i, a in enumerate(SEEDS):
        for b in SEEDS[i + 1 :]:
            assert workers.differences(together[a], together[b])
            assert not np.array_equal(together[a].observations[0], together[b].observations[0])


@pytest.mark.parametrize("seed", SEEDS)
def test_a_seed_gives_the_same_trace_alone_and_next_to_others(cfg, together, seed):
    (alone,) = _replay(cfg, [seed])
    assert workers.differences(alone, together[seed]) == []


def test_the_worker_position_does_not_matter(cfg, together):
    order = SEEDS[::-1]
    for seed, trace in zip(order, _replay(cfg, order)):
        assert workers.differences(trace, together[seed]) == []


def test_seeds_and_actions_must_match(cfg):
    with pytest.raises(ValueError, match="2 seeds"):
        workers.replay(None, [1, 2], np.zeros((3, 1, 4, 7)))
