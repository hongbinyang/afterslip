"""The action-divergence metric on toy policy pairs (milestone 1.8; T1.8).

A toy policy is a few lines with the same call shape as Policy.normalized_chunks, chosen so
the right answer can be worked out by hand.
"""

from __future__ import annotations

import numpy as np
import pytest

from afterslip.evaluation import divergence

pytestmark = pytest.mark.unit

STATES = np.random.default_rng(0).normal(size=(30, 23))
EPISODES = np.repeat([100000, 100001, 100002], 10)
OFFSET = np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0, -0.2])


def noise_policy(states, z):
    """The noise itself as the chunk: different for every draw and state."""
    return z.numpy().copy()


def shifted_policy(states, z):
    """noise_policy shifted by a constant per action component."""
    return z.numpy() + OFFSET


def constant(value):
    def policy(states, z):
        return np.full((len(states), 4, 7), value, dtype=float)

    return policy


# --- T1.8: identical policies, and a known offset --------------------------------------------


def test_identical_policies_have_zero_divergence():
    found = divergence.divergence(noise_policy, noise_policy, STATES, EPISODES)

    assert found.msd == 0 and found.rms == 0 and found.msd_per_component == [0.0] * 7
    assert found.energy == 0
    assert found.msd_interval == (0.0, 0.0) and found.energy_interval == (0.0, 0.0)


def test_a_constant_offset_gives_its_square_per_component():
    found = divergence.divergence(noise_policy, shifted_policy, STATES, EPISODES)

    assert found.msd_per_component == pytest.approx(OFFSET**2, abs=1e-12)
    assert found.msd == pytest.approx((OFFSET**2).mean())
    assert found.rms == pytest.approx(np.sqrt((OFFSET**2).mean()))


def test_the_energy_distance_of_two_constant_policies_is_twice_their_distance():
    # No spread within a policy, so only the cross term remains: 2 * ||c_new - c_ref||.
    found = divergence.divergence(constant(0.0), constant(0.1), STATES, EPISODES)

    assert found.energy == pytest.approx(2 * np.sqrt(28 * 0.1**2))
    assert found.msd == pytest.approx(0.01)


def test_the_counts_are_recorded():
    found = divergence.divergence(noise_policy, noise_policy, STATES, EPISODES, draws=4)
    assert (found.n_states, found.n_episodes, found.draws) == (30, 3, 4)


# --- The pieces ------------------------------------------------------------------------------


def test_both_policies_get_the_same_noise_and_states():
    seen = []

    def recording(states, z):
        seen.append((states.copy(), z.clone()))
        return z.numpy().copy()

    divergence.divergence(recording, recording, STATES[:5], EPISODES[:5], draws=3)
    (states_a, z_a), (states_b, z_b) = seen
    assert np.array_equal(states_a, states_b) and (z_a == z_b).all()
    assert np.array_equal(states_a[:3], np.repeat(STATES[:1], 3, axis=0))  # state 0, 3 draws


def test_the_noise_is_fixed_by_its_seed():
    assert (divergence.paired_noise(4, 2, seed=1) == divergence.paired_noise(4, 2, seed=1)).all()
    assert not (
        divergence.paired_noise(4, 2, seed=1) == divergence.paired_noise(4, 2, seed=2)
    ).all()


def test_the_energy_term_matches_its_definition_written_out():
    rng = np.random.default_rng(1)
    a_ref, a_new = rng.normal(size=(2, 3, 4, 7)), rng.normal(size=(2, 3, 4, 7))
    _, energy = divergence.state_terms(a_ref, a_new)

    for s in range(2):
        x, y = a_new[s].reshape(3, -1), a_ref[s].reshape(3, -1)
        pairs = [(i, j) for i in range(3) for j in range(3) if i != j]

        def mean(u, v, pairs=pairs):
            return np.mean([np.linalg.norm(u[i] - v[j]) for i, j in pairs])

        assert energy[s] == pytest.approx(2 * mean(x, y) - mean(x, x) - mean(y, y))


def test_the_bootstrap_resamples_episodes_not_states():
    # One long episode at 1, one short at 0: a replicate is all-long (1), all-short (0) or
    # mixed (100/101). Resampling states instead would stay near 1.
    values = np.array([1.0] * 100 + [0.0])
    episodes = np.array([1] * 100 + [2])
    low, high = divergence.episode_bootstrap(values, episodes)

    assert (low, high) == (0.0, 1.0)


def test_the_bootstrap_is_reproducible_and_collapses_on_equal_episodes():
    values = np.arange(30.0)
    assert divergence.episode_bootstrap(values, EPISODES) == divergence.episode_bootstrap(
        values, EPISODES
    )
    assert divergence.episode_bootstrap(np.full(30, 0.5), EPISODES) == (0.5, 0.5)
