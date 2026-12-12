"""Which seeds an evaluation may use (milestone 1.4: learning curves choose their own)."""

from __future__ import annotations

import pytest

from afterslip.evaluation import nominal

pytestmark = pytest.mark.unit


def test_a_seed_list_is_all_validation_or_all_fixture():
    assert nominal.seed_set_of(nominal.SEEDS[:50]) == "validation"
    assert nominal.seed_set_of(nominal.TRIAL_SEEDS[:3]) == "fixture"


@pytest.mark.parametrize(
    "seeds",
    [
        (),
        (200_000,),  # final test: never before M3
        (300_000, 300_001),  # fine-tuning rollouts
        (100_000, 0),  # a validation seed mixed with a fixture seed
    ],
)
def test_any_other_seed_list_is_refused(seeds):
    with pytest.raises(ValueError):
        nominal.seed_set_of(seeds)


def test_without_seeds_the_protocol_and_trials_are_unchanged():
    assert nominal.episode_seeds(None, None) == nominal.SEEDS
    assert nominal.episode_seeds(3, None) == nominal.TRIAL_SEEDS[:3]


def test_given_seeds_are_used_as_given():
    assert nominal.episode_seeds(None, nominal.SEEDS[:50]) == nominal.SEEDS[:50]
    with pytest.raises(ValueError, match="not both"):
        nominal.episode_seeds(5, nominal.SEEDS[:50])
    with pytest.raises(ValueError):
        nominal.episode_seeds(None, (200_000,))
