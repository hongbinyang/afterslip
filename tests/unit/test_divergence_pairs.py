"""Which comparisons the divergence command refuses (milestone 1.8; design 7.3)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from afterslip.evaluation import divergence

pytestmark = pytest.mark.unit

PI_0, NORM = "a" * 64, "n" * 64
STATE_SET = divergence.StateSet(
    np.zeros((1, 23)),
    np.zeros(1),
    np.zeros(1),
    {"checkpoint_sha256": PI_0, "normalization_sha256": NORM},
)


def policy(base=PI_0, normalization=NORM, pretraining=False):
    progress = {"epoch": 3} if pretraining else {"env_steps": 120, "base_policy_sha256": base}
    return SimpleNamespace(progress=progress, normalization_sha256=normalization)


def test_a_checkpoint_fine_tuned_from_the_state_sets_pi_0_is_accepted():
    divergence.check_pair(STATE_SET, PI_0, policy(pretraining=True), policy())


def test_another_reference_is_refused():
    with pytest.raises(divergence.PairError, match="not this state set's pi_0"):
        divergence.check_pair(STATE_SET, "b" * 64, policy(pretraining=True), policy())


def test_a_checkpoint_fine_tuned_from_another_base_is_refused():
    with pytest.raises(divergence.PairError, match="its base policy: " + "b" * 64):
        divergence.check_pair(STATE_SET, PI_0, policy(pretraining=True), policy(base="b" * 64))


def test_a_pretraining_checkpoint_is_refused_as_the_candidate():
    with pytest.raises(divergence.PairError, match="none: a pretraining checkpoint"):
        divergence.check_pair(STATE_SET, PI_0, policy(pretraining=True), policy(pretraining=True))


@pytest.mark.parametrize("which", ["reference", "checkpoint"])
def test_another_normalization_file_is_refused(which):
    other = {"normalization": "m" * 64}
    reference = policy(pretraining=True, **(other if which == "reference" else {}))
    candidate = policy(**(other if which == "checkpoint" else {}))
    with pytest.raises(divergence.PairError, match=f"the {which} loaded normalization"):
        divergence.check_pair(STATE_SET, PI_0, reference, candidate)
