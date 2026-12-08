"""The PPO dataset is built in float32 before it moves to the device (milestone 1.5).

Upstream's PPOFlowBuffer.make_dataset (buffer.py:859) creates each tensor from a float64
NumPy array directly on the training device and converts it to float32 afterwards. Apple's
MPS backend has no float64, so fine-tuning with device=mps fails at the first update.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from afterslip.upstream import configure_reinflow
from afterslip.upstream.finetune import float32_dataset

pytestmark = pytest.mark.unit

# Shapes as in the Can fine-tuning config: n_steps chunks x n_envs environments; one
# observation step of 23 numbers; chains of (denoising steps + 1) x 4 actions x 7 numbers.
N_STEPS, N_ENVS, COND_STEPS, OBS_DIM, CHAIN, HORIZON, ACT_DIM = 5, 2, 1, 23, 5, 4, 7


def _buffer(device: str) -> SimpleNamespace:
    """Just the attributes make_dataset reads, filled like a rollout fills them (float64)."""
    rng = np.random.default_rng(0)
    pair = (N_STEPS, N_ENVS)
    return SimpleNamespace(
        device=device,
        obs_trajs={"state": rng.normal(size=(*pair, COND_STEPS, OBS_DIM))},
        chains_trajs=rng.normal(size=(*pair, CHAIN, HORIZON, ACT_DIM)),
        returns_trajs=rng.normal(size=pair),
        value_trajs=rng.normal(size=pair),
        advantages_trajs=rng.normal(size=pair),
        logprobs_trajs=rng.normal(size=pair),
    )


def _upstream(buffer: SimpleNamespace) -> tuple:
    configure_reinflow()
    from agent.finetune.reinflow.buffer import PPOFlowBuffer

    return PPOFlowBuffer.make_dataset(buffer)  # type: ignore[arg-type]


def test_float32_dataset_equals_upstream_on_cpu():
    ours = float32_dataset(_buffer("cpu"))
    theirs = _upstream(_buffer("cpu"))
    assert len(ours) == len(theirs) == 6
    for a, b in zip(ours, theirs):
        assert a.dtype == torch.float32 and a.device.type == "cpu"
        assert a.shape == b.shape
        assert torch.equal(a, b)  # bit-identical: only the order of convert and move changes


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS on this machine")
def test_upstream_fails_on_mps_and_ours_matches_cpu():
    with pytest.raises(TypeError, match="float64"):
        _upstream(_buffer("mps"))
    for a, b in zip(float32_dataset(_buffer("mps")), float32_dataset(_buffer("cpu"))):
        assert a.device.type == "mps"
        assert torch.equal(a.cpu(), b)
