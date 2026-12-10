"""Shared integration fixtures."""

from __future__ import annotations

import pytest

from afterslip.data import can_demos
from afterslip.evaluation.nominal import sha256
from afterslip.upstream import finetune
from afterslip.upstream.pretrain import REPO_CONFIGS, load_config, run


@pytest.fixture(scope="session")
def tiny_run(tmp_path_factory):
    """A 1-epoch checkpoint on 2 demos: exercises the plumbing, not the policy's quality."""
    if not (can_demos.DEFAULT_OUT_DIR / "train.npz").is_file():
        pytest.skip("data not prepared; run `make data-can`")
    folder = tmp_path_factory.mktemp("tiny-pretrain")
    overrides = [
        "device=cpu",
        "batch_size=64",
        "train.n_epochs=1",
        "train_dataset.max_n_episodes=2",
        f"logdir={folder}",
        "val_dataset_path=null",
    ]
    run(load_config(REPO_CONFIGS / "pretrain" / "can_reflow_mlp_state.yaml", overrides))
    return folder


@pytest.fixture
def finetune_overrides(tiny_run):
    """The overrides of a tiny fine-tuning config: finetune_overrides(out, *extra).

    Starts from the tiny checkpoint: 3 iterations, one environment, 10 action chunks each.
    """

    def build(out, *extra):
        return [
            *finetune.PILOT_OVERRIDES,
            "train.n_train_itr=3",
            "env.n_envs=1",
            "train.n_steps=10",
            f"base_policy_path={tiny_run / 'checkpoint' / 'last.pt'}",
            f"logdir={out / 'upstream'}",
            *extra,
        ]

    return build


@pytest.fixture
def finetune_cfg(finetune_overrides):
    """Build a tiny fine-tuning config: finetune_cfg(out, *overrides)."""

    def build(out, *extra):
        return load_config(finetune.CONFIG, finetune_overrides(out, *extra))

    return build


@pytest.fixture
def finetune_base(tiny_run):
    """The base-policy entry of a fine-tuning record that starts from the tiny checkpoint."""
    return {"checkpoint_sha256": sha256(tiny_run / "checkpoint" / "last.pt")}
