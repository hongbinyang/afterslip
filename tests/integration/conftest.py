"""Shared integration fixtures."""

from __future__ import annotations

import pytest

from afterslip.data import can_demos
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
