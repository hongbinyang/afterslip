"""What a checkpoint holds and how it is written (milestone 1.3)."""

from __future__ import annotations

import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from util.reward_scaling import RunningRewardScaler

from afterslip import checkpoints as ck


def _draws():
    return (
        random.random(),
        random.gauss(0, 1),
        np.random.rand(3).tolist(),
        torch.rand(3).tolist(),
    )


def _reload(data, tmp_path):
    path = tmp_path / "x.pt"
    torch.save(data, path)
    return torch.load(path, map_location="cpu", weights_only=True)


# --- check_training_only ----------------------------------------------------------------


def _cfg(skip_initial_eval=True, val_freq=1_000_000, n_train_itr=151, force_train=None):
    train = {"val_freq": val_freq, "n_train_itr": n_train_itr}
    if force_train is not None:
        train["force_train"] = force_train
    return OmegaConf.create({"skip_initial_eval": skip_initial_eval, "train": train})


def test_the_finetuning_config_trains_in_every_iteration():
    ck.check_training_only(_cfg())


@pytest.mark.parametrize(
    "cfg",
    [
        _cfg(skip_initial_eval=False),  # itr 0 evaluates
        _cfg(val_freq=50),  # itr 50 and 100 evaluate
        _cfg(val_freq=150),  # itr 150 is the last planned iteration
    ],
)
def test_configs_with_evaluation_iterations_are_rejected(cfg):
    with pytest.raises(ValueError):
        ck.check_training_only(cfg)


def test_val_freq_at_the_planned_total_never_evaluates():
    ck.check_training_only(_cfg(val_freq=151))


def test_force_train_trains_in_every_iteration():
    ck.check_training_only(_cfg(skip_initial_eval=False, val_freq=1, force_train=True))


# --- random-number generators ----------------------------------------------------------


def test_rng_state_survives_weights_only_loading_and_restores_the_same_draws(tmp_path):
    random.seed(1)
    np.random.seed(2)
    torch.manual_seed(3)
    random.gauss(0, 1)  # leaves a cached Gaussian in Python's generator
    state = _reload(ck.rng_state("cpu"), tmp_path)
    expected = _draws()
    _draws()  # move every generator on
    ck.restore_rng_state(state, "cpu")
    assert _draws() == expected


def test_cpu_has_no_device_generator_state():
    assert ck.rng_state("cpu")["torch_device"] is None


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_mps_generator_state_is_saved_and_restored(tmp_path):
    torch.mps.manual_seed(4)
    state = _reload(ck.rng_state("mps"), tmp_path)
    expected = torch.rand(3, device="mps").cpu()
    ck.restore_rng_state(state, "mps")
    assert torch.equal(torch.rand(3, device="mps").cpu(), expected)


def test_a_state_from_another_device_type_is_refused():
    state = ck.rng_state("cpu")
    state["torch_device"] = torch.zeros(8, dtype=torch.uint8)  # as if taken on a GPU
    with pytest.raises(ValueError):
        ck.restore_rng_state(state, "cpu")


# --- reward scaler -----------------------------------------------------------------------


def test_reward_scaler_statistics_round_trip(tmp_path):
    scaler = RunningRewardScaler(num_envs=2, gamma=0.999)
    rng = np.random.default_rng(0)
    scaler(reward=rng.random((2, 5)), first=np.zeros((2, 5)))
    state = _reload(ck.reward_scaler_state(scaler), tmp_path)

    fresh = RunningRewardScaler(num_envs=2, gamma=0.999)
    ck.restore_reward_scaler(fresh, state)
    for name in ("mean", "var", "count"):
        assert np.array_equal(getattr(fresh.ret_rms, name), getattr(scaler.ret_rms, name))
    assert np.array_equal(fresh.ret, scaler.ret)
    reward = rng.random((2, 5))
    assert np.array_equal(fresh.transform(reward), scaler.transform(reward))


# --- checkpoint_data ---------------------------------------------------------------------


def _agent(itr=1, completed=None):
    model = torch.nn.Linear(3, 2)
    actor_opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    critic_opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    model(torch.ones(1, 3)).sum().backward()
    actor_opt.step()
    critic_opt.step()
    scaler = RunningRewardScaler(num_envs=2)
    per_iteration = 10 * 2 * 4
    done = itr + 1 if completed is None else completed
    return SimpleNamespace(
        itr=itr,
        cnt_train_step=done * per_iteration,
        n_steps=10,
        n_envs=2,
        act_steps=4,
        model=model,
        actor_optimizer=actor_opt,
        critic_optimizer=critic_opt,
        actor_lr_scheduler=torch.optim.lr_scheduler.StepLR(actor_opt, 5),
        critic_lr_scheduler=torch.optim.lr_scheduler.StepLR(critic_opt, 5),
        buffer=SimpleNamespace(reward_scale_running=True, running_reward_scaler=scaler),
    )


def test_checkpoint_data_holds_the_training_state(tmp_path):
    agent = _agent(itr=1)
    data = _reload(ck.checkpoint_data(agent, "cpu", {"n_train_itr": 3}), tmp_path)
    assert data["format"] == ck.FORMAT and data["final"] is False
    assert data["completed_iterations"] == 2
    assert data["env_steps"] == 160 and data["env_steps_per_iteration"] == 80
    assert data["device_type"] == "cpu"
    assert data["compatibility"] == {"n_train_itr": 3}
    assert data["model"].keys() == agent.model.state_dict().keys()
    assert data["actor_optimizer"]["state"][0]["step"] == 1
    assert data["actor_lr_scheduler"] == agent.actor_lr_scheduler.state_dict()
    assert data["reward_scaler"] is not None and data["rng"]["torch_device"] is None


def test_no_reward_scaler_is_recorded_as_none():
    agent = _agent()
    agent.buffer = SimpleNamespace(reward_scale_running=False)
    assert ck.checkpoint_data(agent, "cpu", {})["reward_scaler"] is None


def test_inconsistent_counters_are_never_written():
    # match: NotImplementedError is also a RuntimeError, so the type alone proves nothing.
    with pytest.raises(RuntimeError, match="env_steps"):
        ck.checkpoint_data(_agent(itr=1, completed=1), "cpu", {})


# --- write_checkpoint --------------------------------------------------------------------


def test_write_creates_the_folder_and_leaves_no_temporary_file(tmp_path):
    path = tmp_path / "checkpoints" / ck.checkpoint_name(80)
    ck.write_checkpoint({"env_steps": 80}, path)
    assert torch.load(path, weights_only=True) == {"env_steps": 80}
    assert [p.name for p in path.parent.iterdir()] == [path.name]


def test_write_never_replaces_an_existing_checkpoint(tmp_path):
    path = tmp_path / ck.checkpoint_name(80)
    ck.write_checkpoint({"env_steps": 80}, path)
    with pytest.raises(FileExistsError):
        ck.write_checkpoint({"env_steps": 999}, path)
    assert torch.load(path, weights_only=True) == {"env_steps": 80}


def test_a_failed_write_leaves_nothing_behind(tmp_path, monkeypatch):
    def broken_save(obj, f, *args, **kwargs):
        if hasattr(f, "write"):
            f.write(b"half a checkpoint")
        else:
            with open(f, "wb") as out:
                out.write(b"half a checkpoint")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", broken_save)
    path = tmp_path / ck.checkpoint_name(80)
    with pytest.raises(OSError):
        ck.write_checkpoint({"env_steps": 80}, path)
    assert list(tmp_path.iterdir()) == []
