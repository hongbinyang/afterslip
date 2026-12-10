"""Resuming from a checkpoint, and choosing and recording a resume (milestone 1.3)."""

from __future__ import annotations

import json
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from util.reward_scaling import RunningRewardScaler

from afterslip import checkpoints as ck
from afterslip.runs import file_sha256
from afterslip.upstream import finetune
from afterslip.upstream.pretrain import load_config

# --- compatibility -----------------------------------------------------------------------


@pytest.fixture
def cfg(tmp_path):
    """The real fine-tuning config, with small stand-in files for the two hashed inputs."""
    base = tmp_path / "base.pt"
    norm = tmp_path / "normalization.npz"
    base.write_bytes(b"base policy")
    norm.write_bytes(b"normalization")
    return load_config(finetune.CONFIG, [f"base_policy_path={base}", f"normalization_path={norm}"])


def test_compatibility_holds_the_training_settings_and_input_hashes(cfg, tmp_path):
    record = ck.compatibility(cfg)
    assert set(record) == {*ck.COMPATIBILITY_KEYS, "base_policy_sha256", "normalization_sha256"}
    assert record["env.n_envs"] == 10 and record["act_steps"] == 4
    assert record["train"]["n_train_itr"] == 151 and record["train"]["gamma"] == 0.999
    assert record["model"]["critic"]["mlp_dims"] == [256, 256, 256]
    assert record["base_policy_sha256"] == file_sha256(tmp_path / "base.pt")
    assert record["normalization_sha256"] == file_sha256(tmp_path / "normalization.npz")
    # Bookkeeping entries may differ between the two runs, so they are not recorded.
    for key in ck.FREE_KEYS:
        section, name = key.split(".")
        assert name not in record[section]
    path = tmp_path / "c.pt"
    torch.save(record, path)
    assert torch.load(path, weights_only=True) == record


def test_bookkeeping_settings_do_not_change_compatibility(cfg):
    before = ck.compatibility(cfg)
    cfg.train.checkpoint_every_env_steps = 240_000
    cfg.train.verbose = True
    cfg.device = "mps"
    assert ck.compatibility(cfg) == before


def test_training_settings_do_change_compatibility(cfg):
    before = ck.compatibility(cfg)
    cfg.train.gamma = 0.99
    assert ck.compatibility(cfg) != before


# --- check_compatible --------------------------------------------------------------------


def test_identical_records_are_compatible():
    ck.check_compatible({"a": 1, "train": {"gamma": 0.999}}, {"a": 1, "train": {"gamma": 0.999}})


def test_every_difference_is_named_at_once():
    saved = {"act_steps": 4, "env.n_envs": 10, "train": {"gamma": 0.999}, "gone": 1}
    current = {"act_steps": 4, "env.n_envs": 8, "train": {"gamma": 0.99}, "new": 2}
    with pytest.raises(ValueError) as error:
        ck.check_compatible(saved, current)
    message = str(error.value)
    for key in ("env.n_envs", "train", "gone", "new"):
        assert key in message
    assert "act_steps" not in message


# --- a stand-in agent --------------------------------------------------------------------

PER_ITERATION = 10 * 2 * 4


def _agent(seed: int, itr: int = 1, n_train_itr: int = 3, n_envs: int = 2):
    """A small agent with every attribute checkpoint_data and restore_training_state use."""
    torch.manual_seed(seed)
    model = torch.nn.Linear(3, 2)
    actor_opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    critic_opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    actor_sched = torch.optim.lr_scheduler.StepLR(actor_opt, 2)
    critic_sched = torch.optim.lr_scheduler.StepLR(critic_opt, 2)
    for _ in range(seed % 3 + 1):  # a different training history per seed
        model(torch.ones(1, 3)).sum().backward()
        actor_opt.step()
        critic_opt.step()
        actor_sched.step()
        critic_sched.step()
    scaler = RunningRewardScaler(num_envs=n_envs)
    scaler(reward=np.full((n_envs, 4), float(seed)), first=np.zeros((n_envs, 4)))
    return SimpleNamespace(
        itr=itr,
        cnt_train_step=(itr + 1) * 10 * n_envs * 4,
        n_train_itr=n_train_itr,
        n_steps=10,
        n_envs=n_envs,
        act_steps=4,
        model=model,
        actor_optimizer=actor_opt,
        critic_optimizer=critic_opt,
        actor_lr_scheduler=actor_sched,
        critic_lr_scheduler=critic_sched,
        buffer=SimpleNamespace(reward_scale_running=True, running_reward_scaler=scaler),
    )


def _saved(tmp_path, agent, name=None):
    path = tmp_path / (name or ck.checkpoint_name(int(agent.cnt_train_step)))
    ck.write_checkpoint(ck.checkpoint_data(agent, "cpu", {"x": 1}), path)
    return path


# --- load_checkpoint ---------------------------------------------------------------------


def test_a_checkpoint_loads_for_resuming_on_the_same_device_type(tmp_path):
    data = ck.load_checkpoint(_saved(tmp_path, _agent(1)), "cpu")
    assert data["completed_iterations"] == 2 and data["env_steps"] == 2 * PER_ITERATION


@pytest.mark.parametrize(
    "change",
    [
        {"format": ck.FORMAT + 1},
        {"device_type": "cuda"},
        {"env_steps": 2 * PER_ITERATION + 1},
    ],
)
def test_unresumable_checkpoints_are_refused(tmp_path, change):
    data = ck.checkpoint_data(_agent(1), "cpu", {})
    data.update(change)
    path = tmp_path / "damaged.pt"
    torch.save(data, path)
    with pytest.raises(ValueError):
        ck.load_checkpoint(path, "cpu")


# --- restore_training_state --------------------------------------------------------------


def _same_state(a, b):
    def equal(x, y):
        if isinstance(x, torch.Tensor):
            return torch.equal(x, y)
        if isinstance(x, dict):
            return x.keys() == y.keys() and all(equal(x[k], y[k]) for k in x)
        if isinstance(x, (list, tuple)):
            return len(x) == len(y) and all(equal(i, j) for i, j in zip(x, y))
        return x == y

    return equal(a, b)


def test_restoring_makes_a_fresh_agent_continue_where_the_saved_one_stopped(tmp_path):
    saved_agent = _agent(seed=1, itr=1)
    data = ck.load_checkpoint(_saved(tmp_path, saved_agent), "cpu")
    expected_draws = (random.random(), np.random.rand(), torch.rand(1).item())
    ck.restore_rng_state(data["rng"], "cpu")  # undo those draws, as a new process would

    fresh = _agent(seed=2, itr=0)  # different weights, optimizer and scheduler history
    fresh.cnt_train_step = 0  # as upstream's prepare_run leaves it
    ck.restore_training_state(fresh, data, "cpu")

    assert (random.random(), np.random.rand(), torch.rand(1).item()) == expected_draws
    assert fresh.itr == 2 and fresh.cnt_train_step == 2 * PER_ITERATION
    for name in (
        "model",
        "actor_optimizer",
        "critic_optimizer",
        "actor_lr_scheduler",
        "critic_lr_scheduler",
    ):
        assert _same_state(
            getattr(fresh, name).state_dict(), getattr(saved_agent, name).state_dict()
        ), name
    scaler, original = fresh.buffer.running_reward_scaler, saved_agent.buffer.running_reward_scaler
    assert np.array_equal(scaler.ret_rms.var, original.ret_rms.var)
    assert scaler.ret_rms.count == original.ret_rms.count


def test_a_different_iteration_size_is_refused_before_anything_changes(tmp_path):
    data = ck.load_checkpoint(_saved(tmp_path, _agent(seed=1)), "cpu")
    fresh = _agent(seed=2, itr=0, n_envs=3)
    weights = {k: v.clone() for k, v in fresh.model.state_dict().items()}
    with pytest.raises(ValueError):
        ck.restore_training_state(fresh, data, "cpu")
    assert _same_state(fresh.model.state_dict(), weights) and fresh.itr == 0


def test_a_finished_run_cannot_be_resumed(tmp_path):
    data = ck.load_checkpoint(_saved(tmp_path, _agent(seed=1, itr=2, n_train_itr=3)), "cpu")
    with pytest.raises(ValueError):
        ck.restore_training_state(_agent(seed=2, itr=0, n_train_itr=3), data, "cpu")


# --- latest_checkpoint -------------------------------------------------------------------


def _touch(folder, *names):
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / name).write_bytes(b"")


def test_the_latest_checkpoint_has_the_most_env_steps(tmp_path):
    _touch(tmp_path, ck.checkpoint_name(40), ck.checkpoint_name(80), ck.checkpoint_name(1200))
    assert ck.latest_checkpoint(tmp_path) == tmp_path / ck.checkpoint_name(1200)


def test_a_final_checkpoint_is_latest_by_steps_not_by_name(tmp_path):
    final = ck.checkpoint_name(120, final=True)
    _touch(tmp_path, ck.checkpoint_name(80), final)
    assert max([ck.checkpoint_name(80), final]) != final  # sorting names would pick step 80
    assert ck.latest_checkpoint(tmp_path) == tmp_path / final


def test_unfinished_writes_and_other_files_are_ignored(tmp_path):
    _touch(
        tmp_path,
        ck.checkpoint_name(40),
        ck.checkpoint_name(80) + ".tmp",  # a write interrupted before os.replace
        "notes.txt",
        "last.pt",
    )
    assert ck.latest_checkpoint(tmp_path) == tmp_path / ck.checkpoint_name(40)


@pytest.mark.parametrize("files", [(), (ck.checkpoint_name(40) + ".tmp", "notes.txt")])
def test_no_checkpoint_is_an_error(tmp_path, files):
    _touch(tmp_path, *files)
    with pytest.raises(FileNotFoundError):
        ck.latest_checkpoint(tmp_path)


# --- resume_record -----------------------------------------------------------------------

TRAINING_STATE = [
    "model",
    "actor_optimizer",
    "critic_optimizer",
    "actor_lr_scheduler",
    "critic_lr_scheduler",
    "counters",
]


def test_the_resume_record_names_what_came_back_and_what_did_not(tmp_path):
    path = _saved(tmp_path, _agent(seed=1))
    record = ck.resume_record(path, ck.load_checkpoint(path, "cpu"))
    assert record == {
        "checkpoint": str(path),
        "completed_iterations": 2,
        "env_steps": 2 * PER_ITERATION,
        "restored": [
            *TRAINING_STATE,
            "reward_scaler",
            "rng.python",
            "rng.numpy",
            "rng.torch_cpu",
        ],
        "not_restored": ck.NOT_RESTORED,
    }
    assert json.loads(json.dumps(record)) == record  # the manifest is JSON


def test_only_state_the_checkpoint_holds_is_listed_as_restored(tmp_path):
    data = ck.checkpoint_data(_agent(seed=1), "cpu", {})
    data["reward_scaler"] = None  # a run without running reward scaling
    data["rng"]["torch_device"] = b"\x00"  # as if a device generator had been saved
    restored = ck.resume_record(tmp_path / "x.pt", data)["restored"]
    assert "reward_scaler" not in restored
    assert restored[-1] == "rng.torch_device"
    assert restored[: len(TRAINING_STATE)] == TRAINING_STATE


# --- summarize ---------------------------------------------------------------------------


def _iteration(number, wall_s):
    return {
        "iteration": number,
        "env_steps": 40,
        "rollout_s": wall_s / 2,
        "env_step_s": wall_s / 4,
        "wall_s": wall_s,
        "update_s": wall_s / 2,
        "actor_updated": True,
    }


@pytest.mark.parametrize("first", [0, 2])  # a new run, and one resumed after 2 iterations
def test_the_first_iteration_of_a_run_is_its_warm_up(first):
    iterations = [_iteration(first, 100.0), _iteration(first + 1, 4.0)]
    summary = finetune.summarize(iterations, None)
    assert summary["warm_up_iteration"]["iteration"] == first
    assert summary["steady_rollout_env_steps_per_s"] == 20.0  # 40 steps / 2 s, warm-up left out


# --- the command line --------------------------------------------------------------------


def test_the_command_line_resumes_from_a_run_folders_latest_checkpoint(tmp_path, monkeypatch):
    pretraining = tmp_path / "pretraining"
    _touch(pretraining / "checkpoint", "last.pt")
    stopped = tmp_path / "stopped"
    _touch(stopped / "checkpoints", ck.checkpoint_name(40), ck.checkpoint_name(80))
    calls = []
    monkeypatch.setattr(finetune, "chosen_policy", lambda run, sha: (pretraining, "n", "c", "t"))
    monkeypatch.setattr(finetune, "check_provenance", lambda *args: ("n", "n", "test"))
    monkeypatch.setattr(finetune, "run", lambda *args: calls.append(args))

    finetune.main(["--resume", str(stopped), "--out", str(tmp_path / "resumed")])
    assert calls[0][-1] == stopped / "checkpoints" / ck.checkpoint_name(80)

    checkpoint = stopped / "checkpoints" / ck.checkpoint_name(40)
    finetune.main(["--resume", str(checkpoint), "--out", str(tmp_path / "again")])
    assert calls[1][-1] == checkpoint
