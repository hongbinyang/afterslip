"""Can schedule prefixes, preview isolation and a tiny training run across a restart."""

from __future__ import annotations

import json
import math
from copy import deepcopy

import pytest
import torch
from omegaconf import OmegaConf

from afterslip import checkpoints
from afterslip.upstream import configure_reinflow, finetune

pytestmark = pytest.mark.integration


class TinyAgent:
    """Reproduce the upstream constructor hook using two scalar parameters."""

    def __init__(self, cfg):
        configure_reinflow()
        from util.scheduler import CosineAnnealingWarmupRestarts

        self.n_critic_warmup_itr = cfg.train.n_critic_warmup_itr
        for name in ("actor", "critic"):
            settings = cfg.train[f"{name}_lr_scheduler"]
            optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))])
            scheduler = CosineAnnealingWarmupRestarts(
                optimizer,
                first_cycle_steps=settings.first_cycle_steps,
                max_lr=cfg.train[f"{name}_lr"],
                min_lr=settings.min_lr,
                warmup_steps=settings.warmup_steps,
            )
            setattr(self, f"{name}_optimizer", optimizer)
            setattr(self, f"{name}_lr_scheduler", scheduler)
        self.visualize_lr(cfg)

    def visualize_lr(self, cfg):
        # Only the part of the upstream preview that affects training.
        for _ in range(cfg.train.n_train_itr):
            self.actor_lr_scheduler.step()
            self.critic_lr_scheduler.step()


def trace(agent, budget, first=0):
    """Rates before each update, with the upstream critic-only warmup."""
    rows = []
    for i in range(first, budget):
        actor_active = i >= agent.n_critic_warmup_itr
        actor = agent.actor_optimizer.param_groups[0]["lr"] if actor_active else None
        rows.append((actor, agent.critic_optimizer.param_groups[0]["lr"]))
        agent.critic_lr_scheduler.step()
        if actor_active:
            agent.actor_lr_scheduler.step()
    return rows


@pytest.mark.parametrize("budget", [20, 50, 100])
def test_e1_prefix(budget):
    cfg = OmegaConf.load(finetune.CONFIG)
    reference = trace(TinyAgent(cfg), budget)
    cfg.train.n_train_itr = budget
    agent = finetune.build_agent(TinyAgent, cfg)
    assert agent.actor_lr_scheduler.last_epoch == agent.critic_lr_scheduler.last_epoch == 151
    rates = trace(agent, budget)
    assert rates == reference
    assert rates[2][0] == pytest.approx(1e-5 + 5e-6 * (1 + math.cos(math.pi * 41 / 90)))
    if budget == 100:
        assert rates[49][1] == pytest.approx(3e-4)
        assert rates[51][0] == pytest.approx(1e-5)


def test_start_step_comes_from_config():
    cfg = OmegaConf.load(finetune.CONFIG)
    cfg.train.lr_start_step = 0
    agent = finetune.build_agent(TinyAgent, cfg)
    assert agent.actor_lr_scheduler.last_epoch == agent.critic_lr_scheduler.last_epoch == 0
    assert trace(agent, 3)[2][0] == pytest.approx(1e-5)


@pytest.mark.parametrize("budget", [20, 50, 100])
def test_preview_leaves_live_rates_unchanged(budget):
    cfg = OmegaConf.load(finetune.CONFIG)
    cfg.train.n_train_itr = budget
    agent = finetune.build_agent(TinyAgent, cfg)
    schedulers = (agent.actor_lr_scheduler, agent.critic_lr_scheduler)
    before = [deepcopy(s.state_dict()) for s in schedulers]
    expected = trace(finetune.build_agent(TinyAgent, cfg), budget)
    assert finetune.preview_rates(agent, 0, budget) == expected
    assert [s.state_dict() for s in schedulers] == before
    assert trace(agent, budget) == expected


@pytest.mark.parametrize("first", [1, 48, 50, 52, 55])
def test_preview_starts_from_current_state(first):
    cfg = OmegaConf.load(finetune.CONFIG)
    # Shift the starting point so recomputing from a hard-coded 151 cannot work.
    cfg.train.lr_start_step = 152
    expected = trace(finetune.build_agent(TinyAgent, cfg), 55)
    agent = finetune.build_agent(TinyAgent, cfg)
    trace(agent, first)
    assert finetune.preview_rates(agent, first, 55) == expected[first:]
    assert finetune.preview_rates(agent, first, 55) == expected[first:]


@pytest.mark.parametrize("plot", [False, True])
@pytest.mark.parametrize("budget", [20, 50, 100])
def test_schedule_outputs(tmp_path, monkeypatch, plot, budget):
    import matplotlib.pyplot as plt

    cfg = OmegaConf.load(finetune.CONFIG)
    cfg.train.n_train_itr = budget
    agent = finetune.build_agent(TinyAgent, cfg)
    agent.logdir = str(tmp_path)
    agent.n_train_itr = budget
    agent.itr = 1
    trace(agent, agent.itr)
    arch = tmp_path / "architecture.log"
    agent.print_architecture = lambda: arch.write_text("tiny model")
    original = finetune.preview_rates
    calls = []

    def preview(current, first, stop):
        calls.append((first, stop))
        return original(current, first, stop)

    monkeypatch.setattr(finetune, "preview_rates", preview)
    figures = plt.get_fignums()
    finetune.write_schedule_outputs(agent, plot=plot)
    assert arch.read_text() == "tiny model"
    assert calls == ([(1, budget)] if plot else [])
    assert plt.get_fignums() == figures
    image = tmp_path / "test_lr_schedulers.png"
    if plot:
        assert plt.imread(image).std() > 0
    else:
        assert not image.exists()
    # The two critic-only iterations matter, including one before this preview.
    assert trace(agent, budget, first=1) == trace(finetune.build_agent(TinyAgent, cfg), budget)[1:]


def test_recorded_rates_across_resume_and_restart(finetune_cfg, finetune_base, tmp_path):
    # 151 % 11 = 8. The critic wraps after three iterations and the actor after five.
    options = [
        "train.n_train_itr=6",
        "train.checkpoint_every_env_steps=40",
        "train.actor_lr_scheduler.first_cycle_steps=11",
        "train.critic_lr_scheduler.first_cycle_steps=11",
        "train.actor_lr_scheduler.warmup_steps=2",
        "train.critic_lr_scheduler.warmup_steps=2",
    ]
    full = tmp_path / "full"
    resumed = tmp_path / "resumed"
    cfg = finetune_cfg(full, *options)
    expected = trace(finetune.build_agent(TinyAgent, cfg), 6)
    finetune.run(cfg, full, finetune_base)
    source = full / "checkpoints" / checkpoints.checkpoint_name(80)
    finetune.run(finetune_cfg(resumed, *options), resumed, finetune_base, resume=source)

    for folder, first in ((full, 0), (resumed, 2)):
        manifest = json.loads((folder / "manifest.json").read_text())
        assert manifest["config"]["config"]["train"]["lr_start_step"] == 151
        assert (folder / "upstream" / "architecture.log").stat().st_size > 0
        assert (folder / "upstream" / "test_lr_schedulers.png").stat().st_size > 0
        rows = json.loads((folder / "summary.json").read_text())["result"]["iterations"]
        assert [row["iteration"] for row in rows] == list(range(first, 6))
        assert [(row["actor_lr"], row["critic_lr"]) for row in rows] == expected[first:]

    final = checkpoints.checkpoint_name(240)
    a, b = [
        torch.load(folder / "checkpoints" / final, map_location="cpu", weights_only=True)
        for folder in (full, resumed)
    ]
    for role in ("actor", "critic"):
        assert a[f"{role}_lr_scheduler"] == b[f"{role}_lr_scheduler"]
        key = f"{role}_optimizer"
        assert a[key]["param_groups"][0]["lr"] == b[key]["param_groups"][0]["lr"]

    changed = tmp_path / "changed"
    other = finetune_cfg(changed, *options, "train.lr_start_step=0")
    with pytest.raises(ValueError, match="lr_start_step"):
        finetune.run(other, changed, finetune_base, resume=source)
    assert not changed.exists()
