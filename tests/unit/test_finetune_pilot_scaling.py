"""Scaling and projection of the fine-tuning pilot, on made-up numbers (milestone 1.5b)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "compute" / "finetune_pilot.py"
spec = importlib.util.spec_from_file_location("finetune_pilot", SCRIPT)
assert spec is not None and spec.loader is not None
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)

pytestmark = pytest.mark.unit


def _row(workers, rate, status="complete"):
    return {"workers": workers, "status": status, "steady_rollout_env_steps_per_s": rate}


def _ratios(rows):
    pilot.add_scaling(rows)
    return [(r["rollout_speedup"], r["rollout_efficiency"]) for r in rows]


# configurations


def test_every_configuration_collects_the_same_chunks():
    found = pilot.configurations()
    assert [(name, n) for name, n, _ in found] == [
        ("cpu-1env", 1),
        ("cpu-5env", 5),
        ("cpu-10env", 10),
    ]
    for _, n, overrides in found:
        values = dict(o.split("=") for o in overrides)
        assert int(values["env.n_envs"]) == n
        assert int(values["env.n_envs"]) * int(values["train.n_steps"]) == 15_000


def test_chunks_that_do_not_divide_evenly_are_refused():
    with pytest.raises(ValueError, match="5 workers"):
        pilot.configurations(101)


# add_scaling


def test_speedup_and_efficiency_against_one_worker():
    rows = [_row(1, 200.0), _row(5, 800.0), _row(10, 1200.0)]
    assert _ratios(rows) == [(1.0, 1.0), (4.0, 0.8), (6.0, 0.6)]


def test_the_baseline_is_the_one_worker_row_wherever_it_is():
    assert _ratios([_row(10, 1200.0), _row(1, 200.0)]) == [(6.0, 0.6), (1.0, 1.0)]


def test_efficiency_uses_the_unrounded_speedup():
    # 1003 / 300 = 3.3433..., shown as 3.34; / 5 = 0.6687, where 3.34 / 5 = 0.668
    rows = [_row(1, 300.0), _row(5, 1003.0)]
    assert _ratios(rows)[1] == (3.34, 0.669)


@pytest.mark.parametrize(
    "baseline",
    [None, _row(1, 200.0, status="failed"), _row(1, None)],
    ids=["missing", "failed", "no rate"],
)
def test_without_a_complete_baseline_there_are_no_ratios(baseline):
    rows = [*([baseline] if baseline else []), _row(5, 800.0), _row(10, 1200.0)]
    assert set(_ratios(rows)) == {(None, None)}


def test_an_incomplete_row_gets_no_ratio_but_the_others_do():
    rows = [_row(1, 200.0), _row(5, 800.0, status="failed"), _row(10, 1200.0)]
    assert _ratios(rows) == [(1.0, 1.0), (None, None), (6.0, 0.6)]


# e1_row


def _timed(workers, walls, status="complete"):
    return {"workers": workers, "status": status, "actor_iterations_wall_s": walls}


def test_e1_is_projected_from_ten_workers_even_if_five_are_faster():
    five, ten = _timed(5, [50.0, 50.0]), _timed(10, [70.0, 70.0])
    assert pilot.e1_row([_timed(1, [400.0, 400.0]), five, ten]) is ten


@pytest.mark.parametrize(
    "ten",
    [None, _timed(10, [70.0], status="failed"), _timed(10, [])],
    ids=["missing", "failed", "no actor iteration"],
)
def test_without_a_complete_ten_worker_row_nothing_is_projected(ten):
    rows = [_timed(1, [400.0, 400.0]), _timed(5, [50.0, 50.0]), *([ten] if ten else [])]
    assert pilot.e1_row(rows) is None


# project


def test_projection_from_the_mean_and_the_range_of_the_iterations():
    row = {"actor_iterations_wall_s": [70.0, 74.0], "env_steps_per_iteration": 60_000}
    # 9,060,000 / 60,000 = 151 iterations; x 72 s = 10,872 s = 3.02 h
    assert pilot.project(row, 9_060_000) == {
        "iterations_per_seed": 151,
        "hours_per_seed": 3.0,
        "hours_per_seed_range": [2.9, 3.1],
        "hours_for_5_seeds": 15.1,  # 5 x 3.02, not 5 x 3.0
        "hours_for_8_seeds": 24.2,
    }


def test_the_reference_budget_is_the_configs_planned_training():
    from omegaconf import OmegaConf

    path = SCRIPT.parents[2] / "configs" / "finetune" / "can_ppo_reflow_mlp_state.yaml"
    cfg = OmegaConf.load(path)
    planned = cfg.train.n_train_itr * cfg.env.n_envs * cfg.train.n_steps * cfg.act_steps
    assert planned == pilot.UPSTREAM_CAN_ENV_STEPS == 9_060_000
    assert cfg.env.n_envs * cfg.train.n_steps == pilot.CHUNKS
    assert cfg.env.n_envs == pilot.E1_WORKERS
    assert all(cfg.train.logprob_batch_size % n == 0 for n in pilot.WORKERS)
