"""Fine-tuning launcher and pilot measurements (milestone 0.7; M1 1.1).

Uses the tiny checkpoint from conftest.py, one environment and a few chunks, on CPU. The
real policy is never fine-tuned in tests; reset seeds come from the training range.
"""

from __future__ import annotations

import json

import pytest
import torch

from afterslip import seeds as seed_ranges
from afterslip.upstream import finetune

pytestmark = pytest.mark.integration


def test_pilot_records_iterations_and_updates_the_actor(finetune_cfg, finetune_base, tmp_path):
    out = tmp_path / "pilot"
    cfg = finetune_cfg(out)
    result = finetune.run(cfg, out, finetune_base, max_minutes=10, pilot=True)

    # n_steps counts chunks: one iteration is n_steps x n_envs x act_steps env steps.
    per_iteration = cfg.train.n_steps * cfg.env.n_envs * cfg.act_steps
    assert [it["env_steps"] for it in result["iterations"]] == [per_iteration] * 3
    assert result["env_steps"] == 3 * per_iteration
    assert [it["actor_updated"] for it in result["iterations"]] == [False, False, True]
    assert result["measured_from"] == "1 iteration(s) with actor updates"
    assert result["hours_per_million_env_steps"] > 0

    summary = json.loads((out / "summary.json").read_text())
    manifest = json.loads((out / "manifest.json").read_text())
    assert summary["status"] == "complete" and summary["kind"] == "finetuning"
    assert manifest["config"]["pilot"] is True and manifest["config"]["network_logging"] is None
    first, last = manifest["config"]["initial_env_seeds"]
    assert first in seed_ranges.TRAINING and last in seed_ranges.TRAINING
    # FR-TRK-01: the seed and the base policy (pi_0) are recorded where every run keeps them.
    assert manifest["seed"] == cfg.seed == first
    assert manifest["inputs"]["base_policy"]["sha256"] == finetune_base["checkpoint_sha256"]
    assert set(manifest["inputs"]) == {"base_policy", "normalization"}

    # The fine-tuned actor moved away from the base policy it started from.
    # actor_old is the frozen base policy; actor_ft.policy the copy being fine-tuned.
    state = torch.load(
        out / "upstream" / "checkpoint" / "state_2.pt", map_location="cpu", weights_only=True
    )
    model = state["model"]
    tuned = {
        k[len("actor_ft.policy.") :]: v
        for k, v in model.items()
        if k.startswith("actor_ft.policy.")
    }
    base = {k[len("actor_old.") :]: v for k, v in model.items() if k.startswith("actor_old.")}
    shared = sorted(set(tuned) & set(base))
    assert shared, "no comparable actor parameters"
    assert any(not torch.equal(tuned[k], base[k]) for k in shared)


def test_the_time_limit_stops_the_run_and_keeps_its_record(finetune_cfg, finetune_base, tmp_path):
    out = tmp_path / "limited"
    cfg = finetune_cfg(out, "train.n_train_itr=1000")
    with pytest.raises(finetune.TimeLimitReached):
        finetune.run(cfg, out, finetune_base, max_minutes=3 / 60, pilot=True)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["status"] == "failed" and "time limit" in summary["error"]


def test_reset_seeds_outside_the_training_range_are_refused(finetune_cfg, finetune_base, tmp_path):
    out = tmp_path / "wrong-seeds"
    cfg = finetune_cfg(out, "seed=100000")  # the M0 validation range
    with pytest.raises(ValueError, match="300000-399999"):
        finetune.run(cfg, out, finetune_base)
    assert not out.exists()


def test_a_run_never_writes_into_an_existing_record(finetune_cfg, finetune_base, tmp_path):
    out = tmp_path / "existing"
    out.mkdir()
    (out / "summary.json").write_text("earlier evidence")
    with pytest.raises(FileExistsError):
        finetune.run(finetune_cfg(out), out, finetune_base)
    assert (out / "summary.json").read_text() == "earlier evidence"
