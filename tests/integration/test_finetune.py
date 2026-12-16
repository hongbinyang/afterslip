"""Fine-tuning launcher and pilot measurements (milestone 0.7; M1 1.1).

Uses the tiny checkpoint from conftest.py, one environment and a few chunks, on CPU. The
real policy is never fine-tuned in tests; reset seeds come from the training range.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys

import pytest
import torch

from afterslip import checkpoints as ck
from afterslip import seeds as seed_ranges
from afterslip.runs import file_sha256
from afterslip.upstream import finetune

pytestmark = pytest.mark.integration


def test_the_worker_count_is_configurable(finetune_cfg, finetune_base, tmp_path):
    """T1.5 (a): training with several workers completes; each adds its environment steps."""
    cfg = finetune_cfg(tmp_path / "run", "env.n_envs=2")
    result = finetune.run(cfg, tmp_path / "run", finetune_base, max_minutes=10)
    steps = cfg.train.n_steps * 2 * cfg.act_steps
    assert [it["env_steps"] for it in result["iterations"]] == [steps] * 3
    manifest = json.loads((tmp_path / "run" / "manifest.json").read_text())
    assert manifest["config"]["initial_env_seeds"] == [cfg.seed, cfg.seed + 1]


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
    assert manifest["config"]["resume"] is None  # a new run, not a continuation

    # Milestone 1.3: our checkpoints replace upstream's. With the default interval
    # (120,000 env steps) a 3-iteration run ends between boundaries: one final checkpoint.
    final = ck.checkpoint_name(3 * per_iteration, final=True)
    assert result["checkpoints"] == [final]
    assert list((out / "upstream" / "checkpoint").iterdir()) == []

    # The fine-tuned actor moved away from the base policy it started from.
    # actor_old is the frozen base policy; actor_ft.policy the copy being fine-tuned.
    state = torch.load(out / "checkpoints" / final, map_location="cpu", weights_only=True)
    assert state["completed_iterations"] == 3 and state["env_steps"] == 3 * per_iteration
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


def test_checkpoints_land_on_every_interval_boundary(finetune_cfg, finetune_base, tmp_path):
    out = tmp_path / "every-two"
    # One iteration of the tiny config is 10 x 1 x 4 = 40 env steps; 3 planned iterations.
    cfg = finetune_cfg(out, "train.checkpoint_every_env_steps=80")
    result = finetune.run(cfg, out, finetune_base)
    names = [ck.checkpoint_name(80), ck.checkpoint_name(120, final=True)]
    assert result["checkpoints"] == names
    assert sorted(p.name for p in (out / "checkpoints").iterdir()) == sorted(names)
    epochs = []
    for name in names:
        state = torch.load(out / "checkpoints" / name, map_location="cpu", weights_only=True)
        steps, final = ck.parse_checkpoint_name(name)
        assert state["env_steps"] == steps and state["final"] is final
        assert state["completed_iterations"] == steps // 40
        epochs.append(state["actor_lr_scheduler"]["last_epoch"])
    # The schedule advances once per iteration (upstream's update_lr), so the saved
    # scheduler is one step further in the checkpoint one iteration later.
    assert epochs[1] - epochs[0] == 1
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["config"]["checkpoint_every_env_steps"] == 80


def test_a_boundary_at_the_end_needs_no_final_checkpoint(finetune_cfg, finetune_base, tmp_path):
    out = tmp_path / "every-one"
    result = finetune.run(
        finetune_cfg(out, "train.checkpoint_every_env_steps=40"), out, finetune_base
    )
    assert result["checkpoints"] == [ck.checkpoint_name(s) for s in (40, 80, 120)]


@pytest.mark.parametrize(
    "override",
    [
        "train.checkpoint_every_env_steps=60",  # not a whole number of 40-step iterations
        "train.val_freq=2",  # iteration 2 would evaluate
    ],
)
def test_unsupported_checkpoint_settings_write_nothing(
    finetune_cfg, finetune_base, tmp_path, override
):
    out = tmp_path / "refused"
    with pytest.raises(ValueError):
        finetune.run(finetune_cfg(out, override), out, finetune_base)
    assert not out.exists()


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def test_a_resumed_run_continues_to_the_planned_total(finetune_cfg, finetune_base, tmp_path):
    # A: the uninterrupted reference, a checkpoint after every 40-step iteration.
    a = tmp_path / "a"
    finetune.run(finetune_cfg(a, "train.checkpoint_every_env_steps=40"), a, finetune_base)
    source = a / "checkpoints" / ck.checkpoint_name(80)
    files_before = {p.name: file_sha256(p) for p in a.rglob("*") if p.is_file()}

    # B: resumes from A's checkpoint after 2 of 3 iterations, into its own folder.
    b = tmp_path / "b"
    cfg = finetune_cfg(b, "train.checkpoint_every_env_steps=40")
    result = finetune.run(cfg, b, finetune_base, resume=source)

    # Exactly the one remaining iteration ran: no repeat, no extra evaluation iteration.
    assert [it["iteration"] for it in result["iterations"]] == [2]
    assert result["env_steps"] == 40
    assert result["checkpoints"] == [ck.checkpoint_name(120)]
    assert list((b / "upstream" / "checkpoint").iterdir()) == []

    # B ends where A ended: counters, optimizer step counts and schedule position.
    end_a = _load(a / "checkpoints" / ck.checkpoint_name(120))
    end_b = _load(b / "checkpoints" / ck.checkpoint_name(120))
    for key in ("completed_iterations", "env_steps"):
        assert end_b[key] == end_a[key]
    for name in ("actor_optimizer", "critic_optimizer"):
        steps_a = [s["step"] for s in end_a[name]["state"].values()]
        steps_b = [s["step"] for s in end_b[name]["state"].values()]
        assert steps_b == steps_a, name
    # The whole scheduler state: cycle position (last_epoch, step_in_cycle) and rates.
    for name in ("actor_lr_scheduler", "critic_lr_scheduler"):
        assert end_b[name] == end_a[name], name
    for name in ("actor_optimizer", "critic_optimizer"):
        rates_a = [g["lr"] for g in end_a[name]["param_groups"]]
        assert [g["lr"] for g in end_b[name]["param_groups"]] == rates_a, name

    # The source is an input of B, by hash, and A's folder is untouched.
    manifest = json.loads((b / "manifest.json").read_text())
    assert manifest["inputs"]["resume_checkpoint"]["sha256"] == files_before[source.name]
    assert {p.name: file_sha256(p) for p in a.rglob("*") if p.is_file()} == files_before


@pytest.mark.parametrize(
    "override, source",
    [
        ("train.gamma=0.99", 80),  # a training setting changed
        ("train.n_train_itr=4", 80),  # the planned total changed
        ("train.checkpoint_every_env_steps=40", 120),  # nothing left to do
    ],
)
def test_resumes_that_cannot_continue_write_nothing(
    finetune_cfg, finetune_base, tmp_path, override, source
):
    a = tmp_path / "a"
    finetune.run(finetune_cfg(a, "train.checkpoint_every_env_steps=40"), a, finetune_base)
    b = tmp_path / "b"
    with pytest.raises(ValueError):
        finetune.run(
            finetune_cfg(b, "train.checkpoint_every_env_steps=40", override),
            b,
            finetune_base,
            resume=a / "checkpoints" / ck.checkpoint_name(source),
        )
    assert not b.exists()


def test_a_killed_run_resumes_from_its_latest_checkpoint(
    finetune_cfg, finetune_base, tmp_path, monkeypatch
):
    # A is stopped (Ctrl-C) while writing its last checkpoint, after 3 of 3 iterations.
    a = tmp_path / "a"
    save = torch.save

    def interrupted_save(obj, path, *args, **kwargs):
        if ck.checkpoint_name(120) in str(path):
            path.write_bytes(b"half a checkpoint")
            raise KeyboardInterrupt
        save(obj, path, *args, **kwargs)

    monkeypatch.setattr(torch, "save", interrupted_save)
    with pytest.raises(KeyboardInterrupt):
        finetune.run(finetune_cfg(a, "train.checkpoint_every_env_steps=40"), a, finetune_base)
    monkeypatch.setattr(torch, "save", save)
    assert json.loads((a / "summary.json").read_text())["status"] == "interrupted"
    # Only complete checkpoints remain: the half-written file was removed.
    assert sorted(p.name for p in (a / "checkpoints").iterdir()) == [
        ck.checkpoint_name(40),
        ck.checkpoint_name(80),
    ]

    # B continues from A's latest checkpoint; its random generators start exactly there.
    source = ck.latest_checkpoint(a / "checkpoints")
    rng_after_restore = []
    instrument = finetune.instrument

    def instrument_and_watch(agent, record, iterations):
        instrument(agent, record, iterations)
        prepare_run = agent.prepare_run

        def prepare_run_and_watch():
            prepare_run()
            rng_after_restore.append(ck.rng_state("cpu"))

        agent.prepare_run = prepare_run_and_watch

    monkeypatch.setattr(finetune, "instrument", instrument_and_watch)
    b = tmp_path / "b"
    cfg = finetune_cfg(b, "train.checkpoint_every_env_steps=40")
    result = finetune.run(cfg, b, finetune_base, resume=source)

    assert [it["iteration"] for it in result["iterations"]] == [2]
    assert result["checkpoints"] == [ck.checkpoint_name(120)]
    saved_rng = _load(source)["rng"]
    assert rng_after_restore[0]["python"] == saved_rng["python"]
    assert rng_after_restore[0]["numpy"]["pos"] == saved_rng["numpy"]["pos"]
    assert torch.equal(rng_after_restore[0]["numpy"]["keys"], saved_rng["numpy"]["keys"])
    assert torch.equal(rng_after_restore[0]["torch_cpu"], saved_rng["torch_cpu"])

    # B's manifest says where it came from and what a resume does not bring back.
    manifest = json.loads((b / "manifest.json").read_text())
    record = manifest["config"]["resume"]
    assert record["checkpoint"] == str(source) and record["env_steps"] == 80
    assert "reward_scaler" in record["restored"]
    assert set(record["not_restored"]) == {"environment_rng", "episode_state"}
    assert manifest["inputs"]["resume_checkpoint"]["sha256"] == file_sha256(source)


# Runs a tiny fine-tuning run in its own process and kills it with SIGKILL in the middle of
# writing the 120-step checkpoint: a hard kill, as by `kill -9`, that skips
# write_checkpoint's cleanup and RunRecord's summary.
_KILLED_RUN = """
import json, os, signal, sys
from pathlib import Path
import torch
from afterslip import checkpoints as ck
from afterslip.upstream import finetune
from afterslip.upstream.pretrain import load_config

out, overrides, base = Path(sys.argv[1]), json.loads(sys.argv[2]), json.loads(sys.argv[3])
save = torch.save

def save_then_die(obj, path, *args, **kwargs):
    if ck.checkpoint_name(120) in str(path):
        Path(path).write_bytes(b"half a checkpoint")  # the temporary file, partly written
        os.kill(os.getpid(), signal.SIGKILL)
    save(obj, path, *args, **kwargs)

torch.save = save_then_die
finetune.run(load_config(finetune.CONFIG, overrides), out, base)
"""


def test_a_hard_killed_run_resumes_from_its_latest_complete_checkpoint(
    finetune_overrides, finetune_cfg, finetune_base, tmp_path
):
    a = tmp_path / "a"
    overrides = finetune_overrides(a, "train.checkpoint_every_env_steps=40")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    killed = subprocess.run(
        [
            sys.executable,
            "-c",
            _KILLED_RUN,
            str(a),
            json.dumps(overrides),
            json.dumps(finetune_base),
        ],
        env=env,
        timeout=600,
    )
    assert killed.returncode == -signal.SIGKILL

    # No cleanup ran: the partial temporary file and no summary are left behind.
    temporary = ck.checkpoint_name(120) + ".tmp"
    assert sorted(p.name for p in (a / "checkpoints").iterdir()) == [
        ck.checkpoint_name(40),
        ck.checkpoint_name(80),
        temporary,
    ]
    assert (a / "manifest.json").exists() and not (a / "summary.json").exists()

    # The latest complete checkpoint is chosen, never the partial file, and the run resumes.
    source = ck.latest_checkpoint(a / "checkpoints")
    assert source == a / "checkpoints" / ck.checkpoint_name(80)
    b = tmp_path / "b"
    cfg = finetune_cfg(b, "train.checkpoint_every_env_steps=40")
    result = finetune.run(cfg, b, finetune_base, resume=source)
    assert [it["iteration"] for it in result["iterations"]] == [2]
    assert result["checkpoints"] == [ck.checkpoint_name(120)]
    end = _load(b / "checkpoints" / ck.checkpoint_name(120))
    assert end["completed_iterations"] == 3 and end["env_steps"] == 120
    assert (a / "checkpoints" / temporary).read_bytes() == b"half a checkpoint"  # untouched
