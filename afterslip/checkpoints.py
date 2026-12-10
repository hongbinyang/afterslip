"""Training checkpoints at fixed environment-step intervals, and resume (milestone 1.3, FR-RL-06).

Fine-tuning writes its own checkpoints into the run folder, next to the run record
(afterslip.runs), instead of upstream's `checkpoint/` folder:

    <run>/checkpoints/step_000012000.pt        every `checkpoint_every_env_steps`
    <run>/checkpoints/final_step_000036000.pt  at the end, only if not already on a boundary

Units: one upstream iteration collects n_steps x n_envs x act_steps environment steps (one
"env step" is one action executed in one environment; upstream's cnt_train_step counts the
same). The interval is in environment steps, so it must be a whole number of iterations:
a checkpoint can only be written between iterations, after the PPO update.

Sections below: intervals and file names (pure functions); "Saving", what a checkpoint holds
and how it is written; "Resuming", restoring it into a fresh agent; and choosing and
recording a resume. The design and its reasons: docs/design.md, section 8.1.

A checkpoint file is a dict saved with torch.save and read with
torch.load(path, map_location="cpu", weights_only=True). weights_only refuses arbitrary
Python objects, so every value is a tensor, a number, a string, None, or a list or dict of
those (see rng_state for what that means for the random-number generators).

    format                    1 (bump when the layout changes)
    final                     True for final_step_*.pt
    completed_iterations      iterations fully done (upstream's agent.itr + 1 at save time)
    env_steps                 agent.cnt_train_step == completed_iterations x env_steps_per_iteration
    env_steps_per_iteration   n_steps x n_envs x act_steps of the run that wrote it
    device_type               "cpu", "mps" or "cuda" (torch.device(device).type)
    model                     agent.model.state_dict(): actor_ft (being tuned), actor_old
                              (frozen base), critic, exploration-noise network
    actor_optimizer, critic_optimizer          optimizer.state_dict()
    actor_lr_scheduler, critic_lr_scheduler    scheduler.state_dict()
    reward_scaler             reward_scaler_state(...), or None without running reward scaling
    rng                       rng_state(device)
    compatibility             settings a resume must match (compatibility(cfg))
"""

from __future__ import annotations

import os
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import OmegaConf

from afterslip.runs import file_sha256

# Zero-padded so that names sort in step order (9 digits: up to 999,999,999 env steps).
STEP_DIGITS = 9


def env_steps_per_iteration(n_steps: int, n_envs: int, act_steps: int) -> int:
    """Environment steps collected by one upstream iteration.

    n_steps:   action chunks per environment per iteration (train.n_steps)
    n_envs:    parallel environments (env.n_envs)
    act_steps: actions executed per chunk (act_steps)

    With the fine-tuning config: 300 x 10 x 4 = 12,000.
    """
    for value in (n_steps, n_envs, act_steps):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(
                "expected positive ints: "
                f"n_steps={n_steps!r}, n_envs={n_envs!r}, act_steps={act_steps!r}"
            )
    return n_steps * n_envs * act_steps


def check_interval(interval: int, steps_per_iteration: int) -> int:
    """Return `interval` if checkpoints can land on it exactly; otherwise raise ValueError.

    Valid: a positive whole multiple of steps_per_iteration (12,000, 24,000, ...).
    Invalid: 0, negatives, and anything in between (e.g. 10,000), which upstream could only
    honour by silently moving the checkpoint to another step. The error message names the
    interval, the iteration size and the nearest valid intervals below and above, so the
    user can fix the config.

    Called before the run folder exists: a bad interval stops the run with nothing written.
    """
    q, rem = divmod(interval, steps_per_iteration)
    if interval > 0 and rem == 0:
        return interval

    lower = max(0, q) * steps_per_iteration
    below = lower or "none"
    raise ValueError(
        f"Invalid interval {interval} for steps_per_iteration={steps_per_iteration} "
        f"(below={below}, above={lower + steps_per_iteration})."
    )


def is_boundary(env_steps: int, interval: int) -> bool:
    """True if a checkpoint is due after an iteration that ended at `env_steps` (> 0)."""
    return env_steps > 0 and env_steps % interval == 0


def checkpoint_name(env_steps: int, final: bool = False) -> str:
    """File name for a checkpoint taken at `env_steps`.

    checkpoint_name(12000)             -> "step_000012000.pt"
    checkpoint_name(36000, final=True) -> "final_step_000036000.pt"
    """
    if not 0 <= env_steps < 10**STEP_DIGITS:
        raise ValueError(f"env_steps {env_steps} does not fit in {STEP_DIGITS} digits")
    prefix = "final_" if final else ""
    return f"{prefix}step_{env_steps:0{STEP_DIGITS}d}.pt"


_NAME = re.compile(rf"^(final_)?step_(\d{{{STEP_DIGITS}}})\.pt$")


def parse_checkpoint_name(path: str | Path) -> tuple[int, bool]:
    """(env_steps, final) from a checkpoint file name; ValueError for any other name.

    The inverse of checkpoint_name: parse_checkpoint_name(checkpoint_name(s, f)) == (s, f).
    Accepts a full path; only the file name counts.
    """
    name = Path(path).name
    match = _NAME.fullmatch(name)
    if match is None:
        raise ValueError(f"Invalid checkpoint file name: {name!r}")

    final = bool(match.group(1))
    env_steps = int(match.group(2))
    return env_steps, final


# --- Saving --------------------------------------------------------------------------------

FORMAT = 1


def check_training_only(cfg: Any) -> None:
    """Raise ValueError unless every iteration of this run trains (none is an evaluation).

    Upstream runs an "evaluation" iteration when itr % train.val_freq == 0 (and at itr 0
    unless skip_initial_eval). Such an iteration adds no environment steps to
    cnt_train_step and makes no update, which would break
    env_steps == completed_iterations x env_steps_per_iteration. train.force_train makes
    every iteration train. Called for original and resumed runs, before the run folder
    exists.

    cfg: the run's DictConfig. Optional keys are read with .get(key, default), as upstream does:
        cfg.get("skip_initial_eval", False), cfg.train.get("force_train", False),
        cfg.train.val_freq, cfg.train.n_train_itr
    """
    n_train_itr = int(cfg.train.n_train_itr)
    val_freq = int(cfg.train.val_freq)
    skip_initial_eval = bool(cfg.get("skip_initial_eval", False))
    force_train = bool(cfg.train.get("force_train", False))
    if force_train:
        return

    def evaluates(itr: int) -> bool:
        if skip_initial_eval and itr == 0:
            return False
        return itr % val_freq == 0

    bad = [itr for itr in range(n_train_itr) if evaluates(itr)]
    if bad:
        shown = ", ".join(str(itr) for itr in bad[:5])
        more = f" and {len(bad) - 5} more" if len(bad) > 5 else ""
        raise ValueError(
            f"iterations {shown}{more} of {n_train_itr} would be evaluation iterations "
            f"(train.val_freq={val_freq}, skip_initial_eval={skip_initial_eval}); "
            "they add no env steps, so checkpoint step counts would be wrong. "
            "Set train.val_freq above train.n_train_itr and skip_initial_eval: true, "
            "or train.force_train: true."
        )


def rng_state(device: str) -> dict[str, Any]:
    """The main process's random-number-generator states, in a weights_only-safe form.

    torch.load(weights_only=True) rejects the raw objects:
        random.getstate()     (version int, tuple of 625 ints, None)
        np.random.get_state() ("MT19937", uint32 array of 624, pos int, has_gauss int, cached float)
    so convert them:
        "python":     [version, list of 625 ints, gauss_next]   (gauss_next is None or float)
        "numpy":      {"keys": int64 tensor (624,), "pos": int, "has_gauss": int,
                       "cached_gaussian": float}
        "torch_cpu":  torch.get_rng_state()                       (uint8 tensor)
        "torch_device": the device generator's state, by torch.device(device).type:
                      "cuda" -> torch.cuda.get_rng_state_all()     (list of uint8 tensors)
                      "mps"  -> torch.mps.get_rng_state()          (uint8 tensor)
                      "cpu"  -> None
    int64 holds the uint32 NumPy keys exactly; restore_rng_state converts them back.
    """
    version, internal, gauss_next = random.getstate()
    numpy_state = np.random.get_state(legacy=True)
    if not isinstance(numpy_state, tuple):
        raise RuntimeError(f"unexpected NumPy random state: {type(numpy_state).__name__}")
    _, keys, pos, has_gauss, cached_gaussian = numpy_state

    device_type = torch.device(device).type
    if device_type == "cuda":
        device_state: Any = torch.cuda.get_rng_state_all()
    elif device_type == "mps":
        device_state = torch.mps.get_rng_state()
    else:
        device_state = None

    return {
        "python": [version, list(internal), gauss_next],
        "numpy": {
            "keys": torch.from_numpy(keys.astype(np.int64)),
            "pos": int(pos),
            "has_gauss": int(has_gauss),
            "cached_gaussian": float(cached_gaussian),
        },
        "torch_cpu": torch.get_rng_state(),
        "torch_device": device_state,
    }


def restore_rng_state(state: dict[str, Any], device: str) -> None:
    """Set every generator in `state` back. Inverse of rng_state: draws after a restore
    repeat the draws made right after the state was taken.

    Raise ValueError if the device type differs from the one the state was taken on (a
    "torch_device" of None means cpu): another device's generator cannot be restored.
    """
    device_type = torch.device(device).type
    saved = state["torch_device"]
    if saved is None:
        saved_type = "cpu"
    elif isinstance(saved, list):
        saved_type = "cuda"
    else:
        saved_type = "mps"
    if saved_type != device_type:
        raise ValueError(
            f"random-number state was taken on {saved_type}, cannot restore it on {device_type}"
        )

    version, internal, gauss_next = state["python"]
    random.setstate((version, tuple(internal), gauss_next))

    numpy_state = state["numpy"]
    np.random.set_state(
        (
            "MT19937",
            numpy_state["keys"].numpy().astype(np.uint32),
            numpy_state["pos"],
            numpy_state["has_gauss"],
            numpy_state["cached_gaussian"],
        )
    )

    torch.set_rng_state(state["torch_cpu"])
    if device_type == "cuda":
        torch.cuda.set_rng_state_all(saved)
    elif device_type == "mps":
        torch.mps.set_rng_state(saved)


def reward_scaler_state(scaler: Any) -> dict[str, Any]:
    """The running reward scaler's statistics (upstream util/reward_scaling.py).

    RunningRewardScaler keeps:
        ret              float64 array (n_envs,)  discounted return so far, per environment
        ret_rms.mean     float64 array, shape () or (n_envs,)
        ret_rms.var      float64 array, same shape
        ret_rms.count    float
    Store the arrays as float64 tensors (torch.from_numpy) and count as a float.
    """
    stats = scaler.ret_rms
    return {
        "ret": torch.from_numpy(np.asarray(scaler.ret, dtype=np.float64)),
        "mean": torch.from_numpy(np.asarray(stats.mean, dtype=np.float64)),
        "var": torch.from_numpy(np.asarray(stats.var, dtype=np.float64)),
        "count": float(stats.count),
    }


def restore_reward_scaler(scaler: Any, state: dict[str, Any]) -> None:
    """Inverse of reward_scaler_state: put the statistics back as NumPy float64 arrays."""
    scaler.ret = state["ret"].numpy().copy()
    scaler.ret_rms.mean = state["mean"].numpy().copy()
    scaler.ret_rms.var = state["var"].numpy().copy()
    scaler.ret_rms.count = float(state["count"])


def checkpoint_data(
    agent: Any, device: str, compatibility: dict[str, Any], final: bool = False
) -> dict[str, Any]:
    """The checkpoint dict (layout in the module docstring) for the agent's current state.

    Called at the end of an iteration, after the update and before upstream's itr += 1, so
    the iteration agent.itr is complete. Upstream attributes used:
        agent.itr, agent.cnt_train_step, agent.n_steps, agent.n_envs, agent.act_steps,
        agent.model, agent.actor_optimizer, agent.critic_optimizer,
        agent.actor_lr_scheduler, agent.critic_lr_scheduler,
        agent.buffer.reward_scale_running, agent.buffer.running_reward_scaler
    Raise RuntimeError if env_steps != completed_iterations x env_steps_per_iteration: a
    checkpoint with inconsistent counters is never written.
    """
    completed_iterations = int(agent.itr) + 1
    per_iteration = env_steps_per_iteration(
        int(agent.n_steps), int(agent.n_envs), int(agent.act_steps)
    )
    env_steps = int(agent.cnt_train_step)
    if env_steps != completed_iterations * per_iteration:
        raise RuntimeError(
            f"env_steps {env_steps} != {completed_iterations} completed iterations "
            f"x {per_iteration} env steps per iteration; refusing to write a checkpoint"
        )

    buffer = agent.buffer
    scaler = (
        reward_scaler_state(buffer.running_reward_scaler)
        if getattr(buffer, "reward_scale_running", False)
        else None
    )
    return {
        "format": FORMAT,
        "final": final,
        "completed_iterations": completed_iterations,
        "env_steps": env_steps,
        "env_steps_per_iteration": per_iteration,
        "device_type": torch.device(device).type,
        "model": agent.model.state_dict(),
        "actor_optimizer": agent.actor_optimizer.state_dict(),
        "critic_optimizer": agent.critic_optimizer.state_dict(),
        "actor_lr_scheduler": agent.actor_lr_scheduler.state_dict(),
        "critic_lr_scheduler": agent.critic_lr_scheduler.state_dict(),
        "reward_scaler": scaler,
        "rng": rng_state(device),
        "compatibility": compatibility,
    }


def write_checkpoint(data: dict[str, Any], path: Path) -> None:
    """Save `data` at `path` atomically, never replacing an existing file.

    Atomic: write to a temporary file in the same folder, then os.replace it into place, so
    a crash mid-write leaves either no checkpoint or a whole one, never half of one. The same
    folder, because os.replace is a single atomic rename only within one file system.
    Raise FileExistsError if `path` exists. Create the folder if needed. If the write
    fails, remove the temporary file and let the error propagate.
    """
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"checkpoint {path} already exists; checkpoints are never replaced")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        torch.save(data, temporary)
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


# --- Resuming ------------------------------------------------------------------------------

# Config entries a resumed run must share with the run that wrote the checkpoint: the
# problem (dimensions, chunking, denoising), the networks (model) and every training
# setting (train). Dotted paths into the run's DictConfig.
COMPATIBILITY_KEYS = (
    "obs_dim",
    "action_dim",
    "horizon_steps",
    "act_steps",
    "cond_steps",
    "denoising_steps",
    "ft_denoising_steps",
    "min_std",
    "max_std",
    "env.n_envs",
    "env.max_episode_steps",
    "model",
    "train",
)
# Entries inside those that may differ: bookkeeping, not training. model.device is checked
# separately (device_type); model.actor_policy_path is covered by base_policy_sha256.
FREE_KEYS = (
    "model.device",
    "model.actor_policy_path",
    "train.checkpoint_every_env_steps",
    "train.save_model_freq",
    "train.verbose",
    "train.render",
)


def compatibility(cfg: Any) -> dict[str, Any]:
    """What a resume must match: COMPATIBILITY_KEYS without FREE_KEYS, plus input hashes.

    Returns {dotted key: plain value} for every COMPATIBILITY_KEYS entry, where a section
    ("model", "train") becomes a plain dict (OmegaConf.to_container(..., resolve=True))
    with the FREE_KEYS inside it removed, and two more entries:
        "base_policy_sha256":   file_sha256 of cfg.base_policy_path
        "normalization_sha256": file_sha256 of cfg.normalization_path
    Everything is a str, number, bool, None, list or dict, so it survives weights_only
    loading inside the checkpoint.
    """
    record: dict[str, Any] = {}
    for key in COMPATIBILITY_KEYS:
        value = OmegaConf.select(cfg, key)
        if OmegaConf.is_config(value):
            value = OmegaConf.to_container(value, resolve=True)
        record[key] = value
    for key in FREE_KEYS:
        section, name = key.split(".")
        record[section].pop(name, None)
    record["base_policy_sha256"] = file_sha256(cfg.base_policy_path)
    record["normalization_sha256"] = file_sha256(cfg.normalization_path)
    return record


def check_compatible(saved: dict[str, Any], current: dict[str, Any]) -> None:
    """Raise ValueError naming every entry that differs (saved vs current value), if any.

    A key present in one dict only also counts as a difference.
    """
    missing = "<missing>"
    differences = []
    for key in sorted(saved.keys() | current.keys()):
        old, new = saved.get(key, missing), current.get(key, missing)
        if old == new:
            continue
        if isinstance(old, dict) and isinstance(new, dict):  # a section: name its entries
            for name in sorted(old.keys() | new.keys()):
                if old.get(name, missing) != new.get(name, missing):
                    differences.append(
                        f"{key}.{name}: {old.get(name, missing)!r} -> {new.get(name, missing)!r}"
                    )
        else:
            differences.append(f"{key}: {old!r} -> {new!r}")
    if differences:
        raise ValueError(
            "the checkpoint was written with different settings (saved -> current): "
            + "; ".join(differences)
        )


def load_checkpoint(path: Path, device: str) -> dict[str, Any]:
    """Load a checkpoint for resuming and check that it can be resumed on `device`.

    torch.load(path, map_location="cpu", weights_only=True): tensors land on the CPU and
    load_state_dict moves them to the model's device. Raise ValueError if:
      - data["format"] != FORMAT;
      - data["device_type"] != torch.device(device).type;
      - env_steps != completed_iterations x env_steps_per_iteration (a damaged record).
    """
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("format") != FORMAT:
        raise ValueError(
            f"{path}: checkpoint format {data.get('format')!r}, this code reads format {FORMAT}"
        )
    device_type = torch.device(device).type
    if data["device_type"] != device_type:
        raise ValueError(
            f"{path} was written on {data['device_type']!r}; resuming needs the same device "
            f"type, not {device_type!r}"
        )
    expected = data["completed_iterations"] * data["env_steps_per_iteration"]
    if data["env_steps"] != expected:
        raise ValueError(
            f"{path}: env_steps {data['env_steps']} != {data['completed_iterations']} "
            f"completed iterations x {data['env_steps_per_iteration']} (expected {expected})"
        )
    return data


def restore_training_state(agent: Any, data: dict[str, Any], device: str) -> None:
    """Put a checkpoint's state into a freshly prepared agent, so its next iteration is
    iteration data["completed_iterations"].

    Called after upstream's prepare_run() (which zeroes cnt_train_step) and before the first
    iteration. Restores, with the agent attributes listed in checkpoint_data:
      - the model (strict=True: every parameter must match), both optimizers, both
        schedulers;
      - agent.itr = completed_iterations, agent.cnt_train_step = env_steps;
      - the running reward scaler, if the checkpoint has one (it is None otherwise);
      - the random-number generators, last.
    Raise ValueError, before changing anything, if the agent's iteration size differs from
    data["env_steps_per_iteration"], or if no iterations are left
    (completed_iterations >= agent.n_train_itr).
    """
    per_iteration = env_steps_per_iteration(
        int(agent.n_steps), int(agent.n_envs), int(agent.act_steps)
    )
    if per_iteration != data["env_steps_per_iteration"]:
        raise ValueError(
            f"the checkpoint has {data['env_steps_per_iteration']} env steps per iteration, "
            f"this run has {per_iteration}"
        )
    completed = data["completed_iterations"]
    if completed >= int(agent.n_train_itr):
        raise ValueError(
            f"the checkpoint already completed {completed} of {agent.n_train_itr} iterations"
        )

    agent.model.load_state_dict(data["model"], strict=True)
    agent.actor_optimizer.load_state_dict(data["actor_optimizer"])
    agent.critic_optimizer.load_state_dict(data["critic_optimizer"])
    agent.actor_lr_scheduler.load_state_dict(data["actor_lr_scheduler"])
    agent.critic_lr_scheduler.load_state_dict(data["critic_lr_scheduler"])
    agent.itr = completed
    agent.cnt_train_step = data["env_steps"]
    if data["reward_scaler"] is not None:
        restore_reward_scaler(agent.buffer.running_reward_scaler, data["reward_scaler"])
    restore_rng_state(data["rng"], device)  # last: nothing after it may draw a random number


# --- Choosing and recording a resume -------------------------------------------------------

# What a resume does not bring back, and why. Recorded in every resumed run's manifest, so
# that a resumed run is never read as a bit-exact replay of an uninterrupted one.
NOT_RESTORED = {
    "environment_rng": (
        "each environment process's generators are re-seeded from cfg.seed at start-up, as in "
        "a new run; they live in worker processes and are not saved"
    ),
    "episode_state": (
        "episodes in progress at the checkpoint are not continued; every environment starts "
        "a new episode, and upstream's per-environment episode bookkeeping restarts"
    ),
}


def latest_checkpoint(folder: Path) -> Path:
    """The checkpoint in `folder` with the most env steps; FileNotFoundError if none.

    Only names that parse_checkpoint_name accepts count: a leftover "….pt.tmp" from an
    interrupted write, or any other file, is ignored. At most one file per env-step count
    exists (a final checkpoint is only written off a boundary), so there are no ties.
    """
    found = []
    for path in Path(folder).iterdir():
        try:
            env_steps, _ = parse_checkpoint_name(path)
        except ValueError:
            continue
        found.append((env_steps, path))
    if not found:
        raise FileNotFoundError(f"no checkpoint in {folder}")
    return max(found)[1]


def resume_record(path: Path, data: dict[str, Any]) -> dict[str, Any]:
    """The manifest's "resume" entry for a run resumed from the checkpoint at `path`.

    {
        "checkpoint": str(path),                      (its sha256 is in the manifest's inputs)
        "completed_iterations": data["completed_iterations"],
        "env_steps": data["env_steps"],
        "restored": [names of what restore_training_state put back, in that order],
        "not_restored": NOT_RESTORED,
    }
    "restored" lists: "model", "actor_optimizer", "critic_optimizer",
    "actor_lr_scheduler", "critic_lr_scheduler", "counters"; then "reward_scaler" only if
    the checkpoint has one; then "rng.python", "rng.numpy", "rng.torch_cpu", and
    "rng.torch_device" only if the checkpoint has a device generator state (not None).
    Plain JSON values only: the manifest is a JSON file.
    """
    restored = [
        "model",
        "actor_optimizer",
        "critic_optimizer",
        "actor_lr_scheduler",
        "critic_lr_scheduler",
        "counters",
    ]
    if data["reward_scaler"] is not None:
        restored.append("reward_scaler")
    restored += ["rng.python", "rng.numpy", "rng.torch_cpu"]
    if data["rng"]["torch_device"] is not None:
        restored.append("rng.torch_device")
    return {
        "checkpoint": str(path),
        "completed_iterations": data["completed_iterations"],
        "env_steps": data["env_steps"],
        "restored": restored,
        "not_restored": NOT_RESTORED,
    }
