"""Run upstream ReinFlow PPO fine-tuning from the selected policy (0.7 pilot; start of M1 1.1).

Like afterslip.upstream.pretrain, this loads a project config, applies `key=value`
overrides and runs the upstream agent named by `_target_` (here TrainPPOFlowAgent), without
upstream's own launcher. The base policy is the one chosen for evaluation (the recorded
selection, or --run), with its checkpoint and normalization hashes checked first.

What it adds around the upstream loop, without changing upstream code:
- on macOS, a reference to upstream's shared observation buffer, without which the
  environment subprocesses fail to start ("spawn"; keep_shared_buffers_alive);
- a run record (afterslip.runs): manifest.json, console.log, summary.json, with upstream's
  own log folder inside the run folder;
- per-iteration timings: wall time, time inside the vectorized environment step, and the
  PPO update (advantage computation plus gradient epochs), plus environment steps;
- device selection: `device` is resolved first (afterslip.device), so the record names the
  device used, never "auto";
- the PPO dataset is converted to float32 before it moves to the device (float32_dataset),
  which Apple MPS requires;
- a hard time limit (--max-minutes): the run stops, is recorded as failed with its progress,
  and the environment subprocesses are closed.

Units: upstream's `train.n_steps` counts action chunks per environment; every chunk executes
`act_steps` environment steps, so one iteration is n_steps x n_envs x act_steps environment
steps (upstream's own `cnt_train_step` counts the same).

--pilot bounds the run for the compute estimate (0.7): 4 iterations (2 critic warm-up, 2 with
actor updates), no in-training evaluation, a checkpoint only at the end, labelled as a pilot.
A pilot says nothing about whether fine-tuning helps.

    python -m afterslip.upstream.finetune --pilot [--max-minutes 20] [env.n_envs=8 device=cpu]
"""

from __future__ import annotations

import argparse
import signal
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf

from afterslip import seeds as seed_ranges
from afterslip.device import resolve_device
from afterslip.evaluation.nominal import check_provenance, chosen_policy, sha256
from afterslip.runs import RunRecord
from afterslip.upstream import REPO_ROOT
from afterslip.upstream.pretrain import REPO_CONFIGS, load_config

CONFIG = REPO_CONFIGS / "finetune" / "can_ppo_reflow_mlp_state.yaml"
DEFAULT_OUT = REPO_ROOT / "outputs" / "finetune-pilot"
CLOSE_TIMEOUT_S = 60  # a normal close waits at most this long for the env processes
PILOT_OVERRIDES = ["train.n_train_itr=4", "train.save_model_freq=1000000"]
PILOT_NOTE = (
    "Pilot run for the compute estimate (milestone 0.7): a few iterations measure cost only; "
    "they say nothing about whether fine-tuning helps. Its checkpoint is not for evaluation."
)


class TimeLimitReached(RuntimeError):
    """The run hit --max-minutes; it is recorded as failed with the progress so far."""


def _wrap(owner: Any, name: str, counter: dict, key: str) -> None:
    """Replace owner.name with a version that adds its run time to counter[key]."""
    original = getattr(owner, name)

    def timed(*args, **kwargs):
        start = time.perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            counter[key] += time.perf_counter() - start

    setattr(owner, name, timed)


def float32_dataset(buffer) -> tuple:
    """Upstream's PPOFlowBuffer.make_dataset, converted to float32 before moving to the device.

    Upstream (third_party/ReinFlow/agent/finetune/reinflow/buffer.py:860) builds each tensor
    as `torch.tensor(array, device=...).float()`: the NumPy float64 array becomes a float64
    tensor on the device and is converted there. Apple MPS has no float64, so fine-tuning with
    device=mps failed at the first update. Converting first gives the same float32 values
    (bit-identical on the CPU) and makes one copy instead of two.

    Buffer arrays (NumPy float64), returned in this order as float32 tensors on buffer.device
    with the first two dimensions merged (flatten(0, 1)); callers unpack them by position:
        obs_trajs["state"]   (n_steps, n_envs, cond_steps, obs_dim) = (.., .., 1, 23)
        chains_trajs         (n_steps, n_envs, ft denoising steps + 1, horizon 4, action 7)
        returns_trajs, value_trajs, advantages_trajs, logprobs_trajs    (n_steps, n_envs)
    n_steps counts action chunks per environment in one iteration (train.n_steps).
    """
    device = buffer.device

    def _to_device_f32(array):
        return torch.as_tensor(array, dtype=torch.float32).to(device).flatten(0, 1)

    obs = _to_device_f32(buffer.obs_trajs["state"])
    chains = _to_device_f32(buffer.chains_trajs)
    returns = _to_device_f32(buffer.returns_trajs)
    values = _to_device_f32(buffer.value_trajs)
    advantages = _to_device_f32(buffer.advantages_trajs)
    logprobs = _to_device_f32(buffer.logprobs_trajs)
    return obs, chains, returns, values, advantages, logprobs


def use_float32_dataset(agent) -> None:
    """Make the agent's buffer build its dataset with float32_dataset.

    Upstream creates agent.buffer inside agent.init_buffer(), called at the start of
    agent.run(), so init_buffer is wrapped to patch make_dataset on the new buffer instance.
    Upstream classes stay unmodified, like the other launcher deviations (module docstring,
    docs/setup.md §2.2).
    """
    orig_init_buffer = agent.init_buffer

    def _wrapped_init_buffer(*args, **kwargs):
        result = orig_init_buffer(*args, **kwargs)
        buf = agent.buffer
        buf.make_dataset = lambda: float32_dataset(buf)
        return result

    agent.init_buffer = _wrapped_init_buffer


def instrument(agent, record: RunRecord, iterations: list[dict]) -> None:
    """Time each upstream iteration; one entry per iteration in `iterations`.

    Only instance attributes are replaced; the upstream classes stay unmodified.
    """
    counter = {"env_step_s": 0.0, "advantage_s": 0.0, "update_s": 0.0}
    state = {"start": time.perf_counter(), "steps": 0}
    _wrap(agent.venv, "step", counter, "env_step_s")
    _wrap(agent, "agent_update", counter, "update_s")

    init_buffer = agent.init_buffer

    def init_buffer_then_wrap():
        init_buffer()
        _wrap(agent.buffer, "update", counter, "advantage_s")
        state["start"] = time.perf_counter()  # the loop starts here

    agent.init_buffer = init_buffer_then_wrap
    save_model = agent.save_model

    def save_model_then_close_iteration():
        save_model()  # called once at the end of every upstream iteration
        now = time.perf_counter()
        wall = now - state["start"]
        steps = int(agent.cnt_train_step) - state["steps"]
        update = counter["advantage_s"] + counter["update_s"]
        entry = {
            "iteration": int(agent.itr),
            "actor_updated": int(agent.itr) >= int(agent.n_critic_warmup_itr),
            "env_steps": steps,
            "wall_s": round(wall, 3),
            "env_step_s": round(counter["env_step_s"], 3),
            "rollout_s": round(wall - update, 3),  # environment, policy sampling, buffer
            "update_s": round(update, 3),  # advantages plus PPO epochs
            "env_steps_per_s": round(steps / wall, 1) if wall > 0 else None,
        }
        iterations.append(entry)
        record.progress({"iterations_completed": len(iterations), "last": entry})
        print(
            f"iteration {entry['iteration']}: {steps} env steps in {wall:.1f} s "
            f"(rollout {entry['rollout_s']:.1f} s, of which environment "
            f"{entry['env_step_s']:.1f} s; update {entry['update_s']:.1f} s)",
            flush=True,
        )
        state["start"], state["steps"] = time.perf_counter(), int(agent.cnt_train_step)
        for key in counter:
            counter[key] = 0.0

    agent.save_model = save_model_then_close_iteration


def summarize(iterations: list[dict], cfg: DictConfig) -> dict:
    """Steady-state figures: iteration 0 is warm-up; update cost from actor iterations."""
    steady = [it for it in iterations if it["iteration"] >= 1]
    actor = [it for it in iterations if it["actor_updated"]]
    out: dict[str, Any] = {"warm_up_iteration": iterations[0] if iterations else None}
    if steady:
        steps = sum(it["env_steps"] for it in steady)
        out["steady_rollout_env_steps_per_s"] = round(
            steps / sum(it["rollout_s"] for it in steady), 1
        )
        out["steady_env_only_steps_per_s"] = round(
            steps / sum(it["env_step_s"] for it in steady), 1
        )
    if actor:
        wall = sum(it["wall_s"] for it in actor)
        steps = sum(it["env_steps"] for it in actor)
        out["actor_iteration_wall_s"] = round(wall / len(actor), 2)
        out["actor_iteration_update_s"] = round(sum(it["update_s"] for it in actor) / len(actor), 2)
        out["hours_per_million_env_steps"] = round(wall / steps * 1e6 / 3600, 3)
        out["measured_from"] = f"{len(actor)} iteration(s) with actor updates"
    return out


_SHARED_BUFFERS: list = []


def keep_shared_buffers_alive() -> None:
    """Hold a reference to every shared-memory buffer upstream's vector env creates.

    Upstream's AsyncVectorEnv keeps only NumPy views of its shared observation buffer, not
    the buffer object with its lock. Where subprocesses start by "spawn" (macOS), the lock
    can be collected before a child unpickles it, and the child fails with
    FileNotFoundError in SemLock._rebuild. With "fork" (Linux) this cannot happen. Keeping
    a reference fixes it without modifying the upstream code (docs/setup.md §2.2).
    """
    from env.gym_utils import async_vector_env

    create = async_vector_env.create_shared_memory
    if getattr(create, "keeps_buffers_alive", False):
        return

    def create_and_keep(*args, **kwargs):
        buffer = create(*args, **kwargs)
        _SHARED_BUFFERS.append(buffer)
        return buffer

    create_and_keep.keeps_buffers_alive = True  # type: ignore[attr-defined]
    async_vector_env.create_shared_memory = create_and_keep


def run(
    cfg: DictConfig,
    out_dir: Path,
    base: dict,
    max_minutes: float | None = None,
    pilot: bool = False,
) -> dict:
    import hydra.utils

    # Before anything records the device, so the manifest names the one used, never "auto".
    cfg.device = resolve_device(str(cfg.device))
    seeds = [int(cfg.seed) + i for i in range(int(cfg.env.n_envs))]
    if not all(s in seed_ranges.TRAINING for s in seeds):
        raise ValueError(f"initial env seeds {seeds[0]}-{seeds[-1]} leave 300000-399999")
    config = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(config, dict)
    settings = {
        "config": config,
        "pilot": pilot,
        "note": PILOT_NOTE if pilot else None,
        "base_policy": base,
        "initial_env_seeds": [seeds[0], seeds[-1]],  # later resets continue each stream
        "network_logging": None if cfg.wandb is None else "wandb (check!)",
        "max_minutes": max_minutes,
        "env_steps_per_iteration": int(cfg.train.n_steps)
        * int(cfg.env.n_envs)
        * int(cfg.act_steps),
    }
    iterations: list[dict] = []
    inputs = {"base_policy": cfg.base_policy_path, "normalization": cfg.normalization_path}
    with RunRecord(
        out_dir,
        kind="finetuning",
        config=settings,
        device=cfg.device,
        seed=int(cfg.seed),
        inputs=inputs,
    ) as record:

        def stop(signum, frame):
            raise TimeLimitReached(f"time limit of {max_minutes} minutes reached")

        if max_minutes is not None:
            signal.signal(signal.SIGALRM, stop)
            signal.alarm(max(1, int(max_minutes * 60)))
        agent = None
        finished = False
        try:
            keep_shared_buffers_alive()
            agent = hydra.utils.get_class(cfg._target_)(cfg)
            use_float32_dataset(agent)
            instrument(agent, record, iterations)
            agent.run()
            finished = True
        finally:
            signal.alarm(0)
            if agent is not None:
                # After an interruption a subprocess may still owe a reply; waiting for it
                # can hang, so the environment processes are terminated instead.
                agent.venv.close(timeout=CLOSE_TIMEOUT_S, terminate=not finished)
        result = {
            "iterations": iterations,
            "env_steps": sum(it["env_steps"] for it in iterations),
            **summarize(iterations, cfg),
            "checkpoint_dir": str(Path(cfg.logdir) / "checkpoint"),
        }
        record.finish(result)
        print(f"\nRun record: {out_dir} (manifest.json, console.log, summary.json)")
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("overrides", nargs="*", help="config key=value overrides")
    parser.add_argument("--pilot", action="store_true", help="bounded pilot (0.7)")
    parser.add_argument("--max-minutes", type=float, default=None, help="hard time limit")
    parser.add_argument("--run", type=Path, default=None, help="default: the selected policy")
    parser.add_argument("--normalization-sha256", default=None, help="for runs before 0.3b")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    out = args.out or DEFAULT_OUT / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir, norm, ckpt, chosen_by = chosen_policy(args.run, args.normalization_sha256)
    checkpoint = Path(run_dir) / "checkpoint" / "last.pt"
    overrides = [
        *(PILOT_OVERRIDES if args.pilot else []),
        *args.overrides,
        f"base_policy_path={checkpoint.resolve()}",
        f"logdir={(out / 'upstream').resolve()}",
    ]
    cfg = load_config(CONFIG, overrides)
    checkpoint_sha = sha256(checkpoint)
    # Checked before any run folder is created.
    actual, expected, source = check_provenance(
        Path(cfg.normalization_path), checkpoint_sha, Path(run_dir), norm, ckpt, False
    )
    base = {
        "pretraining_run": str(run_dir),
        "chosen_by": chosen_by,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_sha,
        "weights": "ema",  # upstream PPOFlow loads the EMA weights of the base policy
        "normalization_sha256": actual,
        "normalization_expected_sha256": expected,
        "normalization_provenance": source,
    }
    print(f"Fine-tuning from {checkpoint} ({chosen_by})", flush=True)
    run(cfg, out, base, args.max_minutes, args.pilot)


if __name__ == "__main__":
    main()
