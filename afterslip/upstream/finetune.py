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
- a fixed Can schedule offset, a separate preview and per-update learning rates (M2.A)
- per-iteration timings: wall time, time inside the vectorized environment step, and the
  PPO update (advantage computation plus gradient epochs), plus environment steps;
- device selection: `device` is resolved first (afterslip.device), so the record names the
  device used, never "auto";
- the PPO dataset is converted to float32 before it moves to the device (float32_dataset),
  which Apple MPS requires;
- checkpoints at fixed environment-step intervals in <run>/checkpoints/ (afterslip.checkpoints,
  milestone 1.3), replacing upstream's own saving;
- a hard time limit (--max-minutes): the run stops, is recorded as failed with its progress,
  and the environment subprocesses are closed.

Units: upstream's `train.n_steps` counts action chunks per environment; every chunk executes
`act_steps` environment steps, so one iteration is n_steps x n_envs x act_steps environment
steps (upstream's own `cnt_train_step` counts the same).

--pilot bounds the run for the compute estimate (0.7): 4 iterations (2 critic warm-up, 2 with
actor updates), no in-training evaluation, a checkpoint only at the end, labelled as a pilot.
A pilot says nothing about whether fine-tuning helps.

    python -m afterslip.upstream.finetune --pilot [--max-minutes 20] [env.n_envs=8 device=cpu]

A stopped run continues in a new folder with --resume <run folder or checkpoint file>, given
the same overrides; settings that would change training are refused (checkpoints.py).
"""

from __future__ import annotations

import argparse
import signal
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf

from afterslip import checkpoints
from afterslip import seeds as seed_ranges
from afterslip.device import resolve_device
from afterslip.evaluation.nominal import check_provenance, chosen_policy, sha256
from afterslip.runs import RunRecord
from afterslip.upstream import REPO_ROOT
from afterslip.upstream.pretrain import REPO_CONFIGS, load_config

CONFIG = REPO_CONFIGS / "finetune" / "can_ppo_reflow_mlp_state.yaml"
DEFAULT_OUT = REPO_ROOT / "outputs" / "finetune-pilot"
CLOSE_TIMEOUT_S = 60  # a normal close waits at most this long for the env processes
PILOT_OVERRIDES = ["train.n_train_itr=4"]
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


def install_checkpoints(
    agent, folder: Path, interval: int, device: str, compatibility: dict
) -> list[Path]:
    """Replace upstream's save_model with ours; return the list of files written (grows).

    Upstream calls agent.save_model() once at the end of every iteration, after the update
    and before itr += 1 (train_ppo_flow_agent.py:199). Its own version writes last.pt every
    iteration and state_{itr}.pt into <logdir>/checkpoint/; ours never calls it, so that
    folder stays empty and <run>/checkpoints/ is the only place checkpoints are written.

    After each iteration:
      - on an interval boundary (checkpoints.is_boundary on agent.cnt_train_step):
        write checkpoints.checkpoint_name(steps);
      - else, after the last planned iteration (agent.itr == agent.n_train_itr - 1):
        write checkpoints.checkpoint_name(steps, final=True).
    Use checkpoints.checkpoint_data and checkpoints.write_checkpoint.

    Must run before instrument(), which wraps whatever save_model is installed then.
    """
    written: list[Path] = []

    def save_model() -> None:
        steps = int(agent.cnt_train_step)
        if checkpoints.is_boundary(steps, interval):
            final = False
        elif int(agent.itr) == int(agent.n_train_itr) - 1:
            final = True  # the run ends between two boundaries
        else:
            return
        path = folder / checkpoints.checkpoint_name(steps, final=final)
        data = checkpoints.checkpoint_data(agent, device, compatibility, final=final)
        checkpoints.write_checkpoint(data, path)
        written.append(path)
        print(f"checkpoint: {path.name}", flush=True)

    agent.save_model = save_model
    return written


def install_resume(agent, data: dict, device: str) -> None:
    """Make the agent continue from a checkpoint instead of starting at iteration 0.

    Upstream's run() calls init_buffer(), then prepare_run() (which sets cnt_train_step to
    0), then starts the loop at agent.itr. Wrapping prepare_run so that it ends with
    checkpoints.restore_training_state(agent, data, device) puts the restored state in
    place just before the first iteration.

    Upstream's own resume (resume_path, resume_training) is not used: it repeats the saved
    iteration, does not restore the schedulers, adds n_train_itr to the planned total and
    forces an evaluation iteration first (docs/design.md, section 8.1). So
    agent.resume must be False; raise RuntimeError otherwise.
    """
    if agent.resume:
        raise RuntimeError(
            "upstream's own resume (resume_path) is set; resume with run(..., resume=...) only"
        )
    prepare_run = agent.prepare_run

    def prepare_run_then_restore() -> None:
        prepare_run()  # upstream: cnt_train_step = 0, among other set-up
        checkpoints.restore_training_state(agent, data, device)

    agent.prepare_run = prepare_run_then_restore


def instrument(agent, record: RunRecord, iterations: list[dict]) -> None:
    """Time each upstream iteration; one entry per iteration in `iterations`.

    Only instance attributes are replaced; the upstream classes stay unmodified. Must run
    after install_resume, so that a resumed run counts its steps from the restored counter.
    """
    counter = {"env_step_s": 0.0, "advantage_s": 0.0, "update_s": 0.0}
    state = {"start": time.perf_counter(), "steps": 0}
    _wrap(agent.venv, "step", counter, "env_step_s")
    _wrap(agent, "agent_update", counter, "update_s")
    # By save_model the schedulers have advanced to the next update.
    timed_update = agent.agent_update
    rates: dict[str, float | None] = {}

    def update_with_rates(*args, **kwargs):
        active = agent.itr >= agent.n_critic_warmup_itr
        rates["actor_lr"] = agent.actor_optimizer.param_groups[0]["lr"] if active else None
        rates["critic_lr"] = agent.critic_optimizer.param_groups[0]["lr"]
        return timed_update(*args, **kwargs)

    agent.agent_update = update_with_rates

    init_buffer = agent.init_buffer

    def init_buffer_then_wrap():
        init_buffer()
        _wrap(agent.buffer, "update", counter, "advantage_s")

    agent.init_buffer = init_buffer_then_wrap
    prepare_run = agent.prepare_run

    def prepare_run_then_start():
        prepare_run()  # zeroes the counters, or restores them when resuming (install_resume)
        write_schedule_outputs(agent)
        state["start"] = time.perf_counter()  # the loop starts here
        state["steps"] = int(agent.cnt_train_step)

    agent.prepare_run = prepare_run_then_start
    save_model = agent.save_model

    def save_model_then_close_iteration():
        save_model()  # called once at the end of every upstream iteration
        now = time.perf_counter()
        wall = now - state["start"]
        steps = int(agent.cnt_train_step) - state["steps"]
        update = counter["advantage_s"] + counter["update_s"]
        entry = {
            **rates,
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
    """Steady-state figures: the first iteration is warm-up; update cost from actor iterations.

    The first iteration of a run (iterations[0]) is slower: imports, first environment steps,
    first allocations. For a resumed run that is not iteration 0.
    """
    steady = iterations[1:]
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


def preview_rates(agent: Any, first: int, stop: int) -> list[tuple[float | None, float]]:
    """Return (actor, critic) rates before each update in [first, stop).

    The live schedulers already represent the start of iteration first.
    During critic-only warmup, use None for the actor rate.
    """
    actor = deepcopy(agent.actor_lr_scheduler)
    critic = deepcopy(agent.critic_lr_scheduler)
    rows: list[tuple[float | None, float]] = []

    for i in range(first, stop):
        active = i >= agent.n_critic_warmup_itr
        actor_lr = actor.optimizer.param_groups[0]["lr"] if active else None
        critic_lr = critic.optimizer.param_groups[0]["lr"]
        rows.append((actor_lr, critic_lr))

        critic.step()
        if active:
            actor.step()

    return rows


def write_schedule_outputs(agent: Any, *, plot: bool = True) -> None:
    """Record the architecture and optionally plot the remaining schedule.

    The agent is ready for iteration agent.itr, including any restored state.
    Save test_lr_schedulers.png in agent.logdir when plotting is enabled.
    """
    agent.print_architecture()
    if not plot:
        return

    import matplotlib.pyplot as plt

    first, stop = agent.itr, agent.n_train_itr
    rows = preview_rates(agent, first, stop)
    steps = range(first, stop)
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8, 5))
    try:
        for column, name in enumerate(("Actor", "Critic")):
            rates = [row[column] for row in rows]
            axes[column].plot(steps, rates, marker=".", markersize=4)
            axes[column].set_ylabel(f"{name} learning rate")
        axes[1].set_xlabel("Iteration")
        fig.tight_layout()
        fig.savefig(Path(agent.logdir) / "test_lr_schedulers.png")
    finally:
        plt.close(fig)


def build_agent(agent_class: type, cfg: DictConfig) -> Any:
    """Construct a Can agent with a budget-independent learning-rate schedule.

    Upstream calls visualize_lr from its constructor. Override that hook locally
    to set the initial rates. The preview runs separately after prepare_run,
    when a resume has restored both optimizer and scheduler states.
    """

    class CanAgent(agent_class):  # type: ignore[valid-type, misc]
        def visualize_lr(self, cfg: DictConfig) -> None:
            start = cfg.train.lr_start_step
            self.actor_lr_scheduler.step(start)
            self.critic_lr_scheduler.step(start)

    return CanAgent(cfg)


def run(
    cfg: DictConfig,
    out_dir: Path,
    base: dict,
    max_minutes: float | None = None,
    pilot: bool = False,
    resume: Path | None = None,
) -> dict:
    import hydra.utils

    # Before anything records the device, so the manifest names the one used, never "auto".
    cfg.device = resolve_device(str(cfg.device))
    # Checked before the run folder exists: a bad interval or an evaluating config writes nothing.
    per_iteration = checkpoints.env_steps_per_iteration(
        int(cfg.train.n_steps), int(cfg.env.n_envs), int(cfg.act_steps)
    )
    interval = checkpoints.check_interval(int(cfg.train.checkpoint_every_env_steps), per_iteration)
    checkpoints.check_training_only(cfg)
    compatibility = checkpoints.compatibility(cfg)
    resume_data = None
    if resume is not None:
        resume_data = checkpoints.load_checkpoint(resume, cfg.device)
        checkpoints.check_compatible(resume_data["compatibility"], compatibility)
        if resume_data["completed_iterations"] >= int(cfg.train.n_train_itr):
            raise ValueError(f"{resume} already completed all {cfg.train.n_train_itr} iterations")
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
        "env_steps_per_iteration": per_iteration,
        "checkpoint_every_env_steps": interval,
        "resume": None,
    }
    iterations: list[dict] = []
    inputs = {"base_policy": cfg.base_policy_path, "normalization": cfg.normalization_path}
    if resume is not None and resume_data is not None:
        inputs["resume_checkpoint"] = str(resume)
        settings["resume"] = checkpoints.resume_record(resume, resume_data)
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
        written: list[Path] = []
        finished = False
        try:
            keep_shared_buffers_alive()
            agent = build_agent(hydra.utils.get_class(cfg._target_), cfg)
            use_float32_dataset(agent)
            written = install_checkpoints(
                agent, out_dir / "checkpoints", interval, cfg.device, compatibility
            )
            if resume_data is not None:
                install_resume(agent, resume_data, cfg.device)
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
            "checkpoints": [p.name for p in written],
        }
        record.finish(result)
        print(f"\nRun record: {out_dir} (manifest.json, console.log, summary.json)")
    return result


def prepare(
    out: Path,
    overrides: list[str],
    run: Path | None = None,
    normalization_sha256: str | None = None,
) -> tuple[DictConfig, dict]:
    """The config of a fine-tuning run into `out`, and its base-policy record.

    The base policy is `run`'s checkpoint, or the selected policy (make select-policy); its
    checkpoint and normalization hashes are checked here, before any run folder exists.
    """
    run_dir, norm, ckpt, chosen_by = chosen_policy(run, normalization_sha256)
    checkpoint = Path(run_dir) / "checkpoint" / "last.pt"
    cfg = load_config(
        CONFIG,
        [
            *overrides,
            f"base_policy_path={checkpoint.resolve()}",
            f"logdir={(Path(out) / 'upstream').resolve()}",
        ],
    )
    checkpoint_sha = sha256(checkpoint)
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
    return cfg, base


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("overrides", nargs="*", help="config key=value overrides")
    parser.add_argument("--pilot", action="store_true", help="bounded pilot (0.7)")
    parser.add_argument("--max-minutes", type=float, default=None, help="hard time limit")
    parser.add_argument("--run", type=Path, default=None, help="default: the selected policy")
    parser.add_argument("--normalization-sha256", default=None, help="for runs before 0.3b")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="checkpoint file, or a run folder (its latest checkpoint); repeat the overrides",
    )
    args = parser.parse_args(argv)
    resume = args.resume
    if resume is not None and resume.is_dir():
        resume = checkpoints.latest_checkpoint(resume / "checkpoints")

    out = args.out or DEFAULT_OUT / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    overrides = [*(PILOT_OVERRIDES if args.pilot else []), *args.overrides]
    cfg, base = prepare(out, overrides, args.run, args.normalization_sha256)
    print(f"Fine-tuning from {base['checkpoint']} ({base['chosen_by']})", flush=True)
    if resume is not None:
        print(f"Resuming from {resume}", flush=True)
    run(cfg, out, base, args.max_minutes, args.pilot, resume)


if __name__ == "__main__":
    main()
