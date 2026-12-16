"""Fine-tuning compute pilot (milestones 0.7, 1.5b): cost and scaling by worker count.

Runs the bounded pilot (afterslip.upstream.finetune --pilot: 4 iterations, 2 of them with
actor updates) from the selected policy with 1, 5 and 10 parallel environments (workers),
each as its own run with its own record and time limit, then writes one table. Every
configuration collects the same number of action chunks per iteration (CHUNKS), so the
rollouts do equal work and the PPO updates nominally equal work (the KL early stop can end
an update sooner), and only the worker count differs:

    outputs/finetune-pilot/<date_time>/<configuration>/   one run record each
    outputs/finetune-pilot/<date_time>/pilot-summary.json the table and the projection

Two limits per configuration: the run's own (--max-minutes, inside the run, which records
its progress) and an outer deadline 3 minutes later over startup, run and cleanup, which
terminates the whole process tree and leaves a failed record if the run could not. A
configuration that fails or hits a limit is kept and reported; the others still run.

Rollout scaling (speedup and efficiency against 1 worker) and training wall time are
reported separately: only the rollout runs in the workers, the PPO update does not.

The projection is labelled: it comes from a short pilot on this machine, uses
upstream's Can budget only as a reference (the M1 budget is decision 1.10), and CUDA and
Linux training speed are not measured. Leave the machine otherwise idle while it runs.

    python scripts/compute/finetune_pilot.py [--max-minutes 45]    (make finetune-pilot)
    python scripts/compute/finetune_pilot.py --chunks 100           (quick check, no result)
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT = REPO_ROOT / "outputs" / "finetune-pilot"

# Upstream's Can ReFlow PPO budget (cfg/robomimic/finetune/can/ft_ppo_reflow_mlp_img.yaml):
# n_train_itr x n_envs x n_steps (chunks) x act_steps.
UPSTREAM_CAN_ENV_STEPS = 151 * 50 * 300 * 4
SEEDS_PLANNED = (5, 8)  # M1: 5 seeds launched, up to 8 launches
CHUNKS = 15_000  # action chunks per iteration, as in the fine-tuning config (1.9)
E1_WORKERS = 10  # env.n_envs of the fine-tuning config, the setting E1 runs with
WORKERS = (1, 5, E1_WORKERS)  # each must divide logprob_batch_size (500)

GRACE_MINUTES = 3  # outer deadline = the run's own limit + this, for startup and cleanup
KILL_WAIT_S = 10


def _signal_group(pgid: int, sig: int) -> None:
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:  # the group is already gone
        pass


def run_bounded(command: list[str], deadline_s: float, folder: Path) -> tuple[int | None, str]:
    """Run command with a hard outer deadline over startup, run and cleanup.

    The command runs in its own process group (session); at the deadline the whole group,
    environment subprocesses included, gets SIGTERM, then SIGKILL after KILL_WAIT_S. Returns
    (exit code or None, how it ended). If the run left no summary, a failed record is written
    next to its other files (never over an existing file).
    """
    process = subprocess.Popen(command, cwd=REPO_ROOT, start_new_session=True)
    try:
        return process.wait(timeout=deadline_s), "exited"
    except subprocess.TimeoutExpired:
        # SIGTERM the whole group, give it KILL_WAIT_S, then SIGKILL the group regardless:
        # the parent may exit while a child that ignores SIGTERM is still running.
        _signal_group(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=KILL_WAIT_S)
        except subprocess.TimeoutExpired:
            pass
        _signal_group(process.pid, signal.SIGKILL)
        process.wait()
        how = f"killed at the outer deadline ({deadline_s:.0f} s), process group terminated"
        if not (folder / "summary.json").exists():
            folder.mkdir(parents=True, exist_ok=True)
            with open(folder / "outer-deadline.json", "x") as f:
                json.dump({"status": "failed", "error": how, "time": time.time()}, f, indent=2)
        return None, how


def classify(code: int | None, ended: str, summary: dict) -> tuple[str, str | None]:
    """A configuration counts only if its process ended by itself with exit code 0 and its
    own record says complete. A timeout or nonzero exit fails it even when the run had
    already written "complete"; that record is kept as it is, and the row says why."""
    if code is None:
        return "failed", ended
    if code != 0:
        return "failed", summary.get("error") or f"exit code {code}"
    if summary.get("status") != "complete":
        return "failed", summary.get("error") or "no complete run record"
    return "complete", None


def configurations(chunks: int = CHUNKS) -> list[tuple[str, int, list[str]]]:
    """(name, workers, overrides) per configuration, each collecting `chunks` per iteration.

    CPU only: fine-tuning on MPS was about 1.5x slower (docs/setup.md, section 6.6).
    """
    out = []
    for n in WORKERS:
        if chunks % n:
            raise ValueError(f"{chunks} chunks cannot be split evenly over {n} workers")
        overrides = ["device=cpu", f"env.n_envs={n}", f"train.n_steps={chunks // n}"]
        out.append((f"cpu-{n}env", n, overrides))
    return out


def add_scaling(rows: list[dict]) -> None:
    """Set row["rollout_speedup"] and row["rollout_efficiency"] on every row, in place.

    rate       = row["steady_rollout_env_steps_per_s"], environment steps per second
    speedup    = rate / rate of the 1-worker row              (1.0 for that row itself)
    efficiency = speedup / row["workers"]                     (1.0 = perfect scaling)

    Speedup is rounded to 2 decimals, efficiency to 3 (from the unrounded speedup). Both are
    None for a row that is not "complete" or has no rate, and for every row when the 1-worker
    row is missing, not complete or has no rate: without a baseline there is no ratio.
    """

    def rate(row: dict) -> float | None:
        return row["steady_rollout_env_steps_per_s"] if row["status"] == "complete" else None

    baseline = next((rate(r) for r in rows if r["workers"] == 1), None)
    for row in rows:
        row["rollout_speedup"] = row["rollout_efficiency"] = None
        own = rate(row)
        if baseline and own:
            speedup = own / baseline
            row["rollout_speedup"] = round(speedup, 2)
            row["rollout_efficiency"] = round(speedup / row["workers"], 3)


def project(row: dict, env_steps_per_seed: int) -> dict:
    """The time of full runs at this row's measured cost, linear in environment steps.

    row["actor_iterations_wall_s"] holds the wall seconds of each iteration with actor updates
    and row["env_steps_per_iteration"] the environment steps of one iteration. Returns:
        iterations_per_seed   env_steps_per_seed / env_steps_per_iteration
        hours_per_seed        iterations_per_seed x the mean wall time, in hours
        hours_per_seed_range  [the same from the fastest, from the slowest iteration]
        hours_for_N_seeds     hours_per_seed x N, for each N in SEEDS_PLANNED
    Hours are rounded to 1 decimal, each from unrounded values.
    """
    walls = row["actor_iterations_wall_s"]
    iterations = env_steps_per_seed / row["env_steps_per_iteration"]
    hours = iterations * sum(walls) / len(walls) / 3600
    return {
        "iterations_per_seed": iterations,
        "hours_per_seed": round(hours, 1),
        "hours_per_seed_range": [round(iterations * w / 3600, 1) for w in (min(walls), max(walls))],
        **{f"hours_for_{n}_seeds": round(hours * n, 1) for n in SEEDS_PLANNED},
    }


def e1_row(rows: list[dict]) -> dict | None:
    """The complete, measured row with E1's worker count, or None: E1's time is projected from
    its own setting only, never from another configuration that happens to be faster."""
    for row in rows:
        if row["workers"] == E1_WORKERS and row["status"] == "complete":
            return row if row["actor_iterations_wall_s"] else None
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max-minutes", type=float, default=45, help="per configuration")
    parser.add_argument("--chunks", type=int, default=CHUNKS, help="per iteration, all workers")
    parser.add_argument("overrides", nargs="*", help="extra key=value, e.g. for a quick check")
    args = parser.parse_args()

    top = OUT / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    top.mkdir(parents=True, exist_ok=False)  # never reuse an existing pilot folder
    rows = []
    for name, workers, overrides in configurations(args.chunks):
        load = os.getloadavg()[0]  # before the run: other work on the machine
        print(f"\n=== {name}: {' '.join(overrides)}", flush=True)
        command = [
            sys.executable,
            "-m",
            "afterslip.upstream.finetune",
            "--pilot",
            "--max-minutes",
            str(args.max_minutes),
            "--out",
            str(top / name),
            *overrides,
            *args.overrides,
        ]
        deadline = (args.max_minutes + GRACE_MINUTES) * 60
        code, ended = run_bounded(command, deadline, top / name)
        summary_path = top / name / "summary.json"
        summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
        result = summary.get("result") or {}
        status, error = classify(code, ended, summary)
        actor = [it for it in result.get("iterations") or [] if it["actor_updated"]]
        rows.append(
            {
                "configuration": name,
                "workers": workers,
                "load_average_before": round(load, 2),
                "overrides": overrides,
                "exit_code": code,
                "ended": ended,
                "run_status": summary.get("status", "no record"),
                "status": status,
                "error": error,
                "env_steps": result.get("env_steps"),
                "env_steps_per_iteration": actor[0]["env_steps"] if actor else None,
                "actor_iterations_wall_s": [it["wall_s"] for it in actor],
                "steady_rollout_env_steps_per_s": result.get("steady_rollout_env_steps_per_s"),
                "steady_env_only_steps_per_s": result.get("steady_env_only_steps_per_s"),
                "actor_iteration_wall_s": result.get("actor_iteration_wall_s"),
                "actor_iteration_update_s": result.get("actor_iteration_update_s"),
                "hours_per_million_env_steps": result.get("hours_per_million_env_steps"),
                "warm_up_iteration_wall_s": (result.get("warm_up_iteration") or {}).get("wall_s"),
            }
        )

    add_scaling(rows)
    e1 = e1_row(rows)
    projection = None
    quick_check = args.chunks != CHUNKS or bool(args.overrides)
    if e1 is not None and not quick_check:
        projection = {
            "configuration": e1["configuration"],
            "hours_per_million_env_steps": e1["hours_per_million_env_steps"],
            "reference_env_steps_per_seed": UPSTREAM_CAN_ENV_STEPS,
            **project(e1, UPSTREAM_CAN_ENV_STEPS),
            "labels": [
                "projected from a short pilot (2 iterations with actor updates) on this machine",
                "reference budget: upstream's Can ReFlow PPO config (151 x 50 x 300 x 4 env "
                "steps), not the M1 budget, which is decision 1.10",
                "not included: learning-curve evaluation after training, failed or repeated "
                "launches; not measured: CUDA, Linux training speed, more than 10 workers",
                "linear in environment steps: assumes steady-state cost per iteration",
            ],
        }
    report = {
        "folder": str(top),
        "chunks_per_iteration": args.chunks,
        "quick_check": quick_check,
        "extra_overrides": args.overrides,
        "rows": rows,
        "projection": projection,
    }
    (top / "pilot-summary.json").write_text(json.dumps(report, indent=2) + "\n")

    columns = [
        ("configuration", "configuration"),
        ("status", "status"),
        ("rollout steps/s", "steady_rollout_env_steps_per_s"),
        ("speedup", "rollout_speedup"),
        ("efficiency", "rollout_efficiency"),
        ("update s/itr", "actor_iteration_update_s"),
        ("wall s/itr", "actor_iteration_wall_s"),
        ("h per 1M steps", "hours_per_million_env_steps"),
    ]
    print("\n" + "  ".join(f"{title:>14}" for title, _ in columns))
    for r in rows:
        cells = ["-" if r[key] is None else r[key] for _, key in columns]
        print("  ".join(f"{cell:>14}" for cell in cells))
    if quick_check:
        print("\nQuick check with changed settings: not a result, so nothing is projected.")
    if projection:
        low, high = projection["hours_per_seed_range"]
        print(
            f"\nProjection ({projection['configuration']}): {projection['hours_per_seed']} h per "
            f"seed at upstream's Can budget ({low} to {high} h from the single iterations); "
            f"{projection['hours_for_5_seeds']} h for 5 seeds, {projection['hours_for_8_seeds']} h "
            "for 8 (labels in pilot-summary.json)"
        )
    elif not quick_check:
        print(f"\nNo projection: the {E1_WORKERS}-worker configuration (E1's) is not complete.")
    print(f"\nPilot record: {top}")
    if any(r["status"] != "complete" for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
