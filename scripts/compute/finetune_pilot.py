"""Fine-tuning compute pilot (milestone 0.7): measure cost, project M1.

Runs the bounded pilot (afterslip.upstream.finetune --pilot: 4 iterations, 2 of them with
actor updates) from the selected policy in a few configurations, each as its own run with
its own record and time limit, then writes one table:

    outputs/finetune-pilot/<date_time>/<configuration>/   one run record each
    outputs/finetune-pilot/<date_time>/pilot-summary.json the table and the projection

Two limits per configuration: the run's own (--max-minutes, inside the run, which records
its progress) and an outer deadline 3 minutes later over startup, run and cleanup, which
terminates the whole process tree and leaves a failed record if the run could not. A
configuration that fails or hits a limit is kept and reported; the others still run.

The projection is labelled: it comes from a short pilot on this machine, uses
upstream's Can budget only as a reference (the M1 budget is decision 1.10), and CUDA and
Linux training speed are not measured.

    python scripts/compute/finetune_pilot.py [--max-minutes 15]    (make finetune-pilot)
    python scripts/compute/finetune_pilot.py train.n_steps=10       (quick check, not 0.7)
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


def configurations() -> list[tuple[str, list[str]]]:
    # MPS is not included: upstream's PPO buffer builds float64 tensors on the training
    # device, which MPS does not support, so the first update fails (tested 2026-12-02;
    # docs/setup.md §2.2). Fine-tuning on Apple Silicon runs on CPU.
    return [
        ("cpu-1env", ["device=cpu", "env.n_envs=1"]),
        ("cpu-10env", ["device=cpu", "env.n_envs=10"]),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max-minutes", type=float, default=15, help="per configuration")
    parser.add_argument("overrides", nargs="*", help="extra key=value, e.g. for a quick check")
    args = parser.parse_args()

    top = OUT / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    top.mkdir(parents=True, exist_ok=False)  # never reuse an existing pilot folder
    rows = []
    for name, overrides in configurations():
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
        rows.append(
            {
                "configuration": name,
                "overrides": overrides,
                "exit_code": code,
                "ended": ended,
                "run_status": summary.get("status", "no record"),
                "status": status,
                "error": error,
                "env_steps": result.get("env_steps"),
                "steady_rollout_env_steps_per_s": result.get("steady_rollout_env_steps_per_s"),
                "steady_env_only_steps_per_s": result.get("steady_env_only_steps_per_s"),
                "actor_iteration_wall_s": result.get("actor_iteration_wall_s"),
                "actor_iteration_update_s": result.get("actor_iteration_update_s"),
                "hours_per_million_env_steps": result.get("hours_per_million_env_steps"),
                "warm_up_iteration_wall_s": (result.get("warm_up_iteration") or {}).get("wall_s"),
            }
        )

    measured = [r for r in rows if r["status"] == "complete" and r["hours_per_million_env_steps"]]
    best = min(measured, key=lambda r: r["hours_per_million_env_steps"], default=None)
    projection = None
    if best is not None:
        per_seed = best["hours_per_million_env_steps"] * UPSTREAM_CAN_ENV_STEPS / 1e6
        projection = {
            "configuration": best["configuration"],
            "hours_per_million_env_steps": best["hours_per_million_env_steps"],
            "reference_env_steps_per_seed": UPSTREAM_CAN_ENV_STEPS,
            "hours_per_seed": round(per_seed, 1),
            **{f"hours_for_{n}_seeds": round(per_seed * n, 1) for n in SEEDS_PLANNED},
            "labels": [
                "projected from a short pilot (2 iterations with actor updates) on this machine",
                "reference budget: upstream's Can ReFlow PPO config (151 x 50 x 300 x 4 env "
                "steps), not the M1 budget, which is decision 1.10",
                "not measured: CUDA, Linux training speed, MPS (upstream limitation), more than "
                "10 environments, periodic evaluation during training",
                "linear in environment steps: assumes steady-state cost per iteration",
            ],
        }
    report = {
        "folder": str(top),
        "extra_overrides": args.overrides,
        "rows": rows,
        "projection": projection,
    }
    (top / "pilot-summary.json").write_text(json.dumps(report, indent=2) + "\n")

    print("\nconfiguration   status     rollout steps/s  update s/itr  h per 1M steps")
    for r in rows:
        print(
            f"{r['configuration']:<15} {r['status']:<10} "
            f"{r['steady_rollout_env_steps_per_s'] or '-':>15}  "
            f"{r['actor_iteration_update_s'] or '-':>12}  "
            f"{r['hours_per_million_env_steps'] or '-':>14}"
        )
    if projection:
        print(
            f"\nProjection ({projection['configuration']}): {projection['hours_per_seed']} h per "
            f"seed at upstream's Can budget; {projection['hours_for_5_seeds']} h for 5 seeds, "
            f"{projection['hours_for_8_seeds']} h for 8 (labels in pilot-summary.json)"
        )
    print(f"\nPilot record: {top}")
    if any(r["status"] != "complete" for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
