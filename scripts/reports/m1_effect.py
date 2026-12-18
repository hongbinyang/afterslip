"""E1 effect for the M1 report (1.11): fine-tuned final policies paired with π₀.

Reads π₀'s nominal evaluation and the final 200-episode point of each E1 learning curve,
checks that every policy met the same episodes (reset seeds and policy seeds), and prints,
per training run, the successes, ΔS_nom against π₀, the π₀ failures fixed and the π₀
successes lost, then the mean ΔS_nom with a 95% interval:

    python scripts/reports/m1_effect.py \\
        --base outputs/eval/can-nominal/2026-11-22_16-21-43 \\
        --curves outputs/eval/can-curve/2026-12-16_16-46-47 outputs/eval/can-curve/...

The interval resamples, in each replicate, the completed runs with replacement and,
independently, the shared episode IDs with replacement, applies the same IDs to π₀ and to
every resampled run, and takes the difference of mean success rates (requirements §7.3
structure, one variant against the fixed π₀). It reproduces the M1 figure only; the
project's general bootstrap for comparisons between variants is item 2.9b.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPLICATES = 20_000
SEED = 0
RUNS = 5  # E1's completed runs


def read_episodes(path: Path) -> dict[int, dict]:
    """Episodes of one evaluation by reset seed; refuses a repeated seed or an episode error."""
    episodes: dict[int, dict] = {}
    for line in path.read_text().splitlines():
        episode = json.loads(line)
        if episode["seed"] in episodes:
            raise ValueError(f"{path}: seed {episode['seed']} appears twice")
        if episode.get("error"):
            raise ValueError(f"{path}: episode {episode['seed']} has an error")
        episodes[episode["seed"]] = episode
    return episodes


def final_point(curve: Path) -> tuple[str, dict[int, dict]]:
    """Run name and episodes of a complete curve's final point.

    The curve must be complete, and its last point must be complete, have the curve's
    final episode count, and have one episode record per episode, each from that point's
    checkpoint.
    """
    summary = json.loads((curve / "curve.json").read_text())
    if not summary.get("complete"):
        raise ValueError(f"{curve}: curve is not complete")
    rows = [json.loads(line) for line in (curve / "curve.jsonl").read_text().splitlines()]
    last = rows[-1]
    if last["status"] != "complete":
        raise ValueError(f"{curve}: final point is {last['status']}")
    if last["episodes"] != summary["final_episodes"]:
        raise ValueError(f"{curve}: last point is not the final point")
    episodes = read_episodes(Path(last["folder"]) / "episodes.jsonl")
    if len(episodes) != last["episodes"]:
        raise ValueError(f"{curve}: final point has {len(episodes)} of {last['episodes']} episodes")
    if any(e.get("policy_hash") != last["checkpoint_sha256"] for e in episodes.values()):
        raise ValueError(f"{curve}: final point's episodes come from another checkpoint")
    run = Path(last["checkpoint"]).parent.parent.name
    return run, episodes


def paired_matrix(
    base: dict[int, dict], runs: dict[str, dict[int, dict]]
) -> tuple[list[int], np.ndarray, np.ndarray]:
    """Success of π₀ (vector) and of each run (rows) on the shared episodes, in seed order.

    Every run must have exactly π₀'s reset seeds, each with π₀'s policy seed.
    """
    seeds = sorted(base)
    for name, episodes in runs.items():
        if sorted(episodes) != seeds:
            raise ValueError(f"{name}: episodes differ from the base policy's")
        for seed in seeds:
            if episodes[seed].get("policy_seed") != base[seed].get("policy_seed"):
                raise ValueError(f"{name}: policy seed differs on episode {seed}")
    base_success = np.array([bool(base[s]["success"]) for s in seeds], dtype=float)
    run_success = np.array(
        [[bool(runs[n][s]["success"]) for s in seeds] for n in sorted(runs)], dtype=float
    )
    return seeds, base_success, run_success


def interval(
    base_success: np.ndarray,
    run_success: np.ndarray,
    replicates: int = REPLICATES,
    seed: int = SEED,
) -> tuple[float, float]:
    """95% interval of the mean difference in success rate (runs and episodes resampled)."""
    rng = np.random.default_rng(seed)
    n_runs, n_episodes = run_success.shape
    differences = np.empty(replicates)
    for i in range(replicates):
        runs = rng.integers(0, n_runs, n_runs)
        ids = rng.integers(0, n_episodes, n_episodes)
        differences[i] = run_success[np.ix_(runs, ids)].mean() - base_success[ids].mean()
    low, high = np.percentile(differences, [2.5, 97.5])
    return float(low), float(high)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--base", type=Path, required=True, help="π₀'s evaluation folder")
    parser.add_argument(
        "--curves", type=Path, nargs="+", required=True, help="one curve folder per run"
    )
    parser.add_argument("--replicates", type=int, default=REPLICATES)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--runs", type=int, default=RUNS, help="completed runs expected")
    args = parser.parse_args()

    status = json.loads((args.base / "summary.json").read_text()).get("status")
    if status != "complete":
        raise ValueError(f"{args.base}: base evaluation is {status}")
    base = read_episodes(args.base / "episodes.jsonl")
    runs = {}
    for curve in args.curves:
        name, episodes = final_point(curve)
        if name in runs:
            raise ValueError(f"run {name} given twice")
        runs[name] = episodes
    if len(runs) != args.runs:
        raise ValueError(f"{len(runs)} runs given, {args.runs} expected")
    seeds, base_success, run_success = paired_matrix(base, runs)

    n = len(seeds)
    print(f"Base policy: {int(base_success.sum())}/{n}")
    print("| run | successes | ΔS_nom (pp) | base failures fixed | base successes lost |")
    print("|---|---|---|---|---|")
    for name, row in zip(sorted(runs), run_success):
        fixed = int(((row == 1) & (base_success == 0)).sum())
        lost = int(((row == 0) & (base_success == 1)).sum())
        delta = 100 * (row.mean() - base_success.mean())
        print(f"| {name} | {int(row.sum())}/{n} | {delta:+.1f} | {fixed} | {lost} |")
    mean = 100 * (run_success.mean() - base_success.mean())
    low, high = interval(base_success, run_success, args.replicates, args.seed)
    print(
        f"Mean ΔS_nom {mean:+.1f} pp, 95% interval {100 * low:+.1f} to {100 * high:+.1f} pp "
        f"({len(runs)} runs, {n} shared episodes, {args.replicates} replicates, seed {args.seed})"
    )


if __name__ == "__main__":
    main()
