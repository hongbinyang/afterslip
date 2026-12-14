"""Action divergence from pi_0 on frozen validation states (milestone 1.8, FR-EVAL-05).

How much has fine-tuning changed the actions the policy chooses, in the situations pi_0
itself meets in nominal conditions? Design: docs/design.md, section 7.3.

This module, in three parts:
  1. the state set: pi_0's observations at every chunk boundary of its validation episodes,
     built once into a run record and frozen by its sha256;
  2. the metric: paired-noise mean squared difference per action component, energy
     distance from the same draws, and an episode bootstrap;
  3. the command (`states`, `measure`) and the measurement's run record.

Data the state set is built from:

    task.reset(seed=seed) -> raw observation dict      afterslip.tasks.robosuite_can
    task.step(action)     -> result: .observation (raw dict), .success, .timeout (bools)
    observation_vector(raw) -> np.ndarray (23,) float64, environment units, the network's
                               input order (afterslip.data.can_demos)
    policy.chunk(raw, generator) -> np.ndarray (4, 7): one chunk of actions, environment
                               units; every action of a chunk is executed (nominal.run_episode)

A state is recorded before each chunk is sampled: at env steps 0, 4, 8, ... An episode of
L env steps therefore has ceil(L / 4) states. An episode ends at success or at the horizon
(300 env steps), possibly in the middle of a chunk.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np

from afterslip.data.can_demos import observation_vector
from afterslip.evaluation import curve, nominal, policies
from afterslip.runs import REPO_ROOT, RunRecord, file_sha256

DIVERGENCE_OUT = REPO_ROOT / "outputs" / "eval" / "can-divergence"
STATES_OUT = REPO_ROOT / "outputs" / "eval" / "can-divergence-states"
STATE_EPISODES = 20  # provisional (design 7.3): the first 20 validation seeds


DRAWS = 8  # provisional (design 7.3): paired noise draws per state
NOISE_SEED = 18_000  # fixed and recorded: the paired noise is the same for every checkpoint
BOOTSTRAP_REPLICATES = 1_000
BOOTSTRAP_SEED = 18_001

# A chunk function: observation vectors (B, 23) and noise (B, 4, 7) -> chunks (B, 4, 7) in the
# normalized action space. nominal.Policy.normalized_chunks is one; the tests use toys.
ChunkFn = Callable[[np.ndarray, Any], np.ndarray]


class StateSetError(ValueError):
    """A state set that cannot be used: unfinished, or changed since it was recorded."""


@dataclass(frozen=True)
class EpisodeStates:
    """The chunk-boundary states of one episode (collect_states).

    states    (m, 23) observation vectors, environment units, in time order
    steps     (m,) env step at which each state was observed: 0, 4, 8, ...
    length    env steps the episode ran (as nominal.run_episode counts them)
    success   whether it ended in success (False: the horizon was reached)
    """

    states: np.ndarray
    steps: np.ndarray
    length: int
    success: bool


@dataclass(frozen=True)
class StateSet:
    """A frozen state set, as load_state_set reads it back.

    states   (n, 23) all episodes' states, episode after episode
    seeds    (n,) the episode (seed) each state comes from: the bootstrap resamples these
    steps    (n,) env step of each state within its episode
    record   summary.json's "result": settings, n_states, states_sha256, episodes
    """

    states: np.ndarray
    seeds: np.ndarray
    steps: np.ndarray
    record: dict[str, Any]


# --- The state set ---------------------------------------------------------------------------


def collect_states(task, policy: nominal.Policy, seed: int) -> EpisodeStates:
    """Roll one episode of `policy` on `seed` exactly as nominal.run_episode does, and return
    the observation vector before every chunk.

    Exactly as run_episode: the policy's generator is torch.Generator() seeded with
    seed + nominal.POLICY_SEED_OFFSET; task.reset(seed=seed); each chunk's actions are
    stepped one by one; stop at the first step with success or timeout. Unlike run_episode,
    an exception is not caught: a state set must not be built from a broken episode.
    """
    import torch

    generator = torch.Generator().manual_seed(seed + nominal.POLICY_SEED_OFFSET)
    raw = task.reset(seed=seed)
    states, steps, length = [], [], 0
    while True:
        states.append(observation_vector(raw))
        steps.append(length)
        for action in policy.chunk(raw, generator):
            result = task.step(action)
            length += 1
            raw = result.observation
            if result.success or result.timeout:
                return EpisodeStates(
                    np.array(states), np.array(steps), length, bool(result.success)
                )


def build_state_set(
    checkpoint: Path,
    out_dir: Path,
    episodes: int = STATE_EPISODES,
    seed_set: str = "validation",
    device: str = "cpu",
) -> Path:
    """Build the frozen state set of pi_0 `checkpoint` into run folder `out_dir`; return the
    path of its states.npz.

    Seeds: curve.point_seeds(seed_set, episodes), checked before anything is loaded or
    written. Inside one RunRecord (kind "divergence-states", config = the settings below,
    inputs = the checkpoint and its normalization file): collect_states for each seed, in
    order, reporting progress; then states.npz with arrays "states", "seeds", "steps"
    (written to states.tmp.npz, then renamed); then the result: the settings plus
    "n_states", "n_episodes", "states_sha256" and "episodes" (one {"seed", "steps",
    "success", "states"} per episode).
    Settings: checkpoint_sha256, normalization_sha256, seed_set, seeds [first, last],
    episodes, policy_seed_offset, inference_steps, actions_per_chunk.
    """
    from afterslip.tasks.robosuite_can import CanTaskConfig, RobosuiteCanTask

    seeds = curve.point_seeds(seed_set, episodes)
    out_dir = Path(out_dir)
    policy = nominal.Policy(checkpoint, device)
    settings = {
        "checkpoint_sha256": file_sha256(checkpoint),
        "normalization_sha256": policy.normalization_sha256,
        "seed_set": seed_set,
        "seeds": [seeds[0], seeds[-1]],
        "episodes": len(seeds),
        "policy_seed_offset": nominal.POLICY_SEED_OFFSET,
        "inference_steps": nominal.INFERENCE_STEPS,
        "actions_per_chunk": policy.horizon_steps,
    }
    inputs = {"policy": checkpoint, "normalization": policy.cfg.normalization_path}
    with RunRecord(
        out_dir, kind="divergence-states", config=settings, device=device, inputs=inputs
    ) as record:
        task = RobosuiteCanTask(CanTaskConfig())
        parts, summary = [], []
        for i, seed in enumerate(seeds, 1):
            episode = collect_states(task, policy, seed)
            parts.append((seed, episode))
            summary.append(
                {
                    "seed": seed,
                    "steps": episode.length,
                    "success": episode.success,
                    "states": len(episode.states),
                }
            )
            record.progress({"episodes_completed": i, "last_seed": seed})
            print(f"seed {seed}: {len(episode.states)} states, {episode.length} env steps")
        path = out_dir / "states.npz"
        tmp = out_dir / "states.tmp.npz"
        np.savez(
            tmp,
            states=np.concatenate([e.states for _, e in parts]),
            seeds=np.concatenate([np.full(len(e.states), s) for s, e in parts]),
            steps=np.concatenate([e.steps for _, e in parts]),
        )
        os.replace(tmp, path)
        record.finish(
            {
                **settings,
                "n_states": sum(len(e.states) for _, e in parts),
                "n_episodes": len(parts),
                "states_sha256": file_sha256(path),
                "episodes": summary,
            }
        )
    return path


def load_state_set(folder: Path) -> StateSet:
    """The state set recorded in run folder `folder`.

    StateSetError if the run is not complete, or if states.npz's sha256 is not the one its
    summary recorded: the set is frozen, and a changed file is a different set.
    """
    folder = Path(folder)
    summary_path = folder / "summary.json"
    if not summary_path.is_file():
        raise StateSetError(f"{folder}: no summary.json, so not a finished state set")
    summary = json.loads(summary_path.read_text())
    if summary.get("kind") != "divergence-states" or summary.get("status") != "complete":
        raise StateSetError(
            f"{folder}: a {summary.get('kind')!r} run with status {summary.get('status')!r}, "
            "not a complete state set"
        )
    record = summary["result"]
    path = folder / "states.npz"
    actual = file_sha256(path)
    if actual != record["states_sha256"]:
        raise StateSetError(
            f"{path}: sha256 {actual}, but the state set recorded {record['states_sha256']}"
        )
    with np.load(path) as data:
        return StateSet(data["states"], data["seeds"], data["steps"], record)


# --- The metric ------------------------------------------------------------------------------
#
# The arrays, for n states and K draws:
#     z           torch tensor (n, K, 4, 7): standard normal noise, paired_noise below
#     a_ref       np.ndarray (n, K, 4, 7): the reference policy's chunks (pi_0), normalized [-1, 1]
#     a_new       np.ndarray (n, K, 4, 7): the checkpoint's chunks on the same states and noise
#     episodes    np.ndarray (n,): the seed each state comes from (StateSet.seeds)
# Axis 1 indexes the draw k; the last two axes are the chunk: 4 planned actions x 7 components.


@dataclass(frozen=True)
class Divergence:
    """Action divergence of a checkpoint from pi_0 on one state set (design 7.3).

    msd_per_component   7 numbers: mean over states, draws and chunk steps of the squared
                        paired difference, per action component
    msd                 their mean: the value of record
    rms                 sqrt(msd), in normalized action units, for reading
    msd_interval        descriptive 95% episode-bootstrap interval of msd
    energy              energy distance from the same draws (exploratory, signed)
    energy_interval     its 95% episode-bootstrap interval
    n_states, n_episodes, draws
    """

    msd_per_component: list[float]
    msd: float
    rms: float
    msd_interval: tuple[float, float]
    energy: float
    energy_interval: tuple[float, float]
    n_states: int
    n_episodes: int
    draws: int


def paired_noise(n_states: int, draws: int = DRAWS, seed: int = NOISE_SEED):
    """Standard normal noise (n_states, draws, 4, 7), the same for every checkpoint compared."""
    import torch

    generator = torch.Generator().manual_seed(seed)
    return torch.randn((n_states, draws, 4, 7), generator=generator)


def paired_chunks(policy: ChunkFn, states: np.ndarray, z) -> np.ndarray:
    """policy's chunks (n, K, 4, 7) for every state and draw, in one batched call."""
    n, k = z.shape[:2]
    flat = policy(np.repeat(states, k, axis=0), z.reshape(n * k, *z.shape[2:]))
    return np.asarray(flat).reshape(n, k, *flat.shape[1:])


def state_terms(a_ref: np.ndarray, a_new: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-state terms of both measures, from paired chunks (n, K, 4, 7).

    Returns (squared, energy):
      squared  (n, 7): mean over draws k and chunk steps t of (a_new - a_ref)**2, per component
      energy   (n,): the energy-distance U-statistic of the state, over the 28-vectors
               X_k = a_new[s, k] and Y_l = a_ref[s, l], using only pairs k != l:
               2 * mean ||X_k - Y_l|| - mean ||X_k - X_l|| - mean ||Y_k - Y_l||
    """
    squared = ((a_new - a_ref) ** 2).mean(axis=(1, 2))
    n, k = a_ref.shape[:2]
    x, y = a_new.reshape(n, k, -1), a_ref.reshape(n, k, -1)
    off = ~np.eye(k, dtype=bool)  # pairs k != l: independent noise

    def mean_distance(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        distances = np.linalg.norm(u[:, :, None, :] - v[:, None, :, :], axis=-1)
        return distances[:, off].mean(axis=1)

    energy = 2 * mean_distance(x, y) - mean_distance(x, x) - mean_distance(y, y)
    return squared, energy


def episode_bootstrap(
    values: np.ndarray,
    episodes: np.ndarray,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float]:
    """Descriptive 95% percentile interval of the pooled mean of `values` (one per state),
    resampling whole episodes with replacement.

    Each replicate draws as many episodes as there are, keeps repeats, and recomputes the
    pooled mean: sum of the drawn episodes' sums / sum of their state counts. Per-episode
    sums and counts are computed once, so a replicate costs no more than its draw.
    """
    labels, index = np.unique(episodes, return_inverse=True)
    sums = np.bincount(index, weights=values)
    counts = np.bincount(index)
    rng = np.random.default_rng(seed)
    drawn = rng.integers(len(labels), size=(replicates, len(labels)))
    means = sums[drawn].sum(axis=1) / counts[drawn].sum(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def divergence(
    reference: ChunkFn,
    candidate: ChunkFn,
    states: np.ndarray,
    episodes: np.ndarray,
    draws: int = DRAWS,
    noise_seed: int = NOISE_SEED,
) -> Divergence:
    """The divergence of `candidate` from `reference` on `states` (design 7.3).

    paired_noise for the states; paired_chunks of both policies on the same noise;
    state_terms; then pooled means over states (msd_per_component, msd, rms, energy) and
    episode_bootstrap intervals of the per-state msd (mean over components) and energy.
    """
    z = paired_noise(len(states), draws, noise_seed)
    squared, energy = state_terms(
        paired_chunks(reference, states, z), paired_chunks(candidate, states, z)
    )
    per_component = squared.mean(axis=0)
    msd = float(per_component.mean())
    return Divergence(
        msd_per_component=[float(v) for v in per_component],
        msd=msd,
        rms=float(np.sqrt(msd)),
        msd_interval=episode_bootstrap(squared.mean(axis=1), episodes),
        energy=float(energy.mean()),
        energy_interval=episode_bootstrap(energy, episodes),
        n_states=len(states),
        n_episodes=len(np.unique(episodes)),
        draws=draws,
    )


# --- The command and its run record ----------------------------------------------------------
#
# The records read here:
#     state_set.record   the state set's summary: "checkpoint_sha256" (its pi_0),
#                        "normalization_sha256", "states_sha256", "n_states", ...
#     <states>/manifest.json   its run record: inputs.policy.path is pi_0's file
#     Policy.progress    a fine-tuning checkpoint: {"completed_iterations", "env_steps",
#                        "final", "base_policy_sha256"}; a pretraining one: {"epoch"} only
#     Policy.normalization_sha256   sha256 of the normalization file it loaded


class PairError(ValueError):
    """Two policies that cannot be compared on a state set (design 7.3, refusals)."""


def check_pair(state_set: StateSet, reference_sha256: str, reference: Any, candidate: Any) -> None:
    """Refuse a comparison the state set does not support (design 7.3), with PairError:

    - the reference is not the state set's own pi_0 (its file's sha256 differs);
    - the candidate was not fine-tuned from that pi_0 (its compatibility record names another
      base policy, or none: a pretraining checkpoint);
    - either policy loaded another normalization file than the state set was built with.
    """
    pi_0 = state_set.record["checkpoint_sha256"]
    if reference_sha256 != pi_0:
        raise PairError(
            f"the reference (sha256 {reference_sha256}) is not this state set's pi_0 ({pi_0})"
        )
    base = candidate.progress.get("base_policy_sha256")
    if base != pi_0:
        found = "none: a pretraining checkpoint" if base is None else base
        raise PairError(
            f"the checkpoint was not fine-tuned from this state set's pi_0 ({pi_0}); "
            f"its base policy: {found}"
        )
    for name, policy in (("reference", reference), ("checkpoint", candidate)):
        if policy.normalization_sha256 != state_set.record["normalization_sha256"]:
            raise PairError(
                f"the {name} loaded normalization sha256 {policy.normalization_sha256}, "
                f"but the state set was built with {state_set.record['normalization_sha256']}"
            )


def measure(
    checkpoint: Path,
    states_dir: Path,
    out_dir: Path,
    reference: Path | None = None,
    draws: int = DRAWS,
    noise_seed: int = NOISE_SEED,
    device: str = "cpu",
) -> dict[str, Any]:
    """Measure the divergence of `checkpoint` (a file, or a fine-tuning run folder: its
    latest checkpoint) from pi_0 on the state set in `states_dir`, into run folder `out_dir`;
    return the result.

    reference: pi_0's file; default: the one the state set's run record names. Everything
    that can be refused is refused before `out_dir` exists: fewer than 2 draws (the energy
    distance needs pairs k != l), a changed state set (load_state_set), check_pair.
    Inside one RunRecord (kind "divergence", config = the settings below, inputs = reference,
    checkpoint, states.npz, normalization file): divergence(...); the result is the settings
    plus every field of Divergence.
    Settings: states_sha256, reference_sha256, checkpoint_sha256, normalization_sha256, draws,
    noise_seed, bootstrap_replicates, bootstrap_seed, progress (the checkpoint's).
    """
    if draws < 2:
        raise ValueError(f"draws={draws}: the energy distance needs at least 2 draws per state")
    states_dir = Path(states_dir)
    state_set = load_state_set(states_dir)
    if reference is None:
        manifest = json.loads((states_dir / "manifest.json").read_text())
        reference = Path(manifest["inputs"]["policy"]["path"])
    checkpoint = policies.resolve_checkpoint(Path(checkpoint))
    reference_sha256 = file_sha256(reference)
    pi_0 = nominal.Policy(reference, device)
    candidate = nominal.Policy(checkpoint, device)
    check_pair(state_set, reference_sha256, pi_0, candidate)
    settings = {
        "states_sha256": state_set.record["states_sha256"],
        "reference_sha256": reference_sha256,
        "checkpoint_sha256": file_sha256(checkpoint),
        "normalization_sha256": pi_0.normalization_sha256,
        "draws": draws,
        "noise_seed": noise_seed,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "progress": candidate.progress,
    }
    inputs = {
        "reference": reference,
        "checkpoint": checkpoint,
        "states": states_dir / "states.npz",
        "normalization": pi_0.cfg.normalization_path,
    }
    with RunRecord(
        out_dir, kind="divergence", config=settings, device=device, inputs=inputs
    ) as record:
        found = divergence(
            pi_0.normalized_chunks,
            candidate.normalized_chunks,
            state_set.states,
            state_set.seeds,
            draws,
            noise_seed,
        )
        result = {**settings, **asdict(found)}
        record.finish(result)
    return result


def report(result: dict[str, Any]) -> str:
    """The result in a few lines, for the terminal."""
    low, high = result["msd_interval"]
    e_low, e_high = result["energy_interval"]
    components = " ".join(f"{v:.3g}" for v in result["msd_per_component"])
    return "\n".join(
        [
            f"paired MSD {result['msd']:.4g} (95% episode bootstrap {low:.4g} to {high:.4g}), "
            f"RMS {result['rms']:.4g}",
            f"per component (x y z, rx ry rz, gripper): {components}",
            f"energy distance {result['energy']:.4g} ({e_low:.4g} to {e_high:.4g}; exploratory)",
            f"{result['n_states']} states from {result['n_episodes']} episodes, "
            f"{result['draws']} draws each",
        ]
    )


def main(argv: list[str] | None = None) -> None:
    """The command.

        python -m afterslip.evaluation.divergence states [--checkpoint <pi_0>]
            [--episodes 20] [--out <folder>] [--device cpu]
        python -m afterslip.evaluation.divergence measure --checkpoint <file or run>
            --states <state set folder> [--reference <pi_0>] [--draws 8]
            [--noise-seed 18000] [--out <folder>] [--device cpu]

    states: --checkpoint defaults to the selected policy's final checkpoint (make
    select-policy), whose recorded sha256 must still match. Output folders default to
    STATES_OUT or DIVERGENCE_OUT/<YYYY-MM-DD_HH-MM-SS>.
    """
    parser = argparse.ArgumentParser(description="Action divergence from pi_0 (design 7.3).")
    sub = parser.add_subparsers(dest="command", required=True)
    states = sub.add_parser("states", help="freeze pi_0's validation states")
    states.add_argument("--checkpoint", type=Path, default=None, help="default: selected pi_0")
    states.add_argument("--episodes", type=int, default=STATE_EPISODES)
    measuring = sub.add_parser("measure", help="divergence of a checkpoint from pi_0")
    measuring.add_argument("--checkpoint", type=Path, required=True, help="file or run folder")
    measuring.add_argument("--states", type=Path, required=True, help="a state set folder")
    measuring.add_argument("--reference", type=Path, default=None, help="default: its pi_0")
    measuring.add_argument("--draws", type=int, default=DRAWS)
    measuring.add_argument("--noise-seed", type=int, default=NOISE_SEED)
    for p in (states, measuring):
        p.add_argument("--out", type=Path, default=None)
        p.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if args.command == "states":
        checkpoint = args.checkpoint
        if checkpoint is None:
            run, _, expected, chosen_by = nominal.chosen_policy(None, None)
            checkpoint = run / "checkpoint" / "last.pt"
            if expected is not None and file_sha256(checkpoint) != expected:
                raise SystemExit(f"{checkpoint} is not the selected policy ({chosen_by})")
        out = args.out or STATES_OUT / stamp
        build_state_set(checkpoint, out, args.episodes, device=args.device)
        print(f"State set: {out} (states.npz, summary.json)")
    else:
        out = args.out or DIVERGENCE_OUT / stamp
        result = measure(
            args.checkpoint,
            args.states,
            out,
            args.reference,
            args.draws,
            args.noise_seed,
            args.device,
        )
        print(report(result))
        print(f"Run record: {out}")


if __name__ == "__main__":
    main()
