"""CPU smoke check with the pretrained policy and a fixture state (milestone 0.4, T0.10).

What it shows: on this platform, the selected policy loads with its checked hashes, runs a
few episodes, and continues correctly from a restored state. It is a "does it run here"
check, not a measurement: success counts are recorded but not judged.

Steps (fixture seeds only; the validation and final-test seeds are never used):
1. Load the policy chosen as for the evaluation (the recorded selection, or --run) and check
   the checkpoint and normalization hashes before anything runs.
2. Run the policy for 3 episodes on fixture seeds 0, 1, 2.
3. Fixture state: run the policy on fixture seed 3 for 40 steps (10 whole chunks) and take a
   snapshot. Continue to the end of that episode: the reference. Then reset to another
   fixture seed, restore the snapshot, and continue with the same policy noise.
   Restore identity: the state read back right after the restore equals the saved snapshot
   in every group (physics, task, controller, RNG, histories, metadata).
   Replay identity, a separate property: every later observation equals the reference.
   The episode must still be running at step 40; if it ends earlier, the check stops.

The state is an in-memory snapshot (design §4.4), not a bank file: serializing and hashing
bank states is M2 (2.1, T2.1) and is not tested here.

Every run writes its own record (afterslip.runs) into outputs/smoke/<date_time>/:
manifest.json, console.log, episodes.jsonl and summary.json. The check passes when every
episode ran without error and both identities hold.

    python -m afterslip.evaluation.smoke                 # the selected policy
    python -m afterslip.evaluation.smoke --run <folder>  # another pretraining run
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np

from afterslip import seeds as seed_ranges
from afterslip.evaluation.nominal import (
    POLICY_SEED_OFFSET,
    Episode,
    EpisodeError,
    Policy,
    check_provenance,
    chosen_policy,
    run_episode,
    sha256,
)
from afterslip.runs import REPO_ROOT, RunRecord, code_revision

EPISODE_SEEDS = (0, 1, 2)
STATE_SEED = 3  # the episode the fixture state is taken from
RESTORE_INTO_SEED = 4  # a different scene, overwritten by the restore
STATE_STEP = 40  # a whole number of chunks, so the restored run starts a fresh chunk
DEFAULT_OUT = REPO_ROOT / "outputs" / "smoke"
SUITE = "smoke"

assert all(s in seed_ranges.FIXTURE for s in (*EPISODE_SEEDS, STATE_SEED, RESTORE_INTO_SEED))


def _same(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)


def _equal(a, b) -> bool:
    """Exact equality through dicts, sequences and arrays (snapshot contents)."""
    if isinstance(a, dict) or isinstance(b, dict):
        return (
            isinstance(a, dict)
            and isinstance(b, dict)
            and a.keys() == b.keys()
            and all(_equal(a[k], b[k]) for k in a)
        )
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(a, b)
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return (
            isinstance(a, (list, tuple))
            and isinstance(b, (list, tuple))
            and len(a) == len(b)
            and all(_equal(x, y) for x, y in zip(a, b))
        )
    return bool(a == b)


SNAPSHOT_GROUPS = ("physics", "task", "controller", "rng", "obs_history", "action_history")


def snapshot_differences(saved, current) -> list[str]:
    """The snapshot groups whose contents differ (metadata is compared too)."""
    groups = (*SNAPSHOT_GROUPS, "metadata")
    return [g for g in groups if not _equal(getattr(saved, g), getattr(current, g))]


def _continue(task, policy: Policy, raw: dict, generator, steps: int, trace: list) -> tuple:
    """Run the policy from the current state to success or the horizon.

    Appends every observation to trace; returns (success, timeout, steps).
    """
    while True:
        for action in policy.chunk(raw, generator):
            result = task.step(action)
            steps += 1
            raw = result.observation
            trace.append(raw)
            if result.success or result.timeout:
                return bool(result.success), bool(result.timeout), steps


def state_check(task, policy: Policy, policy_hash: str, commit) -> tuple[Episode, dict]:
    """Snapshot, reference continuation, restore into another scene, compare step by step.

    Returns the restored episode's record and the identity results.
    """
    import torch

    policy_seed = STATE_SEED + POLICY_SEED_OFFSET
    generator = torch.Generator().manual_seed(policy_seed)
    raw = task.reset(seed=STATE_SEED)
    steps = 0
    while steps < STATE_STEP:
        for action in policy.chunk(raw, generator):
            result = task.step(action)
            raw = result.observation
            steps += 1
            if result.success or result.timeout:
                # Never step past the end of an episode; the state must be mid-episode.
                raise RuntimeError(
                    f"fixture seed {STATE_SEED} ended at step {steps}, before the state step "
                    f"{STATE_STEP}; choose another fixture seed or an earlier step"
                )
    if steps != STATE_STEP:
        raise RuntimeError(f"the state step {STATE_STEP} is not a whole number of chunks")
    snapshot = task.get_state()
    snapshot_obs = raw
    noise = generator.get_state()  # policy noise continues from here in both runs

    reference: list[dict] = []
    ref_success, ref_timeout, ref_steps = _continue(
        task, policy, snapshot_obs, generator, steps, reference
    )

    task.reset(seed=RESTORE_INTO_SEED)
    restored_obs = task.set_state(snapshot)
    # Restore identity: the environment's whole state, read back fresh, equals the saved
    # one in every group (not only the observation that set_state hands back).
    restore_differs = snapshot_differences(snapshot, task.get_state())
    generator.set_state(noise)
    restored: list[dict] = []
    success, timeout, end = _continue(task, policy, restored_obs, generator, steps, restored)

    diverged = next(
        (i for i, (a, b) in enumerate(zip(reference, restored)) if not _same(a, b)), None
    )
    if diverged is None and len(reference) != len(restored):
        diverged = min(len(reference), len(restored))
    identity = {
        "state_seed": STATE_SEED,
        "state_step": STATE_STEP,
        "restored_into_seed": RESTORE_INTO_SEED,
        "restore_identity": not restore_differs and _same(snapshot_obs, restored_obs),
        "restore_differences": restore_differs,
        "replay_identity": diverged is None,
        "first_divergent_step": None if diverged is None else STATE_STEP + diverged + 1,
        "reference": {"success": ref_success, "timeout": ref_timeout, "steps": ref_steps},
    }
    episode = Episode(
        f"{SUITE}-state-{STATE_SEED}",
        SUITE,
        STATE_SEED,
        policy_seed,
        f"fixture-seed{STATE_SEED}-step{STATE_STEP}-in-memory",
        policy_hash,
        success,
        end,
        timeout,
        None,
        commit,
    )
    return episode, identity


def smoke(
    run_dir: Path,
    out_dir: Path,
    device: str = "cpu",
    normalization_sha256: str | None = None,
    run_chosen_by: str = "given",
    expected_checkpoint: str | None = None,
) -> dict:
    from afterslip.tasks.robosuite_can import CanTaskConfig, RobosuiteCanTask

    checkpoint = Path(run_dir) / "checkpoint" / "last.pt"
    policy = Policy(checkpoint, device=device)
    policy_hash = sha256(checkpoint)
    # Checked before any run folder is created. A smoke run does not require a known
    # normalization hash (a fresh trial run may have none), but a known one must match.
    actual, expected, source = check_provenance(
        Path(policy.cfg.normalization_path),
        policy_hash,
        Path(run_dir),
        normalization_sha256,
        expected_checkpoint,
        False,
    )
    settings = {
        "check": "M0 0.4 CPU smoke (docs/test-plan.md T0.10)",
        "pretraining_run": str(run_dir),
        "pretraining_run_chosen_by": run_chosen_by,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": policy_hash,
        "normalization_sha256": actual,
        "normalization_expected_sha256": expected,
        "normalization_provenance": source,
        "episode_seeds": list(EPISODE_SEEDS),
        "state": "in-memory snapshot; bank serialization and hashing are M2, not tested here",
    }
    # No single run seed: each episode has its own (settings above).
    inputs = {"policy": checkpoint, "normalization": policy.cfg.normalization_path}
    with RunRecord(out_dir, kind="smoke", config=settings, device=device, inputs=inputs) as record:
        task = RobosuiteCanTask(CanTaskConfig())
        commit = code_revision()["commit"]
        episodes: list[Episode] = []
        with open(out_dir / "episodes.jsonl", "x") as log:

            def keep(episode: Episode) -> None:
                episodes.append(episode)
                log.write(json.dumps(asdict(episode)) + "\n")
                log.flush()
                record.progress({"episodes_completed": len(episodes)})
                print(
                    f"{episode.episode_id}: "
                    f"{'success' if episode.success else 'failure'} in {episode.steps} steps"
                    f"{' (' + episode.error + ')' if episode.error else ''}",
                    flush=True,
                )
                if episode.error is not None:
                    raise EpisodeError(f"seed {episode.seed}: {episode.error}")

            for seed in EPISODE_SEEDS:
                keep(run_episode(task, policy, seed, SUITE, policy_hash, commit))
            episode, identity = state_check(task, policy, policy_hash, commit)
            keep(episode)
        passed = identity["restore_identity"] and identity["replay_identity"]
        result = {
            **settings,
            "episodes_completed": len(episodes),
            "errors": 0,
            "successes": sum(e.success for e in episodes),  # recorded, not judged
            "state_check": identity,
            "passed": passed,
        }
        record.finish(result)
        print(
            f"\nRestore identity: {identity['restore_identity']}; "
            f"replay identity: {identity['replay_identity']}"
            + (
                ""
                if identity["replay_identity"]
                else f" (diverged at step {identity['first_divergent_step']})"
            )
        )
        print(f"Smoke check: {'PASS' if passed else 'FAIL'}")
        print(f"Run record: {out_dir} (manifest.json, console.log, episodes.jsonl, summary.json)")
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, default=None, help="default: the selected policy")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--normalization-sha256", default=None, help="for runs before 0.3b")
    args = parser.parse_args(argv)
    out = args.out or DEFAULT_OUT / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run, norm, ckpt, chosen_by = chosen_policy(args.run, args.normalization_sha256)
    print(f"Smoke check of pretraining run {run} ({chosen_by})", flush=True)
    result = smoke(run, out, args.device, norm, chosen_by, expected_checkpoint=ckpt)
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
