"""M0 nominal evaluation of a pretrained state-based policy (docs/m0-evaluation-protocol.md).

Protocol (approved 2026-11-20): 200 episodes, reset seeds 100000-100199 in order, one episode
per seed; final EMA weights; one flow integration step; all 4 actions of a chunk executed;
normalized actions clipped to [-1, 1] and un-normalized with the frozen statistics; policy
noise from a torch generator seeded with (reset seed + 1000000), never NumPy's global RNG,
which places the objects; an episode ends at the benchmark's success or at the horizon (300).
Pass: at least 180 successes out of 200, reported with a 95% Wilson interval.

Every run writes its own record into its folder (afterslip.runs): manifest.json,
console.log, episodes.jsonl (one line per seed, written as it finishes) and summary.json.
An episode that raises stops the run: summary.json records "failed" with the progress so
far and no verdict (protocol step 4). A run never writes into a non-empty folder.

Before any seed is used, the normalization file must have the sha256 the policy was trained
with: recorded by the pretraining run, or (for runs before 0.3b) given with
--normalization-sha256; a protocol run without an expected hash, or with a mismatch, stops.

Normalization: the statistics come from the current data folder (`make data-can`) and their
sha256 is recorded. The conversion is deterministic, so a regeneration gives identical
statistics. For the pretraining run of 2026-11-20, which did not record its normalization
file, this was checked: identical arrays, and the file was written before the run started
and not changed since (docs/run-cards.md).

    python -m afterslip.evaluation.nominal select [--run <folder>] [--normalization-sha256 H]
    python -m afterslip.evaluation.nominal                  # evaluate the selected policy
    python -m afterslip.evaluation.nominal --run <folder>   # evaluate another run explicitly
    python -m afterslip.evaluation.nominal --episodes 5     # trial: fixture seeds, no verdict
    python -m afterslip.evaluation.nominal --checkpoint <file or fine-tuning run folder>

--checkpoint (milestone 1.7) evaluates a fine-tuning checkpoint on the same seeds, without a
pass/fail verdict (success rate and Wilson interval only); a fine-tuning run folder means its
latest complete checkpoint. A pretraining run's checkpoint/last.pt is evaluated as with --run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from afterslip import seeds as seed_ranges
from afterslip.data.can_demos import observation_vector
from afterslip.evaluation import policies
from afterslip.runs import REPO_ROOT, RunRecord, code_revision

SEEDS = tuple(seed_ranges.M0_VALIDATION)
# Trial runs use fixture seeds, so the validation episodes stay unseen until the real run.
TRIAL_SEEDS = tuple(seed_ranges.FIXTURE)
POLICY_SEED_OFFSET = 1_000_000
PASS_SUCCESSES = 180
WEIGHTS = "ema"
INFERENCE_STEPS = 1
CONFIG = REPO_ROOT / "configs" / "pretrain" / "can_reflow_mlp_state.yaml"
DEFAULT_OUT = REPO_ROOT / "outputs" / "eval" / "can-nominal"
Z_95 = 1.959963984540054


def seed_set_of(seeds: tuple[int, ...]) -> str:
    """ "validation" or "fixture": the seed range all of `seeds` belong to; ValueError otherwise.

    Learning curves (milestone 1.4) evaluate the first n validation seeds; tests use fixture
    seeds. Anything else (final-test or training seeds, a mix of ranges, none) is refused.
    """
    for name, pool in (("validation", seed_ranges.M0_VALIDATION), ("fixture", seed_ranges.FIXTURE)):
        if seeds and all(seed in pool for seed in seeds):
            return name
    raise ValueError(f"seeds {list(seeds)[:3]}... are neither all validation nor all fixture seeds")


def episode_seeds(episodes: int | None, seeds: tuple[int, ...] | None) -> tuple[int, ...]:
    """The seeds to evaluate: the protocol's (neither given), the first `episodes` fixture seeds
    (a trial), or `seeds` as given (validation or fixture only; milestone 1.4)."""
    if seeds is None:
        return SEEDS if episodes is None else TRIAL_SEEDS[:episodes]
    if episodes is not None:
        raise ValueError("give episodes or seeds, not both")
    seed_set_of(seeds)
    return tuple(seeds)


def wilson_interval(successes: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Two-sided Wilson score interval for a binomial proportion."""
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Policy:
    """A pretrained or fine-tuned flow policy with the protocol's inference settings.

    Both kinds hold the same network (afterslip.evaluation.policies); everything that can be
    refused is refused here, before any episode: an unknown checkpoint layout, a different
    architecture, and, for a fine-tuning checkpoint, a normalization file other than the one
    it was trained with. Set for the evaluation record:
        kind                            "pretraining" or "finetuning"
        weights                         which weights run: "ema" or "actor_ft.policy"
        progress                        policies.training_progress of the checkpoint
        normalization_sha256            sha256 of the normalization file loaded
        recorded_normalization_sha256   the checkpoint's own record of it (None: pretraining)
    """

    def __init__(self, checkpoint: Path, device: str = "cpu") -> None:
        import hydra.utils
        import torch
        from omegaconf import OmegaConf

        from afterslip.upstream.pretrain import load_config

        self.cfg = load_config(CONFIG, [f"device={device}"])
        self.device = device
        self.model = hydra.utils.instantiate(self.cfg.model)
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        # Every check comes before the load, so a refusal names its real cause.
        self.kind = policies.checkpoint_kind(state)
        section = OmegaConf.to_container(self.cfg.model.network, resolve=True)
        assert isinstance(section, dict)  # a config section, so always a dict
        policies.check_network_config(state, {str(k): v for k, v in section.items()})
        self.normalization_sha256 = sha256(Path(self.cfg.normalization_path))
        self.recorded_normalization_sha256 = policies.check_normalization(
            state, self.normalization_sha256
        )
        weights, self.weights = policies.network_weights(state)
        self.model.load_state_dict(weights)  # strict: every key must match
        self.progress = policies.training_progress(state)
        self.model.eval()
        stats = np.load(self.cfg.normalization_path)
        self.obs_min, self.obs_max = stats["obs_min"], stats["obs_max"]
        self.act_min, self.act_max = stats["action_min"], stats["action_max"]
        self.horizon_steps = int(self.cfg.horizon_steps)
        self.action_dim = int(self.cfg.action_dim)

    def chunk(self, raw_obs: dict, generator) -> np.ndarray:
        """Actions (horizon_steps, action_dim) in environment units for one observation."""
        import torch

        z = torch.randn((1, self.horizon_steps, self.action_dim), generator=generator)
        action = self.normalized_chunks(observation_vector(raw_obs)[None], z)[0]
        return (action + 1) / 2 * (self.act_max - self.act_min) + self.act_min

    def normalized_chunks(self, states: np.ndarray, z) -> np.ndarray:
        """Action chunks in the network's normalized space [-1, 1], one per state and noise.

        states: (B, obs_dim) observation vectors in environment units (observation_vector);
        z: a torch tensor (B, horizon_steps, action_dim) of standard normal noise. Returns
        (B, horizon_steps, action_dim); z itself is left unchanged. The same z for two policies
        pairs their samples (design 7.3); `chunk` is this with B = 1 and fresh noise, then
        environment units.
        """
        import torch

        # Same mapping as upstream's robomimic_lowdim wrapper; observations are not clipped.
        states = 2 * ((states - self.obs_min) / (self.obs_max - self.obs_min + 1e-6) - 0.5)
        cond = {"state": torch.as_tensor(states, dtype=torch.float32).reshape(len(states), 1, -1)}
        with torch.no_grad():
            sample = self.model.sample(
                {k: v.to(self.device) for k, v in cond.items()},
                inference_steps=INFERENCE_STEPS,
                clip_intermediate_actions=True,
                # A copy: upstream's sample adds to z in place (x_hat = z; x_hat += ...), and
                # paired noise is reused for the second policy.
                z=z.clone().to(self.device),
            )
        return sample.trajectories.cpu().numpy().clip(-1, 1)


class EpisodeError(RuntimeError):
    """An episode raised: the evaluation stops and is recorded as failed, without a verdict."""


@dataclass
class Episode:
    """One line of episodes.jsonl: the design §7 record plus the protocol's policy seed."""

    episode_id: str
    suite: str
    seed: int
    policy_seed: int
    bank_state_id: str | None  # None for nominal episodes
    policy_hash: str  # sha256 of the evaluated checkpoint
    success: bool
    steps: int
    timeout: bool  # the horizon was reached without success
    video: str | None
    git_commit: str | None
    error: str | None = None


def run_episode(task, policy: Policy, seed: int, suite: str, policy_hash: str, commit) -> Episode:
    import torch

    policy_seed = seed + POLICY_SEED_OFFSET
    generator = torch.Generator().manual_seed(policy_seed)  # never NumPy's global RNG

    def record(success: bool, timeout: bool, error: str | None = None) -> Episode:
        return Episode(
            f"{suite}-{seed}",
            suite,
            seed,
            policy_seed,
            None,
            policy_hash,
            success,
            steps,
            timeout,
            None,
            commit,
            error,
        )

    steps = 0
    try:
        raw = task.reset(seed=seed)
        while True:
            for action in policy.chunk(raw, generator):
                result = task.step(action)
                steps += 1
                raw = result.observation
                if result.success or result.timeout:
                    return record(bool(result.success), bool(result.timeout))
    except Exception as error:  # recorded, never silently replaced (protocol step 4)
        return record(False, False, f"{type(error).__name__}: {error}")


class ProvenanceError(RuntimeError):
    """The normalization file is not the one the policy was trained with (or is unknown)."""


def expected_normalization(run_dir: Path, given: str | None) -> tuple[str | None, str]:
    """The normalization sha256 the policy was trained with, and where that value comes from.

    Pretraining runs since 0.3b record it in their summary.json. Older runs did not; for those
    the expected value is given on the command line, and the source says it was inferred.
    """
    summary = Path(run_dir) / "summary.json"
    recorded = None
    if summary.is_file():
        recorded = (json.loads(summary.read_text()).get("result") or {}).get("normalization_sha256")
    if recorded and given and recorded != given:
        raise ProvenanceError(f"given hash {given} differs from the recorded one {recorded}")
    if recorded:
        return recorded, "recorded by the pretraining run"
    if given:
        return given, (
            "given on the command line; not recorded by the pretraining run "
            "(inferred from file times and a deterministic regeneration, docs/run-cards.md)"
        )
    return None, "unverified"


def finished_pretraining_runs(log_root: Path | None = None) -> list[Path]:
    """Finished pretraining runs of the state-based Can policy, oldest first.

    Finished means: `checkpoint/last.pt` exists and summary.json says "complete", or, for
    runs from before run records, the held-out report (written at the very end) exists.
    Run folders are named by start time, so sorting by name sorts by start.
    """
    import os

    from afterslip.upstream import configure_reinflow

    configure_reinflow()
    root = log_root or Path(os.environ["REINFLOW_LOG_DIR"]) / "robomimic" / "pretrain"
    finished = []
    for run in root.glob("can_pre_reflow_mlp_state_*/*/"):
        if not (run / "checkpoint" / "last.pt").is_file():
            continue
        summary = run / "summary.json"
        if summary.is_file():
            if json.loads(summary.read_text()).get("status") == "complete":
                finished.append(run)
        elif (run / "heldout_validation.json").is_file():
            finished.append(run)
    return sorted(finished, key=lambda run: run.name)


class SelectionError(RuntimeError):
    """The policy to select is not unambiguous; RUN must name it."""


SELECTION = DEFAULT_OUT / "selected-policy.json"  # local, git-ignored


def select_policy(
    run: Path | None = None,
    normalization_sha256: str | None = None,
    path: Path | None = None,
    replace: bool = False,
    checkpoint_sha256: str | None = None,
    log_root: Path | None = None,
) -> dict:
    """Record the policy the protocol evaluates: run folder and expected hashes.

    The protocol fixes the checkpoint before evaluation, so the evaluation never picks a
    run by itself: this explicit, checked record is its default. Without `run`, a selection
    is made only when exactly one finished pretraining run exists; with several, the run
    must be named. `checkpoint_sha256`, when given, must match the checkpoint. An existing
    selection is only replaced with `replace`.
    """
    from afterslip.upstream.pretrain import load_config

    path = path or SELECTION
    if path.is_file() and not replace:
        current = json.loads(path.read_text())
        raise FileExistsError(
            f"a policy is already selected: {current['run']} "
            f"(checkpoint {current['checkpoint_sha256']}); use --replace to change it"
        )
    if run is None:
        candidates = finished_pretraining_runs(log_root)
        if not candidates:
            raise FileNotFoundError("no finished pretraining run; run make pretrain-can")
        if len(candidates) > 1:
            listing = "\n".join(f"  {c}" for c in candidates)
            raise SelectionError(
                f"several finished pretraining runs; name one with RUN=:\n{listing}"
            )
        run = candidates[0]
    run = Path(run)
    checkpoint = run / "checkpoint" / "last.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"{checkpoint} does not exist")
    actual_checkpoint = sha256(checkpoint)
    if checkpoint_sha256 is not None and actual_checkpoint != checkpoint_sha256:
        raise ProvenanceError(
            f"{checkpoint} has sha256 {actual_checkpoint}, expected {checkpoint_sha256}"
        )
    expected, source = expected_normalization(run, normalization_sha256)
    if expected is None:
        raise ProvenanceError(
            f"{run} does not record its normalization hash; select it with "
            "--normalization-sha256 (make select-policy NORM_SHA=...), see docs/run-cards.md"
        )
    actual = sha256(load_config(CONFIG).normalization_path)
    if actual != expected:
        raise ProvenanceError(f"normalization file has sha256 {actual}, expected {expected}")
    selection = {
        "run": str(run),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": actual_checkpoint,
        "checkpoint_sha256_verified": checkpoint_sha256 is not None,
        "weights": WEIGHTS,
        "normalization_sha256": expected,
        "normalization_provenance": source,
        "selected_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    print(json.dumps(selection, indent=2))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(selection, indent=2) + "\n")
    print(f"Selected for evaluation; recorded in {path}")
    return selection


def load_selection(path: Path | None = None) -> dict:
    path = path or SELECTION
    if not path.is_file():
        raise ProvenanceError(
            "no policy selected for evaluation; run make select-policy first "
            "(or give RUN=<pretraining run folder>), see docs/run-cards.md"
        )
    return json.loads(path.read_text())


def chosen_policy(
    run: Path | None, normalization_sha256: str | None
) -> tuple[Path, str | None, str | None, str]:
    """(run folder, expected normalization hash, expected checkpoint hash, how it was chosen).

    An explicit run wins; otherwise the recorded selection (make select-policy) is used.
    """
    if run is not None:
        return Path(run), normalization_sha256, None, "given (--run)"
    chosen = load_selection()
    return (
        Path(chosen["run"]),
        chosen["normalization_sha256"],
        chosen["checkpoint_sha256"],
        f"selected policy ({SELECTION}, selected {chosen['selected_at']})",
    )


def check_provenance(
    normalization_path: Path,
    policy_hash: str,
    run_dir: Path,
    normalization_sha256: str | None,
    expected_checkpoint: str | None,
    require_normalization: bool,
) -> tuple[str, str | None, str]:
    """Stop unless the checkpoint and normalization file are the expected ones.

    Returns (actual normalization sha256, expected sha256 or None, where it came from).
    """
    checkpoint = Path(run_dir) / "checkpoint" / "last.pt"
    if expected_checkpoint is not None and policy_hash != expected_checkpoint:
        raise ProvenanceError(
            f"{checkpoint} has sha256 {policy_hash}, but the selected policy is "
            f"{expected_checkpoint}; the checkpoint changed since it was selected"
        )
    actual = sha256(normalization_path)
    expected, source = expected_normalization(Path(run_dir), normalization_sha256)
    if expected is None and require_normalization:
        raise ProvenanceError(
            "the pretraining run does not record its normalization hash; pass the expected one "
            "(--normalization-sha256, make eval-can NORM_SHA=...), see docs/run-cards.md"
        )
    if expected is not None and actual != expected:
        raise ProvenanceError(
            f"normalization file {normalization_path} has sha256 {actual}, "
            f"expected {expected} ({source}); it is not the file the policy was trained with"
        )
    return actual, expected, source


def common_settings(policy: Policy, seeds: tuple[int, ...], is_protocol: bool) -> dict:
    """Record entries every evaluation has, whatever the checkpoint kind."""
    return {
        "protocol_run": is_protocol,
        "inference_steps": INFERENCE_STEPS,
        "actions_per_chunk": policy.horizon_steps,
        "seed_set": seed_set_of(seeds),
        "seeds": [seeds[0], seeds[-1]],
        "episodes_planned": len(seeds),
        "policy_seed_offset": POLICY_SEED_OFFSET,
    }


def evaluate(
    run_dir: Path,
    out_dir: Path,
    episodes: int | None = None,
    device: str = "cpu",
    normalization_sha256: str | None = None,
    run_chosen_by: str = "given",
    expected_checkpoint: str | None = None,
    seeds: tuple[int, ...] | None = None,
):
    """Evaluate a pretraining run's final checkpoint by the M0 protocol (with its verdict).

    `seeds` (milestone 1.4) replaces the protocol's seeds, for example the first 50 validation
    seeds of a learning curve; only the protocol's full seed list gets a verdict.
    """
    seeds = episode_seeds(episodes, seeds)
    is_protocol = seeds == SEEDS
    checkpoint = Path(run_dir) / "checkpoint" / "last.pt"
    policy = Policy(checkpoint, device=device)
    policy_hash = sha256(checkpoint)

    # Checked before any run folder is created or any seed is used.
    actual, expected, source = check_provenance(
        Path(policy.cfg.normalization_path),
        policy_hash,
        Path(run_dir),
        normalization_sha256,
        expected_checkpoint,
        is_protocol,
    )
    settings = {
        "protocol": "docs/m0-evaluation-protocol.md",
        "checkpoint_kind": policy.kind,
        "pretraining_run": str(run_dir),
        "pretraining_run_chosen_by": run_chosen_by,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": policy_hash,
        "normalization": str(policy.cfg.normalization_path),
        "normalization_sha256": actual,
        "normalization_expected_sha256": expected,
        "normalization_provenance": source,
        "weights": policy.weights,
        **common_settings(policy, seeds, is_protocol),
    }
    return run_episodes(policy, checkpoint, policy_hash, seeds, settings, out_dir, device, True)


def finetuned_settings(policy: Policy, checkpoint: Path, policy_hash: str) -> dict:
    """Record entries naming a fine-tuning checkpoint and what was checked about it.

    "finetuning_run" is the run the checkpoint is inferred to come from, from its location and
    matching inputs (policies.finetuning_run), not a verified source; None when no run can be
    inferred. "finetuning_run_check" says how it was inferred, or why not.
    The normalization file was checked against the checkpoint's own record when `policy`
    was built (policies.check_normalization).
    """
    run, run_check = policies.finetuning_run(
        checkpoint, policy.progress["base_policy_sha256"], policy.normalization_sha256
    )
    return {
        "protocol": "docs/m0-evaluation-protocol.md",
        "checkpoint_kind": policy.kind,
        "finetuning_run": None if run is None else str(run),
        "finetuning_run_check": run_check,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": policy_hash,
        "training_progress": policy.progress,
        "weights": policy.weights,
        "normalization": str(policy.cfg.normalization_path),
        "normalization_sha256": policy.normalization_sha256,
        "normalization_expected_sha256": policy.recorded_normalization_sha256,
        "normalization_provenance": "recorded by the fine-tuning checkpoint",
    }


def evaluate_checkpoint(
    checkpoint: Path,
    out_dir: Path,
    episodes: int | None = None,
    device: str = "cpu",
    normalization_sha256: str | None = None,
    seeds: tuple[int, ...] | None = None,
):
    """Evaluate one checkpoint file (--checkpoint) on the protocol's seeds, or on `seeds`.

    A fine-tuning checkpoint is reported without a pass/fail verdict (decided 2026-12-09):
    success rate and Wilson interval, with pi_0's M0 result (reports/M0.md, same seeds) as
    context. A pretraining checkpoint is evaluated through its run, exactly as --run does;
    only a run's final checkpoint (<run>/checkpoint/last.pt) is, as the M0 protocol fixed it.
    Everything that can be refused is refused before the run folder exists.
    """
    checkpoint = Path(checkpoint)
    policy = Policy(checkpoint, device=device)
    if policy.kind == policies.PRETRAINING:
        if checkpoint.name != "last.pt" or checkpoint.parent.name != "checkpoint":
            raise ProvenanceError(
                f"{checkpoint} is not a pretraining run's final checkpoint "
                "(<run>/checkpoint/last.pt), the only one the M0 protocol evaluates"
            )
        run_dir = checkpoint.parent.parent
        return evaluate(
            run_dir,
            out_dir,
            episodes,
            device,
            normalization_sha256,
            "given (--checkpoint)",
            seeds=seeds,
        )
    seeds = episode_seeds(episodes, seeds)
    policy_hash = sha256(checkpoint)
    settings = {
        **finetuned_settings(policy, checkpoint, policy_hash),
        **common_settings(policy, seeds, seeds == SEEDS),
    }
    return run_episodes(policy, checkpoint, policy_hash, seeds, settings, out_dir, device, False)


def run_episodes(
    policy: Policy,
    checkpoint: Path,
    policy_hash: str,
    seeds: tuple[int, ...],
    settings: dict,
    out_dir: Path,
    device: str,
    gate: bool,
):
    """Run the episodes and write the run record. `gate`: apply the M0 pass threshold."""
    from afterslip.tasks.robosuite_can import CanTaskConfig, RobosuiteCanTask

    is_protocol = bool(settings["protocol_run"])
    # No single run seed: each episode has its own (settings above).
    inputs = {"policy": checkpoint, "normalization": policy.cfg.normalization_path}
    with RunRecord(
        out_dir, kind="evaluation", config=settings, device=device, inputs=inputs
    ) as record:
        task = RobosuiteCanTask(CanTaskConfig())
        suite = "m0-validation" if settings["seed_set"] == "validation" else "trial"
        commit = code_revision()["commit"]
        results = []
        with open(out_dir / "episodes.jsonl", "x") as log:
            for i, seed in enumerate(seeds, 1):
                episode = run_episode(task, policy, seed, suite, policy_hash, commit)
                results.append(episode)
                log.write(json.dumps(asdict(episode)) + "\n")
                log.flush()
                done = sum(e.success for e in results)
                record.progress(
                    {
                        "episodes_completed": i,
                        "successes": done,
                        "last_seed": seed,
                        "protocol_complete": False,
                    }
                )
                print(
                    f"episode {i}/{len(seeds)} seed {seed}: "
                    f"{'success' if episode.success else 'failure'} in {episode.steps} steps"
                    f"{' (' + episode.error + ')' if episode.error else ''}; "
                    f"successes so far {done}/{i}",
                    flush=True,
                )
                if episode.error is not None:
                    # Protocol step 4: an infrastructure error makes the run incomplete. Keep
                    # the record, stop, and give no verdict; recovery is agreed before a rerun.
                    raise EpisodeError(f"seed {seed}: {episode.error}")
        successes = sum(e.success for e in results)
        low, high = wilson_interval(successes, len(results))
        result = {
            **settings,
            "episodes_completed": len(results),
            "errors": sum(e.error is not None for e in results),
            "successes": successes,
            "success_rate": successes / len(results),
            "wilson_95": [round(low, 4), round(high, 4)],
            "pass_threshold": f">= {PASS_SUCCESSES}/{len(SEEDS)}" if gate else None,
            "passed": (successes >= PASS_SUCCESSES) if is_protocol and gate else None,
        }
        record.finish(result)
        if not is_protocol:
            verdict = "trial run, no verdict"
        elif not gate:
            verdict = "no verdict for a fine-tuned checkpoint; compare with reports/M0.md"
        elif result["passed"]:
            verdict = "PASS"
        else:
            verdict = "BELOW THRESHOLD (review per protocol)"
        print(
            f"\nSuccesses {successes}/{len(results)} = {successes / len(results):.1%}, "
            f"95% Wilson interval {low:.1%}-{high:.1%}: {verdict}"
        )
        print(f"Run record: {out_dir} (manifest.json, console.log, episodes.jsonl, summary.json)")
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command")
    select = sub.add_parser("select", help="record which pretrained policy to evaluate")
    select.add_argument("--run", type=Path, default=None, help="needed if several runs finished")
    select.add_argument("--checkpoint-sha256", default=None, help="expected checkpoint hash")
    select.add_argument("--normalization-sha256", default=None, help="for runs before 0.3b")
    select.add_argument("--replace", action="store_true", help="replace an existing selection")
    evaluation = sub.add_parser("run", help="evaluate (default command)")
    for p in (parser, evaluation):
        p.add_argument("--run", type=Path, default=None, help="default: the selected policy")
        p.add_argument(
            "--checkpoint",
            type=Path,
            default=None,
            help="a checkpoint file, or a fine-tuning run folder (its latest checkpoint)",
        )
        p.add_argument("--episodes", type=int, default=None, help="trial on N fixture seeds")
        p.add_argument("--device", default="cpu")
        p.add_argument("--out", type=Path, default=None)
        p.add_argument("--normalization-sha256", default=None, help="for runs before 0.3b")
    args = parser.parse_args(argv)
    if args.command == "select":
        select_policy(
            args.run,
            args.normalization_sha256,
            replace=args.replace,
            checkpoint_sha256=args.checkpoint_sha256,
        )
        return
    out = args.out or DEFAULT_OUT / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if args.checkpoint is not None:
        if args.run is not None:
            parser.error("give --run or --checkpoint, not both")
        checkpoint = policies.resolve_checkpoint(args.checkpoint)
        print(f"Evaluating checkpoint {checkpoint}", flush=True)
        evaluate_checkpoint(checkpoint, out, args.episodes, args.device, args.normalization_sha256)
        return
    run, norm, ckpt, chosen_by = chosen_policy(args.run, args.normalization_sha256)
    print(f"Evaluating pretraining run {run} ({chosen_by})", flush=True)
    evaluate(run, out, args.episodes, args.device, norm, chosen_by, expected_checkpoint=ckpt)


if __name__ == "__main__":
    main()
