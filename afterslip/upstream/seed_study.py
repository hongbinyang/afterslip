"""Run a training-seed study of Can fine-tuning (milestone 1.6, FR-RL-07; design 8.2).

The study runner (afterslip.study.run_study) with the real trainer: every launch or
continuation is one afterslip.upstream.finetune run into <study>/runs/<run>/, from the
selected policy (or --run), with the launch's seed and the same config overrides.

    python -m afterslip.upstream.seed_study run STUDY [key=value ...] [--launches N]
        [--max-minutes M]
    python -m afterslip.upstream.seed_study resolve STUDY LAUNCH {continue,failed,complete}
        --reason "..." [key=value ...]
    python -m afterslip.upstream.seed_study table STUDY [key=value ...]

`run` goes on until five launches have completed, a shortfall is declared, or a held launch
waits for `resolve`, or --launches new launches have been started; starting it again
continues where the study stands. Ctrl-C stops the
whole invocation: the interrupted run is continued on the next start. Repeat the same
overrides on every command: a study whose settings differ is refused. Every run trains from
the commit the study started with, without local changes; `table` and `resolve` work from any.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from omegaconf import DictConfig

from afterslip import checkpoints, runs, study
from afterslip.upstream import finetune


def study_settings(cfg: DictConfig) -> dict[str, Any]:
    """What one study fixes: the seed policy and every setting a resume must match.

    {"seed_policy": {"first_seed", "seed_step", "planned", "max_launches"},
     "training": checkpoints.compatibility(cfg)}
    The seed itself is not among them (each launch has its own), nor the device or the
    checkpoint interval: the same rule as for resuming (checkpoints.FREE_KEYS).
    """
    return {
        "seed_policy": {
            "first_seed": study.FIRST_SEED,
            "seed_step": study.SEED_STEP,
            "planned": study.PLANNED,
            "max_launches": study.MAX_LAUNCHES,
        },
        "training": checkpoints.compatibility(cfg),
    }


def make_trainer(
    overrides: list[str],
    settings: dict[str, Any],
    run: Path | None = None,
    normalization_sha256: str | None = None,
    max_minutes: float | None = None,
) -> study.Trainer:
    """train(seed, out, resume): one fine-tuning run with `overrides` and seed=`seed`.

    The run's config is built again for every launch (the selected policy is looked up and
    its hashes checked each time), so it is compared with the study's `settings` first: a
    changed selection, normalization file or config raises StudyError before the run folder
    exists, and the runner stops.
    """

    def train(seed: int, out: Path, resume: Path | None) -> None:
        cfg, base = finetune.prepare(out, [*overrides, f"seed={seed}"], run, normalization_sha256)
        check_settings(study_settings(cfg), settings)
        finetune.run(cfg, out, base, max_minutes, False, resume)

    return train


def check_settings(current: dict[str, Any], frozen: dict[str, Any]) -> None:
    """StudyError naming what differs, if `current` is not the study's `frozen` settings."""
    changed = study.differences(frozen, current)
    if changed:
        raise study.StudyError(
            f"what would be trained differs from the study's settings: {', '.join(changed)}"
        )


def configure(
    folder: Path, overrides: list[str], run: Path | None, normalization_sha256: str | None
) -> tuple[dict[str, Any], int]:
    """(the study's settings, the planned iterations) of these overrides; n_envs checked."""
    probe = Path(folder) / "runs" / "settings"  # never created: only names the upstream logdir
    cfg, _ = finetune.prepare(probe, overrides, run, normalization_sha256)
    study.check_n_envs(int(cfg.env.n_envs))
    return study_settings(cfg), int(cfg.train.n_train_itr)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run_p = commands.add_parser("run", help="launch, continue and count runs")
    resolve_p = commands.add_parser("resolve", help="resolve a held launch")
    table_p = commands.add_parser("table", help="derive and write the table only")
    for p in (run_p, resolve_p, table_p):
        p.add_argument("study", type=Path)
    resolve_p.add_argument("launch", type=int)
    resolve_p.add_argument("resolution", choices=study.RESOLUTIONS)
    resolve_p.add_argument("--reason", required=True)
    run_p.add_argument("--max-minutes", type=float, default=None, help="per run")
    run_p.add_argument(
        "--launches", type=int, default=None, help="new launches this time (0: only continue)"
    )
    for p in (run_p, resolve_p, table_p):
        p.add_argument("overrides", nargs="*", help="config key=value overrides")
        p.add_argument("--run", type=Path, default=None, help="default: the selected policy")
        p.add_argument("--normalization-sha256", default=None, help="for runs before 0.3b")
    args = parser.parse_args(argv)

    if args.command == "run" and args.launches is not None and args.launches < 0:
        parser.error("--launches: 0 or more")
    settings, planned = configure(args.study, args.overrides, args.run, args.normalization_sha256)
    if args.command == "run":
        train = make_trainer(
            args.overrides, settings, args.run, args.normalization_sha256, args.max_minutes
        )

        def check() -> None:  # before each run is logged: still the study's training?
            again, _ = configure(args.study, args.overrides, args.run, args.normalization_sha256)
            check_settings(again, settings)

        study.run_study(
            args.study, settings, planned, train, check, args.launches, runs.code_revision
        )
    elif args.command == "resolve":
        row = study.resolve(
            args.study,
            args.launch,
            args.resolution,
            args.reason,
            planned,
            settings,
            settings["training"],
        )
        print(f"[study] launch {row.launch}: {row.status}: {row.reason}", flush=True)
    if not (Path(args.study) / "study.json").is_file():
        raise SystemExit(f"{args.study}: no study here (start one with `run`)")
    with study.study_lock(args.study):  # a table is never written while a runner writes one
        study.start_study(args.study, settings)  # only checks: the settings must be the study's
        table = study.derive_table(args.study, planned)
        study.write_table(args.study, table)
    print((Path(args.study) / "table.md").read_text(), end="")


if __name__ == "__main__":
    main()
