"""The seed table of a training-seed study, from hand-built run folders (milestone 1.6)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from afterslip import checkpoints, study
from afterslip.runs import file_sha256

pytestmark = pytest.mark.unit

PLANNED_ITERATIONS = 3
STEPS_PER_ITERATION = 40


# --- Hand-built run folders ----------------------------------------------------------------


def write_checkpoint(run: Path, iterations: int, weight: float = 0.5) -> Path:
    """A checkpoint after `iterations` iterations, named as fine-tuning names it."""
    env_steps = iterations * STEPS_PER_ITERATION
    path = run / "checkpoints" / checkpoints.checkpoint_name(env_steps, final=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "format": checkpoints.FORMAT,
        "final": False,  # named step_*: on a regular boundary, as a whole-budget run ends
        "completed_iterations": iterations,
        "env_steps": env_steps,
        "model": {"actor.weight": torch.full((2, 2), weight), "steps": torch.tensor(3)},
    }
    torch.save(data, path)
    return path


def make_run(
    study_dir: Path,
    name: str,
    status: str | None,
    iterations: int = 0,
    error: str | None = None,
    weight: float = 0.5,
) -> str:
    """A fine-tuning run folder: summary.json with `status` (None: no summary) and
    checkpoints after iterations 1 .. `iterations`. Returns its path relative to the study."""
    run = study_dir / "runs" / name
    run.mkdir(parents=True)
    (run / "manifest.json").write_text(json.dumps({"kind": "finetuning"}))
    for i in range(1, iterations + 1):
        write_checkpoint(run, i, weight)
    if status is not None:
        (run / "summary.json").write_text(json.dumps({"status": status, "error": error}))
    return f"runs/{name}"


def log(study_dir: Path, *events: dict) -> None:
    with open(study_dir / "launches.jsonl", "a") as f:
        for event in events:
            f.write(json.dumps(event) + "\n")


def resolved(study_dir: Path, k: int, resolution: str, reason: str) -> dict:
    """A "resolve" line as study.resolve writes it: "complete" names the latest checkpoint
    of launch k's run and its sha256."""
    event = {"event": "resolve", "launch": k, "as": resolution, "reason": reason}
    found = study.latest(study_dir / "runs" / f"{k:02d}-{study.seed_for(k)}")
    if resolution == "complete" and found is not None:
        path = found[0]
        event.update(
            checkpoint=str(path.relative_to(study_dir)), checkpoint_sha256=file_sha256(path)
        )
    return event


def launch(study_dir: Path, k: int, status: str | None, iterations: int = 0, **kw) -> None:
    run = make_run(study_dir, f"{k:02d}-{study.seed_for(k)}", status, iterations, **kw)
    log(study_dir, {"event": "launch", "launch": k, "seed": study.seed_for(k), "run": run})


def outcome(tmp_path: Path, status: str | None, iterations: int = 0, **kw) -> study.Outcome:
    run = make_run(tmp_path, "r", status, iterations, **kw)
    return study.run_outcome(tmp_path / run, PLANNED_ITERATIONS)


# --- Seeds ---------------------------------------------------------------------------------


def test_seeds_are_fixed_in_advance_and_far_apart():
    assert [study.seed_for(k) for k in range(8)] == [300_000 + 1_000 * k for k in range(8)]


@pytest.mark.parametrize("launch_number", [-1, 8])
def test_there_is_no_seed_outside_the_eight_launches(launch_number):
    with pytest.raises(ValueError, match="launches 0 to 7"):
        study.seed_for(launch_number)


@pytest.mark.parametrize("n_envs", [1, 10, 1_000])
def test_up_to_1000_environments_keep_launches_apart(n_envs):
    assert study.check_n_envs(n_envs) == n_envs


@pytest.mark.parametrize("n_envs", [0, 1_001])
def test_more_environments_would_reach_the_next_launchs_seeds(n_envs):
    with pytest.raises(ValueError, match="1 to 1000"):
        study.check_n_envs(n_envs)


# --- One run -------------------------------------------------------------------------------


def test_a_complete_run_with_finite_weights_completed(tmp_path):
    found = outcome(tmp_path, "complete", 3)
    assert (found.status, found.final) == (study.COMPLETED, True)


def test_a_complete_run_with_non_finite_weights_diverged(tmp_path):
    found = outcome(tmp_path, "complete", 3, weight=float("nan"))
    assert found.status == study.FAILED
    assert "diverged" in found.reason


def test_a_crash_failed_with_its_error(tmp_path):
    found = outcome(tmp_path, "failed", 1, error="RuntimeError: boom")
    assert (found.status, found.reason) == (study.FAILED, "RuntimeError: boom")


def test_a_time_limit_is_a_failure_as_the_run_record_says(tmp_path):
    found = outcome(tmp_path, "failed", 2, error="TimeLimitReached: time limit of 1 minutes")
    assert found.status == study.FAILED


def test_a_checkpoint_with_exactly_the_planned_iterations_is_final_whatever_its_name(tmp_path):
    found = outcome(tmp_path, "complete", 3)
    assert found.checkpoint is not None and found.checkpoint.name == "step_000000120.pt"
    assert found.final and found.status == study.COMPLETED


def test_a_checkpoint_beyond_the_planned_iterations_belongs_to_another_budget(tmp_path):
    run = tmp_path / make_run(tmp_path, "r", "complete", 4)
    with pytest.raises(study.StudyError, match="4 iterations, but this study plans 3"):
        study.run_outcome(run, PLANNED_ITERATIONS)


def test_an_interruption_with_a_non_final_checkpoint_is_paused_at_the_latest(tmp_path):
    found = outcome(tmp_path, "interrupted", 2, error="stopped by the user (Ctrl-C)")
    assert found.status == study.PAUSED
    assert found.checkpoint is not None and found.checkpoint.name == "step_000000080.pt"
    assert not found.final


def test_an_interruption_before_the_first_checkpoint_is_held(tmp_path):
    found = outcome(tmp_path, "interrupted", 0)
    assert (found.status, found.checkpoint) == (study.HELD, None)


def test_a_missing_summary_is_held_even_with_a_checkpoint(tmp_path):
    found = outcome(tmp_path, None, 2)
    assert found.status == study.HELD
    assert found.checkpoint is not None and not found.final


def test_a_final_checkpoint_without_a_summary_is_held_and_says_so(tmp_path):
    found = outcome(tmp_path, None, 3)
    assert (found.status, found.final) == (study.HELD, True)
    assert "final checkpoint" in found.reason


def test_a_partial_checkpoint_write_is_ignored(tmp_path):
    run = tmp_path / make_run(tmp_path, "r", "interrupted", 1)
    (run / "checkpoints" / "step_000000080.pt.tmp").write_bytes(b"partial")
    found = study.run_outcome(run, PLANNED_ITERATIONS)
    assert found.checkpoint is not None and found.checkpoint.name == "step_000000040.pt"


# --- The log -------------------------------------------------------------------------------


def test_no_log_is_an_empty_study(tmp_path):
    assert study.read_log(tmp_path) == []


def test_launches_must_come_in_order_with_their_own_seed(tmp_path):
    log(tmp_path, {"event": "launch", "launch": 1, "seed": 301_000, "run": "runs/a"})
    with pytest.raises(study.StudyError, match="expected 0"):
        study.read_log(tmp_path)


def test_a_launch_with_another_seed_is_refused(tmp_path):
    log(tmp_path, {"event": "launch", "launch": 0, "seed": 300_001, "run": "runs/a"})
    with pytest.raises(study.StudyError, match="seed 300001"):
        study.read_log(tmp_path)


def test_a_continuation_of_an_unknown_launch_is_refused(tmp_path):
    log(tmp_path, {"event": "continue", "launch": 0, "run": "runs/a"})
    with pytest.raises(study.StudyError, match="never launched"):
        study.read_log(tmp_path)


def test_a_run_folder_used_twice_is_refused(tmp_path):
    log(
        tmp_path,
        {"event": "launch", "launch": 0, "seed": 300_000, "run": "runs/a"},
        {"event": "continue", "launch": 0, "run": "runs/a"},
    )
    with pytest.raises(study.StudyError, match="used twice"):
        study.read_log(tmp_path)


def test_an_unknown_resolution_is_refused(tmp_path):
    log(
        tmp_path,
        {"event": "launch", "launch": 0, "seed": 300_000, "run": "runs/a"},
        {"event": "resolve", "launch": 0, "as": "restart", "reason": "x"},
    )
    with pytest.raises(study.StudyError, match="resolution 'restart'"):
        study.read_log(tmp_path)


def test_a_cut_last_line_is_refused_not_guessed(tmp_path):
    log(tmp_path, {"event": "launch", "launch": 0, "seed": 300_000, "run": "runs/a"})
    with open(tmp_path / "launches.jsonl", "a") as f:
        f.write('{"event": "launch", "lau')
    with pytest.raises(study.StudyError, match=":2: not a complete JSON line"):
        study.read_log(tmp_path)


# --- The table: the product manager's three examples, and the open cases -------------------


def test_five_successes(tmp_path):
    for k in range(5):
        launch(tmp_path, k, "complete", 3)
    table = study.derive_table(tmp_path, PLANNED_ITERATIONS)
    assert [r.seed for r in table.rows] == [300_000, 301_000, 302_000, 303_000, 304_000]
    assert (table.completed, table.failed, table.open, table.shortfall) == (5, 0, 0, False)


def test_one_crash_then_a_successful_sixth_launch(tmp_path):
    for k in range(5):
        launch(tmp_path, k, "failed" if k == 2 else "complete", 3 if k != 2 else 1, error="boom")
    launch(tmp_path, 5, "complete", 3)
    table = study.derive_table(tmp_path, PLANNED_ITERATIONS)
    assert [r.status for r in table.rows] == [study.COMPLETED] * 2 + [study.FAILED] + [
        study.COMPLETED
    ] * 3
    assert table.rows[2].reason == "boom"  # the failed run is kept, with its error
    assert (table.completed, table.failed, table.shortfall) == (5, 1, False)


def test_eight_launches_with_fewer_than_five_completions_is_a_shortfall(tmp_path):
    for k in range(8):
        launch(tmp_path, k, "complete" if k % 2 else "failed", 3 if k % 2 else 1)
    table = study.derive_table(tmp_path, PLANNED_ITERATIONS)
    assert (len(table.rows), table.completed, table.failed) == (8, 4, 4)
    assert table.shortfall


def test_no_shortfall_while_launch_eight_can_still_be_continued(tmp_path):
    for k in range(7):
        launch(tmp_path, k, "complete" if k % 2 else "failed", 3 if k % 2 else 1)
    launch(tmp_path, 7, "interrupted", 1)
    table = study.derive_table(tmp_path, PLANNED_ITERATIONS)
    assert (table.rows[7].status, table.open, table.shortfall) == (study.PAUSED, 1, False)


def test_a_continuation_is_the_same_launch_and_its_latest_run_decides(tmp_path):
    launch(tmp_path, 0, "interrupted", 1)
    log(
        tmp_path,
        {"event": "continue", "launch": 0, "run": make_run(tmp_path, "00-c1", "complete", 3)},
    )
    table = study.derive_table(tmp_path, PLANNED_ITERATIONS)
    assert len(table.rows) == 1
    assert table.rows[0].runs == ["runs/00-300000", "runs/00-c1"]
    assert table.rows[0].status == study.COMPLETED


def test_a_held_launch_stays_held_until_resolved(tmp_path):
    launch(tmp_path, 0, None, 1)
    assert study.derive_table(tmp_path, PLANNED_ITERATIONS).rows[0].status == study.HELD
    log(tmp_path, {"event": "resolve", "launch": 0, "as": "failed", "reason": "out of memory"})
    row = study.derive_table(tmp_path, PLANNED_ITERATIONS).rows[0]
    assert (row.status, row.reason) == (study.FAILED, "resolved failed: out of memory")


@pytest.mark.parametrize(
    ("resolution", "status"), [("continue", study.PAUSED), ("complete", study.COMPLETED)]
)
def test_a_resolution_decides_a_held_launch(tmp_path, resolution, status):
    launch(tmp_path, 0, None, 3 if resolution == "complete" else 1)
    log(tmp_path, resolved(tmp_path, 0, resolution, "power cut"))
    assert study.derive_table(tmp_path, PLANNED_ITERATIONS).rows[0].status == status


@pytest.mark.parametrize(("resolution", "iterations"), [("continue", 1), ("complete", 3)])
def test_a_resolution_whose_checkpoint_disappeared_is_held_again(tmp_path, resolution, iterations):
    launch(tmp_path, 0, None, iterations)
    log(tmp_path, resolved(tmp_path, 0, resolution, "power cut"))
    assert study.derive_table(tmp_path, PLANNED_ITERATIONS).rows[0].status != study.HELD
    for path in (tmp_path / "runs" / "00-300000" / "checkpoints").iterdir():
        path.unlink()
    row = study.derive_table(tmp_path, PLANNED_ITERATIONS).rows[0]
    assert row.status == study.HELD
    assert f"resolved {resolution}, but" in row.reason


def test_a_complete_resolution_needs_finite_weights(tmp_path):
    launch(tmp_path, 0, None, 3, weight=float("inf"))
    log(tmp_path, {"event": "resolve", "launch": 0, "as": "complete", "reason": "killed late"})
    assert study.derive_table(tmp_path, PLANNED_ITERATIONS).rows[0].status == study.HELD


def test_a_complete_resolution_rests_on_the_checkpoint_it_named(tmp_path):
    launch(tmp_path, 0, None, 3)
    log(tmp_path, resolved(tmp_path, 0, "complete", "killed late"))
    assert study.derive_table(tmp_path, PLANNED_ITERATIONS).rows[0].status == study.COMPLETED
    write_checkpoint(tmp_path / "runs" / "00-300000", 3, weight=0.25)  # another final, finite one
    row = study.derive_table(tmp_path, PLANNED_ITERATIONS).rows[0]
    assert row.status == study.HELD
    assert "changed since it was resolved" in row.reason


def test_a_complete_resolution_without_its_checkpoint_hash_is_not_trusted(tmp_path):
    launch(tmp_path, 0, None, 3)
    log(tmp_path, {"event": "resolve", "launch": 0, "as": "complete", "reason": "typed by hand"})
    row = study.derive_table(tmp_path, PLANNED_ITERATIONS).rows[0]
    assert (row.status, "no recorded checkpoint" in row.reason) == (study.HELD, True)


def test_a_continue_resolution_needs_a_non_final_checkpoint(tmp_path):
    launch(tmp_path, 0, None, 3)
    log(tmp_path, {"event": "resolve", "launch": 0, "as": "continue", "reason": "power cut"})
    assert study.derive_table(tmp_path, PLANNED_ITERATIONS).rows[0].status == study.HELD


def test_a_resolution_never_overrides_what_a_record_proves(tmp_path):
    launch(tmp_path, 0, "failed", 1, error="boom")
    log(tmp_path, {"event": "resolve", "launch": 0, "as": "complete", "reason": "wishful"})
    assert study.derive_table(tmp_path, PLANNED_ITERATIONS).rows[0].status == study.FAILED


def test_a_resolution_is_spent_by_the_next_run(tmp_path):
    launch(tmp_path, 0, None, 1)
    log(
        tmp_path,
        {"event": "resolve", "launch": 0, "as": "continue", "reason": "power cut"},
        {"event": "continue", "launch": 0, "run": make_run(tmp_path, "00-c1", None, 2)},
    )
    assert study.derive_table(tmp_path, PLANNED_ITERATIONS).rows[0].status == study.HELD


def test_the_table_is_the_same_every_time_it_is_derived(tmp_path):
    launch(tmp_path, 0, "complete", 3)
    launch(tmp_path, 1, "interrupted", 2)
    first = study.derive_table(tmp_path, PLANNED_ITERATIONS)
    assert study.derive_table(tmp_path, PLANNED_ITERATIONS) == first
