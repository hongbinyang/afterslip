"""The seed runner, end to end with a simulated trainer (milestone 1.6; design 8.2).

The simulated trainer writes what afterslip.upstream.finetune.run writes (a manifest,
checkpoints after each iteration, summary.json at the end) and behaves as a script says:
complete, crash, interrupt, diverge or vanish (killed: no summary).
"""

from __future__ import annotations

import fcntl
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from afterslip import checkpoints, study

pytestmark = pytest.mark.unit

ITERATIONS = 3
STEPS = 40
SETTINGS = {"config_sha256": "c" * 64, "base_policy_sha256": "a" * 64, "n_train_itr": ITERATIONS}
TRAINING = {"train": {"n_train_itr": ITERATIONS, "gamma": 0.999}}  # in every checkpoint


class Killed(BaseException):
    """The whole process dies: no summary, and the runner stops too (not an Exception).

    In-process, the runner's finally-blocks still run; a real SIGKILL would also leave the
    lock behind (tests that need it write one).
    """


class Trainer:
    """train(seed, run, resume) following a script: seed -> list of behaviours, one per call.

    "complete"      all iterations, summary "complete"
    "crash@k"       k iterations, then summary "failed" and RuntimeError
    "ctrl-c@k"      k iterations, then summary "interrupted" and KeyboardInterrupt
    "nan"           all iterations with NaN weights, summary "complete"
    "kill@k"        k iterations, no summary, then Killed (the runner dies as well)
    """

    def __init__(self, script: dict[int, list[str]]):
        self.script = {seed: list(steps) for seed, steps in script.items()}
        self.calls: list[tuple[int, str, str | None]] = []

    def __call__(self, seed: int, run: Path, resume: Path | None) -> None:
        behaviour = (
            self.script.get(seed, ["complete"]).pop(0) if self.script.get(seed) else "complete"
        )
        self.calls.append((seed, run.name, None if resume is None else resume.name))
        start = 0
        if resume is not None:
            start = torch.load(resume, weights_only=True)["completed_iterations"]
        kind, _, at = behaviour.partition("@")
        stop = int(at) if at else ITERATIONS
        run.mkdir(parents=True)
        (run / "manifest.json").write_text(json.dumps({"kind": "finetuning", "seed": seed}))
        for i in range(start + 1, max(stop, start) + 1):
            path = run / "checkpoints" / checkpoints.checkpoint_name(i * STEPS)
            path.parent.mkdir(exist_ok=True)
            value = float("nan") if kind == "nan" else 0.5
            torch.save(
                {
                    "format": checkpoints.FORMAT,
                    "final": False,
                    "completed_iterations": i,
                    "env_steps": i * STEPS,
                    "compatibility": TRAINING,
                    "model": {"w": torch.full((2,), value)},
                },
                path,
            )

        def summary(status: str, error: str | None = None) -> None:
            (run / "summary.json").write_text(json.dumps({"status": status, "error": error}))

        if kind in ("complete", "nan"):
            summary("complete")
        elif kind == "crash":
            summary("failed", "RuntimeError: simulated crash")
            raise RuntimeError("simulated crash")
        elif kind == "ctrl-c":
            summary("interrupted", "stopped by the user (Ctrl-C)")
            raise KeyboardInterrupt
        elif kind == "kill":
            raise Killed
        else:
            raise AssertionError(behaviour)


def seed(k: int) -> int:
    return study.seed_for(k)


def run(tmp_path: Path, trainer: Trainer) -> tuple[study.Table, study.Action]:
    return study.run_study(tmp_path, SETTINGS, ITERATIONS, trainer)


# --- next_action on its own -----------------------------------------------------------------


def row(k: int, status: str) -> study.LaunchRow:
    return study.LaunchRow(k, seed(k), [f"runs/{k}"], status)


def table(*statuses: str) -> study.Table:
    rows = [row(k, s) for k, s in enumerate(statuses)]
    done = sum(s == study.COMPLETED for s in statuses)
    failed = sum(s == study.FAILED for s in statuses)
    open_ = len(statuses) - done - failed
    shortfall = len(statuses) == 8 and open_ == 0 and done < 5
    return study.Table(rows, done, failed, open_, shortfall)


C, F, P, H = study.COMPLETED, study.FAILED, study.PAUSED, study.HELD


@pytest.mark.parametrize(
    ("statuses", "kind", "launch"),
    [
        ((), study.LAUNCH, 0),
        ((C, C), study.LAUNCH, 2),
        ((C, F, C, C, C), study.LAUNCH, 5),
        ((C, C, C, C, C), study.DONE, None),
        ((C, F, C, F, C, C, C), study.DONE, None),
        ((F, F, F, F, F, F, F, C), study.SHORTFALL, None),
        ((C, P, C), study.CONTINUE, 1),
        ((C, P, H), study.WAIT, 2),  # a held launch stops everything, even a continuation
        ((F, F, F, C, C, C, C, P), study.CONTINUE, 7),  # launch 8 continued before shortfall
    ],
)
def test_next_action(statuses, kind, launch):
    action = study.next_action(table(*statuses))
    assert (action.kind, action.launch) == (kind, launch)


def test_fresh_seeds_come_one_at_a_time():
    # Five launched, two failed: one more launch, not two at once.
    assert study.next_action(table(C, F, C, F, C)).launch == 5


# --- The product manager's three examples, end to end ----------------------------------------


def test_five_successes(tmp_path):
    trainer = Trainer({})
    found, action = run(tmp_path, trainer)
    assert action.kind == study.DONE
    assert [c[0] for c in trainer.calls] == [seed(k) for k in range(5)]
    assert (found.completed, found.failed, found.shortfall) == (5, 0, False)


def test_one_crash_then_a_successful_sixth_launch(tmp_path):
    trainer = Trainer({seed(2): ["crash@1"]})
    found, action = run(tmp_path, trainer)
    assert action.kind == study.DONE
    assert [c[0] for c in trainer.calls] == [seed(k) for k in range(6)]  # seed 2 never again
    assert found.rows[2].status == study.FAILED
    assert (found.completed, found.failed) == (5, 1)


def test_eight_launches_with_fewer_than_five_completions(tmp_path):
    trainer = Trainer({seed(k): ["crash@1"] for k in (0, 2, 4, 6)})
    found, action = run(tmp_path, trainer)
    assert action.kind == study.SHORTFALL
    assert len(trainer.calls) == 8
    assert (found.completed, found.failed, found.shortfall) == (4, 4, True)
    assert "shortfall" in (tmp_path / "table.md").read_text()
    assert json.loads((tmp_path / "table.json").read_text())["shortfall"] is True


def test_divergence_is_a_failure_and_a_fresh_seed_follows(tmp_path):
    found, _ = run(tmp_path, Trainer({seed(1): ["nan"]}))
    assert found.rows[1].reason.startswith("diverged")
    assert (len(found.rows), found.completed) == (6, 5)


# --- Pause and continue ------------------------------------------------------------------------


def test_ctrl_c_stops_the_invocation_and_the_next_one_continues_the_same_launch(tmp_path):
    trainer = Trainer({seed(1): ["ctrl-c@2"]})
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, trainer)
    assert [c[0] for c in trainer.calls] == [seed(0), seed(1)]  # nothing after Ctrl-C
    found, action = run(tmp_path, trainer)
    assert action.kind == study.DONE
    assert trainer.calls[2] == (seed(1), "01-301000-c1", "step_000000080.pt")
    assert found.rows[1].runs == ["runs/01-301000", "runs/01-301000-c1"]
    assert len(found.rows) == 5  # a continuation is not a launch


def test_a_killed_runner_is_rebuilt_and_its_run_held(tmp_path):
    trainer = Trainer({seed(1): ["kill@1"]})
    with pytest.raises(Killed):
        run(tmp_path, trainer)
    # A real SIGKILL runs no cleanup and leaves the lock, naming a process that is gone:
    (tmp_path / "lock").write_text("999999999\n")
    found, action = run(tmp_path, trainer)
    assert (action.kind, action.launch) == (study.WAIT, 1)
    assert len(trainer.calls) == 2  # nothing launched while a launch is held
    assert found.rows[1].status == study.HELD


def test_a_resolution_lets_the_runner_go_on(tmp_path):
    trainer = Trainer({seed(1): ["kill@1"]})
    with pytest.raises(Killed):
        run(tmp_path, trainer)
    study.append_event(
        tmp_path, {"event": "resolve", "launch": 1, "as": "continue", "reason": "power cut"}
    )
    found, action = run(tmp_path, trainer)
    assert action.kind == study.DONE
    assert trainer.calls[2] == (seed(1), "01-301000-c1", "step_000000040.pt")
    assert (len(found.rows), found.completed) == (5, 5)


def test_launch_eight_is_continued_before_a_shortfall(tmp_path):
    trainer = Trainer({**{seed(k): ["crash@1"] for k in (0, 2, 4)}, seed(7): ["ctrl-c@1"]})
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, trainer)
    found, action = run(tmp_path, trainer)
    assert action.kind == study.DONE  # launch 8 completed after all: 5 completions
    assert (len(found.rows), found.completed, found.shortfall) == (8, 5, False)


def test_running_twice_launches_nothing_new(tmp_path):
    trainer = Trainer({})
    run(tmp_path, trainer)
    run(tmp_path, trainer)
    assert len(trainer.calls) == 5


# --- The study folder ------------------------------------------------------------------------


def test_the_log_is_written_before_each_run_starts(tmp_path):
    seen = []

    def train(seed_, run_, resume):
        seen.append(len(study.read_log(tmp_path)))
        Trainer({})(seed_, run_, resume)

    run(tmp_path, train)  # type: ignore[arg-type]
    assert seen == [1, 2, 3, 4, 5]


def test_changed_settings_are_refused_before_anything_is_started(tmp_path):
    run(tmp_path, Trainer({seed(0): ["crash@1"]}))
    trainer = Trainer({})
    with pytest.raises(study.StudyError, match="n_train_itr"):
        study.run_study(tmp_path, {**SETTINGS, "n_train_itr": 4}, ITERATIONS, trainer)
    assert trainer.calls == []


def test_a_second_runner_is_refused_while_the_first_is_alive(tmp_path):
    with study.study_lock(tmp_path):
        with pytest.raises(study.StudyError, match=f"process {os.getpid()}"):
            with study.study_lock(tmp_path):
                pass
    with study.study_lock(tmp_path):  # released: free again
        pass


def test_the_lock_is_owned_from_the_first_instant(tmp_path):
    # A holder paused between creating the lock file and writing its process id: the file is
    # empty, but the operating system's lock is already held, so nobody else can enter.
    (tmp_path / "lock").touch()
    with open(tmp_path / "lock", "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(study.StudyError, match="in use by process unknown"):
            with study.study_lock(tmp_path):
                pass


def test_a_lock_file_without_a_holder_is_free_whatever_it_says(tmp_path):
    (tmp_path / "lock").write_text("999999999\n")  # left by a runner that is gone
    with study.study_lock(tmp_path):
        assert (tmp_path / "lock").read_text().strip() == str(os.getpid())


HOLD = """
import sys, time
from afterslip import study
with study.study_lock(sys.argv[1]):
    print("held", flush=True)
    time.sleep(60)
"""


def test_a_lock_held_by_a_killed_process_is_free(tmp_path):
    child = subprocess.Popen(
        [sys.executable, "-c", HOLD, str(tmp_path)], stdout=subprocess.PIPE, text=True
    )
    try:
        assert child.stdout is not None and child.stdout.readline().strip() == "held"
        with pytest.raises(study.StudyError, match=f"process {child.pid}"):
            with study.study_lock(tmp_path):
                pass
    finally:
        child.send_signal(signal.SIGKILL)  # no cleanup runs in the child
        child.wait()
    with study.study_lock(tmp_path):  # the kernel released it
        pass


def test_a_study_is_created_only_under_the_lock(tmp_path):
    with study.study_lock(tmp_path):  # another runner, starting the same study
        with pytest.raises(study.StudyError, match="in use"):
            run(tmp_path, Trainer({}))
    assert not (tmp_path / "study.json").exists()


def test_a_failed_check_stops_the_runner_before_anything_is_logged(tmp_path):
    def check():
        raise study.StudyError("another selected policy")

    with pytest.raises(study.StudyError, match="another selected policy"):
        study.run_study(tmp_path, SETTINGS, ITERATIONS, Trainer({}), check)
    assert not (tmp_path / "launches.jsonl").exists()


def test_a_trainer_that_refuses_to_start_stops_the_runner(tmp_path):
    def train(seed, out, resume):
        raise study.StudyError("not this study's training")

    with pytest.raises(study.StudyError, match="not this study"):
        study.run_study(tmp_path, SETTINGS, ITERATIONS, train)
    assert len(log_lines(tmp_path)) == 1  # one launch logged, nothing else started


# --- A limited number of launches per invocation ----------------------------------------------


def run_some(tmp_path: Path, trainer: Trainer, max_new: int) -> tuple[study.Table, study.Action]:
    return study.run_study(tmp_path, SETTINGS, ITERATIONS, trainer, max_new=max_new)


def test_three_sessions_of_one_two_and_two_launches(tmp_path):
    trainer = Trainer({})
    for max_new, launches in [(1, 1), (2, 3), (2, 5)]:
        result, action = run_some(tmp_path, trainer, max_new)
        assert len(result.rows) == result.completed == launches
    assert action.kind == study.DONE
    assert [c[0] for c in trainer.calls] == [seed(k) for k in range(5)]
    assert (tmp_path / "table.md").is_file()


def test_a_failed_launch_counts_toward_the_limit(tmp_path):
    trainer = Trainer({seed(0): ["crash@1"]})
    result, action = run_some(tmp_path, trainer, 1)
    assert (result.failed, len(result.rows)) == (1, 1)
    assert (action.kind, action.launch) == (study.LAUNCH, 1)  # not started


@pytest.mark.parametrize(("max_new", "launches"), [(0, 1), (1, 2)])
def test_a_continuation_does_not_count_toward_the_limit(tmp_path, max_new, launches):
    trainer = Trainer({seed(0): ["ctrl-c@1", "complete"]})
    with pytest.raises(KeyboardInterrupt):
        run_some(tmp_path, trainer, 1)
    result, _ = run_some(tmp_path, trainer, max_new)
    assert len(result.rows) == result.completed == launches
    assert len(result.rows[0].runs) == 2


def test_a_negative_limit_is_refused(tmp_path):
    with pytest.raises(ValueError, match="0 or more"):
        run_some(tmp_path / "study", Trainer({}), -1)
    assert not (tmp_path / "study").exists()


# --- One code version per study ----------------------------------------------------------------

CODE = {"commit": "1" * 40, "branch": "main", "modified": False, "reinflow_commit": "2" * 40}


def run_code(
    tmp_path: Path, trainer: Trainer, code: dict, max_new: int | None = 1
) -> tuple[study.Table, study.Action]:
    return study.run_study(
        tmp_path, SETTINGS, ITERATIONS, trainer, max_new=max_new, code=lambda: code
    )


def test_the_code_is_frozen_before_the_first_launch(tmp_path):
    run_code(tmp_path, Trainer({}), CODE)
    frozen = json.loads((tmp_path / "code.json").read_text())
    assert frozen == {"commit": CODE["commit"], "reinflow_commit": CODE["reinflow_commit"]}
    result, _ = run_code(tmp_path, Trainer({}), {**CODE, "branch": "renamed"})
    assert result.completed == 2  # the branch name is not part of the code


OTHER_CODE = [
    ({"commit": "3" * 40}, "commit 1{40} -> 3{40}"),
    ({"reinflow_commit": "3" * 40}, "reinflow_commit 2{40} -> 3{40}"),
    ({"modified": True}, "local changes"),
    ({"commit": None, "modified": None}, "cannot be read"),
]


@pytest.mark.parametrize(("change", "message"), OTHER_CODE)
def test_other_code_is_refused_before_a_launch_is_logged(tmp_path, change, message):
    run_code(tmp_path, Trainer({}), CODE)
    before = (tmp_path / "launches.jsonl").read_text()
    trainer = Trainer({})
    with pytest.raises(study.StudyError, match=message):
        run_code(tmp_path, trainer, {**CODE, **change})
    assert trainer.calls == [] and (tmp_path / "launches.jsonl").read_text() == before
    study.derive_table(tmp_path, ITERATIONS)  # the table can still be read


def test_other_code_is_refused_before_a_continuation_is_logged(tmp_path):
    with pytest.raises(KeyboardInterrupt):
        run_code(tmp_path, Trainer({seed(0): ["ctrl-c@1"]}), CODE)
    before = (tmp_path / "launches.jsonl").read_text()
    with pytest.raises(study.StudyError, match="not the study's"):
        run_code(tmp_path, Trainer({}), {**CODE, "commit": "3" * 40}, 0)
    assert (tmp_path / "launches.jsonl").read_text() == before


def test_code_changed_during_a_launch_stops_the_next_one(tmp_path):
    current = dict(CODE)

    def train(seed_: int, run_: Path, resume: Path | None) -> None:
        Trainer({})(seed_, run_, resume)
        current["commit"] = "3" * 40  # someone switches the branch meanwhile

    with pytest.raises(study.StudyError, match="not the study's"):
        study.run_study(tmp_path, SETTINGS, ITERATIONS, train, code=lambda: current)
    assert len(log_lines(tmp_path)) == 1


def test_a_new_study_is_not_created_from_modified_files(tmp_path):
    with pytest.raises(study.StudyError, match="local changes"):
        run_code(tmp_path, Trainer({}), {**CODE, "modified": True})
    assert not (tmp_path / "study.json").exists() and not (tmp_path / "code.json").exists()


def test_a_study_with_launches_but_no_frozen_code_is_refused(tmp_path):
    run_some(tmp_path, Trainer({}), 1)
    with pytest.raises(study.StudyError, match=r"no code\.json"):
        run_code(tmp_path, Trainer({}), CODE)


def test_appended_events_are_whole_lines(tmp_path):
    study.append_event(tmp_path, {"event": "launch", "launch": 0, "seed": seed(0), "run": "runs/a"})
    assert (tmp_path / "launches.jsonl").read_text().endswith("}\n")


# --- Resolving a held launch ------------------------------------------------------------------


def killed_study(tmp_path: Path, behaviour: str) -> Trainer:
    """A study whose launch 1 was killed as `behaviour` says ("kill@k"): launch 1 is held."""
    trainer = Trainer({seed(1): [behaviour]})
    with pytest.raises(Killed):
        run(tmp_path, trainer)
    return trainer


def log_lines(tmp_path: Path) -> list[str]:
    return (tmp_path / "launches.jsonl").read_text().splitlines()


def test_resolving_continue_resumes_the_same_launch(tmp_path):
    trainer = killed_study(tmp_path, "kill@1")
    row = study.resolve(tmp_path, 1, "continue", "power cut", ITERATIONS, SETTINGS)
    assert (row.status, row.reason) == (study.PAUSED, "resolved continue: power cut")
    _, action = run(tmp_path, trainer)
    assert action.kind == study.DONE
    assert trainer.calls[2] == (seed(1), "01-301000-c1", "step_000000040.pt")


def test_a_launch_without_a_checkpoint_can_only_be_resolved_failed(tmp_path):
    trainer = killed_study(tmp_path, "kill@0")
    for resolution in ("continue", "complete"):
        with pytest.raises(study.StudyError, match="cannot be resolved"):
            study.resolve(tmp_path, 1, resolution, "power cut", ITERATIONS, SETTINGS)
    assert len(log_lines(tmp_path)) == 2  # a refusal writes nothing
    assert (
        study.resolve(tmp_path, 1, "failed", "killed", ITERATIONS, SETTINGS).status == study.FAILED
    )
    found, action = run(tmp_path, trainer)
    assert action.kind == study.DONE
    assert (len(found.rows), found.completed, found.failed) == (6, 5, 1)  # a fresh seed


def test_resolving_complete_writes_a_reconciliation_and_keeps_the_record(tmp_path):
    killed_study(tmp_path, f"kill@{ITERATIONS}")  # killed after its final checkpoint
    row = study.resolve(tmp_path, 1, "complete", "killed after its last save", ITERATIONS, SETTINGS)
    assert row.status == study.COMPLETED
    folder = tmp_path / "runs" / "01-301000"
    assert not (folder / "summary.json").exists()  # the run's own record is left as it is
    reconciled = json.loads((folder / study.RECONCILED).read_text())
    assert reconciled["completed_iterations"] == ITERATIONS
    assert reconciled["checkpoint"] == "runs/01-301000/checkpoints/step_000000120.pt"
    assert reconciled["reason"] == "killed after its last save"


def test_complete_needs_a_final_checkpoint(tmp_path):
    killed_study(tmp_path, "kill@1")
    with pytest.raises(study.StudyError, match="no final checkpoint"):
        study.resolve(tmp_path, 1, "complete", "looks done", ITERATIONS, SETTINGS)
    assert not (tmp_path / "runs" / "01-301000" / study.RECONCILED).exists()


def test_only_a_held_launch_can_be_resolved(tmp_path):
    killed_study(tmp_path, "kill@1")
    with pytest.raises(study.StudyError, match="completed, not held"):
        study.resolve(tmp_path, 0, "failed", "changed my mind", ITERATIONS, SETTINGS)
    with pytest.raises(study.StudyError, match="no launch 5"):
        study.resolve(tmp_path, 5, "failed", "typo", ITERATIONS, SETTINGS)


@pytest.mark.parametrize(("resolution", "reason"), [("restart", "again"), ("failed", "  ")])
def test_a_resolution_needs_a_known_kind_and_a_reason(tmp_path, resolution, reason):
    killed_study(tmp_path, "kill@1")
    with pytest.raises(study.StudyError):
        study.resolve(tmp_path, 1, resolution, reason, ITERATIONS, SETTINGS)
    assert len(log_lines(tmp_path)) == 2


def test_a_running_study_cannot_be_resolved(tmp_path):
    killed_study(tmp_path, "kill@1")
    with study.study_lock(tmp_path):  # as if the runner were still at work
        with pytest.raises(study.StudyError, match="in use"):
            study.resolve(tmp_path, 1, "failed", "looks dead", ITERATIONS, SETTINGS)


def test_complete_needs_the_launch_s_own_training(tmp_path):
    killed_study(tmp_path, f"kill@{ITERATIONS}")
    other = {"train": {"n_train_itr": ITERATIONS, "gamma": 0.99}}
    with pytest.raises(study.StudyError, match="not this study's training"):
        study.resolve(tmp_path, 1, "complete", "killed late", ITERATIONS, SETTINGS, other)
    row = study.resolve(tmp_path, 1, "complete", "killed late", ITERATIONS, SETTINGS, TRAINING)
    assert row.status == study.COMPLETED


def test_complete_needs_the_launch_s_own_seed(tmp_path):
    killed_study(tmp_path, f"kill@{ITERATIONS}")
    manifest = tmp_path / "runs" / "01-301000" / "manifest.json"
    manifest.write_text(json.dumps({"kind": "finetuning", "seed": seed(2)}))  # copied in
    with pytest.raises(study.StudyError, match="not the launch's"):
        study.resolve(tmp_path, 1, "complete", "killed late", ITERATIONS, SETTINGS, TRAINING)


def test_a_replaced_checkpoint_no_longer_counts_as_resolved(tmp_path):
    killed_study(tmp_path, f"kill@{ITERATIONS}")
    study.resolve(tmp_path, 1, "complete", "killed late", ITERATIONS, SETTINGS, TRAINING)
    path = tmp_path / "runs" / "01-301000" / "checkpoints" / "step_000000120.pt"
    data = torch.load(path, weights_only=True)
    data["model"] = {"w": torch.full((2,), 0.25)}  # another final checkpoint, finite too
    torch.save(data, path)
    row = study.derive_table(tmp_path, ITERATIONS).rows[1]
    assert (row.status, "changed since it was resolved" in row.reason) == (study.HELD, True)


def test_resolving_needs_the_study_s_settings(tmp_path):
    killed_study(tmp_path, "kill@1")
    with pytest.raises(study.StudyError, match="n_train_itr"):
        study.resolve(tmp_path, 1, "failed", "killed", ITERATIONS, {**SETTINGS, "n_train_itr": 4})
