"""Training-seed studies: launch, keep and count fine-tuning runs by seed (milestone 1.6, FR-RL-07).

A study is one experiment (E1 in M1): one fixed fine-tuning config, trained once per training
seed. The rules (requirements FR-RL-07 and §10 M1; decided 2026-12-14, docs/design.md 8.2):

- launch k = 0, 1, ... uses the training seed FIRST_SEED + SEED_STEP * k, fixed in advance;
- PLANNED launches first; while fewer than PLANNED have completed, one fresh seed at a time,
  up to MAX_LAUNCHES; a run that crashed or diverged is kept and never replaced by its seed;
- a completed run counts whatever its success rate;
- a shortfall (fewer than PLANNED completed) is declared only when all MAX_LAUNCHES launches
  have ended.

The study folder:

    <study>/study.json        the fixed settings (written once, at the start)
    <study>/code.json         the code it runs with: commits, frozen before the first launch
    <study>/launches.jsonl    append-only log: one line per launch, continuation, resolution
    <study>/runs/<run>/       one fine-tuning run record per line "launch" or "continue"
    <study>/runs/<run>/reconciled.json   only in a run resolved "complete" (resolve)
    <study>/table.json, table.md   the table derived from the two above, rewritten each time

Nothing in the table is typed by hand: each launch's outcome is read from its run records
(run_outcome) and the log's resolutions (derive_table), so the table can always be rebuilt.
"""

from __future__ import annotations

import fcntl
import json
import os
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

import torch

from afterslip import checkpoints
from afterslip import seeds as seed_ranges
from afterslip.runs import file_sha256

FIRST_SEED = 300_000  # the first training seed (docs/seeds.md)
SEED_STEP = 1_000  # seeds of two launches are this far apart; n_envs may not exceed it
PLANNED = 5  # launches at the start, and completions wanted (FR-EVAL-03)
MAX_LAUNCHES = 8  # §10 M1

# Outcomes of one run (run_outcome) and of one launch (derive_table).
COMPLETED = "completed"  # finished all iterations with finite weights: counts
FAILED = "failed"  # crashed, timed out or diverged: kept, never re-run
PAUSED = "paused"  # interrupted with a non-final checkpoint: continued on the next start
HELD = "held"  # the record proves none of the above: waits for a resolution
TERMINAL = (COMPLETED, FAILED)

# Resolutions of a held launch (the log's "resolve" lines).
RESOLUTIONS = ("continue", "failed", "complete")


class StudyError(RuntimeError):
    """The study folder or its log is not what this code wrote."""


@dataclass(frozen=True)
class Outcome:
    """What one run's record proves.

    status       COMPLETED, FAILED, PAUSED or HELD
    reason       one line for the table, e.g. "RuntimeError: ..." or "no summary.json"
    checkpoint   PAUSED: the checkpoint to continue from; HELD: the latest complete
                 checkpoint if there is one (what a resolution may use); otherwise None
    final        True if `checkpoint` holds exactly the planned iterations
    finite       True if `checkpoint`'s weights are all finite (False without a checkpoint)
    """

    status: str
    reason: str
    checkpoint: Path | None = None
    final: bool = False
    finite: bool = False


@dataclass
class LaunchRow:
    """One launch: its seed, its run folders in order, and where it stands."""

    launch: int
    seed: int
    runs: list[str] = field(default_factory=list)  # relative to the study folder
    status: str = HELD
    reason: str = ""
    resolutions: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class Table:
    rows: list[LaunchRow]
    completed: int
    failed: int
    open: int  # launches neither completed nor failed (paused or held)
    shortfall: bool  # MAX_LAUNCHES launches ended with fewer than PLANNED completed


# --- Seeds ------------------------------------------------------------------------------------


def seed_for(launch: int) -> int:
    """The training seed of launch `launch` (0-based): FIRST_SEED + SEED_STEP * launch.

    ValueError (message containing "launches 0 to 7") outside 0 .. MAX_LAUNCHES - 1.
    """
    if not 0 <= launch < MAX_LAUNCHES:
        raise ValueError(f"launch {launch}: a study has launches 0 to {MAX_LAUNCHES - 1}")
    return FIRST_SEED + SEED_STEP * launch


def check_n_envs(n_envs: int) -> int:
    """`n_envs` if 1 <= n_envs <= SEED_STEP; ValueError (message containing "1 to 1000").

    A run seeds its environments seed, seed + 1, ..., seed + n_envs - 1 (docs/seeds.md), so
    with more than SEED_STEP environments one launch would use the next launch's seeds.
    """
    if not 1 <= n_envs <= SEED_STEP:
        raise ValueError(
            f"n_envs={n_envs}: a run seeds its environments seed ... seed + n_envs - 1, "
            f"so it must be 1 to {SEED_STEP} to stay clear of the next launch's seeds"
        )
    last = seed_for(MAX_LAUNCHES - 1) + n_envs - 1
    assert last in seed_ranges.TRAINING
    return n_envs


# --- One run -----------------------------------------------------------------------------------


def latest(run: Path) -> tuple[Path, dict[str, Any]] | None:
    """(path, contents) of the run's latest complete checkpoint; None if it has none.

    checkpoints.latest_checkpoint ignores a partial "….pt.tmp" left by a hard kill, so the
    result is always a whole file. Read with weights_only=True, as everywhere in the project.
    """
    folder = Path(run) / "checkpoints"
    if not folder.is_dir():
        return None
    try:
        path = checkpoints.latest_checkpoint(folder)
    except FileNotFoundError:
        return None
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("format") != checkpoints.FORMAT:
        raise StudyError(f"{path}: checkpoint format {data.get('format')!r}")
    return path, data


def finite_weights(data: dict[str, Any]) -> bool:
    """True if every floating-point tensor in the checkpoint's "model" is finite.

    Integer tensors (step counters) are skipped: they cannot be NaN, and torch.isfinite on
    them is pointless.
    """
    return all(
        bool(torch.isfinite(t).all()) for t in data["model"].values() if t.is_floating_point()
    )


def run_outcome(run: Path, planned_iterations: int) -> Outcome:
    """What one run folder's record proves (decision D2; docs/design.md 8.2).

    | record                                                   | status    | reason        |
    |----------------------------------------------------------|-----------|---------------|
    | no summary.json                                          | HELD      | see below     |
    | "failed" (a crash, or TimeLimitReached)                  | FAILED    | its "error"   |
    | "complete", final checkpoint, finite weights             | COMPLETED | ""            |
    | "complete", final checkpoint, non-finite weights         | FAILED    | "diverged: …" |
    | "complete" without a final checkpoint                    | HELD      |               |
    | "interrupted", latest checkpoint not final               | PAUSED    | its "error"   |
    | "interrupted", no checkpoint, or the final one           | HELD      |               |
    | any other status                                         | HELD      |               |

    A checkpoint is final when its "completed_iterations" == planned_iterations, whatever
    its file name (a run whose budget ends on a regular boundary writes no final_step_*
    file) and whatever its "final" flag. More iterations than planned is another budget:
    StudyError (message "<n> iterations, but this study plans <m>"). Every Outcome carries
    the latest checkpoint (or None), whether it is final and whether its weights are
    finite, whatever the status: a resolution of a HELD launch needs them (supports). No
    summary.json with a final checkpoint has a reason containing "final checkpoint".
    """
    run = Path(run)
    found = latest(run)
    checkpoint, data = found if found else (None, None)
    final, finite = False, False
    if data is not None:
        done = data["completed_iterations"]
        if done > planned_iterations:
            raise StudyError(
                f"{checkpoint}: {done} iterations, but this study plans {planned_iterations}"
            )
        final, finite = done == planned_iterations, finite_weights(data)
    summary_path = run / "summary.json"
    if not summary_path.is_file():
        reason = "no summary.json: still running, killed or crashed; the record cannot tell"
        if final:
            reason = "a final checkpoint but no summary.json"
        return Outcome(HELD, reason, checkpoint, final, finite)
    summary = json.loads(summary_path.read_text())
    status = summary.get("status")
    if status == "failed":
        return Outcome(FAILED, str(summary.get("error")), checkpoint, final, finite)
    if status == "complete":
        if not final:
            return Outcome(HELD, "complete, but no final checkpoint", checkpoint, final, finite)
        if not finite:
            return Outcome(
                FAILED,
                "diverged: non-finite weights in the final checkpoint",
                checkpoint,
                True,
                False,
            )
        return Outcome(COMPLETED, "", checkpoint, True, True)
    if status == "interrupted":
        if checkpoint is None:
            return Outcome(HELD, "interrupted before its first checkpoint")
        if final:
            return Outcome(HELD, "interrupted after its final checkpoint", checkpoint, True, finite)
        return Outcome(PAUSED, str(summary.get("error")), checkpoint, False, finite)
    return Outcome(HELD, f"unknown status {status!r}", checkpoint, final, finite)


def supports(outcome: Outcome, resolution: str) -> str | None:
    """None if `outcome`'s evidence still supports `resolution`; otherwise why not.

    "continue" needs a checkpoint that is not final ("no non-final checkpoint to continue
    from"); "complete" needs a final checkpoint with finite weights ("no final checkpoint
    with finite weights"); "failed" needs nothing.
    """
    if resolution == "continue" and (outcome.checkpoint is None or outcome.final):
        return "no non-final checkpoint to continue from"
    if resolution == "complete" and not (outcome.final and outcome.finite):
        return "no final checkpoint with finite weights"
    return None


# --- The log -----------------------------------------------------------------------------------


def read_log(study: Path) -> list[dict[str, Any]]:
    """The events of <study>/launches.jsonl, in order; [] if there is no log yet.

    Each line is one JSON object:

        {"event": "launch",   "launch": k, "seed": seed_for(k), "run": "runs/<name>"}
        {"event": "continue", "launch": k, "run": "runs/<name>", "checkpoint": "<path>"}
        {"event": "resolve",  "launch": k, "as": one of RESOLUTIONS, "reason": "<text>"}

    StudyError, naming the file and line ("<path>:<n>: ..."), if:
      - a line is not complete JSON ("not a complete JSON line"; a runner killed while
        appending leaves a cut last line, and the log is never guessed around);
      - launches are not 0, 1, 2, … in order ("expected <n>"), or a launch's seed is not
        seed_for(k) ("seed <s>");
      - a "continue" or "resolve" names a launch not launched before ("never launched");
      - a resolution is not in RESOLUTIONS ("resolution '<as>'");
      - a run folder appears in two "launch"/"continue" lines ("used twice");
      - the event is unknown ("unknown event").
    """
    path = Path(study) / "launches.jsonl"
    if not path.is_file():
        return []
    events: list[dict[str, Any]] = []
    launched: list[int] = []
    runs: set[str] = set()
    for number, line in enumerate(path.read_text().splitlines(), 1):
        try:
            event = json.loads(line)
        except json.JSONDecodeError as exc:
            # A runner killed while appending leaves a cut last line; never guessed around.
            raise StudyError(f"{path}:{number}: not a complete JSON line") from exc
        kind, launch = event.get("event"), event.get("launch")
        if kind == "launch":
            if launch != len(launched):
                raise StudyError(f"{path}:{number}: launch {launch}, expected {len(launched)}")
            if event.get("seed") != seed_for(launch):
                raise StudyError(f"{path}:{number}: seed {event.get('seed')} for launch {launch}")
            launched.append(launch)
        elif kind in ("continue", "resolve"):
            if launch not in launched:
                raise StudyError(f"{path}:{number}: {kind} of launch {launch}, never launched")
            if kind == "resolve" and event.get("as") not in RESOLUTIONS:
                raise StudyError(f"{path}:{number}: resolution {event.get('as')!r}")
        else:
            raise StudyError(f"{path}:{number}: unknown event {kind!r}")
        if kind in ("launch", "continue"):
            if event.get("run") in runs:
                raise StudyError(f"{path}:{number}: run folder {event.get('run')} used twice")
            runs.add(event["run"])
        events.append(event)
    return events


# --- The table ---------------------------------------------------------------------------------


def derive_table(study: Path, planned_iterations: int) -> Table:
    """The study's table, from its log and its run folders only.

    - one LaunchRow per "launch" event, in launch order, with every run folder of the launch
      ("launch" then each "continue") in `runs`;
    - a "resolve" event is added to its launch's `resolutions`; a "continue" starts a new
      run, so the launch's earlier resolutions are spent (cleared);
    - status and reason: run_outcome of the launch's latest run. Only if that is HELD and
      the launch has a resolution does the last resolution decide, and only if the files
      still support it (supports): "continue" -> PAUSED, "failed" -> FAILED, "complete" ->
      COMPLETED, with reason "resolved <as>: <reason>"; "complete" also only while its
      checkpoint is the one it named, unchanged (still_reconciled). If not, the launch
      stays HELD with reason "resolved <as>, but <why not> now; <run_outcome's reason>";
    - completed, failed: counts; open: the rest (paused or held);
    - shortfall: MAX_LAUNCHES launches, none open, and fewer than PLANNED completed.
    """
    study = Path(study)
    rows: dict[int, LaunchRow] = {}
    for event in read_log(study):
        kind, launch = event["event"], event["launch"]
        if kind == "launch":
            rows[launch] = LaunchRow(launch, event["seed"], [event["run"]])
        elif kind == "continue":
            rows[launch].runs.append(event["run"])
            rows[launch].resolutions = []  # a new run: earlier resolutions are spent
        else:
            rows[launch].resolutions.append(event)
    for row in rows.values():
        outcome = run_outcome(study / row.runs[-1], planned_iterations)
        row.status, row.reason = outcome.status, outcome.reason
        if row.status == HELD and row.resolutions:
            last = row.resolutions[-1]
            missing = supports(outcome, last["as"])
            if missing is None and last["as"] == "complete":
                missing = still_reconciled(study, outcome, last)
            if missing is not None:
                row.reason = f"resolved {last['as']}, but {missing} now; {row.reason}"
                continue
            row.status = {"continue": PAUSED, "failed": FAILED, "complete": COMPLETED}[last["as"]]
            row.reason = f"resolved {last['as']}: {last['reason']}"
    ordered = [rows[k] for k in sorted(rows)]
    completed = sum(r.status == COMPLETED for r in ordered)
    failed = sum(r.status == FAILED for r in ordered)
    open_ = len(ordered) - completed - failed
    shortfall = len(ordered) == MAX_LAUNCHES and open_ == 0 and completed < PLANNED
    return Table(ordered, completed, failed, open_, shortfall)


# --- The next action ---------------------------------------------------------------------------

LAUNCH, CONTINUE, DONE, SHORTFALL, WAIT = "launch", "continue", "done", "shortfall", "held"


@dataclass(frozen=True)
class Action:
    """What the runner does next.

    kind     LAUNCH (a fresh seed), CONTINUE (a paused launch), DONE (PLANNED completed),
             SHORTFALL (MAX_LAUNCHES ended, fewer than PLANNED completed) or WAIT (a held
             launch needs a person's resolution; nothing is started)
    launch   the launch concerned (LAUNCH, CONTINUE, WAIT); None otherwise
    reason   one line for the console
    """

    kind: str
    launch: int | None = None
    reason: str = ""


def next_action(table: Table) -> Action:
    """The one thing the runner does next, in this order of precedence:

    1. a HELD launch (the first)       -> WAIT on it; its reason. Nothing else may start
                                          while a person's decision is missing.
    2. a PAUSED launch (the first)     -> CONTINUE it; its reason.
    3. PLANNED or more completed       -> DONE.
    4. fewer than PLANNED launches     -> LAUNCH the next number (len(table.rows)).
    5. fewer than MAX_LAUNCHES         -> LAUNCH the next number: one fresh seed.
    6. otherwise                       -> SHORTFALL.

    The reason strings are free text for the console; the tests check kind and launch only.
    """
    held = [r for r in table.rows if r.status == HELD]
    if held:
        return Action(WAIT, held[0].launch, held[0].reason)
    paused = [r for r in table.rows if r.status == PAUSED]
    if paused:
        return Action(CONTINUE, paused[0].launch, paused[0].reason)
    launches = len(table.rows)
    if table.completed >= PLANNED:
        return Action(DONE, None, f"{table.completed} completed in {launches} launches")
    if launches < PLANNED:
        return Action(LAUNCH, launches, f"launch {launches + 1} of the first {PLANNED}")
    if launches < MAX_LAUNCHES:
        return Action(LAUNCH, launches, f"{table.completed} of {PLANNED} completed: a fresh seed")
    return Action(
        SHORTFALL, None, f"{table.completed} completed in {MAX_LAUNCHES} launches: for review"
    )


# --- The study folder --------------------------------------------------------------------------


def append_event(study: Path, event: dict[str, Any]) -> None:
    """Append `event` as one JSON line to <study>/launches.jsonl, on disk before returning."""
    with open(Path(study) / "launches.jsonl", "a") as f:
        f.write(json.dumps(event) + "\n")
        f.flush()
        os.fsync(f.fileno())


@contextmanager
def study_lock(study: Path) -> Iterator[None]:
    """Hold the study's lock while the block runs; StudyError if another process holds it.

    The lock is the operating system's exclusive lock (flock) on <study>/lock, a file that is
    created once and never removed. The kernel releases it when the holder closes the file or
    dies, even by SIGKILL or a power loss, so there is no stale lock to take over and no
    window between creating the file and owning it. The file holds the holder's process id,
    for the message only: "<study> is in use by process <pid>". Creates the study folder.
    macOS and Linux (fcntl); not on network file systems, where flock may not be shared.
    """
    study = Path(study)
    study.mkdir(parents=True, exist_ok=True)
    with open(study / "lock", "a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            f.seek(0)
            holder = f.read().strip() or "unknown"
            raise StudyError(f"{study} is in use by process {holder}") from None
        try:
            f.seek(0)
            f.truncate()
            f.write(f"{os.getpid()}\n")
            f.flush()
            yield
        finally:
            f.seek(0)
            f.truncate()
            fcntl.flock(f, fcntl.LOCK_UN)


def differences(recorded: dict[str, Any], settings: dict[str, Any]) -> list[str]:
    """The top-level keys whose values differ, sorted; `settings` compared as JSON stores it
    (json.loads(json.dumps(...)): tuples become lists, keys become strings). A key on one
    side only differs too."""
    wanted = json.loads(json.dumps(settings))
    return sorted(
        k
        for k in set(recorded) | set(wanted)
        if k not in recorded or k not in wanted or recorded[k] != wanted[k]
    )


def start_study(study: Path, settings: dict[str, Any]) -> None:
    """Create the study with `settings` in <study>/study.json, or check that they match.

    - No study.json: create the folder if needed and write the settings (indent=2).
    - study.json exists: compare with `settings` as JSON would store them
      (json.loads(json.dumps(settings)): tuples become lists, keys become strings). Equal:
      return. Different: StudyError naming the keys that differ, sorted and joined with
      ", " (e.g. "...: settings differ from the study's: n_train_itr").
    """
    study = Path(study)
    path = study / "study.json"
    if path.is_file():
        changed = differences(json.loads(path.read_text()), settings)
        if changed:
            raise StudyError(f"{study}: settings differ from the study's: {', '.join(changed)}")
        return
    study.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(settings, indent=2) + "\n")


CODE_KEYS = ("commit", "reinflow_commit")  # of runs.code_revision: what a study freezes


def check_code(study: Path, revision: dict[str, Any]) -> None:
    """Freeze the study's code in <study>/code.json, or check that `revision` is that code.

    revision: runs.code_revision(), the checkout as it is now. Every launch of a study must
    run the same code, so before each launch and continuation:
    - a commit that cannot be read, or tracked files with local changes: StudyError;
    - no code.json and nothing launched yet: write the CODE_KEYS of `revision`;
    - no code.json but launches in the log: StudyError (their code is not known to be this);
    - code.json: StudyError if a commit differs.
    Looking at a study's table or resolving a launch does not need the same code.
    """
    study = Path(study)
    code = {key: revision.get(key) for key in CODE_KEYS}
    if None in code.values() or revision.get("modified") is None:
        raise StudyError("the code's commit cannot be read (does `git status` work here?)")
    if revision["modified"]:
        raise StudyError(
            "tracked files have local changes (see `git status`): a study trains only from a commit"
        )
    path = study / "code.json"
    if path.is_file():
        frozen = json.loads(path.read_text())
        changed = [
            f"{k} {frozen.get(k)} -> {code[k]}" for k in CODE_KEYS if frozen.get(k) != code[k]
        ]
        if changed:
            raise StudyError(
                f"{study}: the code is not the study's: {'; '.join(changed)}. "
                "Check out the study's commit to go on"
            )
        return
    if (study / "launches.jsonl").is_file():
        raise StudyError(f"{study}: it has launches but no code.json naming their code")
    path.write_text(json.dumps(code, indent=2) + "\n")


# --- The runner --------------------------------------------------------------------------------

# train(seed, run_folder, resume_checkpoint_or_None): one fine-tuning run into run_folder.
Trainer = Callable[[int, Path, Optional[Path]], None]


def run_name(launch: int, runs_so_far: int) -> str:
    """ "02-302000" for a launch's first run; "02-302000-c1", "-c2", … for continuations."""
    name = f"{launch:02d}-{seed_for(launch)}"
    return name if runs_so_far == 0 else f"{name}-c{runs_so_far}"


def run_study(
    study: Path,
    settings: dict[str, Any],
    planned_iterations: int,
    train: Trainer,
    check: Callable[[], None] | None = None,
    max_new: int | None = None,
    code: Callable[[], dict[str, Any]] | None = None,
) -> tuple[Table, Action]:
    """Run the study until it is DONE, has a SHORTFALL, must WAIT, or has started `max_new`
    new launches; return the last table and action.

    max_new: how many new launches this invocation may start, whatever their outcome; None
    is no limit. A continuation keeps its launch's slot and does not count, so 0 only
    finishes a paused launch. The returned action is then the LAUNCH that was not started.
    code: reads the checkout's revision (runs.code_revision) for check_code; None skips it.

    with study_lock(study):                      (initialization included: two runners
                                                  can never both create or check a study)
    1. start_study(study, settings)              (a refusal starts nothing; a new study
                                                  first freezes its code, check_code)
    2. loop
         table = derive_table(...); action = next_action(table)
         print one line: f"[study] {action.kind}: {action.reason}"
         not LAUNCH or CONTINUE -> leave the loop
         LAUNCH, but max_new reached -> leave the loop
         check_code(study, code()), then check(), if given, before anything is logged: they
           raise if the code, or what the next run would train, no longer matches the study
           (e.g. another selected policy); nothing is logged and the runner stops
         LAUNCH:   run = "runs/" + run_name(launch, 0); append the "launch" event;
                   resume = None
         CONTINUE: the launch's row; resume = the path of latest(study / row.runs[-1]);
                   run = "runs/" + run_name(launch, len(row.runs)); append the "continue"
                   event with "checkpoint": resume relative to the study, as a string
         train(seed_for(launch), study / run, resume)
           a StudyError: the run did not start; stop (raise)
           any other Exception: print it and go on (the run recorded it; derive_table reads it)
           KeyboardInterrupt (Ctrl-C) is not an Exception: it ends the whole invocation
    3. write_table(study, table) and return (table, action)
    """
    study = Path(study)
    if max_new is not None and max_new < 0:
        raise ValueError(f"max_new={max_new}: 0 or more")
    started = 0
    with study_lock(study):
        if code is not None and not (study / "study.json").is_file():
            check_code(study, code())
        start_study(study, settings)
        while True:
            table = derive_table(study, planned_iterations)
            action = next_action(table)
            print(f"[study] {action.kind}: {action.reason}", flush=True)
            if action.kind not in (LAUNCH, CONTINUE):
                break
            assert action.launch is not None
            if action.kind == LAUNCH and max_new is not None and started >= max_new:
                print(f"[study] stop: {started} new launch(es) this time, as asked", flush=True)
                break
            if code is not None:
                check_code(study, code())
            if check is not None:
                check()
            seed = seed_for(action.launch)
            if action.kind == LAUNCH:
                run = f"runs/{run_name(action.launch, 0)}"
                append_event(
                    study, {"event": "launch", "launch": action.launch, "seed": seed, "run": run}
                )
                resume = None
                started += 1
            else:
                row = table.rows[action.launch]
                found = latest(study / row.runs[-1])
                assert found is not None
                resume = found[0]
                run = f"runs/{run_name(action.launch, len(row.runs))}"
                append_event(
                    study,
                    {
                        "event": "continue",
                        "launch": action.launch,
                        "run": run,
                        "checkpoint": str(resume.relative_to(study)),
                    },
                )
            try:
                train(seed, study / run, resume)
            except StudyError:
                raise
            except Exception as exc:  # recorded by the run itself; derive_table reads it
                print(f"[study] {run}: {type(exc).__name__}: {exc}", flush=True)
        write_table(study, table)
    return table, action


# --- Resolving a held launch -------------------------------------------------------------------

RECONCILED = "reconciled.json"  # in a run folder resolved "complete" (design 8.2)


def resolve(
    study: Path,
    launch: int,
    resolution: str,
    reason: str,
    planned_iterations: int,
    settings: dict[str, Any],
    compatibility: dict[str, Any] | None = None,
) -> LaunchRow:
    """Resolve the held launch `launch` as `resolution`, for `reason`; return its new row.

    Under the study lock (a running runner refuses it; a running job is never resolved):
    `settings` must be the study's (start_study; there must be a study.json); the launch
    must exist and be HELD; `resolution` must be one of RESOLUTIONS, `reason` non-empty,
    and the files must support it now (supports). "complete" also needs the launch's own
    evidence: the run's manifest names the launch's seed, and the checkpoint's recorded
    compatibility equals `compatibility` (the study's training settings; None skips that
    check). It writes RECONCILED into the latest run folder, leaving the run's own record
    as it is, and its "resolve" line names the checkpoint and its sha256, which
    derive_table checks every time (still_reconciled). The "resolve" line is appended last.
    StudyError otherwise, and nothing is written.
    """
    study = Path(study)
    if resolution not in RESOLUTIONS:
        raise StudyError(f"resolution {resolution!r}: one of {', '.join(RESOLUTIONS)}")
    if not reason.strip():
        raise StudyError("a resolution needs a reason")
    with study_lock(study):
        if not (study / "study.json").is_file():
            raise StudyError(f"{study}: no study here")
        start_study(study, settings)  # only checks: the study exists
        rows = derive_table(study, planned_iterations).rows
        if not 0 <= launch < len(rows):
            raise StudyError(f"{study}: no launch {launch}")
        row = rows[launch]
        if row.status != HELD:
            raise StudyError(f"launch {launch} is {row.status}, not held: nothing to resolve")
        run = study / row.runs[-1]
        outcome = run_outcome(run, planned_iterations)
        missing = supports(outcome, resolution)
        if missing is not None:
            raise StudyError(f"launch {launch} cannot be resolved {resolution}: {missing}")
        event: dict[str, Any] = {
            "event": "resolve",
            "launch": launch,
            "as": resolution,
            "reason": reason,
        }
        if resolution == "complete":
            found = latest(run)
            assert found is not None  # supports() checked a final checkpoint
            path, data = found
            check_provenance(run, row.seed, data, compatibility)
            sha = file_sha256(path)
            event.update(checkpoint=str(path.relative_to(study)), checkpoint_sha256=sha)
            reconciled = {
                "launch": launch,
                "run": row.runs[-1],
                "reason": reason,
                "checkpoint": event["checkpoint"],
                "checkpoint_sha256": sha,
                "completed_iterations": data["completed_iterations"],
                "env_steps": data["env_steps"],
                "note": "counted as completed from its final checkpoint: the run wrote no "
                "summary.json, so its summary is reconstructed and its per-iteration timings "
                "are lost",
            }
            (run / RECONCILED).write_text(json.dumps(reconciled, indent=2) + "\n")
        append_event(study, event)
        return derive_table(study, planned_iterations).rows[launch]


def check_provenance(
    run: Path, seed: int, data: dict[str, Any], compatibility: dict[str, Any] | None
) -> None:
    """StudyError unless `run` trained with `seed` and, if given, these training settings.

    The run's manifest.json must record `seed`; the checkpoint's "compatibility" entry (what
    fine-tuning saves, checkpoints.compatibility) must equal `compatibility`.
    """
    manifest = Path(run) / "manifest.json"
    recorded = json.loads(manifest.read_text()).get("seed") if manifest.is_file() else None
    if recorded != seed:
        raise StudyError(f"{run}: its manifest records seed {recorded}, not the launch's {seed}")
    if compatibility is not None:
        try:
            checkpoints.check_compatible(data.get("compatibility", {}), compatibility)
        except ValueError as exc:
            raise StudyError(f"{run}: not this study's training: {exc}") from None


def still_reconciled(study: Path, outcome: Outcome, event: dict[str, Any]) -> str | None:
    """None if a "complete" resolution still rests on the checkpoint it named; otherwise why.

    The run's latest checkpoint must be the one the "resolve" line names, with the same
    sha256: a checkpoint replaced by another (even a final, finite one) is not what was
    resolved.
    """
    named, sha = event.get("checkpoint"), event.get("checkpoint_sha256")
    if outcome.checkpoint is None or named is None or sha is None:
        return "no recorded checkpoint"
    if str(outcome.checkpoint.relative_to(study)) != named:
        return f"its latest checkpoint is no longer {named}"
    if file_sha256(outcome.checkpoint) != sha:
        return f"{named} changed since it was resolved"
    return None


def write_table(study: Path, table: Table) -> None:
    """table.json (for code: the M1 report reads it) and table.md (for people)."""
    rows = [asdict(r) for r in table.rows]
    summary = {
        "launches": len(table.rows),
        "completed": table.completed,
        "failed": table.failed,
        "open": table.open,
        "shortfall": table.shortfall,
        "rows": rows,
    }
    (Path(study) / "table.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = [
        "| launch | seed | runs | status | reason |",
        "|---|---|---|---|---|",
        *(
            f"| {r.launch} | {r.seed} | {', '.join(r.runs)} | {r.status} | {r.reason} |"
            for r in table.rows
        ),
        "",
        f"Launches {len(table.rows)}, completed {table.completed}, failed {table.failed}, "
        f"open {table.open}" + (", **shortfall: for review**" if table.shortfall else ""),
    ]
    (Path(study) / "table.md").write_text("\n".join(lines) + "\n")
