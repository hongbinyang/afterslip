"""Learning curves from the checkpoints a fine-tuning run saved (milestone 1.4, FR-TRK-04).

A curve is the nominal validation success rate of each checkpoint, plotted against the env
steps it was trained for, with pi_0 as the step-0 reference. The checkpoints are evaluated
after training, from their files, by the same evaluator as `--checkpoint` (milestone 1.7):
design in docs/design.md, section 7.2.

    python -m afterslip.evaluation.curve --run <latest run of the line> [--out <curve folder>]
        [--episodes 50] [--final-episodes 200] [--trial] [--device cpu]
    make curve-can RUN=<latest run of the line> [OUT=...] [EPISODES=...] [TRIAL=1]

Sections below:
  1. lineage: which checkpoints make one curve, across resumed runs;
  2. build_curve: each point evaluated once, completed points reused on an identical protocol;
  3. plot_curve and main: the figure, drawn from the curve's own record, and the command.

The lineage reads a fine-tuning run folder (afterslip.upstream.finetune, 1.3):

    <run>/manifest.json
        "kind":   "finetuning"   (pretraining and evaluation runs say something else)
        "config": {..., "resume": null}               a new run
                  {..., "resume": {"checkpoint": "<path as given>", "env_steps": 40, ...}}
        "inputs": {"base_policy": {...}, "normalization": {...},
                   "resume_checkpoint": {"path": "<absolute path>", "sha256": "<64 hex>"}}
                   (resume_checkpoint only in a resumed run; its path is always absolute,
                   config.resume.checkpoint is the path as typed, maybe relative)
    <run>/checkpoints/step_000000040.pt          every interval (names: checkpoints.py)
    <run>/checkpoints/final_step_000000100.pt    at the end, only off a boundary
    <run>/checkpoints/step_000000160.pt.tmp      a write cut short by a kill: never a checkpoint

A checkpoint file is a dict (layout: the docstring of afterslip/checkpoints.py). The lineage
reads three entries, with read_checkpoint below:
    "format"          must be checkpoints.FORMAT
    "env_steps"       env steps trained when it was written
    "compatibility"   settings and input hashes a resume must match; includes
                      "base_policy_sha256" (pi_0's file) and "normalization_sha256"
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import torch

from afterslip import checkpoints
from afterslip import runs as run_records
from afterslip.evaluation import nominal
from afterslip.runs import REPO_ROOT, file_sha256


class LineageError(RuntimeError):
    """The runs cannot be joined into one curve; nothing was evaluated or written."""


@dataclass(frozen=True)
class Point:
    """One checkpoint on the curve.

    env_steps    env steps trained, from the file name (step_000000040.pt -> 40), except a
                 copied resume source, whose name says nothing: its own "env_steps" entry
    checkpoint   the file, as an absolute path
    sha256       the file's sha256 now (file_sha256): what is evaluated and recorded
    run          the run folder it is in (a copied source: the folder it is in)
    """

    env_steps: int
    checkpoint: Path
    sha256: str
    run: Path


@dataclass(frozen=True)
class Lineage:
    """The checkpoints one line of training produced.

    runs                    the run folders followed, oldest first (absolute paths)
    points                  the curve's checkpoints, in env-step order, no two with equal steps
    abandoned               checkpoints in those runs that are not on this line (below)
    start                   "a new run", or "unknown: ..." when the line starts at a resume
                            source outside any run (a copied file), whose history is unknown
    base_policy_sha256      pi_0, from the compatibility record (equal for every point)
    normalization_sha256    likewise
    """

    runs: tuple[Path, ...]
    points: tuple[Point, ...]
    abandoned: tuple[Point, ...]
    start: str
    base_policy_sha256: str
    normalization_sha256: str


def read_checkpoint(path: Path) -> dict[str, Any]:
    """The checkpoint dict at `path`; LineageError if it is not this code's format.

    weights_only=True: a checkpoint holds only tensors and plain values (checkpoints.py), and
    refusing anything else means a file can never run code while being read.
    """
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("format") != checkpoints.FORMAT:
        raise LineageError(
            f"{path}: checkpoint format {data.get('format')!r}, "
            f"this code reads format {checkpoints.FORMAT}"
        )
    return data


def in_a_run(path: Path) -> bool:
    """True if `path` is a checkpoint where fine-tuning writes it: <run>/checkpoints/<name>,
    with a valid checkpoint name and a manifest.json in <run>.

    A resume source that is not (a copied or renamed file) ends the line: nothing says which
    run it came from (the same question as 1.7's finetuning_run, docs/design.md 7.1).
    """
    try:
        checkpoints.parse_checkpoint_name(path)
    except ValueError:
        return False
    return path.parent.name == "checkpoints" and (path.parent.parent / "manifest.json").is_file()


# --- The lineage ---------------------------------------------------------------------------


def run_checkpoints(run: Path) -> list[tuple[int, Path]]:
    """(env_steps, path) of every complete checkpoint in <run>/checkpoints/, by env steps.

    [] if the folder does not exist (a run that stopped before its first checkpoint).
    """
    folder = Path(run) / "checkpoints"
    found = []
    for path in folder.iterdir() if folder.is_dir() else []:
        try:
            env_steps, _ = checkpoints.parse_checkpoint_name(path)
        except ValueError:
            continue
        found.append((env_steps, path))
    return sorted(found)


def resume_source(run: Path) -> tuple[Path, str] | None:
    """(source checkpoint, the sha256 recorded for it) if `run` was resumed; None if new.

    Raise LineageError if `run` is not a fine-tuning run folder: no manifest.json, or a
    manifest whose "kind" is not "finetuning" (message containing "fine-tuning run").
    """
    manifest_path = Path(run) / "manifest.json"
    if not manifest_path.is_file():
        raise LineageError(f"{run}: no manifest.json, so not a fine-tuning run folder")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("kind") != "finetuning":
        raise LineageError(f"{run}: a {manifest.get('kind')!r} run, not a fine-tuning run")
    if manifest["config"].get("resume") is None:
        return None
    source = manifest["inputs"]["resume_checkpoint"]
    return Path(source["path"]), source["sha256"]


def lineage(tip: Path) -> Lineage:
    """The line of training that ends in run folder `tip`, followed back through its resumes.

    Walk: start at tip (resolved to an absolute path). For each run, collect its checkpoints,
    then look at resume_source(run):
      - None: the first run of the line; stop. start = "a new run".
      - (path, recorded sha256): the run continued from that checkpoint.
          * the file must still exist ("... no longer exists") and its sha256 must equal the
            recorded one (message naming both, containing "sha256"); otherwise LineageError;
          * cut = that checkpoint's own env steps (read_checkpoint(path)["env_steps"]);
          * in_a_run(path): continue the walk with its run, path.parent.parent;
          * otherwise the source itself is the line's first point (run = path.parent), start =
            "unknown: <path> is not a checkpoint in a run's checkpoints/ folder"; stop.
      A parent run's checkpoints after the cut are not on this line: they go to `abandoned`,
      never to `points`. The cut that applies to a run is the step its child resumed from;
      the tip has no cut.
    Every checkpoint of every run on the walk (points and abandoned) must record the env
    steps its file name says; otherwise LineageError: the name places the point on the curve
    and decides the cut, so a renamed file would put it at the wrong training step.
    After the walk, LineageError if:
      - there are no points ("no complete checkpoint");
      - two points have the same env steps (cannot happen after the cuts; a damaged record);
      - a point's compatibility record differs from the last point's: use
        checkpoints.check_compatible(saved, current), which raises ValueError naming every
        difference; re-raise it as LineageError, keeping the message.
    base_policy_sha256 and normalization_sha256 come from the last point's record.
    Every check happens before anything is evaluated or written (build_curve relies on it).
    """
    tip = Path(tip).resolve()
    runs: list[Path] = []
    points: list[Point] = []
    abandoned: list[Point] = []
    run: Path | None = tip
    cut: int | None = None  # keep only checkpoints at or before this step
    start = "a new run"
    while run is not None:
        if run in runs:
            raise LineageError(f"{run}: the resume chain loops back on itself")
        runs.append(run)
        for env_steps, path in run_checkpoints(run):
            recorded_steps = int(read_checkpoint(path)["env_steps"])
            if recorded_steps != env_steps:
                raise LineageError(
                    f"{path}: its name says {env_steps} env steps, but the checkpoint records "
                    f"{recorded_steps} (renamed or copied over?)"
                )
            point = Point(env_steps, path, file_sha256(path), run)
            (points if cut is None or env_steps <= cut else abandoned).append(point)
        source = resume_source(run)
        if source is None:
            break
        path, recorded = source
        if not path.is_file():
            raise LineageError(f"{run} resumed from {path}, which no longer exists")
        actual = file_sha256(path)
        if actual != recorded:
            raise LineageError(
                f"{run} resumed from {path} with sha256 {recorded}, but the file now has {actual}"
            )
        cut = int(read_checkpoint(path)["env_steps"])
        if not in_a_run(path):
            points.append(Point(cut, path, actual, path.parent))
            start = f"unknown: {path} is not a checkpoint in a run's checkpoints/ folder"
            run = None
        else:
            run = path.parent.parent
    if not points:
        raise LineageError(f"{tip}: no complete checkpoint in this lineage")
    points.sort(key=lambda p: p.env_steps)
    steps = [p.env_steps for p in points]
    if len(set(steps)) != len(steps):
        raise LineageError(f"{tip}: two checkpoints with the same env steps in one lineage")
    reference = read_checkpoint(points[-1].checkpoint)["compatibility"]
    for point in points[:-1]:
        try:
            saved = read_checkpoint(point.checkpoint)["compatibility"]
            checkpoints.check_compatible(saved, reference)
        except ValueError as error:
            raise LineageError(f"{point.checkpoint}: {error}") from None
    return Lineage(
        runs=tuple(reversed(runs)),
        points=tuple(points),
        abandoned=tuple(sorted(abandoned, key=lambda p: (p.env_steps, str(p.run)))),
        start=start,
        base_policy_sha256=reference["base_policy_sha256"],
        normalization_sha256=reference["normalization_sha256"],
    )


# --- Evaluating the points -----------------------------------------------------------------
#
# One point is one evaluation run, written by
# nominal.evaluate_checkpoint (a fine-tuning checkpoint) or nominal.evaluate (pi_0, through its
# pretraining run) into its own folder (afterslip.runs.RunRecord, docs/design.md section 8):
#
#     <curve>/points/<label>/attempt-<k>/      label: "base_policy" or "step_000000040"
#         manifest.json   written first
#             "config":   the evaluation's settings, among them
#                         "checkpoint_sha256", "normalization_sha256",
#                         "seed_set" ("validation" or "fixture"), "seeds" [first, last],
#                         "episodes_planned", "inference_steps", "policy_seed_offset"
#             "device":   "cpu"
#             "code":     {"commit", "branch", "modified", "reinflow_commit"}
#             "versions": {"python", "torch", "numpy", "mujoco", "robosuite", "robomimic"}
#         episodes.jsonl  one line per finished episode, written as it finishes
#         summary.json    written last: "status" "complete", "interrupted" or "failed";
#                         "result" (complete runs): the settings plus "episodes_completed",
#                         "successes", "success_rate", "wilson_95" [low, high]
#
# A run never writes into a non-empty folder, so a new attempt always gets a new folder.
# What the curve itself writes (build_curve):
#
#     <curve>/curve.jsonl   one row per point (point_row), rebuilt at the end of every build
#     <curve>/curve.json    the lineage (runs, start, abandoned), pi_0, the settings, "complete"

# Raised before an evaluation's run folder exists (nominal.Policy, the provenance checks): the
# checkpoint cannot be evaluated faithfully, which is a result of its own, not a crash.
REFUSALS = (ValueError, FileNotFoundError, nominal.ProvenanceError)
BASE_POLICY = "base_policy"  # the label of pi_0's point, at env step 0
DEFAULT_OUT = REPO_ROOT / "outputs" / "eval" / "can-curve"


def point_seeds(seed_set: str, episodes: int) -> tuple[int, ...]:
    """The first `episodes` seeds of a seed set: nominal.SEEDS ("validation", 100000-100199)
    or nominal.TRIAL_SEEDS ("fixture", tests only).

    ValueError for any other seed set (final-test or training seeds can never be asked for)
    and for a count outside 1..len(set). The sets are nested by construction: 50 validation
    seeds are the first 50 of the final point's 200.
    """
    pool = {"validation": nominal.SEEDS, "fixture": nominal.TRIAL_SEEDS}.get(seed_set)
    if pool is None:
        raise ValueError(f"unknown seed set {seed_set!r}: use 'validation' or 'fixture'")
    if not 1 <= episodes <= len(pool):
        raise ValueError(f"{episodes} episodes: the {seed_set} set has 1 to {len(pool)} seeds")
    return tuple(pool[:episodes])


def planned_identity(
    checkpoint_sha256: str, normalization_sha256: str, seeds: tuple[int, ...], device: str
) -> dict[str, Any]:
    """Everything that determines a point's result, as it would be if evaluated now.

    The same keys as recorded_identity (below), with values from the arguments and from now:
        "seed_set"           nominal.seed_set_of(seeds)
        "seeds", "episodes"  [first, last] and len(seeds), as the evaluation records them
        "inference_steps", "policy_seed_offset"   nominal.INFERENCE_STEPS, POLICY_SEED_OFFSET
        "code"               "commit", "modified", "reinflow_commit" of code_revision()
                             (not "branch": a branch name does not change any episode)
        "versions"           versions()
    Call run_records.code_revision() and run_records.versions() through the module (not
    imported by name): the tests replace them there to stand for a clean checkout.
    """
    code = run_records.code_revision()
    return {
        "checkpoint_sha256": checkpoint_sha256,
        "normalization_sha256": normalization_sha256,
        "seed_set": nominal.seed_set_of(seeds),
        "seeds": [seeds[0], seeds[-1]],
        "episodes": len(seeds),
        "inference_steps": nominal.INFERENCE_STEPS,
        "policy_seed_offset": nominal.POLICY_SEED_OFFSET,
        "device": device,
        "code": {key: code[key] for key in ("commit", "modified", "reinflow_commit")},
        "versions": run_records.versions(),
    }


def recorded_identity(folder: Path) -> dict[str, Any]:
    """The identity of the evaluation recorded in `folder`, read from its manifest.json."""
    manifest = json.loads((Path(folder) / "manifest.json").read_text())
    config = manifest["config"]
    return {
        "checkpoint_sha256": config["checkpoint_sha256"],
        "normalization_sha256": config["normalization_sha256"],
        "seed_set": config["seed_set"],
        "seeds": config["seeds"],
        "episodes": config["episodes_planned"],
        "inference_steps": config["inference_steps"],
        "policy_seed_offset": config["policy_seed_offset"],
        "device": manifest["device"],
        "code": {key: manifest["code"][key] for key in ("commit", "modified", "reinflow_commit")},
        "versions": manifest["versions"],
    }


def fingerprint(identity: dict[str, Any]) -> str:
    """sha256 (64 hex digits) of the identity written as canonical JSON.

    Canonical: the same identity always gives the same text, whatever the order its keys were
    inserted in, so equal identities have equal fingerprints and any changed value changes it.
    """
    text = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def reusable(folder: Path, planned: dict[str, Any]) -> bool:
    """True only if `folder` holds a finished evaluation of exactly the `planned` protocol.

    All must hold:
      - manifest.json and summary.json exist, and summary.json's "status" is "complete";
      - neither the planned nor the recorded code was modified ("modified" is False, not None
        or True): with local changes, the commit does not say which code ran;
      - fingerprint(recorded_identity(folder)) == fingerprint(planned);
      - summary.json's "result" holds everything a curve row needs, consistent with the plan
        and with itself: episodes_completed = planned episodes, checkpoint_sha256 and seed_set
        as planned, integer successes, and success_rate and wilson_95 equal to what the
        evaluator computes from them (successes / n; nominal.wilson_interval rounded to 4);
      - episodes.jsonl has exactly planned["episodes"] records, each a JSON object, whose seeds
        are point_seeds(planned seed set, planned episodes) in order, with the planned
        checkpoint as policy_hash, a boolean success, and no error; their successes add up to
        the summary's.
    Anything else is False, unreadable or incomplete records included (a damaged or hand-edited
    file must not stop a rebuild): the point is evaluated again, into a new folder, and the
    record is left as it is.

    These are consistency checks: they find damaged, cut-short and contradictory records, not
    a record rewritten consistently by hand (the point folders are evidence kept for
    inspection, not signed). Episode fields other than those named are not checked.
    """
    folder = Path(folder)
    summary_path = folder / "summary.json"
    if not summary_path.is_file() or not (folder / "manifest.json").is_file():
        return False
    try:
        summary = json.loads(summary_path.read_text())
        if not isinstance(summary, dict) or summary.get("status") != "complete":
            return False
        recorded = recorded_identity(folder)
        if planned["code"]["modified"] is not False or recorded["code"]["modified"] is not False:
            return False
        if fingerprint(recorded) != fingerprint(planned):
            return False
        return complete_result(summary["result"], planned) and complete_episodes(
            folder / "episodes.jsonl", summary["result"]["successes"], planned
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def complete_result(result: dict[str, Any], planned: dict[str, Any]) -> bool:
    """True if a summary's result has every field a curve row reads, consistent with the plan
    and with itself: the rate and interval are those the evaluator computes from the counts."""
    n = planned["episodes"]
    successes = result["successes"]
    if type(successes) is not int or not 0 <= successes <= n:
        return False
    rate, interval = result["success_rate"], result["wilson_95"]
    numbers = [rate, *interval] if isinstance(interval, list) else [rate]
    if not all(type(x) in (int, float) and math.isfinite(x) for x in numbers):
        return False
    low, high = nominal.wilson_interval(successes, n)
    return (
        result["episodes_completed"] == n
        and result["checkpoint_sha256"] == planned["checkpoint_sha256"]
        and result["seed_set"] == planned["seed_set"]
        and rate == successes / n
        and interval == [round(low, 4), round(high, 4)]
    )


def complete_episodes(path: Path, successes: int, planned: dict[str, Any]) -> bool:
    """True if episodes.jsonl holds the planned episodes, readable and agreeing with the summary.

    Raises OSError or ValueError on a missing or unreadable file (reusable catches them).
    """
    records = [json.loads(line) for line in path.read_text().splitlines()]
    if len(records) != planned["episodes"] or not all(isinstance(r, dict) for r in records):
        return False
    seeds = [r["seed"] for r in records]
    return (
        seeds == list(point_seeds(planned["seed_set"], planned["episodes"]))
        and all(r["policy_hash"] == planned["checkpoint_sha256"] for r in records)
        and all(type(r["success"]) is bool and r.get("error") is None for r in records)
        and sum(r["success"] for r in records) == successes
    )


def base_policy(tip: Path, expected_sha256: str) -> Path:
    """pi_0's checkpoint: the tip's recorded base policy, if it still has `expected_sha256`.

    LineageError if the file is missing or differs: every point was trained from the file with
    the lineage's base_policy_sha256, so a curve whose step-0 point is another file is refused.
    """
    manifest = json.loads((Path(tip) / "manifest.json").read_text())
    path = Path(manifest["inputs"]["base_policy"]["path"])
    if not path.is_file():
        raise LineageError(f"the base policy {path} no longer exists")
    actual = file_sha256(path)
    if actual != expected_sha256:
        raise LineageError(
            f"the base policy {path} has sha256 {actual}, but the lineage's checkpoints were "
            f"trained from {expected_sha256}"
        )
    return path


def point_row(label: str, env_steps: int, checkpoint: Path, folder: Path | None) -> dict[str, Any]:
    """A curve.jsonl row for a point, from its evaluation folder (None: no folder, refused).

    The numbers are read back from the folder's summary.json, never passed in: the row can only
    say what the record says.
    """
    row: dict[str, Any] = {"label": label, "env_steps": env_steps, "checkpoint": str(checkpoint)}
    if folder is None:
        return row
    summary = json.loads((folder / "summary.json").read_text())
    result = summary.get("result") or {}
    row.update(
        folder=str(folder),
        status=summary["status"],
        checkpoint_sha256=result.get("checkpoint_sha256"),
        seed_set=result.get("seed_set"),
        episodes=result.get("episodes_completed"),
        successes=result.get("successes"),
        success_rate=result.get("success_rate"),
        wilson_95=result.get("wilson_95"),
    )
    return row


def evaluate_point(
    label: str,
    env_steps: int,
    checkpoint: Path,
    planned: dict[str, Any],
    points_dir: Path,
    evaluate: Callable[[Path], object],
) -> dict[str, Any]:
    """The curve.jsonl row of one point, evaluating it only if no reusable result exists.

    Attempts live in <points_dir>/<label>/attempt-1, attempt-2, ... (numbered, never reused; a
    new one gets the highest number so far plus one):
      1. if an existing attempt is reusable(attempt, planned): its row, with "reused": True;
      2. otherwise call evaluate(<the next attempt folder>), which writes the run there, and
         return that folder's row with "reused": False. Then:
           - an exception in REFUSALS raised before the folder has a manifest.json means the
             checkpoint was refused: row point_row(label, env_steps, checkpoint, None) plus
             "status": "refused", "reason": str(error), "reused": False;
           - such an exception after the manifest exists is a real error: raise it again;
           - nominal.EpisodeError: the run recorded itself as failed; return its row (status
             "failed") and let the curve go on;
           - anything else, KeyboardInterrupt included, propagates: the run has already
             recorded itself as interrupted, and the next build evaluates the point again.
    """
    root = Path(points_dir) / label
    numbered = [(int(p.name[8:]), p) for p in root.glob("attempt-*") if p.name[8:].isdigit()]
    attempts = [folder for _, folder in sorted(numbered)]
    for folder in attempts:
        if reusable(folder, planned):
            return {**point_row(label, env_steps, checkpoint, folder), "reused": True}
    folder = root / f"attempt-{max((n for n, _ in numbered), default=0) + 1}"
    try:
        evaluate(folder)
    except REFUSALS as error:
        if (folder / "manifest.json").is_file():
            raise  # not a refusal: the run had started
        row = point_row(label, env_steps, checkpoint, None)
        return {**row, "status": "refused", "reason": str(error), "reused": False}
    except nominal.EpisodeError:
        pass  # recorded as failed in its own folder; the curve goes on
    return {**point_row(label, env_steps, checkpoint, folder), "reused": False}


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Replace `path` by `rows`, one JSON object per line, atomically (temporary file, rename).

    A reader sees the old file or the new one, never half of one (as checkpoints.py writes).
    """
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(json.dumps(row) + "\n" for row in rows))
    os.replace(tmp, path)


def write_json(path: Path, data: dict[str, Any]) -> None:
    """Replace `path` by `data` as indented JSON, atomically."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(tmp, path)


def build_curve(
    tip: Path,
    out: Path,
    episodes: int = 50,
    final_episodes: int = 200,
    seed_set: str = "validation",
    device: str = "cpu",
) -> list[dict[str, Any]]:
    """Evaluate pi_0 and every point of lineage(tip) into `out` and return the curve's rows.

    Order of work:
      1. line = lineage(tip); base = base_policy(tip, line.base_policy_sha256); the seeds
         (point_seeds) for `episodes` and `final_episodes`. All refusals happen here, before
         `out` is created.
      2. out.mkdir(parents=True, exist_ok=True): an existing curve folder is continued.
      3. Rows, in this order, each from evaluate_point(..., out / "points", <evaluate>):
           - BASE_POLICY at env step 0, `episodes` seeds, evaluated through its pretraining run:
             nominal.evaluate(base.parent.parent, folder, device=device,
                 normalization_sha256=line.normalization_sha256,
                 run_chosen_by="base policy of the curve's lineage",
                 expected_checkpoint=line.base_policy_sha256, seeds=...)
           - each point of line.points, label f"step_{env_steps:09d}"; the last point gets the
             `final_episodes` seeds, the others `episodes`:
             nominal.evaluate_checkpoint(point.checkpoint, folder, device=device, seeds=...)
         Each with planned_identity(<its sha256>, line.normalization_sha256, <its seeds>, device).
      4. write_jsonl(out / "curve.jsonl", rows) and write_json(out / "curve.json", {...}) with:
         "tip", "runs", "start", "abandoned" ([{"env_steps", "checkpoint"}]), "base_policy",
         "base_policy_sha256", "normalization_sha256", "seed_set", "episodes",
         "final_episodes", "device", and "complete": every row's status is "complete".
    """
    line = lineage(tip)
    base = base_policy(tip, line.base_policy_sha256)
    seeds = point_seeds(seed_set, episodes)
    final_seeds = point_seeds(seed_set, final_episodes)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    points_dir = out / "points"

    evaluate_base = functools.partial(
        nominal.evaluate,
        base.parent.parent,
        device=device,
        normalization_sha256=line.normalization_sha256,
        run_chosen_by="base policy of the curve's lineage",
        expected_checkpoint=line.base_policy_sha256,
        seeds=seeds,
    )
    planned = planned_identity(line.base_policy_sha256, line.normalization_sha256, seeds, device)
    rows = [evaluate_point(BASE_POLICY, 0, base, planned, points_dir, evaluate_base)]

    for point in line.points:
        chosen = final_seeds if point is line.points[-1] else seeds
        evaluate_checkpoint = functools.partial(
            nominal.evaluate_checkpoint, point.checkpoint, device=device, seeds=chosen
        )
        planned = planned_identity(point.sha256, line.normalization_sha256, chosen, device)
        label = f"step_{point.env_steps:0{checkpoints.STEP_DIGITS}d}"
        rows.append(
            evaluate_point(
                label, point.env_steps, point.checkpoint, planned, points_dir, evaluate_checkpoint
            )
        )

    write_jsonl(out / "curve.jsonl", rows)
    write_json(
        out / "curve.json",
        {
            "tip": str(Path(tip).resolve()),
            "runs": [str(run) for run in line.runs],
            "start": line.start,
            "abandoned": [
                {"env_steps": p.env_steps, "checkpoint": str(p.checkpoint)} for p in line.abandoned
            ],
            "base_policy": str(base),
            "base_policy_sha256": line.base_policy_sha256,
            "normalization_sha256": line.normalization_sha256,
            "seed_set": seed_set,
            "episodes": episodes,
            "final_episodes": final_episodes,
            "device": device,
            "complete": all(row["status"] == "complete" for row in rows),
        },
    )
    return rows


# --- The figure and the command -----------------------------------------------------------
#
# A curve folder, as build_curve leaves it:
#     curve.json    {"seed_set": "validation" | "fixture", "episodes", "final_episodes", ...}
#     curve.jsonl   one row per point, in order: pi_0 ("label": "base_policy", "env_steps": 0)
#                   first, then the checkpoints by env steps. A row with "status" "complete"
#                   has "episodes", "successes", "success_rate" and "wilson_95" [low, high];
#                   a "refused", "failed" or "interrupted" one has no numbers to plot.
# The figure uses these two files and nothing else: no evaluation, no other report.


def read_curve(folder: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """(curve.json, the rows of curve.jsonl) of a curve folder: everything a figure may use."""
    folder = Path(folder)
    header = json.loads((folder / "curve.json").read_text())
    rows = [json.loads(line) for line in (folder / "curve.jsonl").read_text().splitlines()]
    return header, rows


@dataclass(frozen=True)
class PlotData:
    """What the figure shows, prepared from the record (plot_data) and drawn by plot_curve.

    env_steps, rates, episodes   the completed checkpoint points, in row order (pi_0 excluded)
    below, above                 error-bar lengths: rate - wilson low, wilson high - rate
                                 (matplotlib's errorbar takes distances, not interval ends)
    base_rate, base_interval     pi_0's success rate and (low, high); None if not complete
    excluded                     "<label> (<status>)" of every row that is not complete
    trial                        True unless the seed set is "validation"
    """

    env_steps: list[int]
    rates: list[float]
    below: list[float]
    above: list[float]
    episodes: list[int]
    base_rate: float | None
    base_interval: tuple[float, float] | None
    excluded: list[str]
    trial: bool


def plot_data(header: dict[str, Any], rows: list[dict[str, Any]]) -> PlotData:
    """Turn the curve's record into PlotData (see its docstring). Pure: no files, no drawing."""
    steps, rates, below, above, episodes, excluded = [], [], [], [], [], []
    base_rate: float | None = None
    base_interval: tuple[float, float] | None = None
    for row in rows:
        if row.get("status") != "complete":
            excluded.append(f"{row['label']} ({row.get('status')})")
            continue
        low, high = row["wilson_95"]
        if row["label"] == BASE_POLICY:
            base_rate, base_interval = row["success_rate"], (low, high)
            continue
        steps.append(row["env_steps"])
        rates.append(row["success_rate"])
        below.append(row["success_rate"] - low)
        above.append(high - row["success_rate"])
        episodes.append(row["episodes"])
    return PlotData(
        steps,
        rates,
        below,
        above,
        episodes,
        base_rate,
        base_interval,
        excluded,
        trial=header["seed_set"] != "validation",
    )


def plot_curve(folder: Path) -> Path:
    """Draw <folder>/curve.png from the folder's curve.json and curve.jsonl only; return its path.

    The figure (see docs/design.md 7.2.2):
      - x: environment steps, starting at 0; y: nominal success rate, 0 to 1.05;
      - pi_0: a dashed horizontal line at its rate and a light band over its 95% interval;
      - the checkpoints: points joined by a line, with asymmetric error bars (below, above),
        each labelled with its episode count ("n=50", "n=200");
      - title "Learning curve (validation seeds)", or, for a trial,
        "Learning curve (fixture seeds: a trial, not a measurement)";
      - the excluded rows named in small text ("not plotted: ..."), and a legend.
    Saved at 150 dpi to a temporary file, then renamed to curve.png (atomic, as write_jsonl).
    """
    import matplotlib

    matplotlib.use("Agg")  # files only, no window: works without a display
    import matplotlib.pyplot as plt

    folder = Path(folder)
    header, rows = read_curve(folder)
    data = plot_data(header, rows)
    figure, axes = plt.subplots(figsize=(7, 4.5))
    if data.base_rate is not None and data.base_interval is not None:
        axes.axhspan(*data.base_interval, color="0.85", label="π₀ 95% interval")
        axes.axhline(data.base_rate, color="0.4", linestyle="--", label="π₀ (step 0)")
    axes.errorbar(
        data.env_steps,
        data.rates,
        yerr=[data.below, data.above],
        fmt="o-",
        capsize=3,
        label="fine-tuned checkpoints, 95% Wilson interval",
    )
    for x, y, n in zip(data.env_steps, data.rates, data.episodes):
        axes.annotate(
            f"n={n}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7
        )
    axes.set_xlabel("environment steps")
    axes.set_ylabel("nominal success rate")
    axes.set_xlim(left=0)  # step 0 is pi_0's level
    axes.set_ylim(0, 1.05)
    seeds = "fixture seeds: a trial, not a measurement" if data.trial else "validation seeds"
    axes.set_title(f"Learning curve ({seeds})")
    if data.excluded:
        axes.text(
            0.01,
            0.01,
            "not plotted: " + ", ".join(data.excluded),
            transform=axes.transAxes,
            fontsize=7,
            va="bottom",
        )
    axes.legend(loc="lower right", fontsize=8)
    figure.tight_layout()
    path = folder / "curve.png"
    tmp = folder / "curve.tmp.png"
    figure.savefig(tmp, dpi=150)
    plt.close(figure)
    os.replace(tmp, path)
    return path


def main(argv: list[str] | None = None) -> None:
    """The command: build (or continue) a curve, print its rows, draw its figure.

        python -m afterslip.evaluation.curve --run <latest run of the line> [--out <folder>]
            [--episodes 50] [--final-episodes 200] [--trial] [--device cpu]

    --out: a new folder, or an earlier curve's folder to continue (default: a new folder
    DEFAULT_OUT/<YYYY-MM-DD_HH-MM-SS>). --trial: fixture seeds instead of validation seeds.
    Prints one line per row (label, env steps, status, successes/episodes, "(reused)"), then
    "Figure: <path>" and "Curve record: <folder> (curve.json, curve.jsonl, points/)".
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True, help="the latest run of the line")
    parser.add_argument("--out", type=Path, default=None, help="a new or an earlier curve folder")
    parser.add_argument("--episodes", type=int, default=50, help="per point, and for pi_0")
    parser.add_argument("--final-episodes", type=int, default=200, help="at the final point")
    parser.add_argument("--trial", action="store_true", help="fixture seeds: a trial run")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    out = args.out or DEFAULT_OUT / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    seed_set = "fixture" if args.trial else "validation"
    rows = build_curve(args.run, out, args.episodes, args.final_episodes, seed_set, args.device)
    for row in rows:
        print(
            f"{row['label']:>16}  {row['env_steps']:>10}  {row.get('status'):<11}"
            f"{row.get('successes')}/{row.get('episodes')}"
            f"{'  (reused)' if row.get('reused') else ''}"
        )
    print(f"Figure: {plot_curve(out)}")
    print(f"Curve record: {out} (curve.json, curve.jsonl, points/)")


if __name__ == "__main__":
    main()
