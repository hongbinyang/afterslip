"""Which checkpoints make one learning curve (milestone 1.4).

Run folders are built by hand here: a manifest.json with the entries curve.lineage reads, and
small checkpoint files holding only the entries it reads (format, env_steps, compatibility).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import torch

from afterslip import checkpoints
from afterslip.evaluation import curve
from afterslip.runs import file_sha256

pytestmark = pytest.mark.unit

COMPATIBILITY = {
    "env": {"name": "can"},
    "train": {"n_train_itr": 3},
    "base_policy_sha256": "b" * 64,
    "normalization_sha256": "n" * 64,
}


def save_checkpoint(path: Path, env_steps: int, compatibility: dict | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "format": checkpoints.FORMAT,
        "env_steps": env_steps,
        "compatibility": compatibility or COMPATIBILITY,
    }
    torch.save(data, path)
    return path


def make_run(
    folder: Path,
    steps: list[int],
    resume_from: Path | None = None,
    kind: str = "finetuning",
    compatibility: dict | None = None,
) -> Path:
    """A fine-tuning run folder with a checkpoint at each of `steps`, optionally resumed."""
    folder.mkdir(parents=True)
    inputs = {}
    resume = None
    if resume_from is not None:
        inputs["resume_checkpoint"] = {
            "path": str(resume_from.resolve()),
            "sha256": file_sha256(resume_from),
        }
        resume = {"checkpoint": str(resume_from)}
    manifest = {"kind": kind, "config": {"resume": resume}, "inputs": inputs}
    (folder / "manifest.json").write_text(json.dumps(manifest))
    for step in steps:
        save_checkpoint(
            folder / "checkpoints" / checkpoints.checkpoint_name(step), step, compatibility
        )
    return folder


def step(run: Path, env_steps: int) -> Path:
    return run / "checkpoints" / checkpoints.checkpoint_name(env_steps)


def summary(points) -> list[tuple[str, int]]:
    """(run folder name, env steps) per point: easy to compare."""
    return [(p.run.name, p.env_steps) for p in points]


def test_a_new_run_gives_its_checkpoints_in_step_order(tmp_path):
    a = make_run(tmp_path / "a", [80, 40, 120])
    (a / "checkpoints" / "step_000000160.pt.tmp").write_bytes(b"partial")
    (a / "checkpoints" / "notes.txt").write_text("not a checkpoint")

    found = curve.lineage(a)

    assert summary(found.points) == [("a", 40), ("a", 80), ("a", 120)]
    assert found.runs == (a.resolve(),)
    assert found.abandoned == ()
    assert found.start == "a new run"
    first = found.points[0]
    assert first.checkpoint == step(a, 40).resolve()
    assert first.sha256 == file_sha256(step(a, 40))
    assert found.base_policy_sha256 == "b" * 64
    assert found.normalization_sha256 == "n" * 64


def test_a_resumed_run_continues_the_curve_and_drops_the_abandoned_branch(tmp_path):
    # A trained to 120 but B resumed from A's 40: A's 80 and 120 are not on B's line.
    a = make_run(tmp_path / "a", [40, 80, 120])
    b = make_run(tmp_path / "b", [80, 120], resume_from=step(a, 40))

    found = curve.lineage(b)

    assert summary(found.points) == [("a", 40), ("b", 80), ("b", 120)]
    assert summary(found.abandoned) == [("a", 80), ("a", 120)]
    assert found.runs == (a.resolve(), b.resolve())
    assert found.start == "a new run"


def test_a_chain_of_resumes_is_followed_to_its_first_run(tmp_path):
    a = make_run(tmp_path / "a", [40])
    b = make_run(tmp_path / "b", [80], resume_from=step(a, 40))
    c = make_run(tmp_path / "c", [120], resume_from=step(b, 80))

    found = curve.lineage(c)

    assert summary(found.points) == [("a", 40), ("b", 80), ("c", 120)]
    assert found.runs == (a.resolve(), b.resolve(), c.resolve())


def test_the_curve_of_an_earlier_run_ignores_later_runs(tmp_path):
    a = make_run(tmp_path / "a", [40, 80])
    make_run(tmp_path / "b", [120], resume_from=step(a, 80))

    assert summary(curve.lineage(a).points) == [("a", 40), ("a", 80)]


def test_a_changed_resume_source_refuses_the_whole_curve(tmp_path):
    a = make_run(tmp_path / "a", [40, 80])
    b = make_run(tmp_path / "b", [120], resume_from=step(a, 80))
    save_checkpoint(step(a, 80), 80, {**COMPATIBILITY, "train": {"n_train_itr": 4}})

    with pytest.raises(curve.LineageError, match="sha256"):
        curve.lineage(b)


def test_a_missing_resume_source_refuses_the_whole_curve(tmp_path):
    a = make_run(tmp_path / "a", [40, 80])
    b = make_run(tmp_path / "b", [120], resume_from=step(a, 80))
    step(a, 80).unlink()

    with pytest.raises(curve.LineageError, match="no longer exists"):
        curve.lineage(b)


def test_a_copied_resume_source_starts_the_curve_with_an_unknown_history(tmp_path):
    a = make_run(tmp_path / "a", [40])
    copy = tmp_path / "elsewhere" / "policy.pt"
    copy.parent.mkdir()
    shutil.copy(step(a, 40), copy)
    b = make_run(tmp_path / "b", [80], resume_from=copy)

    found = curve.lineage(b)

    assert summary(found.points) == [("elsewhere", 40), ("b", 80)]
    assert found.points[0].checkpoint == copy.resolve()
    assert found.runs == (b.resolve(),)
    assert found.start.startswith("unknown:")


def test_a_renamed_checkpoint_is_refused(tmp_path):
    # A checkpoint trained for 40 env steps, under the name of step 200: plotted by its name,
    # it would sit at the wrong training step.
    a = make_run(tmp_path / "a", [40, 80])
    save_checkpoint(step(a, 200), 40)

    with pytest.raises(curve.LineageError, match=r"name says 200 env steps.*records 40"):
        curve.lineage(a)


def test_a_renamed_resume_source_is_refused(tmp_path):
    # B resumed from A's step-40 checkpoint, renamed to step 200 inside A. By its name the
    # source would be after the cut (abandoned) and A's later history would look kept.
    a = make_run(tmp_path / "a", [40, 80])
    shutil.copy(step(a, 40), step(a, 200))
    step(a, 40).unlink()
    b = make_run(tmp_path / "b", [120], resume_from=step(a, 200))

    with pytest.raises(curve.LineageError, match=r"name says 200 env steps.*records 40"):
        curve.lineage(b)


def test_checkpoints_with_different_settings_cannot_share_a_curve(tmp_path):
    other = {**COMPATIBILITY, "normalization_sha256": "x" * 64}
    a = make_run(tmp_path / "a", [40], compatibility=other)
    b = make_run(tmp_path / "b", [80], resume_from=step(a, 40))

    with pytest.raises(curve.LineageError, match="normalization_sha256"):
        curve.lineage(b)


@pytest.mark.parametrize("kind", [None, "pretraining"])
def test_only_fine_tuning_runs_have_a_curve(tmp_path, kind):
    run = tmp_path / "run"
    if kind is None:
        run.mkdir()  # no manifest.json at all
    else:
        make_run(run, [40], kind=kind)

    with pytest.raises(curve.LineageError, match="fine-tuning run"):
        curve.lineage(run)


def test_a_run_without_checkpoints_has_no_curve(tmp_path):
    a = make_run(tmp_path / "a", [])

    with pytest.raises(curve.LineageError, match="no complete checkpoint"):
        curve.lineage(a)
