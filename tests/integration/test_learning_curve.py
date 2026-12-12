"""Learning curves from saved fine-tuning checkpoints (milestone 1.4).

Uses the tiny lineage from conftest.py: run A (checkpoints at 40, 80, 120 env steps) and run B,
resumed from A's 40. CPU only; fixture seeds only.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from afterslip import runs
from afterslip.evaluation import curve, nominal
from afterslip.evaluation.nominal import sha256

pytestmark = pytest.mark.integration


# --- The lineage ---------------------------------------------------------------------------


def test_real_runs_join_into_one_lineage(tiny_lineage, tiny_run):
    a, b = tiny_lineage

    found = curve.lineage(b)

    assert [(p.run.name, p.env_steps) for p in found.points] == [("a", 40), ("b", 80), ("b", 120)]
    assert [(p.run.name, p.env_steps) for p in found.abandoned] == [("a", 80), ("a", 120)]
    assert found.runs == (a.resolve(), b.resolve())
    # pi_0, the step-0 reference, is the base policy every checkpoint in the line records.
    assert found.base_policy_sha256 == sha256(tiny_run / "checkpoint" / "last.pt")


# --- Evaluating the points -----------------------------------------------------------------

LABELS = ["base_policy", "step_000000040", "step_000000080", "step_000000120"]


@pytest.fixture
def clean_code(monkeypatch):
    """Record the code as a clean checkout: reuse is refused while the code is modified, and
    a test run from a working copy with local changes must still exercise reuse."""
    clean = {**runs.code_revision(), "modified": False}
    monkeypatch.setattr(runs, "code_revision", lambda: dict(clean))


def trial_curve(tip, out):
    """A fixture-seed curve: 1 episode per point, 2 at the final point."""
    return curve.build_curve(tip, out, episodes=1, final_episodes=2, seed_set="fixture")


def rows_by_label(rows):
    return {row["label"]: row for row in rows}


def test_a_curve_evaluates_pi0_and_every_point_of_the_line(
    tiny_lineage, tiny_run, clean_code, tmp_path
):
    a, b = tiny_lineage
    out = tmp_path / "curve"

    rows = trial_curve(b, out)

    assert [row["label"] for row in rows] == LABELS
    assert [row["env_steps"] for row in rows] == [0, 40, 80, 120]
    assert [row["episodes"] for row in rows] == [1, 1, 1, 2]  # the final point gets more
    assert {row["status"] for row in rows} == {"complete"}
    assert {row["seed_set"] for row in rows} == {"fixture"}
    assert not any(row["reused"] for row in rows)
    assert rows[0]["checkpoint_sha256"] == sha256(tiny_run / "checkpoint" / "last.pt")
    assert rows[2]["checkpoint"] == str((b / "checkpoints" / "step_000000080.pt").resolve())
    # curve.jsonl holds exactly the rows; curve.json the lineage and the settings.
    lines = (out / "curve.jsonl").read_text().splitlines()
    assert [json.loads(line) for line in lines] == rows
    record = json.loads((out / "curve.json").read_text())
    assert record["runs"] == [str(a.resolve()), str(b.resolve())]
    assert [p["env_steps"] for p in record["abandoned"]] == [80, 120]
    assert (record["seed_set"], record["episodes"], record["final_episodes"]) == ("fixture", 1, 2)
    assert record["complete"] is True
    # Every point has its own evaluation record, with fixture seeds and no verdict.
    for row in rows:
        summary = json.loads((Path(row["folder"]) / "summary.json").read_text())
        assert summary["result"]["seed_set"] == "fixture"
        assert summary["result"]["passed"] is None


def test_a_point_equals_the_evaluation_of_its_checkpoint(tiny_lineage, clean_code, tmp_path):
    _, b = tiny_lineage
    rows = rows_by_label(trial_curve(b, tmp_path / "curve"))
    checkpoint = b / "checkpoints" / "step_000000120.pt"

    direct = nominal.evaluate_checkpoint(
        checkpoint, tmp_path / "direct", seeds=nominal.TRIAL_SEEDS[:2]
    )

    point = rows["step_000000120"]
    assert (point["successes"], point["episodes"]) == (direct["successes"], 2)

    def episodes(folder):
        records = [json.loads(line) for line in (Path(folder) / "episodes.jsonl").open()]
        return [(r["seed"], r["success"], r["steps"]) for r in records]

    assert episodes(point["folder"]) == episodes(tmp_path / "direct")


def test_building_again_reuses_every_completed_point(tiny_lineage, clean_code, tmp_path):
    _, b = tiny_lineage
    out = tmp_path / "curve"
    first = trial_curve(b, out)

    second = trial_curve(b, out)

    assert all(row["reused"] for row in second)
    assert [row["folder"] for row in second] == [row["folder"] for row in first]
    assert sorted(p.name for p in (out / "points" / "step_000000040").iterdir()) == ["attempt-1"]


def test_a_changed_protocol_is_evaluated_again_into_a_new_folder(
    tiny_lineage, clean_code, monkeypatch, tmp_path
):
    _, b = tiny_lineage
    out = tmp_path / "curve"
    first = trial_curve(b, out)
    before = {p: p.read_bytes() for p in out.rglob("*") if p.is_file() and "points" in p.parts}
    other = {**runs.versions(), "mujoco": "0.0-other"}
    monkeypatch.setattr(runs, "versions", lambda: dict(other))

    second = trial_curve(b, out)

    assert not any(row["reused"] for row in second)
    assert all(row["folder"].endswith("attempt-2") for row in second)
    # The earlier evidence is untouched.
    assert all(path.read_bytes() == data for path, data in before.items())
    assert [row["folder"] for row in first] != [row["folder"] for row in second]


def test_an_interrupted_point_is_evaluated_again_and_kept(
    tiny_lineage, clean_code, monkeypatch, tmp_path
):
    _, b = tiny_lineage
    out = tmp_path / "curve"
    original = nominal.Policy.chunk

    def interrupt(self, raw_obs, generator):
        raise KeyboardInterrupt  # Ctrl-C during pi_0's first episode

    monkeypatch.setattr(nominal.Policy, "chunk", interrupt)
    with pytest.raises(KeyboardInterrupt):
        trial_curve(b, out)
    interrupted = out / "points" / "base_policy" / "attempt-1"
    assert json.loads((interrupted / "summary.json").read_text())["status"] == "interrupted"
    assert not (out / "curve.jsonl").exists()

    monkeypatch.setattr(nominal.Policy, "chunk", original)
    rows = rows_by_label(trial_curve(b, out))

    assert rows["base_policy"]["folder"] == str(out / "points" / "base_policy" / "attempt-2")
    assert rows["base_policy"]["status"] == "complete"
    assert json.loads((interrupted / "summary.json").read_text())["status"] == "interrupted"


def test_a_refused_checkpoint_is_a_row_and_the_curve_goes_on(
    tiny_lineage, clean_code, monkeypatch, tmp_path
):
    _, b = tiny_lineage
    refused = (b / "checkpoints" / "step_000000080.pt").resolve()
    original = nominal.Policy.__init__

    def refuse_one(self, checkpoint, device="cpu"):
        if Path(checkpoint).resolve() == refused:
            raise ValueError("unknown checkpoint layout (as a test)")
        original(self, checkpoint, device)

    monkeypatch.setattr(nominal.Policy, "__init__", refuse_one)
    out = tmp_path / "curve"
    rows = rows_by_label(trial_curve(b, out))

    assert rows["step_000000080"]["status"] == "refused"
    assert "unknown checkpoint layout" in rows["step_000000080"]["reason"]
    assert not (out / "points" / "step_000000080").exists() or not any(
        (out / "points" / "step_000000080").iterdir()
    )
    assert rows["step_000000120"]["status"] == "complete"
    assert json.loads((out / "curve.json").read_text())["complete"] is False


def test_a_broken_lineage_writes_nothing(tiny_lineage, tmp_path):
    _, b = tiny_lineage
    copy = tmp_path / "b"
    shutil.copytree(b, copy)
    manifest = json.loads((copy / "manifest.json").read_text())
    manifest["inputs"]["resume_checkpoint"]["sha256"] = "0" * 64
    (copy / "manifest.json").write_text(json.dumps(manifest))

    with pytest.raises(curve.LineageError, match="sha256"):
        trial_curve(copy, tmp_path / "curve")
    assert not (tmp_path / "curve").exists()


# --- The command ---------------------------------------------------------------------------


def test_the_command_builds_the_curve_and_its_figure(tiny_lineage, clean_code, tmp_path, capsys):
    _, b = tiny_lineage
    out = tmp_path / "curve"
    args = [
        "--run",
        str(b),
        "--out",
        str(out),
        "--trial",
        "--episodes",
        "1",
        "--final-episodes",
        "2",
    ]

    curve.main(args)

    assert (out / "curve.png").read_bytes()[:4] == b"\x89PNG"
    _, rows = curve.read_curve(out)
    assert [row["label"] for row in rows] == LABELS
    printed = capsys.readouterr().out
    assert "Figure:" in printed and "step_000000120" in printed

    # A second run continues the same folder: every point is reused, the figure redrawn.
    curve.main(args)
    _, again = curve.read_curve(out)
    assert all(row["reused"] for row in again)
