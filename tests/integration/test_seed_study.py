"""A training-seed study with the real trainer (milestone 1.6; design 8.2).

The tiny fine-tuning config of conftest.py (3 iterations, one environment) and a study of two
launches instead of five, so that the runner, the seeds and the run records are checked
end to end in seconds. Whether fine-tuning helps is not checked here.
"""

from __future__ import annotations

import json

import pytest

from afterslip import study
from afterslip.upstream import finetune, seed_study

pytestmark = pytest.mark.integration


CODE = {"commit": "1" * 40, "branch": "main", "modified": False, "reinflow_commit": "2" * 40}


@pytest.fixture(autouse=True)
def committed_code(monkeypatch):
    """A clean checkout, so that the tests also run from a working copy with local changes.

    The manifests written in these tests name it too; what runs is this checkout's code."""
    monkeypatch.setattr(seed_study.runs, "code_revision", lambda: CODE)


@pytest.fixture
def small_study(monkeypatch):
    """Two launches planned, at most three."""
    monkeypatch.setattr(study, "PLANNED", 2)
    monkeypatch.setattr(study, "MAX_LAUNCHES", 3)


def overrides(*extra):
    return [
        *finetune.PILOT_OVERRIDES,
        "train.n_train_itr=3",
        "env.n_envs=1",
        "train.n_steps=10",
        *extra,
    ]


def test_a_study_trains_each_launch_with_its_own_seed(small_study, tiny_run, tmp_path):
    folder = tmp_path / "study"
    seed_study.main(["run", str(folder), *overrides(), "--run", str(tiny_run)])
    table = json.loads((folder / "table.json").read_text())
    assert (table["launches"], table["completed"], table["shortfall"]) == (2, 2, False)
    for k, row in enumerate(table["rows"]):
        manifest = json.loads((folder / row["runs"][0] / "manifest.json").read_text())
        assert manifest["seed"] == row["seed"] == study.seed_for(k)
        assert manifest["config"]["initial_env_seeds"] == [row["seed"], row["seed"]]
    settings = json.loads((folder / "study.json").read_text())
    assert settings["training"]["train"]["n_train_itr"] == 3

    # Running it again starts nothing: the study is done.
    seed_study.main(["run", str(folder), *overrides(), "--run", str(tiny_run)])
    assert len((folder / "launches.jsonl").read_text().splitlines()) == 2


def test_sessions_of_one_launch_and_the_frozen_code(small_study, tiny_run, tmp_path, monkeypatch):
    folder = tmp_path / "study"
    command = ["run", str(folder), *overrides(), "--run", str(tiny_run), "--launches", "1"]
    seed_study.main(command)
    assert json.loads((folder / "table.json").read_text())["launches"] == 1
    frozen = json.loads((folder / "code.json").read_text())
    assert frozen == {"commit": "1" * 40, "reinflow_commit": "2" * 40}

    monkeypatch.setattr(seed_study.runs, "code_revision", lambda: {**CODE, "commit": "3" * 40})
    with pytest.raises(study.StudyError, match="not the study's"):
        seed_study.main(command)
    seed_study.main(["table", str(folder), *overrides(), "--run", str(tiny_run)])  # still works
    assert len((folder / "launches.jsonl").read_text().splitlines()) == 1

    monkeypatch.setattr(seed_study.runs, "code_revision", lambda: CODE)
    seed_study.main(command)
    assert json.loads((folder / "table.json").read_text())["completed"] == 2


def test_a_study_refuses_other_training_settings(small_study, tiny_run, tmp_path):
    folder = tmp_path / "study"
    seed_study.main(["run", str(folder), *overrides(), "--run", str(tiny_run)])
    with pytest.raises(study.StudyError, match="training"):
        seed_study.main(
            ["run", str(folder), *overrides("train.gamma=0.99"), "--run", str(tiny_run)]
        )
    # The device and the checkpoint interval are not training settings (as for a resume).
    seed_study.main(["table", str(folder), *overrides("device=cpu"), "--run", str(tiny_run)])


def test_a_launch_whose_training_differs_from_the_study_is_not_started(tiny_run, tmp_path):
    settings, _ = seed_study.configure(tmp_path, overrides(), tiny_run, None)
    train = seed_study.make_trainer(overrides("train.gamma=0.99"), settings, tiny_run)
    out = tmp_path / "runs" / "00-300000"
    with pytest.raises(study.StudyError, match="differs from the study's settings: training"):
        train(study.seed_for(0), out, None)
    assert not out.exists()
