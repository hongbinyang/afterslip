"""Seed sets, protocol fingerprints and reuse of completed points (milestone 1.4).

Point folders are built by hand here, with the entries curve.reusable reads; real evaluations
are in tests/integration/test_learning_curve.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from afterslip import seeds as seed_ranges
from afterslip.evaluation import curve, nominal
from afterslip.runs import file_sha256

pytestmark = pytest.mark.unit

CLEAN = {"commit": "c" * 40, "branch": "main", "modified": False, "reinflow_commit": "r" * 40}
VERSIONS = {"python": "3.8.20", "torch": "2.4.1", "mujoco": "3.2.6", "robosuite": "1.4.1"}


@pytest.fixture
def clean_code(monkeypatch):
    """The code and libraries as a clean checkout would record them."""
    monkeypatch.setattr(curve.run_records, "code_revision", lambda: dict(CLEAN))
    monkeypatch.setattr(curve.run_records, "versions", lambda: dict(VERSIONS))


def planned(seeds=nominal.TRIAL_SEEDS[:2]) -> dict:
    return curve.planned_identity("k" * 64, "n" * 64, tuple(seeds), "cpu")


def make_point(folder: Path, identity: dict, status: str = "complete", episodes: int | None = None):
    """A point folder as nominal.run_episodes leaves it, holding `identity`'s protocol."""
    folder.mkdir(parents=True)
    config = {
        "checkpoint_sha256": identity["checkpoint_sha256"],
        "normalization_sha256": identity["normalization_sha256"],
        "seed_set": identity["seed_set"],
        "seeds": identity["seeds"],
        "episodes_planned": identity["episodes"],
        "inference_steps": identity["inference_steps"],
        "policy_seed_offset": identity["policy_seed_offset"],
    }
    manifest = {
        "kind": "evaluation",
        "config": config,
        "device": identity["device"],
        "code": {**identity["code"], "branch": "any branch"},
        "versions": identity["versions"],
    }
    (folder / "manifest.json").write_text(json.dumps(manifest))
    n = identity["episodes"] if episodes is None else episodes
    seeds = curve.point_seeds(identity["seed_set"], identity["episodes"])[:n]
    records = [
        {"seed": seed, "policy_hash": identity["checkpoint_sha256"], "success": True, "error": None}
        for seed in seeds
    ]
    (folder / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    result = {
        "checkpoint_sha256": identity["checkpoint_sha256"],
        "seed_set": identity["seed_set"],
        "episodes_completed": n,
        "successes": n,
        "success_rate": 1.0,
        "wilson_95": [round(x, 4) for x in nominal.wilson_interval(n, n)],
    }
    (folder / "summary.json").write_text(json.dumps({"status": status, "result": result}))
    return folder


def edit_json(path: Path, change) -> None:
    """Rewrite a JSON file with `change` applied to its value."""
    data = json.loads(path.read_text())
    change(data)
    path.write_text(json.dumps(data))


def edit_episodes(folder: Path, change) -> None:
    """Rewrite episodes.jsonl with `change` applied to its list of records."""
    path = folder / "episodes.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    change(records)
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


# --- point_seeds ---------------------------------------------------------------------------


def test_validation_points_use_the_first_validation_seeds():
    assert curve.point_seeds("validation", 50) == tuple(range(100_000, 100_050))
    assert curve.point_seeds("validation", 200) == tuple(seed_ranges.M0_VALIDATION)
    # Nested: every intermediate seed is also one of the final point's.
    assert set(curve.point_seeds("validation", 50)) <= set(curve.point_seeds("validation", 200))


def test_fixture_points_use_fixture_seeds_only():
    seeds = curve.point_seeds("fixture", 3)
    assert seeds == nominal.TRIAL_SEEDS[:3]
    assert all(seed in seed_ranges.FIXTURE for seed in seeds)


@pytest.mark.parametrize(
    ("seed_set", "episodes"),
    [("validation", 0), ("validation", 201), ("final_test", 10), ("training", 10), ("", 1)],
)
def test_other_seed_sets_and_counts_are_refused(seed_set, episodes):
    with pytest.raises(ValueError):
        curve.point_seeds(seed_set, episodes)


# --- the protocol's identity and fingerprint ---------------------------------------------------


def test_the_planned_identity_names_every_input_of_a_result(clean_code):
    identity = planned()
    assert identity == {
        "checkpoint_sha256": "k" * 64,
        "normalization_sha256": "n" * 64,
        "seed_set": "fixture",
        "seeds": [nominal.TRIAL_SEEDS[0], nominal.TRIAL_SEEDS[1]],
        "episodes": 2,
        "inference_steps": nominal.INFERENCE_STEPS,
        "policy_seed_offset": nominal.POLICY_SEED_OFFSET,
        "device": "cpu",
        "code": {"commit": "c" * 40, "modified": False, "reinflow_commit": "r" * 40},
        "versions": VERSIONS,
    }


def test_a_recorded_point_gives_back_the_identity_it_was_run_with(clean_code, tmp_path):
    identity = planned()
    assert curve.recorded_identity(make_point(tmp_path / "p", identity)) == identity


def test_the_fingerprint_ignores_key_order_but_nothing_else(clean_code):
    identity = planned()
    reordered = dict(reversed(list(identity.items())))
    assert curve.fingerprint(reordered) == curve.fingerprint(identity)
    assert len(curve.fingerprint(identity)) == 64
    for key, other in [
        ("checkpoint_sha256", "x" * 64),
        ("seeds", [0, 2]),
        ("device", "mps"),
        ("versions", {**VERSIONS, "mujoco": "3.3.0"}),
        ("code", {**identity["code"], "commit": "d" * 40}),
    ]:
        assert curve.fingerprint({**identity, key: other}) != curve.fingerprint(identity), key


# --- reuse ---------------------------------------------------------------------------------


def test_a_complete_point_with_the_same_protocol_is_reused(clean_code, tmp_path):
    identity = planned()
    assert curve.reusable(make_point(tmp_path / "p", identity), identity)


@pytest.mark.parametrize(
    "change",
    ["interrupted", "failed", "one episode missing", "other seeds", "other code", "modified code"],
)
def test_anything_else_is_evaluated_again(clean_code, tmp_path, change):
    identity = planned()
    recorded = dict(identity)
    status, episodes = "complete", None
    if change in ("interrupted", "failed"):
        status = change
    elif change == "one episode missing":
        episodes = identity["episodes"] - 1
    elif change == "other seeds":
        recorded = planned(nominal.TRIAL_SEEDS[:3])
    elif change == "other code":
        recorded["code"] = {**identity["code"], "commit": "d" * 40}
    elif change == "modified code":  # the same commit, with local changes: unknown code
        recorded["code"] = {**identity["code"], "modified": True}
    folder = make_point(tmp_path / "p", recorded, status=status, episodes=episodes)

    assert not curve.reusable(folder, identity)


def test_nothing_is_reused_while_the_code_is_modified(clean_code, monkeypatch, tmp_path):
    folder = make_point(tmp_path / "p", planned())
    monkeypatch.setattr(curve.run_records, "code_revision", lambda: {**CLEAN, "modified": True})
    assert not curve.reusable(folder, planned())


def test_a_folder_without_a_record_is_not_a_result(clean_code, tmp_path):
    (tmp_path / "p").mkdir()
    assert not curve.reusable(tmp_path / "p", planned())


def test_a_killed_run_is_not_a_result(clean_code, tmp_path):
    # A hard kill leaves the manifest and the episodes so far, but never a summary.
    folder = make_point(tmp_path / "p", planned())
    (folder / "summary.json").unlink()
    assert not curve.reusable(folder, planned())


# --- pi_0 ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "damage",
    [
        ("summary.json", '{"status": "comp'),  # cut short
        ("summary.json", '["complete"]'),  # not a record
        ("manifest.json", '{"config": {}}'),  # entries missing
        ("manifest.json", ""),  # empty
    ],
)
def test_a_damaged_record_is_not_a_result(clean_code, tmp_path, damage):
    folder = make_point(tmp_path / "p", planned())
    name, text = damage
    (folder / name).write_text(text)
    assert not curve.reusable(folder, planned())


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.pop("result"),  # only {"status": "complete"}
        lambda d: d["result"].pop("wilson_95"),
        lambda d: d["result"].pop("success_rate"),
        lambda d: d["result"].update(wilson_95=[0.5]),
        lambda d: d["result"].update(successes="2"),
        lambda d: d["result"].update(successes=1),  # the episodes say 2
        lambda d: d["result"].update(episodes_completed=1),
        lambda d: d["result"].update(checkpoint_sha256="x" * 64),
        lambda d: d["result"].update(seed_set="validation"),
        lambda d: d["result"].update(success_rate=0.5),  # 2 of 2 is 1.0
        lambda d: d["result"].update(success_rate=float("nan")),
        lambda d: d["result"].update(success_rate=float("inf")),
        lambda d: d["result"].update(success_rate=True),
        lambda d: d["result"].update(wilson_95=[0.1, 0.9]),  # not Wilson's for 2 of 2
        lambda d: d["result"].update(wilson_95=[d["result"]["wilson_95"][0], float("nan")]),
        lambda d: d["result"].update(wilson_95="0.34-1.0"),
    ],
)
def test_a_summary_without_a_complete_consistent_result_is_not_a_result(
    clean_code, tmp_path, change
):
    folder = make_point(tmp_path / "p", planned())
    edit_json(folder / "summary.json", change)
    assert not curve.reusable(folder, planned())


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r[0].pop("seed"),
        lambda r: r[0].pop("success"),
        lambda r: r[0].update(success="yes"),
        lambda r: r[0].update(error="mujoco: unstable"),
        lambda r: r[0].update(policy_hash="x" * 64),  # another checkpoint's episode
        lambda r: r[1].update(seed=r[0]["seed"]),  # one seed twice
        lambda r: r[0].update(seed=r[0]["seed"] - 1),  # not the planned first seed
        lambda r: r.reverse(),  # last seed first
    ],
)
def test_episode_records_that_disagree_with_the_plan_or_summary_are_not_a_result(
    clean_code, tmp_path, change
):
    folder = make_point(tmp_path / "p", planned())
    edit_episodes(folder, change)
    assert not curve.reusable(folder, planned())


def test_an_unplanned_seed_in_the_middle_is_not_a_result(clean_code, tmp_path):
    # First and last seeds, count and distinctness all as planned: only the middle differs.
    plan = planned(nominal.TRIAL_SEEDS[:3])
    folder = make_point(tmp_path / "p", plan)
    unplanned = next(s for s in nominal.TRIAL_SEEDS if s not in nominal.TRIAL_SEEDS[:3])
    edit_episodes(folder, lambda r: r[1].update(seed=unplanned))
    assert not curve.reusable(folder, plan)


@pytest.mark.parametrize("text", ['{"seed": 1\n{"seed": 2}\n', "[]\n[]\n", None])
def test_unreadable_or_missing_episode_records_are_not_a_result(clean_code, tmp_path, text):
    folder = make_point(tmp_path / "p", planned())
    if text is None:
        (folder / "episodes.jsonl").unlink()
    else:
        (folder / "episodes.jsonl").write_text(text)
    before = {p.name: p.read_bytes() for p in folder.iterdir()}

    assert not curve.reusable(folder, planned())
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before  # left as it was


def test_a_damaged_attempt_is_skipped_and_a_new_attempt_numbered_after_the_highest(
    clean_code, tmp_path
):
    points = tmp_path / "points"
    damaged = make_point(points / "step_000000040" / "attempt-2", planned())
    (damaged / "summary.json").write_text("{")
    (points / "step_000000040" / "attempt-notes").mkdir()  # not an attempt
    written = []

    def evaluate(folder):
        written.append(folder)
        make_point(folder, planned())

    row = curve.evaluate_point("step_000000040", 40, tmp_path / "c.pt", planned(), points, evaluate)

    assert written == [points / "step_000000040" / "attempt-3"]
    assert row["status"] == "complete" and row["reused"] is False
    assert (damaged / "summary.json").read_text() == "{"  # kept as it was


def test_the_base_policy_must_be_the_one_the_lineage_was_trained_from(tmp_path):
    base = tmp_path / "pretrain" / "checkpoint" / "last.pt"
    base.parent.mkdir(parents=True)
    base.write_bytes(b"weights")
    tip = tmp_path / "tip"
    tip.mkdir()
    inputs = {"base_policy": {"path": str(base), "sha256": file_sha256(base)}}
    (tip / "manifest.json").write_text(json.dumps({"kind": "finetuning", "inputs": inputs}))

    assert curve.base_policy(tip, file_sha256(base)) == base
    with pytest.raises(curve.LineageError, match="sha256"):
        curve.base_policy(tip, "0" * 64)
    base.unlink()
    with pytest.raises(curve.LineageError, match="no longer exists"):
        curve.base_policy(tip, "0" * 64)
