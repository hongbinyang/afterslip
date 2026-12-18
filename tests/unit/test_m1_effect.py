"""E1 effect for the M1 report (1.11), on made-up episodes."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "reports" / "m1_effect.py"
spec = importlib.util.spec_from_file_location("m1_effect", SCRIPT)
assert spec is not None and spec.loader is not None
effect = importlib.util.module_from_spec(spec)
spec.loader.exec_module(effect)

pytestmark = pytest.mark.unit


def _episodes(successes, seeds=None, policy_offset=1_000_000):
    seeds = seeds if seeds is not None else range(100000, 100000 + len(successes))
    return {
        s: {"seed": s, "policy_seed": s + policy_offset, "success": ok}
        for s, ok in zip(seeds, successes)
    }


def test_pairs_runs_with_the_base_in_seed_order():
    base = _episodes([True, False, True, False])
    runs = {"b": _episodes([True, True, True, True]), "a": _episodes([False, False, True, True])}
    seeds, base_success, run_success = effect.paired_matrix(base, runs)
    assert seeds == [100000, 100001, 100002, 100003]
    assert base_success.tolist() == [1, 0, 1, 0]
    assert run_success.tolist() == [[0, 0, 1, 1], [1, 1, 1, 1]]  # runs in name order


def test_refuses_runs_on_other_episodes():
    base = _episodes([True, False])
    with pytest.raises(ValueError, match="episodes differ"):
        effect.paired_matrix(base, {"a": _episodes([True, True], seeds=[100000, 100005])})
    with pytest.raises(ValueError, match="policy seed differs"):
        effect.paired_matrix(base, {"a": _episodes([True, True], policy_offset=7)})


def test_identical_policies_give_a_zero_interval():
    base_success = np.array([1, 0, 1, 1, 0], dtype=float)
    run_success = np.tile(base_success, (3, 1))
    assert effect.interval(base_success, run_success, replicates=500) == (0.0, 0.0)


def test_interval_contains_the_point_estimate_and_is_reproducible():
    rng = np.random.default_rng(1)
    base_success = (rng.random(200) < 0.9).astype(float)
    run_success = np.maximum(base_success, (rng.random((5, 200)) < 0.7).astype(float))
    point = run_success.mean() - base_success.mean()
    low, high = effect.interval(base_success, run_success, replicates=2000, seed=3)
    assert low < point < high
    assert low > 0  # every run only adds successes
    assert effect.interval(base_success, run_success, replicates=2000, seed=3) == (low, high)


def _curve(tmp_path, *, complete=True, status="complete", episodes=2, records=2, policy="abc"):
    folder = tmp_path / "points" / "final"
    folder.mkdir(parents=True)
    (folder / "episodes.jsonl").write_text(
        "".join(
            json.dumps({"seed": s, "success": True, "policy_hash": policy, "error": None}) + "\n"
            for s in range(records)
        )
    )
    rows = [
        {"label": "base_policy", "status": "complete", "episodes": 1, "folder": "/x"},
        {
            "label": "step_000080",
            "status": status,
            "episodes": episodes,
            "checkpoint": "/s/runs/00-300000/checkpoints/final_step_000080.pt",
            "checkpoint_sha256": "abc",
            "folder": str(folder),
        },
    ]
    (tmp_path / "curve.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    (tmp_path / "curve.json").write_text(json.dumps({"complete": complete, "final_episodes": 2}))
    return tmp_path


def test_reads_the_final_point_of_a_complete_curve(tmp_path):
    run, episodes = effect.final_point(_curve(tmp_path))
    assert run == "00-300000"
    assert sorted(episodes) == [0, 1]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"complete": False}, "curve is not complete"),
        ({"status": "interrupted"}, "final point is interrupted"),
        ({"episodes": 1}, "not the final point"),
        ({"records": 1}, "1 of 2 episodes"),
        ({"policy": "other"}, "another checkpoint"),
    ],
)
def test_refuses_a_curve_without_a_usable_final_point(tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        effect.final_point(_curve(tmp_path, **change))


def test_refuses_a_repeated_seed_or_an_episode_error(tmp_path):
    path = tmp_path / "episodes.jsonl"
    path.write_text('{"seed": 1, "success": true}\n{"seed": 1, "success": false}\n')
    with pytest.raises(ValueError, match="twice"):
        effect.read_episodes(path)
    path.write_text('{"seed": 1, "success": false, "error": "boom"}\n')
    with pytest.raises(ValueError, match="has an error"):
        effect.read_episodes(path)
