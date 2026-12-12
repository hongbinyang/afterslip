"""The learning-curve figure, drawn from the curve's record only (milestone 1.4)."""

from __future__ import annotations

import json

import pytest

from afterslip.evaluation import curve

pytestmark = pytest.mark.unit

HEADER = {"seed_set": "validation", "episodes": 50, "final_episodes": 200}


def row(label, env_steps, status="complete", successes=40, episodes=50, wilson=(0.67, 0.89)):
    data = {"label": label, "env_steps": env_steps, "status": status}
    if status == "complete":
        data.update(
            episodes=episodes,
            successes=successes,
            success_rate=successes / episodes,
            wilson_95=list(wilson),
        )
    return data


ROWS = [
    row("base_policy", 0, successes=45, wilson=(0.79, 0.96)),
    row("step_000120000", 120_000, successes=40, wilson=(0.67, 0.89)),
    row("step_000240000", 240_000, status="refused"),
    row("step_000360000", 360_000, successes=180, episodes=200, wilson=(0.85, 0.93)),
]


def test_checkpoints_are_points_and_pi0_is_the_reference_level():
    data = curve.plot_data(HEADER, ROWS)

    assert data.env_steps == [120_000, 360_000]  # pi_0 is not a point on the curve
    assert data.rates == [0.8, 0.9]
    assert data.episodes == [50, 200]
    assert data.base_rate == 0.9
    assert data.base_interval == (0.79, 0.96)
    assert data.trial is False


def test_error_bars_are_the_distances_to_the_interval_ends():
    data = curve.plot_data(HEADER, ROWS)

    # errorbar draws [rate - below, rate + above]: exactly the recorded Wilson interval.
    assert data.below == pytest.approx([0.8 - 0.67, 0.9 - 0.85])
    assert data.above == pytest.approx([0.89 - 0.8, 0.93 - 0.9])


def test_rows_without_a_result_are_named_not_plotted():
    data = curve.plot_data(HEADER, ROWS)

    assert data.excluded == ["step_000240000 (refused)"]
    assert 240_000 not in data.env_steps


def test_a_curve_without_pi0_has_no_reference_level():
    data = curve.plot_data(HEADER, [row("base_policy", 0, status="failed"), *ROWS[1:]])

    assert data.base_rate is None and data.base_interval is None
    assert data.excluded[0] == "base_policy (failed)"


def test_fixture_seeds_make_a_trial_figure():
    assert curve.plot_data({**HEADER, "seed_set": "fixture"}, ROWS).trial is True


def test_the_figure_shows_what_the_record_says(tmp_path):
    (tmp_path / "curve.json").write_text(json.dumps(HEADER))
    (tmp_path / "curve.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ROWS))

    header, rows = curve.read_curve(tmp_path)
    assert (header, rows) == (HEADER, ROWS)

    path = curve.plot_curve(tmp_path)

    assert path == tmp_path / "curve.png"
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["curve.json", "curve.jsonl", "curve.png"]
