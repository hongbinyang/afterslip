"""Phase-by-phase checks of the scripted Can controller (milestone 0.5a).

One test per phase, in order, on fixture seeds only. The success-rate measurement itself
(threshold and seed sample fixed beforehand) is a separate step, not these tests.
"""

from __future__ import annotations

import numpy as np
import pytest

from afterslip.control import scripted_can as sc
from afterslip.tasks.robosuite_can import CanTaskConfig, RobosuiteCanTask

pytestmark = pytest.mark.integration

SEEDS = (0, 1, 2)  # fixture seeds
TABLE_Z = 0.8


@pytest.fixture(scope="module")
def task():
    return RobosuiteCanTask(CanTaskConfig())


def _run_until(task, seed: int, phase: sc.Phase, max_steps: int = 300):
    """Run the controller from a fresh episode until it enters `phase`.

    Returns the observation and controller at that moment. Fails if the phase is not
    reached within max_steps.
    """
    controller = sc.ScriptedCanController()
    controller.reset()
    obs = task.reset(seed=seed)
    for _ in range(max_steps):
        action = controller.act(obs)
        assert action.shape == (7,) and np.all(np.abs(action) <= 1), action
        result = task.step(action)
        obs = result.observation
        if controller.phase is phase:
            return obs, controller
        if result.success or result.timeout:
            break
    pytest.fail(f"seed {seed}: never reached {phase.value} (stuck in {controller.phase.value})")


def test_delta_toward_moves_toward_the_goal_within_limits():
    step = sc.delta_toward(np.zeros(3), np.array([0.01, -0.5, 0.0]), gain=10.0)
    assert step.shape == (3,)
    assert np.all(np.abs(step) <= 1)
    assert step[0] > 0 and step[1] < 0 and step[2] == 0
    np.testing.assert_allclose(sc.delta_toward(np.ones(3), np.ones(3), 10.0), np.zeros(3))
    # Values in action units (the controller applies the 0.05 m scale itself), for either
    # clipping choice: small errors are not clipped; one far axis saturates at exactly 1.
    near = sc.delta_toward(np.zeros(3), np.array([0.05, -0.02, 0.0]), gain=10.0)
    np.testing.assert_allclose(near, [0.5, -0.2, 0.0], err_msg="action units, not metres")
    far = sc.delta_toward(np.zeros(3), np.array([0.0, 0.3, 0.0]), gain=10.0)
    np.testing.assert_allclose(far, [0.0, 1.0, 0.0], err_msg="clipped to exactly 1")


@pytest.mark.parametrize("seed", SEEDS)
def test_approach_ends_above_the_can(task, seed):
    obs, controller = _run_until(task, seed, sc.Phase.DESCEND)
    goal = obs["Can_pos"] + [0, 0, controller.config.hover_height]
    assert np.linalg.norm(obs["robot0_eef_pos"] - goal) < 0.015


@pytest.mark.parametrize("seed", SEEDS)
def test_descend_ends_with_the_fingers_around_the_can(task, seed):
    obs, _ = _run_until(task, seed, sc.Phase.GRASP)
    assert np.linalg.norm(obs["Can_to_robot0_eef_pos"]) < 0.02
    assert obs["Can_pos"][2] < TABLE_Z + 0.1  # still standing on the table


@pytest.mark.parametrize("seed", SEEDS)
def test_lift_carries_the_can_up(task, seed):
    obs, controller = _run_until(task, seed, sc.Phase.MOVE)
    assert obs["Can_pos"][2] > controller.config.carry_height - 0.05  # the can came along
    assert np.linalg.norm(obs["Can_to_robot0_eef_pos"]) < 0.03  # and is still held


@pytest.mark.parametrize("seed", SEEDS)
def test_move_ends_above_the_target_bin_with_the_can(task, seed):
    obs, controller = _run_until(task, seed, sc.Phase.RELEASE)
    target = controller.config.target
    assert np.linalg.norm((obs["Can_pos"] - target)[:2]) < 0.05
    assert obs["Can_pos"][2] > TABLE_Z + 0.1  # still in hand, above the bin walls


@pytest.mark.parametrize("seed", SEEDS)
def test_full_episode_puts_the_can_in_its_bin(task, seed):
    controller = sc.ScriptedCanController()
    controller.reset()
    obs = task.reset(seed=seed)
    for _ in range(task.horizon):
        action = controller.act(obs)
        result = task.step(action)
        obs = result.observation
        if result.success or result.timeout:
            break
    assert result.success, f"seed {seed}: ended in {controller.phase.value} without success"


def _arrived_sequence(errors, tolerance=0.01):
    """Feed `errors` to a fresh controller's _arrived; the step index of the first True."""
    controller = sc.ScriptedCanController()
    for i, error in enumerate(errors):
        if controller._arrived(error, tolerance):
            return i
    return None


def test_arrived_within_tolerance_at_once():
    assert _arrived_sequence([0.05, 0.02, 0.009]) == 2


def test_settled_on_a_plateau_just_outside_the_tolerance():
    # Shrinks, then stays at 1.05 cm: progress stops at step 3, settled 10 steps later.
    errors = [0.05, 0.03, 0.02, 0.0105] + [0.0105] * 20
    assert _arrived_sequence(errors) == 3 + 10


def test_not_settled_while_still_making_progress():
    errors = [0.0149 - 0.0011 * i for i in range(4)]  # drops more than 1 mm per step
    assert _arrived_sequence(errors) is None


def test_not_settled_far_from_the_goal():
    assert _arrived_sequence([0.03] * 50) is None  # 3 cm > 1.5 x 1 cm


@pytest.mark.parametrize("seed", (505, 507))  # stalled in DESCEND / MOVE without the settle rule
def test_stalled_phases_end_by_settling(task, seed):
    controller = sc.ScriptedCanController()
    controller.reset()
    obs = task.reset(seed=seed)
    for _ in range(task.horizon):
        result = task.step(controller.act(obs))
        obs = result.observation
        if result.success or result.timeout:
            break
    assert result.success, f"seed {seed}: ended in {controller.phase.value} without success"
