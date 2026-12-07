"""Scripted pick-and-place controller for the Can task (milestone 0.5a).

Moves the can from the table into its bin using only the observation, by sending OSC_POSE
delta actions, one phase at a time:

    APPROACH  move above the can, gripper open, at a safe hover height
    DESCEND   go straight down until the fingers surround the can
    GRASP     close the gripper and wait until it has closed on the can
    LIFT      raise the can clear of the table and the bin walls
    MOVE      carry it horizontally above the target bin
    RELEASE   open the gripper and let the can drop into the bin

It is a reference that needs no learning (FR-DIS-04 may use it to generate evaluation
states).

Frames and units: all positions are in the world frame, metres: x forward, y left, z up.
The table top is at z ≈ 0.8.

Actions (OSC_POSE delta): 7 numbers in [-1, 1]. The first 3 move the end effector by
action * POSITION_SCALE (0.05 m) in x, y, z during one control step (20 Hz); the next 3
rotate it (axis-angle, * 0.5 rad) and stay 0 to hold the start orientation, fingers down;
the 7th is the gripper, -1 open, +1 close. The arm tracks a request with a stiffness, so it
lags behind large requests and, under load, settles short of the goal.

Observations: robosuite's observation dict (key -> NumPy array, keys defined by robosuite's
sensors). Used here, all in metres:
    robot0_eef_pos (3)       gripper point between the fingertips, world frame
    Can_pos (3)              can centre, world frame (z ≈ 0.86 standing on the table)
    robot0_gripper_qpos (2)  finger positions: ≈ ±0.039 open, ±0.025 on the can, ±0.001 shut
Can_to_robot0_eef_pos is not used: it is in the gripper's frame, not the world frame, so it
is not Can_pos - robot0_eef_pos.
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass, field

import numpy as np

# Where robosuite's PickPlaceCan wants the can: the centre of its bin quadrant (world frame,
# m). Read from the environment (env.target_bin_placements[3], object "Can") at robosuite
# 1.4.1; `target_from_env` reads it.
CAN_TARGET = np.array([0.1975, 0.4025, 0.8])
POSITION_SCALE = 0.05  # metres per unit of action in x, y, z (controller output_max)
GRIPPER_OPEN, GRIPPER_CLOSE = -1.0, 1.0


class Phase(enum.Enum):
    APPROACH = "approach"
    DESCEND = "descend"
    GRASP = "grasp"
    LIFT = "lift"
    MOVE = "move"
    RELEASE = "release"
    DONE = "done"


@dataclass
class ScriptedCanConfig:
    """Tunable numbers. Start with these; change them only with a reason you can state."""

    hover_height: float = 0.10  # above the can's centre while approaching (m)
    grasp_height: float = 0.0  # end effector relative to the can's centre when grasping (m)
    carry_height: float = 1.05  # world z while carrying: clear of the bin walls (m)
    position_tolerance: float = 0.01  # "arrived" when closer than this (m)
    place_tolerance: float = 0.03  # "above the bin" when closer than this in x, y (m)
    gain: float = 10.0  # action per metre of error, before clipping to [-1, 1]
    grasp_steps: int = 10  # control steps to wait for the gripper to close
    release_steps: int = 10  # control steps to wait after opening
    settle_steps: int = 10  # "settled" after this many steps without progress
    settle_factor: float = 1.5  # settled only within settle_factor * tolerance
    progress_step: float = 0.001  # an error drop smaller than this is no progress (m)
    target: np.ndarray = field(default_factory=lambda: CAN_TARGET.copy())


def target_from_env(env) -> np.ndarray:
    """The can's bin target from a robosuite PickPlaceCan environment (world frame)."""
    return np.asarray(env.target_bin_placements[env.obj_names.index("Can")], dtype=float)


def delta_toward(current: np.ndarray, goal: np.ndarray, gain: float) -> np.ndarray:
    """The x, y, z part of an action that moves `current` toward `goal`.

    A proportional step, gain * (goal - current), clipped to [-1, 1] per axis. The result is
    in action units, not metres (see POSITION_SCALE).
    """
    # Per-axis clip: bends the path only beyond 1/gain (10 cm); exact near the goal.
    return np.clip(gain * (goal - current), -1.0, 1.0)


class ScriptedCanController:
    """Phase machine: call `reset` at the start of an episode, then `act` every step."""

    def __init__(self, config: ScriptedCanConfig | None = None) -> None:
        self.config = config or ScriptedCanConfig()
        self.reset()

    def reset(self) -> None:
        self.phase = Phase.APPROACH
        self.steps_in_phase = 0
        self._reset_progress()

    def _reset_progress(self) -> None:
        """Forget the error history; called at the start of every phase."""
        self.best_error = math.inf  # smallest error so far in this phase (m)
        self.steps_without_progress = 0  # steps since best_error last dropped by progress_step

    def act(self, obs: dict) -> np.ndarray:
        """One 7-D action for this step; advances the phase when its goal is reached."""
        handlers = {
            Phase.APPROACH: self._approach,
            Phase.DESCEND: self._descend,
            Phase.GRASP: self._grasp,
            Phase.LIFT: self._lift,
            Phase.MOVE: self._move,
            Phase.RELEASE: self._release,
            Phase.DONE: lambda obs: (np.zeros(3), GRIPPER_OPEN, None),
        }
        xyz, gripper, next_phase = handlers[self.phase](obs)
        self.steps_in_phase += 1
        if next_phase is not None and next_phase is not self.phase:
            self.phase, self.steps_in_phase = next_phase, 0
            self._reset_progress()
        return np.concatenate([xyz, np.zeros(3), [gripper]])

    def _arrived(self, error: float, tolerance: float) -> bool:
        """Has the gripper arrived, or settled close enough to the goal?

        `error` is this step's distance to the phase's goal (m), as the handler measures it;
        `tolerance` is the phase's tolerance (m). Called once per step, from the handler.

        Arrived: error < tolerance.
        Settled: the error has not dropped by at least config.progress_step below
        best_error for config.settle_steps steps, and error < config.settle_factor *
        tolerance. The bound keeps a phase from ending far from a safe grasp or placement.

        Why: on fixture seeds 500-699 the error levelled off just outside a fixed tolerance
        on 32 of 200 episodes (1.0-1.1 cm against 1 cm in DESCEND, 3.1-3.3 cm against 3 cm in
        MOVE), so the phase never ended. In MOVE this fits the steady-state error of
        proportional control under the can's load; in DESCEND, before any load, the cause is
        not established.

        Uses self.best_error and self.steps_without_progress, which `act` resets at the
        start of every phase.
        """
        if error < tolerance:
            return True
        if error < self.best_error - self.config.progress_step:
            self.best_error = error
            self.steps_without_progress = 0
        else:
            self.steps_without_progress += 1
        return (
            self.steps_without_progress >= self.config.settle_steps
            and error < self.config.settle_factor * tolerance
        )

    # Each handler returns (xyz action, gripper action, next phase or None to stay).

    def _approach(self, obs: dict):
        """Go to hover_height above the can, gripper open.

        Next phase: DESCEND when within position_tolerance of that point. The goal is
        recomputed from `obs` every step, so it follows the can if it is nudged.
        """
        goal = obs["Can_pos"] + [0.0, 0.0, self.config.hover_height]
        eef = obs["robot0_eef_pos"]
        xyz = delta_toward(eef, goal, self.config.gain)
        next_phase = (
            Phase.DESCEND if np.linalg.norm(goal - eef) < self.config.position_tolerance else None
        )
        return xyz, GRIPPER_OPEN, next_phase

    def _descend(self, obs: dict):
        """Go straight down to grasp_height relative to the can, gripper open.

        Next phase: GRASP when within position_tolerance. Tracking the can's x and y on the
        way down keeps the fingers off its lid.
        """
        goal = obs["Can_pos"] + [0.0, 0.0, self.config.grasp_height]
        eef = obs["robot0_eef_pos"]
        xyz = delta_toward(eef, goal, self.config.gain)
        next_phase = (
            Phase.GRASP
            if self._arrived(float(np.linalg.norm(goal - eef)), self.config.position_tolerance)
            else None
        )
        return xyz, GRIPPER_OPEN, next_phase

    def _grasp(self, obs: dict):
        """Hold position and close the gripper.

        Next phase: LIFT after grasp_steps steps. Not checked: whether the fingers closed on
        the can or on nothing (robot0_gripper_qpos would tell).
        """
        xyz = np.zeros(3)
        next_phase = Phase.LIFT if self.steps_in_phase >= self.config.grasp_steps else None
        return xyz, GRIPPER_CLOSE, next_phase

    def _lift(self, obs: dict):
        """Rise straight up to carry_height, gripper closed.

        The goal is absolute: the can is in the hand and moves with the gripper. Next phase:
        MOVE when within position_tolerance in z.
        """
        eef = obs["robot0_eef_pos"]
        goal = np.array([eef[0], eef[1], self.config.carry_height])
        xyz = delta_toward(eef, goal, self.config.gain)
        next_phase = Phase.MOVE if abs(goal[2] - eef[2]) < self.config.position_tolerance else None
        return xyz, GRIPPER_CLOSE, next_phase

    def _move(self, obs: dict):
        """Carry the can above the target at carry_height, gripper closed.

        Next phase: RELEASE when within place_tolerance in x and y. With the can in hand,
        proportional control leaves a steady-state error of about 2-3 cm (the command
        shrinks with the error until it only balances the load), so place_tolerance is
        3 cm rather than position_tolerance.
        """
        eef = obs["robot0_eef_pos"]
        target = self.config.target
        goal = np.array([target[0], target[1], self.config.carry_height])
        xyz = delta_toward(eef, goal, self.config.gain)
        next_phase = (
            Phase.RELEASE
            if self._arrived(float(np.linalg.norm((goal - eef)[:2])), self.config.place_tolerance)
            else None
        )
        return xyz, GRIPPER_CLOSE, next_phase

    def _release(self, obs: dict):
        """Hold position and open the gripper.

        Next phase: DONE after release_steps steps.
        """
        xyz = np.zeros(3)
        next_phase = Phase.DONE if self.steps_in_phase >= self.config.release_steps else None
        return xyz, GRIPPER_OPEN, next_phase
