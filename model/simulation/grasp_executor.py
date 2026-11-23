"""Run one grasp in PyBullet and label it success / failure (or invalid)."""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pybullet as p

import config
from model.simulation.environment import Environment
from model.simulation.grippers.base_gripper import BaseGripper
from model.simulation.objects.base_object import BaseObject
from model.simulation.samplers.base_sampler import GraspPose
from model.simulation.transforms import pose_relative_to, rotate_vector


@dataclass
class GraspResult:
    """Outcome of one grasp attempt.

    The relative pose is the gripper pose in the object frame, measured after
    closing the fingers and *before* lifting.

    A run can be *invalid*: something went wrong in the simulation that has
    nothing to do with how good the grasp was (object not at rest before the
    grasp, or the simulation went NaN). Invalid runs are not failures and must
    not be used as training data. With config.DISCARD_COLLISIONS the gripper
    knocking the object or hitting the floor is also treated as invalid.
    """

    relative_position: tuple
    relative_orientation: tuple  # quaternion [x, y, z, w]
    success: bool
    valid: bool = True
    invalid_reason: str = ""  # why it is invalid; empty when valid

    def features(self) -> list:
        """6D feature vector: x, y, z, roll, pitch, yaw."""
        roll, pitch, yaw = p.getEulerFromQuaternion(self.relative_orientation)
        return [*self.relative_position, roll, pitch, yaw]


class GraspExecutor:
    """Performs: open -> approach pose -> grasp pose -> close -> lift -> hold."""

    def __init__(self, env: Environment) -> None:
        self.env = env

    def execute(
        self, gripper: BaseGripper, obj: BaseObject, grasp: GraspPose
    ) -> GraspResult:
        """Try one grasp. The object must already be loaded and at rest.

        Returns early with an invalid result as soon as a validity check fails.
        """
        object_pose = obj.get_pose()
        if not self._is_at_rest(obj):
            planned = pose_relative_to(grasp.position, grasp.orientation, *object_pose)
            return self._invalid(planned, "object not at rest before the grasp")

        axis = rotate_vector(gripper.approach_axis, grasp.orientation)
        approach_pos = grasp.position - axis * config.APPROACH_DISTANCE

        gripper.load(approach_pos.tolist(), grasp.orientation)
        try:
            gripper.open()
            self.env.step(config.SETTLE_SECONDS)

            self._move(
                gripper,
                approach_pos,
                grasp.position,
                grasp.orientation,
                config.APPROACH_SECONDS,
            )

            if config.DISCARD_COLLISIONS:
                problem = self._approach_problem(gripper, obj, object_pose)
                if problem:
                    return self._invalid(self._relative_pose(gripper, obj), problem)

            gripper.close()
            self.env.step(config.CLOSE_SECONDS)

            relative_pose = self._relative_pose(gripper, obj)
            z_before = obj.get_pose()[0][2]

            lift_pos = grasp.position + np.array([0.0, 0.0, config.LIFT_HEIGHT])
            self._move(
                gripper, grasp.position, lift_pos, grasp.orientation, config.LIFT_SECONDS
            )
            self.env.step(config.HOLD_SECONDS)

            if not self._is_finite(obj):
                return self._invalid(relative_pose, "simulation went unstable (NaN)")

            success = self._is_held(gripper, obj, z_before)
            return GraspResult(*relative_pose, success)
        finally:
            gripper.remove()

    def _move(self, gripper, start, end, orientation, seconds) -> None:
        """Move in a straight line by sliding the constraint a little each step."""
        n_steps = max(1, round(seconds / config.TIMESTEP))
        start, end = np.asarray(start, float), np.asarray(end, float)
        for i in range(1, n_steps + 1):
            gripper.move_to(start + (end - start) * i / n_steps, orientation)
            self.env.step(config.TIMESTEP)

    @staticmethod
    def _relative_pose(gripper: BaseGripper, obj: BaseObject) -> tuple:
        g_pos, g_orn = gripper.get_pose()
        o_pos, o_orn = obj.get_pose()
        return pose_relative_to(g_pos, g_orn, o_pos, o_orn)

    @staticmethod
    def _invalid(relative_pose: tuple, reason: str) -> GraspResult:
        return GraspResult(
            *relative_pose, success=False, valid=False, invalid_reason=reason
        )

    # ---- validity checks ----
    @staticmethod
    def _is_at_rest(obj: BaseObject) -> bool:
        """True if the object is (almost) not moving."""
        linear, angular = p.getBaseVelocity(obj.body_id)
        speed = max(np.linalg.norm(linear), np.linalg.norm(angular))
        return speed < config.MAX_START_SPEED

    @staticmethod
    def _approach_problem(
        gripper: BaseGripper, obj: BaseObject, start_pose: tuple
    ) -> Optional[str]:
        """Check the state right after the approach, before the fingers close.

        Returns the reason if the run is invalid, otherwise None.
        """
        pos, orn = obj.get_pose()
        shift = np.linalg.norm(np.subtract(pos, start_pose[0]))
        # angle between two orientations: 2 * acos(|q1 . q2|)
        dot = min(1.0, abs(float(np.dot(orn, start_pose[1]))))
        tilt = 2 * np.arccos(dot)
        if shift > config.MAX_APPROACH_SHIFT or tilt > config.MAX_APPROACH_TILT:
            return "object pushed away during the approach"

        for contact in p.getContactPoints(bodyA=gripper.body_id):
            touches_other = contact[2] != obj.body_id  # bodyB: floor, not the object
            if touches_other and contact[8] < -config.MAX_PENETRATION:  # distance
                return "gripper pushed into the floor"
        return None

    @staticmethod
    def _is_finite(obj: BaseObject) -> bool:
        """False if the simulation blew up (NaN/inf pose).

        An object knocked far away is NOT a glitch: it is a failed grasp.
        """
        pos, orn = obj.get_pose()
        return bool(np.isfinite(pos).all() and np.isfinite(orn).all())

    @staticmethod
    def _is_held(gripper: BaseGripper, obj: BaseObject, z_before: float) -> bool:
        """Success = still touching the gripper AND lifted well off the floor."""
        touching = len(p.getContactPoints(gripper.body_id, obj.body_id)) > 0
        rise = obj.get_pose()[0][2] - z_before
        return touching and rise > config.MIN_LIFT_FRACTION * config.LIFT_HEIGHT
