"""Run one grasp in PyBullet and label it success / failure."""

from dataclasses import dataclass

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
    """

    relative_position: tuple
    relative_orientation: tuple  # quaternion [x, y, z, w]
    success: bool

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
        """Try one grasp. The object must already be loaded and at rest."""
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

            gripper.close()
            self.env.step(config.CLOSE_SECONDS)

            relative_pose = self._relative_pose(gripper, obj)
            z_before = obj.get_pose()[0][2]

            lift_pos = grasp.position + np.array([0.0, 0.0, config.LIFT_HEIGHT])
            self._move(
                gripper, grasp.position, lift_pos, grasp.orientation, config.LIFT_SECONDS
            )
            self.env.step(config.HOLD_SECONDS)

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
    def _is_held(gripper: BaseGripper, obj: BaseObject, z_before: float) -> bool:
        """Success = still touching the gripper AND lifted well off the floor."""
        touching = len(p.getContactPoints(gripper.body_id, obj.body_id)) > 0
        rise = obj.get_pose()[0][2] - z_before
        return touching and rise > config.MIN_LIFT_FRACTION * config.LIFT_HEIGHT
