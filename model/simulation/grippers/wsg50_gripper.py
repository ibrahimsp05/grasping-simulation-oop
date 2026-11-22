"""The WSG50 parallel gripper that ships with pybullet_data (an SDF model)."""

import pybullet as p

from model.simulation.grippers.base_gripper import BaseGripper


class WSG50Gripper(BaseGripper):
    """Two prismatic fingers sliding along X; fingers point along +Z.

    Measured from the model: fingers are open at joint position -0.01 (about
    12 cm gap) and closed at 0.05, so it opens at the *lower* joint limit.
    """

    @property
    def model_file(self) -> str:
        return "gripper/wsg50_one_motor_gripper_new_free_base.sdf"

    @property
    def finger_joints(self) -> list:
        return [4, 6]  # left and right sliding finger joints

    @property
    def locked_joints(self) -> list:
        return [1, 2, 3]  # passive motor and hinge links, kept still

    @property
    def approach_axis(self) -> tuple:
        return (0.0, 0.0, 1.0)  # fingers point along +Z of the gripper frame

    @property
    def grasp_offset(self) -> float:
        return 0.19  # finger pads span 0.11-0.26 m above the base; aim at the middle

    @property
    def open_at_upper(self) -> bool:
        return False

    @property
    def finger_close_seconds(self) -> float:
        return 0.25  # measured: this gripper grasps better the faster it closes

    def _create_body(self, position, orientation) -> int:
        """SDF files load with loadSDF, which cannot set a pose: reset it after."""
        body_id = p.loadSDF(self.model_file)[0]
        p.resetBasePositionAndOrientation(body_id, position, orientation)
        return body_id
