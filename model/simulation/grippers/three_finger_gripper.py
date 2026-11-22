"""A simple three-finger gripper, defined by our own URDF in assets/urdf/."""

import config
from model.simulation.grippers.base_gripper import BaseGripper


class ThreeFingerGripper(BaseGripper):
    """Three fingers 120 degrees apart, each sliding radially inward.

    Fingers are open at joint position 0 and closed at 0.05, so the gripper
    opens at the *lower* joint limit. The fingers point along +Z.
    """

    @property
    def model_file(self) -> str:
        return str(config.URDF_DIR / "three_finger_gripper.urdf")

    @property
    def finger_joints(self) -> list:
        return [0, 1, 2]

    @property
    def locked_joints(self) -> list:
        return []  # no passive joints to hold still

    @property
    def approach_axis(self) -> tuple:
        return (0.0, 0.0, 1.0)

    @property
    def grasp_offset(self) -> float:
        return 0.09  # finger pads span 0.01-0.15 m above the palm; aim at the middle

    @property
    def open_at_upper(self) -> bool:
        return False
