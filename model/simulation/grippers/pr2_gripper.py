"""The PR2 parallel gripper that ships with pybullet_data."""

from model.simulation.grippers.base_gripper import BaseGripper


class PR2Gripper(BaseGripper):
    """Two-finger gripper. Joint numbers come from inspecting the URDF."""

    @property
    def model_file(self) -> str:
        return "pr2_gripper.urdf"

    @property
    def finger_joints(self) -> list:
        return [0, 2]  # left and right main finger joints

    @property
    def locked_joints(self) -> list:
        return [1, 3]  # fingertip joints, locked so they do not pinch the edges

    @property
    def approach_axis(self) -> tuple:
        return (1.0, 0.0, 0.0)  # fingers point along +X of the gripper frame

    @property
    def grasp_offset(self) -> float:
        return 0.29  # puts the finger pads level with the object centre
