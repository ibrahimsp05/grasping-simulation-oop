"""Two-fingered (parallel-jaw style) grippers."""

from __future__ import annotations

from .base_gripper import BaseGripper


class TwoFingerGripper(BaseGripper):
    """Shared logic for hands with two opposing fingers, each driven by one
    main joint, with optional fingertip joints that are held rigid.

    Subclasses list the joints; opening and closing targets come from the URDF
    joint limits, so no magic angles are needed.
    """

    finger_joints: tuple[int, int] = (0, 2)
    tip_joints: tuple[int, ...] = ()
    open_at_upper_limit: bool = True
    grip_force: float = 100.0
    finger_max_velocity: float = 1.5

    def _on_loaded(self) -> None:
        for joint in self.tip_joints:  # keep tips straight so they do not curl in
            self._set_joint(joint, self.joint_positions()[joint], self.grip_force)

    def _drive_fingers(self, closed: bool) -> None:
        for joint in self.finger_joints:
            lower, upper = self._joint_limits(joint)
            open_pos, closed_pos = (upper, lower) if self.open_at_upper_limit else (lower, upper)
            self._set_joint(joint, closed_pos if closed else open_pos,
                            self.grip_force, self.finger_max_velocity)


class PR2Gripper(TwoFingerGripper):
    """The PR2 two-finger gripper shipped with pybullet_data (used in the
    module's example scripts)."""

    name = "pr2"
    urdf = "pr2_gripper.urdf"
    approach_axis_local = (1.0, 0.0, 0.0)
    # The fingertip pads span 0.289-0.321 m out from the PR2 base along +x.
    grasp_depth = 0.30
    finger_joints = (0, 2)
    tip_joints = (1, 3)
    finger_friction = 2.0

    @property
    def finger_links(self) -> dict[str, list[int]]:
        return {"left": [0, 1], "right": [2, 3]}
