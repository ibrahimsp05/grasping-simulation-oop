"""Two-fingered (parallel-jaw style) grippers."""

from __future__ import annotations

import pybullet as p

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


class Robotiq2F85Gripper(BaseGripper):
    """Robotiq 2F-85 adaptive gripper from the Moodle assets (third, optional
    hand: it works, but its success rate on random sphere samples is low,
    about 7% on the cube and 13% on the cylinder, so balanced collection needs
    many more attempts than for the PR2 or SDH).

    Its real finger is a closed four-bar linkage, which a URDF cannot express,
    so the six driven joints are kept in step in software: every physics step
    the commanded opening angle is ramped towards its goal and all joints get
    that angle times their mimic multiplier. The ramp freezes a little past the
    angle where both pads first touch something, so the grip force stays
    bounded and neither finger can shove the object out.
    """

    name = "robotiq"
    urdf = "grippers/robotiq_2f_85/robotiq.urdf"
    approach_axis_local = (0.0, 0.0, 1.0)
    grasp_depth = 0.135
    finger_friction = 1.5

    master_joint = 0
    #: joint -> multiplier of the master angle (from the URDF mimic tags)
    mimic = {0: 1.0, 5: 1.0, 4: 1.0, 9: 1.0, 2: -1.0, 7: -1.0}
    open_angle = 0.0
    closed_angle = 0.8
    close_speed = 0.8          # rad/s of the commanded angle
    joint_force = 60.0
    contact_squeeze = 0.08     # rad past first two-pad contact

    left_links = (0, 1, 2, 3, 4)
    right_links = (5, 6, 7, 8, 9)

    def __init__(self) -> None:
        super().__init__()
        self._command = self.open_angle
        self._goal = self.open_angle

    @property
    def finger_links(self) -> dict[str, list[int]]:
        return {"left": list(self.left_links), "right": list(self.right_links)}

    def _drive_fingers(self, closed: bool) -> None:
        self._goal = self.closed_angle if closed else self.open_angle
        if not closed:
            self._command = self.open_angle
        self._apply(self._command)

    def _apply(self, angle: float) -> None:
        for joint, m in self.mimic.items():
            self._set_joint(joint, m * angle, self.joint_force)

    def _on_step(self) -> None:
        if self.is_closed and self._command < self._goal:
            links = {c[3] for c in p.getContactPoints(bodyA=self.body_id,
                                                      physicsClientId=self._require_env().client_id)}
            if links & set(self.left_links) and links & set(self.right_links):
                self._goal = min(self._goal, self._command + self.contact_squeeze)
            step = self.close_speed * self._require_env().config.timestep
            self._command = min(self._goal, self._command + step)
        self._apply(self._command)
