"""Two-finger gripper: Robotiq 2F-85 (Moodle assets)."""

from __future__ import annotations

from .base_gripper import BaseGripper


class Robotiq2F85Gripper(BaseGripper):
    """Robotiq 2F-85 parallel gripper.

    The real finger is a closed four-bar linkage, which a URDF cannot model,
    so its six joints are moved together in software: every physics step the
    commanded angle ramps towards the goal and each joint gets
    angle x its mimic multiplier. When both fingers touch something, the goal
    is frozen a little further on, so the grip force stays limited and one
    finger cannot push the object out.
    """

    name = "robotiq"
    urdf = "grippers/robotiq_2f_85/robotiq.urdf"
    approach_axis_local = (0.0, 0.0, 1.0)
    grasp_depth = 0.135
    finger_friction = 1.5

    # joint -> multiplier of the commanded angle (from the URDF mimic tags)
    mimic = {0: 1.0, 5: 1.0, 4: 1.0, 9: 1.0, 2: -1.0, 7: -1.0}
    open_angle = 0.0
    closed_angle = 0.8
    close_speed = 0.8          # rad/s
    joint_force = 60.0
    contact_squeeze = 0.08     # rad to keep closing after both pads touch

    left_links = (0, 1, 2, 3, 4)
    right_links = (5, 6, 7, 8, 9)

    def __init__(self) -> None:
        super().__init__()
        self._command = self.open_angle   # angle sent to the joints now
        self._goal = self.open_angle      # angle we are ramping towards

    @property
    def finger_links(self) -> dict[str, list[int]]:
        return {"left": list(self.left_links), "right": list(self.right_links)}

    def _drive_fingers(self, closed: bool) -> None:
        self._goal = self.closed_angle if closed else self.open_angle
        if not closed:
            self._command = self.open_angle   # opening is instant
        self._apply(self._command)

    def _apply(self, angle: float) -> None:
        """Send `angle` to every linkage joint."""
        for joint, multiplier in self.mimic.items():
            self._set_joint(joint, multiplier * angle, self.joint_force)

    def _on_step(self) -> None:
        """Ramp the fingers closed; stop shortly after both pads touch."""
        if self.is_closed and self._command < self._goal:
            touching = {c[3] for c in self._contacts()}
            if touching & set(self.left_links) and touching & set(self.right_links):
                self._goal = min(self._goal, self._command + self.contact_squeeze)
            step = self.close_speed * self._require_env().config.timestep
            self._command = min(self._goal, self._command + step)
        self._apply(self._command)
