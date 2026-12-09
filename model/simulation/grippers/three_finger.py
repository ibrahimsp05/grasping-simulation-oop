"""Three-finger gripper: Schunk SDH (Moodle assets)."""

from __future__ import annotations

from .base_gripper import BaseGripper


class SchunkSDHGripper(BaseGripper):
    """Schunk Dextrous Hand: two fingers on one side, a thumb on the other,
    each with a proximal (base) and a distal (tip) joint.

    Joint map (from the URDF):
        0 spread of finger 1   1 finger 1 proximal   2 finger 1 distal
        3 spread of finger 2   4 finger 2 proximal   5 finger 2 distal
        6 thumb base (fixed)   7 thumb proximal      8 thumb distal
    """

    name = "sdh"
    urdf = "grippers/threeFingers/sdh/sdh.urdf"
    approach_axis_local = (0.0, 0.0, 1.0)
    grasp_depth = 0.18
    # the fingers sit at x=+0.019 and the thumb at x=-0.038, so the centre of
    # the grasp is slightly towards the thumb
    grasp_lateral_offset = (-0.01, 0.0, 0.0)

    spread_joints = (0, 3)
    proximal_joints = (1, 4, 7)
    distal_joints = (2, 5, 8)
    thumb_joints = (7, 8)

    proximal_open, proximal_closed = -0.3, 0.8   # rad
    distal_open, distal_closed = 0.0, 0.4        # rad
    grip_force = 30.0
    thumb_force_ratio = 2.0      # one thumb pushes against two fingers
    finger_max_velocity = 1.0
    contact_squeeze = 0.15       # rad a finger keeps closing after it touches

    @property
    def finger_links(self) -> dict[str, list[int]]:
        return {"finger_1": [0, 1, 2], "finger_2": [3, 4, 5], "thumb": [6, 7, 8]}

    def _force(self, joint: int) -> float:
        return self.grip_force * (self.thumb_force_ratio if joint in self.thumb_joints else 1.0)

    def _on_loaded(self) -> None:
        # keep both fingers parallel, facing the thumb
        for joint in self.spread_joints:
            self._set_joint(joint, 0.0, self.grip_force * 4)

    def _drive_fingers(self, closed: bool) -> None:
        self._latched: set[int] = set()   # proximal joints that already touched
        proximal = self.proximal_closed if closed else self.proximal_open
        distal = self.distal_closed if closed else self.distal_open
        for joints, target in ((self.proximal_joints, proximal), (self.distal_joints, distal)):
            for joint in joints:
                self._set_joint(joint, target, self._force(joint), self.finger_max_velocity)

    def _on_step(self) -> None:
        """While closing, stop each finger a little past where it first touches
        something (a simple force-limited grasp)."""
        if not self.is_closed:
            return
        touching = {c[3] for c in self._contacts()}
        angles = self.joint_positions()
        links_per_finger = list(self.finger_links.values())
        for links, prox, dist in zip(links_per_finger, self.proximal_joints, self.distal_joints):
            if prox in self._latched or not touching.intersection(links):
                continue
            self._latched.add(prox)
            force = self._force(prox)
            self._set_joint(prox, angles[prox] + self.contact_squeeze, force, self.finger_max_velocity)
            self._set_joint(dist, angles[dist] + self.contact_squeeze, force, self.finger_max_velocity)
