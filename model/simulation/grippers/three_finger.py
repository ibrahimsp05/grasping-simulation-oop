"""Three-fingered grippers."""

from __future__ import annotations

from .base_gripper import BaseGripper


class SchunkSDHGripper(BaseGripper):
    """Schunk Dextrous Hand (SDH) from the module's Moodle assets: two fingers on
    one side and a thumb on the other, each with a proximal and a distal joint.

    Joint map (from the URDF):
        0 knuckle (spread of finger 1)   1 finger_12  2 finger_13
        3 finger_21 (spread of finger 2) 4 finger_22  5 finger_23
        6 thumb base (fixed)             7 thumb_2    8 thumb_3
    """

    name = "sdh"
    urdf = "grippers/threeFingers/sdh/sdh.urdf"
    approach_axis_local = (0.0, 0.0, 1.0)
    grasp_depth = 0.18
    # fingers sit at x=+0.019 and the thumb at x=-0.038, so the centre of the
    # grasp is slightly towards the thumb
    grasp_lateral_offset = (-0.01, 0.0, 0.0)

    spread_joints = (0, 3)
    proximal_joints = (1, 4, 7)
    distal_joints = (2, 5, 8)

    spread_angle = 0.0          # fingers parallel, opposite the thumb
    proximal_open = -0.3
    proximal_closed = 0.8
    distal_open = 0.0
    distal_closed = 0.4
    grip_force = 30.0
    thumb_force_ratio = 2.0     # one thumb opposes two fingers
    thumb_joints = (7, 8)
    finger_max_velocity = 1.0

    @property
    def finger_links(self) -> dict[str, list[int]]:
        return {"finger_1": [0, 1, 2], "finger_2": [3, 4, 5], "thumb": [6, 7, 8]}

    def _on_loaded(self) -> None:
        for joint in self.spread_joints:
            self._set_joint(joint, self.spread_angle, self.grip_force * 4)

    #: once a finger touches something it only pushes this far (rad) past the
    #: contact angle, so one finger cannot shove the object out of the hand
    contact_squeeze = 0.15

    def _drive_fingers(self, closed: bool) -> None:
        self._latched: dict[int, float] = {}
        proximal = self.proximal_closed if closed else self.proximal_open
        distal = self.distal_closed if closed else self.distal_open
        for joints, target in ((self.proximal_joints, proximal), (self.distal_joints, distal)):
            for joint in joints:
                force = self.grip_force * (self.thumb_force_ratio if joint in self.thumb_joints else 1.0)
                self._set_joint(joint, target, force, self.finger_max_velocity)

    def _on_step(self) -> None:
        """While closing, latch each finger shortly past the angle at which it
        first touches something (a crude force-limited grasp controller)."""
        if not self.is_closed:
            return
        touching_links = {c[3] for c in self._contacts_of_hand()}
        joints = self.joint_positions()
        for finger, (prox, dist) in enumerate(zip(self.proximal_joints, self.distal_joints)):
            if prox in self._latched:
                continue
            links = list(self.finger_links.values())[finger]
            if touching_links.intersection(links):
                self._latched[prox] = joints[prox] + self.contact_squeeze
                force = self.grip_force * (self.thumb_force_ratio if prox in self.thumb_joints else 1.0)
                self._set_joint(prox, self._latched[prox], force, self.finger_max_velocity)
                self._set_joint(dist, joints[dist] + self.contact_squeeze, force, self.finger_max_velocity)

    def _contacts_of_hand(self):
        import pybullet as p
        return p.getContactPoints(bodyA=self.body_id, physicsClientId=self._require_env().client_id)
