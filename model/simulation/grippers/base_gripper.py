"""Abstract floating gripper.

The gripper is a URDF body held in the air by a fixed constraint (an
"invisible hand"). Moving the constraint, instead of teleporting the body,
keeps the physics realistic when the fingers hit the object.

Template method: loading, moving, pose/contact queries and cleanup are the
same for every hand and are written once here. A subclass only gives its
URDF, a few geometry numbers and how to drive its finger joints.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np
import pybullet as p

from ..config import ASSETS_DIR
from ..environment import SimulationEnvironment, quiet_native_output
from ..contacts import ContactPoint, ContactSummary
from ..exceptions import SimulationError
from ..geometry import Pose, orientation_for_approach
from ..objects.base_object import BaseObject


class BaseGripper(ABC):
    """Shared behaviour of every floating gripper."""

    name: str = "gripper"            # registry key
    urdf: str = ""                   # path relative to assets/urdf
    # axis (gripper base frame) pointing from the palm towards the fingertips
    approach_axis_local: tuple[float, float, float] = (0.0, 0.0, 1.0)
    # distance from the base origin to the point between the fingers
    grasp_depth: float = 0.1
    # sideways shift of that point, for hands that are not symmetric
    grasp_lateral_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    finger_friction: float = 1.0     # friction of every gripper link

    def __init__(self) -> None:
        self._env: SimulationEnvironment | None = None
        self._body_id: int | None = None
        self._constraint_id: int | None = None
        self._target: Pose | None = None    # where the constraint is holding the hand
        self.is_closed = False

    # ------------------------------------------------ what a subclass provides
    @property
    @abstractmethod
    def finger_links(self) -> dict[str, list[int]]:
        """{finger name: [link indices]}, used to count contacts per finger."""

    @abstractmethod
    def _drive_fingers(self, closed: bool) -> None:
        """Send motor commands that open (closed=False) or close the hand."""

    def _on_loaded(self) -> None:
        """Optional one-off setup after loading (e.g. lock a joint)."""

    def _on_step(self) -> None:
        """Optional code run before every physics step (finger control)."""

    # -------------------------------------------------------- load / remove
    def load(self, env: SimulationEnvironment, pose: Pose) -> int:
        """Spawn the hand at `pose`, pinned by a fixed constraint, fingers open."""
        self.remove()
        cid = env.client_id
        with quiet_native_output():
            body = p.loadURDF(str(ASSETS_DIR / self.urdf), pose.position, pose.orientation,
                              physicsClientId=cid)
        self._env, self._body_id = env, body
        # parent -1 = the world, so this pins the hand's base in space
        self._constraint_id = p.createConstraint(
            body, -1, -1, -1, p.JOINT_FIXED, [0, 0, 0], [0, 0, 0],
            pose.position, childFrameOrientation=pose.orientation, physicsClientId=cid)
        self._target = pose
        for link in range(-1, p.getNumJoints(body, physicsClientId=cid)):
            p.changeDynamics(body, link, lateralFriction=self.finger_friction,
                             physicsClientId=cid)
        self._on_loaded()
        env.add_step_hook(self._on_step)
        self.open()
        return body

    def remove(self) -> None:
        """Delete the hand and its constraint (safe to call twice)."""
        env = self._env
        if env is not None:
            env.remove_step_hook(self._on_step)
            if env.is_connected and self._body_id is not None:
                p.removeConstraint(self._constraint_id, physicsClientId=env.client_id)
                p.removeBody(self._body_id, physicsClientId=env.client_id)
        self._body_id = self._constraint_id = self._target = None
        self.is_closed = False

    # ------------------------------------------------------------- fingers
    def open(self) -> None:
        self.is_closed = False
        self._drive_fingers(closed=False)

    def close(self) -> None:
        self.is_closed = True
        self._drive_fingers(closed=True)

    # -------------------------------------------------------------- motion
    def move_to(self, pose: Pose, seconds: float) -> None:
        """Slide in a straight line to `pose` over `seconds`, stepping the physics."""
        env = self._require_env()
        start = np.asarray(self._target.position)
        end = np.asarray(pose.position)
        n = env.config.steps(seconds)
        for i in range(1, n + 1):
            pos = start + (end - start) * (i / n)
            p.changeConstraint(self._constraint_id, jointChildPivot=pos.tolist(),
                               jointChildFrameOrientation=pose.orientation,
                               maxForce=env.config.constraint_force,
                               physicsClientId=env.client_id)
            env.step()
        self._target = pose

    # ----------------------------------------------------- grasp geometry
    def orientation_for(self, direction: Sequence[float], roll: float = 0.0) -> list[float]:
        """Hand orientation whose approach axis points along `direction`."""
        return orientation_for_approach(self.approach_axis_local, direction, roll)

    @property
    def grasp_center_local(self) -> np.ndarray:
        """The point between the fingers, in the hand's base frame."""
        return (np.asarray(self.approach_axis_local, float) * self.grasp_depth
                + np.asarray(self.grasp_lateral_offset, float))

    def base_pose_for_grasp_point(self, grasp_point: Sequence[float],
                                  orientation: Sequence[float]) -> Pose:
        """Base pose that puts the point between the fingers at `grasp_point`."""
        offset = Pose((0, 0, 0), tuple(orientation)).rotate_vector(self.grasp_center_local)
        return Pose.from_arrays(np.asarray(grasp_point, float) - offset, orientation)

    # ------------------------------------------------------------- queries
    @property
    def body_id(self) -> int:
        if self._body_id is None:
            raise SimulationError(f"{self.name} has not been loaded")
        return self._body_id

    def get_pose(self) -> Pose:
        pos, orn = p.getBasePositionAndOrientation(self.body_id,
                                                   physicsClientId=self._require_env().client_id)
        return Pose.from_arrays(pos, orn)

    def joint_positions(self) -> list[float]:
        cid = self._require_env().client_id
        return [p.getJointState(self.body_id, j, physicsClientId=cid)[0]
                for j in range(p.getNumJoints(self.body_id, physicsClientId=cid))]

    def contact_counts(self, obj: BaseObject) -> dict[str, int]:
        """Number of contact points between each finger and `obj`."""
        counts = {finger: 0 for finger in self.finger_links}
        for c in self._contacts(obj):
            for finger, links in self.finger_links.items():
                if c[3] in links:  # c[3] = link index on the gripper
                    counts[finger] += 1
        return counts

    def contact_summary(self, obj: BaseObject) -> ContactSummary:
        """Every contact point with `obj`: position and normal in the object
        frame, normal and friction force, and the friction coefficient."""
        cid = self._require_env().client_id
        object_pose = obj.get_pose()
        finger_of = {link: f for f, links in self.finger_links.items() for link in links}
        points = []
        for c in self._contacts(obj):
            # Bullet combines the two bodies' friction by multiplying them
            mu = (p.getDynamicsInfo(self.body_id, c[3], physicsClientId=cid)[1]
                  * p.getDynamicsInfo(obj.body_id, c[4], physicsClientId=cid)[1])
            points.append(ContactPoint.from_pybullet(c, object_pose, finger_of.get(c[3]), mu))
        return ContactSummary(points, list(self.finger_links))

    def is_touching(self, obj: BaseObject) -> bool:
        return len(self._contacts(obj)) > 0

    # ------------------------------------------------------------- helpers
    def _contacts(self, obj: BaseObject | None = None):
        """Contact points of the hand (with `obj`, or with anything)."""
        cid = self._require_env().client_id
        if obj is None:
            return p.getContactPoints(bodyA=self.body_id, physicsClientId=cid)
        return p.getContactPoints(self.body_id, obj.body_id, physicsClientId=cid)

    def _require_env(self) -> SimulationEnvironment:
        if self._env is None:
            raise SimulationError(f"{self.name} has not been loaded")
        return self._env

    def _set_joint(self, joint: int, target: float, force: float,
                   max_velocity: float | None = None) -> None:
        """Position-control one joint towards `target` with at most `force`."""
        kwargs = {"force": force}
        if max_velocity is not None:
            kwargs["maxVelocity"] = max_velocity
        p.setJointMotorControl2(self.body_id, joint, p.POSITION_CONTROL, targetPosition=target,
                                physicsClientId=self._require_env().client_id, **kwargs)
