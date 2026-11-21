"""Abstract floating gripper.

A gripper is a URDF body held in space by a fixed constraint (an "invisible
hand"). Moving the constraint target, instead of teleporting the body, keeps
the physics consistent when the fingers touch the object.

Everything that is the same for every gripper (loading, the constraint,
straight-line motion, pose and contact queries, cleanup) lives here. A concrete
gripper only provides its URDF, its geometry constants and how to drive its
finger joints, which is what lets the project add a new hand without copying
code.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Sequence

import numpy as np
import pybullet as p

from ..config import ASSETS_DIR
from ..environment import SimulationEnvironment, quiet_native_output
from ..exceptions import AssetNotFoundError, SimulationError
from ..geometry import Pose, orientation_for_approach
from ..objects.base_object import BaseObject


class BaseGripper(ABC):
    """Common behaviour of every floating gripper."""

    #: registry key and display name
    name: str = "gripper"
    #: path of the URDF, relative to assets/urdf or to pybullet_data
    urdf: str = ""
    #: gripper base-frame axis pointing from the palm towards the fingertips
    approach_axis_local: tuple[float, float, float] = (0.0, 0.0, 1.0)
    #: distance from the base origin to the grasp centre along the approach axis
    grasp_depth: float = 0.1
    #: optional sideways offset (base frame) of the grasp centre, for hands whose
    #: fingers are not symmetric about the approach axis
    grasp_lateral_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    #: lateral friction applied to every gripper link
    finger_friction: float = 1.0

    def __init__(self) -> None:
        self._env: SimulationEnvironment | None = None
        self._body_id: int | None = None
        self._constraint_id: int | None = None
        self._target: Pose | None = None
        self._is_closed = False

    # ======================================================= subclass contract
    @property
    @abstractmethod
    def finger_links(self) -> dict[str, list[int]]:
        """{finger name: [link indices]} used to count contacts per finger."""

    @abstractmethod
    def _drive_fingers(self, closed: bool) -> None:
        """Send joint motor commands that open (closed=False) or close the hand."""

    def _on_loaded(self) -> None:
        """Hook for one-off setup after the URDF is loaded (joint locks etc.)."""

    def _on_step(self) -> None:
        """Hook run before every physics step while the gripper exists."""

    # ================================================================ loading
    def urdf_path(self) -> str:
        """Absolute path of a bundled URDF, or the bare name for pybullet_data."""
        local = ASSETS_DIR / self.urdf
        if local.is_file():
            return str(local)
        if Path(self.urdf).suffix == ".urdf" and "/" not in self.urdf:
            return self.urdf  # resolved through pybullet_data's search path
        raise AssetNotFoundError(f"URDF for {self.name} not found at {local}")

    def load(self, env: SimulationEnvironment, pose: Pose) -> int:
        """Spawn the gripper at `pose`, pinned by a fixed constraint, fingers open."""
        if self._body_id is not None:
            self.remove()
        cid = env.client_id
        try:
            with quiet_native_output():
                body = p.loadURDF(self.urdf_path(), pose.position, pose.orientation,
                                  physicsClientId=cid)
        except p.error as exc:
            raise AssetNotFoundError(f"could not load {self.name}: {exc}") from exc
        self._env, self._body_id = env, body
        self._constraint_id = p.createConstraint(
            body, -1, -1, -1, p.JOINT_FIXED, [0, 0, 0], [0, 0, 0],
            pose.position, childFrameOrientation=pose.orientation, physicsClientId=cid)
        self._target = pose
        for link in range(-1, self.num_joints):
            p.changeDynamics(body, link, lateralFriction=self.finger_friction,
                             physicsClientId=cid)
        self._on_loaded()
        env.add_step_hook(self._on_step)
        self.open()
        return body

    def remove(self) -> None:
        env = self._env
        if env is not None:
            env.remove_step_hook(self._on_step)
            if env.is_connected:
                if self._constraint_id is not None:
                    p.removeConstraint(self._constraint_id, physicsClientId=env.client_id)
                if self._body_id is not None:
                    p.removeBody(self._body_id, physicsClientId=env.client_id)
        self._body_id = self._constraint_id = self._target = None
        self._is_closed = False

    # ================================================================ fingers
    def open(self) -> None:
        self._is_closed = False
        self._drive_fingers(closed=False)

    def close(self) -> None:
        self._is_closed = True
        self._drive_fingers(closed=True)

    @property
    def is_closed(self) -> bool:
        return self._is_closed

    # ================================================================= motion
    def move_to(self, pose: Pose, seconds: float) -> None:
        """Glide in a straight line to `pose` over `seconds` of simulated time,
        stepping the physics as it goes."""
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

    def orientation_for(self, direction: Sequence[float], roll: float = 0.0) -> list[float]:
        """Gripper orientation whose approach axis points along world `direction`."""
        return orientation_for_approach(self.approach_axis_local, direction, roll)

    def base_pose_for_grasp_point(self, grasp_point: Sequence[float],
                                  orientation: Sequence[float]) -> Pose:
        """Base pose that puts the grasp centre (between the fingers) at `grasp_point`."""
        rotation = Pose((0, 0, 0), tuple(orientation))
        base = np.asarray(grasp_point, float) - rotation.rotate_vector(self.grasp_center_local)
        return Pose.from_arrays(base, orientation)

    @property
    def grasp_center_local(self) -> np.ndarray:
        """Point between the fingers where the object should end up (base frame)."""
        return (np.asarray(self.approach_axis_local, float) * self.grasp_depth
                + np.asarray(self.grasp_lateral_offset, float))

    # ================================================================ queries
    @property
    def body_id(self) -> int:
        if self._body_id is None:
            raise SimulationError(f"{self.name} has not been loaded")
        return self._body_id

    @property
    def num_joints(self) -> int:
        return p.getNumJoints(self.body_id, physicsClientId=self._require_env().client_id)

    def get_pose(self) -> Pose:
        pos, orn = p.getBasePositionAndOrientation(self.body_id,
                                                   physicsClientId=self._require_env().client_id)
        return Pose.from_arrays(pos, orn)

    def approach_axis_world(self) -> np.ndarray:
        return self.get_pose().rotate_vector(self.approach_axis_local)

    def joint_positions(self) -> list[float]:
        cid = self._require_env().client_id
        return [p.getJointState(self.body_id, j, physicsClientId=cid)[0]
                for j in range(self.num_joints)]

    def contact_counts(self, obj: BaseObject) -> dict[str, int]:
        """Number of contact points between each finger and `obj`."""
        cid = self._require_env().client_id
        contacts = p.getContactPoints(self.body_id, obj.body_id, physicsClientId=cid)
        counts = {finger: 0 for finger in self.finger_links}
        for c in contacts:
            for finger, links in self.finger_links.items():
                if c[3] in links:
                    counts[finger] += 1
        return counts

    def is_touching(self, obj: BaseObject) -> bool:
        cid = self._require_env().client_id
        return len(p.getContactPoints(self.body_id, obj.body_id, physicsClientId=cid)) > 0

    # =============================================================== helpers
    def _require_env(self) -> SimulationEnvironment:
        if self._env is None:
            raise SimulationError(f"{self.name} has not been loaded")
        return self._env

    def _set_joint(self, joint: int, target: float, force: float,
                   max_velocity: float | None = None) -> None:
        kwargs = {"force": force}
        if max_velocity is not None:
            kwargs["maxVelocity"] = max_velocity
        p.setJointMotorControl2(self.body_id, joint, p.POSITION_CONTROL,
                                targetPosition=target,
                                physicsClientId=self._require_env().client_id, **kwargs)

    def _joint_limits(self, joint: int) -> tuple[float, float]:
        info = p.getJointInfo(self.body_id, joint, physicsClientId=self._require_env().client_id)
        return info[8], info[9]

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"
