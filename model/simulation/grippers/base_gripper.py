"""Abstract gripper: all shared PyBullet logic lives here, subclasses give data."""

from abc import ABC, abstractmethod

import pybullet as p

import config


class BaseGripper(ABC):
    """A floating gripper pinned to the world by a movable fixed constraint.

    Moving the constraint (instead of teleporting the body) keeps the physics
    consistent. A new gripper type only has to describe itself through the
    abstract properties below; it never re-implements load/open/close/move.
    """

    def __init__(self) -> None:
        self.body_id = None
        self.constraint_id = None

    # ---- what a subclass must describe ----
    @property
    @abstractmethod
    def model_file(self) -> str:
        """URDF/SDF file name inside pybullet_data, or an absolute path."""

    @property
    @abstractmethod
    def finger_joints(self) -> list:
        """Indices of the joints that open and close the gripper."""

    @property
    @abstractmethod
    def locked_joints(self) -> list:
        """Indices of joints held still, e.g. fingertips or passive linkages."""

    @property
    @abstractmethod
    def approach_axis(self) -> tuple:
        """Axis (in the gripper frame) pointing from the palm towards the fingers."""

    @property
    @abstractmethod
    def grasp_offset(self) -> float:
        """Distance (m) from gripper base to object centre when grasping."""

    @property
    def open_at_upper(self) -> bool:
        """True if the finger joints are open at their upper limit."""
        return True

    @property
    def finger_close_seconds(self) -> float:
        """Time (s) the fingers take to close. Override if a gripper grasps better
        faster or slower; the default is config.FINGER_CLOSE_SECONDS."""
        return config.FINGER_CLOSE_SECONDS

    # ---- shared behaviour ----
    def load(self, position, orientation) -> None:
        """Create the gripper body at a pose and pin it to the world."""
        self.body_id = self._create_body(position, orientation)
        self.constraint_id = p.createConstraint(
            parentBodyUniqueId=self.body_id,
            parentLinkIndex=-1,
            childBodyUniqueId=-1,  # -1 = the world
            childLinkIndex=-1,
            jointType=p.JOINT_FIXED,
            jointAxis=[0, 0, 0],
            parentFramePosition=[0, 0, 0],
            childFramePosition=position,
            childFrameOrientation=orientation,
        )
        for link in range(-1, p.getNumJoints(self.body_id)):  # -1 = the base
            p.changeDynamics(self.body_id, link, lateralFriction=config.FRICTION)
        self._lock_joints()

    def open(self) -> None:
        """Command the fingers to their open position."""
        self._set_fingers(open_fingers=True)

    def close(self) -> None:
        """Command the fingers to their closed position."""
        self._set_fingers(open_fingers=False)

    def move_to(self, position, orientation) -> None:
        """Slide the constraint target; the gripper follows on the next steps."""
        p.changeConstraint(
            self.constraint_id,
            jointChildPivot=list(position),
            jointChildFrameOrientation=orientation,
            maxForce=config.CONSTRAINT_FORCE,
        )

    def get_pose(self) -> tuple:
        """Current (position, orientation) of the gripper base in the world."""
        return p.getBasePositionAndOrientation(self.body_id)

    def remove(self) -> None:
        """Delete the constraint and body so repeated attempts do not leak."""
        if self.constraint_id is not None:
            p.removeConstraint(self.constraint_id)
        if self.body_id is not None:
            p.removeBody(self.body_id)
        self.body_id = None
        self.constraint_id = None

    # ---- internals ----
    def _create_body(self, position, orientation) -> int:
        """Load the model file and return its body id. Override for SDF files."""
        return p.loadURDF(
            self.model_file, basePosition=position, baseOrientation=orientation
        )

    def _set_fingers(self, open_fingers: bool) -> None:
        for joint in self.finger_joints:
            info = p.getJointInfo(self.body_id, joint)
            lower, upper = info[8], info[9]  # joint limits from the model
            open_pos, closed_pos = (
                (upper, lower) if self.open_at_upper else (lower, upper)
            )
            options = {}
            if not open_fingers:
                # Close gently: every finger takes the same time to travel its
                # own range (rad or m), so none reaches the object first and
                # shoves it. Opening is left at full speed.
                options["maxVelocity"] = (
                    abs(closed_pos - open_pos) / self.finger_close_seconds
                )
            p.setJointMotorControl2(
                self.body_id,
                joint,
                p.POSITION_CONTROL,
                targetPosition=open_pos if open_fingers else closed_pos,
                force=config.GRIP_FORCE,
                **options,
            )

    def _lock_joints(self) -> None:
        """Hold the locked joints still (stops fingertips curling in, etc.)."""
        for joint in self.locked_joints:
            angle = p.getJointState(self.body_id, joint)[0]
            p.setJointMotorControl2(
                self.body_id,
                joint,
                p.POSITION_CONTROL,
                targetPosition=angle,
                force=config.GRIP_FORCE,
            )
