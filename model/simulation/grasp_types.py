"""Plain data records passed between the sampler, the executor and the dataset."""

from __future__ import annotations

from dataclasses import dataclass, field

from .geometry import Pose

#: 6-D pose features (brief: three translations + three rotations)
POSE_FEATURES_6D = ["x", "y", "z", "roll", "pitch", "yaw"]
#: 7-D alternative with the orientation as a quaternion
POSE_FEATURES_7D = ["x", "y", "z", "qx", "qy", "qz", "qw"]
#: prefix of the columns holding the *planned* candidate pose
PLANNED_PREFIX = "planned_"
#: planned candidate pose (object frame, before anything moves). This is all a
#: classifier can see at prediction time, so it is the default training input.
PLANNED_POSE_FEATURES_6D = [PLANNED_PREFIX + c for c in POSE_FEATURES_6D]
PLANNED_POSE_FEATURES_7D = [PLANNED_PREFIX + c for c in POSE_FEATURES_7D]
LABEL_COLUMN = "success"


def pose_columns(pose: Pose, prefix: str = "") -> dict:
    """x, y, z, roll, pitch, yaw, qx, qy, qz, qw of a pose, optionally prefixed."""
    x, y, z = pose.position
    qx, qy, qz, qw = pose.orientation
    roll, pitch, yaw = pose.euler
    values = {"x": x, "y": y, "z": z, "roll": roll, "pitch": pitch, "yaw": yaw,
              "qx": qx, "qy": qy, "qz": qz, "qw": qw}
    return {prefix + k: float(v) for k, v in values.items()}


@dataclass(frozen=True)
class GraspCandidate:
    """A planned grasp, expressed in the object's frame.

    `pose` is the gripper *base* pose relative to the object. `approach_direction`
    is the unit vector (object frame) the gripper travels along while advancing.
    """

    pose: Pose
    approach_direction: tuple[float, float, float]
    sampler: str = ""
    params: dict = field(default_factory=dict, compare=False)


@dataclass
class GraspResult:
    """Outcome of executing one GraspCandidate in simulation."""

    gripper: str
    object: str
    candidate: GraspCandidate
    relative_pose: Pose              # gripper base in object frame, measured before lifting
    contacts: dict[str, int]         # contact points per finger, measured before lifting
    success: bool
    object_rise: float               # m, object height gain at the end of the hold
    slip: float                      # m, object drift relative to the gripper during the hold
    sim_seconds: float = 0.0

    @property
    def label(self) -> int:
        return int(self.success)

    def to_row(self) -> dict:
        """Flat dict for a pandas row: planned pose first, then the pose
        measured after closing, contacts, metadata, and the label last."""
        row = pose_columns(self.candidate.pose, PLANNED_PREFIX)
        row.update(pose_columns(self.relative_pose))
        for finger, count in self.contacts.items():
            row[f"contacts_{finger}"] = count
        row["contacts_total"] = sum(self.contacts.values())
        row["fingers_in_contact"] = sum(1 for c in self.contacts.values() if c > 0)
        row.update({"gripper": self.gripper, "object": self.object,
                    "object_rise": self.object_rise, "slip": self.slip,
                    LABEL_COLUMN: self.label})
        return row
