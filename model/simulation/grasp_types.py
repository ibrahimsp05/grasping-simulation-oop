"""Plain data records passed between the sampler, the executor and the dataset."""

from __future__ import annotations

from dataclasses import dataclass, field

from .geometry import Pose

LABEL_COLUMN = "success"
# 6-D pose features (brief: three translations + three rotations)
POSE_FEATURES_6D = ["x", "y", "z", "roll", "pitch", "yaw"]
# 7-D alternative with the orientation as a quaternion (no angle wrap-around)
POSE_FEATURES_7D = ["x", "y", "z", "qx", "qy", "qz", "qw"]
# the same columns for the PLANNED pose. The classifier trains on these,
# because the planned pose is all it has when predicting a new grasp.
PLANNED_PREFIX = "planned_"
PLANNED_POSE_FEATURES_6D = [PLANNED_PREFIX + c for c in POSE_FEATURES_6D]
PLANNED_POSE_FEATURES_7D = [PLANNED_PREFIX + c for c in POSE_FEATURES_7D]


def pose_columns(pose: Pose, prefix: str = "") -> dict:
    """{x, y, z, roll, pitch, yaw, qx, qy, qz, qw} of a pose, names prefixed."""
    x, y, z = pose.position
    qx, qy, qz, qw = pose.orientation
    roll, pitch, yaw = pose.euler
    values = {"x": x, "y": y, "z": z, "roll": roll, "pitch": pitch, "yaw": yaw,
              "qx": qx, "qy": qy, "qz": qz, "qw": qw}
    return {prefix + k: float(v) for k, v in values.items()}


@dataclass(frozen=True)
class GraspCandidate:
    """A planned grasp in the object's frame: the gripper BASE pose, and the
    direction the hand moves along while advancing."""

    pose: Pose
    approach_direction: tuple[float, float, float]
    elevation: float = 0.0     # rad above the ground the hand comes from (for checks)


@dataclass
class GraspResult:
    """What happened when one candidate was executed."""

    gripper: str
    object: str
    candidate: GraspCandidate
    relative_pose: Pose          # gripper base in the object frame, after closing, before lifting
    contacts: dict[str, int]     # contact points per finger, after closing
    success: bool
    object_rise: float           # m the object went up by the end of the hold
    slip: float                  # m the object moved inside the hand during the hold
    # contact positions, normals, forces and friction after closing (contacts.CONTACT_FEATURES)
    contact_features: dict[str, float] = field(default_factory=dict)

    @property
    def label(self) -> int:
        return int(self.success)

    def to_row(self) -> dict:
        """One CSV row: planned pose, measured pose, contacts, metadata, label last."""
        row = pose_columns(self.candidate.pose, PLANNED_PREFIX)
        row.update(pose_columns(self.relative_pose))
        for finger, count in self.contacts.items():
            row[f"contacts_{finger}"] = count
        row["contacts_total"] = sum(self.contacts.values())
        row["fingers_in_contact"] = sum(1 for c in self.contacts.values() if c > 0)
        row.update(self.contact_features)
        row.update({"gripper": self.gripper, "object": self.object,
                    "object_rise": self.object_rise, "slip": self.slip,
                    LABEL_COLUMN: self.label})
        return row
