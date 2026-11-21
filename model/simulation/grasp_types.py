"""Plain data records passed between the sampler, the executor and the dataset."""

from __future__ import annotations

from dataclasses import dataclass, field

from .geometry import Pose

#: 6-D pose features (brief: three translations + three rotations)
POSE_FEATURES_6D = ["x", "y", "z", "roll", "pitch", "yaw"]
#: 7-D alternative with the orientation as a quaternion
POSE_FEATURES_7D = ["x", "y", "z", "qx", "qy", "qz", "qw"]
LABEL_COLUMN = "success"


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
        """Flat dict for a pandas row: pose features first, label last."""
        x, y, z = self.relative_pose.position
        qx, qy, qz, qw = self.relative_pose.orientation
        roll, pitch, yaw = self.relative_pose.euler
        row = {"x": x, "y": y, "z": z, "roll": roll, "pitch": pitch, "yaw": yaw,
               "qx": qx, "qy": qy, "qz": qz, "qw": qw}
        for finger, count in self.contacts.items():
            row[f"contacts_{finger}"] = count
        row["contacts_total"] = sum(self.contacts.values())
        row["fingers_in_contact"] = sum(1 for c in self.contacts.values() if c > 0)
        row.update({"gripper": self.gripper, "object": self.object,
                    "object_rise": self.object_rise, "slip": self.slip,
                    LABEL_COLUMN: self.label})
        return row
