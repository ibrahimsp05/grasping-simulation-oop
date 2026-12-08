"""Shared data contract between the simulation and the ML code.

Columns are picked by name, so the simulation can reorder them freely.
A FeatureSet says which columns a classifier uses.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

POSITION_COLUMNS = ["x", "y", "z"]
ANGLE_COLUMNS = ["roll", "pitch", "yaw"]  # radians, PyBullet convention
QUATERNION_COLUMNS = ["qx", "qy", "qz", "qw"]
FEATURE_COLUMNS = POSITION_COLUMNS + ANGLE_COLUMNS  # brief's 6-D pose
LABEL_COLUMN = "success"  # 1 = successful grasp, 0 = failure (matches the simulation CSV)
PAIR_COLUMNS = ["gripper", "object"]  # identifies which hand grasped which object
CONTACT_PREFIX = "contacts_"  # e.g. contacts_left, contacts_total
# The simulation also writes the planned pose (before the fingers close) as
# planned_x ... planned_yaw. A planner only knows that pose, so we train on it.
PLANNED_PREFIX = "planned_"


@dataclass(frozen=True)
class FeatureSet:
    """Which columns a classifier is trained on."""

    name: str
    description: str
    positions: tuple[str, ...] = tuple(POSITION_COLUMNS)
    angles: tuple[str, ...] = ()  # encoded as sin/cos
    numeric: tuple[str, ...] = ()  # scaled as they are
    categorical: tuple[str, ...] = ()  # one-hot encoded
    include_contacts: bool = False  # every contacts_* column in the data
    # True if the features only exist after the fingers close, so the model
    # cannot be used to choose a grasp before executing it.
    needs_execution: bool = False
    planned: bool = False  # read planned_x ... instead of x ...

    def as_planned(self) -> "FeatureSet":
        """The same features, read from the planned_* pose columns."""
        def add(cols):
            return tuple(PLANNED_PREFIX + c for c in cols)
        return replace(self, name=f"{self.name} (planned pose)", positions=add(self.positions),
                       angles=add(self.angles), numeric=add(self.numeric), planned=True)

    def columns(self, available) -> list[str]:
        """The column list for a dataset with these columns."""
        cols = [*self.positions, *self.angles, *self.numeric, *self.categorical]
        if self.include_contacts:
            cols += contact_columns(available)
        return cols


def contact_columns(available) -> list[str]:
    extra = ["fingers_in_contact"]
    return [c for c in available if c.startswith(CONTACT_PREFIX) or c in extra]


POSE_6D = FeatureSet(
    "pose_6d", "Hand position + roll/pitch/yaw (the brief's 6-D input)",
    angles=tuple(ANGLE_COLUMNS),
)
POSE_QUATERNION = FeatureSet(
    "pose_quat", "Hand position + orientation quaternion (the brief's 7-D input)",
    numeric=tuple(QUATERNION_COLUMNS),
)
POSE_WITH_PAIR = FeatureSet(
    "pose_6d+pair", "6-D pose + which gripper and object (one-hot)",
    angles=tuple(ANGLE_COLUMNS), categorical=tuple(PAIR_COLUMNS),
)
POSE_WITH_CONTACTS = FeatureSet(
    "pose_6d+pair+contacts",
    "6-D pose + gripper/object + finger contact counts (only known after closing)",
    angles=tuple(ANGLE_COLUMNS), categorical=tuple(PAIR_COLUMNS),
    include_contacts=True, needs_execution=True,
)

FEATURE_SETS: dict[str, FeatureSet] = {
    fs.name: fs for fs in (POSE_6D, POSE_QUATERNION, POSE_WITH_PAIR, POSE_WITH_CONTACTS)
}
