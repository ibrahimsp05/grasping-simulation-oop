"""Contact points between the hand and the object, turned into CSV columns.

PyBullet's getContactPoints gives one tuple per contact point. ContactPoint
keeps the parts we need; ContactSummary turns all the points of one grasp into
a fixed set of columns, so the Robotiq (2 fingers) and the SDH (3 fingers)
give rows with the same columns. A finger slot the hand does not have, or a
finger that touches nothing, is all zeros.

Conventions:
* positions and normals are in the OBJECT frame, like the pose columns, so the
  numbers do not depend on where the object happens to be in the world;
* the normal is PyBullet's contactNormalOnB with the object as body B: the
  object's outward surface normal at the contact (object -> finger);
* mu is the friction coefficient Bullet uses for that contact: the gripper
  link's lateral friction x the object's lateral friction;
* forces are in newtons; friction force = size of the two sideways friction
  components together.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .geometry import Pose, rotation_matrix

MAX_FINGERS = 3   # the largest hand (SDH) has three fingers

# per-finger columns f0_..., f1_..., f2_... (fingers in the hand's finger_links order)
FINGER_FIELDS = ["px", "py", "pz",                       # mean contact position (m)
                 "nx", "ny", "nz",                       # mean contact normal (unit)
                 "normal_force", "friction_force",       # summed over the finger's points (N)
                 "mu"]                                   # friction coefficient
# columns that do not depend on the number of fingers
SUMMARY_FIELDS = ["n_contact_points",                    # finger contact points
                  "contact_cx", "contact_cy", "contact_cz",  # mean of the fingers' positions
                  "contact_spread",        # largest distance between two fingers' contacts (m)
                  "normal_opposition",     # |mean finger normal|: 0 = squeezed from opposite sides
                  "total_normal_force", "total_friction_force",
                  "mean_mu",
                  "friction_utilisation",  # friction / (mu * normal force); near 1 = about to slip
                  "n_palm_contact_points",  # contacts on links that are not fingers (palm/base)
                  "palm_normal_force"]      # summed over those contacts (N)

CONTACT_FEATURES = ([f"f{i}_{field}" for i in range(MAX_FINGERS) for field in FINGER_FIELDS]
                    + SUMMARY_FIELDS)


@dataclass(frozen=True)
class ContactPoint:
    """One contact between the hand and the object, in the object frame."""

    finger: str | None       # finger name, None for the palm
    position: np.ndarray     # point on the object
    normal: np.ndarray       # object's outward normal
    normal_force: float
    friction_force: float
    mu: float

    @classmethod
    def from_pybullet(cls, c: Sequence, object_pose: Pose, finger: str | None,
                      mu: float) -> "ContactPoint":
        """`c` is one tuple from p.getContactPoints(gripper, object)."""
        to_object = rotation_matrix(object_pose.orientation).T
        friction = (c[10] * np.asarray(c[11], float)     # lateralFriction1 * direction1
                    + c[12] * np.asarray(c[13], float))  # lateralFriction2 * direction2
        return cls(finger=finger,
                   position=to_object @ (np.asarray(c[6], float) - object_pose.position),
                   normal=to_object @ np.asarray(c[7], float),
                   normal_force=float(c[9]),
                   friction_force=float(np.linalg.norm(friction)),
                   mu=float(mu))


class ContactSummary:
    """All contact points of one grasp, as fixed-width CSV columns."""

    def __init__(self, points: Sequence[ContactPoint], finger_names: Sequence[str]):
        self.points = list(points)
        self.finger_names = list(finger_names)[:MAX_FINGERS]

    @staticmethod
    def _finger_columns(points: list[ContactPoint]) -> dict[str, float]:
        if not points:
            return dict.fromkeys(FINGER_FIELDS, 0.0)
        position = np.mean([c.position for c in points], axis=0)
        normal = np.sum([c.normal for c in points], axis=0)
        length = np.linalg.norm(normal)
        normal = normal / length if length > 1e-9 else np.zeros(3)
        values = [*position, *normal, sum(c.normal_force for c in points),
                  sum(c.friction_force for c in points), np.mean([c.mu for c in points])]
        return {k: float(v) for k, v in zip(FINGER_FIELDS, values)}

    def to_columns(self) -> dict[str, float]:
        row, touching = {}, []
        for i in range(MAX_FINGERS):
            name = self.finger_names[i] if i < len(self.finger_names) else None
            points = [c for c in self.points if name is not None and c.finger == name]
            cols = self._finger_columns(points)
            if points:
                touching.append(cols)
            row.update({f"f{i}_{k}": v for k, v in cols.items()})

        finger_points = [c for c in self.points if c.finger is not None]
        summary = dict.fromkeys(SUMMARY_FIELDS, 0.0)
        summary["n_contact_points"] = len(finger_points)
        if touching:
            centres = np.array([[t["px"], t["py"], t["pz"]] for t in touching])
            normals = np.array([[t["nx"], t["ny"], t["nz"]] for t in touching])
            summary["contact_cx"], summary["contact_cy"], summary["contact_cz"] = centres.mean(0)
            summary["contact_spread"] = float(np.linalg.norm(
                centres[:, None] - centres[None, :], axis=-1).max())
            summary["normal_opposition"] = float(np.linalg.norm(normals.mean(0)))
        if finger_points:
            summary["total_normal_force"] = sum(c.normal_force for c in finger_points)
            summary["total_friction_force"] = sum(c.friction_force for c in finger_points)
            summary["mean_mu"] = float(np.mean([c.mu for c in finger_points]))
            capacity = summary["mean_mu"] * summary["total_normal_force"]
            if capacity > 1e-9:
                summary["friction_utilisation"] = summary["total_friction_force"] / capacity
        palm_points = [c for c in self.points if c.finger is None]
        summary["n_palm_contact_points"] = len(palm_points)
        summary["palm_normal_force"] = sum(c.normal_force for c in palm_points)
        row.update({k: float(v) for k, v in summary.items()})
        for k in ("n_contact_points", "n_palm_contact_points"):
            row[k] = int(summary[k])
        return row
