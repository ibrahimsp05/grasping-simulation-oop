"""Pose and rotation helpers. Quaternions are PyBullet's [x, y, z, w] order."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pybullet as p


@dataclass(frozen=True)
class Pose:
    """Position (m) + orientation quaternion of a body or frame."""

    position: tuple[float, float, float]
    orientation: tuple[float, float, float, float]

    @classmethod
    def from_arrays(cls, position: Sequence[float], orientation: Sequence[float]) -> "Pose":
        """Build a Pose from any lists/arrays (stored as plain float tuples)."""
        return cls(tuple(float(v) for v in position), tuple(float(v) for v in orientation))

    @property
    def euler(self) -> tuple[float, float, float]:
        """(roll, pitch, yaw) in radians."""
        return tuple(p.getEulerFromQuaternion(self.orientation))

    def compose(self, other: "Pose") -> "Pose":
        """`other` is given in this pose's frame; return it in the parent (world) frame."""
        pos, orn = p.multiplyTransforms(self.position, self.orientation,
                                        other.position, other.orientation)
        return Pose.from_arrays(pos, orn)

    def relative_to(self, frame: "Pose") -> "Pose":
        """This pose seen from `frame`, e.g. gripper pose in the object's frame."""
        inv_pos, inv_orn = p.invertTransform(frame.position, frame.orientation)
        return Pose.from_arrays(inv_pos, inv_orn).compose(self)

    def rotate_vector(self, v: Sequence[float]) -> np.ndarray:
        """Rotate a vector by this pose's orientation (no translation)."""
        return rotation_matrix(self.orientation) @ np.asarray(v, float)


def rotation_matrix(quaternion: Sequence[float]) -> np.ndarray:
    """3x3 rotation matrix of a quaternion."""
    return np.array(p.getMatrixFromQuaternion(quaternion)).reshape(3, 3)


def unit(v: Sequence[float]) -> np.ndarray:
    """v scaled to length 1."""
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    if n < 1e-12:
        raise ValueError("cannot normalise a zero-length vector")
    return v / n


def quat_multiply(q1: Sequence[float], q2: Sequence[float]) -> list[float]:
    """Quaternion product q1 * q2 (apply q2 first, then q1)."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return [w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2]


def quat_from_axis_angle(axis: Sequence[float], angle: float) -> list[float]:
    """Rotation of `angle` radians about `axis`."""
    s = np.sin(angle / 2.0)
    return [*(unit(axis) * s), float(np.cos(angle / 2.0))]


def quat_between(a: Sequence[float], b: Sequence[float]) -> list[float]:
    """Shortest rotation that turns vector `a` onto vector `b`."""
    a, b = unit(a), unit(b)
    d = float(np.dot(a, b))
    if d < -0.999999:  # opposite vectors: turn 180 deg about any perpendicular axis
        perp = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(perp) < 1e-6:
            perp = np.cross(a, [0.0, 1.0, 0.0])
        return quat_from_axis_angle(perp, np.pi)
    c = np.cross(a, b)
    q = np.array([c[0], c[1], c[2], 1.0 + d])
    return (q / np.linalg.norm(q)).tolist()


def orientation_for_approach(local_axis: Sequence[float], direction: Sequence[float],
                             roll: float = 0.0) -> list[float]:
    """Orientation that points the body's `local_axis` along world `direction`,
    then spins it by `roll` radians about that axis."""
    return quat_multiply(quat_between(local_axis, direction),
                         quat_from_axis_angle(local_axis, roll))
