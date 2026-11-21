"""Small pose and rotation helpers shared by grippers, samplers and the executor.

Quaternions follow PyBullet's [x, y, z, w] order throughout.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pybullet as p


@dataclass(frozen=True)
class Pose:
    """A rigid-body pose: position (m) and orientation quaternion [x, y, z, w]."""

    position: tuple[float, float, float]
    orientation: tuple[float, float, float, float]

    @classmethod
    def from_arrays(cls, position: Sequence[float], orientation: Sequence[float]) -> "Pose":
        return cls(tuple(float(v) for v in position), tuple(float(v) for v in orientation))

    @property
    def euler(self) -> tuple[float, float, float]:
        """(roll, pitch, yaw) in radians."""
        return tuple(p.getEulerFromQuaternion(self.orientation))

    def inverse(self) -> "Pose":
        pos, orn = p.invertTransform(self.position, self.orientation)
        return Pose.from_arrays(pos, orn)

    def compose(self, other: "Pose") -> "Pose":
        """self * other: express `other` (given in this frame) in the parent frame."""
        pos, orn = p.multiplyTransforms(self.position, self.orientation,
                                        other.position, other.orientation)
        return Pose.from_arrays(pos, orn)

    def relative_to(self, frame: "Pose") -> "Pose":
        """This pose expressed in `frame` (e.g. gripper pose in the object frame)."""
        return frame.inverse().compose(self)

    def rotate_vector(self, v: Sequence[float]) -> np.ndarray:
        return rotation_matrix(self.orientation) @ np.asarray(v, float)


def rotation_matrix(quaternion: Sequence[float]) -> np.ndarray:
    return np.array(p.getMatrixFromQuaternion(quaternion)).reshape(3, 3)


def quat_multiply(q1: Sequence[float], q2: Sequence[float]) -> list[float]:
    """Hamilton product q1 * q2 in [x, y, z, w] order."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return [
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ]


def quat_from_axis_angle(axis: Sequence[float], angle: float) -> list[float]:
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    s = np.sin(angle / 2.0)
    return [*(axis * s), float(np.cos(angle / 2.0))]


def quat_between(a: Sequence[float], b: Sequence[float]) -> list[float]:
    """Shortest rotation that takes vector `a` onto vector `b`."""
    a = np.asarray(a, float) / np.linalg.norm(a)
    b = np.asarray(b, float) / np.linalg.norm(b)
    d = float(np.dot(a, b))
    if d < -0.999999:  # opposite vectors: 180 deg about any perpendicular axis
        perp = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(perp) < 1e-6:
            perp = np.cross(a, [0.0, 1.0, 0.0])
        return quat_from_axis_angle(perp, np.pi)
    c = np.cross(a, b)
    q = np.array([c[0], c[1], c[2], 1.0 + d])
    return (q / np.linalg.norm(q)).tolist()


def orientation_for_approach(local_axis: Sequence[float], direction: Sequence[float],
                             roll: float = 0.0) -> list[float]:
    """Orientation whose body axis `local_axis` points along world `direction`,
    then spun by `roll` radians about that axis."""
    align = quat_between(local_axis, direction)
    spin = quat_from_axis_angle(local_axis, roll)
    return quat_multiply(align, spin)


def unit(v: Sequence[float]) -> np.ndarray:
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    if n < 1e-12:
        raise ValueError("cannot normalise a zero-length vector")
    return v / n
