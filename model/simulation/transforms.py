"""Small quaternion / pose helpers. PyBullet quaternions are [x, y, z, w]."""

import numpy as np
import pybullet as p


def rotate_vector(vector, orientation) -> np.ndarray:
    """Rotate `vector` by the quaternion `orientation`."""
    rotation = np.array(p.getMatrixFromQuaternion(orientation)).reshape(3, 3)
    return rotation @ np.asarray(vector, float)


def quat_multiply(q1, q2) -> list:
    """Hamilton product q1 * q2 (apply q2 first, then q1)."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return [
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ]


def quat_from_axis_angle(axis, angle: float) -> list:
    """Quaternion for a rotation of `angle` radians about `axis`."""
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    s = np.sin(angle / 2)
    return [*(axis * s), np.cos(angle / 2)]


def quat_between(a, b) -> list:
    """Shortest rotation taking vector `a` onto vector `b`."""
    a = np.asarray(a, float) / np.linalg.norm(a)
    b = np.asarray(b, float) / np.linalg.norm(b)
    d = np.dot(a, b)
    if d < -0.999999:  # opposite vectors: turn 180 deg about any perpendicular axis
        perp = np.cross(a, [1, 0, 0])
        if np.linalg.norm(perp) < 1e-6:
            perp = np.cross(a, [0, 1, 0])
        return quat_from_axis_angle(perp, np.pi)
    c = np.cross(a, b)
    q = np.array([c[0], c[1], c[2], 1.0 + d])
    return (q / np.linalg.norm(q)).tolist()


def orientation_for_approach(approach_axis, direction, roll: float = 0.0) -> list:
    """Orientation whose `approach_axis` points along `direction`.

    The result is then spun by `roll` radians about the approach axis.
    """
    align = quat_between(approach_axis, direction)
    spin = quat_from_axis_angle(approach_axis, roll)
    return quat_multiply(align, spin)


def pose_relative_to(position, orientation, ref_position, ref_orientation):
    """Express a world pose in the frame of a reference pose.

    Returns (position, orientation) of the first pose seen from the reference.
    """
    inv_pos, inv_orn = p.invertTransform(ref_position, ref_orientation)
    return p.multiplyTransforms(inv_pos, inv_orn, position, orientation)
