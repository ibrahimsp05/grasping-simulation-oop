"""Physics-based grasp quality, to compare with the learned classifier.

Both scores use the contacts between the fingers and the object once the
fingers have closed. Each contact is a point and a normal pointing INTO the
object (the direction the finger pushes). mu is the friction coefficient.

* Two-finger grippers: antipodal check. The grasp can hold the object if the
  line between the two contacts lies inside both friction cones (cones of
  half-angle atan(mu) around each normal).
* Three or more fingers: Ferrari-Canny epsilon quality. The largest
  disturbance (force and torque from any direction) the contacts can resist.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull, QhullError


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def _angle(a, b) -> float:
    return float(np.arccos(np.clip(np.dot(_unit(a), _unit(b)), -1.0, 1.0)))


def antipodal_margin(p1, n1, p2, n2, mu: float) -> float:
    """How far inside the friction cones the contact line is, in radians.

    Positive: antipodal (the two fingers can squeeze the object without it
    slipping). Negative: the line leaves at least one cone.
    """
    line = np.subtract(p2, p1)
    if np.linalg.norm(line) < 1e-9:
        return -np.pi / 2  # both contacts at the same point
    worst = max(_angle(n1, line), _angle(n2, -line))
    return float(np.arctan(mu) - worst)


def best_antipodal_margin(points_a, normals_a, points_b, normals_b, mu: float) -> float:
    """Best margin over every pair of one contact on finger A and one on finger B.
    Returns -pi/2 if a finger touches nothing."""
    margins = [antipodal_margin(pa, na, pb, nb, mu)
               for pa, na in zip(points_a, normals_a)
               for pb, nb in zip(points_b, normals_b)]
    return max(margins, default=-np.pi / 2)


def ferrari_canny(points, normals, mu: float, centre=(0, 0, 0), cone_edges: int = 8) -> float:
    """Epsilon quality: distance from zero to the nearest face of the convex hull
    of the contact wrenches (force + torque). 0 if the grasp cannot resist
    some disturbance, e.g. all fingers pushing from one side.

    Each friction cone is approximated by `cone_edges` forces. Torques are
    divided by the largest contact distance from `centre`, so force and torque
    have the same scale.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    normals = np.asarray(normals, dtype=float).reshape(-1, 3)
    if len(points) == 0:
        return 0.0
    arms = points - np.asarray(centre, dtype=float)
    scale = max(np.linalg.norm(arms, axis=1).max(), 1e-9)

    wrenches = []
    for arm, normal in zip(arms, normals):
        n = _unit(normal)
        # two directions at right angles to the normal
        t1 = _unit(np.cross(n, [1, 0, 0] if abs(n[0]) < 0.9 else [0, 1, 0]))
        t2 = np.cross(n, t1)
        for k in range(cone_edges):
            a = 2 * np.pi * k / cone_edges
            force = n + mu * (np.cos(a) * t1 + np.sin(a) * t2)
            wrenches.append(np.concatenate([force, np.cross(arm, force) / scale]))

    try:
        hull = ConvexHull(np.array(wrenches))
    except QhullError:
        return 0.0  # the wrenches do not span all 6 directions
    # Each hull face is: normal . w + offset <= 0 for points inside, so the
    # distance from zero to a face is -offset (negative when zero is outside).
    return max(0.0, float(np.min(-hull.equations[:, -1])))


def score_from_columns(row, two_finger: bool) -> float:
    """Score one grasp from the simulation's contact columns.

    Each finger slot f0_, f1_, f2_ holds one averaged contact: position
    (f{i}_px..pz), the object's OUTWARD normal (f{i}_nx..nz, flipped here to
    point into the object) and the friction coefficient f{i}_mu. A finger that
    touches nothing has a zero normal and is left out. Palm contacts are not
    in these columns.
    """
    points, normals, mus = [], [], []
    for i in range(3):
        normal = np.array([row[f"f{i}_nx"], row[f"f{i}_ny"], row[f"f{i}_nz"]], dtype=float)
        if np.linalg.norm(normal) > 1e-9:
            points.append([row[f"f{i}_px"], row[f"f{i}_py"], row[f"f{i}_pz"]])
            normals.append(-normal)
            mus.append(row[f"f{i}_mu"])
    if two_finger:
        if len(points) < 2:
            return -np.pi / 2
        return antipodal_margin(points[0], normals[0], points[1], normals[1], float(np.mean(mus)))
    if not points:
        return 0.0
    return ferrari_canny(points, normals, float(np.mean(mus)))
