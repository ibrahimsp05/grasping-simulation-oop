"""FAKE grasp data for testing the ML pipeline before real simulation data exists.

Do not report results on this data. Labels come from a made-up rule (grasps
from above, close to the object, succeed more often), not from PyBullet.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import LABEL_COLUMN


def make_synthetic_grasps(n: int = 300, seed: int = 0, pairs: bool = False) -> pd.DataFrame:
    """With pairs=True, adds gripper/object columns (each pair follows a slightly
    different rule) and contacts_* columns."""
    rng = np.random.default_rng(seed)
    # Sample approach directions on a sphere around an object at the origin.
    theta = rng.uniform(0, np.pi, n)        # polar angle from +z
    phi = rng.uniform(-np.pi, np.pi, n)
    r = rng.uniform(0.15, 0.35, n)
    x, y, z = r * np.sin(theta) * np.cos(phi), r * np.sin(theta) * np.sin(phi), r * np.cos(theta)
    roll = rng.normal(0, 0.3, n)
    pitch = theta + rng.normal(0, 0.2, n)
    yaw = phi + rng.normal(0, 0.2, n)

    score = 2.5 * np.cos(theta) - 8 * (r - 0.2) - 1.5 * np.abs(roll) + rng.normal(0, 0.8, n)
    extra = {}
    if pairs:
        gripper = rng.choice(["two_finger", "three_finger"], n)
        obj = rng.choice(["cube", "cylinder"], n)
        score += np.where(gripper == "three_finger", 1.5 * np.sin(phi), 0)
        score += np.where(obj == "cylinder", -1.0 * np.abs(roll), 0)
        extra = {"gripper": gripper, "object": obj,
                 "contacts_left": rng.poisson(np.clip(1 + score, 0.1, None)),
                 "contacts_right": rng.poisson(np.clip(1 + score, 0.1, None))}
    # Balance each pair (or the whole set) by thresholding at the group median.
    label = np.zeros(n, dtype=int)
    groups = pd.Series(list(zip(extra["gripper"], extra["object"]))) if pairs \
        else pd.Series(np.zeros(n))
    for _, idx in groups.groupby(groups).groups.items():
        idx = np.asarray(idx)
        label[idx] = (score[idx] > np.median(score[idx])).astype(int)

    # Deliberately shuffled column order, like the simulation output (roll, yaw, pitch).
    return pd.DataFrame({"x": x, "y": y, "z": z, "roll": roll, "yaw": yaw,
                         "pitch": pitch, **extra, LABEL_COLUMN: label})
