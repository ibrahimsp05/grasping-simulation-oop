"""FAKE grasp data for testing the ML pipeline before real simulation data exists.

Do not report results on this data. Labels come from a made-up rule (grasps
from above, close to the object, succeed more often), not from PyBullet.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import LABEL_COLUMN


def make_synthetic_grasps(n: int = 300, seed: int = 0) -> pd.DataFrame:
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
    label = (score > np.median(score)).astype(int)

    # Deliberately shuffled column order, like the simulation output (roll, yaw, pitch).
    return pd.DataFrame({"x": x, "y": y, "z": z, "roll": roll, "yaw": yaw,
                         "pitch": pitch, LABEL_COLUMN: label})
