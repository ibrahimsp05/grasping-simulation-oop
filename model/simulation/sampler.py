"""Grasp-candidate samplers (strategy pattern: the executor does not care how
a candidate was made, so a new strategy is just a new BaseSampler subclass)."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from .geometry import Pose, orientation_for_approach, quat_from_axis_angle, unit
from .grasp_types import GraspCandidate
from .grippers.base_gripper import BaseGripper
from .objects.base_object import BaseObject


class BaseSampler(ABC):
    """Makes grasp candidates from a seeded random generator, so the same
    seed always gives the same candidates."""

    def __init__(self, seed: int | None = None):
        self._rng = np.random.default_rng(seed)

    @abstractmethod
    def sample_one(self, gripper: BaseGripper, obj: BaseObject) -> GraspCandidate:
        """One candidate, expressed in the object's frame."""

    def sample(self, n: int, gripper: BaseGripper, obj: BaseObject) -> list[GraspCandidate]:
        return [self.sample_one(gripper, obj) for _ in range(n)]


class SphereSampler(BaseSampler):
    """The brief's strategy: the object sits at the centre of a sphere and the
    hand approaches along a radius, with noise on position, depth and angle.

    Directions are uniform over the part of the sphere above `min_elevation`,
    so the hand never starts inside the floor.
    """

    min_elevation = np.radians(25.0)   # lowest approach angle above the ground
    max_elevation = np.radians(90.0)   # straight down from above
    position_noise = 0.01              # m, Gaussian noise on the aim point
    depth_std = 0.015                  # m, grasp too shallow / too deep
    tilt_noise = np.radians(8.0)       # approach axis misses the centre line
    roll_range = np.radians(180.0)     # spin of the hand about its approach axis

    def _random_direction(self) -> np.ndarray:
        """Unit vector from the object towards the hand, uniform in area."""
        z = self._rng.uniform(np.sin(self.min_elevation), np.sin(self.max_elevation))
        phi = self._rng.uniform(0.0, 2.0 * np.pi)
        r = np.sqrt(max(0.0, 1.0 - z * z))
        return np.array([r * np.cos(phi), r * np.sin(phi), z])

    def sample_one(self, gripper: BaseGripper, obj: BaseObject) -> GraspCandidate:
        outward = self._random_direction()     # object -> hand
        approach = -outward                    # hand -> object

        # tilt the approach a little away from the radius
        tilt_axis = unit(np.cross(approach, self._rng.normal(size=3)))
        tilt = self._rng.normal(0.0, self.tilt_noise)
        approach = Pose((0, 0, 0), tuple(quat_from_axis_angle(tilt_axis, tilt))).rotate_vector(approach)

        roll = self._rng.uniform(-self.roll_range, self.roll_range)
        orientation = orientation_for_approach(gripper.approach_axis_local, approach, roll)

        # aim at the object centre plus noise, pushed in/out along the radius
        depth_error = self._rng.normal(0.0, self.depth_std)
        grasp_point = self._rng.normal(0.0, self.position_noise, 3) + outward * depth_error
        return GraspCandidate(
            pose=gripper.base_pose_for_grasp_point(grasp_point, orientation),
            approach_direction=tuple(float(v) for v in unit(approach)),
            elevation=float(np.arcsin(outward[2])))
