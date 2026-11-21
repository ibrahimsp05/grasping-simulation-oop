"""Sphere sampler from the brief: the object sits at the centre of a notional
sphere and the gripper approaches along a radius, with variation in distance
and Gaussian noise on position and orientation."""

from __future__ import annotations

import numpy as np

from ..geometry import Pose, orientation_for_approach, quat_from_axis_angle, quat_multiply, unit
from ..grasp_types import GraspCandidate
from ..grippers.base_gripper import BaseGripper
from ..objects.base_object import BaseObject
from .base_sampler import BaseSampler


class SphereSampler(BaseSampler):
    """Directions are drawn uniformly on the part of the sphere above
    `min_elevation` (so the hand does not start inside the floor).

    The grasp centre is aimed at `aim_point` (object frame) plus noise, and pushed
    in or out along the radius by `depth_std` so some grasps are too shallow or
    too deep. A small random tilt makes the approach axis miss the centre line.
    """

    name = "sphere"

    def __init__(self, seed: int | None = None, min_elevation_deg: float = 25.0,
                 max_elevation_deg: float = 90.0, position_noise: float = 0.01,
                 depth_std: float = 0.015, tilt_noise_deg: float = 8.0,
                 roll_range_deg: float = 180.0, aim_point=(0.0, 0.0, 0.0)):
        super().__init__(seed)
        if not 0.0 <= min_elevation_deg <= max_elevation_deg <= 90.0:
            raise ValueError("need 0 <= min_elevation <= max_elevation <= 90 degrees")
        self.min_elevation = np.radians(min_elevation_deg)
        self.max_elevation = np.radians(max_elevation_deg)
        self.position_noise = position_noise
        self.depth_std = depth_std
        self.tilt_noise = np.radians(tilt_noise_deg)
        self.roll_range = np.radians(roll_range_deg)
        self.aim_point = np.asarray(aim_point, float)

    def _random_direction(self) -> np.ndarray:
        """Unit vector from the object towards the gripper, uniform in area."""
        z = self._rng.uniform(np.sin(self.min_elevation), np.sin(self.max_elevation))
        phi = self._rng.uniform(0.0, 2.0 * np.pi)
        r = np.sqrt(max(0.0, 1.0 - z * z))
        return np.array([r * np.cos(phi), r * np.sin(phi), z])

    def sample_one(self, gripper: BaseGripper, obj: BaseObject) -> GraspCandidate:
        outward = self._random_direction()
        approach = -outward

        # tilt the approach axis a little away from the radius
        tilt_axis = unit(np.cross(approach, self._rng.normal(size=3)))
        tilt = self._rng.normal(0.0, self.tilt_noise)
        approach = Pose((0, 0, 0), tuple(quat_from_axis_angle(tilt_axis, tilt))).rotate_vector(approach)

        roll = self._rng.uniform(-self.roll_range, self.roll_range)
        orientation = orientation_for_approach(gripper.approach_axis_local, approach, roll)

        depth_error = self._rng.normal(0.0, self.depth_std)
        grasp_point = (self.aim_point + self._rng.normal(0.0, self.position_noise, 3)
                       + outward * depth_error)
        base = gripper.base_pose_for_grasp_point(grasp_point, orientation)
        return GraspCandidate(
            pose=base,
            approach_direction=tuple(float(v) for v in unit(approach)),
            sampler=self.name,
            params={"elevation": float(np.arcsin(outward[2])),
                    "azimuth": float(np.arctan2(outward[1], outward[0])),
                    "roll": float(roll), "tilt": float(tilt), "depth_error": float(depth_error)},
        )
