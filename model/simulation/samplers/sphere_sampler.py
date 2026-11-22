"""Sample grasps on a sphere around the object."""

import numpy as np

from model.simulation.grippers.base_gripper import BaseGripper
from model.simulation.objects.base_object import BaseObject
from model.simulation.samplers.base_sampler import BaseSampler, GraspPose
from model.simulation.transforms import orientation_for_approach


class SphereSampler(BaseSampler):
    """Put the object at the centre of a sphere and the gripper on its surface.

    The gripper looks at the centre along the radius. Gaussian noise on the
    position gives variety (including a slightly varied distance), and a random
    roll spins the gripper about its approach axis.
    """

    def __init__(
        self,
        noise_std: float = 0.01,
        min_elevation_deg: float = 11.5,
        seed=None,
    ) -> None:
        """Set up the sampler.

        noise_std: Gaussian noise on the grasp position, in metres.
        min_elevation_deg: lowest approach angle above the horizontal. 0 is a
            side-on approach, 90 is straight down. Low angles tend to fail more
            (fingers meet the floor), but they are useful negative examples.
        """
        self.noise_std = noise_std
        # Direction's z component at the lowest allowed angle (sin of elevation).
        self.min_z = float(np.sin(np.radians(min_elevation_deg)))
        self.rng = np.random.default_rng(seed)

    def sample(self, n: int, obj: BaseObject, gripper: BaseGripper) -> list:
        centre = np.array(obj.get_pose()[0])
        return [self._sample_one(centre, gripper) for _ in range(n)]

    def _random_direction(self) -> np.ndarray:
        """Random unit vector on the upper part of the sphere."""
        while True:
            v = self.rng.normal(size=3)
            v /= np.linalg.norm(v)
            if v[2] > self.min_z:
                return v

    def _sample_one(self, centre: np.ndarray, gripper: BaseGripper) -> GraspPose:
        v = self._random_direction()
        position = centre + v * gripper.grasp_offset
        position += self.rng.normal(0, self.noise_std, 3)
        roll = self.rng.uniform(0, 2 * np.pi)
        orientation = orientation_for_approach(gripper.approach_axis, -v, roll)
        return GraspPose(position, orientation)
