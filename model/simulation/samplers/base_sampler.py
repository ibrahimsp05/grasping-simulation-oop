"""Abstract grasp sampler and the GraspPose it produces."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from model.simulation.grippers.base_gripper import BaseGripper
from model.simulation.objects.base_object import BaseObject


@dataclass
class GraspPose:
    """A candidate grasp: where the gripper base ends up, in the world frame."""

    position: np.ndarray
    orientation: list  # quaternion [x, y, z, w]


class BaseSampler(ABC):
    """Produces candidate grasp poses for a given gripper and object."""

    @abstractmethod
    def sample(self, n: int, obj: BaseObject, gripper: BaseGripper) -> list:
        """Return `n` GraspPose instances around `obj`."""
