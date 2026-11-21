"""Abstract grasp-candidate sampler (strategy pattern): the executor does not
care how candidates were produced, so sampling strategies are swappable."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..grasp_types import GraspCandidate
from ..grippers.base_gripper import BaseGripper
from ..objects.base_object import BaseObject


class BaseSampler(ABC):
    name: str = "sampler"

    def __init__(self, seed: int | None = None):
        self._rng = np.random.default_rng(seed)

    def reseed(self, seed: int | None) -> None:
        self._rng = np.random.default_rng(seed)

    @abstractmethod
    def sample_one(self, gripper: BaseGripper, obj: BaseObject) -> GraspCandidate:
        """Return one candidate in the object frame."""

    def sample(self, n: int, gripper: BaseGripper, obj: BaseObject) -> list[GraspCandidate]:
        if n < 0:
            raise ValueError("n must be non-negative")
        return [self.sample_one(gripper, obj) for _ in range(n)]
