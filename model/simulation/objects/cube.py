"""Cube object."""

import pybullet as p

from .base_object import BaseObject


class Cube(BaseObject):
    """A 5 cm red cube."""

    name = "cube"
    colour = (0.85, 0.25, 0.2, 1.0)

    def __init__(self, size: float = 0.05):
        super().__init__()
        if size <= 0:
            raise ValueError("size must be positive")
        self.size = size

    @property
    def half_height(self) -> float:
        return self.size / 2.0

    def _shape_arguments(self) -> dict:
        return {"shapeType": p.GEOM_BOX, "halfExtents": [self.size / 2.0] * 3}
