"""Cube object."""

import pybullet as p

from .base_object import BaseObject


class Cube(BaseObject):
    name = "cube"

    def __init__(self, size: float = 0.05, **kwargs):
        kwargs.setdefault("colour", (0.85, 0.25, 0.2, 1.0))
        super().__init__(**kwargs)
        if size <= 0:
            raise ValueError("size must be positive")
        self._size = size

    @property
    def half_height(self) -> float:
        return self._size / 2.0

    @property
    def bounding_radius(self) -> float:
        return self._size * 3 ** 0.5 / 2.0

    @property
    def dimensions(self) -> dict[str, float]:
        return {"size": self._size}

    def _shape_arguments(self) -> dict:
        return {"shapeType": p.GEOM_BOX, "halfExtents": [self._size / 2.0] * 3}
