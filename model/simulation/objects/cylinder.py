"""Upright cylinder object."""

import pybullet as p

from .base_object import BaseObject


class Cylinder(BaseObject):
    name = "cylinder"

    def __init__(self, radius: float = 0.025, height: float = 0.08, **kwargs):
        kwargs.setdefault("colour", (0.2, 0.45, 0.85, 1.0))
        super().__init__(**kwargs)
        if radius <= 0 or height <= 0:
            raise ValueError("radius and height must be positive")
        self._radius = radius
        self._height = height

    @property
    def half_height(self) -> float:
        return self._height / 2.0

    @property
    def bounding_radius(self) -> float:
        return (self._radius ** 2 + (self._height / 2.0) ** 2) ** 0.5

    @property
    def dimensions(self) -> dict[str, float]:
        return {"radius": self._radius, "height": self._height}

    def _shape_arguments(self) -> dict:
        return {"shapeType": p.GEOM_CYLINDER, "radius": self._radius, "height": self._height}
