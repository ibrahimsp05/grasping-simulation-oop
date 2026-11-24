"""Upright cylinder object."""

import pybullet as p

from .base_object import BaseObject


class Cylinder(BaseObject):
    """A blue cylinder, 2.5 cm radius and 8 cm tall, standing upright."""

    name = "cylinder"
    colour = (0.2, 0.45, 0.85, 1.0)

    def __init__(self, radius: float = 0.025, height: float = 0.08):
        super().__init__()
        if radius <= 0 or height <= 0:
            raise ValueError("radius and height must be positive")
        self.radius = radius
        self.height = height

    @property
    def half_height(self) -> float:
        return self.height / 2.0

    def _shape_arguments(self) -> dict:
        return {"shapeType": p.GEOM_CYLINDER, "radius": self.radius, "height": self.height}
