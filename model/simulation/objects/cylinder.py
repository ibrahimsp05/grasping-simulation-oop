"""A cylinder primitive."""

import pybullet as p

from model.simulation.objects.base_object import BaseObject


class Cylinder(BaseObject):
    """Upright cylinder with `radius` and `height` in metres."""

    def __init__(self, radius: float = 0.025, height: float = 0.10, **kwargs) -> None:
        super().__init__(**kwargs)
        self.radius = radius
        self.height = height

    @property
    def half_height(self) -> float:
        return self.height / 2

    def _create_shapes(self) -> tuple:
        collision = p.createCollisionShape(
            p.GEOM_CYLINDER, radius=self.radius, height=self.height
        )
        visual = p.createVisualShape(
            p.GEOM_CYLINDER,
            radius=self.radius,
            length=self.height,
            rgbaColor=[0.2, 0.4, 0.8, 1],
        )
        return collision, visual
