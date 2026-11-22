"""A box primitive."""

import pybullet as p

from model.simulation.objects.base_object import BaseObject


class Box(BaseObject):
    """Box with side lengths `size` = (x, y, z) in metres."""

    def __init__(self, size=(0.05, 0.05, 0.05), **kwargs) -> None:
        super().__init__(**kwargs)
        self.size = size

    @property
    def half_height(self) -> float:
        return self.size[2] / 2

    def _create_shapes(self) -> tuple:
        half = [s / 2 for s in self.size]
        collision = p.createCollisionShape(p.GEOM_BOX, halfExtents=half)
        visual = p.createVisualShape(
            p.GEOM_BOX, halfExtents=half, rgbaColor=[0.8, 0.2, 0.2, 1]
        )
        return collision, visual
