"""Abstract graspable object: shared load/pose/remove, subclasses give the shape."""

from abc import ABC, abstractmethod

import pybullet as p

import config


class BaseObject(ABC):
    """A rigid body resting on the floor. Subclasses only define their shape."""

    def __init__(self, mass: float = config.OBJECT_MASS) -> None:
        self.mass = mass
        self.body_id = None

    @property
    @abstractmethod
    def half_height(self) -> float:
        """Half of the object's height (m); used to rest it on the floor."""

    @abstractmethod
    def _create_shapes(self) -> tuple:
        """Return (collision_shape_id, visual_shape_id) for this object."""

    def load(self, position=None) -> None:
        """Create the body. By default it sits on the floor at the world origin."""
        if position is None:
            position = (0.0, 0.0, self.half_height)
        collision_id, visual_id = self._create_shapes()
        self.body_id = p.createMultiBody(
            baseMass=self.mass,
            baseCollisionShapeIndex=collision_id,
            baseVisualShapeIndex=visual_id,
            basePosition=position,
        )
        p.changeDynamics(self.body_id, -1, lateralFriction=config.FRICTION)

    def get_pose(self) -> tuple:
        """Current (position, orientation) of the object in the world."""
        return p.getBasePositionAndOrientation(self.body_id)

    def remove(self) -> None:
        """Delete the body from the simulation."""
        if self.body_id is not None:
            p.removeBody(self.body_id)
            self.body_id = None
