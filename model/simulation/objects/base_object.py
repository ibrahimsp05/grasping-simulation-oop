"""Abstract graspable object.

Template method: spawning, removing and pose queries are written once here;
a subclass (Cube, Cylinder) only describes its shape.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import pybullet as p

from ..environment import SimulationEnvironment
from ..exceptions import SimulationError
from ..geometry import Pose


class BaseObject(ABC):
    """A rigid object resting on the ground that the gripper tries to lift."""

    name: str = "object"                       # registry key, set by subclasses
    colour: tuple = (0.8, 0.3, 0.2, 1.0)       # RGBA in the GUI
    mass: float = 0.1                          # kg
    friction: float = 1.0                      # lateral friction coefficient

    def __init__(self) -> None:
        self._env: SimulationEnvironment | None = None
        self._body_id: int | None = None

    # ------------------------------------------------ what a subclass provides
    @property
    @abstractmethod
    def half_height(self) -> float:
        """Height of the object's centre above the ground when resting."""

    @abstractmethod
    def _shape_arguments(self) -> dict:
        """PyBullet shape type and size, e.g. {"shapeType": p.GEOM_BOX, ...}."""

    # ---------------------------------------------------------- shared logic
    def spawn(self, env: SimulationEnvironment) -> int:
        """Create the object at the origin, resting on the plane; return its id."""
        self.remove()
        cid = env.client_id
        shape = self._shape_arguments()
        collision = p.createCollisionShape(physicsClientId=cid, **shape)
        visual_shape = dict(shape)
        if "height" in visual_shape:  # createVisualShape calls the height "length"
            visual_shape["length"] = visual_shape.pop("height")
        visual = p.createVisualShape(rgbaColor=self.colour, physicsClientId=cid, **visual_shape)
        body = p.createMultiBody(self.mass, collision, visual, [0.0, 0.0, self.half_height],
                                 [0, 0, 0, 1], physicsClientId=cid)
        # a little rolling/spinning friction stops the cylinder rolling away
        p.changeDynamics(body, -1, lateralFriction=self.friction, rollingFriction=0.0005,
                         spinningFriction=0.001, physicsClientId=cid)
        self._env, self._body_id = env, body
        return body

    def remove(self) -> None:
        """Delete the object from the world (safe to call twice)."""
        if self._body_id is not None and self._env is not None and self._env.is_connected:
            p.removeBody(self._body_id, physicsClientId=self._env.client_id)
        self._body_id = None

    @property
    def body_id(self) -> int:
        if self._body_id is None:
            raise SimulationError(f"{self.name} has not been spawned")
        return self._body_id

    @property
    def is_spawned(self) -> bool:
        return self._body_id is not None

    def get_pose(self) -> Pose:
        pos, orn = p.getBasePositionAndOrientation(self.body_id,
                                                   physicsClientId=self._env.client_id)
        return Pose.from_arrays(pos, orn)

    def height_above_ground(self) -> float:
        """Current height (z) of the object's centre."""
        return self.get_pose().position[2]
