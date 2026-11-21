"""Abstract graspable object.

Subclasses only describe their geometry; spawning, removal, pose queries and
friction setup are written once here (template method pattern).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import pybullet as p

from ..environment import SimulationEnvironment
from ..exceptions import SimulationError
from ..geometry import Pose


class BaseObject(ABC):
    """A rigid object resting on the ground plane that the gripper tries to lift."""

    #: registry key and display name; overridden by subclasses
    name: str = "object"

    def __init__(self, mass: float = 0.1, lateral_friction: float = 1.0,
                 colour: Sequence[float] = (0.8, 0.3, 0.2, 1.0)):
        if mass <= 0:
            raise ValueError("mass must be positive")
        self._mass = mass
        self._friction = lateral_friction
        self._colour = tuple(colour)
        self._env: SimulationEnvironment | None = None
        self._body_id: int | None = None

    # ------------------------------------------------------ geometry contract
    @property
    @abstractmethod
    def half_height(self) -> float:
        """Distance from the base frame origin to the ground when resting upright."""

    @property
    @abstractmethod
    def bounding_radius(self) -> float:
        """Radius of a sphere (about the object origin) enclosing the object."""

    @abstractmethod
    def _shape_arguments(self) -> dict:
        """Keyword arguments shared by createCollisionShape / createVisualShape."""

    @property
    def dimensions(self) -> dict[str, float]:
        """Human-readable size parameters, used for logging and the dataset."""
        return {}

    # ------------------------------------------------------------- lifecycle
    def spawn(self, env: SimulationEnvironment, xy: Sequence[float] = (0.0, 0.0),
              yaw: float = 0.0) -> int:
        """Create the body resting on the plane and return its PyBullet id."""
        if self._body_id is not None:
            self.remove()
        cid = env.client_id
        shape = self._shape_arguments()
        collision = p.createCollisionShape(physicsClientId=cid, **shape)
        visual_shape = dict(shape)
        if "height" in visual_shape:  # createVisualShape calls it "length"
            visual_shape["length"] = visual_shape.pop("height")
        visual = p.createVisualShape(rgbaColor=self._colour, physicsClientId=cid, **visual_shape)
        position = [float(xy[0]), float(xy[1]), self.half_height]
        orientation = p.getQuaternionFromEuler([0, 0, yaw])
        body = p.createMultiBody(self._mass, collision, visual, position, orientation,
                                 physicsClientId=cid)
        if body < 0:
            raise SimulationError(f"PyBullet could not create the {self.name}")
        p.changeDynamics(body, -1, lateralFriction=self._friction,
                         rollingFriction=0.0005, spinningFriction=0.001,
                         physicsClientId=cid)
        self._env, self._body_id = env, body
        return body

    def remove(self) -> None:
        if self._body_id is not None and self._env is not None and self._env.is_connected:
            p.removeBody(self._body_id, physicsClientId=self._env.client_id)
        self._body_id = None

    # --------------------------------------------------------------- queries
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
        """Current z of the object origin."""
        return self.get_pose().position[2]

    def __repr__(self) -> str:
        dims = ", ".join(f"{k}={v:g}" for k, v in self.dimensions.items())
        return f"{type(self).__name__}({dims})"
