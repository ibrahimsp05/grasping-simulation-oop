"""Graspable objects. Add a new object by subclassing BaseObject and
registering it in OBJECTS."""

from .base_object import BaseObject
from .cube import Cube
from .cylinder import Cylinder

OBJECTS: dict[str, type[BaseObject]] = {cls.name: cls for cls in (Cube, Cylinder)}

__all__ = ["BaseObject", "Cube", "Cylinder", "OBJECTS"]
