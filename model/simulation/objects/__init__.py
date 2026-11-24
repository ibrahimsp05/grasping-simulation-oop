"""Graspable objects. To add one: subclass BaseObject and add it to OBJECTS."""

from .base_object import BaseObject
from .cube import Cube
from .cylinder import Cylinder

# name -> class, used to build objects from a string (CLI / GUI combo box)
OBJECTS: dict[str, type[BaseObject]] = {cls.name: cls for cls in (Cube, Cylinder)}

__all__ = ["BaseObject", "Cube", "Cylinder", "OBJECTS"]
