"""Graspable objects. Import them from here: `from model.simulation.objects import ...`."""

from model.simulation.objects.base_object import BaseObject
from model.simulation.objects.box import Box
from model.simulation.objects.cylinder import Cylinder

# Name -> class, so a name from the CLI or GUI picks an object.
OBJECTS: dict[str, type[BaseObject]] = {
    "box": Box,
    "cylinder": Cylinder,
}

__all__ = ["BaseObject", "Box", "Cylinder", "OBJECTS"]
