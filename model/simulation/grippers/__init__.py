"""Floating grippers. To add one: subclass BaseGripper and add it to GRIPPERS."""

from .base_gripper import BaseGripper
from .three_finger import SchunkSDHGripper
from .two_finger import Robotiq2F85Gripper

# name -> class, used to build grippers from a string (CLI / GUI combo box)
GRIPPERS: dict[str, type[BaseGripper]] = {cls.name: cls for cls in (Robotiq2F85Gripper,
                                                                  SchunkSDHGripper)}

__all__ = ["BaseGripper", "Robotiq2F85Gripper", "SchunkSDHGripper", "GRIPPERS"]
