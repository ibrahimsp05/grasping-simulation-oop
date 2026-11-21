"""Floating grippers. Add a new hand by subclassing BaseGripper (or one of the
intermediate classes) and registering it in GRIPPERS."""

from .base_gripper import BaseGripper
from .three_finger import SchunkSDHGripper
from .two_finger import PR2Gripper, TwoFingerGripper

GRIPPERS: dict[str, type[BaseGripper]] = {cls.name: cls for cls in (PR2Gripper, SchunkSDHGripper)}

__all__ = ["BaseGripper", "TwoFingerGripper", "PR2Gripper", "SchunkSDHGripper", "GRIPPERS"]
