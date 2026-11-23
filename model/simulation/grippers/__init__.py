"""Gripper models. Import them from here: `from model.simulation.grippers import ...`."""

from model.simulation.grippers.base_gripper import BaseGripper
from model.simulation.grippers.pr2_gripper import PR2Gripper
from model.simulation.grippers.three_finger_gripper import ThreeFingerGripper
from model.simulation.grippers.wsg50_gripper import WSG50Gripper

# Name -> class, so a name from the CLI or GUI picks a gripper. ThreeFingerGripper
# exists but is deliberately not registered: the project does not use it.
GRIPPERS: dict[str, type[BaseGripper]] = {
    "pr2": PR2Gripper,
    "wsg50": WSG50Gripper,
}

__all__ = ["BaseGripper", "GRIPPERS", "PR2Gripper", "ThreeFingerGripper", "WSG50Gripper"]
