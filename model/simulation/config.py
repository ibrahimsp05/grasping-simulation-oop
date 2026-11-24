"""All tunable numbers of the simulation in one place (SI units: m, s)."""

from dataclasses import dataclass
from pathlib import Path

# assets/urdf holds the Moodle gripper models
ASSETS_DIR = Path(__file__).resolve().parents[2] / "assets" / "urdf"


@dataclass(frozen=True)
class SimulationConfig:
    """Physics and grasp-procedure settings. Frozen so a run's settings
    cannot change half way; tests pass a faster copy."""

    timestep: float = 1.0 / 240.0     # PyBullet default step
    gravity: float = -9.81

    # grasp procedure timings (brief: open, approach, advance, close, lift, hold)
    settle_seconds: float = 0.25      # let a new object come to rest
    open_seconds: float = 0.4
    approach_seconds: float = 0.6     # start pose -> approach pose
    advance_seconds: float = 0.8      # approach pose -> grasp pose
    close_seconds: float = 1.2
    lift_seconds: float = 1.5
    hold_seconds: float = 3.5         # brief: held for MORE than 3 s = success

    approach_distance: float = 0.10   # approach pose is this far back from the grasp pose
    lift_height: float = 0.20         # how high the object is lifted
    success_rise_fraction: float = 0.5  # object must rise >= 50% of lift_height
    constraint_force: float = 500.0   # N, strength of the "invisible hand" holding the gripper

    def steps(self, seconds: float) -> int:
        """Number of physics steps in `seconds` of simulated time."""
        return max(1, int(round(seconds / self.timestep)))
