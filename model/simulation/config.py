"""Tunable constants for the grasp simulation, grouped in one dataclass.

Keeping them in a frozen dataclass (rather than module globals) means a run's
settings can be passed around, logged and compared, and tests can build a
faster configuration without monkey-patching.
"""

from dataclasses import dataclass, replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = PROJECT_ROOT / "assets" / "urdf"


@dataclass(frozen=True)
class SimulationConfig:
    """Physics and grasp-procedure settings (SI units: metres, seconds)."""

    timestep: float = 1.0 / 240.0
    gravity: float = -9.81

    # Grasp procedure (brief: open, approach pose, advance, close, lift, hold)
    approach_distance: float = 0.10   # back-off from the grasp pose along the approach axis
    approach_seconds: float = 0.6     # time to move from the start pose to the approach pose
    advance_seconds: float = 0.8      # time to advance from approach pose to grasp pose
    open_seconds: float = 0.4
    close_seconds: float = 1.2
    lift_height: float = 0.20         # brief: lift to "a specified height"
    lift_seconds: float = 1.5
    hold_seconds: float = 3.5         # brief: success = held for MORE than 3 s after lifting

    # Success rule: object must rise at least this fraction of lift_height
    # and still be touching the gripper at the end of the hold.
    success_rise_fraction: float = 0.5

    # How hard the "invisible hand" constraint holds the floating gripper (N)
    constraint_force: float = 500.0

    settle_seconds: float = 0.25      # let a freshly spawned object come to rest

    def steps(self, seconds: float) -> int:
        """Number of physics steps that cover `seconds` of simulated time."""
        return max(1, int(round(seconds / self.timestep)))

    def with_changes(self, **changes) -> "SimulationConfig":
        """Return a copy with some fields replaced (the original is frozen)."""
        return replace(self, **changes)
