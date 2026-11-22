"""Shared constants for the grasp planner (simulation settings, timings, forces)."""

from pathlib import Path

# ---- paths ----
PROJECT_ROOT = Path(__file__).resolve().parent
URDF_DIR = PROJECT_ROOT / "assets" / "urdf"  # our own robot models

# ---- physics world ----
GRAVITY = -9.81  # m/s^2 along z
TIMESTEP = 1 / 240  # s, PyBullet default

# ---- forces and friction ----
GRIP_FORCE = 100.0  # N, force used by the finger joint motors
CONSTRAINT_FORCE = 2000.0  # N, strength of the "invisible hand" holding the gripper
FRICTION = 2.0  # lateral friction for fingers and object

# ---- grasp motion ----
APPROACH_DISTANCE = 0.50  # m, how far back from the grasp pose the approach pose is
LIFT_HEIGHT = 0.20  # m, how high the gripper lifts the object

# ---- timings (seconds of simulated time) ----
SETTLE_SECONDS = 0.5  # let a freshly loaded body come to rest
APPROACH_SECONDS = 1.0  # move from approach pose to grasp pose
FINGER_CLOSE_SECONDS = 0.5  # default time for fingers to close (< CLOSE_SECONDS)
CLOSE_SECONDS = 2.0  # wait after closing the fingers, before lifting
LIFT_SECONDS = 3.0  # slow lift so a weak grip is not jerked loose
HOLD_SECONDS = 3.0  # brief: object must stay held > 3 s after lifting

# ---- labelling ----
MIN_LIFT_FRACTION = 0.5  # object must rise by at least this fraction of LIFT_HEIGHT

# ---- default object properties ----
OBJECT_MASS = 0.2  # kg
