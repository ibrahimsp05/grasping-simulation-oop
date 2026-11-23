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

# ---- validity checks (a run that fails one is discarded, not labelled "fail") ----
# Always on: object not at rest before the grasp, simulation went NaN.
# Optional: also discard runs where the gripper knocked the object or hit the floor.
# Left OFF because those are real, pose-dependent failures, not glitches. Measured
# on 90 random grasps per gripper/object pair, turning it on discards 40-85% of
# them and leaves almost no failures to learn from (cylinder: ~5% valid fails).
# An object knocked far away is also a failure, so there is no distance check.
DISCARD_COLLISIONS = False
MAX_START_SPEED = 0.01  # m/s and rad/s, object must be at rest before a grasp
MAX_APPROACH_SHIFT = 0.005  # m, object may not be pushed this far before closing
MAX_APPROACH_TILT = 0.1  # rad, object may not be tipped this much before closing
MAX_PENETRATION = 0.002  # m, gripper may not sink this far into the floor

# ---- default object properties ----
OBJECT_MASS = 0.2  # kg

# ---- dataset generation ----
DATASET_DIR = PROJECT_ROOT / "storage" / "datasets"  # generated CSVs (gitignored)
SAMPLES_PER_CLASS = 100  # balanced training set: this many successes AND failures
TEST_GRASPS = 30  # separate test set, same sampler, different seed
MAX_ATTEMPTS_FACTOR = 20  # give up after this many tries per sample wanted
