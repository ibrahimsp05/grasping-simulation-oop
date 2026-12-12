"""Application paths and constants for the Robotic Grasp Planner GUI."""

from pathlib import Path

APP_NAME = "Robotic Grasp Planner"
APP_VERSION = "1.0.0"

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DATASET_PATH = DATA_DIR / "grasps_all_pairs_140.csv"

STORAGE_DIR = PROJECT_ROOT / "storage"
MODELS_DIR = STORAGE_DIR / "models"

MIN_USERNAME_LENGTH = 3
MIN_PASSWORD_LENGTH = 6
VALID_ROLES = ("user", "admin")
