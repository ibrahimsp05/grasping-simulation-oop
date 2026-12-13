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

# Owner name for bundled datasets in data/ (readable by everyone); reserved, so no
# account can be registered under it or under the log's placeholder names.
SYSTEM_OWNER = "system"
RESERVED_USERNAMES = (SYSTEM_OWNER, "anonymous")

MAX_NAME_LENGTH = 80  # dataset and model display names
AUDIT_QUERY_LIMIT = 2000  # rows shown in the audit log view
