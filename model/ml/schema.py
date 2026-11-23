"""Shared data contract between the simulation and the ML code.

Columns are selected by NAME, never by position, so the simulation side can
reorder columns (e.g. roll, yaw, pitch) without breaking training.
"""

POSITION_COLUMNS = ["x", "y", "z"]
ANGLE_COLUMNS = ["roll", "pitch", "yaw"]  # radians
FEATURE_COLUMNS = POSITION_COLUMNS + ANGLE_COLUMNS
LABEL_COLUMN = "success"  # 1 = successful grasp, 0 = failure (matches the simulation CSV)
