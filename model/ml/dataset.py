"""Grasp dataset: schema, class balancing and CSV storage.

A dataset is a pandas DataFrame with the feature columns first and the label in
the last column (1 = successful grasp, 0 = failed grasp). The features are the
gripper pose in the object frame, measured before lifting.
"""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import config

FEATURE_COLUMNS = ["x", "y", "z", "roll", "pitch", "yaw"]
LABEL_COLUMN = "label"
COLUMNS = [*FEATURE_COLUMNS, LABEL_COLUMN]


def build_frame(features: list, labels: list) -> pd.DataFrame:
    """Make a dataset from parallel lists of feature vectors and 0/1 labels."""
    frame = pd.DataFrame(features, columns=FEATURE_COLUMNS)
    frame[LABEL_COLUMN] = np.asarray(labels, dtype=int)
    return frame


def balance(frame: pd.DataFrame, per_class: int, seed: Optional[int] = None) -> pd.DataFrame:
    """Keep `per_class` random rows of each label, shuffled.

    Raises ValueError if a class has fewer than `per_class` rows.
    """
    parts = []
    for label, group in frame.groupby(LABEL_COLUMN):
        if len(group) < per_class:
            raise ValueError(
                f"class {label} has {len(group)} rows, need {per_class} to balance"
            )
        parts.append(group.sample(n=per_class, random_state=seed))
    shuffled = pd.concat(parts).sample(frac=1, random_state=seed)
    return shuffled.reset_index(drop=True)


def split(
    frame: pd.DataFrame, test_fraction: float = 0.2, seed: Optional[int] = None
) -> tuple:
    """Split into (train, validation) frames, keeping the class mix in both.

    This is for model selection inside the training data. The separate test set
    from the sampler is never touched by it.
    """
    train, held_out = train_test_split(
        frame,
        test_size=test_fraction,
        random_state=seed,
        stratify=frame[LABEL_COLUMN],
    )
    return train.reset_index(drop=True), held_out.reset_index(drop=True)


def dataset_path(
    gripper: str, obj: str, split: str, directory: Optional[Path] = None
) -> Path:
    """Where the CSV for one gripper/object pair lives, e.g. pr2_box_train.csv."""
    directory = directory or config.DATASET_DIR
    return directory / f"{gripper}_{obj}_{split}.csv"


def save_csv(frame: pd.DataFrame, path: Path) -> Path:
    """Write the dataset, creating the folder if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


def load_csv(path: Path) -> pd.DataFrame:
    """Read a dataset and check it has the expected columns."""
    frame = pd.read_csv(path)
    if list(frame.columns) != COLUMNS:
        raise ValueError(
            f"{path} has columns {list(frame.columns)}, expected {COLUMNS}"
        )
    return frame
