"""The grasp dataset: a pandas DataFrame with helper views.

Column order: features first, metadata next, label (`success`) last. Each row
holds the gripper base pose in the object frame twice:

* `planned_x ... planned_qw`: the planned candidate pose, before anything
  moved. This is what the classifier gets when predicting a new grasp, so it
  is the default training input.
* `x ... qw`: the pose measured after the fingers closed (shifted by a few cm
  by the closing fingers). Kept for analysis only.

The `seed` column records which sampler seed made each row, so the test phase
can choose a seed that was never used for training.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd

from .grasp_types import LABEL_COLUMN, PLANNED_POSE_FEATURES_6D, GraspResult

SEED_COLUMN = "seed"
METADATA_COLUMNS = ["gripper", "object", "object_rise", "slip", SEED_COLUMN]


class GraspDataset:
    """An ordered table of grasp outcomes."""

    def __init__(self, frame: pd.DataFrame | None = None):
        frame = pd.DataFrame() if frame is None else frame
        self._frame = self._ordered(frame.copy())

    @classmethod
    def from_results(cls, results: Iterable[GraspResult]) -> "GraspDataset":
        return cls(pd.DataFrame([r.to_row() for r in results]))

    @classmethod
    def from_csv(cls, path: str | Path) -> "GraspDataset":
        return cls(pd.read_csv(path))

    @staticmethod
    def _ordered(frame: pd.DataFrame) -> pd.DataFrame:
        """Reorder columns: features, then metadata, then the label."""
        if frame.empty or LABEL_COLUMN not in frame.columns:
            return frame
        meta = [c for c in METADATA_COLUMNS if c in frame.columns]
        features = [c for c in frame.columns if c not in meta and c != LABEL_COLUMN]
        return frame[features + meta + [LABEL_COLUMN]]

    @property
    def frame(self) -> pd.DataFrame:
        """The full table (a copy, so callers cannot change the dataset by accident)."""
        return self._frame.copy()

    def training_frame(self, features: Sequence[str] = PLANNED_POSE_FEATURES_6D) -> pd.DataFrame:
        """Only the feature columns and the label (default: planned 6-D pose)."""
        return self._frame[list(features) + [LABEL_COLUMN]].copy()

    def with_seed(self, seed: int | None) -> "GraspDataset":
        """Copy with every row tagged with the seed that generated it
        (left empty for an unseeded run, which cannot be reproduced)."""
        frame = self._frame.copy()
        frame[SEED_COLUMN] = pd.array([seed] * len(frame), dtype="Int64")
        return GraspDataset(frame)

    @property
    def seeds(self) -> set[int]:
        """Distinct seeds in the seed column."""
        if SEED_COLUMN not in self._frame.columns:
            return set()
        return {int(s) for s in self._frame[SEED_COLUMN].dropna().unique()}

    def class_counts(self) -> dict[int, int]:
        """{0: failures, 1: successes}."""
        if self._frame.empty:
            return {0: 0, 1: 0}
        counts = self._frame[LABEL_COLUMN].value_counts()
        return {0: int(counts.get(0, 0)), 1: int(counts.get(1, 0))}

    @property
    def is_balanced(self) -> bool:
        counts = self.class_counts()
        return counts[0] == counts[1]

    def balanced(self, per_class: int | None = None, seed: int = 0) -> "GraspDataset":
        """Randomly keep `per_class` rows of each label (default: as many as
        the smaller class has), then shuffle."""
        counts = self.class_counts()
        n = min(counts.values()) if per_class is None else per_class
        if n > min(counts.values()):
            raise ValueError(f"cannot take {n} per class from counts {counts}")
        parts = [self._frame[self._frame[LABEL_COLUMN] == label].sample(n=n, random_state=seed)
                 for label in (0, 1)]
        return GraspDataset(pd.concat(parts).sample(frac=1.0, random_state=seed)
                            .reset_index(drop=True))

    def save_csv(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._frame.to_csv(path, index=False)
        return path

    def __len__(self) -> int:
        return len(self._frame)

    def __repr__(self) -> str:
        return f"GraspDataset(rows={len(self)}, classes={self.class_counts()})"
