"""Grasp dataset as a pandas DataFrame, plus balancing.

Column order follows the brief: pose features first, the label last. Each row
holds two poses of the gripper base in the object frame:

* `planned_x ... planned_qw` - the candidate pose the sampler planned, before
  anything moved. This is what a classifier sees when it predicts a new grasp,
  so it is the default training input (`training_frame()`).
* `x ... qw` - the pose measured after the fingers closed (before lifting),
  kept for analysis; it is shifted by the closing fingers, so it is not
  available at prediction time.

Extra columns (contacts, gripper/object names, diagnostics and the sampler
`seed` that generated each row) are kept in the full table but dropped by
`training_frame()` unless asked for.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd

from .grasp_types import LABEL_COLUMN, PLANNED_POSE_FEATURES_6D, GraspResult

#: column holding the sampler seed that generated each row
SEED_COLUMN = "seed"
METADATA_COLUMNS = ["gripper", "object", "object_rise", "slip", SEED_COLUMN]


class GraspDataset:
    """An ordered collection of grasp outcomes with DataFrame views."""

    def __init__(self, frame: pd.DataFrame | None = None):
        self._frame = frame.copy() if frame is not None else pd.DataFrame()

    # ----------------------------------------------------------- building
    @classmethod
    def from_results(cls, results: Iterable[GraspResult]) -> "GraspDataset":
        return cls(cls._ordered(pd.DataFrame([r.to_row() for r in results])))

    @classmethod
    def from_frame(cls, frame: pd.DataFrame) -> "GraspDataset":
        """Wrap an existing table, reordering it to features/metadata/label."""
        if LABEL_COLUMN not in frame.columns:
            raise KeyError(f"table has no '{LABEL_COLUMN}' column")
        return cls(cls._ordered(frame))

    @classmethod
    def from_csv(cls, path: str | Path) -> "GraspDataset":
        return cls.from_frame(pd.read_csv(path))

    def add(self, result: GraspResult) -> None:
        row = pd.DataFrame([result.to_row()])
        frame = row if self._frame.empty else pd.concat([self._frame, row], ignore_index=True)
        self._frame = self._ordered(frame)

    @staticmethod
    def _ordered(frame: pd.DataFrame) -> pd.DataFrame:
        """Features first, metadata next, label last."""
        if frame.empty:
            return frame
        meta = [c for c in METADATA_COLUMNS if c in frame.columns]
        features = [c for c in frame.columns if c not in meta and c != LABEL_COLUMN]
        return frame[features + meta + [LABEL_COLUMN]]

    # -------------------------------------------------------------- views
    @property
    def frame(self) -> pd.DataFrame:
        """Full table (a copy, so callers cannot corrupt the dataset)."""
        return self._frame.copy()

    def training_frame(self, features: Sequence[str] = PLANNED_POSE_FEATURES_6D) -> pd.DataFrame:
        """Only the chosen feature columns followed by the label column
        (default: the planned 6-D pose, matching what `evaluate_predictor` feeds
        the classifier)."""
        missing = [c for c in features if c not in self._frame.columns]
        if missing:
            raise KeyError(f"dataset has no columns {missing}")
        return self._frame[list(features) + [LABEL_COLUMN]].copy()

    def with_seed(self, seed: int | None) -> "GraspDataset":
        """Copy of this dataset with every row tagged with the generating seed
        (empty if the run was unseeded, so it cannot be reproduced)."""
        frame = self._frame.copy()
        frame[SEED_COLUMN] = pd.array([seed] * len(frame), dtype="Int64")
        return GraspDataset(self._ordered(frame))

    @property
    def seeds(self) -> set[int]:
        """Distinct seeds recorded in the seed column (empty if none)."""
        if SEED_COLUMN not in self._frame.columns:
            return set()
        return {int(s) for s in self._frame[SEED_COLUMN].dropna().unique()}

    def class_counts(self) -> dict[int, int]:
        if self._frame.empty:
            return {0: 0, 1: 0}
        counts = self._frame[LABEL_COLUMN].value_counts()
        return {0: int(counts.get(0, 0)), 1: int(counts.get(1, 0))}

    @property
    def is_balanced(self) -> bool:
        c = self.class_counts()
        return c[0] == c[1]

    def balanced(self, per_class: int | None = None, seed: int = 0) -> "GraspDataset":
        """Randomly down-sample so both classes have the same number of rows
        (`per_class` each, or as many as the minority class has)."""
        counts = self.class_counts()
        n = min(counts.values()) if per_class is None else per_class
        if n > min(counts.values()):
            raise ValueError(f"cannot take {n} per class from counts {counts}")
        parts = [self._frame[self._frame[LABEL_COLUMN] == label].sample(n=n, random_state=seed)
                 for label in (0, 1)]
        out = pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)
        return GraspDataset(out)

    def save_csv(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._frame.to_csv(path, index=False)
        return path

    def __len__(self) -> int:
        return len(self._frame)

    def __repr__(self) -> str:
        return f"GraspDataset(rows={len(self)}, classes={self.class_counts()})"
