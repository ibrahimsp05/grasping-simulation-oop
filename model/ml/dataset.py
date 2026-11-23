"""Loading, validating, balancing and splitting grasp datasets."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .schema import FEATURE_COLUMNS, LABEL_COLUMN


class DatasetError(ValueError):
    """Raised when a grasp dataset does not match the expected schema."""


@dataclass
class DataSplit:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


class GraspDataset:
    """A validated table of grasp poses (features) and success labels."""

    def __init__(self, frame: pd.DataFrame):
        self._frame = self._validate(frame)

    # ---- construction -------------------------------------------------
    @classmethod
    def from_csv(cls, path: str | Path) -> "GraspDataset":
        try:
            frame = pd.read_csv(path)
        except (OSError, pd.errors.ParserError) as exc:
            raise DatasetError(f"Could not read dataset '{path}': {exc}") from exc
        return cls(frame)

    @staticmethod
    def _validate(frame: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in FEATURE_COLUMNS + [LABEL_COLUMN] if c not in frame.columns]
        if missing:
            raise DatasetError(f"Dataset is missing columns: {missing}")
        # Keep only the contract columns, features first and label last (brief requirement).
        frame = frame[FEATURE_COLUMNS + [LABEL_COLUMN]].dropna().copy()
        labels = set(frame[LABEL_COLUMN].unique())
        if not labels <= {0, 1}:
            raise DatasetError(f"Labels must be 0/1, found {sorted(labels)}")
        frame[LABEL_COLUMN] = frame[LABEL_COLUMN].astype(int)
        if frame[LABEL_COLUMN].nunique() < 2:
            raise DatasetError("Dataset needs both successful and failed grasps")
        return frame.reset_index(drop=True)

    # ---- accessors ----------------------------------------------------
    @property
    def frame(self) -> pd.DataFrame:
        return self._frame.copy()

    @property
    def X(self) -> pd.DataFrame:
        return self._frame[FEATURE_COLUMNS]

    @property
    def y(self) -> pd.Series:
        return self._frame[LABEL_COLUMN]

    def __len__(self) -> int:
        return len(self._frame)

    def class_counts(self) -> dict[int, int]:
        return self.y.value_counts().sort_index().to_dict()

    def fingerprint(self) -> str:
        """Stable hash of the data, for reproducibility records."""
        raw = pd.util.hash_pandas_object(self._frame, index=False).values.tobytes()
        return hashlib.sha256(raw).hexdigest()[:16]

    # ---- operations ---------------------------------------------------
    def balanced(self, seed: int = 0) -> "GraspDataset":
        """Downsample the majority class so both classes have equal counts."""
        n = min(self.class_counts().values())
        parts = [
            group.sample(n=n, random_state=seed)
            for _, group in self._frame.groupby(LABEL_COLUMN)
        ]
        shuffled = pd.concat(parts).sample(frac=1, random_state=seed)
        return GraspDataset(shuffled)

    def split(self, test_size: float = 0.2, seed: int = 0) -> DataSplit:
        """Stratified train/test split; the test part must never be used for training."""
        X_tr, X_te, y_tr, y_te = train_test_split(
            self.X, self.y, test_size=test_size, stratify=self.y, random_state=seed
        )
        return DataSplit(X_tr, X_te, y_tr, y_te)
