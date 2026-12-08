"""Loading, validating, balancing and splitting grasp datasets."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .schema import (
    ANGLE_COLUMNS,
    LABEL_COLUMN,
    PAIR_COLUMNS,
    PLANNED_PREFIX,
    POSE_6D,
    QUATERNION_COLUMNS,
    FeatureSet,
    contact_columns,
)


class DatasetError(ValueError):
    """Raised when a grasp dataset does not match the expected schema."""


@dataclass
class DataSplit:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def add_quaternions(frame: pd.DataFrame) -> pd.DataFrame:
    """Add qx, qy, qz, qw computed from roll/pitch/yaw (same result as
    pybullet.getQuaternionFromEuler), with qw >= 0 so q and -q are not both used."""
    half = {c: frame[c].to_numpy() / 2 for c in ANGLE_COLUMNS}
    cr, sr = np.cos(half["roll"]), np.sin(half["roll"])
    cp, sp = np.cos(half["pitch"]), np.sin(half["pitch"])
    cy, sy = np.cos(half["yaw"]), np.sin(half["yaw"])
    q = np.stack([
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ], axis=1)
    q[q[:, 3] < 0] *= -1
    out = frame.copy()
    out[QUATERNION_COLUMNS] = q
    return out


class GraspDataset:
    """A validated table of grasp features and success labels.

    Only the columns of the chosen FeatureSet (plus gripper/object, if the
    data has them, so it can be split per pair) are kept.
    """

    def __init__(self, frame: pd.DataFrame, feature_set: FeatureSet = POSE_6D,
                 pose: str = "auto"):
        """pose: "auto" uses the planned pose if the data has it, "planned" requires
        it, "measured" uses the pose recorded after the fingers closed."""
        if pose not in ("auto", "planned", "measured"):
            raise ValueError(f"Unknown pose '{pose}'")
        has_planned = PLANNED_PREFIX + "x" in frame.columns
        if not feature_set.planned and (pose == "planned" or (pose == "auto" and has_planned)):
            feature_set = feature_set.as_planned()
        self.feature_set = feature_set
        self._frame = self._validate(frame, feature_set)

    @classmethod
    def from_csv(cls, path: str | Path, feature_set: FeatureSet = POSE_6D,
                 pose: str = "auto") -> "GraspDataset":
        try:
            frame = pd.read_csv(path)
        except (OSError, pd.errors.ParserError) as exc:
            raise DatasetError(f"Could not read dataset '{path}': {exc}") from exc
        return cls(frame, feature_set, pose)

    @staticmethod
    def _validate(frame: pd.DataFrame, feature_set: FeatureSet) -> pd.DataFrame:
        if set(QUATERNION_COLUMNS) & set(feature_set.numeric) and \
                not set(QUATERNION_COLUMNS) <= set(frame.columns) and \
                set(ANGLE_COLUMNS) <= set(frame.columns):
            frame = add_quaternions(frame)
        features = feature_set.columns(frame.columns)
        if feature_set.include_contacts and not contact_columns(frame.columns):
            raise DatasetError(f"Feature set '{feature_set.name}' needs contact columns, "
                               "but the dataset has none")
        missing = [c for c in features + [LABEL_COLUMN] if c not in frame.columns]
        if missing:
            raise DatasetError(f"Dataset is missing columns: {missing}")
        pair = [c for c in PAIR_COLUMNS if c in frame.columns and c not in features]
        # Features first, label last (brief requirement); gripper/object kept for grouping.
        frame = frame[features + pair + [LABEL_COLUMN]].dropna().copy()
        labels = set(frame[LABEL_COLUMN].unique())
        if not labels <= {0, 1}:
            raise DatasetError(f"Labels must be 0/1, found {sorted(labels)}")
        frame[LABEL_COLUMN] = frame[LABEL_COLUMN].astype(int)
        if frame[LABEL_COLUMN].nunique() < 2:
            raise DatasetError("Dataset needs both successful and failed grasps")
        return frame.reset_index(drop=True)

    def _derive(self, frame: pd.DataFrame) -> "GraspDataset":
        return GraspDataset(frame, self.feature_set)

    @property
    def frame(self) -> pd.DataFrame:
        return self._frame.copy()

    @property
    def feature_columns(self) -> list[str]:
        return self.feature_set.columns(self._frame.columns)

    @property
    def X(self) -> pd.DataFrame:
        """Features, plus gripper/object when present (per-pair models route on them)."""
        return self._frame.drop(columns=[LABEL_COLUMN])

    @property
    def y(self) -> pd.Series:
        return self._frame[LABEL_COLUMN]

    @property
    def has_pairs(self) -> bool:
        return all(c in self._frame.columns for c in PAIR_COLUMNS)

    def __len__(self) -> int:
        return len(self._frame)

    def class_counts(self) -> dict[int, int]:
        return self.y.value_counts().sort_index().to_dict()

    def fingerprint(self) -> str:
        """Stable hash of the data, for reproducibility records."""
        raw = pd.util.hash_pandas_object(self._frame, index=False).values.tobytes()
        return hashlib.sha256(raw).hexdigest()[:16]

    def balanced(self, seed: int = 0) -> "GraspDataset":
        """Equal successes and failures. With gripper/object columns, each pair is
        balanced on its own, so no pair is dominated by one class."""
        groups = self._frame.groupby(PAIR_COLUMNS) if self.has_pairs else [(None, self._frame)]
        parts = []
        for _, group in groups:
            counts = group[LABEL_COLUMN].value_counts()
            if len(counts) < 2:
                continue  # a pair with only one class cannot be balanced
            n = counts.min()
            parts += [g.sample(n=n, random_state=seed) for _, g in group.groupby(LABEL_COLUMN)]
        if not parts:
            raise DatasetError("No gripper/object pair has both successes and failures")
        return self._derive(pd.concat(parts).sample(frac=1, random_state=seed))

    def by_pair(self) -> dict[tuple[str, str], "GraspDataset"]:
        """One dataset per (gripper, object)."""
        if not self.has_pairs:
            raise DatasetError("Per-pair data needs 'gripper' and 'object' columns")
        return {key: self._derive(group) for key, group in self._frame.groupby(PAIR_COLUMNS)}

    def split(self, test_size: float = 0.2, seed: int = 0) -> DataSplit:
        """Stratified train/test split (by pair and label when pairs are known).
        The test part must never be used for training."""
        strata = self.y.astype(str)
        if self.has_pairs:
            strata = self._frame[PAIR_COLUMNS].astype(str).agg("/".join, axis=1) + "/" + strata
        X_tr, X_te, y_tr, y_te = train_test_split(
            self.X, self.y, test_size=test_size, stratify=strata, random_state=seed
        )
        return DataSplit(X_tr, X_te, y_tr, y_te)
