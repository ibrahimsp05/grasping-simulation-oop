"""Reproducible experiments.

Each trained model keeps the settings it was trained with (a TrainingRun), so
"Reproduce this result" can train it again and check it gives the same scores.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

from .classifier_service import ModelTrainer
from .classifiers import GraspPredictor, create_model
from .dataset import DatasetError, GraspDataset
from .model_store import ModelRecord
from .schema import FEATURE_SETS


@dataclass(frozen=True)
class TrainingRun:
    """Everything needed to train a model again and get the same result."""

    model_name: str  # e.g. "svm_rbf"
    feature_set: str = "pose_6d"  # a key of FEATURE_SETS
    pose: str = "auto"  # "auto", "planned" or "measured"
    per_pair: bool = False
    seed: int = 0  # for balancing, splitting, cross-validation and the model
    cv_folds: int = 5
    cv_repeats: int = 1
    test_size: float = 0.2


def run_training(frame: pd.DataFrame, run: TrainingRun):
    """Train one model from a raw grasp table and keep the settings on the result."""
    if run.feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set '{run.feature_set}'")
    data = GraspDataset(frame, FEATURE_SETS[run.feature_set], run.pose).balanced(seed=run.seed)
    split = data.split(test_size=run.test_size, seed=run.seed)
    trainer = ModelTrainer(cv_folds=run.cv_folds, seed=run.seed, cv_repeats=run.cv_repeats)
    if run.per_pair:
        model, result = trainer.train_per_pair(run.model_name, data, split)
    else:
        model = create_model(run.model_name, seed=run.seed, feature_set=data.feature_set)
        model, result = trainer.train(model, split, data.fingerprint())
    result.run = asdict(run)
    return model, result


@dataclass
class Reproduction:
    """The retrained model and whether it matches the saved one."""

    model: GraspPredictor
    result: object  # TrainingResult or PerPairResult
    same_data: bool  # the dataset fingerprint matches
    same_scores: bool  # CV and test accuracy match


def reproduce(record: ModelRecord, frame: pd.DataFrame) -> Reproduction:
    """Train the model in `record` again on `frame` with its saved settings."""
    saved = record.details
    if not saved.get("run"):
        raise DatasetError("This model was saved without its training settings, "
                           "so it cannot be reproduced")
    model, result = run_training(frame, TrainingRun(**saved["run"]))
    same_scores = (abs(saved["cv_accuracy_mean"] - result.cv_accuracy_mean) < 1e-9
                   and abs(saved["test_accuracy"] - result.test_accuracy) < 1e-9)
    return Reproduction(model, result,
                        same_data=saved["dataset_fingerprint"] == result.dataset_fingerprint,
                        same_scores=same_scores)


def compare_records(records: list[ModelRecord]) -> pd.DataFrame:
    """Saved models side by side, one row each, for the comparison page."""
    rows = []
    for r in records:
        run = r.details.get("run") or {}
        rows.append({
            "id": r.record_id,
            "model": r.model_name,
            "features": r.feature_set,
            "per_pair": run.get("per_pair"),
            "seed": run.get("seed"),
            "cv": f"{run.get('cv_folds')}x{run.get('cv_repeats')}" if run else None,
            "cv_accuracy": r.cv_accuracy,
            "test_accuracy": r.test_accuracy,
            "dataset": r.dataset_fingerprint,
            "trained_at": r.trained_at,
        })
    return pd.DataFrame(rows)
