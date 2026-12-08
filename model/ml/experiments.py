"""Compare feature sets, and one shared model vs one model per gripper/object.

The brief asks to "test which feature combination leads to best results";
this runs every combination on the same data and returns one table.
"""

from __future__ import annotations

import pandas as pd

from .classifier_service import ModelTrainer
from .classifiers import MODEL_REGISTRY
from .dataset import DatasetError, GraspDataset
from .schema import FEATURE_SETS, FeatureSet


def compare_feature_sets(
    frame: pd.DataFrame,
    feature_sets: list[FeatureSet] | None = None,
    model_names: list[str] | None = None,
    per_pair: bool = True,
    seed: int = 0,
    cv_folds: int = 5,
    cv_repeats: int = 1,
    poses: tuple[str, ...] = ("auto",),
) -> pd.DataFrame:
    """One row per (feature set, pose, shared/per-pair) with the best model's CV and
    held-out accuracy. Feature sets the data cannot support are listed as skipped.
    Pass poses=("planned", "measured") to compare the two poses."""
    trainer = ModelTrainer(cv_folds=cv_folds, seed=seed, cv_repeats=cv_repeats)
    names = model_names or list(MODEL_REGISTRY)
    rows = []
    combos = [(fs, pose) for pose in poses for fs in (feature_sets or FEATURE_SETS.values())]
    for fs, pose in combos:
        base = {"feature_set": fs.name, "pose": pose,
                "usable_for_planning": not fs.needs_execution and pose != "measured"}
        try:
            data = GraspDataset(frame, fs, pose=pose).balanced(seed=seed)
        except DatasetError as exc:
            rows.append({**base, "mode": "skipped", "note": str(exc)})
            continue
        split = data.split(seed=seed)

        _, best = trainer.compare(data, split, names)[0]
        rows.append({**base, "mode": "shared", "best_model": best.model_name,
                     "cv_accuracy": best.cv_accuracy_mean, "cv_std": best.cv_accuracy_std,
                     "test_accuracy": best.test_accuracy, "n": len(data)})

        if per_pair and data.has_pairs:
            results = [trainer.train_per_pair(n, data, split)[1] for n in names]
            top = max(results, key=lambda r: r.cv_accuracy_mean)
            rows.append({**base, "mode": "per_pair", "best_model": top.model_name,
                         "cv_accuracy": top.cv_accuracy_mean, "cv_std": float("nan"),
                         "test_accuracy": top.test_accuracy, "n": len(data)})
    return pd.DataFrame(rows)
