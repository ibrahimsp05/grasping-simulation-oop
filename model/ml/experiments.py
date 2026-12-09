"""Experiments: which feature set works best, one model or one per pair, and
how well a model does on an object or gripper it was not trained on."""

from __future__ import annotations

import pandas as pd

from .classifier_service import ModelTrainer
from .classifiers import MODEL_REGISTRY
from .dataset import DatasetError, GraspDataset
from .evaluation import classification_metrics
from .schema import FEATURE_SETS, PAIR_COLUMNS, FeatureSet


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


def generalisation_test(
    frame: pd.DataFrame,
    hold_out: str = "object",
    model_names: list[str] | None = None,
    seed: int = 0,
    cv_folds: int = 5,
    cv_repeats: int = 1,
) -> pd.DataFrame:
    """Train on every object (or gripper) except one, then test on the one left out.

    For comparison, each row also gives the score of a model trained and tested on
    the left-out group itself (80/20 split), so the drop from unseen data shows.
    Only the pose is used: the model cannot be told about an object it never saw.
    """
    if hold_out not in PAIR_COLUMNS:
        raise ValueError(f"hold_out must be one of {PAIR_COLUMNS}")
    if hold_out not in frame.columns:
        raise DatasetError(f"The data has no '{hold_out}' column")
    trainer = ModelTrainer(cv_folds=cv_folds, seed=seed, cv_repeats=cv_repeats)
    names = model_names or list(MODEL_REGISTRY)
    groups = sorted(frame[hold_out].unique())
    if len(groups) < 2:
        raise DatasetError(f"Need at least two values of '{hold_out}' to hold one out")

    rows = []
    for unseen in groups:
        train = GraspDataset(frame[frame[hold_out] != unseen]).balanced(seed=seed)
        test = GraspDataset(frame[frame[hold_out] == unseen])  # natural mix, not balanced
        model, result = trainer.compare(train, train.split(test_size=0.2, seed=seed), names)[0]
        model.fit(train.X, train.y)
        unseen_score = classification_metrics(test.y, model.predict(test.X))

        own = test.balanced(seed=seed)
        _, own_result = trainer.compare(own, own.split(test_size=0.2, seed=seed), names)[0]
        rows.append({
            "held_out": f"{hold_out}={unseen}",
            "trained_on": ", ".join(g for g in groups if g != unseen),
            "best_model": result.model_name,
            "cv_accuracy_seen": result.cv_accuracy_mean,
            "balanced_accuracy_unseen": unseen_score.balanced_accuracy,
            "cv_accuracy_if_trained_on_it": own_result.cv_accuracy_mean,
            "n_train": len(train),
            "n_unseen": len(test),
        })
    return pd.DataFrame(rows)
