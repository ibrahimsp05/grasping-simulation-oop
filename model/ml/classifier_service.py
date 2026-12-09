"""Hyperparameter search and model comparison (saving models: see model_store.py)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold

from .classifiers import MODEL_REGISTRY, GraspClassifier, PerPairClassifier, create_model
from .dataset import DatasetError, DataSplit, GraspDataset
from .schema import PAIR_COLUMNS


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


@dataclass
class TrainingResult:
    model_name: str
    best_params: dict
    cv_accuracy_mean: float
    cv_accuracy_std: float
    test_accuracy: float
    n_train: int
    n_test: int
    seed: int
    dataset_fingerprint: str
    feature_set: str = "pose_6d"
    cv_folds: int = 5
    cv_repeats: int = 1
    owner: str = ""  # set by the ModelStore when saved for a user
    trained_at: str = field(default_factory=_now)
    run: dict = field(default_factory=dict)  # TrainingRun settings, to reproduce it


@dataclass
class PerPairResult:
    """Training summary for a PerPairClassifier: one TrainingResult per pair."""

    model_name: str
    per_pair: dict  # "gripper/object" -> TrainingResult
    cv_accuracy_mean: float  # average over pairs, weighted by training size
    test_accuracy: float  # all pairs' test grasps together
    n_train: int
    n_test: int
    seed: int
    dataset_fingerprint: str
    feature_set: str
    owner: str = ""  # set by the ModelStore when saved for a user
    trained_at: str = field(default_factory=_now)
    run: dict = field(default_factory=dict)  # TrainingRun settings, to reproduce it


class ModelTrainer:
    """Trains GraspClassifiers with cross-validated grid search.

    cv_repeats > 1 repeats k-fold cross-validation with different shuffles, so
    the reported accuracy does not depend on one lucky or unlucky split.
    """

    def __init__(self, cv_folds: int = 5, seed: int = 0, cv_repeats: int = 1):
        if cv_folds < 2 or cv_repeats < 1:
            raise ValueError("cv_folds must be >= 2 and cv_repeats >= 1")
        self.cv_folds = cv_folds
        self.seed = seed
        self.cv_repeats = cv_repeats

    def _cv(self):
        if self.cv_repeats == 1:
            return StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.seed)
        return RepeatedStratifiedKFold(n_splits=self.cv_folds, n_repeats=self.cv_repeats,
                                       random_state=self.seed)

    def train(
        self, model: GraspClassifier, split: DataSplit, fingerprint: str = ""
    ) -> tuple[GraspClassifier, TrainingResult]:
        smallest = int(split.y_train.value_counts().min()) if split.y_train.nunique() > 1 else 0
        if smallest < self.cv_folds:
            raise DatasetError(
                f"Not enough data: the smaller class has {smallest} training grasps, "
                f"but {self.cv_folds}-fold cross-validation needs at least {self.cv_folds}."
            )
        search = GridSearchCV(model.pipeline, model.param_grid(), cv=self._cv(),
                              scoring="accuracy")
        search.fit(split.X_train, split.y_train)

        model.pipeline = search.best_estimator_
        i = search.best_index_
        result = TrainingResult(
            model_name=model.name,
            best_params=search.best_params_,
            cv_accuracy_mean=float(search.cv_results_["mean_test_score"][i]),
            cv_accuracy_std=float(search.cv_results_["std_test_score"][i]),
            test_accuracy=float(accuracy_score(split.y_test, model.predict(split.X_test))),
            n_train=len(split.y_train),
            n_test=len(split.y_test),
            seed=self.seed,
            dataset_fingerprint=fingerprint,
            feature_set=model.feature_set.name,
            cv_folds=self.cv_folds,
            cv_repeats=self.cv_repeats,
        )
        return model, result

    def compare(
        self, dataset: GraspDataset, split: DataSplit, names: list[str] | None = None
    ) -> list[tuple[GraspClassifier, TrainingResult]]:
        """Train every model (or the named ones), best cross-validation score first."""
        outcomes = [
            self.train(create_model(n, seed=self.seed, feature_set=dataset.feature_set),
                       split, dataset.fingerprint())
            for n in (names or list(MODEL_REGISTRY))
        ]
        return sorted(outcomes, key=lambda o: o[1].cv_accuracy_mean, reverse=True)

    def train_per_pair(
        self, model_name: str, dataset: GraspDataset, split: DataSplit
    ) -> tuple[PerPairClassifier, PerPairResult]:
        """Fit one `model_name` model per gripper/object pair on the training part of
        `split`, then score the combined model on the whole test part."""
        if not dataset.has_pairs:
            raise DatasetError("Per-pair models need 'gripper' and 'object' columns")
        models, results = {}, {}
        train_keys = split.X_train[PAIR_COLUMNS].apply(tuple, axis=1)
        test_keys = split.X_test[PAIR_COLUMNS].apply(tuple, axis=1)
        for key in sorted(set(train_keys)):
            tr, te = (train_keys == key).to_numpy(), (test_keys == key).to_numpy()
            pair_split = DataSplit(split.X_train[tr], split.X_test[te],
                                   split.y_train[tr], split.y_test[te])
            model = create_model(model_name, seed=self.seed, feature_set=dataset.feature_set)
            try:
                models[key], results["/".join(key)] = self.train(
                    model, pair_split, dataset.fingerprint())
            except DatasetError as exc:
                raise DatasetError(f"{'/'.join(key)}: {exc}") from exc

        combined = PerPairClassifier(models)
        weights = np.array([r.n_train for r in results.values()])
        cv = np.array([r.cv_accuracy_mean for r in results.values()])
        result = PerPairResult(
            model_name=combined.name,
            per_pair=results,
            cv_accuracy_mean=float((cv * weights).sum() / weights.sum()),
            test_accuracy=float(accuracy_score(split.y_test, combined.predict(split.X_test))),
            n_train=len(split.y_train),
            n_test=len(split.y_test),
            seed=self.seed,
            dataset_fingerprint=dataset.fingerprint(),
            feature_set=dataset.feature_set.name,
        )
        return combined, result

