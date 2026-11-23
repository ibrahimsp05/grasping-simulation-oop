"""Hyperparameter search, model comparison and saving/loading trained models."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import joblib
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from .dataset import DatasetError, DataSplit, GraspDataset
from .classifiers import MODEL_REGISTRY, GraspClassifier, create_model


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
    trained_at: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S"))


class ModelTrainer:
    """Trains GraspClassifiers with cross-validated grid search."""

    def __init__(self, cv_folds: int = 5, seed: int = 0):
        self.cv_folds = cv_folds
        self.seed = seed

    def train(
        self, model: GraspClassifier, split: DataSplit, fingerprint: str = ""
    ) -> tuple[GraspClassifier, TrainingResult]:
        smallest = int(split.y_train.value_counts().min())
        if smallest < self.cv_folds:
            raise DatasetError(
                f"Not enough data: the smaller class has {smallest} training grasps, "
                f"but {self.cv_folds}-fold cross-validation needs at least {self.cv_folds}."
            )
        cv = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.seed)
        search = GridSearchCV(model.pipeline, model.param_grid(), cv=cv, scoring="accuracy")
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
        )
        return model, result

    def compare(
        self, dataset: GraspDataset, split: DataSplit, names: list[str] | None = None
    ) -> list[tuple[GraspClassifier, TrainingResult]]:
        """Train every model (or the named ones), best cross-validation score first."""
        outcomes = [
            self.train(create_model(n, seed=self.seed), split, dataset.fingerprint())
            for n in (names or list(MODEL_REGISTRY))
        ]
        return sorted(outcomes, key=lambda o: o[1].cv_accuracy_mean, reverse=True)


def save_model(model: GraspClassifier, result: TrainingResult, folder: str | Path) -> Path:
    """Save the fitted model plus a JSON record of how it was trained."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{result.model_name}_{result.trained_at.replace(' ', '_').replace(':', '-')}"
    joblib.dump(model, folder / f"{stem}.joblib")
    (folder / f"{stem}.json").write_text(json.dumps(asdict(result), indent=2, default=str))
    return folder / f"{stem}.joblib"


def load_model(path: str | Path) -> GraspClassifier:
    return joblib.load(path)
