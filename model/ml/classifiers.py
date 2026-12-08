"""Grasp classifiers.

GraspClassifier wraps one scikit-learn model; each subclass only picks the
estimator and the hyperparameters to search. PerPairClassifier holds one model
per (gripper, object) and sends each grasp to the right one. Both implement
GraspPredictor, which is all the rest of the code relies on.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from .schema import CONTACT_PREFIX, PAIR_COLUMNS, POSE_6D, FeatureSet


def sin_cos(angles) -> np.ndarray:
    """Replace each angle with (sin, cos) so that -pi and +pi look identical."""
    a = np.asarray(angles, dtype=float)
    return np.hstack([np.sin(a), np.cos(a)])


def build_preprocessor(feature_set: FeatureSet) -> ColumnTransformer:
    """Turns a feature table into model inputs; columns not in the set are dropped."""
    parts = [("position", StandardScaler(), list(feature_set.positions))]
    if feature_set.angles:
        parts.append(("angles", make_pipeline(FunctionTransformer(sin_cos), StandardScaler()),
                      list(feature_set.angles)))
    if feature_set.numeric:
        parts.append(("numeric", StandardScaler(), list(feature_set.numeric)))
    if feature_set.categorical:
        parts.append(("categorical", OneHotEncoder(handle_unknown="ignore"),
                      list(feature_set.categorical)))
    if feature_set.include_contacts:
        parts.append(("contacts", StandardScaler(),
                      make_column_selector(pattern=f"^(?:{CONTACT_PREFIX}|fingers_in_contact$)")))
    return ColumnTransformer(parts, remainder="drop")


class GraspPredictor(ABC):
    """Anything that can predict grasp success from a feature table."""

    name: str = "predictor"

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """0/1 prediction per grasp."""

    @abstractmethod
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Probability of success (class 1) per grasp."""


class GraspClassifier(GraspPredictor):
    """One scikit-learn model with its preprocessing."""

    name: str = "base"

    def __init__(self, seed: int = 0, feature_set: FeatureSet = POSE_6D):
        self.seed = seed
        self.feature_set = feature_set
        self.pipeline = self.build_pipeline()

    @abstractmethod
    def make_estimator(self) -> BaseEstimator:
        """Return the unfitted scikit-learn estimator."""

    @abstractmethod
    def param_grid(self) -> dict[str, list]:
        """Hyperparameters to search, keyed as 'clf__<param>'."""

    def build_pipeline(self) -> Pipeline:
        return Pipeline([("prep", build_preprocessor(self.feature_set)),
                         ("clf", self.make_estimator())])

    def fit(self, X, y) -> "GraspClassifier":
        self.pipeline.fit(X, y)
        return self

    def predict(self, X) -> np.ndarray:
        return self.pipeline.predict(X)

    def predict_proba(self, X) -> np.ndarray:
        return self.pipeline.predict_proba(X)[:, 1]

    def __repr__(self) -> str:
        return f"{type(self).__name__}(seed={self.seed}, features={self.feature_set.name})"


class PerPairClassifier(GraspPredictor):
    """A separate fitted GraspClassifier for each (gripper, object) pair."""

    def __init__(self, models: dict[tuple[str, str], GraspPredictor]):
        if not models:
            raise ValueError("PerPairClassifier needs at least one pair")
        self.models = models
        self.name = "per_pair:" + next(iter(models.values())).name

    def _route(self, X: pd.DataFrame, method: str) -> np.ndarray:
        missing = [c for c in PAIR_COLUMNS if c not in X.columns]
        if missing:
            raise ValueError(f"Per-pair prediction needs columns {missing}")
        out = np.empty(len(X), dtype=float)
        keys = list(zip(X["gripper"], X["object"]))
        for key in set(keys):
            if key not in self.models:
                raise ValueError(f"No model trained for gripper/object {key}")
            rows = np.array([k == key for k in keys])
            out[rows] = getattr(self.models[key], method)(X[rows])
        return out

    def predict(self, X) -> np.ndarray:
        return self._route(X, "predict").astype(int)

    def predict_proba(self, X) -> np.ndarray:
        return self._route(X, "predict_proba")

    def __repr__(self) -> str:
        return f"PerPairClassifier({sorted(self.models)})"


class ThresholdedPredictor(GraspPredictor):
    """A fitted model that says "success" only when its probability reaches
    `threshold` instead of 0.5. A higher threshold means fewer predicted
    successes, but more of them are right."""

    def __init__(self, model: GraspPredictor, threshold: float):
        if not 0 < threshold < 1:
            raise ValueError("threshold must be between 0 and 1")
        self.model = model
        self.threshold = threshold
        self.name = model.name

    def predict(self, X) -> np.ndarray:
        return (self.model.predict_proba(X) >= self.threshold).astype(int)

    def predict_proba(self, X) -> np.ndarray:
        return self.model.predict_proba(X)


class LogisticRegressionGrasp(GraspClassifier):
    name = "logistic_regression"

    def make_estimator(self):
        return LogisticRegression(max_iter=2000, random_state=self.seed)

    def param_grid(self):
        return {"clf__C": [0.01, 0.1, 1, 10, 100]}


class SVMGrasp(GraspClassifier):
    name = "svm_rbf"

    def make_estimator(self):
        return SVC(kernel="rbf", probability=True, random_state=self.seed)

    def param_grid(self):
        return {"clf__C": [0.1, 1, 10, 100], "clf__gamma": ["scale", 0.01, 0.1, 1]}


class RandomForestGrasp(GraspClassifier):
    name = "random_forest"

    def make_estimator(self):
        return RandomForestClassifier(random_state=self.seed)

    def param_grid(self):
        return {"clf__n_estimators": [100, 300], "clf__max_depth": [None, 3, 6, 10]}


class KNNGrasp(GraspClassifier):
    name = "knn"

    def make_estimator(self):
        return KNeighborsClassifier()

    def param_grid(self):
        return {"clf__n_neighbors": [3, 5, 9, 15], "clf__weights": ["uniform", "distance"]}


class MLPGrasp(GraspClassifier):
    name = "mlp"

    def make_estimator(self):
        return MLPClassifier(max_iter=3000, random_state=self.seed)

    def param_grid(self):
        return {
            "clf__hidden_layer_sizes": [(16,), (32, 16)],
            "clf__alpha": [1e-4, 1e-3, 1e-2],
        }


# The GUI lists and creates models by these names.
MODEL_REGISTRY: dict[str, type[GraspClassifier]] = {
    cls.name: cls
    for cls in (LogisticRegressionGrasp, SVMGrasp, RandomForestGrasp, KNNGrasp, MLPGrasp)
}


def create_model(name: str, **kwargs) -> GraspClassifier:
    try:
        return MODEL_REGISTRY[name](**kwargs)
    except KeyError:
        raise ValueError(f"Unknown model '{name}'. Choose from {list(MODEL_REGISTRY)}") from None
