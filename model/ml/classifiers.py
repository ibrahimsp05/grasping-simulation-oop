"""Grasp classifiers.

GraspClassifier is an abstract base class. Each subclass only says which
scikit-learn estimator to use and which hyperparameters to search, so adding
a new model is one small class (inheritance + polymorphism, no repeated code).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

from .schema import ANGLE_COLUMNS, POSITION_COLUMNS


def encode_angles(X: pd.DataFrame) -> np.ndarray:
    """Replace each angle with (sin, cos) so that -pi and +pi look identical."""
    X = pd.DataFrame(X)
    parts = [X[POSITION_COLUMNS].to_numpy()]
    for col in ANGLE_COLUMNS:
        a = X[col].to_numpy()
        parts += [np.sin(a)[:, None], np.cos(a)[:, None]]
    return np.hstack(parts)


class GraspClassifier(ABC):
    """Common interface for every grasp success classifier."""

    name: str = "base"

    def __init__(self, seed: int = 0, encode_angles: bool = True):
        self.seed = seed
        self.encode_angles = encode_angles
        self.pipeline = self.build_pipeline()

    @abstractmethod
    def make_estimator(self) -> BaseEstimator:
        """Return the unfitted scikit-learn estimator."""

    @abstractmethod
    def param_grid(self) -> dict[str, list]:
        """Hyperparameters to search, keyed as 'clf__<param>'."""

    def build_pipeline(self) -> Pipeline:
        steps = []
        if self.encode_angles:
            steps.append(("angles", FunctionTransformer(encode_angles)))
        steps += [("scale", StandardScaler()), ("clf", self.make_estimator())]
        return Pipeline(steps)

    def fit(self, X, y) -> "GraspClassifier":
        self.pipeline.fit(X, y)
        return self

    def predict(self, X) -> np.ndarray:
        return self.pipeline.predict(X)

    def predict_proba(self, X) -> np.ndarray:
        """Probability of success (class 1) for each grasp."""
        return self.pipeline.predict_proba(X)[:, 1]

    def __repr__(self) -> str:
        return f"{type(self).__name__}(seed={self.seed})"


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


# Registry: the GUI/controller can list and create models by name.
MODEL_REGISTRY: dict[str, type[GraspClassifier]] = {
    cls.name: cls
    for cls in (LogisticRegressionGrasp, SVMGrasp, RandomForestGrasp, KNNGrasp, MLPGrasp)
}


def create_model(name: str, **kwargs) -> GraspClassifier:
    try:
        return MODEL_REGISTRY[name](**kwargs)
    except KeyError:
        raise ValueError(f"Unknown model '{name}'. Choose from {list(MODEL_REGISTRY)}") from None
