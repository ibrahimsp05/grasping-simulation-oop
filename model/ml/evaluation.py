"""Evaluation metrics for trained grasp classifiers.

This module only computes numbers and returns plain dataclasses. Drawing them
is the View's job (see view/widgets/evaluation_plots.py), which keeps
matplotlib and PyQt out of the Model layer.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    auc,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, learning_curve

from .classifiers import GraspClassifier


@dataclass
class RocData:
    model_name: str
    fpr: np.ndarray
    tpr: np.ndarray
    auc: float


@dataclass
class PrecisionRecallData:
    model_name: str
    recall: np.ndarray
    precision: np.ndarray
    auc: float
    baseline: float  # success rate in the test set = precision of random guessing


@dataclass
class CalibrationData:
    model_name: str
    mean_predicted: np.ndarray
    observed_rate: np.ndarray


@dataclass
class LearningCurveData:
    model_name: str
    train_sizes: np.ndarray
    train_mean: np.ndarray
    train_std: np.ndarray
    val_mean: np.ndarray
    val_std: np.ndarray


@dataclass
class ConfusionData:
    model_name: str
    matrix: np.ndarray  # rows = true (fail, success), cols = predicted
    labels: tuple[str, str] = ("fail", "success")


def roc(model: GraspClassifier, X_test, y_test) -> RocData:
    fpr, tpr, _ = roc_curve(y_test, model.predict_proba(X_test))
    return RocData(model.name, fpr, tpr, float(auc(fpr, tpr)))


def precision_recall(model: GraspClassifier, X_test, y_test) -> PrecisionRecallData:
    precision, recall, _ = precision_recall_curve(y_test, model.predict_proba(X_test))
    return PrecisionRecallData(
        model.name, recall, precision, float(auc(recall, precision)), float(np.mean(y_test))
    )


def calibration(model: GraspClassifier, X_test, y_test, bins: int = 5) -> CalibrationData:
    """Do predicted success probabilities match how often grasps actually succeed?"""
    observed, predicted = calibration_curve(y_test, model.predict_proba(X_test), n_bins=bins)
    return CalibrationData(model.name, predicted, observed)


def learning(model: GraspClassifier, X, y, seed: int = 0, folds: int = 5) -> LearningCurveData:
    """Accuracy against training-set size: would collecting more grasps help?"""
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    sizes, train_scores, val_scores = learning_curve(
        clone(model.pipeline), X, y, cv=cv, train_sizes=np.linspace(0.2, 1.0, 6),
        scoring="accuracy", shuffle=True, random_state=seed,
    )
    return LearningCurveData(
        model.name, sizes,
        train_scores.mean(axis=1), train_scores.std(axis=1),
        val_scores.mean(axis=1), val_scores.std(axis=1),
    )


def confusion(model: GraspClassifier, X_test, y_test) -> ConfusionData:
    return ConfusionData(model.name, confusion_matrix(y_test, model.predict(X_test), labels=[0, 1]))


def report_text(model: GraspClassifier, X_test, y_test) -> str:
    return classification_report(y_test, model.predict(X_test), target_names=["fail", "success"])
