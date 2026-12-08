"""Evaluation metrics for trained grasp classifiers.

This module only computes numbers and returns plain dataclasses. Drawing them
is the View's job (see view/widgets/evaluation_plots.py), which keeps
matplotlib and PyQt out of the Model layer.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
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

from .classifiers import GraspClassifier, GraspPredictor
from .schema import ANGLE_COLUMNS, LABEL_COLUMN, PLANNED_PREFIX, POSITION_COLUMNS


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


def roc(model: GraspPredictor, X_test, y_test) -> RocData:
    fpr, tpr, _ = roc_curve(y_test, model.predict_proba(X_test))
    return RocData(model.name, fpr, tpr, float(auc(fpr, tpr)))


def precision_recall(model: GraspPredictor, X_test, y_test) -> PrecisionRecallData:
    precision, recall, _ = precision_recall_curve(y_test, model.predict_proba(X_test))
    return PrecisionRecallData(
        model.name, recall, precision, float(auc(recall, precision)), float(np.mean(y_test))
    )


def calibration(model: GraspPredictor, X_test, y_test, bins: int = 5) -> CalibrationData:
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


def confusion(model: GraspPredictor, X_test, y_test) -> ConfusionData:
    return ConfusionData(model.name, confusion_matrix(y_test, model.predict(X_test), labels=[0, 1]))


def report_text(model: GraspPredictor, X_test, y_test) -> str:
    return classification_report(y_test, model.predict(X_test), target_names=["fail", "success"],
                                 zero_division=0)


@dataclass
class ClassificationMetrics:
    """Scores for a set of predictions. Use balanced_accuracy (not accuracy) to
    report results on unbalanced data such as freshly sampled test grasps, where
    most grasps fail and always guessing "fail" already scores high accuracy."""

    n: int
    accuracy: float
    balanced_accuracy: float  # mean of the success-recall and failure-recall; chance = 0.5
    precision: float  # of grasps predicted successful, fraction that succeeded
    recall: float  # of grasps that succeeded, fraction predicted successful
    f1: float
    tp: int
    fp: int
    tn: int
    fn: int
    success_rate: float  # fraction of grasps that actually succeeded
    majority_baseline: float  # accuracy of always predicting the more common outcome

    def summary(self) -> str:
        return (f"n={self.n}  accuracy {self.accuracy:.3f} (always-guess baseline "
                f"{self.majority_baseline:.3f})  balanced accuracy {self.balanced_accuracy:.3f} "
                f"(chance 0.500)  precision {self.precision:.3f}  recall {self.recall:.3f}  "
                f"[TP {self.tp} FP {self.fp} TN {self.tn} FN {self.fn}]")


def classification_metrics(y_true, y_pred) -> ClassificationMetrics:
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel())
    def ratio(a, b):
        return a / b if b else 0.0

    recall, specificity, precision = ratio(tp, tp + fn), ratio(tn, tn + fp), ratio(tp, tp + fp)
    rate = float(y_true.mean()) if len(y_true) else 0.0
    return ClassificationMetrics(
        n=len(y_true),
        accuracy=ratio(tp + tn, len(y_true)),
        balanced_accuracy=(recall + specificity) / 2,
        precision=precision,
        recall=recall,
        f1=ratio(2 * precision * recall, precision + recall),
        tp=tp, fp=fp, tn=tn, fn=fn,
        success_rate=rate,
        majority_baseline=max(rate, 1 - rate),
    )


def choose_threshold(y_true, probabilities, candidates=np.arange(0.05, 0.96, 0.05)) -> float:
    """The probability cut-off with the best F1 score on validation data.

    F1 balances precision and recall at the data's real success rate, so on
    data where most grasps fail it moves the cut-off above 0.5. Never choose it
    on the test set: that would make the test score optimistic.
    """
    y_true, probabilities = np.asarray(y_true).astype(int), np.asarray(probabilities)
    scores = [classification_metrics(y_true, probabilities >= t).f1 for t in candidates]
    return float(candidates[int(np.argmax(scores))])


@dataclass
class GraspConfigData:
    """Hand positions and approach directions around the object, for the
    brief's Figure 1-style plot of successful vs failed grasps."""

    positions: np.ndarray  # (n, 3), object frame, metres
    directions: np.ndarray  # (n, 3) unit vectors the fingers point along
    success: np.ndarray  # (n,) 0/1
    title: str
    direction_source: str  # "gripper axis" or "towards object"


def rotation_matrices(roll, pitch, yaw) -> np.ndarray:
    """(n, 3, 3) rotations for PyBullet roll/pitch/yaw (R = Rz(yaw) Ry(pitch) Rx(roll))."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.stack([
        np.stack([cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], -1),
        np.stack([sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], -1),
        np.stack([-sp, cp * sr, cp * cr], -1),
    ], -2)


def grasp_configurations(frame: pd.DataFrame, approach_axes: dict | None = None,
                         title: str = "Sampled grasps") -> GraspConfigData:
    """Positions and approach directions from a grasp table.

    approach_axes maps gripper name -> the axis (in the gripper frame) the
    fingers point along, e.g. {"pr2": (1, 0, 0), "wsg50": (0, 0, 1)}; the
    simulation's gripper classes know these. Without it (or without a gripper
    column) the direction is drawn from the hand towards the object centre,
    which is what a sphere sampler aims at. Uses the planned pose if present.
    """
    prefix = PLANNED_PREFIX if PLANNED_PREFIX + "x" in frame.columns else ""
    pos_cols = [prefix + c for c in POSITION_COLUMNS]
    ang_cols = [prefix + c for c in ANGLE_COLUMNS]
    pos = frame[pos_cols].to_numpy(dtype=float)
    if approach_axes and "gripper" in frame.columns and set(ang_cols) <= set(frame.columns):
        missing = set(frame["gripper"]) - set(approach_axes)
        if missing:
            raise ValueError(f"No approach axis given for grippers {sorted(missing)}")
        axes = np.array([approach_axes[g] for g in frame["gripper"]], dtype=float)
        rot = rotation_matrices(*(frame[c].to_numpy(dtype=float) for c in ang_cols))
        directions, source = np.einsum("nij,nj->ni", rot, axes), "gripper axis"
    else:
        directions, source = -pos, "towards object"
    norms = np.linalg.norm(directions, axis=1, keepdims=True)
    directions = np.divide(directions, norms, out=np.zeros_like(directions), where=norms > 0)
    return GraspConfigData(pos, directions, frame[LABEL_COLUMN].to_numpy(dtype=int),
                           title, source)
