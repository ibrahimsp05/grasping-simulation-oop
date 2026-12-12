"""Analytic vs learned vs hybrid grasp scoring comparison (Model layer, no PyQt)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from model.ml.dataset import DatasetError, GraspDataset
from model.ml.evaluation import classification_metrics
from model.ml.grasp_quality import score_from_columns

REQUIRED_CONTACT_COLUMNS = tuple(
    f"f{i}_{field}"
    for i in range(3)
    for field in ("px", "py", "pz", "nx", "ny", "nz", "mu")
)


def compare_scorers(
    frame: pd.DataFrame,
    model,
    feature_set,
    pose: str = "auto",
    seed: int = 0,
    test_size: float = 0.2,
    hybrid_weight: float = 0.5,
) -> pd.DataFrame:
    """Compare analytic (antipodal / Ferrari-Canny), learned, and hybrid scoring on held-out grasps."""
    missing = [c for c in REQUIRED_CONTACT_COLUMNS if c not in frame.columns]
    if missing:
        raise DatasetError(
            "Dataset does not contain per-finger contact columns (f0_px..f2_mu) needed for physics scoring."
        )

    data = GraspDataset(frame, feature_set, pose).balanced(seed=seed)
    split = data.split(test_size=test_size, seed=seed)

    # Match held-out test rows back to the raw frame to retrieve f0_..f2_ contact columns
    match_cols = [c for c in split.X_test.columns if c in frame.columns]
    extra_cols = [c for c in REQUIRED_CONTACT_COLUMNS if c not in match_cols]
    contact_lookup = frame.drop_duplicates(subset=match_cols)[match_cols + extra_cols]
    test_rows = split.X_test.reset_index(drop=True).merge(contact_lookup, on=match_cols, how="left")

    y_true = np.asarray(split.y_test).astype(int)
    p_learned = np.asarray(model.predict_proba(split.X_test), dtype=float)
    pred_learned = (p_learned >= 0.5).astype(int)

    analytic_scores = []
    for _, row in test_rows.iterrows():
        gripper = str(row.get("gripper", "")).lower()
        two_finger = "sdh" not in gripper and "three" not in gripper
        analytic_scores.append(score_from_columns(row, two_finger=two_finger))
    analytic_arr = np.asarray(analytic_scores, dtype=float)
    pred_analytic = (analytic_arr > 0.0).astype(int)

    # Map analytic score to (0, 1) via sigmoid centered at 0 for hybrid probability blending
    p_analytic = 1.0 / (1.0 + np.exp(-np.clip(analytic_arr * 5.0, -20.0, 20.0)))
    p_hybrid = hybrid_weight * p_learned + (1.0 - hybrid_weight) * p_analytic
    pred_hybrid = (p_hybrid >= 0.5).astype(int)

    rows = []
    for name, y_pred in (
        ("Analytic (Antipodal / Ferrari-Canny)", pred_analytic),
        (f"Learned ({model.name})", pred_learned),
        ("Hybrid (Learned + Analytic)", pred_hybrid),
    ):
        m = classification_metrics(y_true, y_pred)
        rows.append({
            "scorer": name,
            "n": m.n,
            "accuracy": m.accuracy,
            "balanced_accuracy": m.balanced_accuracy,
            "precision": m.precision,
            "recall": m.recall,
            "f1": m.f1,
        })
    return pd.DataFrame(rows)
