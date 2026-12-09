"""Bonus 2: physics-based grasp scores vs the learned classifier.

Runs the 400 test grasps of the testing phase (seed 5000) in the Moodle
simulation and scores each from the contact columns the simulation writes
after the fingers close:
  Robotiq (2 fingers): antipodal margin between the two fingers' contacts
  SDH (3 fingers):     Ferrari-Canny epsilon quality
Then compares the analytic score, the classifier's probability and a hybrid
(logistic regression on both, 5-fold cross-validation, balanced class weights)
against the real outcome.

Run from the repository root (the report's numbers; a few minutes):
    python3 sandbox/ml/grasp_quality_vs_classifier.py --train-csv data/grasps_all_pairs_140.csv
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root

from model.ml import GraspDataset, ModelTrainer  # noqa: E402
from model.ml.evaluation import classification_metrics  # noqa: E402
from model.ml.grasp_quality import score_from_columns  # noqa: E402
from model.simulation import SimulationService  # noqa: E402

TWO_FINGER = {"robotiq"}


def run_grasps(service, gripper, obj, n, seed):
    candidates = service.sample_candidates(gripper, obj, n, seed)
    rows = pd.DataFrame([r.to_row() for r in service.execute_candidates(gripper, obj, candidates)])
    rows["score"] = [score_from_columns(r, gripper in TWO_FINGER) for _, r in rows.iterrows()]
    return rows


def per_pair_model(frame):
    data = GraspDataset(frame).balanced(seed=0)
    split = data.split(test_size=0.2, seed=0)
    trainer = ModelTrainer(cv_folds=5, seed=0, cv_repeats=3)
    model, _ = max((trainer.train_per_pair(n, data, split) for n in
                    ["logistic_regression", "svm_rbf", "random_forest", "knn", "mlp"]),
                   key=lambda o: o[1].cv_accuracy_mean)
    for (g, o), m in model.models.items():
        rows = (data.X.gripper == g) & (data.X.object == o)
        m.fit(data.X[rows], data.y[rows])
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-csv", required=True)
    ap.add_argument("--seed", type=int, default=5000)
    ap.add_argument("--n", type=int, default=100, help="grasps per gripper/object pair")
    ap.add_argument("--out", default="storage/grasp_quality")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(args.train_csv)
    service = SimulationService()
    test = pd.concat([run_grasps(service, g, o, args.n, args.seed)
                      for g, o in sorted(train.groupby(["gripper", "object"]).groups)],
                     ignore_index=True)
    test["learned"] = per_pair_model(train).predict_proba(test)
    test.to_csv(out / "grasp_quality_scores.csv", index=False)

    rows = []
    for gripper, part in test.groupby("gripper"):
        y = part.success.to_numpy()
        cv = StratifiedKFold(5, shuffle=True, random_state=0)
        hybrid = cross_val_predict(LogisticRegression(class_weight="balanced"),
                                   part[["learned", "score"]], y, cv=cv,
                                   method="predict_proba")[:, 1]
        method = "antipodal margin" if gripper in TWO_FINGER else "Ferrari-Canny"
        # analytic scores say "holds" above 0; probabilities above 0.5
        for name, score, cut in ((method, part.score, 0.0), ("classifier", part.learned, 0.5),
                                 ("hybrid", hybrid, 0.5)):
            m = classification_metrics(y, score > cut)
            rows.append({"gripper": gripper, "scorer": name, "n": len(y),
                         "success_rate": y.mean(), "roc_auc": roc_auc_score(y, score),
                         "balanced_accuracy": m.balanced_accuracy,
                         "precision": m.precision, "recall": m.recall})
    table = pd.DataFrame(rows)
    table.to_csv(out / "grasp_quality_comparison.csv", index=False)
    with pd.option_context("display.width", 160, "display.float_format", "{:.3f}".format):
        print(table.to_string(index=False))
        print("\nscore > 0 (analytic says the grasp holds) vs real success rate:")
        print(test.assign(holds=test.score > 0).groupby(["gripper", "holds"])
              .success.agg(["count", "mean"]))


if __name__ == "__main__":
    main()
