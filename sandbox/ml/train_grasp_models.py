"""Train and compare grasp classifiers, then save evaluation plots.

Run from the repository root:
    python3 sandbox/ml/train_grasp_models.py --csv sandbox/pybullet/sandbox_grasps.csv
    python3 sandbox/ml/train_grasp_models.py --synthetic   # fake data, pipeline test only

Stand-in for the GUI's Train page until the controller and view are ready.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root

from model.ml import DatasetError, GraspDataset, ModelTrainer, save_model  # noqa: E402
from model.ml import evaluation  # noqa: E402
from model.ml.synthetic import make_synthetic_grasps  # noqa: E402
from view.widgets import evaluation_plots as plots  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--csv", help="grasp dataset with x,y,z,roll,pitch,yaw,success columns")
    source.add_argument("--synthetic", action="store_true", help="use fake data")
    parser.add_argument("--out", default="storage/ml_output",
                        help="folder for plots and models (storage/ is git-ignored)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    try:
        raw = GraspDataset(make_synthetic_grasps(seed=args.seed)) if args.synthetic \
            else GraspDataset.from_csv(args.csv)
        data = raw.balanced(seed=args.seed)
        print(f"Loaded {len(raw)} grasps {raw.class_counts()} -> balanced to {len(data)} "
              f"{data.class_counts()}, fingerprint {data.fingerprint()}")
        if args.synthetic:
            print("WARNING: synthetic data. Do not report these numbers.")
        split = data.split(test_size=0.2, seed=args.seed)
        outcomes = ModelTrainer(cv_folds=5, seed=args.seed).compare(data, split)
    except (DatasetError, ValueError) as exc:
        parser.error(str(exc))

    print(f"\n{'model':22} {'CV acc':>14} {'test acc':>9}  best params")
    for _, r in outcomes:
        print(f"{r.model_name:22} {r.cv_accuracy_mean:6.3f} ± {r.cv_accuracy_std:5.3f} "
              f"{r.test_accuracy:9.3f}  {r.best_params}")

    Xt, yt = split.X_test, split.y_test
    models = [m for m, _ in outcomes]
    best_model, best_result = outcomes[0]
    figures = {
        "roc_pr.png": plots.roc_pr_figure(
            [evaluation.roc(m, Xt, yt) for m in models],
            [evaluation.precision_recall(m, Xt, yt) for m in models]),
        "calibration.png": plots.calibration_figure(
            [evaluation.calibration(m, Xt, yt) for m in models]),
        "confusion_best.png": plots.confusion_figure(evaluation.confusion(best_model, Xt, yt)),
        "learning_curve_best.png": plots.learning_curve_figure(
            evaluation.learning(best_model, split.X_train, split.y_train, seed=args.seed)),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, fig in figures.items():
        fig.savefig(out / name, dpi=120)

    print(f"\nBest: {best_result.model_name}\n")
    print(evaluation.report_text(best_model, Xt, yt))
    print(f"Saved model to {save_model(best_model, best_result, out / 'models')}")
    print(f"Saved plots to {out.resolve()}")


if __name__ == "__main__":
    main()
