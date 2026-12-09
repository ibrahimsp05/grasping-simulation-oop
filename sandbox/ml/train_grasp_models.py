"""Train and compare grasp classifiers, then save evaluation plots.

Run from the repository root:
    python3 sandbox/ml/train_grasp_models.py --csv data.csv
    python3 sandbox/ml/train_grasp_models.py --csv data.csv --features pose_6d+pair
    python3 sandbox/ml/train_grasp_models.py --csv data.csv --per-pair
    python3 sandbox/ml/train_grasp_models.py --csv data.csv --compare-features
    python3 sandbox/ml/train_grasp_models.py --csv data.csv --generalisation
    python3 sandbox/ml/train_grasp_models.py --synthetic   # fake data, pipeline test only

Stand-in for the GUI's Train page until the controller and view are ready.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root

from model.ml import FEATURE_SETS, DatasetError, FileModelStore, GraspDataset, ModelTrainer  # noqa: E402
from model.ml import evaluation  # noqa: E402
from model.ml.experiment_tracking import TrainingRun  # noqa: E402
from model.ml.experiments import compare_feature_sets, generalisation_test  # noqa: E402
from model.ml.synthetic import make_synthetic_grasps  # noqa: E402
from view.widgets import evaluation_plots as plots  # noqa: E402


def load_frame(args, parser) -> pd.DataFrame:
    if args.synthetic:
        print("WARNING: synthetic data. Do not report these numbers.")
        return make_synthetic_grasps(n=560, seed=args.seed, pairs=True)
    try:
        return pd.read_csv(args.csv)
    except (OSError, pd.errors.ParserError) as exc:
        parser.error(f"Could not read '{args.csv}': {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--csv", help="grasp dataset with x,y,z,roll,pitch,yaw,success columns")
    source.add_argument("--synthetic", action="store_true", help="use fake data")
    parser.add_argument("--features", choices=FEATURE_SETS, default="pose_6d")
    parser.add_argument("--pose", choices=["auto", "planned", "measured"], default="auto",
                        help="pose columns to train on (auto: planned_* when present)")
    parser.add_argument("--per-pair", action="store_true",
                        help="also train one model per gripper/object pair")
    parser.add_argument("--compare-features", action="store_true",
                        help="only print a table comparing every feature set")
    parser.add_argument("--generalisation", action="store_true",
                        help="only print the leave-one-object/gripper-out table")
    parser.add_argument("--out", default="storage/ml_output",
                        help="folder for plots and models (storage/ is git-ignored)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cv-repeats", type=int, default=1,
                        help="repeat 5-fold cross-validation this many times (e.g. 10)")
    parser.add_argument("--owner", default="cli-user",
                        help="user the saved model belongs to (the GUI passes the logged-in user)")
    args = parser.parse_args()
    frame = load_frame(args, parser)

    if args.compare_features:
        poses = ("planned", "measured") if "planned_x" in frame else ("auto",)
        table = compare_feature_sets(frame, seed=args.seed, cv_repeats=args.cv_repeats,
                                     poses=poses)
        with pd.option_context("display.width", 160, "display.max_columns", 20,
                               "display.float_format", "{:.3f}".format):
            print(table.to_string(index=False))
        return

    if args.generalisation:
        try:
            table = pd.concat([generalisation_test(frame, column, seed=args.seed,
                                                   cv_repeats=args.cv_repeats)
                               for column in ("object", "gripper")])
        except DatasetError as exc:
            parser.error(str(exc))
        with pd.option_context("display.width", 200, "display.max_columns", 20,
                               "display.float_format", "{:.3f}".format):
            print(table.to_string(index=False))
        return

    trainer = ModelTrainer(cv_folds=5, seed=args.seed, cv_repeats=args.cv_repeats)
    try:
        raw = GraspDataset(frame, FEATURE_SETS[args.features], pose=args.pose)
        data = raw.balanced(seed=args.seed)
        print(f"Loaded {len(raw)} grasps {raw.class_counts()} -> balanced to {len(data)} "
              f"{data.class_counts()}, features {data.feature_columns} "
              f"[{data.feature_set.name}], "
              f"fingerprint {data.fingerprint()}")
        split = data.split(test_size=0.2, seed=args.seed)
        outcomes = trainer.compare(data, split)
        per_pair = [trainer.train_per_pair(m, data, split)
                    for m in [r.model_name for _, r in outcomes]] if args.per_pair else []
    except (DatasetError, ValueError) as exc:
        parser.error(str(exc))

    print(f"\n{'model':32} {'CV acc':>14} {'test acc':>9}")
    for _, r in outcomes:
        print(f"{r.model_name:32} {r.cv_accuracy_mean:6.3f} ± {r.cv_accuracy_std:5.3f} "
              f"{r.test_accuracy:9.3f}  {r.best_params}")
    for _, r in per_pair:
        print(f"{r.model_name:32} {r.cv_accuracy_mean:6.3f}         {r.test_accuracy:9.3f}  "
              + ", ".join(f"{k}: {v.cv_accuracy_mean:.2f}" for k, v in r.per_pair.items()))

    Xt, yt = split.X_test, split.y_test
    best_model, best_result = outcomes[0]
    models = [m for m, _ in outcomes]
    if per_pair:
        top_pp = max(per_pair, key=lambda o: o[1].cv_accuracy_mean)
        models.append(top_pp[0])
        if top_pp[1].cv_accuracy_mean > best_result.cv_accuracy_mean:
            best_model, best_result = top_pp
    figures = {
        "roc_pr.png": plots.roc_pr_figure(
            [evaluation.roc(m, Xt, yt) for m in models],
            [evaluation.precision_recall(m, Xt, yt) for m in models]),
        "calibration.png": plots.calibration_figure(
            [evaluation.calibration(m, Xt, yt) for m in models]),
        "grasp_configurations.png": plots.grasp_configuration_figure(
            evaluation.grasp_configurations(frame, title="Grasp dataset: success vs failure")),
        "confusion_best.png": plots.confusion_figure(evaluation.confusion(best_model, Xt, yt)),
        "learning_curve_shared_best.png": plots.learning_curve_figure(
            evaluation.learning(outcomes[0][0], split.X_train, split.y_train, seed=args.seed)),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, fig in figures.items():
        fig.savefig(out / name, dpi=120)

    print(f"\nBest: {best_result.model_name}\n")
    print(evaluation.report_text(best_model, Xt, yt))
    print("Held-out test: " + evaluation.classification_metrics(
        yt, best_model.predict(Xt)).summary())
    # Keep the settings with the model so it can be reproduced later.
    run = TrainingRun(best_result.model_name.removeprefix("per_pair:"), args.features,
                      args.pose, per_pair=best_result.model_name.startswith("per_pair:"),
                      seed=args.seed, cv_repeats=args.cv_repeats)
    best_result.run = asdict(run)
    record = FileModelStore(out / "models").save(best_model, best_result, owner=args.owner)
    print(f"Saved model {record.record_id} for user '{record.owner}' in {out / 'models'}")
    print(f"Saved plots to {out.resolve()}")


if __name__ == "__main__":
    main()
