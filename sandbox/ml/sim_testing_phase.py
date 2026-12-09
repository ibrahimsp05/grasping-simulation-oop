"""Testing phase in the simulator: shared vs per-pair model.

Trains one shared model and one model per gripper/object pair on several
independently generated 560-grasp datasets (planned pose), then runs NEW grasps
through the simulation's own SimulationService.evaluate_predictor and scores both
models on the same executed grasps.

Run from the repository root (the report's numbers; about 10 minutes):
    python3 sandbox/ml/sim_testing_phase.py --data-csv data/grasps_all_pairs_140.csv \
        --extra-seeds 2000 3000 --test-seed 5000 --n-test 100 --out storage/sim_testing_phase
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root

from model.ml import GraspDataset, ModelTrainer  # noqa: E402
from model.ml.evaluation import classification_metrics  # noqa: E402
from model.simulation import SimulationService  # noqa: E402

MODELS = ["logistic_regression", "svm_rbf", "random_forest", "knn", "mlp"]


def fit_models(frame, cv_repeats):
    data = GraspDataset(frame).balanced(seed=0)
    split = data.split(test_size=0.2, seed=0)
    trainer = ModelTrainer(cv_folds=5, seed=0, cv_repeats=cv_repeats)
    shared, s_res = trainer.compare(data, split)[0]
    shared.fit(data.X, data.y)  # final model on all training data
    pp, pp_res = max((trainer.train_per_pair(n, data, split) for n in MODELS),
                     key=lambda o: o[1].cv_accuracy_mean)
    for (g, o), m in pp.models.items():
        rows = (data.X.gripper == g) & (data.X.object == o)
        m.fit(data.X[rows], data.y[rows])
    return data, {"shared": (shared, s_res), "per_pair": (pp, pp_res)}


def bootstrap_diff(y, pred_a, pred_b, reps=2000, seed=0):
    """95% interval of balanced accuracy(b) - balanced accuracy(a), resampling grasps."""
    rng, n, diffs = np.random.default_rng(seed), len(y), []
    for _ in range(reps):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max():
            continue
        diffs.append(classification_metrics(y[i], pred_b[i]).balanced_accuracy
                     - classification_metrics(y[i], pred_a[i]).balanced_accuracy)
    return np.percentile(diffs, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-csv", required=True, help="bundled training CSV (seed 0)")
    ap.add_argument("--extra-seeds", type=int, nargs="*", default=[2000, 3000])
    ap.add_argument("--test-seed", type=int, default=5000)
    ap.add_argument("--n-test", type=int, default=100, help="test grasps per pair")
    ap.add_argument("--cv-repeats", type=int, default=3)
    ap.add_argument("--out", default="storage/sim_testing_phase")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    service = SimulationService()

    train_sets = {0: pd.read_csv(args.data_csv)}
    for s in args.extra_seeds:
        print(f"generating 560 training grasps, seed {s} ...", flush=True)
        frame = service.run_all_pairs(140, seed=s).frame
        frame.to_csv(out / f"train_seed{s}.csv", index=False)
        train_sets[s] = frame
    all_train_seeds = set().union(*(set(f.seed.dropna().astype(int)) for f in train_sets.values()))
    pairs = sorted(train_sets[0].groupby(["gripper", "object"]).groups)

    fitted0 = fit_models(train_sets[0], args.cv_repeats)
    models0 = fitted0[1]
    tests = []
    for g, o in pairs:
        pp = models0["per_pair"][0]
        predict = lambda X, g=g, o=o: pp.predict(X.assign(gripper=g, object=o))  # noqa: E731
        tests.append(service.evaluate_predictor(predict, g, o, n=args.n_test, seed=args.test_seed,
                                                training_seeds=all_train_seeds))
    test = pd.concat(tests, ignore_index=True)
    test.to_csv(out / "test_grasps.csv", index=False)
    y = test.actual.to_numpy()
    X = test[[c for c in test if c.startswith("planned_")] + ["gripper", "object"]]
    print(f"test set: {len(test)} new grasps, seed {args.test_seed}, {y.mean():.3f} succeeded; "
          f"per pair: {test.groupby(['gripper', 'object']).actual.mean().round(2).to_dict()}",
          flush=True)

    results = []
    for seed, frame in train_sets.items():
        data, models = fitted0 if seed == 0 else fit_models(frame, args.cv_repeats)
        pose_cols = [c for c in X if c.startswith("planned_")][:6]
        overlap = min(np.min(np.linalg.norm(data.frame[pose_cols].to_numpy() - r, axis=1))
                      for r in X[pose_cols].to_numpy())
        preds = {}
        for kind, (model, res) in models.items():
            preds[kind] = np.asarray(model.predict(X))
            m = classification_metrics(y, preds[kind])
            results.append(dict(train_seed=seed, model=kind, chosen=res.model_name,
                                cv_accuracy=res.cv_accuracy_mean, **vars(m)))
            print(f"train seed {seed:5d} {kind:9} ({res.model_name}): CV {res.cv_accuracy_mean:.3f}"
                  f" | sim test {m.summary()}", flush=True)
            if seed == 0:
                per = {f"{g}/{o}": round(classification_metrics(
                    y[(X.gripper == g) & (X.object == o)],
                    preds[kind][(X.gripper == g) & (X.object == o)]).balanced_accuracy, 3)
                    for g, o in pairs}
                print(f"      per pair balanced accuracy: {per}", flush=True)
        lo, hi = bootstrap_diff(y, preds["shared"], preds["per_pair"])
        print(f"   per-pair minus shared, balanced accuracy, 95% interval: [{lo:+.3f}, {hi:+.3f}]"
              f"   (closest test grasp to training: {overlap:.4f})", flush=True)

    table = pd.DataFrame(results)
    table.to_csv(out / "results.csv", index=False)
    print("\nmean ± std over training sets:")
    summary = table.groupby("model")[["cv_accuracy", "accuracy", "balanced_accuracy",
                                      "precision", "recall"]].agg(["mean", "std"])
    with pd.option_context("display.width", 160, "display.float_format", "{:.3f}".format):
        print(summary)


if __name__ == "__main__":
    main()
