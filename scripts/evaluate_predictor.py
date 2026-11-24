"""End-to-end check of the brief's testing phase: train a classifier on a CSV
made by collect_dataset.py, then sample NEW grasps, predict, execute them in
PyBullet and report accuracy for every gripper/object pair in the CSV.

The test grasps come from a different seed than the training data. The CSV
records the seed of every row (`seed` column), so by default the script picks
a seed that none of them used; an explicit --seed that matches a training seed
prints a SeedReuseWarning.

The classifier is trained on the planned candidate pose (`planned_x ...
planned_yaw`), because that is what the test phase can give it before a grasp
is executed; the measured post-close pose (`x ... yaw`) is not used.

    python scripts/evaluate_predictor.py data/grasps_all_pairs_140.csv
    python scripts/evaluate_predictor.py data/grasps_all_pairs_140.csv --n 20 --seed 777
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.simulation import (LABEL_COLUMN, PLANNED_POSE_FEATURES_6D, GraspDataset,  # noqa: E402
                              SeedReuseWarning, SimulationError, SimulationService)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", type=Path, help="training data from collect_dataset.py")
    ap.add_argument("--n", type=int, default=10, help="test grasps per gripper/object pair")
    ap.add_argument("--seed", type=int, default=None,
                    help="test-phase seed (default: one not used by the training data)")
    ap.add_argument("--out", type=Path, default=Path("storage") / "evaluation.csv")
    args = ap.parse_args(argv)

    dataset = GraspDataset.from_csv(args.csv)
    service = SimulationService()
    training_seeds = dataset.seeds
    if not training_seeds:
        print("warning: the CSV has no seed column, so seed reuse cannot be checked",
              file=sys.stderr)
    seed = args.seed if args.seed is not None else service.evaluation_seed_for(training_seeds)
    print(f"training seeds {sorted(training_seeds)}  ->  evaluation seed {seed}")

    frame = dataset.frame
    missing = [c for c in PLANNED_POSE_FEATURES_6D if c not in frame.columns]
    if missing:
        print(f"error: the CSV has no planned pose columns {missing}; regenerate it with "
              f"collect_dataset.py", file=sys.stderr)
        return 1
    results = []
    try:
        for (gripper, obj), rows in frame.groupby(["gripper", "object"]):
            clf = RandomForestClassifier(n_estimators=200, random_state=0)
            # train on the planned pose: the only pose known before a new grasp runs
            clf.fit(rows[PLANNED_POSE_FEATURES_6D], rows[LABEL_COLUMN])
            with warnings.catch_warnings():
                warnings.simplefilter("always", SeedReuseWarning)
                out = service.evaluate_predictor(clf.predict, gripper, obj, n=args.n, seed=seed,
                                                 training_seeds=training_seeds)
            print(f"{gripper:8s} {obj:9s} accuracy {out['correct'].mean():.2f}"
                  f"  ({int(out['correct'].sum())}/{len(out)})")
            results.append(out)
    except SimulationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    combined = pd.concat(results, ignore_index=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(args.out, index=False)
    print(f"overall accuracy {combined['correct'].mean():.2f}  ->  {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
