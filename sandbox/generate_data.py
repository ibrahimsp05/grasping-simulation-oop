"""Generate grasp datasets (CSV) for training the classifiers.

For every gripper/object pair this writes two files into storage/datasets/:
    <gripper>_<object>_train.csv   balanced: same number of successes and failures
    <gripper>_<object>_test.csv    natural class mix, from a different random seed

Run from the repo root (every option is optional):
    python -m sandbox.generate_data                          # all 3 grippers x 2 objects
    python -m sandbox.generate_data --gripper pr2 --object box
    python -m sandbox.generate_data --per-class 70 --n-test 20 --seed 5
"""

import argparse
import time
from pathlib import Path

import config
from model.ml import dataset
from model.ml.dataset_generator import DatasetGenerator
from model.simulation.environment import Environment
from model.simulation.grippers import GRIPPERS
from model.simulation.objects import OBJECTS
from model.simulation.samplers import SphereSampler

MIN_ELEVATION_DEG = 11.5  # same sampler setting as sandbox/run_simulation.py


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--gripper",
        choices=[*GRIPPERS, "all"],
        default="all",
        help="which gripper (default: %(default)s)",
    )
    parser.add_argument(
        "--object",
        choices=[*OBJECTS, "all"],
        default="all",
        help="which object (default: %(default)s)",
    )
    parser.add_argument(
        "--per-class",
        type=int,
        default=config.SAMPLES_PER_CLASS,
        help="training samples per class, so the set has twice this many "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--n-test",
        type=int,
        default=config.TEST_GRASPS,
        help="grasps in the test set (default: %(default)s)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1,
        help="seed for the training set; the test set uses seed + 1 (default: %(default)s)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=config.DATASET_DIR,
        help="output folder (default: %(default)s)",
    )
    args = parser.parse_args()
    if args.per_class < 1 or args.n_test < 1:
        parser.error("--per-class and --n-test must be at least 1")
    return args


def make_split(env, gripper, obj, seed, build) -> tuple:
    """Run `build(generator)` with a fresh sampler; return (frame, stats)."""
    sampler = SphereSampler(seed=seed, min_elevation_deg=MIN_ELEVATION_DEG)
    generator = DatasetGenerator(env, gripper, obj, sampler)
    return build(generator), generator.stats


def describe(name: str, frame, stats) -> str:
    return (
        f"  {name}: {len(frame)} rows, {int(frame[dataset.LABEL_COLUMN].sum())} "
        f"successes | {stats.attempts} runs, {stats.invalid} invalid, "
        f"sampler success rate {stats.success_rate:.0%}"
    )


def main(args: argparse.Namespace) -> None:
    grippers = GRIPPERS if args.gripper == "all" else {args.gripper: GRIPPERS[args.gripper]}
    objects = OBJECTS if args.object == "all" else {args.object: OBJECTS[args.object]}

    with Environment(gui=False) as env:
        for g_name, g_class in grippers.items():
            for o_name, o_class in objects.items():
                print(f"{g_name} + {o_name}")
                started = time.time()
                gripper, obj = g_class(), o_class()

                train, train_stats = make_split(
                    env, gripper, obj, args.seed,
                    lambda gen: gen.generate_balanced(
                        args.per_class, shuffle_seed=args.seed
                    ),
                )
                test, test_stats = make_split(
                    env, gripper, obj, args.seed + 1,
                    lambda gen: gen.generate(args.n_test),
                )

                for split, frame, stats in (
                    ("train", train, train_stats),
                    ("test", test, test_stats),
                ):
                    path = dataset.save_csv(
                        frame, dataset.dataset_path(g_name, o_name, split, args.out)
                    )
                    print(describe(split, frame, stats), "->", path.name)
                print(f"  done in {time.time() - started:.0f} s")


if __name__ == "__main__":
    main(parse_args())
