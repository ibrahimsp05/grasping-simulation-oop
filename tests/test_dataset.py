"""Dataset helpers and generator (Model layer, headless PyBullet, no Qt)."""

import pandas as pd
import pytest

from model.ml import dataset
from model.ml.dataset_generator import DatasetGenerator
from model.simulation.environment import Environment
from model.simulation.grippers import PR2Gripper
from model.simulation.objects import Box
from model.simulation.samplers import SphereSampler


def make_frame(n_success: int, n_fail: int) -> pd.DataFrame:
    n = n_success + n_fail
    return dataset.build_frame(
        [[i, 0, 0, 0, 0, 0] for i in range(n)], [1] * n_success + [0] * n_fail
    )


def test_label_is_last_column():
    assert list(make_frame(2, 2).columns) == dataset.COLUMNS
    assert dataset.COLUMNS[-1] == dataset.LABEL_COLUMN


def test_balance_gives_equal_classes():
    balanced = dataset.balance(make_frame(30, 12), per_class=10, seed=0)
    assert balanced[dataset.LABEL_COLUMN].value_counts().to_dict() == {0: 10, 1: 10}


def test_balance_rejects_a_class_that_is_too_small():
    with pytest.raises(ValueError):
        dataset.balance(make_frame(30, 3), per_class=10)


def test_split_keeps_class_mix_and_loses_nothing():
    train, held_out = dataset.split(make_frame(50, 50), test_fraction=0.2, seed=0)
    assert len(train) == 80 and len(held_out) == 20
    assert held_out[dataset.LABEL_COLUMN].sum() == 10  # stratified: half and half


def test_csv_round_trip(tmp_path):
    frame = make_frame(3, 3)
    path = dataset.save_csv(frame, dataset.dataset_path("pr2", "box", "train", tmp_path))
    pd.testing.assert_frame_equal(dataset.load_csv(path), frame)


def test_load_rejects_wrong_columns(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"a": [1]}).to_csv(path, index=False)
    with pytest.raises(ValueError):
        dataset.load_csv(path)


def test_generator_is_balanced_and_reproducible():
    def run():
        with Environment(gui=False) as env:
            gen = DatasetGenerator(env, PR2Gripper(), Box(), SphereSampler(seed=4))
            return gen.generate_balanced(per_class=3, shuffle_seed=4)

    first, second = run(), run()
    assert first[dataset.LABEL_COLUMN].value_counts().to_dict() == {0: 3, 1: 3}
    pd.testing.assert_frame_equal(first, second)  # same seeds -> identical rows and order
