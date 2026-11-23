import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.ml import MODEL_REGISTRY, DatasetError, GraspDataset, ModelTrainer, create_model  # noqa: E402
from model.ml.synthetic import make_synthetic_grasps  # noqa: E402


def test_columns_selected_by_name_with_label_last():
    data = GraspDataset(make_synthetic_grasps(n=40))
    assert list(data.frame.columns) == ["x", "y", "z", "roll", "pitch", "yaw", "success"]


def test_missing_column_rejected():
    frame = make_synthetic_grasps(n=40).drop(columns=["yaw"])
    with pytest.raises(DatasetError, match="yaw"):
        GraspDataset(frame)


def test_non_binary_labels_rejected():
    frame = make_synthetic_grasps(n=40)
    frame.loc[0, "success"] = 2
    with pytest.raises(DatasetError):
        GraspDataset(frame)


def test_balanced_has_equal_classes():
    frame = make_synthetic_grasps(n=100)
    frame = pd.concat([frame, frame[frame.success == 1].head(20)])  # make it unbalanced
    counts = GraspDataset(frame).balanced().class_counts()
    assert counts[0] == counts[1]


def test_too_little_data_gives_clear_error():
    data = GraspDataset(make_synthetic_grasps(n=12)).balanced()
    with pytest.raises(DatasetError, match="Not enough data"):
        ModelTrainer(cv_folds=5).train(create_model("knn"), data.split())


@pytest.mark.parametrize("name", list(MODEL_REGISTRY))
def test_every_model_trains_and_predicts(name):
    data = GraspDataset(make_synthetic_grasps(n=120)).balanced()
    split = data.split()
    model, result = ModelTrainer(cv_folds=3).train(create_model(name), split)
    probs = model.predict_proba(split.X_test)
    assert ((probs >= 0) & (probs <= 1)).all()
    assert 0 <= result.test_accuracy <= 1
