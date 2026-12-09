import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "tests" / "data"
sys.path.insert(0, str(REPO))

from model.ml import (  # noqa: E402
    FEATURE_SETS,
    MODEL_REGISTRY,
    DatasetError,
    GraspDataset,
    ModelTrainer,
    PerPairClassifier,
    ThresholdedPredictor,
    create_model,
)
from model.ml import FileModelStore, ModelAccessError, evaluation, grasp_quality  # noqa: E402
from model.ml.dataset import add_quaternions  # noqa: E402
from model.ml.experiment_tracking import TrainingRun, compare_records, reproduce, run_training  # noqa: E402,E501
from model.ml.experiments import compare_feature_sets, generalisation_test  # noqa: E402
from model.ml.synthetic import make_synthetic_grasps  # noqa: E402


def test_columns_selected_by_name_with_label_last():
    data = GraspDataset(make_synthetic_grasps(n=40))
    assert list(data.frame.columns) == ["x", "y", "z", "roll", "pitch", "yaw", "success"]


def test_pair_columns_kept_for_grouping_but_not_as_pose_features():
    data = GraspDataset(make_synthetic_grasps(n=40, pairs=True))
    assert data.feature_columns == ["x", "y", "z", "roll", "pitch", "yaw"]
    assert list(data.frame.columns)[-3:] == ["gripper", "object", "success"]


def test_missing_column_rejected():
    frame = make_synthetic_grasps(n=40).drop(columns=["yaw"])
    with pytest.raises(DatasetError, match="yaw"):
        GraspDataset(frame)


def test_non_binary_labels_rejected():
    frame = make_synthetic_grasps(n=40)
    frame.loc[0, "success"] = 2
    with pytest.raises(DatasetError):
        GraspDataset(frame)


def test_contacts_feature_set_needs_contact_columns():
    with pytest.raises(DatasetError, match="contact"):
        GraspDataset(make_synthetic_grasps(n=40), FEATURE_SETS["pose_6d+pair+contacts"])


def test_quaternions_match_pybullet_convention():
    # Expected value from pybullet.getQuaternionFromEuler([0.3, -1.1, 2.5]).
    frame = add_quaternions(pd.DataFrame({"roll": [0.3], "pitch": [-1.1], "yaw": [2.5]}))
    expected = [0.5306243127155233, -0.04206394766693996, 0.8245777359746923,
                0.19167686453169597]
    assert np.allclose(frame[["qx", "qy", "qz", "qw"]].iloc[0], expected)


def test_balanced_has_equal_classes():
    frame = make_synthetic_grasps(n=100)
    frame = pd.concat([frame, frame[frame.success == 1].head(20)])  # make it unbalanced
    counts = GraspDataset(frame).balanced().class_counts()
    assert counts[0] == counts[1]


def test_balanced_per_pair():
    frame = make_synthetic_grasps(n=200, pairs=True)
    frame = pd.concat([frame, frame[(frame.success == 1) & (frame.gripper == "two_finger")]])
    for pair in GraspDataset(frame).balanced().by_pair().values():
        counts = pair.class_counts()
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


@pytest.mark.parametrize("fs", list(FEATURE_SETS))
def test_every_feature_set_trains(fs):
    data = GraspDataset(make_synthetic_grasps(n=200, pairs=True), FEATURE_SETS[fs]).balanced()
    split = data.split()
    model, result = ModelTrainer(cv_folds=3).train(
        create_model("logistic_regression", feature_set=data.feature_set), split)
    assert result.feature_set == fs
    assert len(model.predict(split.X_test)) == len(split.X_test)


def test_per_pair_routes_each_grasp_to_its_own_model(tmp_path):
    data = GraspDataset(make_synthetic_grasps(n=400, pairs=True)).balanced()
    split = data.split()
    model, result = ModelTrainer(cv_folds=3).train_per_pair("logistic_regression", data, split)
    assert isinstance(model, PerPairClassifier)
    assert len(model.models) == 4 and len(result.per_pair) == 4

    one_pair = split.X_test[(split.X_test.gripper == "two_finger")
                            & (split.X_test.object == "cube")]
    direct = model.models[("two_finger", "cube")].predict(one_pair)
    assert (model.predict(one_pair) == direct).all()

    store = FileModelStore(tmp_path)
    reloaded = store.load(store.save(model, result, owner="alice").record_id, "alice")
    assert (reloaded.predict(split.X_test) == model.predict(split.X_test)).all()


def test_per_pair_rejects_unknown_pair():
    data = GraspDataset(make_synthetic_grasps(n=400, pairs=True)).balanced()
    model, _ = ModelTrainer(cv_folds=3).train_per_pair("knn", data, data.split())
    X = data.X.head(1).assign(gripper="robotiq")
    with pytest.raises(ValueError, match="No model"):
        model.predict(X)


def test_compare_feature_sets_reports_skipped_sets():
    table = compare_feature_sets(make_synthetic_grasps(n=200), model_names=["knn"], cv_folds=3)
    assert set(table.loc[table["mode"] == "skipped", "feature_set"]) == {
        "pose_6d+pair", "pose_6d+pair+contacts"}
    assert not table.loc[table.feature_set == "pose_6d+pair+contacts",
                         "usable_for_planning"].any()


def test_metrics_expose_always_fail_baseline():
    # 19 successes out of 60, model always says "fail": high accuracy, chance balanced accuracy.
    y_true = [1] * 19 + [0] * 41
    m = evaluation.classification_metrics(y_true, [0] * 60)
    assert m.accuracy == pytest.approx(41 / 60)
    assert m.majority_baseline == pytest.approx(41 / 60)
    assert m.balanced_accuracy == pytest.approx(0.5)
    assert m.precision == 0 and m.recall == 0


def test_metrics_match_hand_calculation():
    # TP 14, FP 14, FN 5, TN 27 (the shared random forest's simulator test)
    y_true = [1] * 14 + [0] * 14 + [1] * 5 + [0] * 27
    y_pred = [1] * 14 + [1] * 14 + [0] * 5 + [0] * 27
    m = evaluation.classification_metrics(y_true, y_pred)
    assert (m.tp, m.fp, m.fn, m.tn) == (14, 14, 5, 27)
    assert m.balanced_accuracy == pytest.approx((14 / 19 + 27 / 41) / 2)
    assert m.precision == pytest.approx(0.5)


def test_rotation_matches_pybullet():
    # pybullet.getMatrixFromQuaternion(pybullet.getQuaternionFromEuler([0.3, -1.1, 2.5]))
    expected = np.array([-0.36339563671695285, -0.36074525663029083, 0.858956617666938,
                         0.2714646433468038, -0.9229812078199418, -0.27278679847792187,
                         0.8912073600614355, 0.13404681954446873, 0.4333369261237028])
    rot = evaluation.rotation_matrices(np.array([0.3]), np.array([-1.1]), np.array([2.5]))
    assert np.allclose(rot[0].ravel(), expected)


def test_grasp_configurations_from_real_sample():
    frame = pd.read_csv(DATA / "sim_planned_sample.csv")
    data = evaluation.grasp_configurations(frame, approach_axes={"pr2": (1, 0, 0),
                                                                  "wsg50": (0, 0, 1)})
    assert data.positions.shape == data.directions.shape == (160, 3)
    assert np.allclose(np.linalg.norm(data.directions, axis=1), 1)
    assert data.direction_source == "gripper axis"
    # The sphere sampler aims the fingers at the object, so they mostly point inwards.
    inward = (data.directions * -data.positions).sum(axis=1) > 0
    assert inward.mean() > 0.9


def test_grasp_configurations_needs_every_gripper_axis():
    frame = pd.read_csv(DATA / "sim_planned_sample.csv")
    with pytest.raises(ValueError, match="wsg50"):
        evaluation.grasp_configurations(frame, approach_axes={"pr2": (1, 0, 0)})


def test_grasp_configuration_figure_draws():
    from view.widgets.evaluation_plots import grasp_configuration_figure
    data = evaluation.grasp_configurations(pd.read_csv(DATA / "sim_planned_sample.csv"))
    fig = grasp_configuration_figure(data)
    assert fig.axes and data.direction_source == "towards object"


def _trained():
    data = GraspDataset(make_synthetic_grasps(n=120)).balanced()
    return ModelTrainer(cv_folds=3).train(create_model("knn"), data.split())


def test_store_lists_only_the_owners_models(tmp_path):
    store = FileModelStore(tmp_path)
    model, result = _trained()
    a = store.save(model, result, owner="alice")
    store.save(model, result, owner="bob")
    assert [r.record_id for r in store.list_for("alice")] == [a.record_id]
    assert a.owner == "alice" and a.details["owner"] == "alice"
    assert FileModelStore(tmp_path).list_for("alice")[0] == a  # survives a restart


def test_store_blocks_other_users(tmp_path):
    store = FileModelStore(tmp_path)
    record = store.save(*_trained(), owner="alice")
    with pytest.raises(ModelAccessError):
        store.load(record.record_id, "bob")
    with pytest.raises(ModelAccessError):
        store.delete(record.record_id, "bob")
    with pytest.raises(ModelAccessError):
        store.save(*_trained(), owner="")
    store.delete(record.record_id, "alice")
    assert store.list_for("alice") == []


def test_repo_sandbox_csv_loads_but_is_too_small():
    data = GraspDataset.from_csv(REPO / "sandbox/pybullet/sandbox_grasps.csv")
    assert len(data) == 10 and data.feature_columns == ["x", "y", "z", "roll", "pitch", "yaw"]
    with pytest.raises(DatasetError, match="Not enough data"):
        ModelTrainer(cv_folds=5).train(create_model("knn"), data.balanced().split())


def test_real_sim_sample_trains_better_than_chance():
    data = GraspDataset.from_csv(DATA / "sim_planned_sample.csv").balanced()
    assert data.has_pairs and len(data.by_pair()) == 4
    _, result = ModelTrainer(cv_folds=5).train(create_model("random_forest"), data.split())
    assert result.cv_accuracy_mean > 0.5


def test_bowen_format_sample_supports_every_feature_set():
    for name, fs in FEATURE_SETS.items():
        data = GraspDataset.from_csv(DATA / "bowen_format_sample.csv", fs)
        assert len(data) == 40, name
    contacts = GraspDataset.from_csv(DATA / "bowen_format_sample.csv",
                                     FEATURE_SETS["pose_6d+pair+contacts"])
    assert "contacts_total" in contacts.feature_columns


def test_repeated_cv_is_recorded():
    data = GraspDataset(make_synthetic_grasps(n=120)).balanced()
    _, result = ModelTrainer(cv_folds=3, cv_repeats=4).train(create_model("knn"), data.split())
    assert (result.cv_folds, result.cv_repeats) == (3, 4)


def test_planned_pose_used_when_present():
    data = GraspDataset.from_csv(DATA / "moodle_format_sample.csv")
    assert data.feature_columns == ["planned_x", "planned_y", "planned_z",
                                    "planned_roll", "planned_pitch", "planned_yaw"]
    assert data.feature_set.name == "pose_6d (planned pose)"


def test_measured_pose_can_be_chosen_for_comparison():
    data = GraspDataset.from_csv(DATA / "moodle_format_sample.csv", pose="measured")
    assert data.feature_columns == ["x", "y", "z", "roll", "pitch", "yaw"]


def test_planned_pose_required_but_missing():
    with pytest.raises(DatasetError, match="planned_x"):
        GraspDataset(make_synthetic_grasps(n=40), pose="planned")


def test_planned_quaternion_feature_set():
    data = GraspDataset.from_csv(DATA / "moodle_format_sample.csv", FEATURE_SETS["pose_quat"])
    assert data.feature_columns[-4:] == ["planned_qx", "planned_qy", "planned_qz", "planned_qw"]


def test_model_trained_on_planned_pose_predicts_simulator_candidates():
    # The simulation's test phase passes only planned_* columns (+ gripper/object).
    frame = pd.read_csv(DATA / "moodle_format_sample.csv")
    data = GraspDataset(frame).balanced()
    model, result = ModelTrainer(cv_folds=3).train_per_pair("knn", data, data.split())
    candidates = frame[[c for c in frame if c.startswith("planned_")] + ["gripper", "object"]]
    assert len(model.predict(candidates)) == len(frame)
    assert result.feature_set == "pose_6d (planned pose)"


def test_grasp_configurations_draw_planned_pose():
    frame = pd.read_csv(DATA / "moodle_format_sample.csv")
    data = evaluation.grasp_configurations(frame)
    assert np.allclose(data.positions, frame[["planned_x", "planned_y", "planned_z"]])


def test_generalisation_test_holds_out_each_object():
    frame = make_synthetic_grasps(n=400, pairs=True)
    table = generalisation_test(frame, "object", model_names=["logistic_regression"], cv_folds=3)
    assert list(table.held_out) == ["object=cube", "object=cylinder"]
    assert list(table.trained_on) == ["cylinder", "cube"]
    assert table.balanced_accuracy_unseen.between(0, 1).all()
    # nothing from the held-out object is used for training
    assert (table.n_train + table.n_unseen <= len(frame)).all()


def test_generalisation_test_needs_the_column():
    with pytest.raises(DatasetError, match="object"):
        generalisation_test(make_synthetic_grasps(n=100), "object")


# Bonus 2: grasp quality. Contacts on a 4 cm cube centred at the origin,
# normals pointing into the cube.
def test_opposite_faces_are_antipodal():
    margin = grasp_quality.antipodal_margin([-0.02, 0, 0], [1, 0, 0], [0.02, 0, 0], [-1, 0, 0],
                                            mu=0.5)
    assert margin == pytest.approx(np.arctan(0.5))


def test_offset_contacts_leave_the_friction_cone():
    # line between contacts tilted 45 degrees, cone half-angle atan(0.5) = 26.6 degrees
    margin = grasp_quality.antipodal_margin([-0.02, -0.02, 0], [1, 0, 0],
                                            [0.02, 0.02, 0], [-1, 0, 0], mu=0.5)
    assert margin < 0
    # with more friction the same grasp holds
    assert grasp_quality.antipodal_margin([-0.02, -0.02, 0], [1, 0, 0],
                                          [0.02, 0.02, 0], [-1, 0, 0], mu=1.5) > 0


def test_best_antipodal_margin_without_contacts():
    assert grasp_quality.best_antipodal_margin([], [], [[0.02, 0, 0]], [[-1, 0, 0]], 1.0) < 0


def _three_fingers(radius=0.02):
    angles = np.radians([90, 210, 330])
    points = np.stack([radius * np.cos(angles), radius * np.sin(angles), np.zeros(3)], axis=1)
    return points, -points / radius  # normals point to the centre


def test_three_finger_grasp_has_positive_quality():
    points, normals = _three_fingers()
    assert grasp_quality.ferrari_canny(points, normals, mu=1.0) > 0


def test_more_friction_gives_higher_quality():
    points, normals = _three_fingers()
    assert grasp_quality.ferrari_canny(points, normals, mu=1.0) > \
        grasp_quality.ferrari_canny(points, normals, mu=0.3)


def test_fingers_pushing_from_one_side_score_zero():
    points = np.array([[0.02, 0.0, 0.0], [0.02, 0.01, 0.0], [0.02, 0.0, 0.01]])
    normals = np.tile([-1.0, 0.0, 0.0], (3, 1))
    assert grasp_quality.ferrari_canny(points, normals, mu=0.5) == 0.0


def test_two_point_contacts_cannot_resist_every_torque():
    # Why the antipodal check is used for two fingers: two point contacts cannot
    # stop the object spinning about the line between them.
    assert grasp_quality.ferrari_canny([[-0.02, 0, 0], [0.02, 0, 0]],
                                       [[1, 0, 0], [-1, 0, 0]], mu=1.0) == 0.0


def test_saved_model_can_be_reproduced(tmp_path):
    frame = pd.read_csv(DATA / "moodle_format_sample.csv")
    run = TrainingRun("knn", per_pair=True, cv_folds=3, seed=4)
    model, result = run_training(frame, run)
    store = FileModelStore(tmp_path)
    record = store.save(model, result, owner="alice")

    again = reproduce(store.list_for("alice")[0], frame)
    assert again.same_data and again.same_scores
    assert (again.model.predict(frame) == store.load(record.record_id, "alice").predict(frame)).all()


def test_reproduce_on_other_data_reports_the_difference(tmp_path):
    frame = pd.read_csv(DATA / "moodle_format_sample.csv")
    store = FileModelStore(tmp_path)
    store.save(*run_training(frame, TrainingRun("logistic_regression", cv_folds=3)), owner="bob")
    again = reproduce(store.list_for("bob")[0], frame.iloc[4:])
    assert not again.same_data


def test_model_without_settings_cannot_be_reproduced(tmp_path):
    store = FileModelStore(tmp_path)
    store.save(*_trained(), owner="carol")  # trained directly, no TrainingRun
    with pytest.raises(DatasetError, match="settings"):
        reproduce(store.list_for("carol")[0], make_synthetic_grasps(n=120))


def test_compare_records_table(tmp_path):
    frame = pd.read_csv(DATA / "moodle_format_sample.csv")
    store = FileModelStore(tmp_path)
    for name in ("knn", "random_forest"):
        store.save(*run_training(frame, TrainingRun(name, cv_folds=3)), owner="dan")
    table = compare_records(store.list_for("dan"))
    assert set(table.model) == {"knn", "random_forest"} and (table.cv == "3x1").all()


def test_threshold_changes_predictions_not_probabilities():
    data = GraspDataset(make_synthetic_grasps(n=120)).balanced()
    model, _ = ModelTrainer(cv_folds=3).train(create_model("logistic_regression"), data.split())
    strict = ThresholdedPredictor(model, 0.8)
    assert (strict.predict_proba(data.X) == model.predict_proba(data.X)).all()
    assert strict.predict(data.X).sum() <= model.predict(data.X).sum()
    assert (strict.predict(data.X) == (model.predict_proba(data.X) >= 0.8)).all()


def test_threshold_must_be_a_probability():
    with pytest.raises(ValueError):
        ThresholdedPredictor(_trained()[0], 1.0)


def test_choose_threshold_moves_up_when_most_grasps_fail():
    # 10 successes with high scores, 90 failures spread over 0..0.75
    y = np.array([1] * 10 + [0] * 90)
    p = np.concatenate([np.linspace(0.7, 0.95, 10), np.linspace(0.0, 0.75, 90)])
    assert evaluation.choose_threshold(y, p) > 0.5


def test_thresholds_per_pair_inside_per_pair_model():
    data = GraspDataset(make_synthetic_grasps(n=400, pairs=True)).balanced()
    model, _ = ModelTrainer(cv_folds=3).train_per_pair("logistic_regression", data, data.split())
    strict = PerPairClassifier({k: ThresholdedPredictor(m, 0.9) for k, m in model.models.items()})
    assert strict.predict(data.X).sum() <= model.predict(data.X).sum()


def _contact_row(fingers):
    """A row in the simulation's column layout; fingers = [(position, outward normal), ...]."""
    row = {f"f{i}_{k}": 0.0 for i in range(3) for k in
           ("px", "py", "pz", "nx", "ny", "nz", "mu")}
    for i, (position, normal) in enumerate(fingers):
        row.update(dict(zip([f"f{i}_px", f"f{i}_py", f"f{i}_pz"], position)))
        row.update(dict(zip([f"f{i}_nx", f"f{i}_ny", f"f{i}_nz"], normal)))
        row[f"f{i}_mu"] = 1.0
    return row


def test_score_from_columns_two_finger_pinch():
    row = _contact_row([([-0.02, 0, 0], [-1, 0, 0]), ([0.02, 0, 0], [1, 0, 0])])
    assert grasp_quality.score_from_columns(row, two_finger=True) == pytest.approx(np.arctan(1.0))
    one_finger = _contact_row([([-0.02, 0, 0], [-1, 0, 0])])
    assert grasp_quality.score_from_columns(one_finger, two_finger=True) < 0


def test_score_from_columns_three_fingers():
    points, inward = _three_fingers()
    row = _contact_row([(p, -n) for p, n in zip(points, inward)])
    assert grasp_quality.score_from_columns(row, two_finger=False) > 0
    assert grasp_quality.score_from_columns(_contact_row([]), two_finger=False) == 0.0
