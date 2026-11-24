import numpy as np
import pandas as pd
import pytest

from model.simulation import (DEFAULT_EVALUATION_SEED, LABEL_COLUMN,
                              PLANNED_POSE_FEATURES_6D, PLANNED_POSE_FEATURES_7D,
                              POSE_FEATURES_6D, SEED_COLUMN, GraspCandidate, GraspDataset,
                              GraspExecutor, InvalidParameterError, SeedReuseWarning,
                              SimulationRequest, SimulationService, UnknownComponentError)
from model.simulation.grippers import SchunkSDHGripper
from model.simulation.objects import Cube


def top_down(gripper, offset=(0.0, 0.0, 0.0)):
    orn = gripper.orientation_for([0, 0, -1])
    return GraspCandidate(gripper.base_pose_for_grasp_point(offset, orn), (0.0, 0.0, -1.0))


def test_centred_top_down_grasp_succeeds_and_miss_fails(env):
    gripper, cube = SchunkSDHGripper(), Cube()
    executor = GraspExecutor(env, gripper, cube)
    good = executor.execute(top_down(gripper))
    assert good.success and good.object_rise > 0.1
    assert sum(good.contacts.values()) > 0
    miss = executor.execute(top_down(gripper, offset=(0.12, 0.0, 0.0)))
    assert not miss.success
    # executor cleans up after itself
    assert not cube.is_spawned


def test_result_row_has_features_first_and_label_last(env):
    gripper = SchunkSDHGripper()
    result = GraspExecutor(env, gripper, Cube()).execute(top_down(gripper))
    ds = GraspDataset.from_results([result])
    cols = list(ds.frame.columns)
    assert cols[:6] == PLANNED_POSE_FEATURES_6D and cols[-1] == LABEL_COLUMN
    assert set(POSE_FEATURES_6D) <= set(cols)       # measured pose kept too
    # relative pose: gripper base sits above the cube along +z
    assert ds.frame.loc[0, "z"] > 0.15


def test_row_stores_the_planned_candidate_pose(env):
    gripper = SchunkSDHGripper()
    candidate = top_down(gripper)
    row = GraspExecutor(env, gripper, Cube()).execute(candidate).to_row()
    planned = [row[c] for c in PLANNED_POSE_FEATURES_7D]
    assert planned == pytest.approx(list(candidate.pose.position) + list(candidate.pose.orientation))
    # the training rows and the test-phase features use the same columns
    X = SimulationService.candidate_features([candidate])
    assert list(X.columns) == PLANNED_POSE_FEATURES_6D
    assert X.iloc[0].tolist() == pytest.approx([row[c] for c in PLANNED_POSE_FEATURES_6D])


def test_dataset_balancing():
    frame = pd.DataFrame({"x": range(10), "success": [1, 1, 1, 0, 0, 0, 0, 0, 0, 0]})
    ds = GraspDataset(frame).balanced()
    assert ds.class_counts() == {0: 3, 1: 3} and ds.is_balanced
    with pytest.raises(ValueError):
        GraspDataset(frame).balanced(per_class=5)


def test_request_validation():
    with pytest.raises(UnknownComponentError):
        SimulationRequest("nope", "cube").validate()
    with pytest.raises(UnknownComponentError):
        SimulationRequest("sdh", "teapot").validate()
    with pytest.raises(InvalidParameterError):
        SimulationRequest("sdh", "cube", n_grasps=0).validate()
    with pytest.raises(InvalidParameterError):
        SimulationRequest("sdh", "cube", n_grasps=7, balanced=True).validate()


def test_service_collects_balanced_data_and_reports_progress(fast_config):
    service = SimulationService(fast_config)
    seen = []
    ds = service.run_collection(SimulationRequest("sdh", "cylinder", n_grasps=6, seed=1),
                                on_progress=seen.append)
    assert len(ds) == 6 and ds.is_balanced
    assert seen and seen[-1].fraction_done == pytest.approx(1.0)
    assert list(ds.training_frame().columns) == PLANNED_POSE_FEATURES_6D + [LABEL_COLUMN]


def test_service_can_be_cancelled(fast_config):
    from model.simulation import SimulationCancelled
    with pytest.raises(SimulationCancelled):
        SimulationService(fast_config).run_collection(
            SimulationRequest("sdh", "cube", n_grasps=10), should_stop=lambda: True)


def test_evaluate_predictor_with_any_callable(fast_config):
    service = SimulationService(fast_config)
    out = service.evaluate_predictor(lambda X: np.ones(len(X)), "sdh", "cube", n=3, seed=5)
    assert len(out) == 3
    assert set(out.columns) >= {"seed", "predicted", "actual", "correct"}
    assert set(PLANNED_POSE_FEATURES_6D) <= set(out.columns)
    assert (out["predicted"] == 1).all()


def test_all_pairs_dataset_covers_every_combination(fast_config):
    ds = SimulationService(fast_config).run_all_pairs(2, seed=3)
    frame = ds.frame
    assert len(frame) == 2 * 4 and ds.is_balanced
    assert set(zip(frame.gripper, frame.object)) == {(g, o) for g in ("robotiq", "sdh")
                                                       for o in ("cube", "cylinder")}
    assert not frame.filter(like="contacts_").isna().any().any()
    assert frame.columns[-1] == LABEL_COLUMN


def test_dataset_records_seed_between_features_and_label(fast_config):
    ds = SimulationService(fast_config).run_collection(
        SimulationRequest("sdh", "cube", n_grasps=2, seed=7))
    cols = list(ds.frame.columns)
    assert cols[:6] == PLANNED_POSE_FEATURES_6D and cols[-1] == LABEL_COLUMN
    assert SEED_COLUMN in cols and cols.index(SEED_COLUMN) < cols.index(LABEL_COLUMN)
    assert ds.seeds == {7}
    # the seed is metadata, never a training feature
    assert SEED_COLUMN not in ds.training_frame().columns


def test_all_pairs_records_each_pair_seed(fast_config):
    ds = SimulationService(fast_config).run_all_pairs(2, seed=3)
    assert ds.seeds == {3, 4, 103, 104}


def test_seed_column_survives_csv_round_trip(tmp_path):
    frame = pd.DataFrame({"x": [0.1, 0.2], "success": [1, 0]})
    path = GraspDataset(frame).with_seed(42).save_csv(tmp_path / "d.csv")
    back = GraspDataset.from_csv(path)
    assert back.seeds == {42} and back.frame.columns[-1] == LABEL_COLUMN
    assert GraspDataset(frame).with_seed(None).seeds == set()


def test_evaluation_seed_defaults_to_one_not_used_for_training(fast_config):
    service = SimulationService(fast_config)
    assert service.evaluation_seed_for([0, 1]) == DEFAULT_EVALUATION_SEED
    assert service.evaluation_seed_for([DEFAULT_EVALUATION_SEED]) == DEFAULT_EVALUATION_SEED + 1
    out = service.evaluate_predictor(lambda X: np.zeros(len(X)), "sdh", "cube", n=1,
                                     training_seeds=[DEFAULT_EVALUATION_SEED])
    assert (out[SEED_COLUMN] == DEFAULT_EVALUATION_SEED + 1).all()


def test_evaluating_with_the_training_seed_warns(fast_config):
    service = SimulationService(fast_config)
    training = GraspDataset(pd.DataFrame({"x": [0.0], "success": [1]})).with_seed(5)
    with pytest.warns(SeedReuseWarning):
        service.evaluate_predictor(lambda X: np.ones(len(X)), "sdh", "cube", n=1, seed=5,
                                   training_seeds=training)
