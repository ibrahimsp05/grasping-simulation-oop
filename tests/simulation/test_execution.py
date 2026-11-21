import numpy as np
import pandas as pd
import pytest

from model.simulation import (LABEL_COLUMN, POSE_FEATURES_6D, GraspCandidate, GraspDataset,
                              GraspExecutor, InvalidParameterError, SimulationRequest,
                              SimulationService, UnknownComponentError)
from model.simulation.grippers import PR2Gripper
from model.simulation.objects import Cube


def top_down(gripper, offset=(0.0, 0.0, 0.0)):
    orn = gripper.orientation_for([0, 0, -1])
    return GraspCandidate(gripper.base_pose_for_grasp_point(offset, orn), (0.0, 0.0, -1.0))


def test_centred_top_down_grasp_succeeds_and_miss_fails(env):
    gripper, cube = PR2Gripper(), Cube()
    executor = GraspExecutor(env, gripper, cube)
    good = executor.execute(top_down(gripper))
    assert good.success and good.object_rise > 0.1
    assert sum(good.contacts.values()) > 0
    miss = executor.execute(top_down(gripper, offset=(0.12, 0.0, 0.0)))
    assert not miss.success
    # executor cleans up after itself
    assert not cube.is_spawned


def test_result_row_has_features_first_and_label_last(env):
    gripper = PR2Gripper()
    result = GraspExecutor(env, gripper, Cube()).execute(top_down(gripper))
    ds = GraspDataset.from_results([result])
    cols = list(ds.frame.columns)
    assert cols[:6] == POSE_FEATURES_6D and cols[-1] == LABEL_COLUMN
    # relative pose: gripper base sits above the cube along +z
    assert ds.frame.loc[0, "z"] > 0.2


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
        SimulationRequest("pr2", "teapot").validate()
    with pytest.raises(InvalidParameterError):
        SimulationRequest("pr2", "cube", n_grasps=0).validate()
    with pytest.raises(InvalidParameterError):
        SimulationRequest("pr2", "cube", n_grasps=7, balanced=True).validate()


def test_service_collects_balanced_data_and_reports_progress(fast_config):
    service = SimulationService(fast_config)
    seen = []
    ds = service.run_collection(SimulationRequest("pr2", "cylinder", n_grasps=6, seed=1),
                                on_progress=seen.append)
    assert len(ds) == 6 and ds.is_balanced
    assert seen and seen[-1].fraction_done == pytest.approx(1.0)
    assert list(ds.training_frame().columns) == POSE_FEATURES_6D + [LABEL_COLUMN]


def test_service_can_be_cancelled(fast_config):
    from model.simulation import SimulationCancelled
    with pytest.raises(SimulationCancelled):
        SimulationService(fast_config).run_collection(
            SimulationRequest("pr2", "cube", n_grasps=10), should_stop=lambda: True)


def test_evaluate_predictor_with_any_callable(fast_config):
    service = SimulationService(fast_config)
    out = service.evaluate_predictor(lambda X: np.ones(len(X)), "pr2", "cube", n=3, seed=5)
    assert len(out) == 3
    assert set(out.columns) >= {"predicted", "actual", "correct"}
    assert (out["predicted"] == 1).all()


def test_all_pairs_dataset_covers_every_combination(fast_config):
    ds = SimulationService(fast_config).run_all_pairs(2, seed=3)
    frame = ds.frame
    assert len(frame) == 2 * 4 and ds.is_balanced
    assert set(zip(frame.gripper, frame.object)) == {(g, o) for g in ("pr2", "sdh")
                                                       for o in ("cube", "cylinder")}
    assert not frame.filter(like="contacts_").isna().any().any()
    assert frame.columns[-1] == LABEL_COLUMN
