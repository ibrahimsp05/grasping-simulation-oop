import numpy as np
import pytest

from model.simulation.geometry import (Pose, orientation_for_approach, quat_between,
                                       rotation_matrix, unit)


@pytest.mark.parametrize("a,b", [([1, 0, 0], [0, 0, -1]), ([0, 0, 1], [0, 0, -1]),
                                 ([0, 0, 1], [0.3, -0.2, 0.9]), ([1, 0, 0], [1, 0, 0])])
def test_quat_between_maps_a_onto_b(a, b):
    q = quat_between(a, b)
    assert np.allclose(rotation_matrix(q) @ unit(a), unit(b), atol=1e-6)


def test_orientation_for_approach_points_axis_and_keeps_it_under_roll():
    for roll in (0.0, 0.7, -2.0):
        q = orientation_for_approach([0, 0, 1], [1, 1, -1], roll)
        assert np.allclose(rotation_matrix(q) @ [0, 0, 1], unit([1, 1, -1]), atol=1e-6)


def test_relative_pose_round_trip():
    frame = Pose.from_arrays([0.1, -0.2, 0.3], orientation_for_approach([1, 0, 0], [0, 1, 1], 0.4))
    pose = Pose.from_arrays([0.5, 0.0, 0.2], orientation_for_approach([0, 0, 1], [1, 0, -1], 1.0))
    rel = pose.relative_to(frame)
    back = frame.compose(rel)
    assert np.allclose(back.position, pose.position, atol=1e-6)
    assert abs(abs(np.dot(back.orientation, pose.orientation)) - 1) < 1e-6


def test_unit_rejects_zero_vector():
    with pytest.raises(ValueError):
        unit([0, 0, 0])
