import numpy as np
import pytest

from model.simulation import (CONTACT_FEATURES, LABEL_COLUMN, ContactPoint, ContactSummary,
                              GraspCandidate, GraspDataset, GraspExecutor)
from model.simulation.geometry import Pose
from model.simulation.grippers import Robotiq2F85Gripper, SchunkSDHGripper
from model.simulation.objects import Cube


def fake_contact(position, normal, normal_force, f1=0.0, f2=0.0):
    """A p.getContactPoints tuple with only the fields ContactPoint reads filled in."""
    return (0, 1, 2, 0, -1, (0, 0, 0), position, normal, 0.0, normal_force,
            f1, (1, 0, 0), f2, (0, 1, 0))


def test_contact_point_is_in_the_object_frame():
    # object at (1, 2, 0) turned 90 degrees about z
    object_pose = Pose.from_arrays([1.0, 2.0, 0.0], [0, 0, np.sin(np.pi / 4), np.cos(np.pi / 4)])
    c = ContactPoint.from_pybullet(fake_contact((1.0, 2.05, 0.0), (0, 1, 0), 10.0, 3.0, 4.0),
                                   object_pose, "left", mu=1.5)
    assert c.position == pytest.approx([0.05, 0.0, 0.0], abs=1e-9)
    assert c.normal == pytest.approx([1.0, 0.0, 0.0], abs=1e-9)
    assert (c.normal_force, c.friction_force, c.mu) == pytest.approx((10.0, 5.0, 1.5))


def point(finger, position, normal):
    return ContactPoint(finger, np.array(position, float), np.array(normal, float), 10.0, 2.0, 1.5)


def test_summary_has_fixed_columns_and_zero_padding():
    two_fingers = ContactSummary([point("left", [0, -0.03, 0], [0, -1, 0]),
                                  point("right", [0, 0.03, 0], [0, 1, 0]),
                                  point(None, [0, 0, 0.03], [0, 0, 1])],     # palm: not a finger
                                 ["left", "right"])
    row = two_fingers.to_columns()
    assert list(row) == CONTACT_FEATURES
    assert all(row[f"f2_{k}"] == 0.0 for k in ("px", "nx", "normal_force", "mu"))
    assert row["n_contact_points"] == 2
    assert row["n_palm_contact_points"] == 1 and row["palm_normal_force"] == pytest.approx(10.0)
    assert row["contact_spread"] == pytest.approx(0.06)
    assert row["normal_opposition"] == pytest.approx(0.0)    # squeezed from opposite sides
    assert row["total_normal_force"] == pytest.approx(20.0)
    assert row["friction_utilisation"] == pytest.approx(4.0 / 30.0)
    assert list(ContactSummary([], ["a", "b", "c"]).to_columns()) == CONTACT_FEATURES


def top_down(gripper):
    orn = gripper.orientation_for([0, 0, -1])
    return GraspCandidate(gripper.base_pose_for_grasp_point((0, 0, 0), orn), (0.0, 0.0, -1.0))


@pytest.mark.parametrize("gripper_class", [Robotiq2F85Gripper, SchunkSDHGripper])
def test_grasp_rows_carry_contact_columns(env, gripper_class):
    gripper = gripper_class()
    result = GraspExecutor(env, gripper, Cube()).execute(top_down(gripper))
    frame = GraspDataset.from_results([result]).frame
    assert set(CONTACT_FEATURES) <= set(frame.columns)
    assert frame.columns[-1] == LABEL_COLUMN
    row = frame.iloc[0]
    assert row["n_contact_points"] == row["contacts_total"] > 0
    assert row["mean_mu"] > 0 and row["total_normal_force"] >= 0
    touching = [i for i in range(3) if row[f"f{i}_mu"] > 0]
    assert touching
    for i in touching:
        normal = [row[f"f{i}_nx"], row[f"f{i}_ny"], row[f"f{i}_nz"]]
        assert np.linalg.norm(normal) == pytest.approx(1.0, abs=1e-4)
        # contact points are on the cube (5 cm side)
        assert max(abs(row[f"f{i}_p{a}"]) for a in "xyz") < 0.04
    if gripper_class is Robotiq2F85Gripper:
        assert row["f2_mu"] == 0.0 and row["f2_normal_force"] == 0.0
