import numpy as np
import pytest

from model.simulation.exceptions import SimulationError
from model.simulation.geometry import Pose
from model.simulation.grippers import GRIPPERS, BaseGripper
from model.simulation.objects import OBJECTS, BaseObject, Cube, Cylinder
from model.simulation.samplers import SphereSampler


def test_registries_hold_two_grippers_and_two_objects():
    assert len(GRIPPERS) >= 2 and len(OBJECTS) >= 2
    assert all(issubclass(g, BaseGripper) for g in GRIPPERS.values())
    assert all(issubclass(o, BaseObject) for o in OBJECTS.values())


def test_abstract_bases_cannot_be_instantiated():
    with pytest.raises(TypeError):
        BaseGripper()
    with pytest.raises(TypeError):
        BaseObject()


@pytest.mark.parametrize("name", sorted(OBJECTS))
def test_objects_rest_on_the_plane(env, name):
    obj = OBJECTS[name]()
    obj.spawn(env)
    env.step_seconds(0.5)
    assert obj.height_above_ground() == pytest.approx(obj.half_height, abs=2e-3)
    obj.remove()
    assert not obj.is_spawned


def test_object_validation():
    with pytest.raises(ValueError):
        Cube(size=-1)
    with pytest.raises(ValueError):
        Cylinder(radius=0.0)
    with pytest.raises(SimulationError):
        Cube().body_id


@pytest.mark.parametrize("name", sorted(GRIPPERS))
def test_gripper_loads_moves_and_closes(env, name):
    gripper = GRIPPERS[name]()
    start = Pose.from_arrays([0, 0, 0.5], gripper.orientation_for([0, 0, -1]))
    gripper.load(env, start)
    env.step_seconds(0.3)
    open_joints = np.array(gripper.joint_positions())
    target = Pose.from_arrays([0.1, 0.0, 0.45], start.orientation)
    gripper.move_to(target, 0.5)
    assert np.allclose(gripper.get_pose().position, target.position, atol=0.01)
    assert np.allclose(gripper.approach_axis_world(), [0, 0, -1], atol=0.02)
    gripper.close()
    env.step_seconds(1.0)
    assert gripper.is_closed
    assert np.abs(np.array(gripper.joint_positions()) - open_joints).max() > 0.1
    gripper.remove()
    with pytest.raises(SimulationError):
        gripper.body_id


def test_sphere_sampler_is_seeded_and_respects_elevation():
    gripper, obj = GRIPPERS["pr2"](), Cube()
    a = SphereSampler(seed=4).sample(20, gripper, obj)
    b = SphereSampler(seed=4).sample(20, gripper, obj)
    assert [c.pose for c in a] == [c.pose for c in b]
    for c in a:
        assert np.degrees(c.params["elevation"]) >= 25 - 1e-9
        # grasp centre lands near the object centre (noise is ~1-2 cm)
        centre = np.asarray(c.pose.position) + c.pose.rotate_vector(gripper.grasp_center_local)
        assert np.linalg.norm(centre) < 0.08
        # approach axis points roughly at the object
        assert np.dot(c.approach_direction, -np.asarray(c.pose.position)) > 0


def test_sampler_rejects_bad_ranges():
    with pytest.raises(ValueError):
        SphereSampler(min_elevation_deg=80, max_elevation_deg=10)
