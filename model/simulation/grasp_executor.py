"""Runs one grasp attempt and labels it success/failure.

Procedure (from the brief):
    1. spawn the object and let it settle
    2. load the gripper behind the approach pose, fingers open
    3. move to the approach pose
    4. advance along the approach axis to the grasp pose
    5. close the fingers
    6. record the gripper pose relative to the object (before lifting)
    7. lift and hold
    8. success = object went up, is still touching the hand, and did not slip
"""

from __future__ import annotations

import numpy as np

from .environment import SimulationEnvironment
from .geometry import Pose
from .grasp_types import GraspCandidate, GraspResult
from .grippers.base_gripper import BaseGripper
from .objects.base_object import BaseObject


class GraspExecutor:
    """Executes candidates for one gripper/object pair in one environment."""

    slip_tolerance = 0.02   # m the object may move inside the hand during the hold

    def __init__(self, env: SimulationEnvironment, gripper: BaseGripper, obj: BaseObject):
        self.env = env
        self.gripper = gripper
        self.object = obj

    def execute(self, candidate: GraspCandidate) -> GraspResult:
        env, gripper, obj = self.env, self.gripper, self.object
        cfg = env.config
        try:
            # 1. fresh object, settled
            obj.spawn(env)
            env.step_seconds(cfg.settle_seconds)
            object_pose = obj.get_pose()
            start_z = object_pose.position[2]

            # 2-4. candidate is in the object frame -> convert to world, then
            # start further back along the approach axis and slide in
            grasp_pose = object_pose.compose(candidate.pose)
            axis = grasp_pose.rotate_vector(gripper.approach_axis_local)
            approach_pose = Pose.from_arrays(
                np.asarray(grasp_pose.position) - axis * cfg.approach_distance,
                grasp_pose.orientation)
            start_pose = Pose.from_arrays(
                np.asarray(approach_pose.position) - axis * 0.05, grasp_pose.orientation)
            gripper.load(env, start_pose)
            env.step_seconds(cfg.open_seconds)
            gripper.move_to(approach_pose, cfg.approach_seconds)
            gripper.move_to(grasp_pose, cfg.advance_seconds)

            # 5. close
            gripper.close()
            env.step_seconds(cfg.close_seconds)

            # 6. measured pose and contacts, before lifting
            relative_pose = gripper.get_pose().relative_to(obj.get_pose())
            contacts = gripper.contact_counts(obj)
            contact_features = gripper.contact_summary(obj).to_columns()

            # 7. lift straight up, then hold; track where the object sits in the hand
            lift_pose = Pose.from_arrays(
                np.asarray(grasp_pose.position) + [0.0, 0.0, cfg.lift_height],
                grasp_pose.orientation)
            gripper.move_to(lift_pose, cfg.lift_seconds)
            held_start = obj.get_pose().relative_to(gripper.get_pose())
            env.step_seconds(cfg.hold_seconds)
            held_end = obj.get_pose().relative_to(gripper.get_pose())

            # 8. label
            rise = obj.height_above_ground() - start_z
            slip = float(np.linalg.norm(np.subtract(held_end.position, held_start.position)))
            success = (gripper.is_touching(obj)
                       and rise > cfg.success_rise_fraction * cfg.lift_height
                       and slip < self.slip_tolerance)
            return GraspResult(gripper=gripper.name, object=obj.name, candidate=candidate,
                               relative_pose=relative_pose, contacts=contacts,
                               contact_features=contact_features,
                               success=bool(success), object_rise=float(rise), slip=slip)
        finally:
            # always clean up, even if something failed, ready for the next grasp
            gripper.remove()
            obj.remove()
