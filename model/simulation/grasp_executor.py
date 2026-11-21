"""Runs one grasp attempt and labels it.

Procedure (from the brief):
    1. spawn the object and let it settle
    2. load the gripper behind the approach pose and open the fingers
    3. move to the approach pose (planned orientation, backed off along the axis)
    4. advance along the approach axis to the grasp pose
    5. close the fingers
    6. record the gripper pose relative to the object (before lifting)
    7. lift to the specified height and hold
    8. success = object rose, is still touching the hand, and did not slip
"""

from __future__ import annotations

import numpy as np

from .environment import SimulationEnvironment
from .geometry import Pose
from .grasp_types import GraspCandidate, GraspResult
from .grippers.base_gripper import BaseGripper
from .objects.base_object import BaseObject


class GraspExecutor:
    """Executes GraspCandidates for one gripper/object pair in an environment."""

    #: object may drift this far (m) relative to the hand during the hold
    slip_tolerance = 0.02

    def __init__(self, env: SimulationEnvironment, gripper: BaseGripper, obj: BaseObject):
        self._env = env
        self._gripper = gripper
        self._object = obj

    @property
    def gripper(self) -> BaseGripper:
        return self._gripper

    @property
    def object(self) -> BaseObject:
        return self._object

    def world_pose(self, candidate: GraspCandidate, object_pose: Pose) -> Pose:
        """Candidate base pose (object frame) -> world frame."""
        return object_pose.compose(candidate.pose)

    def execute(self, candidate: GraspCandidate) -> GraspResult:
        env, gripper, obj = self._env, self._gripper, self._object
        cfg = env.config
        try:
            # 1. fresh object, settled
            obj.spawn(env)
            env.step_seconds(cfg.settle_seconds)
            object_pose = obj.get_pose()
            start_z = object_pose.position[2]

            # 2-4. open, approach pose, advance
            grasp_pose = self.world_pose(candidate, object_pose)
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

            # 6. features, measured before lifting
            relative_pose = gripper.get_pose().relative_to(obj.get_pose())
            contacts = gripper.contact_counts(obj)

            # 7. lift and hold
            lift_pose = Pose.from_arrays(
                np.asarray(grasp_pose.position) + np.array([0.0, 0.0, cfg.lift_height]),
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
            sim_seconds = (cfg.settle_seconds + cfg.open_seconds + cfg.approach_seconds
                           + cfg.advance_seconds + cfg.close_seconds + cfg.lift_seconds
                           + cfg.hold_seconds)
            return GraspResult(gripper=gripper.name, object=obj.name, candidate=candidate,
                               relative_pose=relative_pose, contacts=contacts,
                               success=bool(success), object_rise=float(rise), slip=slip,
                               sim_seconds=sim_seconds)
        finally:
            gripper.remove()
            obj.remove()
