"""Shared helpers for sandbox exercises 3 to 7.

Edit the CONFIG block once you have the joint table from exercise 2.
This is sandbox code: it will be split into proper classes later
(BaseGripper, BaseObject, GraspExecutor, SphereSampler).
"""

import time

import numpy as np
import pybullet as p
import pybullet_data

# =================== CONFIG (edit these) ===================
GRIPPER_URDF = "pr2_gripper.urdf"
OBJECT_URDF = "cube_small.urdf"

# Main finger joints (pr2_gripper: 0 = left_gripper, 2 = right_gripper).
# Open = upper joint limit, closed = lower joint limit, read from the URDF.
# Swap OPEN_AT_UPPER if exercise 3 shows the fingers moving the wrong way.
FINGER_JOINTS = [0, 2]
OPEN_AT_UPPER = True

# Fingertip joints: held still at their starting angle so they don't curl
# in and pinch the cube's edges (the bug from the last run).
TIP_JOINTS = [1, 3]

GRIP_FORCE = 100.0  # N (or Nm for revolute fingers)
CONSTRAINT_FORCE = 2000.0  # how hard the "invisible hand" holds the gripper
FRICTION = 2.0  # lateral friction for fingers and object

# Gripper's own axis that points from the palm towards the fingertips,
# in the gripper base frame. Check it in exercise 4 and fix if needed.
APPROACH_AXIS_LOCAL = np.array([1.0, 0.0, 0.0])

# m, gripper base distance from object centre at grasp pose. The pr2_gripper's
# finger pads sit ~0.29 m out from its base along the approach axis, so this
# puts the pads level with the object centre (0.24-0.31 all work for the cube).
GRASP_OFFSET = 0.29
APPROACH_DISTANCE = 0.50  # m, extra back-off for the approach pose
LIFT_HEIGHT = 0.20  # m
HOLD_SECONDS = 3.0  # brief: held > 3 s counts as success
CLOSE_SECONDS = 2.0  # wait after closing before lifting
LIFT_SECONDS = 3.0  # slow lift so a weak grip isn't jerked loose

TIMESTEP = 1 / 240
# ===========================================================


# ---------- world ----------
def setup_world(gui=True):
    client = p.connect(p.GUI if gui else p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(TIMESTEP)
    p.loadURDF("plane.urdf")
    if gui:
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)  # hide side panels
        p.resetDebugVisualizerCamera(
            cameraDistance=0.5,
            cameraYaw=50,
            cameraPitch=-30,
            cameraTargetPosition=[0, 0, 0.1],
        )
    return client


def step(n, gui=False):
    for _ in range(n):
        p.stepSimulation()
        if gui:
            time.sleep(TIMESTEP)


def seconds_to_steps(seconds):
    return int(round(seconds / TIMESTEP))


def load_object(position=(0, 0, 0.03)):
    obj_id = p.loadURDF(OBJECT_URDF, basePosition=position)
    p.changeDynamics(obj_id, -1, lateralFriction=FRICTION)
    return obj_id


# ---------- gripper ----------
def load_floating_gripper(position, orientation):
    """Load the gripper and pin it to the world with a fixed constraint.

    Moving the constraint (not teleporting) keeps physics consistent.
    """
    gripper_id = p.loadURDF(
        GRIPPER_URDF, basePosition=position, baseOrientation=orientation
    )
    constraint_id = p.createConstraint(
        parentBodyUniqueId=gripper_id,
        parentLinkIndex=-1,
        childBodyUniqueId=-1,  # -1 = the world
        childLinkIndex=-1,
        jointType=p.JOINT_FIXED,
        jointAxis=[0, 0, 0],
        parentFramePosition=[0, 0, 0],
        childFramePosition=position,
        childFrameOrientation=orientation,
    )
    for j in FINGER_JOINTS + TIP_JOINTS:
        p.changeDynamics(gripper_id, j, lateralFriction=FRICTION)
    hold_tips(gripper_id)
    return gripper_id, constraint_id


def finger_targets(gripper_id):
    """{joint: (open_position, closed_position)} from the URDF limits."""
    targets = {}
    for j in FINGER_JOINTS:
        info = p.getJointInfo(gripper_id, j)
        lower, upper = info[8], info[9]
        targets[j] = (upper, lower) if OPEN_AT_UPPER else (lower, upper)
    return targets


def hold_tips(gripper_id):
    """Lock fingertip joints at their current angle."""
    for j in TIP_JOINTS:
        angle = p.getJointState(gripper_id, j)[0]
        p.setJointMotorControl2(
            gripper_id, j, p.POSITION_CONTROL, targetPosition=angle, force=GRIP_FORCE
        )


def set_fingers(gripper_id, open_fingers):
    for j, (open_pos, closed_pos) in finger_targets(gripper_id).items():
        p.setJointMotorControl2(
            gripper_id,
            j,
            p.POSITION_CONTROL,
            targetPosition=open_pos if open_fingers else closed_pos,
            force=GRIP_FORCE,
        )


def move_gripper(constraint_id, start, end, orientation, duration=1.0, gui=False):
    """Move in a straight line by sliding the constraint target each step."""
    n = max(1, seconds_to_steps(duration))
    start, end = np.asarray(start, float), np.asarray(end, float)
    for i in range(1, n + 1):
        pos = start + (end - start) * i / n
        p.changeConstraint(
            constraint_id,
            jointChildPivot=pos.tolist(),
            jointChildFrameOrientation=orientation,
            maxForce=CONSTRAINT_FORCE,
        )
        step(1, gui)


# ---------- maths ----------
def quat_multiply(q1, q2):
    """Hamilton product, PyBullet order [x, y, z, w]."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return [
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ]


def quat_from_axis_angle(axis, angle):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    s = np.sin(angle / 2)
    return [*(axis * s), np.cos(angle / 2)]


def quat_between(a, b):
    """Shortest rotation taking vector a onto vector b."""
    a = np.asarray(a, float) / np.linalg.norm(a)
    b = np.asarray(b, float) / np.linalg.norm(b)
    d = np.dot(a, b)
    if d < -0.999999:  # opposite: rotate 180 deg about any perpendicular axis
        perp = np.cross(a, [1, 0, 0])
        if np.linalg.norm(perp) < 1e-6:
            perp = np.cross(a, [0, 1, 0])
        return quat_from_axis_angle(perp, np.pi)
    c = np.cross(a, b)
    q = np.array([c[0], c[1], c[2], 1.0 + d])
    return (q / np.linalg.norm(q)).tolist()


def orientation_for_approach(direction, roll=0.0):
    """Gripper orientation whose approach axis points along `direction`,
    then rolled by `roll` radians about that axis."""
    align = quat_between(APPROACH_AXIS_LOCAL, direction)
    spin = quat_from_axis_angle(APPROACH_AXIS_LOCAL, roll)
    return quat_multiply(align, spin)


def approach_axis_world(orientation):
    rot = np.array(p.getMatrixFromQuaternion(orientation)).reshape(3, 3)
    return rot @ APPROACH_AXIS_LOCAL


def pose_relative_to(body_pos, body_orn, other_id):
    """Pose of (body_pos, body_orn) expressed in other_id's frame."""
    obj_pos, obj_orn = p.getBasePositionAndOrientation(other_id)
    inv_pos, inv_orn = p.invertTransform(obj_pos, obj_orn)
    return p.multiplyTransforms(inv_pos, inv_orn, body_pos, body_orn)


# ---------- full attempt (used by exercises 6 and 7) ----------
def execute_grasp(obj_id, grasp_pos, grasp_orn, gui=False):
    """Open, go to approach pose, advance, close, lift, hold, label.

    Returns (success, relative_pose) where relative_pose is the gripper pose
    in the object frame measured after closing, before lifting.
    """
    grasp_pos = np.asarray(grasp_pos, float)
    axis = approach_axis_world(grasp_orn)
    approach_pos = grasp_pos - axis * APPROACH_DISTANCE

    gripper_id, cid = load_floating_gripper(approach_pos.tolist(), grasp_orn)
    try:
        set_fingers(gripper_id, open_fingers=True)
        step(seconds_to_steps(0.5), gui)

        move_gripper(cid, approach_pos, grasp_pos, grasp_orn, duration=1.0, gui=gui)

        set_fingers(gripper_id, open_fingers=False)
        step(seconds_to_steps(CLOSE_SECONDS), gui)

        g_pos, g_orn = p.getBasePositionAndOrientation(gripper_id)
        rel_pose = pose_relative_to(g_pos, g_orn, obj_id)
        obj_z_before = p.getBasePositionAndOrientation(obj_id)[0][2]

        lift_end = grasp_pos + np.array([0, 0, LIFT_HEIGHT])
        move_gripper(
            cid, grasp_pos, lift_end, grasp_orn, duration=LIFT_SECONDS, gui=gui
        )
        step(seconds_to_steps(HOLD_SECONDS), gui)

        obj_z_after = p.getBasePositionAndOrientation(obj_id)[0][2]
        touching = len(p.getContactPoints(gripper_id, obj_id)) > 0
        success = touching and (obj_z_after - obj_z_before) > 0.5 * LIFT_HEIGHT
        return success, rel_pose
    finally:
        p.removeConstraint(cid)
        p.removeBody(gripper_id)
