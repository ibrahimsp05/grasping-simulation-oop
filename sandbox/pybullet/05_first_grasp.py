"""Exercise 5: one top-down grasp with a hand-picked pose, step by step.

Prints diagnostics at each stage. A good run looks like:
- contacts from links 0 and 2 (the finger pads), normals close to [0, +-1, 0]
- cube tilt near 0 deg at the end
- cube height after lift about LIFT_HEIGHT above where it started
"""

import numpy as np
import pybullet as p
import time
import common as c


def link_name(body_id, link):
    return p.getJointInfo(body_id, link)[12].decode() if link >= 0 else "base"


def print_cube(label, obj_id):
    pos, orn = p.getBasePositionAndOrientation(obj_id)
    tilt = np.degrees(p.getEulerFromQuaternion(orn))
    print(
        f"   {label}: pos {np.round(pos, 3).tolist()}  tilt (deg) {np.round(tilt, 1).tolist()}"
    )


def main():
    c.setup_world(gui=True)
    obj_id = c.load_object()
    print("   cube mass:", p.getDynamicsInfo(obj_id, -1)[0], "kg")
    c.step(c.seconds_to_steps(0.5), gui=True)  # let the cube settle
    time.sleep(2)  # wait for the GUI to catch up
    obj_pos = np.array(p.getBasePositionAndOrientation(obj_id)[0])
    start_z = obj_pos[2]
    print_cube("cube at start", obj_id)

    down = np.array([0, 0, -1.0])
    orn = c.orientation_for_approach(down)
    grasp_pos = obj_pos - down * c.GRASP_OFFSET  # above the cube
    approach_pos = grasp_pos - down * c.APPROACH_DISTANCE  # further above

    print("1. load gripper at approach pose, open fingers")
    gripper_id, cid = c.load_floating_gripper(approach_pos.tolist(), orn)
    print(
        f"   finger targets {{joint: (open, closed)}}: {c.finger_targets(gripper_id)}"
    )
    c.set_fingers(gripper_id, open_fingers=True)
    c.step(c.seconds_to_steps(0.5), gui=True)

    print("2. advance to grasp pose")
    c.move_gripper(cid, approach_pos, grasp_pos, orn, duration=1.0, gui=True)

    print("3. close fingers")
    c.set_fingers(gripper_id, open_fingers=False)
    c.step(c.seconds_to_steps(c.CLOSE_SECONDS), gui=True)
    for cp in p.getContactPoints(gripper_id, obj_id):
        normal = np.round(cp[7], 2).tolist()
        print(
            f"   contact: link {cp[3]} ({link_name(gripper_id, cp[3])}), "
            f"normal on cube {normal}, force {cp[9]:.1f}"
        )
    for j in c.FINGER_JOINTS + c.TIP_JOINTS:
        print(
            f"   joint {j} ({link_name(gripper_id, j)}) angle {p.getJointState(gripper_id, j)[0]:.3f}"
        )

    print("4. lift")
    lift_pos = grasp_pos + np.array([0, 0, c.LIFT_HEIGHT])
    c.move_gripper(cid, grasp_pos, lift_pos, orn, duration=c.LIFT_SECONDS, gui=True)
    print_cube("cube after lift", obj_id)
    g_z = p.getBasePositionAndOrientation(gripper_id)[0][2]
    print(f"   gripper height {g_z:.3f} (target {lift_pos[2]:.3f})")

    print("5. hold")
    c.step(c.seconds_to_steps(c.HOLD_SECONDS), gui=True)
    print_cube("cube after hold", obj_id)

    rise = p.getBasePositionAndOrientation(obj_id)[0][2] - start_z
    held = (
        rise > 0.5 * c.LIFT_HEIGHT and len(p.getContactPoints(gripper_id, obj_id)) > 0
    )
    print(
        f"\nRESULT: {'SUCCESS' if held else 'FAIL'} (cube rose {rise:.3f} m, needs > {0.5 * c.LIFT_HEIGHT:.3f})"
    )

    p.disconnect()


if __name__ == "__main__":
    main()
