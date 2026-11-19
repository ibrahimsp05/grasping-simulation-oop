"""Exercise 3: open and close the fingers repeatedly.

You're done when the fingers clearly open and close. If they move the wrong
way or only some move, fill in FINGER_TARGETS in common.py.
"""

import pybullet as p

import common as c


def main():
    c.setup_world(gui=True)
    gripper_id = p.loadURDF(c.GRIPPER_URDF, basePosition=[0, 0, 0.5], useFixedBase=True)

    print("Finger targets {joint: (open, closed)}:", c.finger_targets(gripper_id))

    for cycle in range(3):
        print(f"Cycle {cycle + 1}: open")
        c.set_fingers(gripper_id, open_fingers=True)
        c.step(c.seconds_to_steps(1.0), gui=True)

        print(f"Cycle {cycle + 1}: close")
        c.set_fingers(gripper_id, open_fingers=False)
        c.step(c.seconds_to_steps(1.0), gui=True)

        for j in c.finger_targets(gripper_id):
            print(f"   joint {j} position = {p.getJointState(gripper_id, j)[0]:.3f}")

    p.disconnect()


if __name__ == "__main__":
    main()
