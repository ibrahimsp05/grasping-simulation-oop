"""Exercise 4: move the free-floating gripper with a constraint.

Check two things:
1. The gripper glides between waypoints without falling or shaking.
2. The red debug line (APPROACH_AXIS_LOCAL drawn in the world) runs from the
   palm out through the fingertips. If it doesn't, fix APPROACH_AXIS_LOCAL
   in common.py. Every later exercise depends on this.
"""

import numpy as np
import pybullet as p

import common as c


def main():
    c.setup_world(gui=True)

    # Point the fingers straight down
    orn = c.orientation_for_approach([0, 0, -1])
    waypoints = [
        [0.0, 0.0, 0.5],
        [0.3, 0.0, 0.5],
        [0.3, 0.3, 0.4],
        [0.0, 0.0, 0.3],
    ]

    gripper_id, cid = c.load_floating_gripper(waypoints[0], orn)
    c.set_fingers(gripper_id, open_fingers=True)

    for start, end in zip(waypoints, waypoints[1:]):
        c.move_gripper(cid, start, end, orn, duration=1.5, gui=True)

        pos, cur_orn = p.getBasePositionAndOrientation(gripper_id)
        error = np.linalg.norm(np.array(pos) - np.array(end))
        print(f"target {end}  actual {np.round(pos, 3)}  error {error * 1000:.1f} mm")

        axis = c.approach_axis_world(cur_orn)
        p.addUserDebugLine(
            pos, (np.array(pos) + axis * 0.15).tolist(), [1, 0, 0], 3, lifeTime=3
        )
        c.step(c.seconds_to_steps(1.0), gui=True)

    p.disconnect()


if __name__ == "__main__":
    main()
