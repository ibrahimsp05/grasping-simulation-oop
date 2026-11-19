"""Exercise 6: same grasp, but labelled automatically, plus a deliberate failure.

You're done when the good pose prints SUCCESS and the bad pose prints FAIL.
If both say the same thing, the success rule in common.execute_grasp is wrong.
"""

import numpy as np
import pybullet as p

import common as c


def try_pose(name, offset_xy, gui=True):
    obj_id = c.load_object()
    c.step(c.seconds_to_steps(0.5), gui)

    obj_pos = np.array(p.getBasePositionAndOrientation(obj_id)[0])
    down = np.array([0, 0, -1.0])
    grasp_pos = obj_pos - down * c.GRASP_OFFSET + np.array([*offset_xy, 0])
    orn = c.orientation_for_approach(down)

    success, (rel_pos, rel_orn) = c.execute_grasp(obj_id, grasp_pos, orn, gui=gui)
    print(
        f"{name:<10} {'SUCCESS' if success else 'FAIL':<8} rel_pos={np.round(rel_pos, 3)}"
    )
    p.removeBody(obj_id)


def main():
    c.setup_world(gui=True)
    try_pose("centred", (0.0, 0.0))
    try_pose("off-side", (0.08, 0.0))  # misses the cube on purpose
    p.disconnect()


if __name__ == "__main__":
    main()
