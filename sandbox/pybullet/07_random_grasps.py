"""Exercise 7: sample grasps on a sphere around the object, run them in DIRECT
mode, save a CSV with relative pose features and the success label last.

This is the whole pipeline in one ugly script. Once it works, it gets split
into the real classes.
"""

import csv
import time

import numpy as np
import pybullet as p

import common as c

N_GRASPS = 10
SEED = 0
GUI = False
NOISE_STD = 0.01  # m, Gaussian noise on the grasp position
OUTPUT_CSV = "sandbox/sandbox_grasps.csv"


def sample_grasp(obj_pos, rng):
    """Direction on the upper hemisphere; gripper approaches along the radius."""
    while True:
        v = rng.normal(size=3)
        v /= np.linalg.norm(v)
        if v[2] > 0.2:  # skip directions that would hit the floor
            break
    grasp_pos = obj_pos + v * c.GRASP_OFFSET + rng.normal(0, NOISE_STD, 3)
    roll = rng.uniform(0, 2 * np.pi)
    orn = c.orientation_for_approach(-v, roll)  # approach axis points at the object
    return grasp_pos, orn


def main():
    rng = np.random.default_rng(SEED)
    c.setup_world(gui=GUI)

    rows = []
    start = time.perf_counter()
    for i in range(N_GRASPS):
        obj_id = c.load_object()
        c.step(c.seconds_to_steps(0.5), GUI)
        obj_pos = np.array(p.getBasePositionAndOrientation(obj_id)[0])

        grasp_pos, orn = sample_grasp(obj_pos, rng)
        success, (rel_pos, rel_orn) = c.execute_grasp(obj_id, grasp_pos, orn, gui=GUI)
        roll, pitch, yaw = p.getEulerFromQuaternion(rel_orn)

        rows.append([*rel_pos, roll, pitch, yaw, int(success)])
        print(f"grasp {i + 1:>3}/{N_GRASPS}: {'SUCCESS' if success else 'fail'}")
        p.removeBody(obj_id)

    p.disconnect()

    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["x", "y", "z", "roll", "pitch", "yaw", "success"])
        writer.writerows(rows)

    n_ok = sum(r[-1] for r in rows)
    print(
        f"\n{n_ok}/{N_GRASPS} successful ({100 * n_ok / N_GRASPS:.0f}%), "
        f"{time.perf_counter() - start:.1f} s, saved to {OUTPUT_CSV}"
    )


if __name__ == "__main__":
    main()
