"""Test 1: load a plane and a cube, watch the cube fall and settle."""

import time

import pybullet as p
import pybullet_data

# ---- Switches for the variations ----
USE_GUI = True  # False = DIRECT mode (no window, much faster)
FIXED_CUBE = False  # True = cube is welded in place and won't fall
NUM_STEPS = 2400  # 2400 steps at 240 Hz = 10 simulated seconds
TIMESTEP = 1 / 240


def main():
    client = p.connect(p.GUI if USE_GUI else p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(TIMESTEP)

    plane_id = p.loadURDF("plane.urdf")
    cube_id = p.loadURDF(
        "cube_small.urdf",
        basePosition=[0, 0, 0.5],
        useFixedBase=FIXED_CUBE,
    )

    pos, orn = p.getBasePositionAndOrientation(cube_id)
    print(f"Start: position={pos}, orientation={orn}")

    start = time.perf_counter()
    for _ in range(NUM_STEPS):
        p.stepSimulation()
        if USE_GUI:
            time.sleep(TIMESTEP)  # only slow down when there's something to watch
    elapsed = time.perf_counter() - start

    pos, orn = p.getBasePositionAndOrientation(cube_id)
    print(f"End:   position={pos}, orientation={orn}")
    print(
        f"{NUM_STEPS} steps took {elapsed:.2f} s in {'GUI' if USE_GUI else 'DIRECT'} mode"
    )

    p.disconnect(client)


if __name__ == "__main__":
    main()
