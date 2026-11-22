"""Demo: sample grasps, execute them in PyBullet, print the labels.

Run from the repo root:
    python -m sandbox.run_simulation

Edit the settings below. Set GUI = True to watch (slower, real time).
"""

import config
from model.simulation.environment import Environment
from model.simulation.grasp_executor import GraspExecutor
from model.simulation.grippers import (  # noqa: F401 (unused ones are for switching)
    PR2Gripper,
    ThreeFingerGripper,
    WSG50Gripper,
)
from model.simulation.objects import Box, Cylinder  # noqa: F401
from model.simulation.samplers import SphereSampler

# ---------------- settings ----------------
GUI = False  # set to True to watch the simulation (slower, real time)
N_GRASPS = 5
SEED = 0
GRIPPER = ThreeFingerGripper() #or PR2Gripper(), or WSG50Gripper()
OBJECT = Box()  # or Cylinder(), or Box(size=(0.04, 0.04, 0.08))
# ------------------------------------------


def main() -> None:
    sampler = SphereSampler(seed=SEED)  # INITIALIZE RANDOM GRASPS GENERATOR AROUND THE OBJECT!!
    successes = 0

    with Environment(gui=GUI) as env:
        executor = GraspExecutor(env)
        for i in range(N_GRASPS):
            OBJECT.load()                                       # 1. put the object on the floor
            env.step(config.SETTLE_SECONDS)                     # 2. wait for it to settle 
            grasp = sampler.sample(1, OBJECT, GRIPPER)[0]       # 3. pick a random grasp pose
            result = executor.execute(GRIPPER, OBJECT, grasp)   # 4. try it

            OBJECT.remove()
            successes += result.success
            print(
                f"grasp {i + 1}/{N_GRASPS}: {'SUCCESS' if result.success else 'fail'}"
            )

    print(f"{successes}/{N_GRASPS} successful")


if __name__ == "__main__":
    main()
