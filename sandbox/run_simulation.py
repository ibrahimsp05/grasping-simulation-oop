"""Demo: sample grasps, execute them in PyBullet, print the labels.

Run from the repo root:
    python -m sandbox.run_simulation            # uses the GUI setting below
    python -m sandbox.run_simulation --gui      # watch it (slower, real time)
    python -m sandbox.run_simulation --no-gui   # headless (fast)

Edit the settings below for everything else.
"""

import argparse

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
SEED = 1
MIN_ELEVATION_DEG = 11.5  # lowest approach angle above horizontal (90 = straight down)
GRIPPER = PR2Gripper() # or ThreeFingerGripper(), or WSG50Gripper()
OBJECT = Box()  # or Cylinder(), or Box(size=(0.04, 0.04, 0.08))
# ------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--gui",
        action=argparse.BooleanOptionalAction,  # gives --gui and --no-gui
        default=GUI,  # when neither flag is given, use the GUI setting above
        help="show the PyBullet window (slower, real time)",
    )
    return parser.parse_args()


def main(gui: bool) -> None:
    sampler = SphereSampler(seed=SEED, min_elevation_deg=MIN_ELEVATION_DEG)  # INITIALIZE RANDOM GRASPS GENERATOR AROUND THE OBJECT!!
    successes = 0

    with Environment(gui=gui) as env:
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
    main(parse_args().gui)
