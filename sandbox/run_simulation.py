"""Demo: sample grasps, execute them in PyBullet, print the labels.

Run from the repo root (every option is optional; defaults are the settings below):
    python -m sandbox.run_simulation
    python -m sandbox.run_simulation --gui                    # watch (slower, real time)
    python -m sandbox.run_simulation --no-gui                 # headless (fast)
    python -m sandbox.run_simulation --gripper wsg50 --n-grasps 20 --seed 7

Edit the settings below for everything else.
"""

import argparse

import config
from model.simulation.environment import Environment
from model.simulation.grasp_executor import GraspExecutor
from model.simulation.grippers import PR2Gripper, ThreeFingerGripper, WSG50Gripper
from model.simulation.objects import Box, Cylinder  # noqa: F401
from model.simulation.samplers import SphereSampler

# ---------------- settings (defaults for the command-line options) ----------------
GUI = False  # set to True to watch the simulation (slower, real time)
N_GRASPS = 5
SEED = 1
MIN_ELEVATION_DEG = 11.5  # lowest approach angle above horizontal (90 = straight down)
GRIPPER = PR2Gripper() # or ThreeFingerGripper(), or WSG50Gripper()
OBJECT = Box()  # or Cylinder(), or Box(size=(0.04, 0.04, 0.08))
# ----------------------------------------------------------------------------------

# names accepted by --gripper
GRIPPERS = {
    "pr2": PR2Gripper,
    "wsg50": WSG50Gripper,
    "three-finger": ThreeFingerGripper,
}


def parse_args() -> argparse.Namespace:
    default_gripper = next(
        name for name, cls in GRIPPERS.items() if isinstance(GRIPPER, cls)
    )
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--gui",
        action=argparse.BooleanOptionalAction,  # gives --gui and --no-gui
        default=GUI,  # when neither flag is given, use the GUI setting above
        help="show the PyBullet window (slower, real time)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help="random seed: same seed = same grasps (default: %(default)s)",
    )
    parser.add_argument(
        "--n-grasps",
        type=int,
        default=N_GRASPS,
        help="how many grasps to try (default: %(default)s)",
    )
    parser.add_argument(
        "--gripper",
        choices=GRIPPERS,
        default=default_gripper,
        help="which gripper to use (default: %(default)s)",
    )
    args = parser.parse_args()
    if args.n_grasps < 1:
        parser.error("--n-grasps must be at least 1")
    return args


def main(args: argparse.Namespace) -> None:
    gripper = GRIPPERS[args.gripper]()
    sampler = SphereSampler(seed=args.seed, min_elevation_deg=MIN_ELEVATION_DEG)  # INITIALIZE RANDOM GRASPS GENERATOR AROUND THE OBJECT!!
    successes = 0
    print(f"gripper={args.gripper}, seed={args.seed}, n_grasps={args.n_grasps}")

    with Environment(gui=args.gui) as env:
        executor = GraspExecutor(env)
        for i in range(args.n_grasps):
            OBJECT.load()                                       # 1. put the object on the floor
            env.step(config.SETTLE_SECONDS)                     # 2. wait for it to settle
            grasp = sampler.sample(1, OBJECT, gripper)[0]       # 3. pick a random grasp pose
            result = executor.execute(gripper, OBJECT, grasp)   # 4. try it

            OBJECT.remove()
            successes += result.success
            print(
                f"grasp {i + 1}/{args.n_grasps}: "
                f"{'SUCCESS' if result.success else 'fail'}"
            )

    print(f"{successes}/{args.n_grasps} successful")


if __name__ == "__main__":
    main(parse_args())
