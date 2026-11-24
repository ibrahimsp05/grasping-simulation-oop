"""Open the PyBullet GUI and play a few sampled grasps, drawing the approach
axis of each candidate (green = success, red = failure).

The simulation holds one gripper and one object at a time: every grasp spawns
a fresh object, runs open -> approach -> close -> lift -> hold, then removes
both. So one run of a single pair shows the same hand and object over and
over. Use --all-pairs to step through every dataset combination (Robotiq 2F-85
and Schunk SDH x cube and cylinder) in one window.

    python scripts/demo_grasp.py                                  # robotiq + cube
    python scripts/demo_grasp.py --gripper sdh --object cylinder --n 5
    python scripts/demo_grasp.py --all-pairs --n 3                # all 4 pairs
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.simulation import GraspExecutor, SimulationEnvironment, SimulationService  # noqa: E402
from model.simulation.simulation_service import (DATASET_GRIPPERS,  # noqa: E402
                                                 DATASET_OBJECTS)


def play_pair(env: SimulationEnvironment, service: SimulationService, gripper_name: str,
              object_name: str, n: int, seed: int) -> list[bool]:
    """Run n sampled grasps of one gripper/object pair in an open environment."""
    print(f"\n=== {gripper_name} + {object_name} ===")
    candidates = service.sample_candidates(gripper_name, object_name, n, seed=seed)
    gripper, obj = service.make_gripper(gripper_name), service.make_object(object_name)
    executor = GraspExecutor(env, gripper, obj)
    outcomes = []
    for i, c in enumerate(candidates, 1):
        result = executor.execute(c)
        start = np.asarray(c.pose.position)
        end = start + np.asarray(c.approach_direction) * 0.1
        env.draw_line(start, end, (0, 1, 0) if result.success else (1, 0, 0), 3)
        print(f"grasp {i}/{n}: {'SUCCESS' if result.success else 'fail'}"
              f"  rise={result.object_rise:.3f} m  contacts={result.contacts}")
        outcomes.append(result.success)
    return outcomes


def main(argv=None) -> int:
    service = SimulationService()
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gripper", choices=service.available_grippers(), default="robotiq")
    ap.add_argument("--object", choices=service.available_objects(), default="cube")
    ap.add_argument("--all-pairs", action="store_true",
                    help="play every dataset gripper x object pair in turn")
    ap.add_argument("--n", type=int, default=5, help="grasps per pair")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-gui", action="store_true", help="run headless (for testing)")
    args = ap.parse_args(argv)

    pairs = ([(g, o) for g in DATASET_GRIPPERS for o in DATASET_OBJECTS] if args.all_pairs
             else [(args.gripper, args.object)])
    with SimulationEnvironment(gui=not args.no_gui) as env:
        for gripper_name, object_name in pairs:
            env.reset()   # clears the previous pair's approach lines
            play_pair(env, service, gripper_name, object_name, args.n, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
