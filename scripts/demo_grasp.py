"""Open the PyBullet GUI and play a few sampled grasps for a gripper/object pair,
drawing the approach axis of each candidate (green = success, red = failure).

    python scripts/demo_grasp.py --gripper sdh --object cylinder --n 5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.simulation import GraspExecutor, SimulationEnvironment, SimulationService  # noqa: E402


def main(argv=None) -> int:
    service = SimulationService()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gripper", choices=service.available_grippers(), default="robotiq")
    ap.add_argument("--object", choices=service.available_objects(), default="cube")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    candidates = service.sample_candidates(args.gripper, args.object, args.n, seed=args.seed)
    gripper, obj = service.make_gripper(args.gripper), service.make_object(args.object)
    with SimulationEnvironment(gui=True) as env:
        executor = GraspExecutor(env, gripper, obj)
        for i, c in enumerate(candidates, 1):
            result = executor.execute(c)
            start = np.asarray(c.pose.position)
            end = start + np.asarray(c.approach_direction) * 0.1
            env.draw_line(start, end, (0, 1, 0) if result.success else (1, 0, 0), 3)
            print(f"grasp {i}/{args.n}: {'SUCCESS' if result.success else 'fail'}"
                  f"  rise={result.object_rise:.3f} m  contacts={result.contacts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
