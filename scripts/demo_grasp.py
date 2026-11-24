"""Watch grasps in the PyBullet GUI (green line = success, red = failure).

Random grasps succeed only ~5-15% of the time, so by default the demo first
tries candidates headless and shows a mix of known successes and failures.
The physics is deterministic, so they replay the same way in the window.

    python scripts/demo_grasp.py                         # robotiq + cube
    python scripts/demo_grasp.py --gripper sdh --object cylinder
    python scripts/demo_grasp.py --all-pairs             # all 4 pairs
    python scripts/demo_grasp.py --random                # plain random grasps
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.simulation import (DATASET_GRIPPERS, DATASET_OBJECTS, GraspExecutor,  # noqa: E402
                              SimulationEnvironment, SimulationService)


def pick_candidates(service, gripper, obj, n, seed, random_only):
    """n candidates to show: alternating known successes and failures."""
    candidates = service.sample_candidates(gripper, obj, n if random_only else 300, seed)
    if random_only:
        return candidates
    good, bad = [], []
    with SimulationEnvironment(gui=False) as env:     # headless trial runs
        executor = GraspExecutor(env, service.make_gripper(gripper), service.make_object(obj))
        for c in candidates:
            (good if executor.execute(c).success else bad).append(c)
            if len(good) >= (n + 1) // 2 and len(bad) >= n // 2:
                break
    mixed = [c for pair in zip(good, bad) for c in pair]   # success, fail, success, ...
    return (mixed + good[len(mixed) // 2:])[:n]


def main(argv=None) -> int:
    service = SimulationService()
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gripper", choices=service.available_grippers(), default="robotiq")
    ap.add_argument("--object", choices=service.available_objects(), default="cube")
    ap.add_argument("--all-pairs", action="store_true", help="show every gripper x object")
    ap.add_argument("--n", type=int, default=4, help="grasps per pair")
    ap.add_argument("--random", action="store_true", help="show random grasps, unfiltered")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-gui", action="store_true", help="run headless (for testing)")
    args = ap.parse_args(argv)

    pairs = ([(g, o) for g in DATASET_GRIPPERS for o in DATASET_OBJECTS] if args.all_pairs
             else [(args.gripper, args.object)])
    print("choosing grasps to show (headless, a few seconds) ...")
    plan = [(g, o, pick_candidates(service, g, o, args.n, args.seed, args.random))
            for g, o in pairs]

    if not args.no_gui:
        print("opening the PyBullet window (on macOS it may open behind other windows)")
    with SimulationEnvironment(gui=not args.no_gui) as env:
        for gripper, obj, candidates in plan:
            env.reset()
            print(f"\n=== {gripper} + {obj} ===")
            executor = GraspExecutor(env, service.make_gripper(gripper), service.make_object(obj))
            for i, c in enumerate(candidates, 1):
                env.draw_text(f"{gripper} + {obj}: grasp {i}/{len(candidates)}")
                result = executor.execute(c)
                verdict = "SUCCESS (lifted and held)" if result.success else "fail (not held)"
                colour = (0, 0.6, 0) if result.success else (0.8, 0, 0)
                env.draw_text(f"{gripper} + {obj}: grasp {i} {verdict}", colour)
                start = np.asarray(c.pose.position)
                env.draw_line(start, start + np.asarray(c.approach_direction) * 0.1, colour, 3)
                env.step_seconds(1.0)   # pause so the result can be read
                print(f"grasp {i}: {verdict}  rise={result.object_rise:.3f} m")
        if env.gui:
            input("\nDone. Press Enter to close the window.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
