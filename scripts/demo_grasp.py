"""Open the PyBullet GUI and play grasps, drawing the approach axis of each one
(green = success, red = failure) with a label naming the pair and the outcome.

The simulation holds one gripper and one object at a time: every grasp spawns
a fresh object, runs open -> approach -> close -> lift -> hold, then removes
both. Use --all-pairs to step through every dataset combination (Robotiq 2F-85
and Schunk SDH x cube and cylinder) in one window.

Random grasps from the sampler succeed only about 5-15% of the time, so a few
random ones are usually all misses (the hand closes on air or knocks the
object, then lifts empty). By default the demo therefore screens candidates
headless first and plays a mix of grasps it knows succeed and fail
(--pick mixed). The physics is deterministic, so they replay the same way in
the GUI. Use --pick random for plain random samples, --pick success for
successes only.

    python scripts/demo_grasp.py                                  # robotiq + cube
    python scripts/demo_grasp.py --gripper sdh --object cylinder --n 4
    python scripts/demo_grasp.py --all-pairs --n 2                # all 4 pairs
    python scripts/demo_grasp.py --all-pairs --pick random --speed 1
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.simulation import (GraspCandidate, GraspExecutor, SimulationEnvironment,  # noqa: E402
                              SimulationService)
from model.simulation.simulation_service import (DATASET_GRIPPERS,  # noqa: E402
                                                 DATASET_OBJECTS)


def choose_candidates(service: SimulationService, gripper: str, obj: str, n: int, seed: int,
                      pick: str, screen: int) -> list[GraspCandidate]:
    """n candidates to show. 'random' takes the first n samples; 'success' and
    'mixed' run up to `screen` samples headless and keep known outcomes."""
    if pick == "random":
        return service.sample_candidates(gripper, obj, n, seed=seed)
    candidates = service.sample_candidates(gripper, obj, screen, seed=seed)
    results = service.execute_candidates(gripper, obj, candidates)
    good = [c for c, r in zip(candidates, results) if r.success]
    bad = [c for c, r in zip(candidates, results) if not r.success]
    wanted = n if pick == "success" else (n + 1) // 2
    good = good[:wanted]
    if len(good) < wanted:
        print(f"  (only {len(good)} successes in {screen} screened samples)")
    if pick == "success":
        return good
    # mixed: success, failure, success, failure, ...
    bad = bad[:n - len(good)]
    chosen = []
    for i in range(max(len(good), len(bad))):
        chosen += good[i:i + 1] + bad[i:i + 1]
    return chosen


def play_pair(env: SimulationEnvironment, service: SimulationService, gripper_name: str,
              object_name: str, candidates: list[GraspCandidate], pause: float) -> list[bool]:
    """Run the given grasps of one gripper/object pair in an open environment."""
    gripper, obj = service.make_gripper(gripper_name), service.make_object(object_name)
    executor = GraspExecutor(env, gripper, obj)
    label = env.draw_text(f"{gripper_name} + {object_name}")
    outcomes = []
    for i, c in enumerate(candidates, 1):
        env.draw_text(f"{gripper_name} + {object_name}: grasp {i}/{len(candidates)}",
                      replace_id=label)
        result = executor.execute(c)
        start = np.asarray(c.pose.position)
        end = start + np.asarray(c.approach_direction) * 0.1
        env.draw_line(start, end, (0, 1, 0) if result.success else (1, 0, 0), 3)
        verdict = "SUCCESS (lifted and held)" if result.success else "fail (not held)"
        env.draw_text(f"{gripper_name} + {object_name}: grasp {i} {verdict}",
                      colour=(0, 0.6, 0) if result.success else (0.8, 0, 0), replace_id=label)
        print(f"grasp {i}/{len(candidates)}: {verdict}"
              f"  rise={result.object_rise:.3f} m  contacts={result.contacts}")
        outcomes.append(result.success)
        if env.gui:
            time.sleep(pause)
    return outcomes


def main(argv=None) -> int:
    service = SimulationService()
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gripper", choices=service.available_grippers(), default="robotiq")
    ap.add_argument("--object", choices=service.available_objects(), default="cube")
    ap.add_argument("--all-pairs", action="store_true",
                    help="play every dataset gripper x object pair in turn")
    ap.add_argument("--n", type=int, default=4, help="grasps per pair")
    ap.add_argument("--pick", choices=("mixed", "success", "random"), default="mixed",
                    help="which grasps to show (default: half known successes)")
    ap.add_argument("--screen", type=int, default=150,
                    help="samples tried headless per pair to find successes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--speed", type=float, default=0.5,
                    help="GUI playback speed, 1 = real time (physics unchanged)")
    ap.add_argument("--pause", type=float, default=1.0, help="seconds between grasps")
    ap.add_argument("--no-gui", action="store_true", help="run headless (for testing)")
    args = ap.parse_args(argv)

    pairs = ([(g, o) for g in DATASET_GRIPPERS for o in DATASET_OBJECTS] if args.all_pairs
             else [(args.gripper, args.object)])
    plan = []
    for g, o in pairs:
        print(f"choosing {args.pick} grasps for {g} + {o} ...")
        plan.append((g, o, choose_candidates(service, g, o, args.n, args.seed,
                                             args.pick, args.screen)))

    with SimulationEnvironment(gui=not args.no_gui, playback_speed=args.speed) as env:
        for gripper_name, object_name, candidates in plan:
            env.reset()   # clears the previous pair's lines and labels
            print(f"\n=== {gripper_name} + {object_name} ===")
            play_pair(env, service, gripper_name, object_name, candidates, args.pause)
        if env.gui:
            try:
                input("\nDone. Press Enter to close the window.")
            except EOFError:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
