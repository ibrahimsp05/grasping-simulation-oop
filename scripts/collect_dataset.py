"""Command-line data collection (no GUI needed).

Examples (run from the repository root):
    python scripts/collect_dataset.py --gripper robotiq --object cube --n 140
    python scripts/collect_dataset.py --all-pairs --n 140 --out storage/grasps_all.csv
    python scripts/collect_dataset.py --gripper sdh --object cylinder --n 10 --gui
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.simulation import (CollectionProgress, SimulationError, SimulationRequest,  # noqa: E402
                              SimulationService)


def print_progress(p: CollectionProgress) -> None:
    bar = "#" * int(30 * p.fraction_done)
    print(f"\r[{bar:<30}] attempts {p.attempts:4d}  ok {p.successes:4d}  fail {p.failures:4d}"
          f"  {p.elapsed_seconds:6.1f}s", end="", flush=True)


def main(argv=None) -> int:
    service = SimulationService()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gripper", choices=service.available_grippers(), default="robotiq")
    ap.add_argument("--object", choices=service.available_objects(), default="cube")
    ap.add_argument("--all-pairs", action="store_true", help="every gripper x object combination")
    ap.add_argument("--n", type=int, default=140, help="rows per gripper/object pair")
    ap.add_argument("--unbalanced", action="store_true", help="exactly n attempts, no balancing")
    ap.add_argument("--seed", type=int, default=0,
                    help="sampler seed, saved in the CSV's seed column")
    ap.add_argument("--gui", action="store_true", help="watch the grasps (slow)")
    ap.add_argument("--out", type=Path, default=None, help="CSV path (default storage/...)")
    args = ap.parse_args(argv)

    try:
        if args.all_pairs:
            dataset = service.run_all_pairs(args.n, seed=args.seed, on_progress=print_progress)
            default_name = f"grasps_all_pairs_{args.n}.csv"
        else:
            request = SimulationRequest(args.gripper, args.object, n_grasps=args.n,
                                        balanced=not args.unbalanced, seed=args.seed, gui=args.gui)
            dataset = service.run_collection(request, on_progress=print_progress)
            default_name = f"grasps_{args.gripper}_{args.object}_{args.n}.csv"
    except SimulationError as exc:
        print(f"\nerror: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\ncancelled", file=sys.stderr)
        return 130

    out = dataset.save_csv(args.out or Path("storage") / default_name)
    print(f"\n{dataset}  ->  {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
