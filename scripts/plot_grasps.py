"""Plot sampled grasp approach vectors around the object, coloured by outcome
(like Figure 1, right, in the brief). Reads a CSV made by collect_dataset.py.

    python scripts/plot_grasps.py storage/grasps_robotiq_cube_140.csv --out docs/grasps.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pybullet as p  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.simulation import GraspDataset  # noqa: E402
from model.simulation.grippers import GRIPPERS  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv", type=Path)
    ap.add_argument("--out", type=Path, default=Path("grasps.png"))
    args = ap.parse_args(argv)

    frame = GraspDataset.from_csv(args.csv).frame
    # plot the planned candidate poses (older CSVs only have the measured ones)
    pre = "planned_" if "planned_x" in frame.columns else ""
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(projection="3d")
    for success, colour, label in ((1, "tab:green", "Success"), (0, "tab:red", "Failure")):
        rows = frame[frame.success == success]
        if rows.empty:
            continue
        axes = []
        for _, r in rows.iterrows():
            rot = np.array(p.getMatrixFromQuaternion([r[pre + 'qx'], r[pre + 'qy'], r[pre + 'qz'], r[pre + 'qw']])).reshape(3, 3)
            axes.append(rot @ np.asarray(GRIPPERS[r.gripper].approach_axis_local))
        axes = np.array(axes)
        ax.quiver(rows[pre + 'x'], rows[pre + 'y'], rows[pre + 'z'], axes[:, 0], axes[:, 1], axes[:, 2],
                  length=0.05, color=colour, label=label, linewidth=0.8)
    ax.scatter([0], [0], [0], color="tab:blue", s=60, label="Object")
    ax.set_xlabel("x (m)"), ax.set_ylabel("y (m)"), ax.set_zlabel("z (m)")
    ax.set_title(f"Planned grasp poses relative to the object ({len(frame)} samples)")
    ax.legend()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
