# Robotic Grasp Planner (COMP0213 — OOP for Robotics and AI)

Desktop PyQt6 application built with a strict **Model–View–Controller (MVC)** architecture integrating **PyBullet** robotic grasp simulation and **scikit-learn** grasp-success classification.

## Installation

```bash
pip install -r requirements.txt
```

## Running the GUI

```bash
python main.py
```

- On first launch (when `storage/users.csv` has no administrator), an **Initial Administrator Setup** dialog prompts you to create the admin account.
- Accessibility options are available from the **View** menu at any time:
  - **High Contrast Mode** (`Ctrl+Shift+H`)
  - **Large Text Mode** (`Ctrl+Shift+L`)

## Sharing, Merging & Audit Log

- Every dataset and model has an owner. On **Sharing & Merge** an owner can share a dataset or model with another user as **Read-only** (view, train, test, use as a merge source) or **Can edit** (also add/delete rows, rename, edit model notes). Only the owner or an admin can delete, share or revoke. Bundled `data/*.csv` files are readable by everyone.
- Datasets you can read can be **merged** into a new dataset you own, or into one you can edit. You can drop duplicates and rebalance classes per gripper/object pair. A `source_dataset` column records where each row came from.
- Every action is recorded in the **Audit Log**, including refused attempts, which show as `DENIED`. You see your own actions and everything done to resources you own; admins see everything.
- Permissions are enforced in the Model layer (`model/sharing_service.py`). The GUI only greys out buttons as a hint.
- On first start after upgrading, old `storage/grasps.csv` rows are moved into one dataset per user, and the file is renamed `grasps.legacy.csv`.

## Architecture & Documentation

- Project layout: see `project-structure.txt`
- PyBullet simulation (`model/simulation`): see `docs/simulation.md`
- Grasp classifier (`model/ml`) and evaluation API: see `docs/ml.md`

## Default Dataset

`data/grasps_all_pairs_140.csv` contains 140 balanced rows per `(gripper, object)` pair (560 rows total) across **Robotiq 2F-85** and **Schunk SDH** × **Cube** and **Cylinder**. Each row records the planned candidate pose (`planned_x` … `planned_yaw`, `planned_qx` … `planned_qw`) used for pre-grasp classification, the post-close measured pose (`x` … `yaw`), and per-finger contact features.

## CLI Scripts & Tests

Regenerate the dataset or run offline evaluation on an unseen seed:

```bash
python scripts/collect_dataset.py --all-pairs --n 140 --seed 0 --out data/grasps_all_pairs_140.csv
python scripts/evaluate_predictor.py data/grasps_all_pairs_140.csv --out data/evaluation_seed12345.csv
```

Run the test suite:

```bash
python -m pytest tests                     # all tests (GUI services + ML + simulation)
python -m pytest tests/test_gui_services.py # persistence, auth/RBAC, ownership, reports
python -m pytest tests/test_sharing.py      # sharing permissions, merging, audit visibility, migration
```
