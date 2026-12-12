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
```
