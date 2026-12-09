Install all libraries with:
pip install -r requirements.txt

PyBullet simulation (model/simulation): see docs/simulation.md
Grasp classifier (model/ml), and how the GUI calls it: see docs/ml.md

Default dataset: Robotiq 2F-85 + Schunk SDH (the Moodle grippers) x cube + cylinder,
140 balanced rows per pair (data/grasps_all_pairs_140.csv). Each row has the planned
candidate pose (planned_x ... planned_yaw), which is what the classifier trains and
predicts on, and the pose measured after the fingers close (x ... yaw).

Regenerate the data and evaluate on a different seed:
python scripts/collect_dataset.py --all-pairs --n 140 --seed 0 --out data/grasps_all_pairs_140.csv
python scripts/evaluate_predictor.py data/grasps_all_pairs_140.csv --out data/evaluation_seed12345.csv
python -m pytest tests          # all tests (ML + simulation)
