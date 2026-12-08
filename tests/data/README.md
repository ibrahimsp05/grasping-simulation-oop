# Real simulation samples for the ML tests

Small samples of real PyBullet output, so the tests check that real CSVs load
and train, not only the fake data from `model/ml/synthetic.py`.

- `sim_planned_sample.csv`: 160 grasps (20 successes + 20 failures for each of
  PR2/WSG50 x box/cylinder) from the `pybullet-sim` branch's simulation, sphere
  sampler seeds 1, 101, 201, 301 (one per pair). Pose columns are the planned grasp pose relative
  to the object, recorded before execution.
- `bowen_format_sample.csv`: 40 grasps (5 + 5 per pair) from
  `data/grasps_all_pairs_140.csv` on the `bowen` branch, with its extra columns
  (quaternion, contact counts, slip).
