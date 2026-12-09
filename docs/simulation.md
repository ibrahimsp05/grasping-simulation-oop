# PyBullet grasp simulation (`model/simulation`)

This package is the PyBullet part of the coursework: it samples grasp
candidates around an object, executes each one in simulation, labels it
success/failure and returns a balanced pandas dataset for the classifier.
It lives in the **Model** layer and has no PyQt imports, so the GUI and the
ML code only see plain Python objects and DataFrames.

## Quick start

```bash
pip install -r requirements.txt
python scripts/collect_dataset.py --gripper robotiq --object cube --n 140  # balanced, 70 + 70
python scripts/collect_dataset.py --all-pairs --n 140 --seed 0 --out data/grasps_all_pairs_140.csv
python scripts/demo_grasp.py --gripper sdh --object cylinder --n 5      # watch it in the GUI
python scripts/demo_grasp.py --all-pairs                              # GUI, all 4 pairs, half known successes
python scripts/plot_grasps.py data/grasps_all_pairs_140.csv --out docs/grasps.png
python scripts/evaluate_predictor.py data/grasps_all_pairs_140.csv      # test phase, new seed
python -m pytest tests/simulation
```

`data/grasps_all_pairs_140.csv` is a ready-made dataset: 140 balanced rows for
each of Robotiq/cube, Robotiq/cylinder, SDH/cube and SDH/cylinder (560 rows),
generated with `--all-pairs --n 140 --seed 0`. Both hands are the Moodle
models (Robotiq 2F-85 and Schunk SDH).

## Planned pose vs. measured pose

Every row stores the gripper base pose relative to the object twice:

| Columns | What it is | Use |
|---|---|---|
| `planned_x, planned_y, planned_z, planned_roll, planned_pitch, planned_yaw` (+ `planned_qx..planned_qw`) | the candidate pose the sampler planned, before anything moves | **classifier input** |
| `x, y, z, roll, pitch, yaw` (+ `qx..qw`) | `gripper.get_pose()` after the fingers close, before lifting | analysis only |

The test phase predicts a new grasp from its planned pose, before it is
executed, so a classifier trained on the measured post-close pose would see
different inputs at test time. `training_frame()` therefore defaults to
`PLANNED_POSE_FEATURES_6D`, `SimulationService.candidate_features()` returns
columns with the same `planned_*` names, and `evaluate_predictor` (and
`scripts/evaluate_predictor.py`) train and predict on them.

## Contact columns (position, normal, friction)

After the fingers close, before lifting (the same moment as the measured
pose), every row also records what each finger is touching, from
`p.getContactPoints(gripper, object)`. The code is in `contacts.py`
(`ContactPoint`, `ContactSummary`) and the column names are in
`CONTACT_FEATURES`.

* Positions and normals are in the **object frame**, like the pose columns.
* The normal is the object's **outward surface normal** at the contact
  (PyBullet's `contactNormalOnB`, with the object as body B).
* `mu` is the friction coefficient Bullet uses for the contact: gripper link
  friction x object friction. With the current settings that is 1.5 x 1.0 =
  1.5 for the Robotiq (`finger_friction = 1.5`) and 1.0 x 1.0 = 1.0 for the SDH.
* Forces are in newtons. Friction force = size of the two sideways friction
  components together.

Finger slots `f0_`, `f1_`, `f2_` follow the hand's `finger_links` order
(Robotiq: left, right; SDH: finger_1, finger_2, thumb). The Robotiq has no
third finger, so its `f2_*` columns are always 0, and both hands give the
same columns. A finger that touches nothing also has all zeros; `contacts_*`
tells "no contact" apart from a real zero.

| Column | Meaning |
|---|---|
| `f{i}_px f{i}_py f{i}_pz` | mean contact position of finger i (m) |
| `f{i}_nx f{i}_ny f{i}_nz` | mean contact normal of finger i (unit vector) |
| `f{i}_normal_force`, `f{i}_friction_force` | summed over finger i's contact points (N) |
| `f{i}_mu` | friction coefficient at finger i |
| `n_contact_points` | finger contact points (palm contacts not counted) |
| `contact_cx contact_cy contact_cz` | mean of the fingers' contact positions |
| `contact_spread` | largest distance between two fingers' contacts (m) |
| `normal_opposition` | length of the mean finger normal: 0 = squeezed from opposite sides, 1 = pushed from one side |
| `total_normal_force`, `total_friction_force` | sums over finger contacts (N) |
| `mean_mu` | mean friction coefficient |
| `friction_utilisation` | total friction / (mean_mu x total normal force); near 1 = about to slip |
| `n_palm_contact_points`, `palm_normal_force` | contacts on links that are not fingers (palm/base), and their summed normal force (N) |

**One averaged contact per finger.** PyBullet can report several contact
points per finger (`contacts_*` gives how many). The `f{i}_*` columns are NOT
one row per point: position and normal are averaged over the finger's points,
and forces are summed. The summary columns (`n_contact_points`,
`contact_c*`, `contact_spread`, `normal_opposition`, totals) count finger
contacts only; palm/base contacts are kept apart in `n_palm_contact_points`
and `palm_normal_force`. Analysis that used every raw contact point
(including the palm) can therefore give slightly different numbers when it
switches to these columns; `n_contact_points + n_palm_contact_points` is the
total number of raw points.

These are **measured** values, only known after the hand has closed, so they
are not part of the default classifier input (`training_frame()` still uses
the planned pose). Use them for analysis or as extra features, e.g.
`dataset.training_frame(POSE_FEATURES_6D + CONTACT_FEATURES)`. At that moment
the SDH fingers are often only just touching, so some rows have contact
points with zero force.

## Seeds: training data vs. test phase

Every generated row records the sampler seed that produced it in a `seed`
column. It sits with the other metadata (after the pose features and contacts,
before `success`), so the pose features stay first and `success` stays last;
`training_frame()` and the ML code never use it as a feature. A single
`run_collection` uses `SimulationRequest.seed`; `run_all_pairs(seed=s)` gives
each pair its own seed `s + 100*gripper_index + object_index`, so the bundled
CSV contains seeds 0 (Robotiq/cube), 1 (Robotiq/cylinder), 100 (SDH/cube) and
101 (SDH/cylinder). An unseeded run leaves the column empty.

The test phase must use grasps the classifier has never seen. The sampler is
deterministic for a given seed, so evaluating with a training seed would just
replay training poses. `evaluate_predictor` therefore:

* defaults to `DEFAULT_EVALUATION_SEED = 12345` (training defaults to 0), and
  with `training_seeds=` (a `GraspDataset` or a list of ints) picks the next
  free seed if 12345 was used for training;
* raises a `SeedReuseWarning` if an explicit `seed=` matches a training seed;
* returns the seed it used in a `seed` column next to the predictions.

`scripts/evaluate_predictor.py` does this end to end: it reads the training
seeds from the CSV, trains a random forest per gripper/object pair, and tests
each one on `--n` new grasps. `data/evaluation_seed12345.csv` is its output
for the bundled dataset.

## Code map (read in this order)

| File | What it does |
|---|---|
| `config.py` | every number: timings, lift height, forces |
| `geometry.py` | `Pose` (position + quaternion) and rotation helpers |
| `environment.py` | one PyBullet world: connect, plane, gravity, step |
| `objects/` | `BaseObject` (spawn/remove/pose) → `Cube`, `Cylinder` (shape only) |
| `grippers/` | `BaseGripper` (load, constraint, move, contacts) → `Robotiq2F85Gripper`, `SchunkSDHGripper` (finger control only) |
| `sampler.py` | `BaseSampler` → `SphereSampler`: random approach directions + noise |
| `grasp_types.py` | `GraspCandidate`, `GraspResult` and the CSV row layout |
| `contacts.py` | `ContactPoint`, `ContactSummary`: contact position/normal/force/friction columns |
| `grasp_executor.py` | one grasp: approach, close, lift, hold, label |
| `data_collector.py` | loop of grasps until balanced |
| `dataset.py` | `GraspDataset`: DataFrame views, balancing, seeds, CSV |
| `simulation_service.py` | facade used by the GUI/scripts, incl. the test phase |

## How it maps to the brief

| Brief requirement | Where |
|---|---|
| At least two grippers, two objects, no repeated code (inheritance) | `grippers/` (`BaseGripper` → `Robotiq2F85Gripper`, `SchunkSDHGripper`), `objects/` (`BaseObject` → `Cube`, `Cylinder`) |
| Sampling strategy: sphere around the object, approach along radii, distance variation, Gaussian noise | `sampler.py` (`BaseSampler` → `SphereSampler`) |
| Open fingers, go to approach pose, advance, close, lift, hold | `grasp_executor.py` |
| Success = held for more than 3 s after lifting, no slip/drop | `GraspExecutor.execute` (`hold_seconds = 3.5`, rise and slip checks) |
| Gripper pose relative to the object, measured before lifting | `GraspResult.relative_pose` |
| 6-D (x, y, z, roll, pitch, yaw) or 7-D (quaternion) features, planned (`planned_*`) and measured, plus contacts per finger (count, position, normal, forces, friction) | `grasp_types.py`, `GraspResult.to_row` |
| DataFrame with features first and the label last, balanced, ≥120–140 rows | `dataset.py` (`GraspDataset.training_frame`, `.balanced`) |
| Test phase: new grasps from the same sampler, predict, execute, report accuracy (≥10) | `SimulationService.evaluate_predictor` |
| Errors handled cleanly, layers loosely coupled | `exceptions.py` (`SimulationError` hierarchy), `SimulationService` facade |

## Using it from the controller / ML code

```python
from model.simulation import SimulationService, SimulationRequest, SimulationError

service = SimulationService()
service.available_grippers()   # ['robotiq', 'sdh'] -> fill a combo box
service.available_objects()    # ['cube', 'cylinder']

request = SimulationRequest(gripper="robotiq", object="cube", n_grasps=140, seed=0)
try:
    dataset = service.run_collection(
        request,
        on_progress=lambda p: worker.progress.emit(int(100 * p.fraction_done)),
        should_stop=lambda: worker.isInterruptionRequested(),
    )
except SimulationError as exc:
    view.show_error(str(exc))          # every simulation failure is a SimulationError

df = dataset.training_frame()          # planned_x ... planned_yaw, success
full = dataset.frame                   # + measured pose, quaternions, contacts, gripper, object, rise, slip, seed

# testing phase with any fitted scikit-learn model, on a seed the training
# data did not use (warns with SeedReuseWarning if you pass one that it did).
# clf must be fitted on df (the planned_* columns): that is what predict() gets.
results = service.evaluate_predictor(clf.predict, "robotiq", "cube", n=10,
                                     training_seeds=dataset)
accuracy = results["correct"].mean()
```

`run_collection` blocks for a while (about 0.1–0.2 s per grasp in DIRECT
mode; a balanced 140-row cube run needs roughly 500–800 attempts), so the GUI
should call it from a `QThread` worker. `on_progress` receives a
`CollectionProgress` after every attempt and `should_stop` lets the user cancel
(it raises `SimulationCancelled`). The returned rows have no user id: the
persistence layer should attach the logged-in user when it stores them.

## Class diagram

```mermaid
classDiagram
    class SimulationService {
        +available_grippers() list
        +available_objects() list
        +run_collection(request, on_progress, should_stop) GraspDataset
        +run_all_pairs(n) GraspDataset
        +sample_candidates(gripper, object, n) list
        +execute_candidates(gripper, object, candidates) list
        +evaluate_predictor(predict, gripper, object, n, seed, training_seeds) DataFrame
        +evaluation_seed_for(training_seeds) int
    }
    class SimulationRequest {
        +gripper: str
        +object: str
        +n_grasps: int
        +balanced: bool
        +seed: int
        +validate()
    }
    class SimulationEnvironment {
        -client_id: int
        +connect() / disconnect()
        +step(n) / step_seconds(s)
        +add_step_hook(hook)
    }
    class BaseGripper {
        <<abstract>>
        +urdf
        +approach_axis_local
        +grasp_depth
        +load(env, pose)
        +open() / close()
        +move_to(pose, seconds)
        +contact_counts(obj) dict
        +contact_summary(obj) ContactSummary
        #_drive_fingers(closed)*
        #_on_step()
    }
    class Robotiq2F85Gripper
    class SchunkSDHGripper
    class BaseObject {
        <<abstract>>
        +spawn(env)
        +get_pose() Pose
        +half_height*
        #_shape_arguments()*
    }
    class Cube
    class Cylinder
    class BaseSampler {
        <<abstract>>
        +sample(n, gripper, obj) list
        +sample_one(gripper, obj)*
    }
    class SphereSampler
    class GraspExecutor {
        +execute(candidate) GraspResult
    }
    class GraspDataCollector {
        +collect(n)
        +collect_balanced(per_class)
    }
    class GraspDataset {
        +frame: DataFrame
        +training_frame(features) DataFrame
        +balanced(per_class) GraspDataset
        +with_seed(seed) GraspDataset
        +seeds: set
        +save_csv(path)
    }
    class GraspCandidate
    class GraspResult

    BaseGripper <|-- Robotiq2F85Gripper
    BaseGripper <|-- SchunkSDHGripper
    BaseObject <|-- Cube
    BaseObject <|-- Cylinder
    BaseSampler <|-- SphereSampler
    SimulationService ..> SimulationRequest
    SimulationService ..> SimulationEnvironment
    SimulationService ..> GraspDataCollector
    GraspDataCollector o-- GraspExecutor
    GraspDataCollector o-- BaseSampler
    GraspExecutor o-- SimulationEnvironment
    GraspExecutor o-- BaseGripper
    GraspExecutor o-- BaseObject
    BaseSampler ..> GraspCandidate
    GraspExecutor ..> GraspResult
    GraspDataCollector ..> GraspDataset
```

## Design notes (for the report)

* **Template method.** `BaseGripper.load/move_to/remove` and
  `BaseObject.spawn/remove` are written once; subclasses only supply data
  (URDF, joint indices, geometry) and the small abstract hooks
  (`_drive_fingers`, `_shape_arguments`). Adding a new hand or object is one
  class plus one registry entry.
* **Strategy.** The executor does not know how candidates were produced, so a
  new sampling strategy is a new `BaseSampler` subclass.
* **Facade.** The controller only uses `SimulationService` and
  `SimulationRequest`; PyBullet types never leave the model layer.
* **Encapsulation of the physics client.** Every PyBullet call passes the
  environment's `client_id`, so a GUI preview and a background DIRECT run can
  coexist, and `SimulationEnvironment` is a context manager that always
  disconnects.
* **Software mimic joints.** The Robotiq and SDH hands use a per-step hook
  (`_on_step`) to latch fingers shortly after contact, a simple force-limited
  grasp controller that stops one finger from shoving the object out.
* **Gripper choice.** The two Moodle hands form the dataset: the Robotiq
  2F-85 (two fingers) and the Schunk SDH (three fingers). The Robotiq linkage
  is hard to simulate without closed chains, so its success rate on random
  samples is low and balanced collection over-samples more (the attempt cap is
  40x the per-class target).

## Known limitations / ideas

* Success rates on random samples: Robotiq cube ~7%, Robotiq cylinder ~13%,
  SDH cube ~16%, SDH cylinder ~35% (low-elevation side grasps mostly fail), which is why
  collection is balanced by over-sampling.
* Euler angles wrap at ±π; the 7-D quaternion features avoid this.
* Bonus ideas already supported by the data: contact points per finger
  (`contacts_*`, `fingers_in_contact`, and the contact position/normal/friction
  columns) and success rate vs dataset size.
