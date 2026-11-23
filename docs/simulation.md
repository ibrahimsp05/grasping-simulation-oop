# PyBullet grasp simulation (`model/simulation`)

This package is the PyBullet part of the coursework: it samples grasp
candidates around an object, executes each one in simulation, labels it
success/failure and returns a balanced pandas dataset for the classifier.
It lives in the **Model** layer and has no PyQt imports, so the GUI and the
ML code only see plain Python objects and DataFrames.

## Quick start

```bash
pip install -r requirements.txt
python scripts/collect_dataset.py --gripper pr2 --object cube --n 140   # balanced, 70 + 70
python scripts/collect_dataset.py --all-pairs --n 140                   # 2 grippers x 2 objects
python scripts/demo_grasp.py --gripper sdh --object cylinder --n 5      # watch it in the GUI
python scripts/plot_grasps.py data/grasps_all_pairs_140.csv --out docs/grasps.png
python scripts/evaluate_predictor.py data/grasps_all_pairs_140.csv      # test phase, new seed
python -m pytest tests/simulation
```

`data/grasps_all_pairs_140.csv` is a ready-made dataset: 140 balanced rows for
each of PR2/cube, PR2/cylinder, SDH/cube and SDH/cylinder (560 rows),
generated with `--all-pairs --n 140 --seed 0`.

## Seeds: training data vs. test phase

Every generated row records the sampler seed that produced it in a `seed`
column. It sits with the other metadata (after the pose features and contacts,
before `success`), so the pose features stay first and `success` stays last;
`training_frame()` and the ML code never use it as a feature. A single
`run_collection` uses `SimulationRequest.seed`; `run_all_pairs(seed=s)` gives
each pair its own seed `s + 100*gripper_index + object_index`, so the bundled
CSV contains seeds 0 (PR2/cube), 1 (PR2/cylinder), 100 (SDH/cube) and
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

## How it maps to the brief

| Brief requirement | Where |
|---|---|
| At least two grippers, two objects, no repeated code (inheritance) | `grippers/` (`BaseGripper` → `TwoFingerGripper` → `PR2Gripper`; `SchunkSDHGripper`; optional `Robotiq2F85Gripper`), `objects/` (`BaseObject` → `Cube`, `Cylinder`) |
| Sampling strategy: sphere around the object, approach along radii, distance variation, Gaussian noise | `samplers/sphere_sampler.py` |
| Open fingers, go to approach pose, advance, close, lift, hold | `grasp_executor.py` |
| Success = held for more than 3 s after lifting, no slip/drop | `GraspExecutor.execute` (`hold_seconds = 3.5`, rise and slip checks) |
| Gripper pose relative to the object, measured before lifting | `GraspResult.relative_pose` |
| 6-D (x, y, z, roll, pitch, yaw) or 7-D (quaternion) features, plus contacts per finger | `grasp_types.py`, `GraspResult.to_row` |
| DataFrame with features first and the label last, balanced, ≥120–140 rows | `dataset.py` (`GraspDataset.training_frame`, `.balanced`) |
| Test phase: new grasps from the same sampler, predict, execute, report accuracy (≥10) | `SimulationService.evaluate_predictor` |
| Errors handled cleanly, layers loosely coupled | `exceptions.py` (`SimulationError` hierarchy), `SimulationService` facade |

## Using it from the controller / ML code

```python
from model.simulation import SimulationService, SimulationRequest, SimulationError

service = SimulationService()
service.available_grippers()   # ['pr2', 'robotiq', 'sdh'] -> fill a combo box
service.available_objects()    # ['cube', 'cylinder']

request = SimulationRequest(gripper="pr2", object="cube", n_grasps=140, seed=0)
try:
    dataset = service.run_collection(
        request,
        on_progress=lambda p: worker.progress.emit(int(100 * p.fraction_done)),
        should_stop=lambda: worker.isInterruptionRequested(),
    )
except SimulationError as exc:
    view.show_error(str(exc))          # every simulation failure is a SimulationError

df = dataset.training_frame()          # x, y, z, roll, pitch, yaw, success
full = dataset.frame                   # + quaternion, contacts, gripper, object, rise, slip, seed

# testing phase with any fitted scikit-learn model, on a seed the training
# data did not use (warns with SeedReuseWarning if you pass one that it did)
results = service.evaluate_predictor(clf.predict, "pr2", "cube", n=10,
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
        #_drive_fingers(closed)*
        #_on_step()
    }
    class TwoFingerGripper
    class PR2Gripper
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

    BaseGripper <|-- TwoFingerGripper
    TwoFingerGripper <|-- PR2Gripper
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
* **Gripper choice.** PR2 (two fingers, from `pybullet_data`, used in the
  module's example scripts) and the Schunk SDH (three fingers, Moodle assets)
  form the dataset. The Robotiq 2F-85 is included as a third hand but its
  linkage is hard to simulate without closed chains, so its success rate is low.

## Known limitations / ideas

* Success rates on random samples: PR2 cube ~17%, PR2 cylinder ~43%, SDH cube
  ~16%, SDH cylinder ~35% (low-elevation side grasps mostly fail), which is why
  collection is balanced by over-sampling.
* Euler angles wrap at ±π; the 7-D quaternion features avoid this.
* Bonus ideas already supported by the data: contact points per finger
  (`contacts_*`, `fingers_in_contact`) and success rate vs dataset size.
