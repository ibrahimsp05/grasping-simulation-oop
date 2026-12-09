# Grasp classifier (`model/ml`): guide for the GUI

`model/ml` trains and evaluates the grasp success classifier. It has no PyQt
and no plotting: the controller calls it and passes the results to the View.
The simulation side is described in `docs/simulation.md`.

## Train a model (Train page)

```python
import pandas as pd
from model.ml import TrainingRun, run_training, MODEL_REGISTRY, FEATURE_SETS, DatasetError

frame = pd.read_csv("data/grasps_all_pairs_140.csv")   # or a dataset from the simulation
list(MODEL_REGISTRY)   # ['logistic_regression', 'svm_rbf', 'random_forest', 'knn', 'mlp']
list(FEATURE_SETS)     # ['pose_6d', 'pose_quat', 'pose_6d+pair', 'pose_6d+pair+contacts']

try:
    model, result = run_training(frame, TrainingRun("svm_rbf", per_pair=True))
except DatasetError as exc:      # bad or too little data: show str(exc) in a dialog
    ...
result.cv_accuracy_mean, result.test_accuracy
```

Training takes seconds to a minute, so run it in a `QThread` worker.
`per_pair=True` trains one model per gripper/object pair, which scored best.
The planned pose (`planned_x ... planned_yaw`) is used automatically.

## Save, list, load: models belong to users

```python
from model.ml import FileModelStore, ModelAccessError

store = FileModelStore("storage/models")
record = store.save(model, result, owner=current_user)   # refused without a user
store.list_for(current_user)          # that user's models only, newest first
model = store.load(record.record_id, current_user)
store.delete(record.record_id, current_user)
# another user's id raises ModelAccessError
```

`ModelStore` is an abstract class, so a database version can replace
`FileModelStore` without changing the controller.

## Predict and test in the simulator (testing phase)

```python
from model.simulation import SimulationService

service = SimulationService()
for gripper, obj in [("robotiq", "cube"), ("sdh", "cylinder")]:
    out = service.evaluate_predictor(
        lambda X, g=gripper, o=obj: model.predict(X.assign(gripper=g, object=o)),
        gripper, obj, n=20, training_seeds=set(frame.seed))  # test on new seeds only
    out["correct"].mean()
```

A per-pair model needs the `gripper` and `object` columns, hence `X.assign(...)`.

## Results and plots (Results page)

```python
from model.ml import evaluation
from model.ml.evaluation import classification_metrics
from view.widgets import evaluation_plots as plots

m = classification_metrics(out["actual"], out["predicted"])   # balanced accuracy etc.
fig = plots.confusion_figure(evaluation.confusion(model, X_test, y_test))
fig = plots.grasp_configuration_figure(evaluation.grasp_configurations(frame))
```

Each `*_figure` function returns a matplotlib `Figure`; show it with
`FigureCanvasQTAgg(fig)`. Use balanced accuracy for freshly sampled grasps,
since most of them fail.

## Extra-mark features

- **Reproduce this result:** `reproduce(record, frame)` retrains a saved model
  and returns `same_data` and `same_scores`. `compare_records(store.list_for(user))`
  gives a table for a comparison page.
- **Generalisation test:** `model.ml.experiments.generalisation_test(frame, "object")`.
- **Physics-based scoring:** `model.ml.grasp_quality.score_from_columns(row, two_finger)`
  scores an executed grasp from its contact columns.

## Command line and tests

```
python3 sandbox/ml/train_grasp_models.py --csv data/grasps_all_pairs_140.csv --per-pair
python3 -m pytest tests
```
