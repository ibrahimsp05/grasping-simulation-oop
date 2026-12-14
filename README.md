# Robotic Grasp Planner

**A PyQt6 desktop app that simulates robotic grasps in PyBullet, learns which ones succeed with scikit-learn, and keeps every dataset, model and report tied to its owner.**

Built for COMP0213, Object Oriented Programming for Robotics and AI (UCL, 2026/27).

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![PyQt6](https://img.shields.io/badge/GUI-PyQt6-41CD52?logo=qt&logoColor=white)
![PyBullet](https://img.shields.io/badge/Physics-PyBullet%203.2.7-orange)
![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![pytest](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)

## Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Grasp pipeline](#grasp-pipeline)
- [Object oriented design](#object-oriented-design)
- [Ownership, sharing and audit](#ownership-sharing-and-audit)
- [Results](#results)
- [Getting started](#getting-started)
- [Command line tools](#command-line-tools)
- [Testing](#testing)
- [Project structure](#project-structure)
- [Team and workload](#team-and-workload)

## Overview

The app samples candidate grasp poses around an object, executes each one in PyBullet, and labels it a success
only if the object is still held after a 3.5 s hold (the brief requires more than 3 s). The recorded poses form
balanced datasets that train a classifier per gripper/object pair, which is then tested on new grasps that are
both predicted and executed.

**Features**

- **Simulate** grasps for 2 grippers (Robotiq 2F-85, Schunk SDH) and 2 objects (cube, cylinder), with live progress and cancel.
- **Train and compare** 5 classifiers (logistic regression, SVM, random forest, KNN, MLP) with grid search and cross-validation.
- **Evaluate** with confusion matrices, ROC and precision-recall curves, calibration, learning curves and a generalisation test.
- **Test live**: predict a fresh grasp, then run it in PyBullet to check the prediction.
- **Reports** on dataset size, class balance and user activity, exportable to `.txt`.
- **Accounts and roles**: PBKDF2-SHA256 password hashing, admin and user roles, per-user data.
- **Sharing**: share datasets and models as Read-only or Can edit, merge datasets, full audit log.
- **Accessibility**: high-contrast theme (`Ctrl+Shift+H`) and large text mode (`Ctrl+Shift+L`).

## Architecture

The app follows **Model-View-Controller (MVC)**. Dependencies point one way only: View to Controller to Model.
The Model never imports PyQt6, matplotlib, the View or the Controller, so it can be tested with plain `pytest`
and reused by the command line scripts. Long simulations and training runs execute in `QThread` workers so the
window never freezes.

```mermaid
flowchart TB
    User([User])

    subgraph View["View (PyQt6, no business logic)"]
        direction LR
        MW[main_window.py<br/>sidebar + accessibility menu]
        Pages[pages/<br/>login, dashboard, simulate,<br/>records, train, results,<br/>sharing, reports, audit, users]
        Widgets[widgets/<br/>plot canvas, table models,<br/>evaluation plots]
    end

    subgraph Controller["Controller (validates input, translates errors)"]
        direction LR
        AppC[AppController<br/>navigation, session, RBAC]
        SimC[SimulationController]
        TrainC[TrainingController]
        RepC[ReportController]
        ShareC[SharingController]
        AudC[AuditController]
        Workers[workers.py<br/>QThread workers]
    end

    subgraph Model["Model (no PyQt imports)"]
        direction LR
        Services[Services<br/>auth, dataset, model,<br/>grasp, report, sharing, audit]
        Sim[simulation/<br/>PyBullet pipeline]
        ML[ml/<br/>classifiers, training,<br/>evaluation, model store]
        DB[(persistence/<br/>CSV repositories)]
    end

    User --> View
    View -- signals --> Controller
    Controller -- updates --> View
    Controller --> Workers
    Controller --> Services
    Workers --> Sim
    Workers --> ML
    Services --> DB
    Services --> ML
```

`model/app_services.py` (`build_services()`) wires every repository and service in one place, used by both
`main.py` and the test suite. Model exceptions (`model/exceptions.py`) are caught in the Controller and shown to
the user as dialogs, so errors never cross layers as raw tracebacks.

## Grasp pipeline

```mermaid
flowchart LR
    A["SphereSampler<br/>poses on sphere radii<br/>+ Gaussian noise"] --> B["GraspExecutor<br/>open, approach,<br/>advance, close"]
    B --> D["Record gripper pose<br/>in object frame<br/>(before lifting)"]
    D --> H["Lift, hold 3.5 s"]
    H --> C{"Rose, still touching,<br/>no slip?"}
    C -- yes --> S[success = 1]
    C -- no --> F[success = 0]
    S --> E["GraspDataCollector<br/>balanced dataset<br/>per gripper/object pair"]
    F --> E
    E --> T["ModelTrainer<br/>grid search +<br/>stratified CV"]
    T --> M[(FileModelStore<br/>per-user models)]
    M --> P["Held-out test<br/>predict, then execute<br/>in PyBullet"]
```

The gripper is a floating body pinned to the world by a fixed constraint and moved by updating that constraint,
so physics stays consistent. Success means the gripper still touches the object, the object rose by at least
half the lift height, and it did not slip during the hold. Timings and physics constants live in
`model/simulation/config.py`. Full details: [`docs/simulation.md`](docs/simulation.md).

## Object oriented design

Every variable part of the system sits behind an abstract base class, so a new gripper, object, sampler,
classifier, model store or shareable resource is added by subclassing, without touching the code that uses it.

```mermaid
classDiagram
    direction LR

    class BaseGripper {
        <<abstract>>
    }
    BaseGripper <|-- Robotiq2F85Gripper
    BaseGripper <|-- SchunkSDHGripper

    class BaseObject {
        <<abstract>>
    }
    BaseObject <|-- Cube
    BaseObject <|-- Cylinder

    class BaseSampler {
        <<abstract>>
    }
    BaseSampler <|-- SphereSampler

    class GraspPredictor {
        <<abstract>>
    }
    GraspPredictor <|-- GraspClassifier
    GraspPredictor <|-- PerPairClassifier
    GraspPredictor <|-- ThresholdedPredictor
    GraspClassifier <|-- LogisticRegressionGrasp
    GraspClassifier <|-- SVMGrasp
    GraspClassifier <|-- RandomForestGrasp
    GraspClassifier <|-- KNNGrasp
    GraspClassifier <|-- MLPGrasp

    class ModelStore {
        <<abstract>>
    }
    ModelStore <|-- FileModelStore

    class ResourceProvider {
        <<abstract>>
    }
    ResourceProvider <|-- DatasetResourceProvider
    ResourceProvider <|-- ModelResourceProvider

    CsvRepository <|-- UserRepository
    CsvRepository <|-- DatasetRepository
    CsvRepository <|-- ShareRepository
    CsvRepository <|-- ActivityLogRepository
    CsvRepository <|-- ReportRepository

    GraspExecutor --> BaseGripper
    GraspExecutor --> BaseObject
    GraspDataCollector --> BaseSampler
    GraspDataCollector --> GraspExecutor
    SharingService --> ResourceProvider
```

`SimulationService` is a facade over the simulation classes, used by both the GUI and the CLI scripts.
`PerPairClassifier` wraps one predictor per gripper/object pair, because the brief requires a separate classifier
for each pair. ML usage and the evaluation API: [`docs/ml.md`](docs/ml.md).

## Ownership, sharing and audit

- Every dataset and model has an owner. On **Sharing & Merge** an owner can share it with another user as
  **Read-only** (view, train, test, use as a merge source) or **Can edit** (also add/delete rows, rename, edit
  model notes). Only the owner or an admin can delete, share or revoke. Bundled `data/*.csv` files are readable by everyone.
- Datasets you can read can be **merged** into a new dataset you own, or into one you can edit, with optional
  duplicate removal and per-pair rebalancing. A `source_dataset` column records where each row came from.
- Every action goes to the **Audit Log**, including refused attempts, which show as `DENIED`. Users see their own
  actions and everything done to resources they own; admins see everything.
- On first start after upgrading, old `storage/grasps.csv` rows are moved into one dataset per user and the file
  is renamed `grasps.legacy.csv`.

Permissions are enforced in the Model (`model/sharing_service.py`). The GUI only greys out buttons as a hint, so a
bypassed button still cannot leak data:

```mermaid
sequenceDiagram
    actor U as User
    participant V as SharingPage (View)
    participant C as SharingController
    participant S as SharingService (Model)
    participant R as ShareRepository
    participant L as ActivityLogRepository

    U->>V: Share dataset with "bob" as Read-only
    V->>C: share_requested signal
    C->>S: share(actor, DATASET, id, "bob", level)
    S->>S: require(actor, ..., OWNER)
    alt actor is owner or admin
        S->>R: upsert(Share)
        S->>L: log("share_granted")
        S-->>C: Share
        C-->>V: refresh list, status message
    else not allowed
        S->>L: log("access_denied", outcome = "denied")
        S-->>C: raise PermissionDeniedError
        C-->>V: error dialog
    end
```

## Results

**Default dataset.** `data/grasps_all_pairs_140.csv` holds 560 balanced rows: 140 per pair for Robotiq 2F-85 and
Schunk SDH on a cube and a cylinder. Each row stores the planned pose (`planned_x` ... `planned_yaw` and a
quaternion), the measured post-close pose, per-finger contact features and the label in the last column.

![Grasp approach directions for all gripper/object pairs, coloured by outcome](docs/grasps_all_pairs.png)

**Held-out test.** `scripts/evaluate_predictor.py` trained one random forest per pair on the planned 6D pose, then
sampled 10 new grasps per pair from an unseen seed (12345), predicted each one and executed it in PyBullet
(`data/evaluation_seed12345.csv`):

| Gripper | Object | Correct predictions | Actual successes |
|---|---|---|---|
| Robotiq 2F-85 | Cube | 9 / 10 | 0 |
| Robotiq 2F-85 | Cylinder | 6 / 10 | 0 |
| Schunk SDH | Cube | 6 / 10 | 1 |
| Schunk SDH | Cylinder | 7 / 10 | 6 |
| **All pairs** | | **28 / 40 (70%)** | **7** |

Balanced accuracy over all 40 grasps is 70.6%. Freshly sampled grasps are mostly failures (random grasps succeed
only about 5 to 15% of the time), so balanced accuracy is the fairer measure; plain accuracy on the Robotiq pairs
mostly reflects correct "fail" predictions.

## Getting started

**Requirements:** Python 3.14 (the version the project venv uses) and the packages in `requirements.txt`
(PyQt6, pybullet 3.2.7, numpy, pandas, scikit-learn, matplotlib, seaborn, pytest).

```powershell
python -m venv .venv
.venv\Scripts\activate          # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

1. On first launch, an **Initial Administrator Setup** dialog asks you to create the admin account.
2. Log in from the main menu (which also has **About** and **FAQ**).
3. Simulate grasps, browse records, train models and view results from the sidebar.
4. Accessibility options are in the **View** menu: High Contrast (`Ctrl+Shift+H`), Large Text (`Ctrl+Shift+L`).

Runtime data (users, datasets, shares, reports, audit log, saved models) is written to `storage/`, which is gitignored.

## Command line tools

Run from the repository root; no GUI needed.

| Script | Purpose |
|---|---|
| `scripts/collect_dataset.py` | Collect balanced grasps for one or all gripper/object pairs |
| `scripts/evaluate_predictor.py` | Train, sample new grasps, predict, execute, report accuracy |
| `scripts/demo_grasp.py` | Replay successful and failed grasps in the PyBullet GUI |
| `scripts/plot_grasps.py` | Plot approach vectors coloured by outcome |

```bash
python scripts/collect_dataset.py --all-pairs --n 140 --seed 0 --out data/grasps_all_pairs_140.csv
python scripts/evaluate_predictor.py data/grasps_all_pairs_140.csv --out data/evaluation_seed12345.csv
```

## Testing

```bash
python -m pytest tests                       # everything: services, sharing, ML, simulation
python -m pytest tests/test_gui_services.py  # persistence, auth/RBAC, ownership, reports
python -m pytest tests/test_sharing.py       # sharing permissions, merging, audit visibility, migration
python -m pytest tests/test_ml.py            # datasets, classifiers, training, model store, evaluation
python -m pytest tests/simulation            # sampler, contacts, execution, geometry (PyBullet DIRECT mode)
```

## Project structure

```text
grasping-simulation-oop/
├── main.py              # Entry point: builds Model, View, Controller
├── config.py            # App constants, paths, auth rules
├── model/               # Services, auth, sharing, persistence
│   ├── simulation/      # PyBullet pipeline, grippers, objects
│   └── ml/              # Classifiers, training, evaluation, model store
├── view/                # Main window, pages, widgets, QSS themes
├── controller/          # Controllers and QThread workers
├── assets/urdf/         # Gripper models (Robotiq 2F-85, Schunk SDH)
├── data/                # Default dataset and held-out evaluation
├── scripts/             # Command line tools
├── tests/               # pytest suite
├── docs/                # Simulation and ML guides
└── sandbox/             # Early exploration scripts (not used by the app)
```

Every file is described in [`project-structure.txt`](project-structure.txt).

## Team and workload

The work was split into four people, each owning one part of the code:

- **Bo Wen Cheong**: the PyBullet simulation (`model/simulation`): the two Moodle grippers, the objects, the sampler, grasp execution, the dataset and its 33 tests.
- **Krishnan Adaikkappan**: the classifier (`model/ml`): training, evaluation, model storage, its tests and the Model side of additional features 1 to 3.
- **Timeo Ayme**: the PyQt6 GUI and controllers, with login, user roles, CSV storage, themes and background workers.
- **Ibrahim Syawwal Sofian**: initialised the repository and its MVC folder layout, the first PyBullet prototypes, created (`sandbox`) for individual parts testing and additional feature 4 (sharing with permissions and an audit log).

We used one GitHub repository with one branch per feature. Work reached `main` through 13 pull requests between 17 November and 14 December 2026. A shared `project-structure.txt` described where every file belongs for more organised workflow, and `docs/ml.md` explained the ML interface to the GUI team, so the teams could work in parallel.
