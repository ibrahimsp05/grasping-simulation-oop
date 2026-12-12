"""Facade: the one class the controller/GUI and the scripts talk to.

Callers pass plain names and numbers and get plain data back (GraspDataset,
pandas DataFrames). PyBullet objects never leave the model layer, and every
failure comes out as a SimulationError with a readable message.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd
import pybullet as p

from .config import SimulationConfig
from .data_collector import GraspDataCollector
from .dataset import SEED_COLUMN, GraspDataset
from .environment import SimulationEnvironment
from .exceptions import (InvalidParameterError, SeedReuseWarning, SimulationCancelled,
                         SimulationError, UnknownComponentError)
from .grasp_executor import GraspExecutor
from .grasp_types import (PLANNED_POSE_FEATURES_6D, PLANNED_PREFIX, GraspCandidate,
                          GraspResult, pose_columns)
from .grippers import GRIPPERS
from .grippers.base_gripper import BaseGripper
from .objects import OBJECTS
from .objects.base_object import BaseObject
from .sampler import SphereSampler

MAX_GRASPS_PER_RUN = 5000
# the coursework dataset: the two Moodle hands x the two objects
DATASET_GRIPPERS = ("robotiq", "sdh")
DATASET_OBJECTS = ("cube", "cylinder")
# test-phase seed. Training uses seed 0 (pair seeds 0, 1, 100, 101), so the
# test grasps are always new ones.
DEFAULT_EVALUATION_SEED = 12345


@dataclass(frozen=True)
class SimulationRequest:
    """Everything needed for one data-collection run (e.g. from the GUI form)."""

    gripper: str
    object: str
    n_grasps: int = 140                 # rows wanted in the dataset
    balanced: bool = True               # half successes, half failures
    max_attempts: int | None = None     # limit for balanced mode
    seed: int | None = None             # sampler seed (saved in the CSV)
    gui: bool = False

    def validate(self) -> None:
        """Raise a SimulationError if any field is invalid."""
        if self.gripper not in GRIPPERS:
            raise UnknownComponentError(f"unknown gripper '{self.gripper}'; "
                                        f"choose from {sorted(GRIPPERS)}")
        if self.object not in OBJECTS:
            raise UnknownComponentError(f"unknown object '{self.object}'; "
                                        f"choose from {sorted(OBJECTS)}")
        if not isinstance(self.n_grasps, int) or not 1 <= self.n_grasps <= MAX_GRASPS_PER_RUN:
            raise InvalidParameterError(f"number of grasps must be 1-{MAX_GRASPS_PER_RUN}")
        if self.balanced and self.n_grasps % 2:
            raise InvalidParameterError("a balanced dataset needs an even number of grasps")
        if self.max_attempts is not None and self.max_attempts < self.n_grasps:
            raise InvalidParameterError("max attempts must be at least the number of grasps")


class SimulationService:
    """Builds grippers, objects and samplers from names and runs jobs."""

    def __init__(self, config: SimulationConfig | None = None):
        self._config = config or SimulationConfig()

    # ---------------------------------------------------------- factories
    @staticmethod
    def available_grippers() -> list[str]:
        return sorted(GRIPPERS)

    @staticmethod
    def available_objects() -> list[str]:
        return sorted(OBJECTS)

    @staticmethod
    def make_gripper(name: str) -> BaseGripper:
        if name not in GRIPPERS:
            raise UnknownComponentError(f"unknown gripper '{name}'")
        return GRIPPERS[name]()

    @staticmethod
    def make_object(name: str) -> BaseObject:
        if name not in OBJECTS:
            raise UnknownComponentError(f"unknown object '{name}'")
        return OBJECTS[name]()

    # ------------------------------------------------------ data collection
    def run_collection(self, request: SimulationRequest, on_progress=None,
                       should_stop=None) -> GraspDataset:
        """Run one collection job and return its dataset, tagged with the seed.
        `on_progress` gets a CollectionProgress after every attempt;
        `should_stop()` returning True cancels the run."""
        request.validate()
        gripper, obj = self.make_gripper(request.gripper), self.make_object(request.object)
        with SimulationEnvironment(gui=request.gui, config=self._config) as env:
            collector = GraspDataCollector(GraspExecutor(env, gripper, obj),
                                           SphereSampler(request.seed))
            try:
                if request.balanced:
                    dataset = collector.collect_balanced(request.n_grasps // 2, request.max_attempts,
                                                         on_progress, should_stop)
                else:
                    dataset = collector.collect(request.n_grasps, on_progress, should_stop)
            except p.error as exc:
                if request.gui and not env.is_connected:
                    raise SimulationCancelled("PyBullet 3D viewer window was closed") from exc
                raise SimulationError(f"PyBullet error: {exc}") from exc
        return dataset.with_seed(request.seed)

    def run_all_pairs(self, n_grasps_per_pair: int, seed: int | None = 0,
                      on_progress=None, should_stop=None) -> GraspDataset:
        """Balanced data for every dataset gripper x object, in one table.
        Pair (i, j) uses seed + 100*i + j, so every pair has its own seed."""
        frames = []
        for i, g in enumerate(DATASET_GRIPPERS):
            for j, o in enumerate(DATASET_OBJECTS):
                pair_seed = None if seed is None else seed + 100 * i + j
                ds = self.run_collection(SimulationRequest(g, o, n_grasps_per_pair, seed=pair_seed),
                                         on_progress, should_stop)
                frames.append(ds.frame)
        combined = pd.concat(frames, ignore_index=True)
        # the hands name their fingers differently: a finger a hand lacks has 0 contacts
        contact_cols = [c for c in combined.columns if c.startswith("contacts_")]
        combined[contact_cols] = combined[contact_cols].fillna(0).astype(int)
        combined[SEED_COLUMN] = combined[SEED_COLUMN].astype("Int64")
        return GraspDataset(combined)

    # ---------------------------------------------------- testing phase
    def sample_candidates(self, gripper: str, obj: str, n: int,
                          seed: int | None = None) -> list[GraspCandidate]:
        """New candidates from the same sampler used for the training data."""
        if n < 1:
            raise InvalidParameterError("need at least one candidate")
        return SphereSampler(seed).sample(n, self.make_gripper(gripper), self.make_object(obj))

    @staticmethod
    def candidate_features(candidates: Sequence[GraspCandidate],
                           features: Sequence[str] = PLANNED_POSE_FEATURES_6D) -> pd.DataFrame:
        """Planned poses as a table with the same `planned_*` column names as
        the training CSV, ready for classifier.predict()."""
        return pd.DataFrame([pose_columns(c.pose, PLANNED_PREFIX) for c in candidates])[list(features)]

    def execute_candidates(self, gripper: str, obj: str, candidates: Sequence[GraspCandidate],
                           gui: bool = False) -> list[GraspResult]:
        """Run the given candidates in a fresh world and return the results."""
        g, o = self.make_gripper(gripper), self.make_object(obj)
        with SimulationEnvironment(gui=gui, config=self._config) as env:
            executor = GraspExecutor(env, g, o)
            return [executor.execute(c) for c in candidates]

    @staticmethod
    def evaluation_seed_for(training_seeds: Iterable[int] | GraspDataset | None = None,
                            preferred: int = DEFAULT_EVALUATION_SEED) -> int:
        """`preferred`, or the next integer not used by any training row."""
        taken = SimulationService._seed_set(training_seeds)
        seed = preferred
        while seed in taken:
            seed += 1
        return seed

    @staticmethod
    def _seed_set(training_seeds: Iterable[int] | GraspDataset | None) -> set[int]:
        if training_seeds is None:
            return set()
        if isinstance(training_seeds, GraspDataset):
            return training_seeds.seeds
        return {int(s) for s in training_seeds}

    def evaluate_predictor(self, predict: Callable[[pd.DataFrame], Sequence[int]],
                           gripper: str, obj: str, n: int = 10, seed: int | None = None,
                           features: Sequence[str] = PLANNED_POSE_FEATURES_6D,
                           gui: bool = False,
                           training_seeds: Iterable[int] | GraspDataset | None = None
                           ) -> pd.DataFrame:
        """The brief's testing phase: sample n new grasps, predict each from its
        planned pose, execute it, and compare.

        `predict` is any function (e.g. a fitted scikit-learn model's .predict)
        that takes the `planned_*` feature table. The test seed must differ from
        the training seeds, or the sampler would replay training grasps: with
        seed=None a free one is chosen, and a reused seed gives SeedReuseWarning.

        Returns one row per grasp: features, gripper, object, seed, predicted,
        actual, correct. Accuracy = result["correct"].mean().
        """
        taken = self._seed_set(training_seeds)
        if seed is None:
            seed = self.evaluation_seed_for(taken)
        elif seed in taken:
            warnings.warn(f"evaluation seed {seed} also generated the training data "
                          f"(training seeds {sorted(taken)}); the test grasps are not new. "
                          f"Use e.g. {self.evaluation_seed_for(taken)}.",
                          SeedReuseWarning, stacklevel=2)
        candidates = self.sample_candidates(gripper, obj, n, seed)
        out = self.candidate_features(candidates, features)
        predicted = np.asarray(predict(out.copy())).astype(int)
        results = self.execute_candidates(gripper, obj, candidates, gui)
        out["gripper"], out["object"], out[SEED_COLUMN] = gripper, obj, seed
        out["predicted"] = predicted
        out["actual"] = [r.label for r in results]
        out["correct"] = out["predicted"] == out["actual"]
        return out
