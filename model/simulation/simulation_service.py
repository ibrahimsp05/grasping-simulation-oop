"""Facade the controller layer talks to.

The controller (or a QThread worker) never touches PyBullet, grippers or
samplers directly: it builds a SimulationRequest from the user's input, calls
one method here, and gets plain data back (GraspDataset / pandas DataFrames).
Errors come out as SimulationError subclasses with readable messages.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from .config import SimulationConfig
from .data_collector import GraspDataCollector, ProgressCallback, StopCheck
from .dataset import GraspDataset
from .environment import SimulationEnvironment
from .exceptions import InvalidParameterError, UnknownComponentError
from .grasp_executor import GraspExecutor
from .grasp_types import POSE_FEATURES_6D, GraspCandidate, GraspResult
from .grippers import GRIPPERS
from .grippers.base_gripper import BaseGripper
from .objects import OBJECTS
from .objects.base_object import BaseObject
from .samplers import SAMPLERS
from .samplers.base_sampler import BaseSampler

MAX_GRASPS_PER_RUN = 5000
#: gripper/object pairs used for the coursework dataset (two hands x two objects)
DATASET_GRIPPERS = ("pr2", "sdh")
DATASET_OBJECTS = ("cube", "cylinder")


@dataclass(frozen=True)
class SimulationRequest:
    """Everything needed to run one data-collection job."""

    gripper: str
    object: str
    n_grasps: int = 140                 # total rows wanted in the returned dataset
    balanced: bool = True               # n_grasps/2 successes and n_grasps/2 failures
    max_attempts: int | None = None     # safety cap for balanced mode
    sampler: str = "sphere"
    sampler_options: dict = field(default_factory=dict)
    seed: int | None = None
    gui: bool = False

    def validate(self) -> None:
        if self.gripper not in GRIPPERS:
            raise UnknownComponentError(f"unknown gripper '{self.gripper}'; "
                                        f"choose from {sorted(GRIPPERS)}")
        if self.object not in OBJECTS:
            raise UnknownComponentError(f"unknown object '{self.object}'; "
                                        f"choose from {sorted(OBJECTS)}")
        if self.sampler not in SAMPLERS:
            raise UnknownComponentError(f"unknown sampler '{self.sampler}'; "
                                        f"choose from {sorted(SAMPLERS)}")
        if not isinstance(self.n_grasps, int) or not 1 <= self.n_grasps <= MAX_GRASPS_PER_RUN:
            raise InvalidParameterError(f"number of grasps must be 1-{MAX_GRASPS_PER_RUN}")
        if self.balanced and self.n_grasps % 2:
            raise InvalidParameterError("a balanced dataset needs an even number of grasps")
        if self.max_attempts is not None and self.max_attempts < self.n_grasps:
            raise InvalidParameterError("max attempts must be at least the number of grasps")


class SimulationService:
    """Builds the simulation objects for a request and runs it."""

    def __init__(self, config: SimulationConfig | None = None):
        self._config = config or SimulationConfig()

    # ------------------------------------------------------------ catalogue
    @staticmethod
    def available_grippers() -> list[str]:
        return sorted(GRIPPERS)

    @staticmethod
    def available_objects() -> list[str]:
        return sorted(OBJECTS)

    @staticmethod
    def available_samplers() -> list[str]:
        return sorted(SAMPLERS)

    # ------------------------------------------------------------ factories
    @staticmethod
    def make_gripper(name: str) -> BaseGripper:
        try:
            return GRIPPERS[name]()
        except KeyError:
            raise UnknownComponentError(f"unknown gripper '{name}'") from None

    @staticmethod
    def make_object(name: str) -> BaseObject:
        try:
            return OBJECTS[name]()
        except KeyError:
            raise UnknownComponentError(f"unknown object '{name}'") from None

    @staticmethod
    def make_sampler(name: str, seed: int | None = None, **options) -> BaseSampler:
        try:
            return SAMPLERS[name](seed=seed, **options)
        except KeyError:
            raise UnknownComponentError(f"unknown sampler '{name}'") from None
        except TypeError as exc:
            raise InvalidParameterError(f"bad sampler options: {exc}") from None

    # ----------------------------------------------------------- data runs
    def run_collection(self, request: SimulationRequest,
                       on_progress: ProgressCallback | None = None,
                       should_stop: StopCheck | None = None) -> GraspDataset:
        """Run a full data-collection job and return the dataset."""
        request.validate()
        gripper, obj = self.make_gripper(request.gripper), self.make_object(request.object)
        sampler = self.make_sampler(request.sampler, request.seed, **request.sampler_options)
        with SimulationEnvironment(gui=request.gui, config=self._config) as env:
            collector = GraspDataCollector(GraspExecutor(env, gripper, obj), sampler)
            if request.balanced:
                return collector.collect_balanced(request.n_grasps // 2, request.max_attempts,
                                                  on_progress, should_stop)
            return collector.collect(request.n_grasps, on_progress, should_stop)

    def run_all_pairs(self, n_grasps_per_pair: int, grippers: Sequence[str] | None = None,
                      objects: Sequence[str] | None = None, seed: int | None = 0,
                      on_progress: ProgressCallback | None = None,
                      should_stop: StopCheck | None = None) -> GraspDataset:
        """Balanced data for every gripper x object combination, concatenated."""
        frames = []
        for i, g in enumerate(grippers or DATASET_GRIPPERS):
            for j, o in enumerate(objects or DATASET_OBJECTS):
                pair_seed = None if seed is None else seed + 100 * i + j
                ds = self.run_collection(SimulationRequest(g, o, n_grasps_per_pair, seed=pair_seed),
                                         on_progress, should_stop)
                frames.append(ds.frame)
        combined = pd.concat(frames, ignore_index=True)
        # each hand names its fingers differently; a missing finger has no contacts
        contact_cols = [c for c in combined.columns if c.startswith("contacts_")]
        combined[contact_cols] = combined[contact_cols].fillna(0).astype(int)
        return GraspDataset.from_frame(combined)

    # ----------------------------------------------- classifier test phase
    def sample_candidates(self, gripper: str, obj: str, n: int, seed: int | None = None,
                          sampler: str = "sphere", **sampler_options) -> list[GraspCandidate]:
        """Fresh candidates from the same strategy used for training data."""
        if n < 1:
            raise InvalidParameterError("need at least one candidate")
        return self.make_sampler(sampler, seed, **sampler_options).sample(
            n, self.make_gripper(gripper), self.make_object(obj))

    @staticmethod
    def candidate_features(candidates: Sequence[GraspCandidate],
                           features: Sequence[str] = POSE_FEATURES_6D) -> pd.DataFrame:
        """Planned poses as a feature table, ready for classifier.predict()."""
        rows = []
        for c in candidates:
            x, y, z = c.pose.position
            qx, qy, qz, qw = c.pose.orientation
            roll, pitch, yaw = c.pose.euler
            rows.append({"x": x, "y": y, "z": z, "roll": roll, "pitch": pitch, "yaw": yaw,
                         "qx": qx, "qy": qy, "qz": qz, "qw": qw})
        return pd.DataFrame(rows)[list(features)]

    def execute_candidates(self, gripper: str, obj: str, candidates: Sequence[GraspCandidate],
                           gui: bool = False) -> list[GraspResult]:
        g, o = self.make_gripper(gripper), self.make_object(obj)
        with SimulationEnvironment(gui=gui, config=self._config) as env:
            executor = GraspExecutor(env, g, o)
            return [executor.execute(c) for c in candidates]

    def evaluate_predictor(self, predict: Callable[[pd.DataFrame], Sequence[int]],
                           gripper: str, obj: str, n: int = 10, seed: int | None = 12345,
                           features: Sequence[str] = POSE_FEATURES_6D,
                           gui: bool = False) -> pd.DataFrame:
        """Brief's testing phase: sample unseen grasps, predict their label,
        execute them, and compare. `predict` is any callable (e.g. a fitted
        scikit-learn model's .predict), so this layer stays ML-library agnostic.

        Returns one row per grasp with `predicted`, `actual` and `correct`;
        accuracy is `frame["correct"].mean()`.
        """
        candidates = self.sample_candidates(gripper, obj, n, seed)
        X = self.candidate_features(candidates, features)
        predicted = np.asarray(predict(X)).astype(int)
        results = self.execute_candidates(gripper, obj, candidates, gui)
        out = X.copy()
        out["gripper"], out["object"] = gripper, obj
        out["predicted"] = predicted
        out["actual"] = [r.label for r in results]
        out["correct"] = out["predicted"] == out["actual"]
        return out
