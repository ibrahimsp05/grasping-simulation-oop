"""Generates a labelled grasp dataset by running many simulated grasps."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

from .dataset import GraspDataset
from .exceptions import InvalidParameterError, SimulationCancelled
from .grasp_executor import GraspExecutor
from .grasp_types import GraspCandidate, GraspResult
from .samplers.base_sampler import BaseSampler


@dataclass(frozen=True)
class CollectionProgress:
    """Snapshot passed to the progress callback after every attempt."""

    attempts: int
    successes: int
    failures: int
    target_per_class: int | None
    target_attempts: int | None
    last_result: GraspResult
    elapsed_seconds: float

    @property
    def fraction_done(self) -> float:
        if self.target_per_class:
            got = min(self.successes, self.target_per_class) + min(self.failures, self.target_per_class)
            return got / (2 * self.target_per_class)
        if self.target_attempts:
            return self.attempts / self.target_attempts
        return 0.0


ProgressCallback = Callable[[CollectionProgress], None]
StopCheck = Callable[[], bool]


class GraspDataCollector:
    """Samples candidates and executes them until a stopping rule is met.

    Two modes:
      * `collect(n)`                - exactly n attempts, unbalanced
      * `collect_balanced(k)`       - keep going until there are k successes
                                      and k failures (or max_attempts is hit),
                                      then return a balanced dataset
    """

    def __init__(self, executor: GraspExecutor, sampler: BaseSampler):
        self._executor = executor
        self._sampler = sampler

    def _run_one(self) -> GraspResult:
        candidate: GraspCandidate = self._sampler.sample_one(self._executor.gripper,
                                                             self._executor.object)
        return self._executor.execute(candidate)

    def collect(self, n_attempts: int, on_progress: ProgressCallback | None = None,
                should_stop: StopCheck | None = None) -> GraspDataset:
        if n_attempts < 1:
            raise InvalidParameterError("number of grasps must be at least 1")
        return self._loop(lambda s, f, a: a >= n_attempts, None, n_attempts,
                          on_progress, should_stop)

    def collect_balanced(self, per_class: int, max_attempts: int | None = None,
                         on_progress: ProgressCallback | None = None,
                         should_stop: StopCheck | None = None) -> GraspDataset:
        if per_class < 1:
            raise InvalidParameterError("samples per class must be at least 1")
        max_attempts = max_attempts or per_class * 40
        raw = self._loop(lambda s, f, a: (s >= per_class and f >= per_class) or a >= max_attempts,
                         per_class, max_attempts, on_progress, should_stop)
        counts = raw.class_counts()
        return raw.balanced(per_class=min(per_class, *counts.values()))

    def _loop(self, done, per_class, target_attempts, on_progress, should_stop) -> GraspDataset:
        dataset = GraspDataset()
        successes = failures = attempts = 0
        start = time.perf_counter()
        while not done(successes, failures, attempts):
            if should_stop is not None and should_stop():
                raise SimulationCancelled(f"stopped after {attempts} attempts")
            result = self._run_one()
            attempts += 1
            if result.success:
                successes += 1
            else:
                failures += 1
            # in balanced mode, skip rows of a class that is already full
            if per_class is None or (successes <= per_class if result.success else failures <= per_class):
                dataset.add(result)
            if on_progress is not None:
                on_progress(CollectionProgress(attempts, successes, failures, per_class,
                                               target_attempts, result,
                                               time.perf_counter() - start))
        return dataset
