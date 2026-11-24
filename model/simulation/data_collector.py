"""Builds a labelled dataset by sampling and executing many grasps."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

from .dataset import GraspDataset
from .exceptions import InvalidParameterError, SimulationCancelled
from .grasp_executor import GraspExecutor
from .sampler import BaseSampler


@dataclass(frozen=True)
class CollectionProgress:
    """Sent to the progress callback after every attempt (e.g. for a progress bar)."""

    attempts: int
    successes: int
    failures: int
    per_class: int | None        # balanced mode: rows wanted of each label
    max_attempts: int            # attempt limit
    elapsed_seconds: float

    @property
    def fraction_done(self) -> float:
        if self.per_class:
            got = min(self.successes, self.per_class) + min(self.failures, self.per_class)
            return got / (2 * self.per_class)
        return self.attempts / self.max_attempts


class GraspDataCollector:
    """Samples candidates and executes them until a stopping rule is met."""

    def __init__(self, executor: GraspExecutor, sampler: BaseSampler):
        self._executor = executor
        self._sampler = sampler

    def collect(self, n_attempts: int, on_progress=None, should_stop=None) -> GraspDataset:
        """Exactly n attempts, whatever the outcomes (unbalanced)."""
        if n_attempts < 1:
            raise InvalidParameterError("number of grasps must be at least 1")
        return self._run(None, n_attempts, on_progress, should_stop)

    def collect_balanced(self, per_class: int, max_attempts: int | None = None,
                         on_progress=None, should_stop=None) -> GraspDataset:
        """Keep going until there are `per_class` successes AND failures
        (or the attempt limit is hit), then return a balanced dataset.
        Random grasps succeed rarely, so many failures are thrown away."""
        if per_class < 1:
            raise InvalidParameterError("samples per class must be at least 1")
        raw = self._run(per_class, max_attempts or per_class * 40, on_progress, should_stop)
        return raw.balanced(per_class=min(per_class, *raw.class_counts().values()))

    def _run(self, per_class: int | None, max_attempts: int,
             on_progress: Callable[[CollectionProgress], None] | None,
             should_stop: Callable[[], bool] | None) -> GraspDataset:
        results = []
        successes = failures = attempts = 0
        start = time.perf_counter()
        while attempts < max_attempts:
            if per_class is not None and successes >= per_class and failures >= per_class:
                break
            if should_stop is not None and should_stop():
                raise SimulationCancelled(f"stopped after {attempts} attempts")
            result = self._executor.execute(
                self._sampler.sample_one(self._executor.gripper, self._executor.object))
            attempts += 1
            successes += result.success
            failures += not result.success
            # in balanced mode, skip rows of a label we already have enough of
            count = successes if result.success else failures
            if per_class is None or count <= per_class:
                results.append(result)
            if on_progress is not None:
                on_progress(CollectionProgress(attempts, successes, failures, per_class,
                                               max_attempts, time.perf_counter() - start))
        return GraspDataset.from_results(results)
