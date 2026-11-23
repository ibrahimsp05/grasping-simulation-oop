"""Turn simulated grasps into labelled datasets (no PyQt, no file I/O)."""

from dataclasses import dataclass
from typing import Callable, Optional

import pandas as pd

import config
from model.ml import dataset
from model.simulation.environment import Environment
from model.simulation.grasp_executor import GraspExecutor, GraspResult
from model.simulation.grippers.base_gripper import BaseGripper
from model.simulation.objects.base_object import BaseObject
from model.simulation.samplers.base_sampler import BaseSampler

ProgressCallback = Callable[[int, int], None]  # (samples collected, samples wanted)


@dataclass
class GenerationStats:
    """What happened while generating, for logs and reports."""

    attempts: int = 0
    successes: int = 0
    failures: int = 0
    invalid: int = 0

    @property
    def success_rate(self) -> float:
        """Share of valid grasps that succeeded (0 if there were none)."""
        valid = self.successes + self.failures
        return self.successes / valid if valid else 0.0


class DatasetGenerator:
    """Samples grasps, executes them and collects the labelled results.

    The object is reloaded and left to settle before every attempt, so grasps
    are independent. Invalid runs (simulation glitches) are counted, not kept.
    """

    def __init__(
        self,
        env: Environment,
        gripper: BaseGripper,
        obj: BaseObject,
        sampler: BaseSampler,
    ) -> None:
        self.env = env
        self.gripper = gripper
        self.obj = obj
        self.sampler = sampler
        self.executor = GraspExecutor(env)
        self.stats = GenerationStats()

    def generate_balanced(
        self,
        per_class: int = config.SAMPLES_PER_CLASS,
        on_progress: Optional[ProgressCallback] = None,
        shuffle_seed: Optional[int] = None,
    ) -> pd.DataFrame:
        """Run grasps until there are `per_class` successes and `per_class` failures.

        Grasps of a class that is already full are dropped, so the result is
        exactly balanced. The rows are shuffled; pass `shuffle_seed` to make the
        row order reproducible. Raises RuntimeError if a class stays too rare
        (e.g. a gripper that almost never succeeds on this object).
        """
        kept = {True: [], False: []}
        max_attempts = per_class * 2 * config.MAX_ATTEMPTS_FACTOR

        while min(len(rows) for rows in kept.values()) < per_class:
            if self.stats.attempts >= max_attempts:
                raise RuntimeError(
                    f"gave up after {max_attempts} grasps with "
                    f"{len(kept[True])} successes and {len(kept[False])} failures "
                    f"(wanted {per_class} of each)"
                )
            result = self._try_one()
            if result is None or len(kept[result.success]) >= per_class:
                continue
            kept[result.success].append(result)
            if on_progress:
                on_progress(len(kept[True]) + len(kept[False]), 2 * per_class)

        frame = self._to_frame(kept[True] + kept[False])
        # balance() also shuffles the two classes together
        return dataset.balance(frame, per_class, seed=shuffle_seed)

    def generate(
        self, n_grasps: int, on_progress: Optional[ProgressCallback] = None
    ) -> pd.DataFrame:
        """Run grasps until there are `n_grasps` valid ones, keeping the natural mix.

        Used for the test set, which must reflect what the sampler really produces.
        """
        results = []
        max_attempts = n_grasps * config.MAX_ATTEMPTS_FACTOR
        while len(results) < n_grasps:
            if self.stats.attempts >= max_attempts:
                raise RuntimeError(
                    f"gave up after {max_attempts} grasps ({self.stats.invalid} invalid)"
                )
            result = self._try_one()
            if result is not None:
                results.append(result)
                if on_progress:
                    on_progress(len(results), n_grasps)
        return self._to_frame(results)

    # ---- internals ----
    def _try_one(self) -> Optional[GraspResult]:
        """Execute one sampled grasp. Returns its result, or None if invalid."""
        self.obj.load()
        try:
            self.env.step(config.SETTLE_SECONDS)
            grasp = self.sampler.sample(1, self.obj, self.gripper)[0]
            result = self.executor.execute(self.gripper, self.obj, grasp)
        finally:
            self.obj.remove()

        self.stats.attempts += 1
        if not result.valid:
            self.stats.invalid += 1
            return None
        if result.success:
            self.stats.successes += 1
        else:
            self.stats.failures += 1
        return result

    @staticmethod
    def _to_frame(results: list) -> pd.DataFrame:
        return dataset.build_frame(
            [r.features() for r in results], [int(r.success) for r in results]
        )
