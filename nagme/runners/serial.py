"""SerialRunner — sequential evaluation, no concurrency."""

from __future__ import annotations

from nagme.core import Evaluator, FitnessResult, as_fitness_fn


class SerialRunner:
    """Sequential evaluation. Default — no concurrency bugs by construction."""

    def evaluate_batch(
        self, genomes: list, evaluator: Evaluator
    ) -> list[FitnessResult]:
        fn = as_fitness_fn(evaluator)
        return [fn(g) for g in genomes]
