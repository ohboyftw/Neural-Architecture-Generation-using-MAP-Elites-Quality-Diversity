"""ProcessPoolRunner — parallel evaluation via concurrent.futures.ProcessPoolExecutor."""

from __future__ import annotations

import logging
import os
from concurrent.futures import BrokenExecutor, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

from nagme.core import Evaluator, FitnessResult

logger = logging.getLogger(__name__)

# Per-worker global: set by _worker_init; read by _worker_evaluate.
_WORKER_EVALUATOR: Evaluator | None = None


def _worker_init(evaluator: Evaluator) -> None:
    """ProcessPool initializer: cache evaluator + run one-time setup."""
    global _WORKER_EVALUATOR
    _WORKER_EVALUATOR = evaluator
    try:
        evaluator.setup()
    except Exception as exc:  # setup failure is reported per-task, not here
        logger.warning("worker setup raised: %r", exc)


def _worker_evaluate(idx_and_genome):
    """Task body: returns (idx, FitnessResult). Never raises."""
    idx, genome = idx_and_genome
    ev = _WORKER_EVALUATOR
    if ev is None:
        return idx, FitnessResult(
            score=float("-inf"), error="worker evaluator not initialized"
        )
    try:
        return idx, ev.evaluate(genome)
    except Exception as exc:
        return idx, FitnessResult(
            score=float("-inf"), error=f"evaluator raised: {exc!r}"
        )


class ProcessPoolRunner:
    """Parallel evaluation via ProcessPoolExecutor.

    Each worker runs evaluator.setup() once (initializer) and evaluator.evaluate(g)
    per task. Evaluator + genomes must be picklable. Order preserved by index.
    """

    def __init__(self, num_workers: int | None = None) -> None:
        if num_workers is not None and num_workers < 1:
            raise ValueError(f"num_workers must be >= 1, got {num_workers}")
        self._num_workers = num_workers or (os.cpu_count() or 2)

    def evaluate_batch(
        self, genomes: list, evaluator: Evaluator
    ) -> list[FitnessResult]:
        if not genomes:
            return []
        n = len(genomes)
        results: list[FitnessResult | None] = [None] * n

        try:
            with ProcessPoolExecutor(
                max_workers=self._num_workers,
                initializer=_worker_init,
                initargs=(evaluator,),
            ) as pool:
                futures = {
                    pool.submit(_worker_evaluate, (i, g)): i
                    for i, g in enumerate(genomes)
                }
                for fut in futures:
                    i = futures[fut]
                    try:
                        idx, result = fut.result()
                        results[idx] = result
                    except (BrokenProcessPool, BrokenExecutor) as exc:
                        results[i] = FitnessResult(
                            score=float("-inf"),
                            error=f"worker died: {exc!r}",
                        )
                    except Exception as exc:
                        results[i] = FitnessResult(
                            score=float("-inf"),
                            error=f"worker raised: {exc!r}",
                        )
        except (BrokenProcessPool, BrokenExecutor) as exc:
            # Pool itself failed during startup/shutdown.
            for i in range(n):
                if results[i] is None:
                    results[i] = FitnessResult(
                        score=float("-inf"),
                        error=f"pool broken: {exc!r}",
                    )

        for i in range(n):
            if results[i] is None:
                results[i] = FitnessResult(
                    score=float("-inf"), error="no result returned"
                )
        return results  # type: ignore[return-value]
