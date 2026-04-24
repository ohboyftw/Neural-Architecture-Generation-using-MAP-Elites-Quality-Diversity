"""Runner protocol — batch-evaluation backend contract."""

from __future__ import annotations

from typing import Protocol, TypeVar, runtime_checkable

from nagme.core import Evaluator, FitnessResult, Genome

G = TypeVar("G", bound=Genome)


@runtime_checkable
class Runner(Protocol[G]):
    """Batch-evaluation backend for a Searcher.

    Contract:
      * evaluate_batch is order-preserving: results[i] matches genomes[i].
      * Worker exceptions become FitnessResult(score=-inf, error=...); never raise.
      * Implementations must be safe to call repeatedly without re-setup.
    """

    def evaluate_batch(
        self, genomes: list[G], evaluator: Evaluator[G]
    ) -> list[FitnessResult]: ...
