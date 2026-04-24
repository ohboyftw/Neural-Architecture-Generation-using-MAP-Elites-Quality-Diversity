"""Core protocols and contracts for NAGME's MAP-Elites engine.

Boundaries B1–B4 from DESIGN.md. Every search-space integration must satisfy these
protocols; the engine knows nothing about specific architectures (CNNs, transformers,
OpenMythos, etc.) — only that genomes are hashable + serializable, mutators produce
new genomes, behavior functions return fixed-length descriptors, and fitness
functions return typed results.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Any, Generic, Protocol, TypeAlias, TypeVar, runtime_checkable

from pydantic import BaseModel, Field


@runtime_checkable
class Genome(Protocol):
    """B1: a search-space point. Stable id + JSON-roundtrippable."""

    arch_id: str

    def to_dict(self) -> dict[str, Any]: ...

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Genome: ...


G = TypeVar("G", bound=Genome)


@runtime_checkable
class Mutator(Protocol[G]):
    """B2: produces a new genome of the same concrete type."""

    def mutate(self, genome: G) -> G: ...


BehaviorFn: TypeAlias = Callable[[Any], tuple[float, ...]]
"""B3: genome -> fixed-length tuple of finite floats."""


class FitnessResult(BaseModel):
    """B4: typed fitness output. Engine never sees a raw dict.

    `score` is what MAP-Elites optimizes. On graceful failure, set `error` and
    leave `score` at -inf so the grid never accepts a broken genome as elite.
    `metadata` is JSON-serializable for grid persistence.
    """

    model_config = {"arbitrary_types_allowed": False}

    score: float
    metadata: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None

    def is_valid(self) -> bool:
        import math

        return self.error is None and math.isfinite(self.score)


FitnessFn: TypeAlias = Callable[[Any], FitnessResult]
"""B4: genome -> FitnessResult. Must never raise; failures populate `error`."""


@runtime_checkable
class Evaluator(Protocol[G]):
    """B6: stateful fitness evaluator with lifecycle hooks.

    Prefer plain FitnessFn for stateless pure functions. Use Evaluator when
    fitness computation needs setup (GPU warm-up, dataset prime, DB connect)
    or teardown (cleanup, flush, close).
    """

    def setup(self) -> None: ...
    def evaluate(self, genome: G) -> FitnessResult: ...
    def teardown(self) -> None: ...


class FunctionEvaluator(Generic[G]):
    """Lift a plain FitnessFn into the Evaluator protocol. setup/teardown no-op."""

    def __init__(self, fn: FitnessFn) -> None:
        self._fn = fn

    def setup(self) -> None:
        return None

    def evaluate(self, genome: G) -> FitnessResult:
        return self._fn(genome)

    def teardown(self) -> None:
        return None


def as_fitness_fn(evaluator: Evaluator[G]) -> FitnessFn:
    """Wrap an Evaluator's evaluate() as a FitnessFn that never raises.

    Any exception from evaluator.evaluate() becomes a graceful
    FitnessResult(score=-inf, error=repr(exc)). Use this to hand an
    Evaluator to Searcher, which expects FitnessFn semantics.
    """

    def fn(genome):
        try:
            return evaluator.evaluate(genome)
        except Exception as exc:  # boundary: enforce never-raises
            return FitnessResult(
                score=float("-inf"),
                error=f"evaluator raised: {exc!r}",
            )

    return fn


class EvaluatorContext(AbstractContextManager, Generic[G]):
    """Context manager that runs setup() on enter and teardown() on exit.

    Yields an `as_fitness_fn(evaluator)`-style FitnessFn so the body can
    drive a Searcher without writing setup/teardown boilerplate.
    """

    def __init__(self, evaluator: Evaluator[G]) -> None:
        self._evaluator = evaluator

    def __enter__(self) -> FitnessFn:
        self._evaluator.setup()
        return as_fitness_fn(self._evaluator)

    def __exit__(self, exc_type, exc, tb) -> bool:
        self._evaluator.teardown()
        return False  # do not suppress upstream exceptions
