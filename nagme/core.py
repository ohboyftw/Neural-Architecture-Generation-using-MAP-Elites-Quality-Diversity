"""Core protocols and contracts for NAGME's MAP-Elites engine.

Boundaries B1–B4 from DESIGN.md. Every search-space integration must satisfy these
protocols; the engine knows nothing about specific architectures (CNNs, transformers,
OpenMythos, etc.) — only that genomes are hashable + serializable, mutators produce
new genomes, behavior functions return fixed-length descriptors, and fitness
functions return typed results.
"""

from __future__ import annotations

from typing import Any, Callable, Protocol, TypeAlias, TypeVar, runtime_checkable

from pydantic import BaseModel, Field


@runtime_checkable
class Genome(Protocol):
    """B1: a search-space point. Stable id + JSON-roundtrippable."""

    arch_id: str

    def to_dict(self) -> dict[str, Any]: ...

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Genome": ...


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
