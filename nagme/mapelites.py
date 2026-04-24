"""Generic MAP-Elites grid + searcher.

Coupled to nothing except `nagme.core` protocols. Same engine drives the legacy
NAGME architecture space and the OpenMythos config space.

Boundary B5 (grid persistence) is enforced by `Grid.save_json` / `Grid.load_json`
with explicit `version` field and list-encoded tuple keys (legacy code's string
parsing breaks on single-element tuples; this format does not).
"""

from __future__ import annotations

import json
import logging
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Generic, TypeVar

from nagme.core import BehaviorFn, FitnessFn, FitnessResult, Genome, Mutator

logger = logging.getLogger(__name__)

G = TypeVar("G", bound=Genome)

GRID_VERSION = "1"


@dataclass
class Elite(Generic[G]):
    """A stored grid entry."""

    genome: G
    fitness: float
    behavior: tuple[float, ...]
    metadata: dict[str, Any] = field(default_factory=dict)


class Grid(Generic[G]):
    """MAP-Elites grid indexed by discretized behavior descriptors."""

    def __init__(
        self,
        behavior_dims: int,
        resolution: int = 10,
        behavior_bounds: list[tuple[float, float]] | None = None,
        genome_cls: type[G] | None = None,
    ):
        if behavior_dims < 1:
            raise ValueError(f"behavior_dims must be >= 1, got {behavior_dims}")
        self.behavior_dims = behavior_dims
        self.resolution = resolution
        self.behavior_bounds = behavior_bounds or [(0.0, 1.0)] * behavior_dims
        if len(self.behavior_bounds) != behavior_dims:
            raise ValueError("behavior_bounds length must equal behavior_dims")
        self.genome_cls = genome_cls
        self._cells: dict[tuple[int, ...], Elite[G]] = {}
        self.total_evaluations = 0
        self.improvements = 0

    def _cell_index(self, behavior: tuple[float, ...]) -> tuple[int, ...]:
        if len(behavior) != self.behavior_dims:
            raise ValueError(f"behavior dim {len(behavior)} != {self.behavior_dims}")
        idx = []
        for b, (low, high) in zip(behavior, self.behavior_bounds, strict=True):
            if not math.isfinite(b):
                raise ValueError(f"non-finite behavior value: {b}")
            normalized = (b - low) / max(high - low, 1e-10)
            normalized = max(0.0, min(1.0, normalized))
            idx.append(int(normalized * (self.resolution - 1)))
        return tuple(idx)

    def add(
        self,
        genome: G,
        fitness: float,
        behavior: tuple[float, ...],
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        """Add genome if cell empty or fitness improves. Returns True on accept."""
        if not math.isfinite(fitness):
            self.total_evaluations += 1
            return False
        cell = self._cell_index(behavior)
        self.total_evaluations += 1
        existing = self._cells.get(cell)
        if existing is None or fitness > existing.fitness:
            self._cells[cell] = Elite(
                genome=genome, fitness=fitness, behavior=behavior, metadata=metadata or {}
            )
            self.improvements += 1
            return True
        return False

    def sample_elite(self) -> G | None:
        if not self._cells:
            return None
        return random.choice(list(self._cells.values())).genome

    def sample_elites(self, n: int) -> list[G]:
        if not self._cells:
            return []
        return [e.genome for e in random.choices(list(self._cells.values()), k=n)]

    def top_k(self, k: int) -> list[Elite[G]]:
        return sorted(self._cells.values(), key=lambda e: e.fitness, reverse=True)[:k]

    def coverage(self) -> float:
        return len(self._cells) / (self.resolution**self.behavior_dims)

    def qd_score(self) -> float:
        return sum(e.fitness for e in self._cells.values())

    def stats(self) -> dict[str, Any]:
        if not self._cells:
            return {
                "num_elites": 0,
                "coverage": 0.0,
                "qd_score": 0.0,
                "max_fitness": 0.0,
                "mean_fitness": 0.0,
                "total_evaluations": self.total_evaluations,
                "improvements": self.improvements,
            }
        fits = [e.fitness for e in self._cells.values()]
        return {
            "num_elites": len(self._cells),
            "coverage": self.coverage(),
            "qd_score": self.qd_score(),
            "max_fitness": max(fits),
            "mean_fitness": sum(fits) / len(fits),
            "total_evaluations": self.total_evaluations,
            "improvements": self.improvements,
        }

    def save_json(self, path: str | Path) -> None:
        """B5 contract: explicit version, list-encoded tuple keys."""
        data = {
            "version": GRID_VERSION,
            "behavior_dims": self.behavior_dims,
            "resolution": self.resolution,
            "behavior_bounds": [list(b) for b in self.behavior_bounds],
            "genome_cls": (
                f"{self.genome_cls.__module__}.{self.genome_cls.__qualname__}"
                if self.genome_cls
                else None
            ),
            "elites": [
                {
                    "cell_idx": list(cell),
                    "fitness": e.fitness,
                    "genome": e.genome.to_dict(),
                    "behavior": list(e.behavior),
                    "metadata": e.metadata,
                }
                for cell, e in self._cells.items()
            ],
            "stats": {
                "total_evaluations": self.total_evaluations,
                "improvements": self.improvements,
            },
        }
        Path(path).write_text(json.dumps(data, indent=2))

    @classmethod
    def load_json(cls, path: str | Path, genome_cls: type[G]) -> Grid[G]:
        data = json.loads(Path(path).read_text())
        if data.get("version") != GRID_VERSION:
            raise ValueError(
                f"grid format version mismatch: {data.get('version')} != {GRID_VERSION}"
            )
        bounds = [tuple(b) for b in data["behavior_bounds"]]
        grid = cls(
            behavior_dims=data["behavior_dims"],
            resolution=data["resolution"],
            behavior_bounds=bounds,
            genome_cls=genome_cls,
        )
        grid.total_evaluations = data["stats"]["total_evaluations"]
        grid.improvements = data["stats"]["improvements"]
        for elite in data["elites"]:
            cell = tuple(elite["cell_idx"])
            grid._cells[cell] = Elite(
                genome=genome_cls.from_dict(elite["genome"]),
                fitness=elite["fitness"],
                behavior=tuple(elite["behavior"]),
                metadata=elite.get("metadata", {}),
            )
        return grid


class Searcher(Generic[G]):
    """Drives MAP-Elites: sample → mutate → eval → place. No I/O assumptions."""

    def __init__(
        self,
        grid: Grid[G],
        mutator: Mutator[G],
        behavior_fn: BehaviorFn,
        fitness_fn: FitnessFn,
        random_genome_fn: Callable[[], G] | None = None,  # noqa: F821
        runner: Any | None = None,
    ):
        self.grid = grid
        self.mutator = mutator
        self.behavior_fn = behavior_fn
        self.fitness_fn = fitness_fn
        self.random_genome_fn = random_genome_fn
        self.runner = runner

    def initialize(self, seeds: list[G]) -> dict[str, Any]:
        """Seed the archive with a list of genomes (e.g., random or RLM-generated)."""
        accepted = 0
        for g in seeds:
            result = self._evaluate(g)
            if result.is_valid() and self.grid.add(
                g, result.score, self.behavior_fn(g), result.metadata
            ):
                accepted += 1
        return {"seeded": len(seeds), "accepted": accepted, **self.grid.stats()}

    def step(self) -> dict[str, Any]:
        """One iteration: sample parent, mutate, evaluate, place."""
        parent = self.grid.sample_elite()
        if parent is None:
            if self.random_genome_fn is None:
                return {"improved": False, "error": "empty grid + no random_genome_fn"}
            parent = self.random_genome_fn()
        child = self.mutator.mutate(parent)
        result = self._evaluate(child)
        if not result.is_valid():
            return {"improved": False, "error": result.error, "child_id": child.arch_id}
        behavior = self.behavior_fn(child)
        improved = self.grid.add(child, result.score, behavior, result.metadata)
        return {
            "improved": improved,
            "score": result.score,
            "behavior": behavior,
            "child_id": child.arch_id,
        }

    def step_batch(self, n: int) -> list[dict[str, Any]]:
        """Batched iteration using self.runner. Falls back to n step() calls."""
        if self.runner is None or n <= 0:
            return [self.step() for _ in range(max(0, n))]

        parents: list[G] = []
        for _ in range(n):
            parent = self.grid.sample_elite()
            if parent is None:
                if self.random_genome_fn is None:
                    return [{"improved": False, "error": "empty grid + no random_genome_fn"}]
                parent = self.random_genome_fn()
            parents.append(parent)

        children = [self.mutator.mutate(p) for p in parents]

        from nagme.core import FunctionEvaluator

        evaluator = FunctionEvaluator(self.fitness_fn)
        results = self.runner.evaluate_batch(children, evaluator)

        outcomes: list[dict[str, Any]] = []
        for child, result in zip(children, results, strict=True):
            if not result.is_valid():
                outcomes.append(
                    {"improved": False, "error": result.error, "child_id": child.arch_id}
                )
                continue
            behavior = self.behavior_fn(child)
            improved = self.grid.add(child, result.score, behavior, result.metadata)
            outcomes.append(
                {
                    "improved": improved,
                    "score": result.score,
                    "behavior": behavior,
                    "child_id": child.arch_id,
                }
            )
        return outcomes

    def run(self, num_iterations: int, log_every: int = 10) -> dict[str, Any]:
        """Run num_iterations of MAP-Elites. Returns final stats."""
        for i in range(num_iterations):
            self.step()
            if log_every and i % log_every == 0:
                logger.info("iter %d: %s", i, self.grid.stats())
        return self.grid.stats()

    def _evaluate(self, genome: G) -> FitnessResult:
        try:
            return self.fitness_fn(genome)
        except Exception as exc:  # fitness_fn contract says it must not raise; defend at boundary
            logger.warning("fitness_fn raised on %s: %s", genome.arch_id, exc)
            return FitnessResult(score=float("-inf"), error=f"fitness_fn raised: {exc!r}")
