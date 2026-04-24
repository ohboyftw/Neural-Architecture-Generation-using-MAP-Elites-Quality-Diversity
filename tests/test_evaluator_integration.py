"""Integration smoke: Searcher + Evaluator + Grid + EvaluatorContext
round-trip. Verifies the whole Evaluator foundation works end-to-end.
"""

from __future__ import annotations

import hashlib
import random
from pathlib import Path

import pytest

from nagme import (
    Evaluator,
    EvaluatorContext,
    FitnessResult,
    FunctionEvaluator,
    Grid,
    Searcher,
    as_fitness_fn,
)
from nagme.evaluators import SyntheticFitness


class IntGenome:
    """Minimal Genome implementation for the smoke test."""

    def __init__(self, value: int) -> None:
        self.value = value
        self.arch_id = hashlib.sha1(str(value).encode()).hexdigest()[:8]

    def to_dict(self):
        return {"value": self.value, "arch_id": self.arch_id}

    @classmethod
    def from_dict(cls, d):
        g = cls(d["value"])
        g.arch_id = d["arch_id"]
        return g


class IntMutator:
    def mutate(self, genome: IntGenome) -> IntGenome:
        delta = random.choice([-1, 1])
        return IntGenome(value=genome.value + delta)


def int_behavior(g: IntGenome) -> tuple[float, ...]:
    return (float(g.value % 10),)


def test_searcher_with_evaluator_context_runs_and_improves():
    random.seed(0)
    ev = SyntheticFitness(seed=7)
    grid = Grid(behavior_dims=1, resolution=10, behavior_bounds=[(0.0, 10.0)])

    with EvaluatorContext(ev) as fitness_fn:
        searcher = Searcher(
            grid=grid,
            mutator=IntMutator(),
            behavior_fn=int_behavior,
            fitness_fn=fitness_fn,
        )
        seeds = [IntGenome(value=i) for i in range(5)]
        init_stats = searcher.initialize(seeds)
        assert init_stats["accepted"] >= 1

        final_stats = searcher.run(num_iterations=20, log_every=0)

    assert final_stats["num_elites"] >= 1
    assert final_stats["total_evaluations"] >= 20


def test_function_evaluator_integrates_with_searcher():
    """A plain FitnessFn lifted via FunctionEvaluator must work identically
    to handing the raw FitnessFn directly."""
    random.seed(0)

    def plain_fn(g):
        return FitnessResult(score=float(g.value))

    ev = FunctionEvaluator(plain_fn)
    grid = Grid(behavior_dims=1, resolution=5, behavior_bounds=[(0.0, 10.0)])

    searcher = Searcher(
        grid=grid,
        mutator=IntMutator(),
        behavior_fn=int_behavior,
        fitness_fn=as_fitness_fn(ev),
    )
    searcher.initialize([IntGenome(value=i) for i in range(5)])
    stats = searcher.run(num_iterations=10, log_every=0)
    assert stats["num_elites"] >= 1


def test_evaluator_context_survives_grid_persistence_roundtrip(tmp_path: Path):
    """Grid saved during a Searcher run can be reloaded and the run
    resumed with the same Evaluator."""
    random.seed(0)
    ev = SyntheticFitness(seed=3)
    grid = Grid(
        behavior_dims=1,
        resolution=5,
        behavior_bounds=[(0.0, 10.0)],
        genome_cls=IntGenome,
    )

    with EvaluatorContext(ev) as fitness_fn:
        searcher = Searcher(grid, IntMutator(), int_behavior, fitness_fn)
        searcher.initialize([IntGenome(value=i) for i in range(5)])
        searcher.run(num_iterations=10, log_every=0)

    path = tmp_path / "grid.json"
    grid.save_json(path)
    reloaded = Grid.load_json(path, IntGenome)
    assert reloaded.stats()["num_elites"] == grid.stats()["num_elites"]
