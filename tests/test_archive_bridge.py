"""Tests for nagme.archive_bridge — Grid <-> SparseArchiveGrid conversion."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from nagme.archive_bridge import grid_to_sparse, sparse_to_grid
from nagme.mapelites import Elite, Grid
from nagme.router.archive import SparseArchiveGrid
from nagme.router.behavior import BehaviorVector, FitnessTuple, RouterConfig


@dataclass
class _G:
    """Minimal Genome impl for tests."""

    arch_id: str
    payload: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {"arch_id": self.arch_id, "payload": self.payload}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "_G":
        return cls(arch_id=d["arch_id"], payload=d["payload"])


def _bv(latency: str = "5-20s", cost: str = "<0.001", task: str = "reasoning") -> BehaviorVector:
    return BehaviorVector(
        latency_bucket=latency,
        cost_bucket=cost,
        task_type=task,
        context_size="1-8k",
        tool_usage="none",
    )


def _make_grid_with_unique_cells(n: int) -> Grid[_G]:
    """Build a Grid with n elites, each in its own continuous bucket."""
    grid: Grid[_G] = Grid(behavior_dims=1, resolution=10, behavior_bounds=[(0.0, 1.0)])
    spots = [0.05, 0.25, 0.45, 0.65, 0.85]
    for i in range(n):
        grid.add(_G(arch_id=f"g{i}", payload=i), fitness=float(i), behavior=(spots[i],))
    return grid


# ---------------------------------------------------------------------------
# Acceptance tests
# ---------------------------------------------------------------------------


def test_roundtrip_preserves_elite_count(tmp_path: Path) -> None:
    grid = _make_grid_with_unique_cells(5)
    assert len(grid._cells) == 5

    # Each elite gets a distinct sparse cell (vary task_type by index).
    task_axes = ("trivial", "general", "reasoning", "code_fast", "code_deep")

    def cell_key_fn(elite: Elite[_G]) -> str:
        return _bv(task=task_axes[elite.genome.payload]).cell_key()

    archive = grid_to_sparse(grid, cell_key_fn, tmp_path / "arc.sqlite")
    assert archive.cell_count() == 5

    spots = [0.05, 0.25, 0.45, 0.65, 0.85]
    grid2 = sparse_to_grid(
        archive,
        genome_cls=_G,
        behavior_fn=lambda g: (spots[g.payload],),
        behavior_bounds=[(0.0, 1.0)],
        resolution=10,
    )
    assert len(grid2._cells) == 5


def test_best_fitness_per_sparse_cell(tmp_path: Path) -> None:
    """When multiple grid elites collide into one sparse cell, max-fitness wins."""
    grid: Grid[_G] = Grid(behavior_dims=1, resolution=10, behavior_bounds=[(0.0, 1.0)])
    # Three elites in three distinct continuous cells, but all map to same sparse cell.
    grid.add(_G("a", 0), fitness=1.0, behavior=(0.05,))
    grid.add(_G("b", 1), fitness=4.5, behavior=(0.45,))
    grid.add(_G("c", 2), fitness=2.0, behavior=(0.85,))
    assert len(grid._cells) == 3

    fixed_bv = _bv()

    def cell_key_fn(_elite: Elite[_G]) -> str:
        return fixed_bv.cell_key()

    archive = grid_to_sparse(grid, cell_key_fn, tmp_path / "arc.sqlite")
    assert archive.cell_count() == 1

    elite = archive.get_elite(fixed_bv)
    assert elite is not None
    assert elite.fitness.judge_score == 4.5
    assert elite.config.extras["genome"]["arch_id"] == "b"


def test_pareto_collision_keeps_dominator(tmp_path: Path) -> None:
    """Sparse archive's Pareto rule: a non-dominating later entry must NOT replace."""
    grid: Grid[_G] = Grid(behavior_dims=1, resolution=10, behavior_bounds=[(0.0, 1.0)])
    # First elite: high judge_score, low latency -> Pareto-dominant.
    grid.add(
        _G("dom", 0),
        fitness=4.0,
        behavior=(0.1,),
        metadata={"p50_latency_ms": 1000.0, "cost_usd": 0.0},
    )
    # Second elite: lower judge_score, higher latency -> dominated. Must not replace.
    grid.add(
        _G("dominated", 1),
        fitness=3.0,
        behavior=(0.5,),
        metadata={"p50_latency_ms": 5000.0, "cost_usd": 0.001},
    )

    fixed_bv = _bv()

    def cell_key_fn(_elite: Elite[_G]) -> str:
        return fixed_bv.cell_key()

    archive = grid_to_sparse(grid, cell_key_fn, tmp_path / "arc.sqlite")
    assert archive.cell_count() == 1
    elite = archive.get_elite(fixed_bv)
    assert elite is not None
    # The dominator must remain regardless of insertion order.
    assert elite.config.extras["genome"]["arch_id"] == "dom"
    assert elite.fitness.judge_score == 4.0


def test_empty_archive_yields_empty_grid() -> None:
    archive = SparseArchiveGrid(path=None)
    grid = sparse_to_grid(
        archive,
        genome_cls=_G,
        behavior_fn=lambda g: (0.0,),
        behavior_bounds=[(0.0, 1.0)],
        resolution=4,
    )
    assert isinstance(grid, Grid)
    assert len(grid._cells) == 0
    assert grid.behavior_dims == 1
    assert grid.resolution == 4
