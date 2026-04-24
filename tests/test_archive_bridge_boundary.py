"""Boundary contract tests for nagme.archive_bridge.

Verifies the Grid <-> SparseArchiveGrid bridge at the interface level:
output types are live objects (not duck types), round-trip preserves elites
with Pareto-dominance semantics, and the Elite dataclass consumed by
cell_key_fn exposes the documented fields.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from nagme.archive_bridge import grid_to_sparse, sparse_to_grid
from nagme.mapelites import Elite as GridElite
from nagme.mapelites import Grid
from nagme.router.archive import SparseArchiveGrid
from nagme.router.behavior import BehaviorVector, FitnessTuple, RouterConfig


@dataclass
class _G:
    arch_id: str
    payload: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {"arch_id": self.arch_id, "payload": self.payload}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "_G":
        return cls(arch_id=d["arch_id"], payload=d["payload"])


def _bv(task: str = "reasoning") -> BehaviorVector:
    return BehaviorVector(
        latency_bucket="5-20s",
        cost_bucket="<0.001",
        task_type=task,
        context_size="1-8k",
        tool_usage="none",
    )


# ---------------------------------------------------------------------------
# grid_to_sparse output is a live SparseArchiveGrid
# ---------------------------------------------------------------------------


def test_grid_to_sparse_returns_sparse_archive_grid_instance(tmp_path: Path) -> None:
    grid: Grid[_G] = Grid(behavior_dims=1, resolution=4, behavior_bounds=[(0.0, 1.0)])
    grid.add(_G("a", 0), fitness=1.0, behavior=(0.1,))
    archive = grid_to_sparse(grid, lambda e: _bv().cell_key(), tmp_path / "a.sqlite")
    assert isinstance(archive, SparseArchiveGrid)


def test_grid_to_sparse_output_accepts_record_outcome_via_add(tmp_path: Path) -> None:
    """The returned archive must be writeable via add() — not a duck-typed stub."""
    grid: Grid[_G] = Grid(behavior_dims=1, resolution=4, behavior_bounds=[(0.0, 1.0)])
    grid.add(_G("a", 0), fitness=1.0, behavior=(0.1,))
    archive = grid_to_sparse(grid, lambda e: _bv().cell_key(), tmp_path / "a.sqlite")

    # Further add() must succeed (contract: archive is a live writer).
    cfg = RouterConfig(paradigm="direct", model="test-model")
    fit = FitnessTuple(judge_score=5.0, p50_latency_ms=100.0, cost_usd=0.0)
    accepted = archive.add(_bv(task="trivial"), cfg, fit)
    assert accepted is True
    assert archive.cell_count() == 2


# ---------------------------------------------------------------------------
# sparse_to_grid output is a live Grid
# ---------------------------------------------------------------------------


def test_sparse_to_grid_returns_grid_instance() -> None:
    archive = SparseArchiveGrid(path=None)
    grid = sparse_to_grid(
        archive,
        genome_cls=_G,
        behavior_fn=lambda g: (0.0,),
        behavior_bounds=[(0.0, 1.0)],
        resolution=4,
    )
    assert isinstance(grid, Grid)


def test_sparse_to_grid_output_accepts_further_add_calls() -> None:
    archive = SparseArchiveGrid(path=None)
    grid = sparse_to_grid(
        archive,
        genome_cls=_G,
        behavior_fn=lambda g: (0.5,),
        behavior_bounds=[(0.0, 1.0)],
        resolution=4,
    )
    # Must accept a new add() call — not a frozen/read-only projection.
    added = grid.add(_G("new", 0), fitness=7.0, behavior=(0.5,))
    assert added is True
    assert len(grid._cells) == 1


# ---------------------------------------------------------------------------
# Elite dataclass consumption by cell_key_fn
# ---------------------------------------------------------------------------


def test_cell_key_fn_receives_grid_elite_dataclass(tmp_path: Path) -> None:
    """cell_key_fn must receive a nagme.mapelites.Elite with genome/fitness/behavior."""
    grid: Grid[_G] = Grid(behavior_dims=1, resolution=4, behavior_bounds=[(0.0, 1.0)])
    grid.add(_G("a", 7), fitness=3.0, behavior=(0.2,), metadata={"k": "v"})

    seen: list[GridElite] = []

    def cell_key_fn(e: GridElite) -> str:
        seen.append(e)
        return _bv().cell_key()

    grid_to_sparse(grid, cell_key_fn, tmp_path / "arc.sqlite")
    assert len(seen) == 1
    received = seen[0]
    assert isinstance(received, GridElite)
    assert received.genome.arch_id == "a"
    assert received.genome.payload == 7
    assert received.fitness == 3.0
    assert received.behavior == (0.2,)
    assert received.metadata == {"k": "v"}


# ---------------------------------------------------------------------------
# Round-trip: elite-count preservation for unique sparse cells
# ---------------------------------------------------------------------------


def test_roundtrip_preserves_unique_cell_count(tmp_path: Path) -> None:
    grid: Grid[_G] = Grid(behavior_dims=1, resolution=10, behavior_bounds=[(0.0, 1.0)])
    spots = [0.05, 0.25, 0.45, 0.65, 0.85]
    for i, s in enumerate(spots):
        grid.add(_G(f"g{i}", i), fitness=float(i), behavior=(s,))
    assert len(grid._cells) == 5

    tasks = ("trivial", "general", "reasoning", "code_fast", "code_deep")

    def cell_key_fn(e: GridElite) -> str:
        return _bv(task=tasks[e.genome.payload]).cell_key()

    archive = grid_to_sparse(grid, cell_key_fn, tmp_path / "arc.sqlite")
    assert archive.cell_count() == 5

    grid2 = sparse_to_grid(
        archive,
        genome_cls=_G,
        behavior_fn=lambda g: (spots[g.payload],),
        behavior_bounds=[(0.0, 1.0)],
        resolution=10,
    )
    assert len(grid2._cells) == 5


# ---------------------------------------------------------------------------
# Pareto-dominance preservation on collision
# ---------------------------------------------------------------------------


def test_roundtrip_preserves_pareto_dominator_on_collision(tmp_path: Path) -> None:
    """When multiple grid cells map to one sparse cell, the Pareto-dominant
    elite survives the round-trip."""
    grid: Grid[_G] = Grid(behavior_dims=1, resolution=10, behavior_bounds=[(0.0, 1.0)])
    # Dominator: high score, low latency/cost.
    grid.add(
        _G("dom", 0),
        fitness=4.5,
        behavior=(0.1,),
        metadata={"p50_latency_ms": 500.0, "cost_usd": 0.0},
    )
    # Dominated: lower score, higher latency.
    grid.add(
        _G("worse", 1),
        fitness=3.0,
        behavior=(0.5,),
        metadata={"p50_latency_ms": 5000.0, "cost_usd": 0.002},
    )

    fixed = _bv()

    def cell_key_fn(_e: GridElite) -> str:
        return fixed.cell_key()

    archive = grid_to_sparse(grid, cell_key_fn, tmp_path / "arc.sqlite")
    assert archive.cell_count() == 1
    elite = archive.get_elite(fixed)
    assert elite is not None
    assert elite.config.extras["genome"]["arch_id"] == "dom"
    assert elite.fitness.judge_score == 4.5


# ---------------------------------------------------------------------------
# Genome rehydration contract
# ---------------------------------------------------------------------------


def test_sparse_to_grid_uses_from_dict_on_genome_cls(tmp_path: Path) -> None:
    """sparse_to_grid must rehydrate via genome_cls.from_dict, not __init__ kwargs."""
    archive = SparseArchiveGrid(path=tmp_path / "a.sqlite")
    cfg = RouterConfig(
        paradigm="p",
        model="m",
        extras={"genome": {"arch_id": "rehydrated", "payload": 42}},
    )
    fit = FitnessTuple(judge_score=1.0, p50_latency_ms=0.0, cost_usd=0.0)
    archive.add(_bv(), cfg, fit)

    grid = sparse_to_grid(
        archive,
        genome_cls=_G,
        behavior_fn=lambda g: (0.0,),
        behavior_bounds=[(0.0, 1.0)],
        resolution=4,
    )
    assert len(grid._cells) == 1
    elite = next(iter(grid._cells.values()))
    assert elite.genome.arch_id == "rehydrated"
    assert elite.genome.payload == 42


def test_sparse_to_grid_skips_elites_without_genome_extras(tmp_path: Path) -> None:
    """Elites written outside the bridge (no 'genome' extras) must be skipped,
    not raise."""
    archive = SparseArchiveGrid(path=tmp_path / "a.sqlite")
    # No 'genome' key in extras.
    cfg = RouterConfig(paradigm="p", model="m")
    fit = FitnessTuple(judge_score=1.0, p50_latency_ms=0.0, cost_usd=0.0)
    archive.add(_bv(), cfg, fit)

    grid = sparse_to_grid(
        archive,
        genome_cls=_G,
        behavior_fn=lambda g: (0.0,),
        behavior_bounds=[(0.0, 1.0)],
        resolution=4,
    )
    assert len(grid._cells) == 0


# ---------------------------------------------------------------------------
# Meta-test: confirm the Pareto contract would catch a regression.
# ---------------------------------------------------------------------------


def test_pareto_dominance_rule_actually_rejects_dominated_insertion(tmp_path: Path) -> None:
    """If grid_to_sparse blindly overwrote on last-write-wins, this test would
    fail — confirming the contract test above is load-bearing."""
    archive = SparseArchiveGrid(path=tmp_path / "a.sqlite")
    bv = _bv()
    dom_fit = FitnessTuple(judge_score=4.5, p50_latency_ms=500.0, cost_usd=0.0)
    worse_fit = FitnessTuple(judge_score=3.0, p50_latency_ms=5000.0, cost_usd=0.002)

    archive.add(bv, RouterConfig(paradigm="p", model="dom"), dom_fit)
    accepted = archive.add(bv, RouterConfig(paradigm="p", model="worse"), worse_fit)

    assert accepted is False  # dominated insertion must be rejected
    elite = archive.get_elite(bv)
    assert elite is not None
    assert elite.config.model == "dom"
