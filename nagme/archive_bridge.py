"""Bridge between dense `nagme.mapelites.Grid` and sparse `SparseArchiveGrid`.

Phase F transfer studies need to move elites between the two archive shapes:
the QD engine writes dense continuous grids, the bridLLM router reads
sparse categorical archives. Conversion is lossy — descriptors are
re-bucketed in either direction — but elites and their fitness ordering
survive the round trip.

`grid_to_sparse` stows the original genome dict in `RouterConfig.extras`
so `sparse_to_grid` can rehydrate genomes via `genome_cls.from_dict`. The
sparse archive's Pareto rule decides per-cell winners on collisions; the
dense grid's max-fitness rule decides per-cell winners on the way back.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from nagme.core import BehaviorFn, Genome
from nagme.mapelites import Elite, Grid
from nagme.router.archive import SparseArchiveGrid
from nagme.router.behavior import BehaviorVector, FitnessTuple, RouterConfig


def grid_to_sparse(
    grid: Grid,
    cell_key_fn: Callable[[Elite], str],
    out_path: Path,
) -> SparseArchiveGrid:
    """Convert dense continuous Grid to sparse categorical SparseArchiveGrid.

    `cell_key_fn(elite)` returns a `BehaviorVector.cell_key()` JSON string;
    callers compose `bucket_latency`, `bucket_cost`, etc. to produce one.
    Each grid elite is recorded; per-cell collisions are resolved by the
    target archive's Pareto rule. The new archive is also persisted to
    `out_path` via SQLite.

    Latency/cost for the multi-objective fitness tuple are read from
    `elite.metadata` if present (`p50_latency_ms`, `cost_usd`); otherwise
    default to 0.0 so single-objective grids still round-trip.
    """
    archive = SparseArchiveGrid(path=out_path)
    for elite in grid._cells.values():
        bv = BehaviorVector.from_cell_key(cell_key_fn(elite))
        meta = elite.metadata or {}
        config = RouterConfig(
            paradigm=meta.get("paradigm", "imported"),
            model=meta.get("model", elite.genome.arch_id),
            num_predict=int(meta.get("num_predict", 1024)),
            bestofn_n=int(meta.get("bestofn_n", 1)),
            verify_gate=meta.get("verify_gate", "none"),
            extras={
                "genome": elite.genome.to_dict(),
                "src_behavior": list(elite.behavior),
            },
        )
        fitness = FitnessTuple(
            judge_score=float(elite.fitness),
            p50_latency_ms=float(meta.get("p50_latency_ms", 0.0)),
            cost_usd=float(meta.get("cost_usd", 0.0)),
        )
        archive.add(bv, config, fitness)
    return archive


def sparse_to_grid(
    archive: SparseArchiveGrid,
    genome_cls: type[Genome],
    behavior_fn: BehaviorFn,
    behavior_bounds: list[tuple[float, float]],
    resolution: int = 10,
) -> Grid:
    """Convert sparse archive back to dense grid for viz/QD metrics.

    Rehydrates each genome from `RouterConfig.extras["genome"]`, recomputes
    its continuous descriptor via `behavior_fn`, and inserts into a fresh
    Grid. Elites without a recoverable genome dict (e.g. archives written
    outside the bridge) are skipped rather than raised on.
    """
    grid: Grid = Grid(
        behavior_dims=len(behavior_bounds),
        resolution=resolution,
        behavior_bounds=behavior_bounds,
        genome_cls=genome_cls,
    )
    for elite in archive.iter_elites():
        genome_dict = elite.config.extras.get("genome")
        if genome_dict is None:
            continue
        genome = genome_cls.from_dict(genome_dict)
        behavior = behavior_fn(genome)
        grid.add(
            genome,
            float(elite.fitness.judge_score),
            behavior,
            metadata={"sparse_cell": elite.behavior.cell_key()},
        )
    return grid
