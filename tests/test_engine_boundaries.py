"""Engine-boundary smoke tests (P2.5).

Boundaries B1, B2, B3, B4, B5 from DESIGN.md. Patterns 1 (schema), 2
(round-trip), 3 (handshake), 4 (edge cases), 5 (snapshot via JSON).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nagme import FitnessResult, Grid, Searcher
from nagme.core import Genome, Mutator
from nagme.integrations.openmythos import (
    LockedDims,
    MythosGenome,
    MythosMutator,
    mythos_behavior_fast,
    random_mythos_genome,
)


# ── B1: Genome contract ─────────────────────────────────────────────────────

def test_mythos_genome_satisfies_protocol() -> None:
    g = MythosGenome.default()
    assert isinstance(g, Genome)
    assert isinstance(g.arch_id, str) and len(g.arch_id) > 0
    assert isinstance(g.to_dict(), dict)


def test_mythos_genome_roundtrip() -> None:
    """B1 Pattern 2: from_dict(to_dict(g)) == g."""
    g = MythosGenome.default()
    rebuilt = MythosGenome.from_dict(g.to_dict())
    assert rebuilt == g
    assert rebuilt.arch_id == g.arch_id


def test_mythos_genome_arch_id_deterministic() -> None:
    g1 = MythosGenome.default()
    g2 = MythosGenome.default()
    assert g1.arch_id == g2.arch_id


def test_mythos_genome_to_dict_json_serializable() -> None:
    g = MythosGenome.default()
    blob = json.dumps(g.to_dict())  # must not raise
    assert isinstance(blob, str)


# ── B2: Mutator contract ────────────────────────────────────────────────────

def test_mutator_satisfies_protocol() -> None:
    m = MythosMutator()
    assert isinstance(m, Mutator)


def test_mutator_returns_new_object() -> None:
    g = MythosGenome.default()
    mutated = MythosMutator().mutate(g)
    assert id(mutated) != id(g), "mutator returned same reference"


def test_mutator_changes_arch_id_majority() -> None:
    """At least 80% of mutations should change the arch_id (trial of 50)."""
    import random as _r
    rng = _r.Random(42)
    m = MythosMutator(rng=rng)
    g = MythosGenome.default()
    changed = sum(1 for _ in range(50) if m.mutate(g).arch_id != g.arch_id)
    assert changed >= 40, f"only {changed}/50 mutations changed arch_id"


# ── B3: BehaviorFn contract ─────────────────────────────────────────────────

def test_behavior_fn_returns_fixed_dim() -> None:
    g = MythosGenome.default()
    b = mythos_behavior_fast(g)
    assert isinstance(b, tuple)
    assert len(b) == 4
    assert all(isinstance(x, float) for x in b)


def test_behavior_fn_deterministic() -> None:
    g = MythosGenome.default()
    assert mythos_behavior_fast(g) == mythos_behavior_fast(g)


def test_behavior_fn_finite_on_random_genomes() -> None:
    import math
    import random as _r
    rng = _r.Random(0)
    for _ in range(20):
        g = random_mythos_genome(rng=rng)
        b = mythos_behavior_fast(g)
        assert all(math.isfinite(x) for x in b)


# ── B4: FitnessResult contract ──────────────────────────────────────────────

def test_fitness_result_validates() -> None:
    r = FitnessResult(score=0.5, metadata={"k": "v"})
    assert r.is_valid()


def test_fitness_result_rejects_nan() -> None:
    r = FitnessResult(score=float("nan"))
    assert not r.is_valid()


def test_fitness_result_error_path() -> None:
    r = FitnessResult(score=float("-inf"), error="boom")
    assert not r.is_valid()
    assert r.error == "boom"


def test_fitness_result_json_roundtrip() -> None:
    r = FitnessResult(score=0.5, metadata={"a": 1, "b": [2, 3]})
    rebuilt = FitnessResult.model_validate_json(r.model_dump_json())
    assert rebuilt == r


# ── B5: Grid persistence ────────────────────────────────────────────────────

def _stub_fitness(_g: MythosGenome) -> FitnessResult:
    """Deterministic fitness for Grid persistence tests (no model build)."""
    return FitnessResult(score=0.5, metadata={"stub": True})


def test_grid_save_load_roundtrip(tmp_path: Path) -> None:
    """B5 Pattern 2: save_json → load_json preserves all elites."""
    grid: Grid[MythosGenome] = Grid(behavior_dims=4, resolution=5,
                                    genome_cls=MythosGenome)
    g = MythosGenome.default()
    grid.add(g, fitness=0.7, behavior=mythos_behavior_fast(g))

    path = tmp_path / "grid.json"
    grid.save_json(path)

    loaded = Grid.load_json(path, genome_cls=MythosGenome)
    assert loaded.behavior_dims == grid.behavior_dims
    assert loaded.resolution == grid.resolution
    assert loaded.total_evaluations == grid.total_evaluations
    assert len(loaded._cells) == len(grid._cells)
    assert loaded.qd_score() == pytest.approx(grid.qd_score())


def test_grid_save_includes_version(tmp_path: Path) -> None:
    grid: Grid[MythosGenome] = Grid(behavior_dims=4, resolution=3,
                                    genome_cls=MythosGenome)
    path = tmp_path / "g.json"
    grid.save_json(path)
    data = json.loads(path.read_text())
    assert data["version"] == "1"


def test_grid_rejects_nan_fitness() -> None:
    grid: Grid[MythosGenome] = Grid(behavior_dims=4)
    g = MythosGenome.default()
    accepted = grid.add(g, float("nan"), mythos_behavior_fast(g))
    assert accepted is False


def test_grid_rejects_wrong_behavior_dim() -> None:
    grid: Grid[MythosGenome] = Grid(behavior_dims=4)
    g = MythosGenome.default()
    with pytest.raises(ValueError):
        grid.add(g, 0.5, (0.1, 0.2))  # only 2 dims, not 4


# ── B3 handshake: end-to-end mini search ────────────────────────────────────

def test_searcher_end_to_end_5_iterations() -> None:
    """Pattern 3 + Pattern 6: golden-path handshake across all engine boundaries."""
    locked = LockedDims(vocab_size=256, dim=32, n_heads=4, n_kv_heads=2, max_seq_len=64)
    grid: Grid[MythosGenome] = Grid(behavior_dims=4, resolution=4, genome_cls=MythosGenome)
    searcher = Searcher(
        grid=grid, mutator=MythosMutator(),
        behavior_fn=mythos_behavior_fast, fitness_fn=_stub_fitness,
        random_genome_fn=lambda: random_mythos_genome(locked=locked),
    )
    seeds = [random_mythos_genome(locked=locked) for _ in range(3)]
    searcher.initialize(seeds)
    stats = searcher.run(num_iterations=5, log_every=0)
    assert stats["total_evaluations"] >= 5
    assert stats["num_elites"] >= 1
