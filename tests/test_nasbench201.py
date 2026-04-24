"""Boundary smoke tests for nagme.integrations.nasbench201."""

from __future__ import annotations

import math
import random

import pytest
from pydantic import ValidationError

from nagme.integrations.nasbench201 import (
    N_EDGES,
    NB201Genome,
    NB201Mutator,
    OP_NAMES,
    cached_fitness,
    cell_features,
    nb201_behavior_default,
    random_nb201_genome,
    synthetic_fitness,
)


# ── Genome ───────────────────────────────────────────────────────────────────

def test_genome_arch_id_is_deterministic_and_short() -> None:
    g = NB201Genome(edges=("nor_conv_3x3",) * 6)
    assert len(g.arch_id) == 12
    assert g.arch_id == NB201Genome(edges=("nor_conv_3x3",) * 6).arch_id


def test_genome_arch_id_changes_when_one_edge_changes() -> None:
    a = NB201Genome(edges=("nor_conv_3x3",) * 6)
    b = NB201Genome(edges=("skip_connect",) + ("nor_conv_3x3",) * 5)
    assert a.arch_id != b.arch_id


def test_genome_to_arch_str_matches_nb201_format() -> None:
    g = NB201Genome(edges=("none", "skip_connect", "nor_conv_1x1",
                           "nor_conv_3x3", "avg_pool_3x3", "skip_connect"))
    assert g.to_arch_str() == (
        "|none~0|+|skip_connect~0|nor_conv_1x1~1|"
        "+|nor_conv_3x3~0|avg_pool_3x3~1|skip_connect~2|"
    )


def test_genome_round_trip_via_dict() -> None:
    g = NB201Genome(edges=("skip_connect",) * 6)
    assert NB201Genome.from_dict(g.to_dict()) == g


def test_genome_rejects_unknown_op() -> None:
    with pytest.raises(ValidationError):
        NB201Genome(edges=("not_a_real_op",) * 6)  # type: ignore[arg-type]


def test_genome_rejects_wrong_edge_count() -> None:
    with pytest.raises(ValidationError):
        NB201Genome(edges=("none",) * 5)  # type: ignore[arg-type]


# ── Mutator ──────────────────────────────────────────────────────────────────

def test_mutate_changes_exactly_one_edge() -> None:
    rng = random.Random(0)
    mutator = NB201Mutator(rng=rng)
    parent = NB201Genome(edges=("nor_conv_3x3",) * N_EDGES)
    for _ in range(20):
        child = mutator.mutate(parent)
        diffs = sum(1 for a, b in zip(parent.edges, child.edges) if a != b)
        assert diffs == 1
        assert child.arch_id != parent.arch_id


def test_random_genome_uses_only_known_ops() -> None:
    rng = random.Random(0)
    for _ in range(20):
        g = random_nb201_genome(rng=rng)
        for op in g.edges:
            assert op in OP_NAMES


# ── Cell features ────────────────────────────────────────────────────────────

def test_cell_features_counts_ops_correctly() -> None:
    g = NB201Genome(edges=("none", "skip_connect", "nor_conv_1x1",
                           "nor_conv_3x3", "avg_pool_3x3", "skip_connect"))
    f = cell_features(g)
    assert f["n_none"] == 1
    assert f["n_skip"] == 2
    assert f["n_conv_1x1"] == 1
    assert f["n_conv_3x3"] == 1
    assert f["n_pool"] == 1
    assert f["n_active_edges"] == 5  # all except n_none


def test_cell_features_depth_proxy_zero_when_disconnected() -> None:
    g = NB201Genome(edges=("none",) * N_EDGES)
    assert cell_features(g)["depth_proxy"] == 0


def test_cell_features_depth_proxy_three_for_full_chain() -> None:
    # 0->1->2->3 path requires edges (1->0)=on, (2->1)=on, (3->2)=on
    # i.e. positions 0, 2, 5 must be non-none.
    g = NB201Genome(edges=("nor_conv_3x3", "none", "nor_conv_3x3",
                           "none", "none", "nor_conv_3x3"))
    assert cell_features(g)["depth_proxy"] == 3


# ── Behavior ─────────────────────────────────────────────────────────────────

def test_behavior_default_is_4d_and_in_unit_cube() -> None:
    rng = random.Random(0)
    for _ in range(50):
        g = random_nb201_genome(rng=rng)
        b = nb201_behavior_default(g)
        assert len(b) == 4
        for x in b:
            assert math.isfinite(x)
            assert 0.0 <= x <= 1.0


# ── Synthetic fitness ────────────────────────────────────────────────────────

def test_synthetic_fitness_returns_neg_inf_on_disconnected_cell() -> None:
    g = NB201Genome(edges=("none",) * N_EDGES)
    r = synthetic_fitness(g)
    assert r.score == float("-inf")
    assert r.error is not None


def test_synthetic_fitness_finite_on_connected_cell() -> None:
    g = NB201Genome(edges=("nor_conv_3x3",) * N_EDGES)
    r = synthetic_fitness(g)
    assert math.isfinite(r.score)
    assert r.score > 60.0  # capacity term should comfortably clear baseline


def test_synthetic_fitness_prefers_conv_3x3_over_nones() -> None:
    rich = NB201Genome(edges=("nor_conv_3x3",) * N_EDGES)
    sparse = NB201Genome(edges=("nor_conv_3x3", "nor_conv_3x3", "none",
                                "none", "none", "nor_conv_3x3"))
    assert synthetic_fitness(rich).score > synthetic_fitness(sparse).score


# ── Cached fitness adapter ───────────────────────────────────────────────────

class _StubAPI:
    """Duck-typed stand-in for nats_bench API."""

    def __init__(self, lookup: dict[str, float]):
        self._lookup = lookup

    def query_index_by_arch(self, arch_str: str) -> int:
        return 7 if arch_str in self._lookup else -1

    def get_more_info(self, idx: int, dataset: str, hp: int,
                      is_random: bool) -> dict[str, float]:
        # idx 7 corresponds to whatever was queried last; tests only ever use one.
        for arch_str, acc in self._lookup.items():
            return {"test-accuracy": acc}
        return {"test-accuracy": 0.0}


def test_cached_fitness_returns_score_when_arch_in_cache() -> None:
    g = NB201Genome(edges=("skip_connect",) * N_EDGES)
    api = _StubAPI({g.to_arch_str(): 91.5})
    fn = cached_fitness(api, dataset="cifar10")
    r = fn(g)
    assert r.score == 91.5
    assert r.metadata["nb201_idx"] == 7


def test_cached_fitness_returns_neg_inf_when_arch_missing() -> None:
    g = NB201Genome(edges=("skip_connect",) * N_EDGES)
    api = _StubAPI({})  # nothing cached
    fn = cached_fitness(api)
    r = fn(g)
    assert r.score == float("-inf")
    assert r.error is not None
