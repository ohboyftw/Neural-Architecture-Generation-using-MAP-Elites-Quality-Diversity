"""Tests for nagme.router.archive — SQLite-backed categorical MAP-Elites."""

from __future__ import annotations

from pathlib import Path

import pytest

from nagme.router.archive import ResultsTracker, SparseArchiveGrid
from nagme.router.behavior import BehaviorVector, FitnessTuple, RouterConfig


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def bv():
    return BehaviorVector(
        latency_bucket="5-20s",
        cost_bucket="<0.001",
        task_type="reasoning",
        context_size="1-8k",
        tool_usage="none",
    )


@pytest.fixture
def other_bv():
    return BehaviorVector(
        latency_bucket="<1s",
        cost_bucket="<0.001",
        task_type="trivial",
        context_size="<1k",
        tool_usage="none",
    )


@pytest.fixture
def cfg():
    return RouterConfig(paradigm="bon", model="qwen3.5:397b-cloud", bestofn_n=3)


def _fit(score=4.0, latency=15000.0, cost=0.0):
    return FitnessTuple(judge_score=score, p50_latency_ms=latency, cost_usd=cost)


# ---------------------------------------------------------------------------
# SparseArchiveGrid — basic behavior
# ---------------------------------------------------------------------------


def test_in_memory_archive_starts_empty():
    arc = SparseArchiveGrid(path=None)
    assert arc.cell_count() == 0
    assert arc.rollout_count() == 0


def test_first_add_populates_cell(bv, cfg):
    arc = SparseArchiveGrid(path=None)
    replaced = arc.add(bv, cfg, _fit(score=4.0))
    assert replaced is True
    assert arc.cell_count() == 1
    assert arc.rollout_count() == 1

    elite = arc.get_elite(bv)
    assert elite is not None
    assert elite.config == cfg
    assert elite.fitness.judge_score == 4.0


def test_pareto_dominating_fitness_replaces_elite(bv, cfg):
    arc = SparseArchiveGrid(path=None)
    arc.add(bv, cfg, _fit(score=3.5, latency=20000, cost=0.01))
    new_cfg = RouterConfig(paradigm="direct", model="m")
    replaced = arc.add(bv, new_cfg, _fit(score=4.0, latency=10000, cost=0.005))
    assert replaced is True
    elite = arc.get_elite(bv)
    assert elite.config == new_cfg


def test_pareto_non_dominating_fitness_does_not_replace(bv, cfg):
    arc = SparseArchiveGrid(path=None)
    arc.add(bv, cfg, _fit(score=4.0, latency=20000, cost=0.001))
    # Higher score but worse latency — does not dominate
    new_cfg = RouterConfig(paradigm="direct", model="m")
    replaced = arc.add(bv, new_cfg, _fit(score=4.5, latency=40000, cost=0.001))
    assert replaced is False
    elite = arc.get_elite(bv)
    assert elite.config == cfg  # unchanged


def test_scalarizer_resolves_pareto_ambiguity(bv, cfg):
    # Prefer score heavily, even at latency cost
    scalar = lambda f: f.judge_score - 0.00001 * f.p50_latency_ms
    arc = SparseArchiveGrid(path=None, scalarizer=scalar)
    arc.add(bv, cfg, _fit(score=4.0, latency=10000, cost=0.001))
    new_cfg = RouterConfig(paradigm="direct", model="m")
    replaced = arc.add(bv, new_cfg, _fit(score=4.9, latency=40000, cost=0.001))
    assert replaced is True  # scalarizer prefers the higher-score one
    assert arc.get_elite(bv).config == new_cfg


def test_rollouts_are_all_recorded_even_when_elite_not_replaced(bv, cfg):
    arc = SparseArchiveGrid(path=None)
    arc.add(bv, cfg, _fit(score=4.0))
    arc.add(bv, cfg, _fit(score=3.5, latency=50000, cost=0.02))  # worse — not elite
    arc.add(bv, cfg, _fit(score=3.7))  # still worse
    assert arc.cell_count() == 1
    assert arc.rollout_count() == 3


def test_get_elite_returns_none_for_empty_cell(bv):
    arc = SparseArchiveGrid(path=None)
    assert arc.get_elite(bv) is None


def test_top_k_by_judge_score(bv, other_bv, cfg):
    arc = SparseArchiveGrid(path=None)
    arc.add(bv, cfg, _fit(score=4.5))
    arc.add(other_bv, cfg, _fit(score=3.0))
    top = arc.top_k(2, by="judge_score")
    assert len(top) == 2
    assert top[0].fitness.judge_score == 4.5
    assert top[1].fitness.judge_score == 3.0


def test_top_k_by_latency_is_ascending(bv, other_bv, cfg):
    arc = SparseArchiveGrid(path=None)
    arc.add(bv, cfg, _fit(score=4.0, latency=20000))
    arc.add(other_bv, cfg, _fit(score=4.0, latency=500))
    top = arc.top_k(2, by="p50_latency_ms")
    assert top[0].fitness.p50_latency_ms == 500
    assert top[1].fitness.p50_latency_ms == 20000


def test_top_k_rejects_unknown_axis(bv, cfg):
    arc = SparseArchiveGrid(path=None)
    arc.add(bv, cfg, _fit())
    with pytest.raises(ValueError, match="'by' axis"):
        arc.top_k(1, by="nonsense")


# ---------------------------------------------------------------------------
# Coverage diagnostic
# ---------------------------------------------------------------------------


def test_coverage_counts_unique_axis_values(bv, other_bv, cfg):
    arc = SparseArchiveGrid(path=None)
    arc.add(bv, cfg, _fit())
    arc.add(other_bv, cfg, _fit())
    cov = arc.coverage()
    # bv and other_bv differ on latency_bucket, task_type, context_size
    assert cov["latency_bucket"] == 2
    assert cov["task_type"] == 2
    assert cov["context_size"] == 2
    assert cov["cost_bucket"] == 1  # same
    assert cov["tool_usage"] == 1   # same


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def test_sqlite_persistence_survives_reopen(tmp_path: Path, bv, cfg):
    db = tmp_path / "archive.sqlite"

    arc1 = SparseArchiveGrid(path=db)
    arc1.add(bv, cfg, _fit(score=4.2))
    arc1.close()

    arc2 = SparseArchiveGrid(path=db)
    try:
        elite = arc2.get_elite(bv)
        assert elite is not None
        assert elite.fitness.judge_score == 4.2
        assert elite.config == cfg
        assert arc2.rollout_count() == 1
    finally:
        arc2.close()


def test_sqlite_parent_dir_created(tmp_path: Path, bv, cfg):
    db = tmp_path / "nested" / "deep" / "archive.sqlite"
    arc = SparseArchiveGrid(path=db)
    try:
        arc.add(bv, cfg, _fit())
        assert db.exists()
    finally:
        arc.close()


def test_context_manager_closes_connection(tmp_path: Path, bv, cfg):
    db = tmp_path / "archive.sqlite"
    with SparseArchiveGrid(path=db) as arc:
        arc.add(bv, cfg, _fit())
    # Re-opening should work → previous close was clean
    with SparseArchiveGrid(path=db) as arc2:
        assert arc2.get_elite(bv) is not None


# ---------------------------------------------------------------------------
# ResultsTracker
# ---------------------------------------------------------------------------


def test_tracker_records_mean_min_max(bv):
    t = ResultsTracker()
    t.record(bv, _fit(score=3.0))
    t.record(bv, _fit(score=4.0))
    t.record(bv, _fit(score=5.0))
    s = t.stats(bv)
    assert s["n"] == 3
    assert s["mean_score"] == pytest.approx(4.0)
    assert s["min_score"] == 3.0
    assert s["max_score"] == 5.0


def test_tracker_returns_none_for_unseen_cell(bv):
    t = ResultsTracker()
    assert t.stats(bv) is None


def test_tracker_variance_is_sample_variance(bv):
    t = ResultsTracker()
    for score in (3.0, 4.0, 5.0):
        t.record(bv, _fit(score=score))
    s = t.stats(bv)
    # sample variance of [3, 4, 5] = 1.0
    assert s["variance_score"] == pytest.approx(1.0)


def test_tracker_separates_cells(bv, other_bv):
    t = ResultsTracker()
    t.record(bv, _fit(score=4.0))
    t.record(other_bv, _fit(score=2.0))
    assert t.stats(bv)["mean_score"] == 4.0
    assert t.stats(other_bv)["mean_score"] == 2.0
    assert len(t.cells()) == 2
