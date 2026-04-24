"""Tests for nagme.router.behavior — schema, bucketing, serialization."""

from __future__ import annotations

import json

import pytest

from nagme.router.behavior import (
    BehaviorVector,
    FitnessTuple,
    RouterConfig,
    bucket_context,
    bucket_cost,
    bucket_latency,
)


# ---------------------------------------------------------------------------
# BehaviorVector
# ---------------------------------------------------------------------------


def _bv(**over):
    base = dict(
        latency_bucket="1-5s",
        cost_bucket="<0.001",
        task_type="general",
        context_size="1-8k",
        tool_usage="none",
    )
    base.update(over)
    return BehaviorVector(**base)


def test_behavior_vector_accepts_valid_axes():
    bv = _bv()
    assert bv.task_type == "general"


def test_behavior_vector_rejects_invalid_axis_value():
    with pytest.raises(ValueError, match="task_type"):
        _bv(task_type="nonsense")


def test_behavior_vector_is_hashable():
    assert {_bv(): 1}[_bv()] == 1


def test_cell_key_roundtrip_preserves_fields():
    bv = _bv(task_type="reasoning", context_size="32-128k")
    restored = BehaviorVector.from_cell_key(bv.cell_key())
    assert restored == bv


def test_cell_key_is_sorted_json_so_equal_vectors_collide():
    a = _bv()
    b = _bv()
    assert a.cell_key() == b.cell_key()
    assert json.loads(a.cell_key()) == json.loads(b.cell_key())


# ---------------------------------------------------------------------------
# Bucketing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "seconds,expected",
    [(0.5, "<1s"), (1.0, "1-5s"), (4.9, "1-5s"), (5.0, "5-20s"), (19.9, "5-20s"), (20.0, ">20s")],
)
def test_bucket_latency_boundaries(seconds, expected):
    assert bucket_latency(seconds) == expected


@pytest.mark.parametrize(
    "usd,expected",
    [(0.0, "<0.001"), (0.0005, "<0.001"), (0.001, "0.001-0.01"), (0.01, ">0.01"), (1.0, ">0.01")],
)
def test_bucket_cost_boundaries(usd, expected):
    assert bucket_cost(usd) == expected


@pytest.mark.parametrize(
    "tokens,expected",
    [(0, "<1k"), (1024, "1-8k"), (8192, "8-32k"), (32_768, "32-128k"), (131_072, ">128k")],
)
def test_bucket_context_boundaries(tokens, expected):
    assert bucket_context(tokens) == expected


# ---------------------------------------------------------------------------
# RouterConfig
# ---------------------------------------------------------------------------


def test_router_config_round_trip():
    cfg = RouterConfig(
        paradigm="bon",
        model="qwen3.5:397b-cloud",
        num_predict=2048,
        bestofn_n=3,
        verify_gate="groq_mini",
        extras={"adaptive_n": True},
    )
    restored = RouterConfig.from_json(cfg.to_json())
    assert restored == cfg


def test_router_config_rejects_empty_paradigm():
    with pytest.raises(ValueError, match="paradigm"):
        RouterConfig(paradigm="", model="m")


def test_router_config_rejects_invalid_verify_gate():
    with pytest.raises(ValueError, match="verify_gate"):
        RouterConfig(paradigm="direct", model="m", verify_gate="bogus")  # type: ignore[arg-type]


def test_router_config_rejects_zero_bestofn():
    with pytest.raises(ValueError, match="bestofn_n"):
        RouterConfig(paradigm="bon", model="m", bestofn_n=0)


# ---------------------------------------------------------------------------
# FitnessTuple — Pareto dominance
# ---------------------------------------------------------------------------


def test_fitness_tuple_rejects_non_finite():
    with pytest.raises(ValueError):
        FitnessTuple(judge_score=float("inf"), p50_latency_ms=100, cost_usd=0.01)


def test_fitness_tuple_rejects_negative_cost():
    with pytest.raises(ValueError):
        FitnessTuple(judge_score=4.0, p50_latency_ms=100, cost_usd=-0.01)


def test_fitness_dominates_when_strictly_better_on_all_axes():
    worse = FitnessTuple(judge_score=3.0, p50_latency_ms=20000, cost_usd=0.01)
    better = FitnessTuple(judge_score=4.0, p50_latency_ms=15000, cost_usd=0.005)
    assert better.dominates(worse)
    assert not worse.dominates(better)


def test_fitness_does_not_dominate_when_trades_one_axis_for_another():
    a = FitnessTuple(judge_score=4.0, p50_latency_ms=20000, cost_usd=0.001)
    b = FitnessTuple(judge_score=3.5, p50_latency_ms=10000, cost_usd=0.001)
    # a is better on score, b is better on latency — neither dominates
    assert not a.dominates(b)
    assert not b.dominates(a)


def test_fitness_does_not_dominate_equal_tuples():
    a = FitnessTuple(judge_score=4.0, p50_latency_ms=15000, cost_usd=0.001)
    b = FitnessTuple(judge_score=4.0, p50_latency_ms=15000, cost_usd=0.001)
    assert not a.dominates(b)
    assert not b.dominates(a)


def test_scalarize_rewards_quality_penalizes_latency_and_cost():
    fast_cheap = FitnessTuple(judge_score=3.5, p50_latency_ms=1000, cost_usd=0.0)
    slow_expensive = FitnessTuple(judge_score=3.6, p50_latency_ms=60000, cost_usd=0.05)
    assert fast_cheap.scalarize() > slow_expensive.scalarize()
