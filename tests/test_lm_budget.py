"""Unit tests for nagme.integrations.lm_budget."""

from __future__ import annotations

import threading
import time

import pytest

from nagme.integrations.lm_budget import (
    BudgetExhausted,
    assert_budget,
    total_dspy_calls,
    total_dspy_calls_across,
    with_timeout,
)


class _StubLM:
    def __init__(self, history: list | None = None) -> None:
        self.history = history if history is not None else []


def test_total_dspy_calls_counts_history_len() -> None:
    lm = _StubLM(history=[{"p": "x"}, {"p": "y"}, {"p": "z"}])
    assert total_dspy_calls(lm) == 3


def test_total_dspy_calls_handles_missing_history() -> None:
    class _NoHistory:
        pass

    assert total_dspy_calls(_NoHistory()) == 0


def test_total_dspy_calls_handles_none_history() -> None:
    lm = _StubLM(history=None)
    lm.history = None  # exercise the `or []` branch
    assert total_dspy_calls(lm) == 0


def test_total_dspy_calls_across_sums_multiple_lms() -> None:
    a = _StubLM(history=[1, 2])
    b = _StubLM(history=[1, 2, 3])
    assert total_dspy_calls_across(a, b) == 5


def test_assert_budget_allows_when_under() -> None:
    assert_budget(used=5, budget=10)  # must not raise


def test_assert_budget_blocks_at_or_above_budget() -> None:
    with pytest.raises(BudgetExhausted):
        assert_budget(used=10, budget=10)
    with pytest.raises(BudgetExhausted):
        assert_budget(used=11, budget=10)


def test_with_timeout_returns_value_on_success() -> None:
    def _fn(x: int) -> int:
        return x + 1

    assert with_timeout(_fn, 1.0, 41) == 42


def test_with_timeout_raises_on_deadline_exceeded() -> None:
    def _slow() -> None:
        time.sleep(0.3)

    with pytest.raises(TimeoutError):
        with_timeout(_slow, 0.05)


def test_with_timeout_propagates_inner_exception() -> None:
    def _raises() -> None:
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        with_timeout(_raises, 1.0)


def test_assert_budget_thread_safe_under_contention() -> None:
    """assert_budget should raise deterministically for every thread over-budget."""
    outcomes: list[bool] = []
    lock = threading.Lock()

    def _worker() -> None:
        try:
            assert_budget(used=100, budget=50)
        except BudgetExhausted:
            with lock:
                outcomes.append(True)

    threads = [threading.Thread(target=_worker) for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(outcomes) == 16
