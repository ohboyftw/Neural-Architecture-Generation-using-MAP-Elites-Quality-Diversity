"""Evaluator protocol + helper contracts."""

from __future__ import annotations

import pytest

from nagme.core import (
    Evaluator,
    FitnessResult,
    FunctionEvaluator,
    EvaluatorContext,
    as_fitness_fn,
)


class _FakeGenome:
    arch_id = "fake-1"

    def to_dict(self):
        return {"arch_id": self.arch_id}

    @classmethod
    def from_dict(cls, d):
        g = cls()
        g.arch_id = d["arch_id"]
        return g


class _MinimalEvaluator:
    def setup(self) -> None:
        pass

    def evaluate(self, genome):
        return FitnessResult(score=1.0)

    def teardown(self) -> None:
        pass


# Task 1: Protocol contract

def test_evaluator_protocol_runtime_checkable():
    assert isinstance(_MinimalEvaluator(), Evaluator)


def test_non_evaluator_rejected_by_isinstance():
    class NotEvaluator:
        def setup(self):
            pass
        # missing evaluate and teardown
    assert not isinstance(NotEvaluator(), Evaluator)


# Task 2: FunctionEvaluator adapter

def test_function_evaluator_lifts_plain_fitness_fn():
    def fn(g):
        return FitnessResult(score=float(len(g.arch_id)))

    ev = FunctionEvaluator(fn)
    assert isinstance(ev, Evaluator)
    assert ev.evaluate(_FakeGenome()).score == len("fake-1")


def test_function_evaluator_setup_teardown_are_no_ops():
    ev = FunctionEvaluator(lambda g: FitnessResult(score=0.0))
    ev.setup()
    ev.setup()  # idempotent
    ev.teardown()
    ev.teardown()


def test_function_evaluator_does_not_swallow_fitness_fn_exceptions():
    """Raw .evaluate() may raise; the never-raises contract is enforced by
    as_fitness_fn(), not by FunctionEvaluator itself."""

    def fn(g):
        raise RuntimeError("inner boom")

    ev = FunctionEvaluator(fn)
    with pytest.raises(RuntimeError, match="inner boom"):
        ev.evaluate(_FakeGenome())


# Task 3: as_fitness_fn helper

def test_as_fitness_fn_delegates_to_evaluate():
    ev = FunctionEvaluator(lambda g: FitnessResult(score=3.14))
    fn = as_fitness_fn(ev)
    result = fn(_FakeGenome())
    assert result.score == 3.14
    assert result.error is None


def test_as_fitness_fn_catches_exceptions_to_preserve_never_raises_contract():
    def raiser(g):
        raise RuntimeError("boom from evaluator")

    ev = FunctionEvaluator(raiser)
    fn = as_fitness_fn(ev)
    result = fn(_FakeGenome())  # must not raise
    assert result.score == float("-inf")
    assert result.error is not None
    assert "boom from evaluator" in result.error


def test_as_fitness_fn_passes_through_valid_error_results():
    """If evaluate() returns a FitnessResult with error set, as_fitness_fn
    returns it unchanged (does not double-wrap)."""

    ev = FunctionEvaluator(
        lambda g: FitnessResult(score=float("-inf"), error="graceful failure")
    )
    fn = as_fitness_fn(ev)
    result = fn(_FakeGenome())
    assert result.error == "graceful failure"


# Task 4: EvaluatorContext context manager

def test_evaluator_context_runs_setup_and_teardown():
    calls: list[str] = []

    class TracingEvaluator:
        def setup(self):
            calls.append("setup")

        def evaluate(self, g):
            calls.append("eval")
            return FitnessResult(score=1.0)

        def teardown(self):
            calls.append("teardown")

    with EvaluatorContext(TracingEvaluator()) as fn:
        fn(_FakeGenome())

    assert calls == ["setup", "eval", "teardown"]


def test_evaluator_context_teardown_runs_on_exception():
    calls: list[str] = []

    class TracingEvaluator:
        def setup(self):
            calls.append("setup")

        def evaluate(self, g):
            raise RuntimeError("mid-eval boom")

        def teardown(self):
            calls.append("teardown")

    # as_fitness_fn swallows the RuntimeError, so no exception surfaces.
    # The point is: teardown must still run.
    with EvaluatorContext(TracingEvaluator()) as fn:
        result = fn(_FakeGenome())

    assert result.score == float("-inf")
    assert calls == ["setup", "teardown"]


def test_evaluator_context_teardown_runs_even_when_body_raises():
    calls: list[str] = []

    class TracingEvaluator:
        def setup(self):
            calls.append("setup")

        def evaluate(self, g):
            return FitnessResult(score=1.0)

        def teardown(self):
            calls.append("teardown")

    with pytest.raises(ValueError, match="external"):
        with EvaluatorContext(TracingEvaluator()) as fn:
            fn(_FakeGenome())
            raise ValueError("external")

    assert calls == ["setup", "teardown"]


# Task 5: top-level re-exports

def test_evaluator_names_are_importable_from_nagme_package():
    from nagme import (
        Evaluator,
        EvaluatorContext,
        FunctionEvaluator,
        as_fitness_fn,
    )

    assert Evaluator is not None
    assert EvaluatorContext is not None
    assert FunctionEvaluator is not None
    assert callable(as_fitness_fn)
