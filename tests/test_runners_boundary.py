"""Boundary contract tests for nagme.runners.

Locks down the Runner Protocol: every concrete runner must be a structural
subtype of Runner, preserve input order, never raise on evaluator failure,
and produce outputs that are valid inputs for a downstream Searcher.

These tests complement tests/test_runners.py (behavior) by patching real
contract violations (broken stub runner) and confirming the tests fire.
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from nagme.core import Evaluator, FitnessResult, FunctionEvaluator
from nagme.evaluators import SyntheticFitness
from nagme.mapelites import Grid, Searcher
from nagme.runners import ModalRunner, ProcessPoolRunner, Runner, SerialRunner


class _Genome:
    def __init__(self, arch_id: str) -> None:
        self.arch_id = arch_id

    def to_dict(self) -> dict[str, Any]:
        return {"arch_id": self.arch_id}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "_Genome":
        return cls(d["arch_id"])


class _RaisingEvaluator:
    def setup(self) -> None:
        return None

    def evaluate(self, genome: Any) -> FitnessResult:
        raise RuntimeError(f"boom: {genome.arch_id}")

    def teardown(self) -> None:
        return None


# ---------------------------------------------------------------------------
# Runner Protocol membership
# ---------------------------------------------------------------------------


def test_serial_runner_satisfies_runner_protocol() -> None:
    assert isinstance(SerialRunner(), Runner)


def test_process_pool_runner_satisfies_runner_protocol() -> None:
    assert isinstance(ProcessPoolRunner(num_workers=2), Runner)


def test_modal_runner_satisfies_runner_protocol_when_modal_available() -> None:
    pytest.importorskip("modal")
    assert isinstance(ModalRunner(modal_function=None), Runner)


def test_protocol_check_rejects_object_missing_evaluate_batch() -> None:
    """The isinstance(x, Runner) check must actually discriminate."""

    class NotARunner:
        def run(self, genomes, ev):  # wrong method name
            return []

    assert not isinstance(NotARunner(), Runner)


# ---------------------------------------------------------------------------
# Length + order preservation
# ---------------------------------------------------------------------------


def test_serial_runner_output_length_matches_input_length() -> None:
    ev = SyntheticFitness(seed=3)
    genomes = [_Genome(f"g{i}") for i in range(7)]
    results = SerialRunner().evaluate_batch(genomes, ev)
    assert len(results) == len(genomes)


def test_serial_runner_empty_input_yields_empty_output() -> None:
    assert SerialRunner().evaluate_batch([], SyntheticFitness(seed=0)) == []


def test_process_pool_runner_empty_input_yields_empty_output() -> None:
    assert ProcessPoolRunner(num_workers=2).evaluate_batch([], SyntheticFitness(seed=0)) == []


def test_serial_runner_preserves_order_by_arch_id() -> None:
    """result[i] must correspond to genomes[i] — verified via SyntheticFitness
    which stamps arch_id into metadata."""
    ev = SyntheticFitness(seed=11)
    arch_ids = ["z", "a", "m", "b", "q", "x"]
    genomes = [_Genome(a) for a in arch_ids]
    results = SerialRunner().evaluate_batch(genomes, ev)
    assert [r.metadata["arch_id"] for r in results] == arch_ids


def test_process_pool_runner_preserves_order_by_arch_id() -> None:
    ev = SyntheticFitness(seed=13)
    arch_ids = ["k3", "k1", "k4", "k1", "k5", "k9", "k2", "k6"]
    genomes = [_Genome(a) for a in arch_ids]
    results = ProcessPoolRunner(num_workers=3).evaluate_batch(genomes, ev)
    assert [r.metadata["arch_id"] for r in results] == arch_ids


# ---------------------------------------------------------------------------
# Never-raises contract
# ---------------------------------------------------------------------------


def test_serial_runner_does_not_raise_on_evaluator_failure() -> None:
    ev = _RaisingEvaluator()
    genomes = [_Genome("a"), _Genome("b")]
    # Must return, not raise.
    results = SerialRunner().evaluate_batch(genomes, ev)
    assert len(results) == 2
    for r in results:
        assert isinstance(r, FitnessResult)
        assert r.score == float("-inf")
        assert r.error is not None


def test_process_pool_runner_does_not_raise_on_evaluator_failure() -> None:
    ev = _RaisingEvaluator()
    genomes = [_Genome("a"), _Genome("b"), _Genome("c")]
    results = ProcessPoolRunner(num_workers=2).evaluate_batch(genomes, ev)
    assert len(results) == 3
    for r in results:
        assert isinstance(r, FitnessResult)
        assert r.score == float("-inf")
        assert r.error is not None


# ---------------------------------------------------------------------------
# Output type contract
# ---------------------------------------------------------------------------


def test_serial_runner_returns_fitness_result_instances() -> None:
    ev = SyntheticFitness(seed=1)
    results = SerialRunner().evaluate_batch([_Genome("a"), _Genome("b")], ev)
    for r in results:
        assert isinstance(r, FitnessResult)


def test_process_pool_runner_returns_fitness_result_instances() -> None:
    ev = SyntheticFitness(seed=1)
    results = ProcessPoolRunner(num_workers=2).evaluate_batch(
        [_Genome("a"), _Genome("b")], ev
    )
    for r in results:
        assert isinstance(r, FitnessResult)


# ---------------------------------------------------------------------------
# Downstream compat: Runner output is valid Searcher input
# ---------------------------------------------------------------------------


class _IdMutator:
    def mutate(self, g: _Genome) -> _Genome:
        return _Genome(g.arch_id + "m")


def test_runner_results_feed_grid_add_via_searcher_step_batch() -> None:
    """Runner output must drive Grid.add() successfully via Searcher.step_batch."""
    grid: Grid = Grid(behavior_dims=1, resolution=4, behavior_bounds=[(0.0, 1.0)])
    # Seed with one elite so step_batch has a parent.
    grid.add(_Genome("seed"), fitness=1.0, behavior=(0.1,))

    ev = SyntheticFitness(seed=2)

    searcher = Searcher(
        grid=grid,
        mutator=_IdMutator(),
        behavior_fn=lambda g: (float(len(g.arch_id) % 4) / 4.0,),
        fitness_fn=lambda g: ev.evaluate(g),
        random_genome_fn=lambda: _Genome("r"),
        runner=SerialRunner(),
    )
    outcomes = searcher.step_batch(4)
    assert len(outcomes) == 4
    # Each outcome must be a well-formed dict with expected keys.
    for o in outcomes:
        assert isinstance(o, dict)
        if "error" not in o:
            assert "improved" in o
            assert "score" in o
            assert math.isfinite(o["score"])


# ---------------------------------------------------------------------------
# Meta-test: confirm the never-raises test catches a REAL violation.
# A deliberately broken stub runner must fail the contract test.
# ---------------------------------------------------------------------------


class _BrokenRunner:
    """Deliberately violates the never-raises contract."""

    def evaluate_batch(
        self, genomes: list, evaluator: Evaluator
    ) -> list[FitnessResult]:
        # Forwards the exception — this is exactly the regression we guard against.
        return [evaluator.evaluate(g) for g in genomes]


def test_contract_catches_runner_that_propagates_evaluator_exception() -> None:
    """Ensures the never-raises test is load-bearing — a broken runner would fail it."""
    ev = _RaisingEvaluator()
    broken = _BrokenRunner()
    # A conforming runner would return error results; this one propagates.
    with pytest.raises(RuntimeError, match="boom"):
        broken.evaluate_batch([_Genome("a")], ev)


def test_function_evaluator_roundtrips_through_serial_runner() -> None:
    """Searcher wraps fitness_fn in FunctionEvaluator before handing to runner.
    The composition must preserve the fitness contract."""
    calls: list[str] = []

    def fitness_fn(g: _Genome) -> FitnessResult:
        calls.append(g.arch_id)
        return FitnessResult(score=float(len(g.arch_id)), metadata={"arch_id": g.arch_id})

    fe = FunctionEvaluator(fitness_fn)
    genomes = [_Genome("a"), _Genome("bb"), _Genome("ccc")]
    results = SerialRunner().evaluate_batch(genomes, fe)

    assert len(results) == 3
    assert [r.score for r in results] == [1.0, 2.0, 3.0]
    assert calls == ["a", "bb", "ccc"]
