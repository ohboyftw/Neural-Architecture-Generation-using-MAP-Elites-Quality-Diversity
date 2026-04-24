"""Tests for nagme.runners — Runner protocol + Serial/ProcessPool/Modal."""

from __future__ import annotations

import math

import pytest

from nagme.core import FitnessResult
from nagme.evaluators import SyntheticFitness
from nagme.runners import ProcessPoolRunner, Runner, SerialRunner


class _Genome:
    def __init__(self, arch_id: str) -> None:
        self.arch_id = arch_id

    def to_dict(self):
        return {"arch_id": self.arch_id}

    @classmethod
    def from_dict(cls, d):
        return cls(d["arch_id"])


class _RaisingEvaluator:
    def setup(self):
        return None

    def evaluate(self, genome):
        raise RuntimeError(f"boom: {genome.arch_id}")

    def teardown(self):
        return None


def test_serial_runner_matches_loop() -> None:
    ev = SyntheticFitness(seed=7)
    genomes = [_Genome(f"g{i}") for i in range(5)]

    expected = [ev.evaluate(g) for g in genomes]
    got = SerialRunner().evaluate_batch(genomes, ev)

    assert [r.score for r in got] == [r.score for r in expected]
    assert all(isinstance(r, FitnessResult) for r in got)


def test_serial_runner_wraps_exceptions_as_error_result() -> None:
    ev = _RaisingEvaluator()
    got = SerialRunner().evaluate_batch([_Genome("x")], ev)
    assert got[0].score == float("-inf")
    assert got[0].error is not None
    assert "boom" in got[0].error


def test_runner_protocol_is_runtime_checkable() -> None:
    assert isinstance(SerialRunner(), Runner)


def test_process_pool_runner_matches_serial() -> None:
    ev = SyntheticFitness(seed=42)
    genomes = [_Genome(f"p{i}") for i in range(8)]

    serial = SerialRunner().evaluate_batch(genomes, ev)
    pool = ProcessPoolRunner(num_workers=2).evaluate_batch(genomes, ev)

    assert [r.score for r in pool] == [r.score for r in serial]


def test_process_pool_runner_preserves_order() -> None:
    ev = SyntheticFitness(seed=1)
    # arch_ids deliberately mixed so any non-index-based reassembly would scramble.
    genomes = [_Genome(f"ord-{i}") for i in [3, 1, 4, 1, 5, 9, 2, 6]]

    serial = SerialRunner().evaluate_batch(genomes, ev)
    pool = ProcessPoolRunner(num_workers=3).evaluate_batch(genomes, ev)

    for s, p in zip(serial, pool):
        assert s.score == p.score
        assert s.metadata["arch_id"] == p.metadata["arch_id"]


def test_process_pool_runner_error_becomes_graceful_result() -> None:
    ev = _RaisingEvaluator()
    got = ProcessPoolRunner(num_workers=2).evaluate_batch(
        [_Genome("a"), _Genome("b")], ev
    )
    assert len(got) == 2
    for r in got:
        assert r.score == float("-inf")
        assert r.error is not None


def test_modal_runner_import_error_without_modal() -> None:
    modal_available = True
    try:
        import modal  # noqa: F401
    except ImportError:
        modal_available = False

    if modal_available:
        pytest.skip("modal is installed; cannot test the ImportError branch")

    from nagme.runners import ModalRunner

    with pytest.raises(ImportError) as exc_info:
        ModalRunner()
    assert "nagme[modal]" in str(exc_info.value)


def test_searcher_accepts_runner_kwarg() -> None:
    from nagme.core import Mutator
    from nagme.mapelites import Grid, Searcher

    class _Mut:
        def mutate(self, g):
            return _Genome(g.arch_id + "m")

    grid: Grid = Grid(behavior_dims=1, resolution=4)
    ev = SyntheticFitness(seed=0)
    searcher = Searcher(
        grid=grid,
        mutator=_Mut(),
        behavior_fn=lambda g: (float(len(g.arch_id) % 4) / 4.0,),
        fitness_fn=lambda g: ev.evaluate(g),
        random_genome_fn=lambda: _Genome("r"),
        runner=SerialRunner(),
    )
    assert searcher.runner is not None
    # Run a few iterations; must not crash.
    stats = searcher.run(num_iterations=3, log_every=0)
    assert math.isfinite(stats["qd_score"]) or stats["qd_score"] == 0.0
