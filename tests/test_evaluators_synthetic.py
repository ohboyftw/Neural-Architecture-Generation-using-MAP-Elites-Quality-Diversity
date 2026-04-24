"""SyntheticFitness: deterministic, seed-driven, suitable for CI + sanity runs."""

from __future__ import annotations

import math

from nagme.core import Evaluator, FitnessResult
from nagme.evaluators import SyntheticFitness


class _Genome:
    def __init__(self, arch_id: str) -> None:
        self.arch_id = arch_id

    def to_dict(self):
        return {"arch_id": self.arch_id}

    @classmethod
    def from_dict(cls, d):
        return cls(d["arch_id"])


def test_synthetic_fitness_is_evaluator():
    assert isinstance(SyntheticFitness(), Evaluator)


def test_synthetic_fitness_is_deterministic_for_same_seed():
    ev1 = SyntheticFitness(seed=42)
    ev2 = SyntheticFitness(seed=42)
    g = _Genome("arch-001")
    assert ev1.evaluate(g).score == ev2.evaluate(g).score


def test_synthetic_fitness_differs_across_seeds():
    g = _Genome("arch-001")
    a = SyntheticFitness(seed=1).evaluate(g).score
    b = SyntheticFitness(seed=2).evaluate(g).score
    assert a != b


def test_synthetic_fitness_differs_across_genomes():
    ev = SyntheticFitness(seed=0)
    assert ev.evaluate(_Genome("a")).score != ev.evaluate(_Genome("b")).score


def test_synthetic_fitness_returns_finite_score():
    ev = SyntheticFitness(seed=0)
    result = ev.evaluate(_Genome("arch-xyz"))
    assert math.isfinite(result.score)
    assert result.error is None


def test_synthetic_fitness_score_in_documented_range():
    """Score stays in [0, 100] so it reads like a val-acc percentage."""
    ev = SyntheticFitness(seed=0)
    for i in range(50):
        result = ev.evaluate(_Genome(f"arch-{i}"))
        assert 0.0 <= result.score <= 100.0


def test_synthetic_fitness_noise_changes_output():
    g = _Genome("arch-001")
    noiseless = SyntheticFitness(seed=0, noise_std=0.0).evaluate(g).score
    noisy = SyntheticFitness(seed=0, noise_std=5.0).evaluate(g).score
    # Different seeds for random module mean same-seed SyntheticFitness with
    # noise != without noise.
    assert noiseless != noisy
