"""SpectralProxyFitness: short-training proxy on a toy model.

These tests require torch. If torch is missing they skip; they do NOT
require a GPU (device="cpu" by default).
"""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from nagme.core import Evaluator, FitnessResult
from nagme.evaluators import SpectralProxyFitness


class _ToyGenome:
    def __init__(self, hidden: int = 16) -> None:
        self.hidden = hidden
        self.arch_id = f"toy-h{hidden}"

    def to_dict(self):
        return {"hidden": self.hidden, "arch_id": self.arch_id}

    @classmethod
    def from_dict(cls, d):
        g = cls(hidden=d["hidden"])
        g.arch_id = d["arch_id"]
        return g


def _toy_model_factory(genome: _ToyGenome) -> "torch.nn.Module":
    return torch.nn.Sequential(
        torch.nn.Linear(8, genome.hidden),
        torch.nn.ReLU(),
        torch.nn.Linear(genome.hidden, 2),
    )


def _toy_dataset_factory():
    x = torch.randn(64, 8)
    y = torch.randint(0, 2, (64,))
    ds = torch.utils.data.TensorDataset(x, y)
    return torch.utils.data.DataLoader(ds, batch_size=16)


def test_spectral_proxy_is_evaluator():
    ev = SpectralProxyFitness(
        model_factory=_toy_model_factory,
        dataset_factory=_toy_dataset_factory,
        num_steps=5,
        device="cpu",
    )
    assert isinstance(ev, Evaluator)


def test_spectral_proxy_returns_finite_score_on_toy_model():
    ev = SpectralProxyFitness(
        model_factory=_toy_model_factory,
        dataset_factory=_toy_dataset_factory,
        num_steps=5,
        device="cpu",
    )
    ev.setup()
    result = ev.evaluate(_ToyGenome(hidden=8))
    ev.teardown()
    assert math.isfinite(result.score)
    assert result.error is None
    assert "spectral_max_history" in result.metadata
    assert len(result.metadata["spectral_max_history"]) == 5


def test_spectral_proxy_aborts_when_threshold_exceeded():
    """A pathological genome can push spectral_max above the abort threshold
    early. With threshold=1e-6, even a well-behaved toy model aborts after
    step 1 because ReLU activations will have spectral norm > 1e-6."""
    ev = SpectralProxyFitness(
        model_factory=_toy_model_factory,
        dataset_factory=_toy_dataset_factory,
        num_steps=20,
        abort_threshold=1e-6,
        device="cpu",
    )
    ev.setup()
    result = ev.evaluate(_ToyGenome(hidden=8))
    ev.teardown()
    assert result.metadata.get("aborted") is True
    assert len(result.metadata["spectral_max_history"]) < 20


def test_spectral_proxy_exception_in_model_factory_is_caught_by_as_fitness_fn():
    """If model_factory raises, evaluate() propagates (per spec), but
    as_fitness_fn wraps. Test the latter since that's how Searcher uses it."""
    from nagme.core import as_fitness_fn

    def bad_factory(g):
        raise ValueError("bad config")

    ev = SpectralProxyFitness(
        model_factory=bad_factory,
        dataset_factory=_toy_dataset_factory,
        num_steps=5,
        device="cpu",
    )
    fn = as_fitness_fn(ev)
    result = fn(_ToyGenome(hidden=8))
    assert result.score == float("-inf")
    assert "bad config" in (result.error or "")
