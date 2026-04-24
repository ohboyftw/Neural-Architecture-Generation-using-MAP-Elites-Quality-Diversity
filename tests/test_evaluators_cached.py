"""CachedFitness: lookup-based evaluator with graceful miss handling."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from nagme.core import Evaluator, FitnessResult
from nagme.evaluators import CachedFitness


class _Genome:
    def __init__(self, arch_id: str) -> None:
        self.arch_id = arch_id

    def to_dict(self):
        return {"arch_id": self.arch_id}

    @classmethod
    def from_dict(cls, d):
        return cls(d["arch_id"])


@pytest.fixture
def cache_file(tmp_path: Path) -> Path:
    data = {
        "arch-1": {"val_acc": 85.0, "params": 1_000_000},
        "arch-2": {"val_acc": 91.2, "params": 2_500_000},
    }
    p = tmp_path / "cache.json"
    p.write_text(json.dumps(data))
    return p


def test_cached_fitness_is_evaluator():
    ev = CachedFitness(cache={}, key_fn=lambda g: g.arch_id)
    assert isinstance(ev, Evaluator)


def test_cached_fitness_returns_cached_score():
    cache = {"arch-1": {"val_acc": 87.5}}
    ev = CachedFitness(cache=cache, key_fn=lambda g: g.arch_id, score_key="val_acc")
    result = ev.evaluate(_Genome("arch-1"))
    assert result.score == 87.5
    assert result.error is None


def test_cached_fitness_missing_key_returns_graceful_error():
    ev = CachedFitness(cache={}, key_fn=lambda g: g.arch_id)
    result = ev.evaluate(_Genome("missing-arch"))
    assert result.score == float("-inf")
    assert result.error is not None
    assert "missing-arch" in result.error


def test_cached_fitness_metadata_keys_copied():
    cache = {"arch-1": {"val_acc": 90.0, "params": 1234, "latency": 5.0}}
    ev = CachedFitness(
        cache=cache,
        key_fn=lambda g: g.arch_id,
        metadata_keys=("params", "latency"),
    )
    result = ev.evaluate(_Genome("arch-1"))
    assert result.metadata["params"] == 1234
    assert result.metadata["latency"] == 5.0


def test_cached_fitness_from_json_file(cache_file: Path):
    ev = CachedFitness.from_json_file(cache_file, key_fn=lambda g: g.arch_id)
    assert ev.evaluate(_Genome("arch-1")).score == 85.0
    assert ev.evaluate(_Genome("arch-2")).score == 91.2


def test_cached_fitness_setup_validates_cache_is_dict():
    ev = CachedFitness(cache="not a dict", key_fn=lambda g: g.arch_id)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="cache must be a mapping"):
        ev.setup()


def test_cached_fitness_from_nb201_wraps_nats_api():
    """from_nb201 wraps a NATS-Bench-like API object.

    We mock the API since requiring the 2GB download in CI is impractical.
    The contract: API must expose query_index_by_arch + get_more_info,
    and CachedFitness.from_nb201 turns it into an Evaluator that looks
    up by genome.to_arch_str().
    """

    class _MockApi:
        def query_index_by_arch(self, arch_str: str) -> int:
            return {"nb201:foo": 42, "nb201:bar": -1}.get(arch_str, -1)

        def get_more_info(self, idx, dataset, hp, is_random):
            return {"test-accuracy": 88.7, "params": 1.5e6}

    class _Nb201Genome:
        def __init__(self, arch_str: str, arch_id: str):
            self._arch_str = arch_str
            self.arch_id = arch_id

        def to_arch_str(self) -> str:
            return self._arch_str

        def to_dict(self):
            return {"arch_id": self.arch_id}

        @classmethod
        def from_dict(cls, d):
            return cls("", d["arch_id"])

    ev = CachedFitness.from_nb201(_MockApi(), dataset="cifar10")
    ev.setup()

    hit = ev.evaluate(_Nb201Genome("nb201:foo", "arch-foo"))
    assert hit.score == 88.7
    assert hit.error is None
    assert hit.metadata["dataset"] == "cifar10"

    miss = ev.evaluate(_Nb201Genome("nb201:unknown", "arch-x"))
    assert miss.score == float("-inf")
    assert miss.error is not None
