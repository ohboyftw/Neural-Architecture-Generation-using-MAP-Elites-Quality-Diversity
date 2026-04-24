"""CachedFitness — evaluator that looks up fitness in a pre-computed table.

Designed for NAS-Bench-201, NATS-Bench, and any custom cache where evaluating
a new genome means dict-lookup, not training.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Mapping

from nagme.core import FitnessResult


class CachedFitness:
    """Evaluator backed by a dict-like cache.

    The cache maps a string key (derived from the genome via `key_fn`) to a
    dict of metrics. `score_key` selects the scalar used as fitness.
    """

    def __init__(
        self,
        cache: Mapping[str, Mapping[str, Any]],
        key_fn: Callable[[Any], str],
        score_key: str = "val_acc",
        metadata_keys: tuple[str, ...] = (),
    ) -> None:
        self._cache = cache
        self._key_fn = key_fn
        self._score_key = score_key
        self._metadata_keys = metadata_keys

    def setup(self) -> None:
        if not isinstance(self._cache, Mapping):
            raise TypeError(
                f"cache must be a mapping, got {type(self._cache).__name__}"
            )

    def evaluate(self, genome: Any) -> FitnessResult:
        key = self._key_fn(genome)
        entry = self._cache.get(key)
        if entry is None:
            return FitnessResult(
                score=float("-inf"),
                error=f"cache miss: key={key!r}",
            )
        if self._score_key not in entry:
            return FitnessResult(
                score=float("-inf"),
                error=f"score_key {self._score_key!r} missing for key={key!r}",
            )
        metadata = {"arch_id": genome.arch_id, "cache_key": key}
        for mk in self._metadata_keys:
            if mk in entry:
                metadata[mk] = entry[mk]
        return FitnessResult(score=float(entry[self._score_key]), metadata=metadata)

    def teardown(self) -> None:
        return None

    @classmethod
    def from_json_file(
        cls,
        path: Path | str,
        key_fn: Callable[[Any], str],
        score_key: str = "val_acc",
        metadata_keys: tuple[str, ...] = (),
    ) -> "CachedFitness":
        """Load cache from a JSON file where top-level keys are cache keys."""
        data = json.loads(Path(path).read_text())
        if not isinstance(data, dict):
            raise ValueError(f"expected top-level dict in {path}, got {type(data)}")
        return cls(cache=data, key_fn=key_fn, score_key=score_key,
                   metadata_keys=metadata_keys)

    @classmethod
    def from_nb201(
        cls,
        api: Any,
        dataset: str = "cifar10",
        metric: str = "test-accuracy",
        epoch: int = 200,
    ) -> "CachedFitness":
        """Wrap a NATS-Bench-style API into a CachedFitness evaluator.

        The API must expose:
          * query_index_by_arch(arch_str) -> int (returns <0 on miss)
          * get_more_info(idx, dataset, hp, is_random) -> dict

        Genomes passed to evaluate() must expose a .to_arch_str() method.
        dataset/metric/epoch are embedded in each result's metadata.
        """

        class _Nb201Cache(Mapping):
            """Lazy Mapping that defers lookups to the NATS-Bench API."""

            def __getitem__(self, arch_str: str) -> dict:
                idx = api.query_index_by_arch(arch_str)
                if idx < 0:
                    raise KeyError(arch_str)
                entry = api.get_more_info(idx, dataset, hp=epoch, is_random=False)
                # Inject constants so parent.evaluate can surface them via
                # metadata_keys — no need for a separate wrapper layer.
                return {**entry, "dataset": dataset, "metric": metric, "epoch": epoch}

            def __iter__(self):  # Mapping requires it; unused
                return iter(())

            def __len__(self):
                return 0

            def get(self, key, default=None):
                try:
                    return self[key]
                except KeyError:
                    return default

        return cls(
            cache=_Nb201Cache(),
            key_fn=lambda g: g.to_arch_str(),
            score_key=metric,
            metadata_keys=("params", "dataset", "metric", "epoch"),
        )
