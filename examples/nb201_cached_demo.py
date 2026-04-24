"""NB201 cached-evaluator demo: MAP-Elites over NAS-Bench-201 cells.

Run: `py examples/nb201_cached_demo.py`

Demonstrates the `CachedFitness` evaluator pattern — the shape of a real
NAS-Bench-201 / NATS-Bench workflow, minus the 2GB benchmark download.

Strategy:
1. Build a lazy `Mapping` that computes `{val_acc, params}` per `arch_str` via
   the closed-form `synthetic_fitness` surrogate on first access.
2. Wrap that mapping in `CachedFitness` (same class that powers `from_nb201`).
3. Run 500 MAP-Elites iterations over the 4-D behavior space.

With a real NATS-Bench API on disk, swap the mapping for
`CachedFitness.from_nb201(api=load_nats_bench(...))`. Everything else stays
the same — this demo is structurally identical to the production path.
"""

from __future__ import annotations

import logging
import random
from collections.abc import Mapping
from pathlib import Path

from nagme import EvaluatorContext, Grid, Searcher
from nagme.evaluators import CachedFitness
from nagme.integrations.nasbench201 import (
    NB201Genome,
    NB201Mutator,
    nb201_behavior_default,
    random_nb201_genome,
    synthetic_fitness,
)

OUTPUT_DIR = Path(__file__).parent / "output" / "nb201_cached_demo"


class _SyntheticNb201Cache(Mapping):
    """Lazy Mapping — mirrors `CachedFitness.from_nb201`'s lazy-API pattern."""

    def __init__(self) -> None:
        self._memo: dict[str, dict] = {}

    def __getitem__(self, arch_str: str) -> dict:
        if arch_str in self._memo:
            return self._memo[arch_str]
        genome = NB201Genome(edges=self._parse_arch_str(arch_str))  # type: ignore[arg-type]
        result = synthetic_fitness(genome)
        if not result.is_valid():
            raise KeyError(arch_str)
        entry = {
            "val_acc": result.score,
            "params": result.metadata.get("n_conv_3x3", 0.0) * 1e6,
        }
        self._memo[arch_str] = entry
        return entry

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    def __iter__(self):
        return iter(self._memo)

    def __len__(self):
        return len(self._memo)

    @staticmethod
    def _parse_arch_str(s: str) -> tuple:
        # Format: |e0~0|+|e1~0|e2~1|+|e3~0|e4~1|e5~2|
        tokens = [t.split("~", 1)[0] for t in s.split("|") if "~" in t]
        return tuple(tokens)


def main(num_iterations: int = 500, num_seeds: int = 16) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("nb201_cached_demo")

    rng = random.Random(0)
    cache = _SyntheticNb201Cache()
    log.info("lazy synthetic NB201 cache ready (populates on access)")

    evaluator = CachedFitness(
        cache=cache,
        key_fn=lambda g: g.to_arch_str(),
        score_key="val_acc",
        metadata_keys=("params",),
    )

    grid: Grid[NB201Genome] = Grid(
        behavior_dims=4,
        resolution=6,
        behavior_bounds=[(0.0, 1.0)] * 4,
        genome_cls=NB201Genome,
    )

    with EvaluatorContext(evaluator) as fitness_fn:
        searcher = Searcher(
            grid=grid,
            mutator=NB201Mutator(rng=rng),
            behavior_fn=nb201_behavior_default,
            fitness_fn=fitness_fn,
            random_genome_fn=lambda: random_nb201_genome(rng),
        )

        seeds = [random_nb201_genome(rng) for _ in range(num_seeds)]
        log.info("seed result: %s", searcher.initialize(seeds))

        final = searcher.run(num_iterations=num_iterations, log_every=100)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    grid.save_json(OUTPUT_DIR / "grid.json")

    log.info("QD stats: coverage=%.3f qd_score=%.3f max_fitness=%.3f num_elites=%d",
             final["coverage"], final["qd_score"],
             final["max_fitness"], final["num_elites"])


if __name__ == "__main__":
    main()
