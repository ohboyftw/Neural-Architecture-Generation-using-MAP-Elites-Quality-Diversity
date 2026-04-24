"""End-to-end demo: MAP-Elites quality-diversity search over OpenMythos config space.

Run: `py examples/openmythos_search.py`

Uses the P0 Evaluator API (`FunctionEvaluator` + `EvaluatorContext`) to wrap
`zero_shot_mythos_fitness` with explicit setup/teardown. Falls back to
`SyntheticFitness` when `open_mythos` isn't importable so the demo still
runs end-to-end on CI and researcher laptops.

Writes a grid snapshot to `examples/output/openmythos_search/grid.json`.
"""

from __future__ import annotations

import logging
from pathlib import Path

from nagme import (
    EvaluatorContext,
    FunctionEvaluator,
    Grid,
    Searcher,
)
from nagme.evaluators import SyntheticFitness
from nagme.integrations.openmythos import (
    LockedDims,
    MythosGenome,
    MythosMutator,
    mythos_behavior_fast,
    random_mythos_genome,
    zero_shot_mythos_fitness,
)

OUTPUT_DIR = Path(__file__).parent / "output" / "openmythos_search"


def _select_evaluator():
    """Prefer zero-shot fitness; fall back to SyntheticFitness if torch/open_mythos missing."""
    try:
        import open_mythos  # noqa: F401
        import torch  # noqa: F401

        return FunctionEvaluator(zero_shot_mythos_fitness), "zero_shot_mythos_fitness"
    except ImportError:
        return SyntheticFitness(seed=0), "SyntheticFitness(fallback)"


def main(num_iterations: int = 30, num_seeds: int = 6) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("openmythos_search")

    locked = LockedDims(vocab_size=1024, dim=64, n_heads=4, n_kv_heads=2, max_seq_len=128)

    grid: Grid[MythosGenome] = Grid(
        behavior_dims=4,
        resolution=6,
        behavior_bounds=[(0.0, 1.0)] * 4,
        genome_cls=MythosGenome,
    )

    evaluator, evaluator_name = _select_evaluator()
    log.info("evaluator=%s", evaluator_name)

    with EvaluatorContext(evaluator) as fitness_fn:
        searcher = Searcher(
            grid=grid,
            mutator=MythosMutator(),
            behavior_fn=mythos_behavior_fast,
            fitness_fn=fitness_fn,
            random_genome_fn=lambda: random_mythos_genome(locked=locked),
        )

        seeds = [random_mythos_genome(locked=locked) for _ in range(num_seeds)]
        log.info("seed result: %s", searcher.initialize(seeds))

        final = searcher.run(num_iterations=num_iterations, log_every=10)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    grid.save_json(OUTPUT_DIR / "grid.json")

    log.info("QD stats: coverage=%.3f qd_score=%.3f max_fitness=%.3f num_elites=%d",
             final["coverage"], final["qd_score"],
             final["max_fitness"], final["num_elites"])


if __name__ == "__main__":
    main()
