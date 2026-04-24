"""Experiment 7 — MAP-Elites on NAS-Bench-201 with synthetic surrogate fitness.

First end-to-end run of the NAGME QD engine on a *second* architecture
family (NAS-Bench-201's 4-node DAG cell space, 15,625 unique cells).

Why synthetic fitness here: the real cached benchmark requires a 2GB
download (NATS-Bench file). The synthetic surrogate in
`nagme/integrations/nasbench201.py` matches the relative ordering well
enough to validate the engine and behavior space; swap to
`cached_fitness(api=...)` once the file is local.

Output: archive saved to `experiments/output/nb201_archive_<ts>.json`.

Run:
    py experiments/run_mapelites_nasbench.py
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nagme import Grid, Searcher
from nagme.integrations.nasbench201 import (
    NB201Genome,
    NB201Mutator,
    nb201_behavior_default,
    random_nb201_genome,
    synthetic_fitness,
)


NUM_SEEDS = 50
NUM_ITERATIONS = 2_000  # cheap surrogate — let it run hot
RESOLUTION = 5  # 5^4 = 625 cells, ~4% of search space


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    log = logging.getLogger("run_mapelites_nasbench")

    grid: Grid[NB201Genome] = Grid(
        behavior_dims=4, resolution=RESOLUTION,
        behavior_bounds=[(0.0, 1.0)] * 4,
        genome_cls=NB201Genome,
    )
    searcher = Searcher(
        grid=grid, mutator=NB201Mutator(),
        behavior_fn=nb201_behavior_default,
        fitness_fn=synthetic_fitness,
        random_genome_fn=random_nb201_genome,
    )

    t0 = time.time()
    log.info("seeding %d random NB201 cells…", NUM_SEEDS)
    seeds = [random_nb201_genome() for _ in range(NUM_SEEDS)]
    seed_stats = searcher.initialize(seeds)
    log.info("seed result: %s", seed_stats)

    log.info("running %d MAP-Elites iterations…", NUM_ITERATIONS)
    for i in range(NUM_ITERATIONS):
        searcher.step()
        if i % 200 == 0:
            log.info("iter %d: %s", i, grid.stats())

    final = grid.stats()
    log.info("=" * 70)
    log.info("FINAL: %s (%.1fs)", final, time.time() - t0)

    log.info("\nTOP 10 elites by synthetic score:")
    for rank, elite in enumerate(grid.top_k(10), 1):
        g = elite.genome
        log.info("  #%d  score=%6.2f  arch=%s  behavior=%s",
                 rank, elite.fitness, g.to_arch_str(),
                 "(" + ", ".join(f"{x:.2f}" for x in elite.behavior) + ")")

    out_dir = REPO_ROOT / "experiments" / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    archive_path = out_dir / f"nb201_archive_{int(time.time())}.json"
    grid.save_json(archive_path)
    log.info("archive saved to %s", archive_path)
    log.info("DONE")


if __name__ == "__main__":
    main()
