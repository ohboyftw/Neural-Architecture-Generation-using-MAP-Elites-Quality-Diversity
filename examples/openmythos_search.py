"""End-to-end demo: MAP-Elites quality-diversity search over OpenMythos config space.

Run: `py examples/openmythos_search.py`

Requires:
    pip install -e .
    pip install git+https://github.com/kyegomez/OpenMythos.git@<sha>

Doubles as a smoke test (Pattern 6 — golden path with trace) for the full
nagme → openmythos integration pipeline. Should complete in <2 minutes on CPU.
"""

from __future__ import annotations

import logging

from nagme import Grid, Searcher
from nagme.integrations.openmythos import (
    LockedDims,
    MythosGenome,
    MythosMutator,
    mythos_behavior_fast,
    random_mythos_genome,
    zero_shot_mythos_fitness,
)


def main(num_iterations: int = 50, num_seeds: int = 8) -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("openmythos_search")

    # CPU-friendly locked dims
    locked = LockedDims(vocab_size=1024, dim=64, n_heads=4, n_kv_heads=2, max_seq_len=128)

    # 4-D fast behavior space (no model instantiation per behavior call).
    grid: Grid[MythosGenome] = Grid(
        behavior_dims=4,
        resolution=6,
        behavior_bounds=[(0.0, 1.0)] * 4,
        genome_cls=MythosGenome,
    )

    searcher = Searcher(
        grid=grid,
        mutator=MythosMutator(),
        behavior_fn=mythos_behavior_fast,
        fitness_fn=zero_shot_mythos_fitness,
        random_genome_fn=lambda: random_mythos_genome(locked=locked),
    )

    log.info("seeding archive with %d random genomes", num_seeds)
    seeds = [random_mythos_genome(locked=locked) for _ in range(num_seeds)]
    log.info("seed result: %s", searcher.initialize(seeds))

    log.info("running %d MAP-Elites iterations", num_iterations)
    final = searcher.run(num_iterations=num_iterations, log_every=10)
    log.info("final stats: %s", final)

    log.info("top 5 elites by fitness:")
    for i, elite in enumerate(grid.top_k(5), 1):
        log.info("  #%d  score=%.3f  attn=%s  experts=%d/%d  depth=%d  rho=%s",
                 i, elite.fitness, elite.genome.attn_type,
                 elite.genome.n_experts_per_tok, elite.genome.n_experts,
                 elite.genome.prelude_layers + elite.genome.coda_layers
                 + elite.genome.max_loop_iters,
                 elite.metadata.get("param_count"))


if __name__ == "__main__":
    main()
