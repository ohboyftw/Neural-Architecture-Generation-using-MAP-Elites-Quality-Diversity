"""DSPy-seeded archive bootstrap + SyntheticFitness iteration.

Run: `py examples/dspy_seeded_demo.py`

Shows the NAGME pattern for literature-guided bootstrapping:
  1. A `PaperSeeder` would extract genomes from paper PDFs via dspy.RLM.
  2. The seed list is handed to `Searcher.initialize(seeds)`, populating the
     archive with "known-good" starting points before random mutation begins.
  3. MAP-Elites iterates from there with a deterministic `SyntheticFitness`.

Because dspy-ai + an LLM provider are heavy dependencies that don't belong in
a 60-second demo, this example *simulates* the seeder output with three
hand-picked NB201 cells that roughly correspond to ResNet-ish / inception-ish
/ skip-heavy patterns from the NAS literature. Swap `_seeded_genomes()` for a
real `PaperSeeder(NB201Genome, lm=dspy.LM(...)).seed_archive(paper_texts)`
when running against actual papers.
"""

from __future__ import annotations

import logging
import random
from pathlib import Path

from nagme import EvaluatorContext, Grid, Searcher
from nagme.evaluators import SyntheticFitness
from nagme.integrations.nasbench201 import (
    NB201Genome,
    NB201Mutator,
    nb201_behavior_default,
    random_nb201_genome,
)

OUTPUT_DIR = Path(__file__).parent / "output" / "dspy_seeded_demo"


def _seeded_genomes() -> list[NB201Genome]:
    """Simulated `PaperSeeder.seed_archive()` output — hand-picked NB201 cells."""
    return [
        # "ResNet-ish": dense 3x3 convs with one skip connection.
        NB201Genome(edges=("nor_conv_3x3", "nor_conv_3x3", "skip_connect",
                           "nor_conv_3x3", "nor_conv_3x3", "nor_conv_3x3")),  # type: ignore[arg-type]
        # "Inception-ish": mixed 1x1 and 3x3.
        NB201Genome(edges=("nor_conv_1x1", "nor_conv_3x3", "nor_conv_1x1",
                           "nor_conv_3x3", "nor_conv_1x1", "nor_conv_3x3")),  # type: ignore[arg-type]
        # "Skip-heavy": shortcut-dominant like DenseNet stems.
        NB201Genome(edges=("skip_connect", "nor_conv_3x3", "skip_connect",
                           "nor_conv_1x1", "skip_connect", "nor_conv_3x3")),  # type: ignore[arg-type]
        # "Sparse": mostly pool + 1x1, minimal depth.
        NB201Genome(edges=("avg_pool_3x3", "nor_conv_1x1", "skip_connect",
                           "avg_pool_3x3", "nor_conv_1x1", "nor_conv_1x1")),  # type: ignore[arg-type]
    ]


def main(num_iterations: int = 300) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("dspy_seeded_demo")

    rng = random.Random(42)
    seeds = _seeded_genomes()
    log.info("simulated PaperSeeder yielded %d literature-derived genomes", len(seeds))
    for i, g in enumerate(seeds, 1):
        log.info("  seed #%d  arch_id=%s  behavior=%s",
                 i, g.arch_id, nb201_behavior_default(g))

    evaluator = SyntheticFitness(seed=7, noise_std=1.0)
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

        seed_stats = searcher.initialize(seeds)
        log.info("seeded archive: %s", seed_stats)

        final = searcher.run(num_iterations=num_iterations, log_every=50)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    grid.save_json(OUTPUT_DIR / "grid.json")

    top = grid.top_k(3)
    log.info("top 3 elites after %d iterations:", num_iterations)
    for i, elite in enumerate(top, 1):
        log.info("  #%d  fitness=%.3f  behavior=%s", i, elite.fitness, elite.behavior)

    log.info("QD stats: coverage=%.3f qd_score=%.3f max_fitness=%.3f num_elites=%d",
             final["coverage"], final["qd_score"],
             final["max_fitness"], final["num_elites"])


if __name__ == "__main__":
    main()
