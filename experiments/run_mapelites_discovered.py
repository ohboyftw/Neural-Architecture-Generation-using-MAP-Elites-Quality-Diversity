"""Experiment 2 — MAP-Elites over OpenMythos using the RLM-discovered behavior space.

Composes:
  * The 5-D behavior_fn produced by experiment 1 (discover_behavior_space.py)
  * MythosMutator (perturbs config fields)
  * zero_shot_mythos_fitness (Zen-Score-style proxy: log-variance of model
    output on random Gaussian inputs - alpha * log(param_count))
  * nagme.MAPElites Searcher

Output: an archive (JSON) of diverse high-fitness MythosConfigs, indexed by
the RLM-discovered behavior dimensions. This is figure-2 of the paper:
"the same engine, driven by an LM-discovered behavior space, produces a
diverse Pareto front over a brand-new architecture family."

Run:
    py experiments/run_mapelites_discovered.py
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nagme import Grid, Searcher
from nagme.integrations.dspy_behavior_discovery import (
    BehaviorDimSpec,
    make_behavior_fn_from_specs,
)
from nagme.integrations.openmythos import (
    LockedDims,
    MythosGenome,
    MythosMutator,
    random_mythos_genome,
    zero_shot_mythos_fitness,
)


def _latest_discovered_specs() -> tuple[list[BehaviorDimSpec], Path]:
    out_dir = REPO_ROOT / "experiments" / "output"
    candidates = sorted(out_dir.glob("behavior_space_*.json"))
    if not candidates:
        raise FileNotFoundError(
            "No behavior_space_*.json found. Run experiments/discover_behavior_space.py first."
        )
    latest = candidates[-1]
    data = json.loads(latest.read_text())
    specs = [BehaviorDimSpec.model_validate(s) for s in data["specs"]]
    return specs, latest


def main(num_seeds: int = 12, num_iterations: int = 50, resolution: int = 5) -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    log = logging.getLogger("run_mapelites_discovered")

    specs, src = _latest_discovered_specs()
    log.info("loaded %d discovered behavior dims from %s", len(specs), src.name)
    for s in specs:
        log.info("  - %s (%s on %s)", s.name, s.operator, s.expression or s.field_path)

    behavior_fn = make_behavior_fn_from_specs(specs)
    behavior_dims = len(specs)

    locked = LockedDims(vocab_size=512, dim=32, n_heads=4, n_kv_heads=2, max_seq_len=64)

    grid: Grid[MythosGenome] = Grid(
        behavior_dims=behavior_dims,
        resolution=resolution,
        behavior_bounds=[(0.0, 1.0)] * behavior_dims,
        genome_cls=MythosGenome,
    )

    searcher = Searcher(
        grid=grid,
        mutator=MythosMutator(),
        behavior_fn=behavior_fn,
        fitness_fn=lambda g: zero_shot_mythos_fitness(g, num_probes=2, seq_len=32),
        random_genome_fn=lambda: random_mythos_genome(locked=locked),
    )

    log.info("seeding archive with %d random genomes…", num_seeds)
    seeds = [random_mythos_genome(locked=locked) for _ in range(num_seeds)]
    t_seed = time.time()
    seed_stats = searcher.initialize(seeds)
    log.info("seed result: %s (%.1fs)", seed_stats, time.time() - t_seed)

    log.info("running MAP-Elites for %d iterations…", num_iterations)
    t_run = time.time()
    final = searcher.run(num_iterations=num_iterations, log_every=5)
    log.info("final stats: %s (%.1fs)", final, time.time() - t_run)

    log.info("=" * 60)
    log.info("TOP 5 ELITES BY FITNESS")
    log.info("=" * 60)
    for i, elite in enumerate(grid.top_k(5), 1):
        log.info("  #%d  score=%.3f  attn=%s  experts=%d/%d  depth=%d  prelude=%d/coda=%d/loops=%d  rank=%d",
                 i, elite.fitness, elite.genome.attn_type,
                 elite.genome.n_experts_per_tok, elite.genome.n_experts,
                 elite.genome.prelude_layers + elite.genome.coda_layers + elite.genome.max_loop_iters,
                 elite.genome.prelude_layers, elite.genome.coda_layers, elite.genome.max_loop_iters,
                 elite.genome.lora_rank)
        log.info("       behavior=%s  params=%s",
                 "(" + ", ".join(f"{x:.3f}" for x in elite.behavior) + ")",
                 elite.metadata.get("param_count", "?"))

    out_dir = REPO_ROOT / "experiments" / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    archive_path = out_dir / f"mapelites_archive_{int(time.time())}.json"
    grid.save_json(archive_path)
    log.info("archive saved to %s", archive_path)
    log.info("DONE")


if __name__ == "__main__":
    main()
