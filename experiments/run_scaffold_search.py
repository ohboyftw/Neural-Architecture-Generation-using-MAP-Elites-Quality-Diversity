"""Experiment 3 (v2, budget-disciplined) — scaffold MAP-Elites on demo benchmark.

Cost discipline added 2026-04-20 after E3 v1 burned ~30 minutes on a single
hung genome (random scaffold could spec 100 LM calls × 7 problems = 700 per
eval, exceeding the 90K/month Coding Plan budget if scaled).

Hard caps in this run:
  * `MAX_TOTAL_CALLS` — abort the entire experiment when reached.
  * `PER_FITNESS_TIMEOUT_S` — abort one genome's eval after N seconds.
  * Genome bounds (in scaffold_search.py): max_llm_calls ≤ 25, max_iterations ≤ 15.

Run:
    $env:QWEN_API_KEY = "sk-..."
    py experiments/run_scaffold_search.py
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
from nagme.core import FitnessResult
from nagme.integrations.lm_budget import (
    BudgetExhausted, total_dspy_calls_across, with_timeout,
)
from nagme.integrations.lm_config import configure_for_rlm
from nagme.integrations.scaffold_search import (
    ScaffoldGenome,
    ScaffoldMutator,
    benchmark_fitness,
    make_demo_benchmark,
    random_scaffold_genome,
    scaffold_behavior_simple,
)

# ── Budget caps (tune these per run) ─────────────────────────────────────────
# v3 lightweight scaffolds: ~14 calls per genome eval × 16 evals ≈ 224 calls.
# Generous budget so we can iterate multiple times; per-fitness timeout
# lengthened because rate-limit retries can take ~30s each.
MAX_TOTAL_CALLS = 1_500          # hard ceiling
PER_FITNESS_TIMEOUT_S = 240      # 4 minutes — accommodates DashScope retries
NUM_SEEDS = 6                    # 6 random scaffolds to seed the archive
NUM_ITERATIONS = 10              # MAP-Elites iterations after seeding
RESOLUTION = 4                   # grid resolution per dim (4^4 = 256 cells)


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    log = logging.getLogger("run_scaffold_search")

    log.info("BUDGET: max %d total calls; %ds per fitness eval", MAX_TOTAL_CALLS, PER_FITNESS_TIMEOUT_S)
    log.info("configuring Qwen via Alibaba Coding Plan…")
    bundle = configure_for_rlm()
    bundle.configure_dspy_default()

    benchmark = make_demo_benchmark()
    log.info("loaded %s: %d problems, categories=%s",
             benchmark.name, len(benchmark.problems),
             sorted({p["category"] for p in benchmark.problems}))

    raw_fitness = benchmark_fitness(benchmark, num_problems=len(benchmark.problems),
                                    lm=bundle.main)

    def budgeted_fitness(genome: ScaffoldGenome) -> FitnessResult:
        used = total_dspy_calls_across(bundle.main, bundle.sub) if bundle.sub else total_dspy_calls_across(bundle.main)
        if used >= MAX_TOTAL_CALLS:
            raise BudgetExhausted(f"hit {used} >= {MAX_TOTAL_CALLS}")
        try:
            return with_timeout(raw_fitness, PER_FITNESS_TIMEOUT_S, genome)
        except TimeoutError as exc:
            log.warning("fitness timeout on %s: %s", genome.arch_id, exc)
            return FitnessResult(score=float("-inf"), error=str(exc))

    grid: Grid[ScaffoldGenome] = Grid(
        behavior_dims=4, resolution=RESOLUTION,
        behavior_bounds=[(0.0, 1.0)] * 4,
        genome_cls=ScaffoldGenome,
    )
    searcher = Searcher(
        grid=grid, mutator=ScaffoldMutator(),
        behavior_fn=scaffold_behavior_simple, fitness_fn=budgeted_fitness,
        random_genome_fn=random_scaffold_genome,
    )

    t_start = time.time()

    log.info("seeding %d random scaffolds (each = %d benchmark problems)…",
             NUM_SEEDS, len(benchmark.problems))
    seeds = [random_scaffold_genome() for _ in range(NUM_SEEDS)]
    try:
        seed_stats = searcher.initialize(seeds)
    except BudgetExhausted as exc:
        log.error("seed phase exhausted budget: %s", exc)
        seed_stats = grid.stats()
    used = total_dspy_calls_across(bundle.main, bundle.sub) if bundle.sub else total_dspy_calls_across(bundle.main)
    log.info("seed result: %s (used=%d calls, %.1fs)", seed_stats, used, time.time() - t_start)

    log.info("running MAP-Elites for up to %d iterations (or until budget)…", NUM_ITERATIONS)
    aborted = False
    for i in range(NUM_ITERATIONS):
        used = total_dspy_calls_across(bundle.main, bundle.sub) if bundle.sub else total_dspy_calls_across(bundle.main)
        if used >= MAX_TOTAL_CALLS:
            log.info("budget reached at iter %d (used=%d)", i, used)
            aborted = True
            break
        try:
            result = searcher.step()
        except BudgetExhausted as exc:
            log.info("budget exhausted mid-step: %s", exc)
            aborted = True
            break
        if i % 2 == 0:
            log.info("iter %d: used=%d  improved=%s  score=%s  %s",
                     i, used, result.get("improved"), result.get("score", "?"),
                     grid.stats())

    used = total_dspy_calls_across(bundle.main, bundle.sub) if bundle.sub else total_dspy_calls_across(bundle.main)
    final = grid.stats()
    log.info("=" * 70)
    log.info("FINAL: %s (used=%d calls, %.1fs, aborted=%s)",
             final, used, time.time() - t_start, aborted)

    if grid.stats()["num_elites"] > 0:
        log.info("\nTOP %d elites by solve-rate:", min(5, final["num_elites"]))
        for i, elite in enumerate(grid.top_k(5), 1):
            g = elite.genome
            log.info("  #%d  solve=%.2f  type=%-12s  T=%.2f  prompt=%d  sub_lm=%s",
                     i, elite.fitness, g.scaffold_type, g.temperature,
                     g.system_prompt_id, g.sub_lm)
            log.info("       expected_calls/genome=%d  behavior=%s",
                     elite.metadata.get("expected_calls", "?"),
                     "(" + ", ".join(f"{x:.3f}" for x in elite.behavior) + ")")

    out_dir = REPO_ROOT / "experiments" / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    archive_path = out_dir / f"scaffold_archive_{int(time.time())}.json"
    grid.save_json(archive_path)
    log.info("archive saved to %s", archive_path)
    log.info("DONE")


if __name__ == "__main__":
    main()
