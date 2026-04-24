"""Experiment 6 — scaffold MAP-Elites with the GEPA-evolved template pool.

Mirrors `run_scaffold_search.py` (E3 v3) byte-for-byte except that the
module-level `SCAFFOLD_PROMPT_TEMPLATES` is replaced with the evolved
TemplatePool produced by E5 (`run_gepa_evolve.py`).

Compare the resulting archive (max fitness, QD-score, coverage) against
E3 v3's baseline (`scaffold_archive_*.json`, max=0.857).

Usage:
    $env:QWEN_API_KEY = "sk-..."
    py experiments/run_scaffold_search_evolved.py [path/to/template_pool_*.json]

If no pool path is given, the most recent `template_pool_*.json` in
`experiments/output/` is used.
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
from nagme.integrations import scaffold_search as _ss
from nagme.integrations.dspy_gepa_templates import TemplatePool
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

# Match E3 v3 caps so the comparison is apples-to-apples.
MAX_TOTAL_CALLS = 1_500
PER_FITNESS_TIMEOUT_S = 240
NUM_SEEDS = 6
NUM_ITERATIONS = 10
RESOLUTION = 4


def _resolve_pool_path() -> Path:
    if len(sys.argv) >= 2:
        return Path(sys.argv[1])
    out_dir = REPO_ROOT / "experiments" / "output"
    candidates = sorted(out_dir.glob("template_pool_*.json"))
    if not candidates:
        raise FileNotFoundError(
            f"no template_pool_*.json under {out_dir}; run E5 first")
    return candidates[-1]


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    log = logging.getLogger("run_scaffold_search_evolved")

    pool_path = _resolve_pool_path()
    pool = TemplatePool.load_json(pool_path)
    evolved_templates = pool.as_template_list()
    log.info("loaded %d evolved templates from %s", len(evolved_templates), pool_path.name)
    if len(evolved_templates) != len(_ss.SCAFFOLD_PROMPT_TEMPLATES):
        log.warning(
            "evolved pool size %d != hand-curated %d; system_prompt_id bounds "
            "(0..5) may not all be reachable", len(evolved_templates),
            len(_ss.SCAFFOLD_PROMPT_TEMPLATES))

    # Monkeypatch the module-level template list. ScaffoldGenome.system_prompt_id
    # range is [0, 5], so we need >= 6 entries; the GEPA pool from E5 has 6.
    _ss.SCAFFOLD_PROMPT_TEMPLATES.clear()
    _ss.SCAFFOLD_PROMPT_TEMPLATES.extend(evolved_templates)
    log.info("SCAFFOLD_PROMPT_TEMPLATES replaced with evolved pool")
    for i, e in enumerate(pool.entries):
        log.info("  prompt %d  fitness=%.3f  seed=%d  preview=%s",
                 i, e.fitness, e.seed_template_id,
                 e.template[:120].replace("\n", " "))

    log.info("BUDGET: max %d total calls; %ds per fitness eval",
             MAX_TOTAL_CALLS, PER_FITNESS_TIMEOUT_S)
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
        used = (total_dspy_calls_across(bundle.main, bundle.sub)
                if bundle.sub else total_dspy_calls_across(bundle.main))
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
    used = (total_dspy_calls_across(bundle.main, bundle.sub)
            if bundle.sub else total_dspy_calls_across(bundle.main))
    log.info("seed result: %s (used=%d calls, %.1fs)",
             seed_stats, used, time.time() - t_start)

    log.info("running MAP-Elites for up to %d iterations (or until budget)…",
             NUM_ITERATIONS)
    aborted = False
    for i in range(NUM_ITERATIONS):
        used = (total_dspy_calls_across(bundle.main, bundle.sub)
                if bundle.sub else total_dspy_calls_across(bundle.main))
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

    used = (total_dspy_calls_across(bundle.main, bundle.sub)
            if bundle.sub else total_dspy_calls_across(bundle.main))
    final = grid.stats()
    log.info("=" * 70)
    log.info("FINAL: %s (used=%d calls, %.1fs, aborted=%s)",
             final, used, time.time() - t_start, aborted)
    log.info("E3 v3 baseline (hand-curated pool): max_fitness=0.857, 6 elites")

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
    archive_path = out_dir / f"scaffold_archive_evolved_{int(time.time())}.json"
    grid.save_json(archive_path)
    log.info("archive saved to %s", archive_path)
    log.info("DONE")


if __name__ == "__main__":
    main()
