"""Experiment 5 — Evolve the SCAFFOLD_PROMPT_TEMPLATES pool with dspy.GEPA.

Runs GEPA once per seed in SCAFFOLD_PROMPT_TEMPLATES against the demo
benchmark. Each run is bounded by max_metric_calls_per_run so total cost
stays well inside the Coding Plan budget.

Output:
  experiments/output/template_pool_<timestamp>.json — TemplatePool with one
  evolved prompt per seed, plus per-template fitness.

Subsequent scaffold MAP-Elites runs can load this pool in place of the
hand-curated SCAFFOLD_PROMPT_TEMPLATES (just override the constant or pass
the loaded list to make_scaffold).

Run:
    $env:QWEN_API_KEY = "sk-..."
    py experiments/run_gepa_evolve.py
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nagme.integrations.dspy_gepa_templates import evolve_template_pool
from nagme.integrations.lm_config import LMBundle, configure_qwen, MODEL_QWEN_3_CODER_PLUS
from nagme.integrations.scaffold_search import (
    SCAFFOLD_PROMPT_TEMPLATES,
    make_demo_benchmark,
)


# Caps tuned for the 7-problem demo benchmark and the Coding Plan rate ceiling.
MAX_METRIC_CALLS_PER_RUN = 12     # GEPA budget per seed (~12 example-evals)
MAX_SEEDS = 6                     # all 6 hand-curated templates


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    log = logging.getLogger("run_gepa_evolve")

    # Use coder-plus for both student + reflection. Disable adapter (it
    # interferes with our solution=X grader; see E3 v3 results).
    bundle = configure_qwen(
        main_model=MODEL_QWEN_3_CODER_PLUS, sub_model=None,
        max_tokens=512, temperature=0.7,
    )
    bundle = LMBundle(main=bundle.main, sub=None, use_qwen_adapter=False)
    bundle.configure_dspy_default()

    benchmark = make_demo_benchmark()
    log.info("evolving %d templates against %s (%d problems), %d metric calls each",
             MAX_SEEDS, benchmark.name, len(benchmark.problems), MAX_METRIC_CALLS_PER_RUN)

    t0 = time.time()
    pool = evolve_template_pool(
        benchmark=benchmark,
        seed_templates=SCAFFOLD_PROMPT_TEMPLATES[:MAX_SEEDS],
        max_metric_calls_per_run=MAX_METRIC_CALLS_PER_RUN,
        lm=bundle.main,
        reflection_lm=bundle.main,
    )
    elapsed = time.time() - t0
    log.info("GEPA finished in %.1fs", elapsed)

    log.info("=" * 70)
    log.info("EVOLVED TEMPLATE POOL")
    log.info("=" * 70)
    for i, e in enumerate(pool.entries):
        log.info("  #%d  fitness=%.3f  seed=%d  calls_used=%d",
                 i, e.fitness, e.seed_template_id, e.metric_calls_used)
        log.info("       seed: %s", e.seed_template[:120].replace("\n", " "))
        log.info("       evolved: %s", e.template[:300].replace("\n", " "))

    # Compare to hand-curated baseline: which seeds GEPA improved
    log.info("\nDelta vs seed (positive = GEPA improved):")
    for e in pool.entries:
        # Note: we don't have seed-prompt fitness baseline pre-evolution; this
        # is just the post-evolution fitness. The improvement signal comes from
        # comparing pool.entries[i].fitness against the static-template MAP-Elites
        # archive in scaffold_archive_*.json (E3 v3 = max 0.857).
        log.info("  seed %d: post-evolution fitness=%.3f", e.seed_template_id, e.fitness)

    out_dir = REPO_ROOT / "experiments" / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    pool_path = out_dir / f"template_pool_{int(time.time())}.json"
    pool.save_json(pool_path)
    log.info("\nsaved template pool to %s", pool_path)
    log.info("DONE")


if __name__ == "__main__":
    main()
