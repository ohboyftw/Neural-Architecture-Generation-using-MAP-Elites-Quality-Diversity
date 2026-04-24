"""Experiment 8b — NB201 behavior discovery with prompt nudged toward composite
expressions.

E8 (`discover_behavior_space_nasbench.py`) showed the LM defaulted to
identity-mapping the 5 most obvious scalar fields (max off-diag |r|=0.71,
worse than the E1 Mythos run at 0.42). Hypothesis: the prompt didn't
demand composition. E8b appends explicit instructions and worked
examples to the source-description so the LM is forced to consider
ratios and combinations.

Re-uses everything else from E8 unchanged — same samples (seeded RNG),
same MAP-Elites parameters, same fitness — so a head-to-head with E8 is
clean.

Run:
    $env:QWEN_API_KEY = "sk-..."
    py experiments/discover_behavior_space_nasbench_v2.py
"""

from __future__ import annotations

import json
import logging
import random
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nagme import Grid, Searcher
from nagme.integrations.dspy_behavior_discovery import BehaviorSpaceDiscoverer
from nagme.integrations.lm_config import configure_for_rlm
from nagme.integrations.nasbench201 import (
    NB201Genome, NB201Mutator, cell_features,
    random_nb201_genome, synthetic_fitness,
)
from experiments.discover_behavior_space_nasbench import (  # type: ignore[import-not-found]
    _NB201_DESCRIPTION, _correlation_matrix, make_nb201_behavior_fn,
)


NUM_SAMPLES = 12
MAX_DIMS = 5
MAX_RLM_ITERATIONS = 6
NUM_SEEDS = 50
NUM_ITERATIONS = 2_000
RESOLUTION = 5


_PROMPT_NUDGE = """\

──────────────────────────────────────────────────────────────────
CRITICAL: composite expressions required.
──────────────────────────────────────────────────────────────────

A trivial proposal like {"expression": "param_cost", "operator": "normalize",
"params": {"lo": 0, "hi": 54}} is REJECTED. That just renames the input.

You MUST propose dimensions whose `expression` field combines TWO OR MORE
features. Examples of valid composite expressions:

  - "n_conv_3x3 / n_active_edges"          # capacity per active edge
  - "(n_conv_3x3 + n_conv_1x1) / 6"        # convolutional density
  - "n_skip / max(n_active_edges, 1)"      # residual fraction
  - "depth_proxy * n_conv_3x3"             # capacity-depth interaction
  - "n_pool / max(n_conv_3x3, 1)"          # pool-to-conv ratio
  - "(param_cost + 0.5*n_skip) / 60"       # weighted aggregate
  - "abs(n_conv_3x3 - n_pool) / 6"         # capacity-vs-pool divergence

The whole point is to find dimensions that single features CANNOT capture.
Cells with similar param_cost but different (n_conv_3x3 / n_active_edges)
behave very differently — that's the kind of axis we want.

Pairwise Pearson |r| across the 12 samples MUST be < 0.5. Reject any spec
set whose dimensions correlate above that threshold.

If you cannot find a non-trivial set of 4-5 composite expressions with
|r| < 0.5, return fewer dimensions rather than padding with single-field
normalizations.
"""


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    log = logging.getLogger("discover_behavior_space_nasbench_v2")

    rng = random.Random(0)  # SAME seed as E8 → same samples
    genomes = [random_nb201_genome(rng=rng) for _ in range(NUM_SAMPLES)]
    samples = [cell_features(g) for g in genomes]
    log.info("generated %d sample cells (same seed as E8)", len(samples))

    log.info("configuring Qwen via Alibaba Coding Plan…")
    bundle = configure_for_rlm()
    bundle.configure_dspy_default()

    discoverer = BehaviorSpaceDiscoverer(
        max_dims=MAX_DIMS, max_iterations=MAX_RLM_ITERATIONS, lm=bundle.sub,
    )
    log.info("invoking RLM with composite-expression nudge…")

    out_dir = REPO_ROOT / "experiments" / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dump = out_dir / f"raw_rlm_nb201_v2_{int(time.time())}.txt"

    nudged_description = _NB201_DESCRIPTION + _PROMPT_NUDGE
    t0 = time.time()
    specs = discoverer.discover(source_code=nudged_description,
                                sample_genomes=samples, raw_dump_path=raw_dump)
    log.info("RLM returned %d specs in %.1fs", len(specs), time.time() - t0)
    if not specs:
        log.error("no valid specs — see %s", raw_dump)
        sys.exit(2)

    log.info("=" * 60)
    log.info("PROPOSED BEHAVIOR DIMENSIONS (v2 — composite-nudged)")
    log.info("=" * 60)
    n_composite = 0
    for i, s in enumerate(specs, 1):
        is_composite = s.expression and any(
            tok in s.expression for tok in ("+", "-", "*", "/", "(", "abs", "min", "max")
        )
        n_composite += int(bool(is_composite))
        marker = "✓" if is_composite else " "
        log.info("  %s #%d  name=%-25s op=%-15s  expr=%s",
                 marker, i, s.name, s.operator, s.expression or s.field_path)
        log.info("       params=%s", s.params)
    log.info("composite expressions: %d / %d", n_composite, len(specs))

    behavior_fn = make_nb201_behavior_fn(specs)

    sample_behaviors = [behavior_fn(g) for g in genomes]
    corr = _correlation_matrix(sample_behaviors)
    log.info("\nPearson correlation matrix:")
    for row in corr:
        log.info("  " + "  ".join(f"{r:+.2f}" for r in row))
    off_diag = [abs(corr[i][j]) for i in range(len(corr))
                for j in range(len(corr)) if i != j]
    max_off = max(off_diag) if off_diag else 0.0
    log.info("max off-diagonal |r| = %.3f (E8 was 0.713; target < 0.5)", max_off)

    space_path = out_dir / f"nb201_behavior_space_v2_{int(time.time())}.json"
    space_path.write_text(json.dumps({
        "specs": [s.model_dump() for s in specs],
        "samples_used": samples,
        "correlation_matrix": corr,
        "max_off_diagonal_abs_r": max_off,
        "n_composite_expressions": n_composite,
        "prompt_variant": "v2_composite_nudge",
    }, indent=2))
    log.info("saved discovered space to %s", space_path)

    n_dims = len(specs)
    log.info("\n" + "=" * 60)
    log.info("MAP-ELITES IN v2 DISCOVERED SPACE (%d-D, res=%d)", n_dims, RESOLUTION)
    log.info("=" * 60)
    grid: Grid[NB201Genome] = Grid(
        behavior_dims=n_dims, resolution=RESOLUTION,
        behavior_bounds=[(0.0, 1.0)] * n_dims, genome_cls=NB201Genome,
    )
    searcher = Searcher(
        grid=grid, mutator=NB201Mutator(),
        behavior_fn=behavior_fn, fitness_fn=synthetic_fitness,
        random_genome_fn=random_nb201_genome,
    )
    seeds = [random_nb201_genome() for _ in range(NUM_SEEDS)]
    log.info("seed result: %s", searcher.initialize(seeds))
    for i in range(NUM_ITERATIONS):
        searcher.step()
        if i % 400 == 0:
            log.info("iter %d: %s", i, grid.stats())
    final = grid.stats()
    log.info("FINAL: %s", final)
    log.info("E7 baseline (hand-curated 4-D): coverage=0.0848, max=78.7, qd_score=3333")
    log.info("E8  (RLM v1 5-D):              coverage=0.0189, max=78.58, qd_score=3779")

    archive_path = out_dir / f"nb201_archive_discovered_v2_{int(time.time())}.json"
    grid.save_json(archive_path)
    log.info("archive saved to %s", archive_path)
    log.info("DONE")


if __name__ == "__main__":
    main()
