"""Experiment 8 — RLM-discovered behavior space for NAS-Bench-201.

Mirrors E1 (OpenMythos behavior discovery) on the NB201 cell space. The
genome dict is just `{"edges": (...)}`, so we feed the RLM the *derived*
cell features (n_conv_3x3, n_skip, depth_proxy, etc.) as the sample
scope and ask it to propose 4-6 orthogonal dimensions. The discovered
specs are evaluated against `cell_features(genome)` — a thin wrapper
around the existing safe-eval pipeline.

Outputs:
  experiments/output/nb201_behavior_space_<ts>.json — discovered specs
  experiments/output/nb201_archive_discovered_<ts>.json — MAP-Elites
    archive in the discovered space (compare against E7 hand-curated
    archive at nb201_archive_1776654519.json)

Run:
    $env:QWEN_API_KEY = "sk-..."
    py experiments/discover_behavior_space_nasbench.py
"""

from __future__ import annotations

import json
import logging
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nagme import Grid, Searcher
from nagme.integrations.dspy_behavior_discovery import (
    BehaviorDimSpec,
    BehaviorSpaceDiscoverer,
    OPERATOR_REGISTRY,
    _safe_eval,
)
from nagme.integrations.lm_config import configure_for_rlm
from nagme.integrations.nasbench201 import (
    NB201Genome,
    NB201Mutator,
    cell_features,
    random_nb201_genome,
    synthetic_fitness,
)


NUM_SAMPLES = 12
MAX_DIMS = 5
MAX_RLM_ITERATIONS = 6
NUM_SEEDS = 50
NUM_ITERATIONS = 2_000
RESOLUTION = 5


# Hand-written description of the NB201 search space — fed to the RLM in lieu
# of source code. Keep it factual; the LM will see this as ground truth.
_NB201_DESCRIPTION = """\
NAS-Bench-201 search space (Dong & Yang, 2020).

Each architecture is a single 4-node DAG cell that the network repeats. There
are exactly 6 directed edges (i->j with i<j):
  edge 0: 0->1
  edge 1: 0->2
  edge 2: 1->2
  edge 3: 0->3
  edge 4: 1->3
  edge 5: 2->3

Each edge selects one of 5 ops:
  - "none"          : zeroize (effectively removes the edge)
  - "skip_connect"  : identity / residual link
  - "nor_conv_1x1"  : 1x1 convolution + BN + ReLU
  - "nor_conv_3x3"  : 3x3 convolution + BN + ReLU (the heavy capacity op)
  - "avg_pool_3x3"  : average pool, stride 1

Node 0 is the cell input, node 3 is the cell output. A cell with
no path 0->3 through non-`none` edges is degenerate (zero forward signal).

The genome dict you receive in samples is NOT the raw {"edges": ...} tuple;
it is the derived per-cell feature dict with these scalar fields:
  n_none, n_skip, n_conv_1x1, n_conv_3x3, n_pool : counts in {0..6}
  param_cost                                      : weighted by op (3x3=9, 1x1=1, others=0); range 0..54
  n_active_edges                                  : 6 - n_none
  depth_proxy                                     : longest active path 0->3, in {0, 1, 2, 3}

Propose 4-5 ORTHOGONAL behavior dimensions over these scalars. Good
dimensions cover capacity, connectivity, sparsity, and topological
structure independently; pairwise Pearson |r| across the samples should
be < 0.5.
"""


def make_nb201_behavior_fn(
    specs: list[BehaviorDimSpec],
) -> Callable[[NB201Genome], tuple[float, ...]]:
    """Compile discovered specs into a behavior_fn over cell_features scope."""
    for s in specs:
        if s.operator not in OPERATOR_REGISTRY:
            raise ValueError(f"unknown operator {s.operator!r}")

    def fn(genome: NB201Genome) -> tuple[float, ...]:
        scope = cell_features(genome)
        out: list[float] = []
        for s in specs:
            try:
                if s.expression:
                    value = _safe_eval(s.expression, scope)
                elif s.field_path:
                    value = scope[s.field_path]
                else:
                    out.append(0.0)
                    continue
                op = OPERATOR_REGISTRY[s.operator]
                out.append(float(op(value, **s.params)))
            except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
                logging.getLogger(__name__).warning(
                    "spec %r failed (%s); using 0.0", s.name, exc)
                out.append(0.0)
        return tuple(out)

    return fn


def _pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx, my = sum(xs) / n, sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    vx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    vy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if vx == 0 or vy == 0:
        return 0.0
    return cov / (vx * vy)


def _correlation_matrix(behaviors: list[tuple[float, ...]]) -> list[list[float]]:
    if not behaviors:
        return []
    d = len(behaviors[0])
    cols = [[b[i] for b in behaviors] for i in range(d)]
    return [[_pearson(cols[i], cols[j]) for j in range(d)] for i in range(d)]


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    log = logging.getLogger("discover_behavior_space_nasbench")

    rng = random.Random(0)
    genomes = [random_nb201_genome(rng=rng) for _ in range(NUM_SAMPLES)]
    samples = [cell_features(g) for g in genomes]
    log.info("generated %d sample cells", len(samples))

    log.info("configuring Qwen via Alibaba Coding Plan…")
    bundle = configure_for_rlm()
    bundle.configure_dspy_default()

    discoverer = BehaviorSpaceDiscoverer(
        max_dims=MAX_DIMS, max_iterations=MAX_RLM_ITERATIONS, lm=bundle.sub,
    )
    log.info("invoking RLM (max_iterations=%d, this may take 1-3 minutes)…",
             MAX_RLM_ITERATIONS)

    out_dir = REPO_ROOT / "experiments" / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dump = out_dir / f"raw_rlm_nb201_{int(time.time())}.txt"

    t0 = time.time()
    specs = discoverer.discover(source_code=_NB201_DESCRIPTION,
                                sample_genomes=samples, raw_dump_path=raw_dump)
    log.info("RLM returned %d specs in %.1fs", len(specs), time.time() - t0)
    if not specs:
        log.error("no valid specs — see %s", raw_dump)
        sys.exit(2)

    log.info("=" * 60)
    log.info("PROPOSED BEHAVIOR DIMENSIONS")
    log.info("=" * 60)
    for i, s in enumerate(specs, 1):
        log.info("  #%d  name=%-20s op=%-15s  expr/field=%s",
                 i, s.name, s.operator, s.expression or s.field_path)
        log.info("       params=%s  why=%s", s.params, s.justification)

    behavior_fn = make_nb201_behavior_fn(specs)

    log.info("\nvalidating + computing pairwise correlation across %d samples…",
             len(genomes))
    sample_behaviors = [behavior_fn(g) for g in genomes]
    for i, b in enumerate(sample_behaviors[:5], 1):
        log.info("  sample %d: %s", i, "(" + ", ".join(f"{x:.3f}" for x in b) + ")")
    corr = _correlation_matrix(sample_behaviors)
    log.info("\nPearson correlation matrix:")
    for row in corr:
        log.info("  " + "  ".join(f"{r:+.2f}" for r in row))
    off_diag = [abs(corr[i][j]) for i in range(len(corr)) for j in range(len(corr)) if i != j]
    max_off = max(off_diag) if off_diag else 0.0
    log.info("max off-diagonal |r| = %.3f (target < 0.5)", max_off)

    space_path = out_dir / f"nb201_behavior_space_{int(time.time())}.json"
    space_path.write_text(json.dumps({
        "specs": [s.model_dump() for s in specs],
        "samples_used": samples,
        "correlation_matrix": corr,
        "max_off_diagonal_abs_r": max_off,
        "main_model": str(bundle.main),
        "sub_model": str(bundle.sub),
    }, indent=2))
    log.info("saved discovered space to %s", space_path)

    # ── MAP-Elites in the discovered space (synthetic fitness, free) ─────────
    n_dims = len(specs)
    log.info("\n" + "=" * 60)
    log.info("MAP-ELITES IN DISCOVERED SPACE (%d-D, res=%d)", n_dims, RESOLUTION)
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

    t1 = time.time()
    seeds = [random_nb201_genome() for _ in range(NUM_SEEDS)]
    log.info("seed result: %s", searcher.initialize(seeds))
    for i in range(NUM_ITERATIONS):
        searcher.step()
        if i % 400 == 0:
            log.info("iter %d: %s", i, grid.stats())
    final = grid.stats()
    log.info("FINAL: %s (%.1fs)", final, time.time() - t1)
    log.info("E7 baseline (hand-curated 4-D): coverage=0.0848, max=78.7, qd_score=3333")

    log.info("\nTOP 5 elites in discovered space:")
    for rank, elite in enumerate(grid.top_k(5), 1):
        log.info("  #%d  score=%6.2f  arch=%s  behavior=%s",
                 rank, elite.fitness, elite.genome.to_arch_str(),
                 "(" + ", ".join(f"{x:.2f}" for x in elite.behavior) + ")")

    archive_path = out_dir / f"nb201_archive_discovered_{int(time.time())}.json"
    grid.save_json(archive_path)
    log.info("archive saved to %s", archive_path)
    log.info("DONE")


if __name__ == "__main__":
    main()
