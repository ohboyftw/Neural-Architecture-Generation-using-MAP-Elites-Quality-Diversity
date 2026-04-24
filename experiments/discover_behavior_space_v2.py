"""Experiment 1b — OpenMythos behavior discovery with composite-expression nudge.

Mirrors E1 (`discover_behavior_space.py`) verbatim, but appends the same
"composite expressions required" prompt nudge that turned E8 (NB201) from
a failing |r|=0.713 result into E8b's |r|=0.496 + 33% QD-score over
hand-curated.

Cross-family test of the prompt-engineering finding: does the nudge help
on Mythos (where E1 already landed at |r|=0.42 with 1/5 composites)?

Outputs:
  experiments/output/behavior_space_v2_<ts>.json — discovered specs
  Comparison vs E1 logged inline.

Run:
    $env:QWEN_API_KEY = "sk-..."
    py experiments/discover_behavior_space_v2.py
"""

from __future__ import annotations

import json
import logging
import math
import random
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nagme.integrations.dspy_behavior_discovery import (
    BehaviorSpaceDiscoverer, make_behavior_fn_from_specs,
)
from nagme.integrations.lm_config import configure_for_rlm
from nagme.integrations.openmythos import (
    LockedDims, MythosGenome, random_mythos_genome,
)


NUM_SAMPLES = 12
MAX_DIMS = 6
MAX_RLM_ITERATIONS = 8


# Same nudge as E8b but with Mythos-specific worked examples. The fields
# referenced (n_experts, n_experts_per_tok, etc.) come from MythosGenome's
# searchable subset; locked dims are not in the proposal scope.
_PROMPT_NUDGE = """\

──────────────────────────────────────────────────────────────────
CRITICAL: composite expressions required.
──────────────────────────────────────────────────────────────────

A trivial proposal like {"expression": "lora_rank", "operator": "normalize",
"params": {"lo": 4, "hi": 32}} is REJECTED. That just renames the input.

You MUST propose dimensions whose `expression` field combines TWO OR MORE
fields. Examples of valid composite expressions for this Mythos genome:

  - "n_experts_per_tok / n_experts"             # routing sparsity (already a known good one)
  - "(prelude_layers + coda_layers) / 16"       # non-recurrent depth fraction
  - "max_loop_iters * expert_dim / 4096"        # recurrent compute proxy
  - "lora_rank / max(expert_dim, 1)"            # adaptation-rank-to-width ratio
  - "n_shared_experts / max(n_experts, 1)"      # shared-expert proportion
  - "(n_experts_per_tok * expert_dim) / max(prelude_layers + coda_layers, 1)"
                                                # FLOPs-per-step proxy

For categorical fields like attn_type, "binary_eq" with a target is fine —
but include AT MOST ONE such dim. Everything else must compose.

Pairwise Pearson |r| across the 12 samples MUST be < 0.5. Reject any spec
set whose dimensions correlate above that threshold.

If you cannot find a non-trivial set of 4-6 composite expressions with
|r| < 0.5, return fewer dimensions rather than padding with single-field
normalizations.
"""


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
    log = logging.getLogger("discover_behavior_space_v2")

    src_path = REPO_ROOT / "experiments_open_mythos_main.py.txt"
    if not src_path.exists():
        log.error("source cache missing: %s", src_path)
        sys.exit(1)
    source_code = src_path.read_text(encoding="utf-8")
    log.info("loaded OpenMythos source: %d chars", len(source_code))

    rng = random.Random(0)  # SAME seed as E1
    locked = LockedDims(vocab_size=1024, dim=64, n_heads=4, n_kv_heads=2,
                        max_seq_len=128)
    sample_genomes = [random_mythos_genome(rng=rng, locked=locked)
                      for _ in range(NUM_SAMPLES)]
    samples = [g.to_dict() for g in sample_genomes]
    log.info("generated %d sample genomes (same seed as E1)", len(samples))

    log.info("configuring Qwen via Alibaba Coding Plan…")
    bundle = configure_for_rlm()
    bundle.configure_dspy_default()

    discoverer = BehaviorSpaceDiscoverer(
        max_dims=MAX_DIMS, max_iterations=MAX_RLM_ITERATIONS, lm=bundle.sub,
    )
    log.info("invoking RLM with composite nudge (1-3 minutes)…")

    out_dir = REPO_ROOT / "experiments" / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dump = out_dir / f"raw_rlm_v2_{int(time.time())}.txt"

    nudged_source = source_code + _PROMPT_NUDGE
    t0 = time.time()
    specs = discoverer.discover(source_code=nudged_source,
                                sample_genomes=samples, raw_dump_path=raw_dump)
    elapsed = time.time() - t0
    log.info("RLM returned %d specs in %.1fs", len(specs), elapsed)
    if not specs:
        log.error("no valid specs — see %s", raw_dump)
        sys.exit(2)

    log.info("=" * 60)
    log.info("PROPOSED BEHAVIOR DIMENSIONS (v2 — composite-nudged)")
    log.info("=" * 60)
    n_composite = 0
    for i, s in enumerate(specs, 1):
        expr = s.expression or s.field_path or ""
        is_composite = any(tok in expr for tok in
                           ("+", "-", "*", "/", "(", "abs", "min", "max"))
        n_composite += int(bool(is_composite))
        marker = "✓" if is_composite else " "
        log.info("  %s #%d  name=%-25s op=%-12s  expr=%s",
                 marker, i, s.name, s.operator, expr)
        log.info("       params=%s", s.params)
    log.info("composite expressions: %d / %d (E1 was 1/5)", n_composite, len(specs))

    behavior_fn = make_behavior_fn_from_specs(specs)
    sample_behaviors = [behavior_fn(g) for g in sample_genomes]
    for i, b in enumerate(sample_behaviors[:5], 1):
        log.info("  sample %d: %s",
                 i, "(" + ", ".join(f"{x:.3f}" for x in b) + ")")
    corr = _correlation_matrix(sample_behaviors)
    log.info("\nPearson correlation matrix:")
    for row in corr:
        log.info("  " + "  ".join(f"{r:+.2f}" for r in row))
    off_diag = [abs(corr[i][j]) for i in range(len(corr))
                for j in range(len(corr)) if i != j]
    max_off = max(off_diag) if off_diag else 0.0
    log.info("max off-diagonal |r| = %.3f (E1 was 0.42; target < 0.5)", max_off)

    space_path = out_dir / f"behavior_space_v2_{int(time.time())}.json"
    space_path.write_text(json.dumps({
        "specs": [s.model_dump() for s in specs],
        "samples_used": samples,
        "correlation_matrix": corr,
        "max_off_diagonal_abs_r": max_off,
        "n_composite_expressions": n_composite,
        "n_dimensions": len(specs),
        "elapsed_seconds": elapsed,
        "main_model": str(bundle.main),
        "sub_model": str(bundle.sub),
        "prompt_variant": "v2_composite_nudge",
    }, indent=2))
    log.info("saved discovered space to %s", space_path)
    log.info("DONE")


if __name__ == "__main__":
    main()
