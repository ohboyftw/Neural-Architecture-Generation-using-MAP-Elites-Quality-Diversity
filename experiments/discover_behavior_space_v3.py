"""Experiment 1c — OpenMythos behavior discovery with STRICT composite-only nudge.

E1b's nudge ("composite expressions required") still allowed bare-field
normalize + one binary_eq, and the LM exploited both allowances:
  E1   (naive):    1/5 composite, |r|=0.42
  E1b  (v2 nudge): 2/5 composite, |r|=0.495
This v3 nudge bans single-field normalize entirely. The only escape
hatch is binary_eq for categorical fields (still capped at 1).

Same RNG seed as E1/E1b → same 12 sample genomes, clean comparison.

Run:
    $env:QWEN_API_KEY = "sk-..."
    py experiments/discover_behavior_space_v3.py
"""

from __future__ import annotations

import json
import logging
import random
import re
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
from nagme.integrations.openmythos import LockedDims, random_mythos_genome
from experiments.discover_behavior_space_v2 import (  # type: ignore[import-not-found]
    _correlation_matrix,
)


NUM_SAMPLES = 12
MAX_DIMS = 6
MAX_RLM_ITERATIONS = 8


# Stricter than v2: no single-field normalize at all. Categorical escape
# hatch (binary_eq) still allowed but capped.
_PROMPT_NUDGE = """\

──────────────────────────────────────────────────────────────────
HARD CONSTRAINT: zero single-field normalize.
──────────────────────────────────────────────────────────────────

REJECT any spec whose `expression` is a bare field name and whose
operator is `normalize` or `log_normalize`. Examples of REJECTED specs:

  ✗ {"expression": "lora_rank",      "operator": "normalize", ...}
  ✗ {"expression": "max_loop_iters", "operator": "normalize", ...}
  ✗ {"expression": "prelude_layers", "operator": "normalize", ...}

These are renames, not behavior axes. They contribute zero new structure.

EVERY normalize / log_normalize spec MUST have an `expression` that
contains at least one arithmetic operator (+, -, *, /) combining two or
more genome fields. Examples of ACCEPTED specs:

  ✓ {"expression": "n_experts_per_tok / n_experts", "operator": "normalize",
     "params": {"lo": 0.01, "hi": 1}}
  ✓ {"expression": "(prelude_layers + coda_layers) / 16",
     "operator": "normalize", "params": {"lo": 0.25, "hi": 1}}
  ✓ {"expression": "max_loop_iters * expert_dim / 4096",
     "operator": "normalize", "params": {"lo": 0.1, "hi": 8}}
  ✓ {"expression": "lora_rank / max(expert_dim, 1)",
     "operator": "normalize", "params": {"lo": 0, "hi": 0.25}}
  ✓ {"expression": "(n_shared_experts + n_experts_per_tok) / n_experts",
     "operator": "normalize", "params": {"lo": 0, "hi": 1}}

Categorical fields (attn_type only) may use `binary_eq` with `target`,
but include AT MOST ONE such dim across the whole spec set.

Pairwise Pearson |r| across the 12 samples MUST be < 0.5. If composing
4-6 such dims under that constraint is infeasible, return fewer
dimensions (3 strong composites > 5 weak ones).

Return JSON list of specs as before; nothing else.
"""


def _is_real_composite(expr: str | None) -> bool:
    """Detect arithmetic operators between fields. Substring `max_*`
    field names won't fool this check — we look for binary operators
    surrounded by token characters or whitespace, or for parenthesized
    sub-expressions."""
    if not expr:
        return False
    # Strip recognizable single-field forms first
    if re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", expr.strip()):
        return False
    return bool(re.search(r"[\+\-\*/]", expr))


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    log = logging.getLogger("discover_behavior_space_v3")

    src_path = REPO_ROOT / "experiments_open_mythos_main.py.txt"
    source_code = src_path.read_text(encoding="utf-8")

    rng = random.Random(0)  # SAME seed as E1 / E1b
    locked = LockedDims(vocab_size=1024, dim=64, n_heads=4, n_kv_heads=2,
                        max_seq_len=128)
    sample_genomes = [random_mythos_genome(rng=rng, locked=locked)
                      for _ in range(NUM_SAMPLES)]
    samples = [g.to_dict() for g in sample_genomes]
    log.info("generated %d sample genomes (same seed as E1/E1b)", len(samples))

    bundle = configure_for_rlm()
    bundle.configure_dspy_default()
    log.info("invoking RLM with STRICT composite-only nudge…")

    out_dir = REPO_ROOT / "experiments" / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dump = out_dir / f"raw_rlm_v3_{int(time.time())}.txt"

    discoverer = BehaviorSpaceDiscoverer(
        max_dims=MAX_DIMS, max_iterations=MAX_RLM_ITERATIONS, lm=bundle.sub,
    )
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
    log.info("PROPOSED BEHAVIOR DIMENSIONS (v3 — STRICT composite-only)")
    log.info("=" * 60)
    n_real_composite = 0
    n_binary_eq = 0
    for i, s in enumerate(specs, 1):
        expr = s.expression or s.field_path or ""
        composite = _is_real_composite(expr) if s.operator != "binary_eq" else False
        n_real_composite += int(composite)
        n_binary_eq += int(s.operator == "binary_eq")
        marker = ("✓" if composite else
                  "C" if s.operator == "binary_eq" else "✗")
        log.info("  %s #%d  name=%-25s op=%-12s  expr=%s",
                 marker, i, s.name, s.operator, expr)
        log.info("       params=%s", s.params)
    log.info("composite expressions: %d / %d  (E1: 1/5, E1b: 2/5)",
             n_real_composite, len(specs))
    log.info("binary_eq escapes: %d / %d  (cap = 1)", n_binary_eq, len(specs))

    behavior_fn = make_behavior_fn_from_specs(specs)
    sample_behaviors = [behavior_fn(g) for g in sample_genomes]
    corr = _correlation_matrix(sample_behaviors)
    log.info("\nPearson correlation matrix:")
    for row in corr:
        log.info("  " + "  ".join(f"{r:+.2f}" for r in row))
    off_diag = [abs(corr[i][j]) for i in range(len(corr))
                for j in range(len(corr)) if i != j]
    max_off = max(off_diag) if off_diag else 0.0
    log.info("max off-diagonal |r| = %.3f  (E1: 0.42, E1b: 0.495)", max_off)

    space_path = out_dir / f"behavior_space_v3_{int(time.time())}.json"
    space_path.write_text(json.dumps({
        "specs": [s.model_dump() for s in specs],
        "samples_used": samples,
        "correlation_matrix": corr,
        "max_off_diagonal_abs_r": max_off,
        "n_real_composite_expressions": n_real_composite,
        "n_binary_eq_escapes": n_binary_eq,
        "n_dimensions": len(specs),
        "elapsed_seconds": elapsed,
        "prompt_variant": "v3_strict_composite_only",
    }, indent=2))
    log.info("saved discovered space to %s", space_path)
    log.info("DONE")


if __name__ == "__main__":
    main()
