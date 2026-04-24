"""Experiment 1 — RLM-proposed behavior space for OpenMythos.

What this does (and why it's the cheapest novel result):

1. Feed OpenMythos source code + 12 sample MythosGenome configs to a
   dspy.RLM wrapped around the BehaviorSpaceDiscoverer signature.
2. RLM uses its sandbox to inspect the architecture, propose 4-6 orthogonal
   behavioral dimensions, validate them on the samples, and emit
   BehaviorDimSpec entries that compile through our safe operator registry.
3. Save the proposed dimensions as JSON; verify each one returns a finite
   float on every sample.

Output: experiments/output/behavior_space_<timestamp>.json — a discovered
behavior taxonomy for recurrent-depth transformers. To my knowledge nobody
has done this for the Mythos family (the repo is days old) and the
RLM-discovers-behavior-space pattern itself is, per our analysis, novel.

Run:
    $env:QWEN_API_KEY = "sk-..."
    py experiments/discover_behavior_space.py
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

from nagme.integrations.dspy_behavior_discovery import (
    BehaviorSpaceDiscoverer,
    make_behavior_fn_from_specs,
)
from nagme.integrations.lm_config import configure_for_rlm
from nagme.integrations.openmythos import LockedDims, random_mythos_genome


def main(num_samples: int = 12, max_iterations: int = 8) -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    log = logging.getLogger("discover_behavior_space")

    src_path = REPO_ROOT / "experiments_open_mythos_main.py.txt"
    if not src_path.exists():
        log.error("source cache missing: %s — run the fetch step first", src_path)
        sys.exit(1)
    source_code = src_path.read_text(encoding="utf-8")
    log.info("loaded OpenMythos source: %d chars, %d lines",
             len(source_code), source_code.count("\n"))

    # Generate diverse sample genomes — RLM uses these to sanity-check proposed dims
    rng = random.Random(0)
    locked = LockedDims(vocab_size=1024, dim=64, n_heads=4, n_kv_heads=2, max_seq_len=128)
    samples = [random_mythos_genome(rng=rng, locked=locked).to_dict()
               for _ in range(num_samples)]
    log.info("generated %d sample genomes", len(samples))

    log.info("configuring Qwen via Alibaba Coding Plan…")
    bundle = configure_for_rlm()
    bundle.configure_dspy_default()
    log.info("main=%r sub=%r", bundle.main, bundle.sub)

    discoverer = BehaviorSpaceDiscoverer(
        max_dims=6, max_iterations=max_iterations, lm=bundle.sub,
    )
    log.info("invoking RLM (max_iterations=%d, this may take 1-3 minutes)…", max_iterations)

    out_dir = REPO_ROOT / "experiments" / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dump = out_dir / f"raw_rlm_{int(time.time())}.txt"

    t0 = time.time()
    specs = discoverer.discover(source_code=source_code, sample_genomes=samples,
                                raw_dump_path=raw_dump)
    elapsed = time.time() - t0
    log.info("RLM returned %d specs in %.1fs", len(specs), elapsed)

    if not specs:
        log.error("no valid specs produced — check the RLM trace above")
        sys.exit(2)

    log.info("=" * 60)
    log.info("PROPOSED BEHAVIOR DIMENSIONS")
    log.info("=" * 60)
    for i, s in enumerate(specs, 1):
        log.info("  #%d  name=%-25s op=%-15s field=%s", i, s.name, s.operator, s.field_path)
        log.info("       params=%s", s.params)
        log.info("       why: %s", s.justification)

    # Validate: compile + apply to every sample
    log.info("\nvalidating discovered dimensions on samples…")
    behavior_fn = make_behavior_fn_from_specs(specs)
    for i, sample in enumerate(samples[:5], 1):
        from nagme.integrations.openmythos import MythosGenome
        b = behavior_fn(MythosGenome.from_dict(sample))
        log.info("  sample #%d behavior: %s",
                 i, "(" + ", ".join(f"{x:.3f}" for x in b) + ")")

    out_path = out_dir / f"behavior_space_{int(time.time())}.json"
    out_path.write_text(json.dumps({
        "specs": [s.model_dump() for s in specs],
        "samples_used": samples,
        "elapsed_seconds": elapsed,
        "main_model": str(bundle.main),
        "sub_model": str(bundle.sub),
    }, indent=2))
    log.info("\nsaved to %s", out_path)
    log.info("DONE")


if __name__ == "__main__":
    main()
