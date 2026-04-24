"""Toy 3-paradigm router — hello-world for `nagme.router.SparseArchiveGrid`.

Run: `py examples/router_hello_bridllm.py`

Models bridLLM's cascade-router archive at miniature scale:
  * 3 candidate paradigms (direct / cot / bestofn)
  * 4 behavior cells (reasoning + coding × two latency buckets)
  * Simulated judge scores, latency, cost per (paradigm, cell)

Each rollout is recorded via `archive.add(behavior, config, fitness)`; the
archive keeps the Pareto-best config per cell. Prints cell count, rollout
count, and top-3 elites by judge score.
"""

from __future__ import annotations

import logging
import random
from pathlib import Path

from nagme.router import (
    BehaviorVector,
    FitnessTuple,
    RouterConfig,
    SparseArchiveGrid,
)

OUTPUT_DIR = Path(__file__).parent / "output" / "router_hello_bridllm"


PARADIGMS: list[RouterConfig] = [
    RouterConfig(paradigm="direct", model="qwen3-mini", num_predict=256, bestofn_n=1),
    RouterConfig(paradigm="cot", model="qwen3-plus", num_predict=1024, bestofn_n=1),
    RouterConfig(paradigm="bestofn", model="qwen3-plus", num_predict=1024, bestofn_n=5),
]


CELLS: list[BehaviorVector] = [
    BehaviorVector(latency_bucket="1-5s", cost_bucket="<0.001",
                   task_type="reasoning", context_size="1-8k", tool_usage="none"),
    BehaviorVector(latency_bucket="5-20s", cost_bucket="0.001-0.01",
                   task_type="reasoning", context_size="1-8k", tool_usage="none"),
    BehaviorVector(latency_bucket="1-5s", cost_bucket="<0.001",
                   task_type="code_fast", context_size="1-8k", tool_usage="code_exec"),
    BehaviorVector(latency_bucket="5-20s", cost_bucket="0.001-0.01",
                   task_type="code_deep", context_size="8-32k", tool_usage="code_exec"),
]


def _simulate(config: RouterConfig, cell: BehaviorVector, rng: random.Random) -> FitnessTuple:
    """Fake a rollout outcome keyed on paradigm + task type."""
    base_score = {"direct": 2.5, "cot": 3.5, "bestofn": 4.2}[config.paradigm]
    if cell.task_type.startswith("code") and config.paradigm == "direct":
        base_score -= 0.5
    if cell.task_type == "reasoning" and config.paradigm == "bestofn":
        base_score += 0.3
    latency_ms = {"direct": 800, "cot": 4200, "bestofn": 15000}[config.paradigm]
    cost_usd = {"direct": 0.0005, "cot": 0.004, "bestofn": 0.012}[config.paradigm]
    return FitnessTuple(
        judge_score=base_score + rng.gauss(0.0, 0.15),
        p50_latency_ms=latency_ms + rng.gauss(0.0, 100.0),
        cost_usd=max(0.0, cost_usd + rng.gauss(0.0, 0.0005)),
    )


def main(rollouts_per_cell: int = 5) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("router_hello_bridllm")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)

    with SparseArchiveGrid(path=OUTPUT_DIR / "archive.sqlite") as archive:
        for cell in CELLS:
            for config in PARADIGMS:
                for _ in range(rollouts_per_cell):
                    archive.add(cell, config, _simulate(config, cell, rng))

        log.info("rollouts=%d cells=%d coverage=%s",
                 archive.rollout_count(), archive.cell_count(), archive.coverage())

        log.info("top 3 elites by judge_score (Pareto-dominant configs per cell):")
        for i, elite in enumerate(archive.top_k(3, by="judge_score"), 1):
            log.info("  #%d  %s  score=%.3f  p50=%.0fms  cost=$%.4f",
                     i, elite.config.paradigm, elite.fitness.judge_score,
                     elite.fitness.p50_latency_ms, elite.fitness.cost_usd)

        qd_score = sum(e.fitness.judge_score for e in archive.iter_elites())
        log.info("QD stats: coverage=%s qd_score=%.3f num_elites=%d",
                 archive.coverage(), qd_score, archive.cell_count())


if __name__ == "__main__":
    main()
