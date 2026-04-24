"""NAS-Bench-201 search-space integration for NAGME MAP-Elites.

NAS-Bench-201 fixes a 4-node DAG cell with 6 directed edges; each edge
selects one of 5 ops. 5**6 = 15,625 unique architectures, each with
cached training results on CIFAR-10 / CIFAR-100 / ImageNet-16-120.

This module ships two fitness modes:
  * `synthetic_fitness` — closed-form proxy derived from cell structure.
    Zero LLM cost, zero downloads. Used for methodology validation.
  * `cached_fitness` — wraps the official `nats_bench` API. Requires the
    user to have downloaded the ~2GB benchmark file and to install
    `nats_bench`. Lazy-imported so this module loads without it.

Boundary contracts (DESIGN.md style):
  * NB201Genome — frozen Pydantic, .arch_id / .to_dict / .from_dict
  * NB201Mutator.mutate returns a new genome with a different arch_id
  * nb201_behavior_default returns a 4-D finite tuple
  * Both fitness functions return FitnessResult (never raise)
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from nagme.core import FitnessResult

# ── Search space ─────────────────────────────────────────────────────────────

NB201Op = Literal["none", "skip_connect", "nor_conv_1x1", "nor_conv_3x3", "avg_pool_3x3"]
OP_NAMES: tuple[NB201Op, ...] = (
    "none",
    "skip_connect",
    "nor_conv_1x1",
    "nor_conv_3x3",
    "avg_pool_3x3",
)
N_EDGES = 6  # cells have 6 edges in NAS-Bench-201's fixed DAG

# Edge layout in NAS-Bench-201's standard cell-string format. Each tuple is
# (src, dst) with src < dst — the cell is a 4-node DAG with 0 as input and 3
# as output. Edges grouped by dst, sources increasing within each group:
#   dst=1: 0->1  (idx 0)
#   dst=2: 0->2, 1->2                 (idx 1, 2)
#   dst=3: 0->3, 1->3, 2->3           (idx 3, 4, 5)
_EDGE_PAIRS: tuple[tuple[int, int], ...] = ((0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3))

# Param/FLOP weights per op, for the synthetic fitness surrogate. Kept on the
# scale of "matches typical NB201 CIFAR-10 test-acc relative ordering."
_OP_PARAM_COST: dict[NB201Op, float] = {
    "none": 0.0,
    "skip_connect": 0.0,
    "nor_conv_1x1": 1.0,
    "nor_conv_3x3": 9.0,
    "avg_pool_3x3": 0.0,
}


class NB201Genome(BaseModel):
    """A single NAS-Bench-201 cell architecture."""

    model_config = ConfigDict(frozen=True)

    edges: tuple[NB201Op, NB201Op, NB201Op, NB201Op, NB201Op, NB201Op]

    @property
    def arch_id(self) -> str:
        content = json.dumps(self.model_dump(), sort_keys=True)
        return hashlib.sha1(content.encode()).hexdigest()[:12]

    def to_arch_str(self) -> str:
        """NAS-Bench-201's canonical cell-string format."""
        e0, e1, e2, e3, e4, e5 = self.edges
        return f"|{e0}~0|+|{e1}~0|{e2}~1|+|{e3}~0|{e4}~1|{e5}~2|"

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump()

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> NB201Genome:
        return cls.model_validate(d)


# ── Mutator ──────────────────────────────────────────────────────────────────


class NB201Mutator:
    """Single-edge op-flip mutation. Up to 5 retries for distinctness."""

    def __init__(self, rng: random.Random | None = None):
        self.rng = rng or random.Random()

    def mutate(self, genome: NB201Genome) -> NB201Genome:
        for _ in range(5):
            edge_idx = self.rng.randrange(N_EDGES)
            current = genome.edges[edge_idx]
            others = [op for op in OP_NAMES if op != current]
            new_op = self.rng.choice(others)
            new_edges = tuple(new_op if i == edge_idx else op for i, op in enumerate(genome.edges))
            candidate = NB201Genome(edges=new_edges)  # type: ignore[arg-type]
            if candidate.arch_id != genome.arch_id:
                return candidate
        return genome


def random_nb201_genome(rng: random.Random | None = None) -> NB201Genome:
    rng = rng or random.Random()
    edges = tuple(rng.choice(OP_NAMES) for _ in range(N_EDGES))
    return NB201Genome(edges=edges)  # type: ignore[arg-type]


# ── Cell-structure features (also expose to RLM behavior discovery) ──────────


def cell_features(genome: NB201Genome) -> dict[str, float]:
    """Pre-computed scalar features over the cell. The RLM behavior-discovery
    pipeline reads these names directly into its safe-eval scope."""
    edges = genome.edges
    n_none = sum(1 for e in edges if e == "none")
    n_skip = sum(1 for e in edges if e == "skip_connect")
    n_conv_1x1 = sum(1 for e in edges if e == "nor_conv_1x1")
    n_conv_3x3 = sum(1 for e in edges if e == "nor_conv_3x3")
    n_pool = sum(1 for e in edges if e == "avg_pool_3x3")
    param_cost = sum(_OP_PARAM_COST[e] for e in edges)
    return {
        "n_none": float(n_none),
        "n_skip": float(n_skip),
        "n_conv_1x1": float(n_conv_1x1),
        "n_conv_3x3": float(n_conv_3x3),
        "n_pool": float(n_pool),
        "param_cost": float(param_cost),
        "n_active_edges": float(N_EDGES - n_none),
        "depth_proxy": float(_longest_active_path(edges)),
    }


def _longest_active_path(edges: tuple[NB201Op, ...]) -> int:
    """Length of the longest path 0→3 through non-`none` edges. Capped at 3."""
    adj: dict[int, list[int]] = {0: [], 1: [], 2: [], 3: []}
    for (src, dst), op in zip(_EDGE_PAIRS, edges, strict=True):
        if op != "none":
            adj[dst].append(src)
    # Memoized DFS on a 4-node DAG; trivially terminates.
    cache: dict[int, int] = {0: 0}

    def depth(node: int) -> int:
        if node in cache:
            return cache[node]
        best = 0
        for prev in adj[node]:
            best = max(best, 1 + depth(prev))
        cache[node] = best
        return best

    return depth(3)


# ── Behavior descriptors ─────────────────────────────────────────────────────


def nb201_behavior_default(genome: NB201Genome) -> tuple[float, float, float, float]:
    """4-D hand-curated baseline behavior space.

    Dims (each normalized to [0, 1]):
      0 — param density: param_cost / 54 (max = 6 × 9)
      1 — skip ratio:    n_skip / 6
      2 — sparsity:      n_none / 6
      3 — depth proxy:   longest_active_path / 3
    """
    f = cell_features(genome)
    return (
        f["param_cost"] / 54.0,
        f["n_skip"] / float(N_EDGES),
        f["n_none"] / float(N_EDGES),
        f["depth_proxy"] / 3.0,
    )


# ── Synthetic fitness surrogate ──────────────────────────────────────────────


def synthetic_fitness(genome: NB201Genome) -> FitnessResult:
    """Closed-form proxy fitness — no training, no LLM call.

    Designed to roughly track NAS-Bench-201's CIFAR-10 test-acc ordering:
      * 3x3 convs add capacity (positive, with diminishing returns)
      * skip_connect aids gradient flow (small positive)
      * `none` edges fragment the graph (negative; dominates if depth=0)
      * 1x1 convs are mildly positive
      * pool ops are neutral

    Output range: roughly [50, 95]. Returns -inf if the cell is broken
    (no active path 0→3).
    """
    f = cell_features(genome)
    if f["depth_proxy"] == 0:  # disconnected — invalid arch
        return FitnessResult(score=float("-inf"), error="disconnected cell (no path 0->3)")

    base = 60.0
    capacity = 4.0 * math.sqrt(f["n_conv_3x3"]) + 1.5 * f["n_conv_1x1"]
    flow = 2.0 * f["n_skip"] + 1.5 * f["depth_proxy"]
    penalty = 6.0 * f["n_none"]
    # Deterministic small jitter so equivalent topologies don't collide perfectly.
    jitter = (int(genome.arch_id, 16) % 1000) / 1000.0 - 0.5
    score = base + capacity + flow - penalty + jitter
    return FitnessResult(
        score=score,
        metadata={
            "arch_id": genome.arch_id,
            "synthetic": True,
            "n_conv_3x3": f["n_conv_3x3"],
            "depth_proxy": f["depth_proxy"],
        },
    )


# ── Real-data adapter (cached lookup over nats_bench) ────────────────────────


def cached_fitness(
    api: Any,
    dataset: Literal["cifar10", "cifar100", "ImageNet16-120"] = "cifar10",
    metric: Literal["test-accuracy", "valid-accuracy"] = "test-accuracy",
    epoch: int = 200,
) -> Callable[[NB201Genome], FitnessResult]:
    """Build a fitness fn backed by the NAS-Bench-201 / NATS-Bench cache.

    The `api` argument is the object returned by `load_nats_bench()` (or any
    duck-typed equivalent that exposes `query_index_by_arch(arch_str)` and
    `get_more_info(idx, dataset, hp=epoch, is_random=False)`).

    Returns a closure: NB201Genome -> FitnessResult.
    """

    def fitness_fn(genome: NB201Genome) -> FitnessResult:
        try:
            idx = api.query_index_by_arch(genome.to_arch_str())
            if idx < 0:
                return FitnessResult(
                    score=float("-inf"), error=f"arch {genome.arch_id} not in cache"
                )
            info = api.get_more_info(idx, dataset, hp=epoch, is_random=False)
            score = float(info.get(metric, info.get("test-accuracy", 0.0)))
            return FitnessResult(
                score=score,
                metadata={
                    "arch_id": genome.arch_id,
                    "dataset": dataset,
                    "metric": metric,
                    "epoch": epoch,
                    "nb201_idx": idx,
                },
            )
        except Exception as exc:
            return FitnessResult(score=float("-inf"), error=f"nb201 lookup failed: {exc!r}")

    return fitness_fn


def load_nats_bench(path: str | Path) -> Any:
    """Lazy-load the NATS-Bench API. Requires `pip install nats_bench` and
    the user to have downloaded the topology benchmark file (`NATS-tss-*.pickle.pbz2`)."""
    try:
        from nats_bench import create
    except ImportError as exc:
        raise ImportError(
            "nats_bench not installed; pip install nats_bench, then download "
            "the topology benchmark (NATS-tss-v1_0-3ffb9-simple) from "
            "https://github.com/D-X-Y/NATS-Bench"
        ) from exc

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"NATS-Bench file not found: {p}")
    return create(str(p), "tss", fast_mode=True, verbose=False)


def nb201_synthetic_evaluator():
    """Return a SyntheticFitness-style evaluator wrapping the legacy closure."""
    from nagme.core import FunctionEvaluator

    return FunctionEvaluator(synthetic_fitness)


def nb201_cached_evaluator(
    api: Any,
    dataset: Literal["cifar10", "cifar100", "ImageNet16-120"] = "cifar10",
    metric: Literal["test-accuracy", "valid-accuracy"] = "test-accuracy",
    epoch: int = 200,
):
    """Return a CachedFitness evaluator wrapping the NATS-Bench API."""
    from nagme.evaluators import CachedFitness

    return CachedFitness.from_nb201(api=api, dataset=dataset, metric=metric, epoch=epoch)
