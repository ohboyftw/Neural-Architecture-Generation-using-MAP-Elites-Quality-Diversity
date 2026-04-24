"""Typed behavior-vector and router-config schemas.

Matches bridLLM's DESIGN_MAPELITES_ROUTER.md (2026-04-18). The behavior vector
is categorical — every axis is an enum. bridLLM computes one per query at
request entry; NAGME indexes the archive by the tuple of enum values.

Schema is **additive-only**: adding a new axis MUST NOT break an existing
archive. Old rows get `None` for new fields; `cell_key()` skips `None`
fields so archives written with fewer axes remain readable.

Why stdlib dataclasses instead of pydantic: NAGME's core dependency
surface is `torch + numpy`. Pydantic is fine for bridLLM (FastAPI already
pulls it) but dragging it into NAGME's runtime bloats what researchers
install just to use the QD engine. If a consumer wants pydantic models,
wrap at their boundary.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

# ---------------------------------------------------------------------------
# Categorical axes
# ---------------------------------------------------------------------------

LatencyBucket = Literal["<1s", "1-5s", "5-20s", ">20s"]
CostBucket = Literal["<0.001", "0.001-0.01", ">0.01"]
TaskType = Literal["trivial", "general", "reasoning", "code_fast", "code_deep"]
ContextSize = Literal["<1k", "1-8k", "8-32k", "32-128k", ">128k"]
ToolUsage = Literal["none", "web", "code_exec", "both"]

VerifyGate = Literal["none", "groq_mini", "cascade"]

_LATENCY_BUCKETS: tuple[LatencyBucket, ...] = ("<1s", "1-5s", "5-20s", ">20s")
_COST_BUCKETS: tuple[CostBucket, ...] = ("<0.001", "0.001-0.01", ">0.01")
_TASK_TYPES: tuple[TaskType, ...] = (
    "trivial",
    "general",
    "reasoning",
    "code_fast",
    "code_deep",
)
_CONTEXT_SIZES: tuple[ContextSize, ...] = ("<1k", "1-8k", "8-32k", "32-128k", ">128k")
_TOOL_USAGES: tuple[ToolUsage, ...] = ("none", "web", "code_exec", "both")
_VERIFY_GATES: tuple[VerifyGate, ...] = ("none", "groq_mini", "cascade")


def _validate_in(name: str, value: Any, allowed: tuple[str, ...]) -> None:
    if value not in allowed:
        raise ValueError(f"{name}={value!r} not in {allowed}")


# ---------------------------------------------------------------------------
# Bucketing helpers — deterministic mapping from continuous → categorical
# ---------------------------------------------------------------------------


def bucket_latency(seconds: float) -> LatencyBucket:
    if seconds < 1.0:
        return "<1s"
    if seconds < 5.0:
        return "1-5s"
    if seconds < 20.0:
        return "5-20s"
    return ">20s"


def bucket_cost(usd: float) -> CostBucket:
    if usd < 0.001:
        return "<0.001"
    if usd < 0.01:
        return "0.001-0.01"
    return ">0.01"


def bucket_context(tokens: int) -> ContextSize:
    if tokens < 1024:
        return "<1k"
    if tokens < 8192:
        return "1-8k"
    if tokens < 32_768:
        return "8-32k"
    if tokens < 131_072:
        return "32-128k"
    return ">128k"


# ---------------------------------------------------------------------------
# BehaviorVector
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BehaviorVector:
    """A request's position in the categorical behavior space.

    Frozen so instances are hashable + usable as dict keys. All axes are
    required for new writes; archives written with fewer axes remain
    readable (missing axes treated as `None` in the cell key).
    """

    latency_bucket: LatencyBucket
    cost_bucket: CostBucket
    task_type: TaskType
    context_size: ContextSize
    tool_usage: ToolUsage

    def __post_init__(self) -> None:
        _validate_in("latency_bucket", self.latency_bucket, _LATENCY_BUCKETS)
        _validate_in("cost_bucket", self.cost_bucket, _COST_BUCKETS)
        _validate_in("task_type", self.task_type, _TASK_TYPES)
        _validate_in("context_size", self.context_size, _CONTEXT_SIZES)
        _validate_in("tool_usage", self.tool_usage, _TOOL_USAGES)

    def cell_key(self) -> str:
        """Canonical JSON string — stable under schema additions.

        Uses sorted keys so the same logical vector always produces the
        same key regardless of field declaration order.
        """
        return json.dumps(asdict(self), sort_keys=True)

    @classmethod
    def from_cell_key(cls, key: str) -> BehaviorVector:
        return cls(**json.loads(key))


# ---------------------------------------------------------------------------
# RouterConfig — what gets dispatched for a cell's elite
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RouterConfig:
    """A specific compute-paradigm configuration.

    `paradigm` is the top-level choice (direct / cot / tot / sc / bon /
    lambda_rlm / etc.). `model`, `num_predict`, `bestofn_n`, `verify_gate`
    are the knobs we tune per-paradigm. `extras` is a forward-compat
    escape hatch for axes added later (adaptive_n, refine_threshold,
    web_ground, etc.) — never made load-bearing.
    """

    paradigm: str
    model: str
    num_predict: int = 1024
    bestofn_n: int = 1
    verify_gate: VerifyGate = "none"
    extras: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.paradigm:
            raise ValueError("paradigm must be non-empty")
        if not self.model:
            raise ValueError("model must be non-empty")
        if self.num_predict < 1:
            raise ValueError(f"num_predict must be >= 1, got {self.num_predict}")
        if self.bestofn_n < 1:
            raise ValueError(f"bestofn_n must be >= 1, got {self.bestofn_n}")
        _validate_in("verify_gate", self.verify_gate, _VERIFY_GATES)

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    @classmethod
    def from_json(cls, blob: str) -> RouterConfig:
        return cls(**json.loads(blob))


# ---------------------------------------------------------------------------
# FitnessTuple — multi-objective
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FitnessTuple:
    """Multi-objective fitness emitted per rollout.

    `judge_score` higher is better (0-5 scale from bridLLM's 3-judge stack).
    `p50_latency_ms` lower is better.
    `cost_usd` lower is better.

    Pareto dominance rule in `dominates()`: a tuple A dominates B iff A is
    no worse on all three axes AND strictly better on at least one.
    """

    judge_score: float
    p50_latency_ms: float
    cost_usd: float

    def __post_init__(self) -> None:
        import math

        for name, v in (
            ("judge_score", self.judge_score),
            ("p50_latency_ms", self.p50_latency_ms),
            ("cost_usd", self.cost_usd),
        ):
            if not math.isfinite(v):
                raise ValueError(f"{name} must be finite, got {v}")
        if self.p50_latency_ms < 0 or self.cost_usd < 0:
            raise ValueError("latency and cost must be non-negative")

    def dominates(self, other: FitnessTuple) -> bool:
        """Pareto dominance: no worse on all axes, strictly better on ≥1."""
        no_worse = (
            self.judge_score >= other.judge_score
            and self.p50_latency_ms <= other.p50_latency_ms
            and self.cost_usd <= other.cost_usd
        )
        strictly_better = (
            self.judge_score > other.judge_score
            or self.p50_latency_ms < other.p50_latency_ms
            or self.cost_usd < other.cost_usd
        )
        return no_worse and strictly_better

    def scalarize(self, latency_weight: float = 0.01, cost_weight: float = 100.0) -> float:
        """Fallback scalar for archives that need a single ordering.

        Default weights: 100ms latency ≈ 1 judge point; $0.01 cost ≈ 1 judge
        point. Consumers should pass weights that reflect their own cost
        model. Higher is better.
        """
        return (
            self.judge_score
            - latency_weight * (self.p50_latency_ms / 100.0)
            - cost_weight * self.cost_usd
        )

    def to_tuple(self) -> tuple[float, float, float]:
        return (self.judge_score, self.p50_latency_ms, self.cost_usd)
