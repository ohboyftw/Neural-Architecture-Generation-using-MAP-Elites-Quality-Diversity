"""RLM-driven behavior-space discovery (Goal 4c-ii) — experimental.

Asks dspy.RLM: "given this architecture family's source code and a few sample
genomes, what 4–6 orthogonal behavioral dimensions predict downstream task
diversity?" RLM's sandbox executes proposed expressions against the samples
to validate.

Output is a list of BehaviorDimSpec — each a named operator over genome state
plus a justification. The user can plug the resulting `behavior_fn` into
nagme.MAPElites instead of hand-picking dimensions.

SAFETY: BehaviorDimSpec uses pre-defined operator names + parameters, NOT
arbitrary Python eval. Adding new operators requires updating OPERATOR_REGISTRY
explicitly. This is the conscious tradeoff vs. expressiveness — see DESIGN.md §6.
"""

from __future__ import annotations

import ast
import json
import logging
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


def _lenient_json_parse(raw: str) -> Any:
    """LMs return JSON wrapped in markdown fences or as python-literal dicts.

    Try in order: strip ```json fences → json.loads → ast.literal_eval.
    Raise the original JSONDecodeError if all fail.
    """
    raw = raw.strip()
    fence_match = re.match(r"^```(?:json|python)?\s*\n?(.*?)\n?```$", raw, re.DOTALL)
    if fence_match:
        raw = fence_match.group(1).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return ast.literal_eval(raw)


class BehaviorDimSpec(BaseModel):
    """One discovered behavior dimension.

    Two equivalent ways to specify the value source:
      * `field_path` — dot-path into the genome dict (e.g. "n_experts").
      * `expression` — arithmetic Python expression over genome fields by bare
        name (e.g. "n_experts_per_tok / n_experts"). Evaluated via a safe AST
        walker that only permits arithmetic + name lookup + a small set of
        whitelisted functions. NEVER full eval().

    Exactly one of {field_path, expression} must be set.
    """

    name: str
    operator: str = Field(description="key into OPERATOR_REGISTRY")
    field_path: str | None = None
    expression: str | None = None
    description: str = ""
    params: dict[str, Any] = Field(default_factory=dict)
    justification: str = ""
    bounds: tuple[float, float] = (0.0, 1.0)

    def model_post_init(self, _ctx: Any) -> None:
        if not self.field_path and not self.expression:
            raise ValueError(f"BehaviorDimSpec {self.name!r} needs field_path or expression")
        if self.field_path and self.expression:
            raise ValueError(
                f"BehaviorDimSpec {self.name!r}: pick field_path OR expression, not both"
            )


# Pre-defined safe operators. Each takes the resolved value + params, returns float.
# `min`/`max` aliases of `lo`/`hi` accepted to match LM-natural output.
def _normalize(
    v: Any,
    lo: float | None = None,
    hi: float | None = None,
    min: float | None = None,
    max: float | None = None,
) -> float:
    lo = lo if lo is not None else min if min is not None else 0.0
    hi = hi if hi is not None else max if max is not None else 1.0
    builtin_max, builtin_min = __builtins__["max"], __builtins__["min"]  # type: ignore[index]
    return builtin_max(0.0, builtin_min(1.0, (float(v) - lo) / (hi - lo + 1e-10)))


def _log_normalize(
    v: Any,
    hi: float | None = None,
    max: float | None = None,
    lo: float | None = None,
    min: float | None = None,
) -> float:
    import math as _m

    hi = hi if hi is not None else max if max is not None else 1.0
    builtin_max, builtin_min = __builtins__["max"], __builtins__["min"]  # type: ignore[index]
    return builtin_max(0.0, builtin_min(1.0, _m.log(float(v) + 1) / _m.log(hi + 1)))


def _ratio(numerator: Any, denominator: Any) -> float:
    return float(numerator) / __builtins__["max"](float(denominator), 1e-10)  # type: ignore[index]


def _binary_eq(v: Any, target: Any = None, value: Any = None) -> float:
    expected = target if target is not None else value
    return 1.0 if v == expected else 0.0


OPERATOR_REGISTRY: dict[str, Callable[..., float]] = {
    "normalize": _normalize,
    "log_normalize": _log_normalize,
    "ratio": _ratio,
    "binary_eq": _binary_eq,
}


# ── Safe expression evaluator ────────────────────────────────────────────────
#
# LMs naturally express behavior dims as small arithmetic expressions over
# genome fields ("n_experts_per_tok / n_experts"). A whitelisted AST walker
# accepts those without ever invoking eval(). Only arithmetic, comparison,
# bare-name lookups, and a tiny set of safe functions are permitted.

_SAFE_FUNCS: dict[str, Callable[..., Any]] = {
    "abs": abs,
    "min": min,
    "max": max,
    "len": len,
    "int": int,
    "float": float,
    "round": round,
}


def _safe_eval(expr: str, scope: dict[str, Any]) -> Any:
    import ast as _ast

    tree = _ast.parse(expr, mode="eval")

    def _eval(node: _ast.AST) -> Any:
        if isinstance(node, _ast.Expression):
            return _eval(node.body)
        if isinstance(node, _ast.Constant):
            return node.value
        if isinstance(node, _ast.Name):
            if node.id in scope:
                return scope[node.id]
            if node.id in _SAFE_FUNCS:
                return _SAFE_FUNCS[node.id]
            raise ValueError(f"unknown name: {node.id!r}")
        if isinstance(node, _ast.BinOp):
            left, right = _eval(node.left), _eval(node.right)
            ops = {
                _ast.Add: lambda a, b: a + b,
                _ast.Sub: lambda a, b: a - b,
                _ast.Mult: lambda a, b: a * b,
                _ast.Div: lambda a, b: a / b,
                _ast.FloorDiv: lambda a, b: a // b,
                _ast.Mod: lambda a, b: a % b,
                _ast.Pow: lambda a, b: a**b,
            }
            op_fn = ops.get(type(node.op))
            if op_fn is None:
                raise ValueError(f"binop not allowed: {type(node.op).__name__}")
            return op_fn(left, right)
        if isinstance(node, _ast.UnaryOp):
            v = _eval(node.operand)
            if isinstance(node.op, _ast.USub):
                return -v
            if isinstance(node.op, _ast.UAdd):
                return +v
            raise ValueError(f"unary op not allowed: {type(node.op).__name__}")
        if isinstance(node, _ast.Compare):
            left = _eval(node.left)
            for op, comp in zip(node.ops, node.comparators, strict=True):
                right = _eval(comp)
                if (
                    isinstance(op, _ast.Eq)
                    and left != right
                    or isinstance(op, _ast.NotEq)
                    and left == right
                    or isinstance(op, _ast.Lt)
                    and not (left < right)
                    or isinstance(op, _ast.LtE)
                    and not (left <= right)
                    or isinstance(op, _ast.Gt)
                    and not (left > right)
                    or isinstance(op, _ast.GtE)
                    and not (left >= right)
                ):
                    return False
                left = right
            return True
        if isinstance(node, _ast.IfExp):
            return _eval(node.body) if _eval(node.test) else _eval(node.orelse)
        if isinstance(node, _ast.Call):
            fn = _eval(node.func)
            if not callable(fn) or fn not in _SAFE_FUNCS.values():
                raise ValueError(f"call to non-whitelisted function: {fn!r}")
            return fn(*[_eval(a) for a in node.args])
        raise ValueError(f"AST node not allowed: {type(node).__name__}")

    return _eval(tree)


def _resolve_field(d: dict[str, Any], path: str) -> Any:
    """Walk dotted path through nested dict."""
    cur = d
    for part in path.split("."):
        cur = cur[part]
    return cur


def make_behavior_fn_from_specs(
    specs: list[BehaviorDimSpec],
) -> Callable[[Any], tuple[float, ...]]:
    """Compile a list of BehaviorDimSpec into a callable behavior_fn."""
    for s in specs:
        if s.operator not in OPERATOR_REGISTRY:
            raise ValueError(
                f"unknown operator {s.operator!r}; registered: {list(OPERATOR_REGISTRY)}"
            )

    def behavior_fn(genome: Any) -> tuple[float, ...]:
        d = genome.to_dict() if hasattr(genome, "to_dict") else dict(genome)
        out = []
        for s in specs:
            try:
                if s.expression:
                    value = _safe_eval(s.expression, d)
                else:
                    value = _resolve_field(d, s.field_path)
                op = OPERATOR_REGISTRY[s.operator]
                if s.operator == "ratio" and "denominator_path" in s.params:
                    other = _resolve_field(d, s.params["denominator_path"])
                    out.append(op(value, other))
                else:
                    out.append(float(op(value, **s.params)))
            except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
                logger.warning("behavior dim %r failed (%s); using 0.0", s.name, exc)
                out.append(0.0)
        return tuple(out)

    return behavior_fn


class BehaviorSpaceDiscoverer:
    """Use dspy.RLM to propose a behavior space for a search-space + sample genomes."""

    def __init__(self, max_dims: int = 5, max_iterations: int = 10, lm: Any = None):
        try:
            import dspy
        except ImportError as exc:
            raise ImportError("dspy not installed; pip install dspy-ai") from exc

        self.max_dims = max_dims

        class DiscoverBehaviorDims(dspy.Signature):
            """Propose 4-6 orthogonal behavior dimensions for a quality-diversity archive.

            Inputs: source code of the architecture family, sample genome dicts,
            and the list of allowed normalization operators.

            Output `specs`: a JSON LIST. Each entry MUST follow this exact schema:
              {
                "name": str,                          # short identifier
                "operator": str,                      # one of allowed_operators
                "expression": str,                    # python expression over genome
                                                      # field names, e.g. "n_experts_per_tok / n_experts"
                                                      # OR a bare field name like "lora_rank"
                "params": {                           # operator parameters
                    "lo": number,  "hi": number      # for normalize / log_normalize
                    # OR "target": value             # for binary_eq
                },
                "description": str                    # one-line explanation
              }

            Rules:
              * EVERY entry must include "expression" — never omit it.
              * "expression" must be valid python over the genome field names
                shown in the sample dicts. Allowed: + - * / ( ), bare names,
                numeric constants. Forbidden: imports, attributes, calls
                except {abs, min, max, len, int, float, round}.
              * "operator" MUST be one of the allowed_operators string.
              * For "normalize" / "log_normalize", params keys are "lo" and "hi"
                (NOT "min", "max", "min_val", "max_val").
              * For "binary_eq", param key is "target".
              * Aim for 4-6 dims, low pairwise correlation across samples,
                each varying meaningfully across the provided sample genomes.
            """

            source_code: str = dspy.InputField()
            sample_genomes_json: str = dspy.InputField(desc="JSON list of genome dicts")
            allowed_operators: str = dspy.InputField()
            specs: str = dspy.OutputField(desc="JSON list following the schema in the docstring")

        rlm_kwargs = {"max_iterations": max_iterations}
        if lm is not None:
            rlm_kwargs["sub_lm"] = lm
        self._rlm = dspy.RLM(DiscoverBehaviorDims, **rlm_kwargs)

    def discover(
        self,
        source_code: str,
        sample_genomes: list[dict[str, Any]],
        raw_dump_path: str | Path | None = None,
    ) -> list[BehaviorDimSpec]:
        prediction = self._rlm(
            source_code=source_code,
            sample_genomes_json=json.dumps(sample_genomes),
            allowed_operators=", ".join(OPERATOR_REGISTRY.keys()),
        )
        # Always preserve the raw response — RLM calls are slow, never lose work to a parse bug.
        raw_text = getattr(prediction, "specs", str(prediction))
        if raw_dump_path:
            Path(raw_dump_path).write_text(raw_text, encoding="utf-8")
            logger.info("raw RLM response saved to %s (%d chars)", raw_dump_path, len(raw_text))

        try:
            raw = _lenient_json_parse(raw_text)
        except Exception as exc:
            logger.error("BehaviorSpaceDiscoverer: parse failed: %s", exc)
            logger.error("first 500 chars of raw: %r", raw_text[:500])
            return []

        # The LM may wrap the list in {"specs": [...]} — accept both.
        if isinstance(raw, dict) and "specs" in raw:
            raw = raw["specs"]
        if not isinstance(raw, list):
            logger.error("BehaviorSpaceDiscoverer: expected list, got %s", type(raw).__name__)
            return []

        specs: list[BehaviorDimSpec] = []
        for entry in raw[: self.max_dims]:
            try:
                specs.append(BehaviorDimSpec.model_validate(entry))
            except Exception as exc:
                logger.warning("dropping invalid spec %r: %s", entry, exc)

        try:
            make_behavior_fn_from_specs(specs)
        except ValueError as exc:
            logger.error("BehaviorSpaceDiscoverer: invalid spec set: %s", exc)
            return []
        return specs
