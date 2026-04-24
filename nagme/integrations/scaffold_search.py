"""QD search over lightweight RLM-style reasoning scaffolds (v2 — rate-aware).

Pivot 2026-04-20: dspy.RLM in the inner loop hit DashScope rate limits hard
(retries burned wall-clock; every fitness eval timed out at 90s with 0 elites).
This v2 replaces RLM with much lighter scaffolds composed from dspy.Predict /
dspy.ChainOfThought. Each genome eval costs ~1-3 LM calls per problem instead
of 20-25, fits comfortably under the Coding Plan's call-rate ceiling, and
better matches the published-baseline shape (one signature per scaffold).

Boundary contracts satisfied:
  B1 — ScaffoldGenome.arch_id / to_dict / from_dict
  B2 — ScaffoldMutator.mutate returns new object, changes arch_id
  B3 — scaffold_behavior_simple returns 4-D finite tuple
  B4 — benchmark_fitness returns FitnessResult (never raises)

Lazy imports `dspy` so module loads without it.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections.abc import Callable
from functools import lru_cache
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from nagme.core import FitnessResult

# ── Prompt templates (system instructions prefixed to the question) ──────────

SCAFFOLD_PROMPT_TEMPLATES: list[str] = [
    # 0 — Socratic
    (
        "You are a careful reasoner. Before answering, challenge each assumption. "
        "Then answer step by step. End your response with exactly: solution = <answer>"
    ),
    # 1 — Tree-of-Thoughts
    (
        "You are a systematic solver. Generate three candidate approaches, evaluate "
        "each, prune the weakest, expand the best into a full solution. "
        "End your response with exactly: solution = <answer>"
    ),
    # 2 — ReAct-lite
    (
        "You are an agent that interleaves Thought and Action. For each step write: "
        "Thought: <reasoning>. Action: <calculation>. Observation: <result>. Repeat "
        "until done. End your response with exactly: solution = <answer>"
    ),
    # 3 — Plain CoT
    (
        "You are a helpful assistant. Think step by step. Show your work clearly. "
        "End your response with exactly: solution = <answer>"
    ),
    # 4 — Verify-then-answer
    (
        "You are a rigorous solver. Solve the problem, then independently verify by "
        "re-deriving from scratch. If they disagree, report both. "
        "End your response with exactly: solution = <answer>"
    ),
    # 5 — REPL-baseline (the published-scaffold style, prompt-only)
    (
        "You will be given a problem. Sketch the Python program that solves it, then "
        "execute it mentally and report the result. "
        "End your response with exactly: solution = <answer>"
    ),
]


# ── Genome ───────────────────────────────────────────────────────────────────

ScaffoldType = Literal["direct", "cot", "cot_verify", "cot_reflect", "decompose"]
SubLM = Literal["qwen3-coder-next", "qwen3-coder-plus", "glm-5", "kimi-k2.5"]

# Map of scaffold types to typical LLM-call cost per problem (used to compute
# both behavior coordinates and to bound expected experiment cost).
SCAFFOLD_COST: dict[ScaffoldType, int] = {
    "direct": 1,
    "cot": 1,
    "cot_verify": 2,
    "cot_reflect": 3,
    "decompose": 3,
}
_SCAFFOLD_TYPES: list[ScaffoldType] = list(SCAFFOLD_COST.keys())
_SUB_LMS: list[SubLM] = ["qwen3-coder-next", "qwen3-coder-plus", "glm-5", "kimi-k2.5"]


class ScaffoldGenome(BaseModel):
    """One lightweight scaffold design. 4 mutable fields → ~625 unique genomes."""

    model_config = ConfigDict(frozen=True)

    scaffold_type: ScaffoldType
    temperature: float = Field(ge=0.0, le=1.5)
    sub_lm: SubLM
    system_prompt_id: int = Field(ge=0, le=5)

    @property
    def arch_id(self) -> str:
        content = json.dumps(self.model_dump(), sort_keys=True)
        return hashlib.sha1(content.encode()).hexdigest()[:12]

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump()

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ScaffoldGenome:
        return cls.model_validate(d)


# ── Mutator ──────────────────────────────────────────────────────────────────


class ScaffoldMutator:
    """One-field mutation per call. Up to 5 retries on validation failure."""

    def __init__(self, rng: random.Random | None = None):
        self.rng = rng or random.Random()
        self.fields = ["scaffold_type", "temperature", "sub_lm", "system_prompt_id"]

    def mutate(self, genome: ScaffoldGenome) -> ScaffoldGenome:
        for _ in range(5):
            field_name = self.rng.choice(self.fields)
            new_value = self._propose(genome, field_name)
            try:
                return genome.model_copy(update={field_name: new_value})
            except Exception:
                continue
        return genome.model_copy(update={})

    def _propose(self, genome: ScaffoldGenome, field_name: str) -> Any:
        if field_name == "scaffold_type":
            others = [t for t in _SCAFFOLD_TYPES if t != genome.scaffold_type]
            return self.rng.choice(others)
        if field_name == "sub_lm":
            others = [m for m in _SUB_LMS if m != genome.sub_lm]
            return self.rng.choice(others)
        if field_name == "system_prompt_id":
            others = [i for i in range(6) if i != genome.system_prompt_id]
            return self.rng.choice(others)
        if field_name == "temperature":
            delta = self.rng.choice([-0.3, -0.1, 0.1, 0.3])
            return max(0.0, min(1.5, round(genome.temperature + delta, 2)))
        raise ValueError(f"unknown field {field_name}")


# ── Benchmark interface (unchanged from v1) ──────────────────────────────────


class BenchmarkSpec(BaseModel):
    """Lightweight benchmark wrapper. `grade` is a callable so it can dispatch
    to anything (string match, official verifier, LLM judge)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str
    problems: list[dict[str, Any]]
    grade: Callable[[str, Any], bool]


# ── Scaffold construction ────────────────────────────────────────────────────

# Module-level LM cache keyed on (model_id, temperature). Reuses one dspy.LM
# instance per (model, T) so .history accumulates in one place — critical for
# accurate budget tracking via lm_budget.total_dspy_calls().
_LM_CACHE: dict[tuple[str, float], Any] = {}


def _get_lm(
    model_id: str, temperature: float, api_base: str | None = None, api_key: str | None = None
) -> Any:
    import os

    import dspy

    key = (f"openai/{model_id}", round(temperature, 2))
    if key not in _LM_CACHE:
        _LM_CACHE[key] = dspy.LM(
            f"openai/{model_id}",
            temperature=temperature,
            max_tokens=512,
            cache=True,
            api_key=api_key or os.environ.get("QWEN_API_KEY"),
            api_base=api_base or "https://coding-intl.dashscope.aliyuncs.com/v1",
        )
    return _LM_CACHE[key]


def make_scaffold(genome: ScaffoldGenome, lm: Any = None) -> Callable[[str], str]:
    """Build a callable `scaffold(question_text) -> response_text`.

    The returned callable internally invokes dspy.Predict / dspy.ChainOfThought
    one or more times depending on `genome.scaffold_type`. The number of LM
    calls is bounded by SCAFFOLD_COST[genome.scaffold_type].
    """
    import dspy

    sys_prompt = SCAFFOLD_PROMPT_TEMPLATES[genome.system_prompt_id]
    sub_lm = lm or _get_lm(genome.sub_lm, genome.temperature)

    def _wrap(question: str) -> str:
        return f"{sys_prompt}\n\nProblem:\n{question}"

    if genome.scaffold_type == "direct":

        class S(dspy.Signature):
            """Answer the problem directly."""

            problem: str = dspy.InputField()
            answer: str = dspy.OutputField()

        predictor = dspy.Predict(S)

        def call(q: str) -> str:
            with dspy.context(lm=sub_lm):
                r = predictor(problem=_wrap(q))
            return str(r.answer)

        return call

    if genome.scaffold_type == "cot":

        class S(dspy.Signature):
            """Reason step by step, then answer."""

            problem: str = dspy.InputField()
            answer: str = dspy.OutputField()

        predictor = dspy.ChainOfThought(S)

        def call(q: str) -> str:
            with dspy.context(lm=sub_lm):
                r = predictor(problem=_wrap(q))
            return f"{getattr(r, 'reasoning', '')}\n{r.answer}"

        return call

    if genome.scaffold_type == "cot_verify":
        return _make_cot_verify(sub_lm, _wrap)

    if genome.scaffold_type == "cot_reflect":
        return _make_cot_reflect(sub_lm, _wrap)

    if genome.scaffold_type == "decompose":
        return _make_decompose(sub_lm, _wrap)

    raise ValueError(f"unknown scaffold_type {genome.scaffold_type!r}")


def _make_cot_verify(sub_lm: Any, wrap: Callable[[str], str]) -> Callable[[str], str]:
    import dspy

    class Solve(dspy.Signature):
        """Reason step by step, then answer."""

        problem: str = dspy.InputField()
        answer: str = dspy.OutputField()

    class Verify(dspy.Signature):
        """Independently verify the proposed answer. Output the corrected answer."""

        problem: str = dspy.InputField()
        candidate: str = dspy.InputField()
        answer: str = dspy.OutputField()

    solve = dspy.ChainOfThought(Solve)
    verify = dspy.ChainOfThought(Verify)

    def call(q: str) -> str:
        wrapped = wrap(q)
        with dspy.context(lm=sub_lm):
            s = solve(problem=wrapped)
            v = verify(problem=wrapped, candidate=str(s.answer))
        return f"{getattr(s, 'reasoning', '')}\n{getattr(v, 'reasoning', '')}\n{v.answer}"

    return call


def _make_cot_reflect(sub_lm: Any, wrap: Callable[[str], str]) -> Callable[[str], str]:
    import dspy

    class Solve(dspy.Signature):
        """Reason step by step, then answer."""

        problem: str = dspy.InputField()
        answer: str = dspy.OutputField()

    class Critique(dspy.Signature):
        """Critique the candidate answer. If wrong, propose what's wrong."""

        problem: str = dspy.InputField()
        candidate: str = dspy.InputField()
        critique: str = dspy.OutputField()
        is_correct: bool = dspy.OutputField()

    class Revise(dspy.Signature):
        """Given the critique, produce a revised answer."""

        problem: str = dspy.InputField()
        candidate: str = dspy.InputField()
        critique: str = dspy.InputField()
        answer: str = dspy.OutputField()

    solve = dspy.ChainOfThought(Solve)
    critique = dspy.Predict(Critique)
    revise = dspy.ChainOfThought(Revise)

    def call(q: str) -> str:
        wrapped = wrap(q)
        with dspy.context(lm=sub_lm):
            s = solve(problem=wrapped)
            c = critique(problem=wrapped, candidate=str(s.answer))
            if bool(c.is_correct):
                return f"{getattr(s, 'reasoning', '')}\n{s.answer}"
            r = revise(problem=wrapped, candidate=str(s.answer), critique=str(c.critique))
        return f"{getattr(s, 'reasoning', '')}\n{c.critique}\n{getattr(r, 'reasoning', '')}\n{r.answer}"

    return call


def _make_decompose(sub_lm: Any, wrap: Callable[[str], str]) -> Callable[[str], str]:
    import dspy

    class Decompose(dspy.Signature):
        """Break the problem into 2-4 simpler sub-problems. Comma-separated."""

        problem: str = dspy.InputField()
        subproblems: str = dspy.OutputField()

    class Combine(dspy.Signature):
        """Use the sub-problem answers to produce the final answer."""

        problem: str = dspy.InputField()
        subproblem_answers: str = dspy.InputField()
        answer: str = dspy.OutputField()

    decompose = dspy.Predict(Decompose)
    combine = dspy.ChainOfThought(Combine)

    def call(q: str) -> str:
        wrapped = wrap(q)
        with dspy.context(lm=sub_lm):
            d = decompose(problem=wrapped)
            # We don't actually solve subproblems separately to keep call
            # count at 2 (decompose + combine). The decomposition is hint
            # context for the combine step.
            r = combine(problem=wrapped, subproblem_answers=str(d.subproblems))
        return f"sub: {d.subproblems}\n{getattr(r, 'reasoning', '')}\n{r.answer}"

    return call


# ── Fitness ──────────────────────────────────────────────────────────────────


def benchmark_fitness(
    benchmark: BenchmarkSpec,
    num_problems: int = 50,
    lm: Any = None,
) -> Callable[[ScaffoldGenome], FitnessResult]:
    """Return a closure: ScaffoldGenome -> FitnessResult (solve_rate)."""

    @lru_cache(maxsize=4096)
    def _cached_call(arch_id: str, problem_id: str, question: str) -> str:
        return _genome_store.get(arch_id, lambda q: "")(question)

    _genome_store: dict[str, Callable[[str], str]] = {}

    def fitness_fn(genome: ScaffoldGenome) -> FitnessResult:
        try:
            scaffold = make_scaffold(genome, lm=lm)

            def call_scaffold(question: str) -> str:
                try:
                    return scaffold(question)
                except Exception:
                    return ""

            _genome_store[genome.arch_id] = call_scaffold

            problems = benchmark.problems[:num_problems]
            correct = 0
            for p in problems:
                response = _cached_call(genome.arch_id, str(p["id"]), str(p["question"]))
                if benchmark.grade(response, p["gold"]):
                    correct += 1

            solve_rate = correct / max(len(problems), 1)
            return FitnessResult(
                score=solve_rate,
                metadata={
                    "solve_rate": solve_rate,
                    "n_problems": len(problems),
                    "arch_id": genome.arch_id,
                    "benchmark": benchmark.name,
                    "scaffold_type": genome.scaffold_type,
                    "expected_calls": SCAFFOLD_COST[genome.scaffold_type] * len(problems),
                },
            )
        except Exception as exc:
            return FitnessResult(score=float("-inf"), error=f"fitness crashed: {exc!r}")

    return fitness_fn


# ── Behavior ─────────────────────────────────────────────────────────────────


def scaffold_behavior_simple(genome: ScaffoldGenome) -> tuple[float, float, float, float]:
    """4-D config descriptor; no LM call.

    Dims:
      0 — scaffold_complexity: SCAFFOLD_COST normalized in [1, 3]
      1 — temperature_norm:    temperature / 1.5
      2 — sub_lm_idx:          index in _SUB_LMS / 3
      3 — prompt_id_norm:      system_prompt_id / 5
    """
    complexity = (SCAFFOLD_COST[genome.scaffold_type] - 1) / (3 - 1)
    temp_norm = genome.temperature / 1.5
    sub_lm_idx = _SUB_LMS.index(genome.sub_lm) / max(len(_SUB_LMS) - 1, 1)
    prompt_norm = genome.system_prompt_id / 5
    return (complexity, temp_norm, sub_lm_idx, prompt_norm)


# ── Random sampler ──────────────────────────────────────────────────────────


def random_scaffold_genome(rng: random.Random | None = None) -> ScaffoldGenome:
    rng = rng or random.Random()
    return ScaffoldGenome(
        scaffold_type=rng.choice(_SCAFFOLD_TYPES),
        temperature=round(rng.uniform(0.0, 1.5), 1),
        sub_lm=rng.choice(_SUB_LMS),
        system_prompt_id=rng.randint(0, 5),
    )


# ── Demo benchmark ──────────────────────────────────────────────────────────

_SOLUTION_RE = re.compile(r"solution\s*=\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)


def _demo_grade(response: str, gold: Any) -> bool:
    """Same protocol as longcot_loader.grade_longcot_response."""
    norm_gold = re.sub(r"\s+", " ", str(gold).strip())
    for m in _SOLUTION_RE.finditer(response):
        if re.sub(r"\s+", " ", m.group(1).strip()) == norm_gold:
            return True
    return False


def make_demo_benchmark() -> BenchmarkSpec:
    """7 in-process problems matching LongCoT-Mini grading format."""
    problems = [
        {
            "id": "math1",
            "category": "math",
            "gold": "150",
            "question": "Start with 100. Subtract 37. Multiply the result by 2. Add 14. Final number?",
        },
        {
            "id": "math2",
            "category": "math",
            "gold": "42",
            "question": "What is the sum of all even integers from 2 to 12 inclusive?",
        },
        {"id": "math3", "category": "math", "gold": "120", "question": "5 factorial = ?"},
        {"id": "math4", "category": "math", "gold": "7", "question": "If 3x + 4 = 25, what is x?"},
        {
            "id": "logic1",
            "category": "logic",
            "gold": "Tuesday",
            "question": "If today is Sunday, what day is it 9 days from now?",
        },
        {
            "id": "logic2",
            "category": "logic",
            "gold": "Charlie",
            "question": "Alice is older than Bob. Bob is older than Charlie. Who is youngest?",
        },
        {
            "id": "chess1",
            "category": "chess",
            "gold": "e4",
            "question": "Most common opening move for white in chess (algebraic notation)?",
        },
    ]
    return BenchmarkSpec(name="longcot_demo", problems=problems, grade=_demo_grade)
