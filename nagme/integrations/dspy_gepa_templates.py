"""GEPA-evolved prompt template pool for scaffold MAP-Elites.

Replaces hand-curated SCAFFOLD_PROMPT_TEMPLATES with a continuously-evolved
bank of prompts derived from real benchmark feedback.

Pipeline:
  1. Convert a BenchmarkSpec into a dspy.Example trainset.
  2. Run dspy.GEPA (Genetic-Pareto reflective prompt evolution) from each
     seed template separately. Each run evolves one prompt against the
     metric (solve-rate via benchmark.grade).
  3. Collect the N evolved prompts as a TemplatePool — save to JSON, reload
     into the ScaffoldGenome.system_prompt_id search space.

Why GEPA over MIPROv2: GEPA uses reflective mutation (LM proposes prompt
variants based on *why* previous variants failed), which is more sample-
efficient when each metric call is expensive. Critical for our Coding Plan
budget (90K calls / month).

Lazy-imports dspy so module loads without it.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class TemplatePoolEntry(BaseModel):
    """One evolved prompt + provenance for archive use."""

    template: str
    seed_template_id: int
    seed_template: str = Field(description="initial template GEPA started from")
    fitness: float = Field(description="trainset solve-rate after evolution")
    metric_calls_used: int = 0


class TemplatePool(BaseModel):
    """The full evolved bank of prompt templates."""

    entries: list[TemplatePoolEntry]
    benchmark_name: str
    reflection_lm_id: str = ""

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(self.model_dump_json(indent=2))

    @classmethod
    def load_json(cls, path: str | Path) -> TemplatePool:
        return cls.model_validate_json(Path(path).read_text())

    def as_template_list(self) -> list[str]:
        """Just the prompt strings — drop-in for SCAFFOLD_PROMPT_TEMPLATES."""
        return [e.template for e in self.entries]


# ── Helpers ──────────────────────────────────────────────────────────────────


def benchmark_to_examples(benchmark: Any) -> list[Any]:
    """Convert a BenchmarkSpec to a list of dspy.Example (one per problem)."""
    import dspy

    return [
        dspy.Example(question=str(p["question"]), gold=p["gold"]).with_inputs("question")
        for p in benchmark.problems
    ]


def make_grade_metric(benchmark: Any) -> Callable:
    """Build a GEPA-compatible metric closure.

    Returns a callable(gold, pred, trace=None, pred_name=None, pred_trace=None)
    -> float in [0, 1] using the benchmark's grade(response, gold) predicate.
    """

    def metric(
        gold: Any, pred: Any, trace: Any = None, pred_name: Any = None, pred_trace: Any = None
    ) -> float:
        # dspy.Prediction.answer is the conventional output field for our signatures
        response = str(getattr(pred, "answer", "") or "")
        return 1.0 if benchmark.grade(response, gold.gold) else 0.0

    return metric


def make_template_module(initial_template: str) -> Any:
    """A minimal dspy.Module wrapping one Predict whose signature docstring
    starts as `initial_template`. GEPA will mutate that docstring."""
    import dspy

    class TemplatedAnswer(dspy.Signature):
        question: str = dspy.InputField()
        answer: str = dspy.OutputField()

    TemplatedAnswer.__doc__ = initial_template

    class TemplateModule(dspy.Module):
        def __init__(self) -> None:
            super().__init__()
            self.predict = dspy.Predict(TemplatedAnswer)

        def forward(self, question: str) -> Any:  # type: ignore[override]
            return self.predict(question=question)

    return TemplateModule()


def _extract_evolved_prompt(optimized_module: Any, fallback: str) -> str:
    """Read the (now-evolved) signature docstring out of the compiled module."""
    try:
        sig = optimized_module.predict.signature
        return sig.__doc__ or fallback
    except Exception as exc:
        logger.warning("could not extract evolved prompt: %s; using fallback", exc)
        return fallback


# ── The main entry point ─────────────────────────────────────────────────────


def evolve_template_pool(
    benchmark: Any,
    seed_templates: list[str],
    max_metric_calls_per_run: int = 20,
    lm: Any = None,
    reflection_lm: Any = None,
) -> TemplatePool:
    """Run dspy.GEPA once per seed template; collect the evolved prompts.

    Args:
        benchmark: BenchmarkSpec used for both trainset and metric.
        seed_templates: starting prompts. One GEPA run per seed.
        max_metric_calls_per_run: GEPA budget per seed (each "call" = one
            scaffold invocation on one example).
        lm: dspy.LM used to execute the candidate prompts (the student).
            Defaults to the globally-configured dspy.settings.lm.
        reflection_lm: dspy.LM that *proposes* prompt mutations. Same as `lm`
            if not supplied, but a stronger model is recommended here.

    Returns:
        TemplatePool with len == len(seed_templates), one entry per seed.
    """
    import dspy
    from dspy.teleprompt import GEPA

    examples = benchmark_to_examples(benchmark)
    metric = make_grade_metric(benchmark)
    reflection_lm = reflection_lm or lm or dspy.settings.lm

    entries: list[TemplatePoolEntry] = []
    for seed_id, seed_template in enumerate(seed_templates):
        logger.info(
            "GEPA: evolving template %d / %d (budget=%d)…",
            seed_id + 1,
            len(seed_templates),
            max_metric_calls_per_run,
        )
        student = make_template_module(seed_template)
        gepa = GEPA(
            metric=metric,
            max_metric_calls=max_metric_calls_per_run,
            reflection_lm=reflection_lm,
        )
        try:
            with dspy.context(lm=lm) if lm else _nullctx():
                optimized = gepa.compile(student, trainset=examples)
        except Exception as exc:
            logger.error("GEPA failed on seed %d: %s; keeping original", seed_id, exc)
            entries.append(
                TemplatePoolEntry(
                    template=seed_template,
                    seed_template_id=seed_id,
                    seed_template=seed_template,
                    fitness=0.0,
                )
            )
            continue

        evolved = _extract_evolved_prompt(optimized, fallback=seed_template)
        # Quick post-eval to record fitness
        fitness = _evaluate_template(optimized, examples, metric, lm)
        entries.append(
            TemplatePoolEntry(
                template=evolved,
                seed_template_id=seed_id,
                seed_template=seed_template,
                fitness=fitness,
                metric_calls_used=max_metric_calls_per_run,
            )
        )
        logger.info("GEPA seed %d → fitness %.3f", seed_id, fitness)

    return TemplatePool(
        entries=entries,
        benchmark_name=getattr(benchmark, "name", "unknown"),
        reflection_lm_id=str(reflection_lm) if reflection_lm else "",
    )


def _evaluate_template(module: Any, examples: list[Any], metric: Callable, lm: Any) -> float:
    """Run the student on every example, compute mean metric."""
    import dspy

    correct = 0
    total = 0
    ctx = dspy.context(lm=lm) if lm else _nullctx()
    with ctx:
        for ex in examples:
            try:
                pred = module(question=ex.question)
                correct += int(metric(ex, pred))
            except Exception as exc:
                logger.warning("eval failed on example: %s", exc)
            total += 1
    return correct / max(total, 1)


def _nullctx():
    from contextlib import nullcontext

    return nullcontext()
