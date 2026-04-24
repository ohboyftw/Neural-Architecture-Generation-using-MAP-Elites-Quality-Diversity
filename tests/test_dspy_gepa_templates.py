"""Smoke tests for nagme.integrations.dspy_gepa_templates."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

dspy = pytest.importorskip("dspy")

from nagme.integrations.dspy_gepa_templates import (  # noqa: E402
    TemplatePool,
    TemplatePoolEntry,
    benchmark_to_examples,
    make_grade_metric,
    make_template_module,
)
from nagme.integrations.scaffold_search import make_demo_benchmark  # noqa: E402


# ── TemplatePool serialization ───────────────────────────────────────────────

def test_template_pool_roundtrip(tmp_path: Path) -> None:
    pool = TemplatePool(
        entries=[
            TemplatePoolEntry(template="prompt A", seed_template_id=0,
                              seed_template="seed A", fitness=0.7,
                              metric_calls_used=10),
            TemplatePoolEntry(template="prompt B", seed_template_id=1,
                              seed_template="seed B", fitness=0.3,
                              metric_calls_used=10),
        ],
        benchmark_name="test",
    )
    path = tmp_path / "pool.json"
    pool.save_json(path)
    loaded = TemplatePool.load_json(path)
    assert loaded == pool


def test_template_pool_as_template_list() -> None:
    pool = TemplatePool(
        entries=[
            TemplatePoolEntry(template="A", seed_template_id=0,
                              seed_template="a", fitness=0.5),
            TemplatePoolEntry(template="B", seed_template_id=1,
                              seed_template="b", fitness=0.7),
        ],
        benchmark_name="t",
    )
    assert pool.as_template_list() == ["A", "B"]


# ── benchmark_to_examples ────────────────────────────────────────────────────

def test_benchmark_to_examples_shape() -> None:
    bench = make_demo_benchmark()
    examples = benchmark_to_examples(bench)
    assert len(examples) == len(bench.problems)
    for ex, p in zip(examples, bench.problems):
        assert ex.question == p["question"]
        assert ex.gold == p["gold"]
        assert "question" in ex.inputs()


# ── make_grade_metric ────────────────────────────────────────────────────────

def test_metric_returns_one_on_correct_response() -> None:
    bench = make_demo_benchmark()
    examples = benchmark_to_examples(bench)
    metric = make_grade_metric(bench)
    ex = examples[0]  # math1 with gold=150
    pred = MagicMock(answer=f"... working ...\nsolution = {ex.gold}")
    assert metric(ex, pred) == 1.0


def test_metric_returns_zero_on_incorrect_response() -> None:
    bench = make_demo_benchmark()
    metric = make_grade_metric(bench)
    examples = benchmark_to_examples(bench)
    ex = examples[0]
    pred = MagicMock(answer="solution = 9999")
    assert metric(ex, pred) == 0.0


def test_metric_handles_missing_answer_field() -> None:
    bench = make_demo_benchmark()
    metric = make_grade_metric(bench)
    examples = benchmark_to_examples(bench)
    ex = examples[0]

    class _NoAnswer:
        pass

    assert metric(ex, _NoAnswer()) == 0.0


# ── make_template_module ─────────────────────────────────────────────────────

def test_make_template_module_returns_dspy_module() -> None:
    template = "Custom system prompt for testing."
    mod = make_template_module(template)
    assert isinstance(mod, dspy.Module)
    # The signature docstring should hold the template
    assert mod.predict.signature.__doc__ == template


def test_make_template_module_signature_has_question_and_answer_fields() -> None:
    mod = make_template_module("anything")
    sig = mod.predict.signature
    assert "question" in sig.input_fields
    assert "answer" in sig.output_fields


# ── evolve_template_pool (mocked GEPA) ───────────────────────────────────────

def test_evolve_template_pool_handles_gepa_failure() -> None:
    """If GEPA crashes on a seed, fall back to that seed unchanged."""
    from nagme.integrations.dspy_gepa_templates import evolve_template_pool

    bench = make_demo_benchmark()
    fake_gepa_cls = MagicMock()
    fake_gepa_cls.return_value.compile.side_effect = RuntimeError("simulated failure")

    with patch("nagme.integrations.dspy_gepa_templates.GEPA", fake_gepa_cls, create=True):
        # Patch GEPA in the dspy.teleprompt namespace too since it's imported lazily
        with patch.dict("sys.modules", {"dspy.teleprompt": MagicMock(GEPA=fake_gepa_cls)}):
            pool = evolve_template_pool(
                benchmark=bench,
                seed_templates=["seed A", "seed B"],
                max_metric_calls_per_run=4,
                lm=MagicMock(),
            )
    assert len(pool.entries) == 2
    # On failure, the entry is the seed unchanged with fitness 0
    assert pool.entries[0].template == "seed A"
    assert pool.entries[1].template == "seed B"
