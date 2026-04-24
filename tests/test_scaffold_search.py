"""Smoke tests for nagme.integrations.scaffold_search (v2 — lightweight scaffolds)."""

from __future__ import annotations

import json
import random
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

dspy = pytest.importorskip("dspy")

from nagme.core import FitnessResult, Genome, Mutator  # noqa: E402
from nagme.integrations.scaffold_search import (  # noqa: E402
    SCAFFOLD_COST,
    SCAFFOLD_PROMPT_TEMPLATES,
    BenchmarkSpec,
    ScaffoldGenome,
    ScaffoldMutator,
    benchmark_fitness,
    make_demo_benchmark,
    make_scaffold,
    random_scaffold_genome,
    scaffold_behavior_simple,
)


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def default_genome() -> ScaffoldGenome:
    return ScaffoldGenome(scaffold_type="cot", temperature=0.7,
                          sub_lm="qwen3-coder-next", system_prompt_id=0)


@pytest.fixture
def all_complex_genome() -> ScaffoldGenome:
    return ScaffoldGenome(scaffold_type="cot_reflect", temperature=1.5,
                          sub_lm="kimi-k2.5", system_prompt_id=5)


@pytest.fixture
def smallest_genome() -> ScaffoldGenome:
    return ScaffoldGenome(scaffold_type="direct", temperature=0.0,
                          sub_lm="qwen3-coder-next", system_prompt_id=0)


# ── B1: Genome roundtrip + protocol conformance ─────────────────────────────

def test_genome_satisfies_protocol(default_genome: ScaffoldGenome) -> None:
    assert isinstance(default_genome, Genome)


def test_genome_roundtrip_default(default_genome: ScaffoldGenome) -> None:
    rebuilt = ScaffoldGenome.from_dict(default_genome.to_dict())
    assert rebuilt == default_genome
    assert rebuilt.arch_id == default_genome.arch_id


def test_genome_roundtrip_smallest(smallest_genome: ScaffoldGenome) -> None:
    assert ScaffoldGenome.from_dict(smallest_genome.to_dict()) == smallest_genome


def test_genome_roundtrip_all_complex(all_complex_genome: ScaffoldGenome) -> None:
    assert ScaffoldGenome.from_dict(all_complex_genome.to_dict()) == all_complex_genome


def test_genome_to_dict_is_json_serializable(default_genome: ScaffoldGenome) -> None:
    json.dumps(default_genome.to_dict())  # must not raise


def test_arch_id_is_deterministic(default_genome: ScaffoldGenome) -> None:
    assert default_genome.arch_id == default_genome.arch_id
    assert ScaffoldGenome.from_dict(default_genome.to_dict()).arch_id == default_genome.arch_id


def test_arch_id_differs_for_different_genomes(default_genome, smallest_genome) -> None:
    assert default_genome.arch_id != smallest_genome.arch_id


def test_genome_is_immutable(default_genome: ScaffoldGenome) -> None:
    with pytest.raises(Exception):
        default_genome.scaffold_type = "direct"  # type: ignore[misc]


# ── B2: Mutator ──────────────────────────────────────────────────────────────

def test_mutator_satisfies_protocol() -> None:
    assert isinstance(ScaffoldMutator(), Mutator)


def test_mutator_returns_new_object(default_genome: ScaffoldGenome) -> None:
    out = ScaffoldMutator(rng=random.Random(0)).mutate(default_genome)
    assert id(out) != id(default_genome)
    assert isinstance(out, ScaffoldGenome)


def test_mutator_changes_arch_id_most_of_the_time(default_genome) -> None:
    m = ScaffoldMutator(rng=random.Random(42))
    changed = sum(1 for _ in range(50) if m.mutate(default_genome).arch_id != default_genome.arch_id)
    assert changed >= 40, f"only {changed}/50 mutations changed arch_id"


def test_mutator_keeps_fields_in_range(default_genome) -> None:
    m = ScaffoldMutator(rng=random.Random(1))
    g = default_genome
    for _ in range(100):
        g = m.mutate(g)
        assert 0.0 <= g.temperature <= 1.5
        assert 0 <= g.system_prompt_id <= 5
        assert g.scaffold_type in SCAFFOLD_COST
        assert g.sub_lm in {"qwen3-coder-next", "qwen3-coder-plus", "glm-5", "kimi-k2.5"}


# ── B3: Behavior fn ──────────────────────────────────────────────────────────

def test_behavior_fn_returns_4d_tuple(default_genome) -> None:
    b = scaffold_behavior_simple(default_genome)
    assert isinstance(b, tuple) and len(b) == 4
    assert all(isinstance(x, float) for x in b)


def test_behavior_fn_in_unit_cube_over_random_genomes() -> None:
    rng = random.Random(0)
    for _ in range(50):
        g = random_scaffold_genome(rng=rng)
        b = scaffold_behavior_simple(g)
        assert all(0.0 <= x <= 1.0 for x in b), f"out of range: {b}"


def test_behavior_fn_deterministic(default_genome) -> None:
    assert scaffold_behavior_simple(default_genome) == scaffold_behavior_simple(default_genome)


def test_behavior_smallest_zero_complexity_zero_temp(smallest_genome) -> None:
    b = scaffold_behavior_simple(smallest_genome)
    assert b[0] == 0.0  # direct → complexity 1 → normalized 0
    assert b[1] == 0.0  # T=0 → 0


# ── B6-equivalent: make_scaffold ─────────────────────────────────────────────

def test_make_scaffold_returns_callable(default_genome) -> None:
    fake_lm = MagicMock()
    fake_lm.kwargs = {}  # dspy.LM-like attribute access
    s = make_scaffold(default_genome, lm=fake_lm)
    assert callable(s)


def test_make_scaffold_for_every_type(default_genome) -> None:
    fake_lm = MagicMock()
    for st in SCAFFOLD_COST:
        g = default_genome.model_copy(update={"scaffold_type": st})
        assert callable(make_scaffold(g, lm=fake_lm))


# ── B4: Fitness ──────────────────────────────────────────────────────────────

def _bench_with_grade(grade_fn) -> BenchmarkSpec:
    return BenchmarkSpec(name="t", problems=[
        {"id": "p1", "question": "q1", "gold": "1"},
        {"id": "p2", "question": "q2", "gold": "2"},
    ], grade=grade_fn)


def test_fitness_returns_fitness_result() -> None:
    bench = _bench_with_grade(lambda r, g: True)
    with patch("nagme.integrations.scaffold_search.make_scaffold",
               return_value=lambda q: "anything"):
        fit = benchmark_fitness(bench, num_problems=2)
        result = fit(ScaffoldGenome(scaffold_type="direct", temperature=0.0,
                                    sub_lm="qwen3-coder-next", system_prompt_id=0))
    assert isinstance(result, FitnessResult)
    assert result.score == 1.0


def test_fitness_zero_when_always_wrong() -> None:
    bench = _bench_with_grade(lambda r, g: False)
    with patch("nagme.integrations.scaffold_search.make_scaffold",
               return_value=lambda q: "anything"):
        fit = benchmark_fitness(bench, num_problems=2)
        result = fit(ScaffoldGenome(scaffold_type="direct", temperature=0.0,
                                    sub_lm="qwen3-coder-next", system_prompt_id=0))
    assert result.score == 0.0


def test_fitness_never_raises_on_scaffold_crash() -> None:
    bench = _bench_with_grade(lambda r, g: False)

    def crashing_scaffold(_g, **_):
        def boom(_q):
            raise RuntimeError("scaffold crashed")
        return boom

    with patch("nagme.integrations.scaffold_search.make_scaffold", side_effect=crashing_scaffold):
        fit = benchmark_fitness(bench, num_problems=2)
        result = fit(ScaffoldGenome(scaffold_type="direct", temperature=0.0,
                                    sub_lm="qwen3-coder-next", system_prompt_id=0))
    assert isinstance(result, FitnessResult)
    assert result.score == 0.0  # answer becomes "" → grade returns False


def test_fitness_metadata_includes_expected_calls() -> None:
    bench = _bench_with_grade(lambda r, g: True)
    with patch("nagme.integrations.scaffold_search.make_scaffold",
               return_value=lambda q: "x"):
        fit = benchmark_fitness(bench, num_problems=2)
        g = ScaffoldGenome(scaffold_type="cot_reflect", temperature=0.0,
                           sub_lm="qwen3-coder-next", system_prompt_id=0)
        result = fit(g)
    assert result.metadata["expected_calls"] == SCAFFOLD_COST["cot_reflect"] * 2


# ── Demo benchmark ───────────────────────────────────────────────────────────

def test_demo_benchmark_has_problems() -> None:
    b = make_demo_benchmark()
    assert len(b.problems) >= 6


def test_demo_benchmark_has_multiple_categories() -> None:
    b = make_demo_benchmark()
    cats = {p["category"] for p in b.problems}
    assert len(cats) >= 2


def test_demo_grade_correct_format() -> None:
    b = make_demo_benchmark()
    p = b.problems[0]
    assert b.grade(f"... blah ...\nsolution = {p['gold']}", p["gold"])


def test_demo_grade_with_surrounding_text() -> None:
    b = make_demo_benchmark()
    p = b.problems[0]
    assert b.grade(f"the answer is\nsolution = {p['gold']}\nyay", p["gold"])


def test_demo_grade_incorrect() -> None:
    b = make_demo_benchmark()
    p = b.problems[0]
    assert not b.grade("solution = 12345", p["gold"])


def test_demo_grade_rejects_bare_number() -> None:
    b = make_demo_benchmark()
    p = b.problems[0]
    assert not b.grade(f"the answer is {p['gold']}", p["gold"])


# ── Templates ────────────────────────────────────────────────────────────────

def test_prompt_templates_count() -> None:
    assert len(SCAFFOLD_PROMPT_TEMPLATES) == 6


def test_prompt_templates_all_non_empty() -> None:
    assert all(t.strip() for t in SCAFFOLD_PROMPT_TEMPLATES)


def test_repl_baseline_template_is_present() -> None:
    """Index 5 should reference Python / REPL style."""
    assert "python" in SCAFFOLD_PROMPT_TEMPLATES[5].lower()


# ── Random sampler ───────────────────────────────────────────────────────────

def test_random_genome_valid() -> None:
    rng = random.Random(0)
    for _ in range(50):
        g = random_scaffold_genome(rng=rng)
        assert isinstance(g, ScaffoldGenome)


def test_random_genome_roundtrip() -> None:
    rng = random.Random(1)
    for _ in range(20):
        g = random_scaffold_genome(rng=rng)
        assert ScaffoldGenome.from_dict(g.to_dict()) == g
