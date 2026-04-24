"""Unit tests for nagme.integrations.dspy_mutator (boundary B7).

Uses FakeLM + monkey-patched `_predict` so no real LM calls are made.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

dspy = pytest.importorskip("dspy")

from nagme.integrations.dspy_mutator import DSPyMutator, MutationProposal  # noqa: E402
from nagme.integrations.openmythos import (  # noqa: E402
    LockedDims,
    MythosGenome,
    MythosMutator,
)
from tests.fixtures.fake_lm import FakeLM  # noqa: E402


def _make_mutator(response: str) -> DSPyMutator:
    m = DSPyMutator(genome_cls=MythosGenome, fallback=MythosMutator())
    m._predict = MagicMock(return_value=MagicMock(proposal=response))
    return m


def test_mutate_returns_valid_genome_on_lm_success() -> None:
    g = MythosGenome.default(locked=LockedDims(dim=32, n_heads=4, n_kv_heads=2))
    m = _make_mutator('{"field_name": "lora_rank", "new_value": 16, "rationale": "r"}')
    out = m.mutate(g)
    assert isinstance(out, MythosGenome)
    assert out.lora_rank == 16
    # Unrelated fields preserved
    assert out.n_experts == g.n_experts
    assert out.attn_type == g.attn_type


def test_mutate_falls_back_on_lm_json_error() -> None:
    g = MythosGenome.default()
    m = _make_mutator("this-is-not-json")
    out = m.mutate(g)
    assert isinstance(out, MythosGenome)


def test_mutate_falls_back_on_unknown_field() -> None:
    g = MythosGenome.default()
    m = _make_mutator(
        '{"field_name": "no_such_field", "new_value": 1, "rationale": ""}'
    )
    out = m.mutate(g)
    assert isinstance(out, MythosGenome)


def test_mutate_falls_back_on_out_of_range_value() -> None:
    g = MythosGenome.default()
    m = _make_mutator(
        '{"field_name": "n_experts", "new_value": 99999, "rationale": ""}'
    )
    out = m.mutate(g)
    assert isinstance(out, MythosGenome)
    # Fallback preserves schema constraints (n_experts upper bound is 128)
    assert out.n_experts <= 128


def test_mutate_falls_back_when_predict_raises() -> None:
    """AttributeError from a crashed predict call is handled gracefully."""
    g = MythosGenome.default()
    m = DSPyMutator(genome_cls=MythosGenome, fallback=MythosMutator())
    failing = MagicMock()
    failing.return_value = object()  # no `.proposal` attribute -> AttributeError
    m._predict = failing
    out = m.mutate(g)
    assert isinstance(out, MythosGenome)


def test_record_outcome_trims_history() -> None:
    m = DSPyMutator(genome_cls=MythosGenome, fallback=MythosMutator(), max_history=2)
    for i in range(20):
        m.record_outcome(f"field_{i}", float(i))
    # trim policy: len > max_history * 4 => cut to last max_history
    assert len(m.history) <= m.max_history * 4
    assert m.history[-1]["field"] == "field_19"


def test_mutation_proposal_validates_required_fields() -> None:
    p = MutationProposal(field_name="lora_rank", new_value=8)
    rebuilt = MutationProposal.model_validate_json(p.model_dump_json())
    assert rebuilt.field_name == "lora_rank"
    assert rebuilt.new_value == 8


def test_mutator_accepts_fake_lm_without_real_calls() -> None:
    """Constructor path with an LM argument should not invoke the LM."""
    lm = FakeLM(responses=["unused"])
    m = DSPyMutator(genome_cls=MythosGenome, fallback=MythosMutator(), lm=lm)
    assert m._predict is not None
    assert lm.call_log == []
