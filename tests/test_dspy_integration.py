"""DSPy integration smoke tests (P4.5).

Boundaries B7 (DSPyMutator) + B8 (PaperSeeder, BehaviorSpaceDiscoverer).
Skips entire module if dspy not installed. Uses mocked dspy.Predict /
dspy.RLM responses to test schema-validation + fallback paths without
requiring a configured LM.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

dspy = pytest.importorskip("dspy")

from nagme.integrations.dspy_behavior_discovery import (  # noqa: E402
    BehaviorDimSpec,
    OPERATOR_REGISTRY,
    make_behavior_fn_from_specs,
)
from nagme.integrations.dspy_mutator import DSPyMutator, MutationProposal  # noqa: E402
from nagme.integrations.dspy_seeder import PaperSeeder, SeededGenome  # noqa: E402
from nagme.integrations.openmythos import (  # noqa: E402
    LockedDims,
    MythosGenome,
    MythosMutator,
)


# ── B7: DSPyMutator schema validation + fallback ────────────────────────────

def test_mutation_proposal_roundtrip() -> None:
    p = MutationProposal(field_name="n_experts", new_value=16, rationale="explore")
    rebuilt = MutationProposal.model_validate_json(p.model_dump_json())
    assert rebuilt == p


def _make_mutator_with_mock_response(response_str: str) -> DSPyMutator:
    fallback = MythosMutator()
    m = DSPyMutator(genome_cls=MythosGenome, fallback=fallback)
    m._predict = MagicMock(return_value=MagicMock(proposal=response_str))
    return m


def test_dspy_mutator_falls_back_on_invalid_json() -> None:
    g = MythosGenome.default()
    m = _make_mutator_with_mock_response("not-json{")
    out = m.mutate(g)
    assert isinstance(out, MythosGenome)


def test_dspy_mutator_falls_back_on_unknown_field() -> None:
    g = MythosGenome.default()
    m = _make_mutator_with_mock_response(
        '{"field_name": "nonexistent_field", "new_value": 7, "rationale": ""}'
    )
    out = m.mutate(g)
    assert isinstance(out, MythosGenome)


def test_dspy_mutator_falls_back_on_out_of_range_value() -> None:
    g = MythosGenome.default()
    m = _make_mutator_with_mock_response(
        '{"field_name": "n_experts", "new_value": 999, "rationale": ""}'  # >128 max
    )
    out = m.mutate(g)
    assert isinstance(out, MythosGenome)
    assert out.n_experts <= 128


def test_dspy_mutator_applies_valid_proposal() -> None:
    g = MythosGenome.default(locked=LockedDims(dim=32, n_heads=4, n_kv_heads=2))
    m = _make_mutator_with_mock_response(
        '{"field_name": "lora_rank", "new_value": 32, "rationale": "test"}'
    )
    out = m.mutate(g)
    assert out.lora_rank == 32


def test_dspy_mutator_records_history() -> None:
    m = DSPyMutator(genome_cls=MythosGenome, fallback=MythosMutator())
    m.record_outcome("n_experts", 0.05)
    m.record_outcome("expert_dim", -0.02)
    assert len(m.history) == 2
    assert m.history[0]["delta"] == 0.05


# ── B8: PaperSeeder ─────────────────────────────────────────────────────────

def test_seeded_genome_roundtrip() -> None:
    s = SeededGenome(genome={"k": "v"}, citation="Table 1", confidence=0.9)
    rebuilt = SeededGenome.model_validate_json(s.model_dump_json())
    assert rebuilt == s


def test_paper_seeder_drops_invalid_genomes(monkeypatch: pytest.MonkeyPatch) -> None:
    seeder = PaperSeeder(genome_cls=MythosGenome)
    raw = '''[
        {"genome": {"prelude_layers": 999, "coda_layers": 1, "max_loop_iters": 1,
                    "n_experts": 4, "n_experts_per_tok": 1, "expert_dim": 128,
                    "lora_rank": 1, "n_shared_experts": 0, "attn_type": "gqa",
                    "locked": {"vocab_size": 256, "dim": 32, "n_heads": 4, "n_kv_heads": 2,
                               "max_seq_len": 64}}, "citation": "bad"},
        {"genome": {"prelude_layers": 2, "coda_layers": 2, "max_loop_iters": 2,
                    "n_experts": 8, "n_experts_per_tok": 2, "expert_dim": 256,
                    "lora_rank": 4, "n_shared_experts": 1, "attn_type": "mla",
                    "locked": {"vocab_size": 256, "dim": 32, "n_heads": 4, "n_kv_heads": 2,
                               "max_seq_len": 64}}, "citation": "good"}
    ]'''
    seeder._rlm = MagicMock(return_value=MagicMock(extracted=raw))
    genomes = seeder.extract("dummy paper text")
    assert len(genomes) == 1
    assert genomes[0].attn_type == "mla"


def test_paper_seeder_handles_malformed_json() -> None:
    seeder = PaperSeeder(genome_cls=MythosGenome)
    seeder._rlm = MagicMock(return_value=MagicMock(extracted="not json"))
    assert seeder.extract("dummy") == []


# ── BehaviorDimSpec compile + safety ────────────────────────────────────────

def test_behavior_dim_spec_compile_and_call() -> None:
    specs = [
        BehaviorDimSpec(
            name="depth", operator="normalize", field_path="prelude_layers",
            params={"lo": 1, "hi": 8},
        ),
        BehaviorDimSpec(
            name="attn", operator="binary_eq", field_path="attn_type",
            params={"target": "mla"},
        ),
    ]
    fn = make_behavior_fn_from_specs(specs)
    g = MythosGenome.default()
    out = fn(g)
    assert len(out) == 2
    assert all(0.0 <= x <= 1.0 for x in out)


def test_behavior_dim_spec_unknown_operator_raises() -> None:
    specs = [BehaviorDimSpec(name="x", operator="rm_rf_sandbox", field_path="prelude_layers")]
    with pytest.raises(ValueError):
        make_behavior_fn_from_specs(specs)


def test_operator_registry_does_not_eval_arbitrary_python() -> None:
    """Safety: the registry contains only pre-defined safe operators."""
    safe_ops = {"normalize", "log_normalize", "ratio", "binary_eq"}
    assert set(OPERATOR_REGISTRY.keys()) == safe_ops
