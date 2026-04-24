"""Unit tests for nagme.integrations.dspy_seeder (boundary B8)."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

dspy = pytest.importorskip("dspy")

from nagme.integrations.dspy_seeder import PaperSeeder, SeededGenome  # noqa: E402
from nagme.integrations.openmythos import MythosGenome  # noqa: E402


def _valid_genome_dict() -> dict:
    return {
        "prelude_layers": 2, "coda_layers": 2, "max_loop_iters": 2,
        "n_experts": 8, "n_experts_per_tok": 2, "expert_dim": 256,
        "lora_rank": 4, "n_shared_experts": 1, "attn_type": "mla",
        "locked": {
            "vocab_size": 256, "dim": 32, "n_heads": 4,
            "n_kv_heads": 2, "max_seq_len": 64,
        },
    }


def _seeder_with_response(response_str: str) -> PaperSeeder:
    seeder = PaperSeeder(genome_cls=MythosGenome)
    seeder._rlm = MagicMock(return_value=MagicMock(extracted=response_str))
    return seeder


def test_seeder_parses_candidate_list_from_lm_output() -> None:
    raw = f'[{{"genome": {_valid_genome_dict()}, "citation": "Table 1"}}]'.replace(
        "'", '"'
    )
    seeder = _seeder_with_response(raw)
    genomes = seeder.extract("paper")
    assert len(genomes) == 1
    assert isinstance(genomes[0], MythosGenome)
    assert genomes[0].attn_type == "mla"


def test_seeder_rejects_malformed_candidates() -> None:
    good = _valid_genome_dict()
    bad = dict(good)
    bad["prelude_layers"] = 999  # out of range
    import json

    raw = json.dumps(
        [
            {"genome": bad, "citation": "bad row"},
            {"genome": good, "citation": "good row"},
        ]
    )
    seeder = _seeder_with_response(raw)
    genomes = seeder.extract("paper")
    assert len(genomes) == 1
    assert genomes[0].prelude_layers == good["prelude_layers"]


def test_seeder_returns_empty_on_all_rejected() -> None:
    import json

    bad = dict(_valid_genome_dict())
    bad["attn_type"] = "not-a-valid-type"
    raw = json.dumps([{"genome": bad, "citation": "x"}])
    seeder = _seeder_with_response(raw)
    assert seeder.extract("paper") == []


def test_seeder_returns_empty_on_malformed_json() -> None:
    seeder = _seeder_with_response("{not json")
    assert seeder.extract("paper") == []


def test_seeded_genome_roundtrip() -> None:
    s = SeededGenome(genome={"k": "v"}, citation="Table 1", confidence=0.9)
    rebuilt = SeededGenome.model_validate_json(s.model_dump_json())
    assert rebuilt == s


def test_seed_archive_dedupes_by_arch_id() -> None:
    import json

    raw = json.dumps(
        [
            {"genome": _valid_genome_dict(), "citation": "paper A"},
            {"genome": _valid_genome_dict(), "citation": "paper B"},
        ]
    )
    seeder = _seeder_with_response(raw)
    out = seeder.seed_archive(["p1", "p2"])
    # Two papers each emit the same genome; dedupe via arch_id -> 1 result.
    assert len(out) == 1
