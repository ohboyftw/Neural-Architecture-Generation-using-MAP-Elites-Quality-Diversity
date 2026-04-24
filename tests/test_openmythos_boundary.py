"""OpenMythos contract-boundary smoke tests (P3.2).

Boundary B6 from DESIGN.md. Skips the entire module if open_mythos isn't
installed — pin a commit via `pip install git+https://github.com/kyegomez/OpenMythos.git@<sha>`.
"""

from __future__ import annotations

import math
import random as _r

import pytest

from nagme.integrations.openmythos import (
    EXPERT_DIM_RANGE,
    LockedDims,
    MythosGenome,
    MythosMutator,
    N_EXPERTS_RANGE,
    PRELUDE_LAYERS_RANGE,
    mythos_behavior_fast,
    random_mythos_genome,
)

open_mythos = pytest.importorskip("open_mythos.main")


@pytest.fixture
def cpu_locked() -> LockedDims:
    return LockedDims(vocab_size=512, dim=32, n_heads=4, n_kv_heads=2, max_seq_len=64)


# ── B6: MythosGenome ↔ MythosConfig round-trip ──────────────────────────────

def test_genome_to_config_preserves_mutable_fields(cpu_locked: LockedDims) -> None:
    g = MythosGenome.default(locked=cpu_locked)
    cfg = g.to_config()
    rebuilt = MythosGenome.from_config(cfg)
    assert rebuilt == g


def test_config_roundtrip_preserves_locked_dims(cpu_locked: LockedDims) -> None:
    g = MythosGenome.default(locked=cpu_locked)
    cfg = g.to_config()
    assert cfg.dim == cpu_locked.dim
    assert cfg.n_heads == cpu_locked.n_heads
    assert cfg.vocab_size == cpu_locked.vocab_size


# ── B6 handshake: OpenMythos can instantiate the produced config ────────────

def test_openmythos_instantiates_from_default_genome(cpu_locked: LockedDims) -> None:
    g = MythosGenome.default(locked=cpu_locked)
    cfg = g.to_config()
    model = open_mythos.OpenMythos(cfg)  # must not raise
    assert sum(p.numel() for p in model.parameters()) > 0


# ── Behavior dim invariants ─────────────────────────────────────────────────

def test_behavior_fast_4d_in_unit_cube(cpu_locked: LockedDims) -> None:
    rng = _r.Random(0)
    for _ in range(20):
        g = random_mythos_genome(rng=rng, locked=cpu_locked)
        b = mythos_behavior_fast(g)
        assert len(b) == 4
        assert all(0.0 <= x <= 1.0 for x in b), f"out of range: {b}"
        assert all(math.isfinite(x) for x in b)


# ── Mutator gated invariants (Pattern 4) ────────────────────────────────────

def test_mutator_never_violates_experts_per_tok_le_total(cpu_locked: LockedDims) -> None:
    rng = _r.Random(1)
    m = MythosMutator(rng=rng)
    g = MythosGenome.default(locked=cpu_locked)
    for _ in range(100):
        g = m.mutate(g)
        assert g.n_experts_per_tok <= g.n_experts


def test_mutator_keeps_fields_in_range(cpu_locked: LockedDims) -> None:
    """Pydantic Field constraints should reject out-of-range mutations."""
    rng = _r.Random(2)
    m = MythosMutator(rng=rng)
    g = MythosGenome.default(locked=cpu_locked)
    for _ in range(100):
        g = m.mutate(g)
        assert PRELUDE_LAYERS_RANGE[0] <= g.prelude_layers <= PRELUDE_LAYERS_RANGE[1]
        assert N_EXPERTS_RANGE[0] <= g.n_experts <= N_EXPERTS_RANGE[1]
        assert EXPERT_DIM_RANGE[0] <= g.expert_dim <= EXPERT_DIM_RANGE[1]


# ── LockedDims invariants ───────────────────────────────────────────────────

def test_locked_dims_rejects_indivisible_heads() -> None:
    with pytest.raises(ValueError):
        LockedDims(dim=33, n_heads=4)  # 33 % 4 != 0


def test_locked_dims_rejects_indivisible_kv_heads() -> None:
    with pytest.raises(ValueError):
        LockedDims(dim=32, n_heads=4, n_kv_heads=3)  # 4 % 3 != 0


# ── Edge cases (Pattern 4) ──────────────────────────────────────────────────

def test_smallest_genome_validates(cpu_locked: LockedDims) -> None:
    g = MythosGenome(
        prelude_layers=1, coda_layers=1, max_loop_iters=1,
        n_experts=4, n_experts_per_tok=1, expert_dim=128,
        lora_rank=1, n_shared_experts=0, attn_type="gqa",
        locked=cpu_locked,
    )
    assert g.arch_id


def test_attn_type_swap_does_not_break_behavior(cpu_locked: LockedDims) -> None:
    g_mla = MythosGenome.default(locked=cpu_locked).model_copy(update={"attn_type": "mla"})
    g_gqa = MythosGenome.default(locked=cpu_locked).model_copy(update={"attn_type": "gqa"})
    b_mla = mythos_behavior_fast(g_mla)
    b_gqa = mythos_behavior_fast(g_gqa)
    assert b_mla[3] == 1.0  # attn_binary
    assert b_gqa[3] == 0.0


def test_n_experts_per_tok_gt_n_experts_rejected(cpu_locked: LockedDims) -> None:
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        MythosGenome(
            prelude_layers=1, coda_layers=1, max_loop_iters=1,
            n_experts=4, n_experts_per_tok=8, expert_dim=128,
            lora_rank=1, n_shared_experts=0, attn_type="gqa",
            locked=cpu_locked,
        )
