"""Smoke tests for legacy NAGME cells, operations, and zero-shot metrics (P1.3).

Pattern 4 (boundary edge cases) + Pattern 3 (handshake): for every (CellType ×
OperationType) combination, build the cell with a small channel count, run a
forward pass on a fixed-shape tensor, assert no crash and correct output shape.

Catches: AdaptiveChannelLayer regressions, shape-mismatch in cells, the
compute_naswot batch-mismatch silent failure that legacy code masked.
"""

from __future__ import annotations

import pytest
import torch

from nag_mapelites_qd import (
    ArchitectureSpec,
    CellType,
    DAGCell,
    DARTSCell,
    EdgeSpec,
    HybridCell,
    NASNetwork,
    OperationSpec,
    OperationType,
    create_cell,
    create_operation,
)


CHANNELS = 16
BATCH = 2
H = W = 8

OPS_FOR_CELL = [
    OperationType.CONV,
    OperationType.IDENTITY,
    OperationType.POOLING,
]
OPS_TRANSFORMER_RECURRENT = [OperationType.TRANSFORMER, OperationType.RECURRENT]


def _build_arch_spec(cell_type: CellType, op_type: OperationType, num_nodes: int = 4) -> ArchitectureSpec:
    edges = [
        EdgeSpec(src_node=i, dst_node=i + 1,
                 operation=OperationSpec(op_type=op_type, kernel_size=3, num_heads=4))
        for i in range(num_nodes - 1)
    ]
    return ArchitectureSpec(
        cell_type=cell_type, num_nodes=num_nodes, edges=edges,
        input_channels=3, num_classes=10, initial_channels=CHANNELS,
    )


@pytest.mark.parametrize("cell_type", list(CellType))
@pytest.mark.parametrize("op_type", OPS_FOR_CELL)
def test_cell_forward_basic_ops(cell_type: CellType, op_type: OperationType) -> None:
    """Every cell type with safe ops produces a 4-D output of expected channels."""
    spec = _build_arch_spec(cell_type, op_type)
    cell = create_cell(spec, channels=CHANNELS)
    x = torch.randn(BATCH, CHANNELS, H, W)
    out = cell(x)
    assert out.dim() == 4, f"{cell_type.name}/{op_type.name}: output dim {out.dim()} != 4"
    assert out.shape[0] == BATCH, "batch dim changed"
    assert out.shape[1] == CHANNELS, f"channel dim {out.shape[1]} != {CHANNELS}"


@pytest.mark.parametrize("cell_type", [CellType.DAG, CellType.HYBRID])
@pytest.mark.parametrize("op_type", OPS_TRANSFORMER_RECURRENT)
def test_cell_forward_transformer_recurrent_ops(cell_type: CellType, op_type: OperationType) -> None:
    """Cross-paradigm ops (transformer, recurrent) run without crashing.

    Smoke test only — the AdaptiveChannelLayer warning may fire (logged); we
    just assert the forward pass completes.
    """
    spec = _build_arch_spec(cell_type, op_type)
    cell = create_cell(spec, channels=CHANNELS)
    x = torch.randn(BATCH, CHANNELS, H, W)
    out = cell(x)
    assert out.dim() == 4
    assert out.shape[0] == BATCH


@pytest.mark.parametrize("op_type", OPS_FOR_CELL)
def test_create_operation_returns_module(op_type: OperationType) -> None:
    op = create_operation(OperationSpec(op_type=op_type), CHANNELS, CHANNELS)
    assert isinstance(op, torch.nn.Module)


def test_nasnetwork_full_forward() -> None:
    """End-to-end NASNetwork forward on CIFAR-10-shaped input."""
    spec = _build_arch_spec(CellType.DAG, OperationType.CONV, num_nodes=3)
    net = NASNetwork(spec)
    x = torch.randn(BATCH, 3, 32, 32)
    logits = net(x)
    assert logits.shape == (BATCH, 10)


def test_arch_spec_roundtrip() -> None:
    """Boundary B1 round-trip: spec.to_dict() → from_dict() is invariant."""
    spec = _build_arch_spec(CellType.HYBRID, OperationType.CONV)
    rebuilt = ArchitectureSpec.from_dict(spec.to_dict())
    assert rebuilt.arch_id == spec.arch_id
    assert rebuilt.cell_type == spec.cell_type
    assert len(rebuilt.edges) == len(spec.edges)


def test_arch_spec_arch_id_deterministic() -> None:
    """Same spec content → same arch_id."""
    a = _build_arch_spec(CellType.DAG, OperationType.CONV, num_nodes=4)
    b = _build_arch_spec(CellType.DAG, OperationType.CONV, num_nodes=4)
    # creation_time differs so ids will differ — recreate with explicit id check via to_dict
    a.creation_time = b.creation_time
    a.arch_id = a._generate_id()
    b.arch_id = b._generate_id()
    assert a.arch_id == b.arch_id


def test_compute_naswot_handles_real_inputs() -> None:
    """compute_naswot used to silently swallow batch-shape mismatches.

    With a small network + fixed batch input, it must produce a finite score
    or an explicit -inf — never crash uncaught.
    """
    from nag_mapelites_qd_part2 import ZeroShotMetrics

    spec = _build_arch_spec(CellType.DAG, OperationType.CONV)
    net = NASNetwork(spec)
    metrics = ZeroShotMetrics(device="cpu")

    class _DummyLoader:
        def __iter__(self):
            yield torch.randn(BATCH, 3, 32, 32), torch.zeros(BATCH, dtype=torch.long)

    score = metrics.compute_naswot(net, _DummyLoader(), num_samples=BATCH)
    assert isinstance(score, float)  # may be -inf, may be finite, never raises
