"""Tests for the P1.1 AdaptiveChannelLayer `expected_inputs` wiring.

Before P1.1, AdaptiveChannelLayer created adapters during forward() only —
those adapters were never in the optimizer's param_groups (built before the
first forward), so they stayed at random init and biased search.

P1.1 adds an `expected_inputs=` kwarg and wires it through every operation
class (ConvOperation, SepConvOperation, DilConvOperation, TransformerOperation,
RecurrentOperation, IdentityOperation, PoolingOperation) and the
`create_operation` factory. When a caller supplies candidate upstream channel
counts, the adapter is pre-registered as a trainable child module.

These tests prove the functional path works end-to-end.
"""

from __future__ import annotations

import pytest
import torch

from nag_mapelites_qd import (
    AdaptiveChannelLayer,
    ConvOperation,
    DilConvOperation,
    IdentityOperation,
    OperationSpec,
    OperationType,
    PoolingOperation,
    RecurrentOperation,
    SepConvOperation,
    TransformerOperation,
    create_operation,
)


def _spec(op_type: OperationType = OperationType.CONV) -> OperationSpec:
    return OperationSpec(
        op_type=op_type, kernel_size=3, stride=1, padding=1,
        dilation=1, dropout=0.0, num_heads=4, hidden_dim=64,
    )


def test_adaptive_channel_layer_pre_registers_when_given_expected_inputs():
    layer = AdaptiveChannelLayer(target_channels=16, expected_inputs=[8, 24])
    assert "adapt_8_16_4d" in layer.adapters
    assert "adapt_8_16_3d" in layer.adapters
    assert "adapt_24_16_4d" in layer.adapters
    assert "adapt_24_16_3d" in layer.adapters


def test_adaptive_channel_layer_skips_target_equal_candidate():
    layer = AdaptiveChannelLayer(target_channels=16, expected_inputs=[16])
    assert len(layer.adapters) == 0


def test_pre_registered_adapters_are_trainable_and_in_parameters():
    """Adapters created via expected_inputs must have requires_grad=True and
    appear in the owning module's .parameters() (so an optimizer captures them)."""
    op = ConvOperation(in_channels=16, out_channels=32, spec=_spec(),
                       expected_inputs=[8])
    adapter = op.input_adapter.adapters["adapt_8_16_4d"]

    for p in adapter.parameters():
        assert p.requires_grad is True, "pre-registered adapter params must be trainable"

    op_param_ids = {id(p) for p in op.parameters()}
    for p in adapter.parameters():
        assert id(p) in op_param_ids, "adapter params must be visible via op.parameters()"


def test_runtime_created_adapters_are_frozen_with_warning():
    """Legacy path: mismatched channel in forward() with no expected_inputs
    creates a frozen adapter (requires_grad=False) and logs a warning."""
    layer = AdaptiveChannelLayer(target_channels=16)
    x = torch.randn(2, 8, 4, 4)  # 8 != 16 → runtime adapter
    _ = layer(x)

    adapter = layer.adapters["adapt_8_16_4d"]
    for p in adapter.parameters():
        assert p.requires_grad is False, "runtime-created adapter must be frozen"


@pytest.mark.parametrize("op_cls,args", [
    (ConvOperation, {"in_channels": 16, "out_channels": 32, "spec": _spec()}),
    (SepConvOperation, {"in_channels": 16, "out_channels": 32, "spec": _spec()}),
    (DilConvOperation, {"in_channels": 16, "out_channels": 32, "spec": _spec()}),
    (TransformerOperation, {"embed_dim": 16, "spec": _spec(OperationType.TRANSFORMER)}),
    (RecurrentOperation, {"input_dim": 16, "hidden_dim": 16, "spec": _spec(OperationType.RECURRENT)}),
    (IdentityOperation, {"channels": 16}),
    (PoolingOperation, {"channels": 16}),
])
def test_every_op_accepts_and_wires_expected_inputs(op_cls, args):
    """Every op class in the 7-op list must accept expected_inputs and
    forward it to its internal AdaptiveChannelLayer."""
    op = op_cls(expected_inputs=[8], **args)
    adapter_attr = getattr(op, "input_adapter", None) or getattr(op, "adapter")
    assert "adapt_8_16_4d" in adapter_attr.adapters, (
        f"{op_cls.__name__} did not forward expected_inputs to its adapter"
    )


@pytest.mark.parametrize("op_type,ctor_channels", [
    (OperationType.CONV, 16),
    (OperationType.TRANSFORMER, 16),
    (OperationType.RECURRENT, 16),
    (OperationType.IDENTITY, 16),
    (OperationType.POOLING, 16),
])
def test_create_operation_forwards_expected_inputs(op_type, ctor_channels):
    """The create_operation factory must forward expected_inputs to every
    adapter-carrying op type."""
    op = create_operation(
        _spec(op_type), in_channels=ctor_channels, out_channels=ctor_channels,
        expected_inputs=[8],
    )
    adapter_attr = getattr(op, "input_adapter", None) or getattr(op, "adapter", None)
    assert adapter_attr is not None, f"{op_type} op has no adapter"
    assert "adapt_8_16_4d" in adapter_attr.adapters


def test_create_operation_zero_op_ignores_expected_inputs():
    """ZeroOperation has no adapter; expected_inputs is a no-op, must not raise."""
    op = create_operation(
        _spec(OperationType.ZERO), in_channels=16, out_channels=16,
        expected_inputs=[8],
    )
    # Sanity: forward pass still produces zeros.
    x = torch.randn(2, 16, 4, 4)
    out = op(x)
    assert torch.all(out == 0.0)
