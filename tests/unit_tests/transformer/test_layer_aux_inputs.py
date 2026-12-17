# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""AuxInputs construction, scoping, and activation checkpoint replay."""

from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils._pytree import tree_flatten, tree_unflatten

from megatron.core import tensor_parallel
from megatron.core.models.hybrid.hybrid_block import HybridStack, HybridStackSubmodules
from megatron.core.models.hybrid.hybrid_layer_allocation import validate_segment_layers
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.recompute import (
    _pack_checkpoint_inputs,
    _unpack_checkpoint_inputs,
    checkpointed_forward,
)
from megatron.core.transformer.layer_interface import (
    AuxInputs,
    CPLayoutInputs,
    LayerAuxOutputs,
    RecomputeInputs,
    RotaryInputs,
)
from megatron.core.transformer.transformer_config import TransformerConfig


def test_aux_inputs_schema_and_replay():
    rope = torch.ones(1)
    inputs = AuxInputs(rotary=RotaryInputs(pos_emb=(None, rope)))
    with pytest.raises(FrozenInstanceError):
        inputs.rotary.pos_emb = None
    with pytest.raises(TypeError, match="pos_embedding"):
        RotaryInputs(pos_embedding=rope)
    variant = replace(inputs, padding_mask=rope)
    assert inputs.padding_mask is None
    leaves, spec = tree_flatten(variant)
    restored = tree_unflatten(leaves, spec)
    assert restored.rotary.pos_emb[1] is rope
    assert restored.padding_mask is rope


@pytest.mark.parametrize("kind", ["none", "single", "local", "global", "both"])
def test_checkpoint_aux_inputs_round_trip(kind):
    local, global_ = torch.randn(2), torch.randn(2)
    rope = {
        "none": None,
        "single": global_,
        "local": (local, None),
        "global": (None, global_),
        "both": (local, global_),
    }[kind]
    inputs = AuxInputs(
        attention_mask=torch.ones(2),
        context=torch.randn(2),
        context_mask=torch.zeros(2),
        rotary=RotaryInputs(pos_emb=rope),
        cp_layout=CPLayoutInputs(plan=object()),
        recompute=RecomputeInputs(residual_stream_plan=(object(),)),
        padding_mask=torch.ones(2),
        input_ids=torch.arange(2),
    )
    metadata, tensors = _pack_checkpoint_inputs(inputs)
    assert metadata.rotary.pos_emb is None
    # Match TransformerBlock's fixed local and global slots even for a single embedding.
    assert len(tensors) == 7
    if kind == "single":
        assert tensors[3] is None and tensors[4] is global_
    assert all(t is None or isinstance(t, torch.Tensor) for t in tensors)
    restored = _unpack_checkpoint_inputs(
        metadata,
        tuple(t.clone() if t is not None else None for t in tensors),
        is_dual_rope=isinstance(rope, tuple),
    )
    for field in ("attention_mask", "context", "context_mask", "padding_mask", "input_ids"):
        assert getattr(metadata, field) is None
        assert getattr(restored, field) is not getattr(inputs, field)
        torch.testing.assert_close(getattr(restored, field), getattr(inputs, field))
    torch.testing.assert_close(restored.rotary.pos_emb, rope)
    assert restored.cp_layout is inputs.cp_layout
    assert restored.recompute is inputs.recompute


def test_checkpoint_rejects_mixed_input_conventions():
    with pytest.raises(TypeError, match="either aux_inputs or flat checkpoint arguments"):
        checkpointed_forward(
            nn.Module(), torch.ones(2), attention_mask=torch.ones(2), aux_inputs=AuxInputs()
        )


class _RecordingLayer(nn.Module):
    def __init__(self, layer_number, **kwargs):
        super().__init__()
        self.layer_number = layer_number
        self.calls = []

    def forward_interface(self, hidden_states, aux_inputs):
        self.calls.append(aux_inputs)
        return hidden_states, LayerAuxOutputs()


@pytest.fixture
def recording_stack(monkeypatch):
    def checkpoint(function, _distribute_saved_activations, *args, tp_group=None):
        function(*args)
        # Replay with fresh tensors to catch references to the original bundle.
        return function(*(arg.clone() if isinstance(arg, torch.Tensor) else arg for arg in args))

    monkeypatch.setattr(tensor_parallel, "checkpoint", checkpoint)

    def build(method, *, chunkwise=False):
        config = TransformerConfig(
            num_layers=3,
            hidden_size=8,
            num_attention_heads=2,
            use_cpu_initialization=True,
            recompute_granularity="full" if method else None,
            recompute_method=method,
            recompute_num_layers=3 if method else None,
        )
        layers = validate_segment_layers("MMM", config)
        if chunkwise:
            layers[1].linear_cp_mode = "chunkwise"
        group = SimpleNamespace(size=lambda: 1, rank=lambda: 0)
        return HybridStack(
            config=config,
            submodules=HybridStackSubmodules(mamba_layer=_RecordingLayer),
            layer_config_list=layers,
            post_process=False,
            post_layer_norm=False,
            pg_collection=SimpleNamespace(pp=group, tp=group, cp=group, tp_cp=group),
        )

    return build


@pytest.mark.parametrize("method", [None, "uniform"])
def test_stack_shares_one_bundle_per_forward_and_replay(recording_stack, method):
    stack = recording_stack(method)
    rope = torch.randn(4, 1, 1, 4)
    inputs = AuxInputs(
        attention_mask=torch.zeros(2, 1, 4, 4, dtype=torch.bool),
        padding_mask=torch.zeros(2, 4, dtype=torch.bool),
        rotary=RotaryInputs(pos_emb=(None, rope)),
        input_ids=torch.arange(8).reshape(2, 4),
    )
    stack.forward_interface(torch.randn(4, 2, 8, requires_grad=True), inputs)

    calls = stack.layers[0].calls
    assert len(calls) == (2 if method else 1)
    for layer in stack.layers[1:]:
        assert all(a is b for a, b in zip(calls, layer.calls, strict=True))
    assert calls[0].input_ids is inputs.input_ids
    assert calls[0].rotary.pos_emb[1] is rope
    if method:
        for field in ("input_ids", "attention_mask", "padding_mask"):
            restored = getattr(calls[1], field)
            assert restored is not getattr(inputs, field)
            torch.testing.assert_close(restored, getattr(inputs, field))
        local, restored = calls[1].rotary.pos_emb
        assert local is None and restored is not rope
        torch.testing.assert_close(restored, rope)


@pytest.mark.parametrize("method", [None, "uniform", "block"])
def test_stack_limits_packed_metadata_to_chunkwise_layers(recording_stack, monkeypatch, method):
    stack = recording_stack(method, chunkwise=True)
    stack.cp_group = SimpleNamespace(size=lambda: 2, rank=lambda: 0)
    metadata = object()
    monkeypatch.setattr(
        "megatron.core.models.hybrid.hybrid_block.build_packed_sequence_cp_metadata",
        lambda *args, **kwargs: metadata,
    )
    packed = PackedSeqParams(seq_idx=torch.zeros(8, dtype=torch.int32))
    stack.forward_interface(
        torch.randn(4, 2, 8, requires_grad=True), AuxInputs(packed_seq_params=packed)
    )
    for layer, expected in zip(stack.layers, (None, metadata, None), strict=True):
        assert len(layer.calls) == (2 if method else 1)
        assert all(inputs.packed_sequence_cp_metadata is expected for inputs in layer.calls)
