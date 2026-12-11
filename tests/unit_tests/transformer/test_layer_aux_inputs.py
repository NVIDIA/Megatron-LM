# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Shared inputs and module call boundaries."""

from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils._pytree import tree_flatten, tree_unflatten

from megatron.core.recompute import checkpointed_forward
from megatron.core.transformer.attention import SelfAttention
from megatron.core.transformer.layer_interface import (
    AuxInputs,
    CPLayoutInputs,
    LayerInterface,
    RecomputeInputs,
    RotaryInputs,
    pack_layer_kwargs,
)
from megatron.core.transformer.transformer_layer import TransformerLayer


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


def test_flat_rotary_overrides_preserve_other_inputs():
    cos, sin, mask = torch.rand(3)
    original = RotaryInputs(cos=cos, sin=sin)
    kwargs = {"rotary_pos_cos": None, "attention_mask": mask}
    inputs = AuxInputs(**pack_layer_kwargs(kwargs, AuxInputs(rotary=original)))
    assert inputs.rotary.cos is None and inputs.rotary.sin is sin
    assert original.cos is cos and inputs.attention_mask is mask
    assert "rotary_pos_cos" in kwargs
    with pytest.raises(TypeError, match="either rotary or flat"):
        pack_layer_kwargs(dict(kwargs, rotary=original))


def test_flat_layout_and_recompute_overrides_preserve_the_plan():
    state, context, manager = object(), object(), object()
    base = AuxInputs(
        cp_layout=CPLayoutInputs(state=state),
        recompute=RecomputeInputs(residual_stream_plan=(context,), mhc_manager=manager),
    )
    mask = torch.ones(2)
    fields = pack_layer_kwargs(
        {"padding_mask_by_layout": {"contiguous": mask}, "mhc_recompute_manager": None}, base
    )
    updated = replace(base, **fields)
    leaves, spec = tree_flatten(updated)
    replayed = tree_unflatten(leaves, spec)
    assert replayed.cp_layout.state is state
    assert replayed.cp_layout.padding_mask_by_layout["contiguous"] is mask
    assert replayed.recompute.residual_stream_plan == (context,)
    assert replayed.recompute.mhc_manager is None and base.recompute.mhc_manager is manager


def test_attention_interface_calls_forward_with_hooks():
    class Attention(SelfAttention):
        def forward(self, hidden_states, *, rotary_pos_cos_sin, **kwargs):
            assert kwargs["attention_mask"] is mask
            return hidden_states * rotary_pos_cos_sin, bias

    layer = Attention.__new__(Attention)
    nn.Module.__init__(layer)
    assert isinstance(layer, LayerInterface)
    events = []
    layer.register_forward_pre_hook(lambda *args: events.append("pre"))
    layer.register_forward_hook(lambda *args: events.append("post"))
    hidden = torch.ones(2, requires_grad=True)
    rope, mask, bias = torch.full((2,), 3.0), object(), torch.ones(2, requires_grad=True)
    inputs = AuxInputs(
        attention_mask=mask, rotary=RotaryInputs(cos_sin=rope), input_ids=torch.arange(2)
    )
    output, aux = layer.layer_interface(hidden, inputs)
    assert events == ["pre", "post"] and aux.bias is bias
    (output + aux.bias).sum().backward()
    torch.testing.assert_close(hidden.grad, rope)
    torch.testing.assert_close(bias.grad, torch.ones_like(bias))


@pytest.mark.parametrize("result_as_tuple", [True, False])
def test_graph_receives_flat_tensor_inputs(result_as_tuple):
    layer = TransformerLayer.__new__(TransformerLayer)
    nn.Module.__init__(layer)
    layer.config = SimpleNamespace(cuda_graph_impl="local")
    hidden, rope = torch.ones(2), torch.zeros(2)

    def replay(module, args, kwargs):
        assert module is layer and len(args) == 1
        assert args[0] is hidden
        assert kwargs["rotary_pos_cos_sin"] is rope
        assert "aux_inputs" not in kwargs
        return (hidden,) if result_as_tuple else hidden

    layer.cudagraph_manager = replay
    output, aux = layer.layer_interface(hidden, AuxInputs(rotary=RotaryInputs(cos_sin=rope)))
    assert output is hidden and aux.bias is None


@pytest.mark.parametrize("extract", [False, True])
def test_checkpoint_helper_preserves_context_and_gradients(extract):
    class Core(TransformerLayer):
        def __init__(self):
            nn.Module.__init__(self)
            self.config = SimpleNamespace(cuda_graph_impl="none")

        def forward(self, hidden_states, context=None, **kwargs):
            contexts.append(context)
            return hidden_states * 3, context + 1

    block = SimpleNamespace(
        config=SimpleNamespace(
            fp8=False, fp4=False, recompute_method="block", recompute_num_layers=0
        ),
        layers=[Core(), Core()],
        num_layers_per_pipeline_rank=2,
    )
    contexts = []
    hidden = torch.ones(2, requires_grad=True)
    result = checkpointed_forward(
        block,
        hidden,
        attention_mask=None,
        context=torch.zeros(2),
        context_mask=None,
        rotary_pos_emb=None,
        attention_bias=None,
        packed_seq_params=None,
        use_inner_quantization_context=False,
        extract_layer_indices={1} if extract else None,
    )
    if extract:
        result, intermediates = result
        assert intermediates[0] is result
    torch.testing.assert_close(contexts[1], contexts[0] + 1)
    result.sum().backward()
    torch.testing.assert_close(result, hidden * 9)
    torch.testing.assert_close(hidden.grad, torch.full_like(hidden, 9))
