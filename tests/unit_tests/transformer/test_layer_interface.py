# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""LayerInterface contracts, argument routing, and parity with native forward calls."""

from inspect import Parameter, signature
from types import SimpleNamespace
from typing import get_args, get_type_hints
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from megatron.core.models.hybrid.hybrid_block import HybridStack
from megatron.core.models.hybrid.hybrid_layer_allocation import validate_segment_layers
from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec
from megatron.core.models.hybrid.layers.hybrid_hyper_connection import HyperConnectionHybridLayer
from megatron.core.models.hybrid.layers.utils import validate_custom_layer_output
from megatron.core.models.hybrid.shortcut_block import ShortcutMoEBlock
from megatron.core.ops.ssm.gated_delta.gdn import GatedDeltaNet
from megatron.core.ops.ssm.gated_delta.gdn2 import GatedDeltaNet2
from megatron.core.ops.ssm.gdp.mixer import GatedDeltaProductMixer
from megatron.core.ops.ssm.mamba2.mixer import MambaMixer
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.ssm.mamba_layer import MambaLayer
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.attention import CrossAttention, SelfAttention
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.layer_interface import (
    AuxInputs,
    LayerAuxOutputs,
    LayerInterface,
    LayerOutput,
    RotaryInputs,
)
from megatron.core.transformer.mlp import MLP
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.moe.shared_experts import SharedExpertMLP
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer
from tests.unit_tests.determinism.utils import (
    assert_bit_exact,
    capture_rng_state,
    restore_rng_state,
)
from tests.unit_tests.test_utilities import Utils


@pytest.mark.parametrize(
    "layer_type",
    [
        SelfAttention,
        IdentityOp,
        MLP,
        MoELayer,
        SharedExpertMLP,
        TransformerLayer,
        MambaLayer,
        MambaMixer,
        GatedDeltaNet,
        GatedDeltaNet2,
        GatedDeltaProductMixer,
        HybridStack,
        HyperConnectionHybridLayer,
        ShortcutMoEBlock,
    ],
)
def test_builtin_forward_interface_contract(layer_type):
    assert LayerInterface in layer_type.__mro__
    _assert_layer_signature(layer_type.forward_interface)
    if layer_type.forward_interface is LayerInterface.forward_interface:
        _assert_layer_signature(layer_type.forward)


def _assert_layer_signature(method):
    params = signature(method).parameters
    assert tuple(params) == ("self", "hidden_states", "aux_inputs")
    assert all(param.kind == Parameter.POSITIONAL_OR_KEYWORD for param in params.values())
    hints = get_type_hints(method)
    hidden_type = hints["hidden_states"]
    assert hidden_type is torch.Tensor or torch.Tensor in get_args(hidden_type)
    assert hints["aux_inputs"] is AuxInputs
    assert hints["return"] == LayerOutput


def _bare_module(cls):
    """Initialize PyTorch's module hooks without constructing the layer's weights."""
    module = cls.__new__(cls)
    nn.Module.__init__(module)
    return module


@pytest.mark.parametrize(
    "core_type",
    [
        SelfAttention,
        CrossAttention,
        GatedDeltaNet,
        GatedDeltaNet2,
        MambaMixer,
        GatedDeltaProductMixer,
    ],
)
def test_split_core_uses_forward_inputs(core_type):
    assert tuple(signature(core_type.forward).parameters.values()) == tuple(
        signature(core_type.forward_pre_attn_and_core_attn).parameters.values()
    )

    core = _bare_module(core_type)
    hidden = torch.ones(1)
    inputs = AuxInputs(
        attention_mask=hidden,
        context=hidden + 1,
        context_mask=hidden + 2,
        rotary=RotaryInputs(cos_sin=hidden + 3),
        input_ids=hidden + 4,
    )
    bias = hidden + 5
    intermediate = hidden + 6
    core.forward = Mock(return_value=(hidden, bias))
    core.forward_pre_attn_and_core_attn = Mock(return_value=intermediate)
    events = []
    core.register_forward_pre_hook(lambda *args: events.append("pre"))
    core.register_forward_hook(lambda *args: events.append("post"))

    output, aux_outputs = core.forward_interface(hidden, inputs)
    assert output is hidden and aux_outputs.bias is bias
    assert core.core_interface(hidden, inputs) is intermediate
    assert events == ["pre", "post"]
    args, kwargs = core.forward.call_args
    assert core.forward_pre_attn_and_core_attn.call_args == core.forward.call_args
    # A mock accepts arbitrary keywords. Check the adapter against the native signature too.
    signature(core_type.forward).bind(core, *args, **kwargs)
    if core_type is CrossAttention:
        assert kwargs["key_value_states"] is inputs.context
        assert kwargs["attention_mask"] is inputs.context_mask
    elif core_type is SelfAttention:
        assert kwargs["attention_mask"] is inputs.attention_mask
        assert kwargs["rotary_pos_cos_sin"] is inputs.rotary.cos_sin
    else:
        assert "attention_mask" not in kwargs


@pytest.mark.parametrize("result_as_tuple", [True, False])
def test_graph_receives_flat_tensor_inputs(result_as_tuple):
    layer = _bare_module(TransformerLayer)
    layer.config = SimpleNamespace(cuda_graph_impl="local")
    hidden, rope = torch.ones(2), torch.zeros(2)

    def replay(module, args, kwargs):
        assert module is layer and len(args) == 1
        assert args[0] is hidden
        assert kwargs["rotary_pos_cos_sin"] is rope
        assert "aux_inputs" not in kwargs
        return (hidden,) if result_as_tuple else hidden

    layer.cudagraph_manager = replay
    output, aux = layer.forward_interface(hidden, AuxInputs(rotary=RotaryInputs(cos_sin=rope)))
    assert output is hidden and aux.bias is None


@pytest.mark.parametrize("result", [torch.ones(2), (torch.ones(2),), (torch.ones(2), None)])
def test_custom_forward_interface_rejects_invalid_output(result):
    with pytest.raises(TypeError, match="forward_interface must return"):
        validate_custom_layer_output(torch.ones(2), result)


def test_custom_layer_must_complete_the_residual_update():
    hidden = torch.ones(2)
    with pytest.raises(ValueError, match="apply its bias"):
        validate_custom_layer_output(hidden, (hidden, LayerAuxOutputs(bias=hidden)))
    with pytest.raises(ValueError, match="input shape"):
        validate_custom_layer_output(hidden, (hidden.unsqueeze(0), LayerAuxOutputs()))


class TestLayerInterfaceEquivalence:
    def setup_method(self):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)

    def teardown_method(self):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize(
        "pattern,module_path",
        [
            pytest.param("*", "", id="transformer-layer"),
            ("*", "self_attention"),
            ("-", "mlp"),
            ("E", "mlp"),
            ("E", "mlp.shared_experts"),
            ("M", "mixer"),
        ],
    )
    def test_forward_interface_matches_native_outputs_and_gradients(self, pattern, module_path):
        config = TransformerConfig(
            num_layers=1,
            hidden_size=256,
            num_attention_heads=16,
            use_cpu_initialization=True,
            bf16=True,
            params_dtype=torch.bfloat16,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            add_bias_linear=pattern != "E",
            num_moe_experts=2 if pattern == "E" else None,
            moe_token_dispatcher_type="alltoall",
            moe_router_topk=2,
            moe_shared_expert_intermediate_size=256 if pattern == "E" else None,
        )
        stack = HybridStack(
            config,
            hybrid_stack_spec.submodules,
            layer_config_list=validate_segment_layers(pattern, config),
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            post_layer_norm=False,
            post_process=False,
        ).cuda()
        module = stack.layers[0].get_submodule(module_path)
        x = torch.randn(64, 2, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        kwargs = {"attention_mask": None} if pattern == "*" else {}
        rng = capture_rng_state()
        results = []
        for use_interface in (False, True):
            module.zero_grad(set_to_none=True)
            x.grad = None
            restore_rng_state(rng)
            if use_interface:
                output, aux_outputs = module.forward_interface(x, AuxInputs(**kwargs))
                bias = aux_outputs.bias
            elif module_path == "mlp.shared_experts":
                output, bias = module(x), None
            else:
                output, bias = module(x, **kwargs)
            output = output if bias is None else output + bias
            output.float().square().sum().backward()
            grads = {
                name: parameter.grad.detach().clone()
                for name, parameter in module.named_parameters()
                if parameter.grad is not None
            }
            grads["input"] = x.grad.detach().clone()
            results.append((output.detach().clone(), grads))
        assert_bit_exact(*results[0], *results[1])
