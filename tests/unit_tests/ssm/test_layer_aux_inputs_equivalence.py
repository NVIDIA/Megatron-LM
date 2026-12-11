# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Packed calls preserve real core outputs and gradients."""

from inspect import signature
from unittest.mock import Mock

import pytest
import torch

from megatron.core.models.hybrid.hybrid_block import HybridStack
from megatron.core.models.hybrid.hybrid_layer_allocation import validate_segment_layers
from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.ssm.gated_delta_net import GatedDeltaNet, GatedDeltaNet2
from megatron.core.ssm.gated_delta_product import GatedDeltaProductMixer
from megatron.core.ssm.mamba_mixer import MambaMixer
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.attention import CrossAttention, SelfAttention
from megatron.core.transformer.layer_interface import AuxInputs, RotaryInputs
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.determinism.utils import (
    assert_bit_exact,
    capture_rng_state,
    restore_rng_state,
)
from tests.unit_tests.test_utilities import Utils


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

    core = core_type.__new__(core_type)
    torch.nn.Module.__init__(core)
    hidden = torch.ones(1)
    inputs = AuxInputs(
        attention_mask=hidden,
        context=hidden + 1,
        context_mask=hidden + 2,
        rotary=RotaryInputs(cos_sin=hidden + 3),
        input_ids=hidden + 4,
    )
    core.forward = Mock(return_value=(hidden, None))
    core.forward_pre_attn_and_core_attn = Mock(return_value=hidden)
    core.layer_interface(hidden, inputs)
    assert core.forward_pre_attn_and_core_attn_layer_interface(hidden, inputs) is hidden
    assert core.forward_pre_attn_and_core_attn.call_args == core.forward.call_args


class TestAuxInputsEquivalence:
    def setup_method(self):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)

    def teardown_method(self):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize(
        "pattern,attribute",
        [
            ("*", "self_attention"),
            ("-", "mlp"),
            ("E", "mlp"),
            ("E", "shared_experts"),
            ("M", "mixer"),
        ],
    )
    def test_core_forward_backward_matches_legacy(self, pattern, attribute):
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
        core = (
            stack.layers[0].mlp.shared_experts
            if attribute == "shared_experts"
            else getattr(stack.layers[0], attribute)
        )
        x = torch.randn(64, 2, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        kwargs = {"attention_mask": None} if pattern == "*" else {}
        rng = capture_rng_state()
        results = []
        for packed in (False, True):
            core.zero_grad(set_to_none=True)
            x.grad = None
            restore_rng_state(rng)
            if packed:
                output, aux_outputs = core.layer_interface(x, AuxInputs(**kwargs))
                bias = aux_outputs.bias
            elif attribute == "shared_experts":
                output, bias = core(x), None
            else:
                output, bias = core(x, **kwargs)
            output = output if bias is None else output + bias
            output.float().square().sum().backward()
            grads = {
                name: parameter.grad.detach().clone()
                for name, parameter in core.named_parameters()
                if parameter.grad is not None
            }
            grads["input"] = x.grad.detach().clone()
            results.append((output.detach().clone(), grads))
        assert_bit_exact(*results[0], *results[1])
