# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Compare residual composition with the original transformer and mHC paths."""

from dataclasses import replace

import pytest
import torch

from megatron.core.models.hybrid.hybrid_block import HybridStack
from megatron.core.models.hybrid.hybrid_layer_allocation import validate_segment_layers
from megatron.core.models.hybrid.hybrid_layer_specs import (
    hybrid_stack_spec,
    mhc_hybrid_stack_spec,
    wide_residual_hybrid_stack_spec,
)
from megatron.core.models.hybrid.layers.hybrid_layer import HybridLayer
from megatron.core.models.hybrid.layers.residual_block import (
    PlainResidual,
    ResidualBlock,
    resolve_residual_spec,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.ssm.mamba_layer import MambaLayer, MambaLayerSubmodules
from megatron.core.ssm.wide_residual_mamba_layer import WideResidualMambaLayer
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.layer_interface import AuxInputs
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer
from megatron.core.transformer.wide_residual_config import WideResidualConfig
from megatron.core.transformer.wide_residual_transformer_layer import WideResidualTransformerLayer
from tests.unit_tests.determinism.utils import (
    assert_bit_exact,
    capture_rng_state,
    restore_rng_state,
)
from tests.unit_tests.test_utilities import Utils


def _mhc_reference(layer, hidden_states, pattern):
    # Use the layer core directly to check the temporary TransformerLayer path.
    x, h_res, h_post, residual = layer.residual.hyper_connection(
        hidden_states, return_residual=True
    )
    inner = layer.inner_layer
    if pattern == "M":
        # Mamba samples dropout once per hidden feature before expanding the update.
        bda = inner.mamba_bda(inner.training, inner.config.bias_dropout_fusion)
        value = bda((x, None), x, inner.hidden_dropout)
        return layer.residual.hyper_connection.fused_h_res_h_post_bda(
            h_res,
            residual,
            h_post,
            (value - x, None),
            dropout_prob=0.0,
            training=layer.training,
            fused=False,
        )
    if pattern == "*":
        output, aux = inner.self_attention.forward_interface(inner.input_layernorm(x), AuxInputs())
    else:
        output, aux = inner.mlp.forward_interface(inner.pre_mlp_layernorm(x), AuxInputs())
    return layer.residual.hyper_connection.fused_h_res_h_post_bda(
        h_res,
        residual,
        h_post,
        (output, aux.bias),
        dropout_prob=inner.hidden_dropout,
        training=layer.training,
        fused=inner.config.bias_dropout_fusion,
    )


@pytest.mark.parametrize(
    "spec,settings,match",
    [
        (mhc_hybrid_stack_spec.submodules.residual, {}, "enable_mhc_connections"),
        (PlainResidual, {"enable_mhc_connections": True}, "enable_mhc_connections"),
        (wide_residual_hybrid_stack_spec.submodules.residual, {}, "wide_residual"),
        (PlainResidual, {"wide_residual": WideResidualConfig(num_streams=2)}, "wide_residual"),
    ],
)
def test_residual_spec_must_match_decoder_config(spec, settings, match):
    config = TransformerConfig(num_layers=1, hidden_size=128, num_attention_heads=4, **settings)
    with pytest.raises(ValueError, match=match):
        resolve_residual_spec(spec, config)


def test_wide_decoder_keeps_mtp_at_model_width():
    config = TransformerConfig(
        num_layers=1,
        hidden_size=128,
        num_attention_heads=4,
        wide_residual=WideResidualConfig(num_streams=2),
    )
    assert resolve_residual_spec(PlainResidual, config, is_mtp_layer=True) is PlainResidual
    with pytest.raises(ValueError, match="MTP"):
        resolve_residual_spec(
            wide_residual_hybrid_stack_spec.submodules.residual, config, is_mtp_layer=True
        )


class TestHybridLayer:
    def setup_method(self):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)

    def teardown_method(self):
        Utils.destroy_model_parallel()

    def test_mhc_uses_only_the_update_from_a_complete_mamba_layer(self):
        class CompleteMambaLayer(MambaLayer):
            def forward(self, hidden_states, **kwargs):
                return hidden_states + 2

        config = TransformerConfig(
            num_layers=1, hidden_size=128, num_attention_heads=4, enable_mhc_connections=True
        )
        inner = CompleteMambaLayer(
            config,
            MambaLayerSubmodules(),
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )
        layer = HybridLayer(config, inner, residual=mhc_hybrid_stack_spec.submodules.residual)
        x = torch.full((4, 1, config.hidden_size), 3.0)
        (update, aux), _ = layer._run_branch(x, AuxInputs())
        torch.testing.assert_close(update, torch.full_like(x, 2.0))
        assert aux.bias is None

    def test_custom_residual_spec(self):
        """Select a new residual using the existing dense layer specs."""

        class ScaledResidual(ResidualBlock):
            def __init__(self, config, scale):
                super().__init__(config)
                self.scale = scale

            def initialize_stream(self, hidden_states):
                return hidden_states + 1

            def read(self, hidden_states, replay=None):
                return hidden_states * self.scale, hidden_states

            def write(self, output, state, replay=None):
                update, bias = output
                assert bias is None
                return state + update

            def finalize_stream(self, stack, hidden_states):
                return hidden_states - 1

        config = TransformerConfig(
            num_layers=2,
            hidden_size=128,
            num_attention_heads=4,
            add_bias_linear=False,
            hidden_dropout=0.0,
        )
        submodules = replace(
            hybrid_stack_spec.submodules,
            residual=ModuleSpec(module=ScaledResidual, params={"scale": 0.5}),
        )
        stack = HybridStack(
            config,
            submodules,
            layer_config_list=validate_segment_layers("--", config),
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            post_layer_norm=False,
        ).cuda()
        assert stack.layers[0].residual is not stack.layers[1].residual
        x = torch.randn(32, 1, config.hidden_size, device="cuda")
        expected = x + 1
        for layer in stack.layers:
            inner = layer.inner_layer
            update, _ = inner.mlp.forward_interface(
                inner.pre_mlp_layernorm(expected * 0.5), AuxInputs()
            )
            expected = expected + update
        actual, _ = stack.forward_interface(x, AuxInputs())
        torch.testing.assert_close(actual, expected - 1, rtol=0, atol=0)

    @pytest.mark.parametrize(
        "residual,pattern", [(r, p) for r in ("wide", "mhc") for p in ("*", "-", "E", "M")]
    )
    def test_residual_parity(self, residual, pattern):
        wide = residual == "wide"
        config = TransformerConfig(
            num_layers=1,
            hidden_size=256,
            num_attention_heads=16,
            use_cpu_initialization=True,
            attention_dropout=0.0,
            hidden_dropout=0.1,
            add_bias_linear=pattern not in ("E", "M"),
            num_moe_experts=2 if pattern == "E" else None,
            moe_token_dispatcher_type="alltoall",
            enable_mhc_connections=residual == "mhc",
            mhc_num_residual_streams=2,
            wide_residual=WideResidualConfig(num_streams=2) if wide else None,
        )
        spec = wide_residual_hybrid_stack_spec if wide else mhc_hybrid_stack_spec
        stack = HybridStack(
            config,
            spec.submodules,
            layer_config_list=validate_segment_layers(pattern, config),
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            post_layer_norm=False,
            post_process=False,
        ).cuda()
        layer = stack.layers[0]
        assert isinstance(layer, HybridLayer)
        if wide:
            adapter = WideResidualMambaLayer if pattern == "M" else WideResidualTransformerLayer
            assert type(layer) is adapter
            modules = dict(layer.named_modules())
            assert "residual.reader" in modules and "residual.writer" in modules
        else:
            assert not isinstance(layer.inner_layer, HybridLayer)
        if pattern == "M":
            # Isolate the dropout order from nondeterministic SSM gradient reductions.
            core = layer if wide else layer.inner_layer
            core.mixer = IdentityOp()
        width = config.hidden_size * 2
        x = torch.randn(64, 2, width, device="cuda", requires_grad=True)
        rng = capture_rng_state()
        results = []
        for hybrid in (False, True):
            restore_rng_state(rng)
            layer.zero_grad(set_to_none=True)
            x.grad = None
            if hybrid:
                output, aux = layer.forward_interface(x, AuxInputs())
                assert aux.bias is None
            elif residual == "mhc":
                output = _mhc_reference(layer, x, pattern)
            elif wide and pattern != "M":
                # Compare against the original per-branch TransformerLayer residual updates.
                output, _ = TransformerLayer.forward(layer, x, attention_mask=None)
            else:
                output = layer(x, attention_mask=None)
            output.square().sum().backward()
            grads = {
                name: p.grad.clone() for name, p in layer.named_parameters() if p.grad is not None
            }
            grads["input"] = x.grad.clone()
            results.append((output.detach().clone(), grads))
        assert_bit_exact(*results[0], *results[1])
