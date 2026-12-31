# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# Copyright 2026 Reflection AI. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/tests/unit_tests/models/beam/test_beam_modeling.py
# Source license: Apache-2.0.

"""Beam modules that Megatron-Core lacks: SSMax, gate bias, sandwich norms, depth-scaled residuals, fp32 router."""

import math
import os
import weakref
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from megatron.bridge.models.beam.beam_config import BeamTransformerConfig
from megatron.bridge.models.beam.modeling import model as modeling_beam
from megatron.bridge.models.beam.modeling.model import (
    AttentionOutputGateBias,
    BeamMLPLayer,
    BeamMoETransformerLayer,
    BeamSelfAttention,
    BeamTopKRouter,
    BeamTransformerLayer,
    BeamTransformerLayerSubmodules,
    apply_output_gate,
    apply_ssmax_to_query,
    beam_hybrid_stack_spec,
    beam_router_gating_linear,
    depth_scaled_residual_coefs,
    scaled_residual_add,
    ssmax_absolute_positions,
    ssmax_packed_positions,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.layer_interface import LayerAuxOutputs
from megatron.core.transformer.module import Float16Module


def _config(**kw):
    config = BeamTransformerConfig(**kw)
    config.finalize()
    return config


def _distributed_context():
    """1x1 model-parallel state; returns a teardown callable.

    On GPU the harness's ``Utils`` sets it up on every launched rank and clears the NVTE attention
    variables the root conftest pins. On CPU it is a single-process gloo group, destroyed on teardown
    only if this call created it.
    """
    from megatron.core import parallel_state

    if torch.cuda.is_available():
        from tests.unit_tests.test_utilities import Utils

        Utils.initialize_model_parallel(1, 1)
        return Utils.destroy_model_parallel

    created = False
    if not torch.distributed.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29517")
        torch.distributed.init_process_group("gloo", rank=0, world_size=1)
        created = True
    parallel_state.initialize_model_parallel(1, 1)

    def teardown():
        parallel_state.destroy_model_parallel()
        if created:
            torch.distributed.destroy_process_group()

    return teardown


# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------

ATTN = dict(num_layers=1, hidden_size=16, num_attention_heads=4)


class TestConfigValidation:
    def test_fields_default_off(self):
        config = _config(**ATTN)
        for name in modeling_beam.BEAM_FEATURE_FIELDS:
            assert getattr(config, name) is False, name

    def test_fields_declared_on_the_transformer_config(self):
        assert set(modeling_beam.BEAM_FEATURE_FIELDS) <= set(
            BeamTransformerConfig.__dataclass_fields__
        )

    def test_ssmax_requires_nope_layers(self):
        with pytest.raises(ValueError, match="ssmax requires no_rope_freq"):
            _config(**ATTN, ssmax=True)

    @pytest.mark.parametrize("option", ["flash_decode", "multi_latent_attention"])
    def test_ssmax_rejects_paths_that_bypass_core_attention(self, option):
        # Megatron-Core itself asserts flash_decode off on NoPE layers; the Beam check covers the rest.
        with pytest.raises((ValueError, AssertionError), match=option):
            _config(**ATTN, no_rope_freq=[1], ssmax=True, **{option: True})

    def test_ssmax_rejects_dynamic_context_parallel(self):
        # The two extra settings are Megatron-Core's own requirements for dynamic CP.
        dynamic_cp = dict(
            dynamic_context_parallel=True,
            max_seqlen_per_dp_cp_rank=64,
            calculate_per_token_loss=True,
        )
        with pytest.raises(ValueError, match="dynamic_context_parallel is not supported"):
            _config(**ATTN, no_rope_freq=[1], ssmax=True, **dynamic_cp)
        _config(**ATTN, no_rope_freq=[1], **dynamic_cp)

    def test_ssmax_rejects_a_contiguous_attention_cp_layout(self):
        with pytest.raises(ValueError, match="attention_cp_layout='zigzag'"):
            _config(
                **ATTN,
                no_rope_freq=[1],
                ssmax=True,
                context_parallel_size=2,
                attention_cp_layout="contiguous",
            )

    def test_ssmax_accepts_zigzag_context_parallel(self):
        _config(**ATTN, no_rope_freq=[1], ssmax=True, context_parallel_size=2)
        # Without context parallelism the attention CP layout does not matter.
        _config(**ATTN, no_rope_freq=[1], ssmax=True, attention_cp_layout="contiguous")

    def test_gate_bias_requires_gate(self):
        with pytest.raises(ValueError, match="attention_output_gate_bias requires"):
            _config(**ATTN, attention_output_gate_bias=True)

    @pytest.mark.parametrize(
        "feature,option,value",
        [
            ("depth_scaled_residual", "inference_fuse_tp_communication", True),
            ("post_mlp_layernorm", "enable_mhc_connections", True),
            ("depth_scaled_residual", "mtp_num_layers", 1),
        ],
    )
    def test_rejects_incompatible_residual_paths(self, feature, option, value):
        # Megatron-Core asserts some of these combinations itself (e.g. fused TP inference).
        with pytest.raises((ValueError, AssertionError), match=option):
            _config(
                num_layers=4,
                hidden_size=16,
                num_attention_heads=4,
                **{feature: True, option: value},
            )

    def test_accepts_sandwich_norms_with_depth_scaling(self):
        _config(
            num_layers=4,
            hidden_size=16,
            num_attention_heads=4,
            post_self_attn_layernorm=True,
            post_mlp_layernorm=True,
            depth_scaled_residual=True,
        )

    @pytest.mark.parametrize("router_dtype", [None, "fp64"])
    def test_fp32_router_params_require_fp32_router_dtype(self, router_dtype):
        with pytest.raises(ValueError, match="moe_router_fp32_params requires"):
            _config(**ROUTER, moe_router_fp32_params=True, moe_router_dtype=router_dtype)


# ---------------------------------------------------------------------------
# SSMax
# ---------------------------------------------------------------------------


class TestSSMaxQueryScaling:
    @pytest.mark.parametrize("position", [0, 64, 2047, 8191, 131071])
    def test_reference_formula_and_decode_position(self, position):
        q = torch.ones(1, 2, 3, 4)
        expected = torch.full_like(q, (1 + (position + 1) / 2048) ** 0.1)
        torch.testing.assert_close(apply_ssmax_to_query(q, position_offset=position), expected)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    def test_scale_in_fp32_before_rounding(self, dtype):
        q = torch.tensor([-3.0, -1.0, 0.1, 1.5, 7.0], dtype=dtype).view(5, 1, 1, 1)
        positions = torch.arange(64, 69, dtype=torch.float32)
        scale = torch.exp(0.1 * torch.log1p((positions + 1) / 2048)).view(5, 1, 1, 1)
        expected = (q.float() * scale).to(dtype)
        torch.testing.assert_close(
            apply_ssmax_to_query(q, position_offset=64), expected, rtol=0, atol=0
        )

    def test_bf16_rounding_boundary(self):
        # Rounding the scale to bf16 first would leave 1.5 unchanged at position 64.
        q = torch.full((1, 1, 1, 1), 1.5, dtype=torch.bfloat16)
        assert apply_ssmax_to_query(q, position_offset=64).item() == 1.5078125


class TestSSMaxContextParallelPositions:
    def test_cp1_is_plain_arange(self):
        torch.testing.assert_close(ssmax_absolute_positions(8), torch.arange(8).float())

    @pytest.mark.parametrize(
        "rank,positions", [(0, [0, 1, 2, 3, 12, 13, 14, 15]), (1, [4, 5, 6, 7, 8, 9, 10, 11])]
    )
    def test_cp2_zigzag_layout_and_scaling(self, rank, positions):
        positions = torch.tensor(positions, dtype=torch.float32)
        torch.testing.assert_close(ssmax_absolute_positions(8, cp_rank=rank, cp_size=2), positions)
        q = torch.ones(8, 1, 1, 4)
        expected = (1 + (positions + 1) / 2048).pow(0.1)
        torch.testing.assert_close(
            apply_ssmax_to_query(q, cp_rank=rank, cp_size=2)[:, 0, 0, 0], expected
        )

    @pytest.mark.parametrize("cp_size", [2, 4, 8])
    def test_ranks_partition_the_sequence_exactly(self, cp_size):
        seen = torch.cat(
            [ssmax_absolute_positions(16, cp_rank=r, cp_size=cp_size) for r in range(cp_size)]
        )
        torch.testing.assert_close(torch.sort(seen).values, torch.arange(16 * cp_size).float())

    def test_odd_local_length_rejected(self):
        with pytest.raises(ValueError, match="must be even"):
            ssmax_absolute_positions(7, cp_rank=0, cp_size=2)


class TestSSMaxPackedPositions:
    def _packed(self, cu, **kw):
        return ssmax_packed_positions(torch.tensor(cu, dtype=torch.int32), **kw)

    def test_restart_at_every_sequence(self):
        assert self._packed([0, 3, 8]).tolist() == [0, 1, 2, 0, 1, 2, 3, 4]

    def test_offset_is_added(self):
        assert self._packed([0, 2, 5], position_offset=1).tolist() == [1, 2, 1, 2, 3]

    def test_single_sequence_matches_unpacked(self):
        for cp_size in (1, 2, 4):
            for cp_rank in range(cp_size):
                packed = self._packed([0, 16], cp_rank=cp_rank, cp_size=cp_size)
                torch.testing.assert_close(
                    packed, ssmax_absolute_positions(16 // cp_size, 0, cp_rank, cp_size)
                )

    def test_cp_zigzag_per_sequence(self):
        assert self._packed([0, 8, 16], cp_rank=0, cp_size=2).tolist() == [0, 1, 6, 7, 0, 1, 6, 7]
        assert self._packed([0, 8, 16], cp_rank=1, cp_size=2).tolist() == [2, 3, 4, 5, 2, 3, 4, 5]

    def test_cp_concatenates_per_sequence_mapping(self):
        cu = [0, 8, 12, 24]
        for cp_rank in range(2):
            expected = torch.cat(
                [ssmax_absolute_positions(n // 2, 0, cp_rank, 2) for n in (8, 4, 12)]
            )
            torch.testing.assert_close(self._packed(cu, cp_rank=cp_rank, cp_size=2), expected)

    def test_tail_padding_is_clamped_onto_last_sequence(self):
        assert self._packed([0, 3, 5], total_tokens=8).tolist() == [0, 1, 2, 0, 1, 2, 3, 4]

    def test_apply_on_thd_query_matches_per_sequence_scaling(self):
        torch.manual_seed(0)
        q = torch.randn(9, 2, 4)
        cu = torch.tensor([0, 4, 9], dtype=torch.int32)
        packed = apply_ssmax_to_query(q, cu_seqlens=cu)
        separate = torch.cat([apply_ssmax_to_query(q[:4]), apply_ssmax_to_query(q[4:])])
        torch.testing.assert_close(packed, separate, rtol=0, atol=0)
        assert not torch.allclose(packed, apply_ssmax_to_query(q))


class _PackedParams(SimpleNamespace):
    def __init__(self, cu, qkv_format="thd"):
        super().__init__(qkv_format=qkv_format, cu_seqlens_q=cu, cu_seqlens_q_padded=None)


class TestSSMaxCoreAttentionHook:
    """The mixin scales the query it hands to the wrapped core attention, on NoPE layers only."""

    class _Recorder(torch.nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

        def forward(self, query, key, value, attention_mask, *args, **kwargs):
            return query

    class _Attention(modeling_beam._BeamSSMaxCoreAttentionMixin, _Recorder):
        pass

    def _core(self, nope, ssmax=True, cp_group=None):
        config = SimpleNamespace(ssmax=ssmax, no_rope_freq=[int(nope), 0])
        pg = SimpleNamespace(cp=cp_group) if cp_group is not None else None
        return self._Attention(config=config, layer_number=1, pg_collection=pg)

    @pytest.mark.parametrize("ssmax,nope", [(False, True), (True, False)])
    def test_other_layers_are_untouched(self, ssmax, nope):
        q = torch.randn(6, 1, 2, 4)
        assert torch.equal(self._core(nope, ssmax)(q, q, q, None), q)

    def test_nope_layer_scales_the_query(self):
        q = torch.randn(6, 1, 2, 4)
        out = self._core(True, cp_group=SimpleNamespace(size=lambda: 1))(
            q, q, q, None, attn_mask_type=None
        )
        torch.testing.assert_close(out, apply_ssmax_to_query(q), rtol=0, atol=0)

    def test_packed_positions_restart_per_sequence(self):
        q = torch.randn(9, 2, 4)
        cu = torch.tensor([0, 4, 9], dtype=torch.int32)
        core = self._core(True, cp_group=SimpleNamespace(size=lambda: 1))
        out = core(q, q, q, None, attn_mask_type=None, packed_seq_params=_PackedParams(cu))
        torch.testing.assert_close(out, apply_ssmax_to_query(q, cu_seqlens=cu), rtol=0, atol=0)
        with pytest.raises(NotImplementedError, match="thd"):
            core(q, q, q, None, packed_seq_params=_PackedParams(cu, qkv_format="sbhd"))

    def test_decode_offset_from_cached_key_length(self):
        q, k = torch.randn(1, 1, 2, 4), torch.randn(7, 1, 2, 4)
        out = self._core(True, cp_group=SimpleNamespace(size=lambda: 1))(q, k, k, None)
        torch.testing.assert_close(out, apply_ssmax_to_query(q, position_offset=6), rtol=0, atol=0)

    def test_context_parallel_decode_rejected(self):
        q, k = torch.randn(2, 1, 2, 4), torch.randn(8, 1, 2, 4)
        core = self._core(True, cp_group=SimpleNamespace(size=lambda: 2, rank=lambda: 0))
        with pytest.raises(NotImplementedError, match="context parallelism"):
            core(q, k, k, None)

    def test_context_parallel_uses_zigzag_positions(self):
        q = torch.randn(8, 1, 2, 4)
        core = self._core(True, cp_group=SimpleNamespace(size=lambda: 2, rank=lambda: 1))
        torch.testing.assert_close(
            core(q, q, q, None), apply_ssmax_to_query(q, cp_rank=1, cp_size=2), rtol=0, atol=0
        )


# ---------------------------------------------------------------------------
# Attention output gate bias
# ---------------------------------------------------------------------------

GATE = dict(num_layers=2, hidden_size=32, num_attention_heads=4, use_cpu_initialization=True)


class TestApplyOutputGate:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("packed", [False, True])
    @pytest.mark.parametrize("bias_values", [None, [0.0] * 4, [0.5, -1.0, 1.5, -0.25]])
    def test_matches_hf_formula(self, dtype, packed, bias_values):
        torch.manual_seed(0)
        s, b, heads, hd = 5, 1 if packed else 2, 4, 8
        x = torch.randn(s, b, heads * hd).to(dtype)
        gate = torch.randn(s, b, heads, hd).to(dtype)
        bias = torch.tensor(bias_values) if bias_values is not None else None
        pre_sigmoid = gate.float()
        if bias is not None:
            pre_sigmoid = pre_sigmoid + bias[None, None, :, None]
        expected = (x.float() * torch.sigmoid(pre_sigmoid).reshape_as(x)).to(dtype)
        # Packed attention produces a THD gate, but keeps a singleton batch dimension in x.
        out = apply_output_gate(x, gate.squeeze(1) if packed else gate, bias)
        assert out.dtype == dtype
        torch.testing.assert_close(out, expected)

    def test_rejects_mismatched_heads(self):
        with pytest.raises(ValueError, match="not divisible"):
            apply_output_gate(torch.ones(1, 1, 9), torch.zeros(1, 1, 9), torch.zeros(2))

    def test_self_attention_gate_uses_its_bias(self):
        bias_module = AttentionOutputGateBias(_config(**GATE), 2)
        with torch.no_grad():
            bias_module.bias.copy_(torch.tensor([1.0, -1.0]))
        attn = SimpleNamespace(output_gate_bias=bias_module)
        x, gate = torch.ones(2, 1, 4), torch.zeros(2, 1, 2, 2)
        out = BeamSelfAttention._apply_output_gate(attn, x, gate)
        torch.testing.assert_close(out, apply_output_gate(x, gate, attn.output_gate_bias.bias))
        attn.output_gate_bias = None
        torch.testing.assert_close(BeamSelfAttention._apply_output_gate(attn, x, gate), x * 0.5)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("packed", [False, True])
    def test_self_attention_waits_for_gate_bias_owner_hook(self, dtype, packed):
        bias_module = AttentionOutputGateBias(_config(**GATE, params_dtype=dtype), 2)
        attn = SimpleNamespace(output_gate_bias=bias_module)
        calls = []

        def finish_gather(module, _args):
            calls.append(module)
            with torch.no_grad():
                module.bias.copy_(gathered_bias)

        hook = bias_module.register_forward_pre_hook(finish_gather)
        try:
            for bias_values in ([1.0, -1.0], [-0.5, 1.5]):
                gathered_bias = torch.tensor(bias_values, dtype=dtype)
                bias_module.zero_grad(set_to_none=True)
                x = torch.linspace(-1, 1, 8, dtype=dtype).reshape(2, 1, 4).requires_grad_()
                gate = torch.linspace(-2, 2, 8, dtype=dtype).reshape(2, 2, 2)
                if not packed:
                    gate = gate.unsqueeze(1)
                gate.requires_grad_()
                ref_x = x.detach().clone().requires_grad_()
                ref_gate = gate.detach().clone().requires_grad_()
                ref_bias = gathered_bias.clone().requires_grad_()
                output = BeamSelfAttention._apply_output_gate(attn, x, gate)
                expected = (
                    ref_x.float()
                    * torch.sigmoid(
                        ref_gate.float().reshape(2, 1, 2, 2) + ref_bias.float()[None, None, :, None]
                    ).reshape_as(ref_x)
                ).to(dtype)
                torch.testing.assert_close(output, expected)
                output.sum().backward()
                expected.sum().backward()
                for actual, reference in (
                    (x.grad, ref_x.grad),
                    (gate.grad, ref_gate.grad),
                    (bias_module.bias.grad, ref_bias.grad),
                ):
                    torch.testing.assert_close(actual, reference)
        finally:
            hook.remove()
        assert calls == [bias_module, bias_module]
        assert list(bias_module.state_dict()) == ["bias"]


class TestAttentionOutputGateBias:
    def _cfg(self, **kw):
        return _config(**GATE, attention_output_gate=True, attention_output_gate_bias=True, **kw)

    def test_init_value_dtype_and_tp_attributes(self):
        mod = AttentionOutputGateBias(self._cfg(params_dtype=torch.bfloat16), 2)
        assert mod.bias.shape == (2,)
        assert mod.bias.dtype == torch.bfloat16
        assert torch.all(mod.bias == 0)
        assert mod.bias.tensor_model_parallel is True
        assert mod.bias.partition_dim == 0
        assert list(mod.state_dict().keys()) == ["bias"]
        assert mod.bias.device.type == "cpu"

    def test_gradient_reaches_bias(self):
        mod = AttentionOutputGateBias(self._cfg(), 4)
        x = torch.ones(3, 2, 16)
        gate = torch.zeros(3, 2, 4, 4)
        mod(x, gate).sum().backward()
        # Each head contributes 3 * 2 * 4 terms with sigmoid'(0) = 1/4.
        torch.testing.assert_close(mod.bias.grad, torch.full((4,), 6.0))

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires distributed CUDA setup")
    def test_sharded_state_dict_tp_axis(self):
        """TP=1: one shard and a distinct replica id for every DP rank."""
        from megatron.core import parallel_state

        teardown = _distributed_context()
        try:
            mod = AttentionOutputGateBias(self._cfg(), 4)
            ((key, tensor),) = mod.sharded_state_dict(
                prefix="decoder.layers.0.self_attention.output_gate_bias."
            ).items()
            assert key == "decoder.layers.0.self_attention.output_gate_bias.bias"
            assert tuple(tensor.global_shape) == (4,)
            assert tensor.axis_fragmentations[0] == 1
            dp_rank = parallel_state.get_data_parallel_rank(with_context_parallel=True)
            assert tuple(tensor.replica_id) == (0, 0, dp_rank)
        finally:
            teardown()


# ---------------------------------------------------------------------------
# Sandwich norms and depth-scaled residuals
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "layer_number,expected",
    [
        (1, (1 / math.sqrt(2), 1 / math.sqrt(2))),  # Beam layer 0 attention
        (2, (1 / math.sqrt(3), math.sqrt(2 / 3))),  # Beam layer 0 MLP
        (103, (1 / math.sqrt(104), math.sqrt(103 / 104))),  # Beam layer 51 attention
        (104, (1 / math.sqrt(105), math.sqrt(104 / 105))),  # Beam layer 51 MLP
    ],
)
def test_depth_scaled_residual_coefs(layer_number, expected):
    assert depth_scaled_residual_coefs(layer_number) == pytest.approx(expected)


def test_scaled_residual_add_formula_and_dtype():
    torch.manual_seed(0)
    out = torch.randn(5, 2, 8, dtype=torch.bfloat16)
    res = torch.randn(5, 2, 8, dtype=torch.float32)  # fp32_residual_connection
    got = scaled_residual_add(out, res, (0.6, 0.8))
    assert got.dtype == torch.float32
    torch.testing.assert_close(got, out.float() * 0.6 + res * 0.8)


class _Branch(torch.nn.Module):
    def __init__(self, config, **kwargs):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(config.hidden_size, config.hidden_size))
        self.bias = torch.nn.Parameter(torch.randn(config.hidden_size))

    def forward(self, x, **kwargs):
        return torch.nn.functional.linear(x, self.weight), self.bias

    def forward_interface(self, hidden_states, aux_inputs):
        output, bias = self(hidden_states)
        return output, LayerAuxOutputs(bias=bias)


class _PostNorm(torch.nn.RMSNorm):
    def __init__(self, config, hidden_size, eps):
        super().__init__(hidden_size, eps=eps)


def _layer_config(post_norm, depth_scaling, hidden_dropout=0.0):
    return _config(
        num_layers=4,
        hidden_size=8,
        num_attention_heads=2,
        transformer_impl="local",
        normalization="RMSNorm",
        hidden_dropout=hidden_dropout,
        attention_dropout=0.0,
        post_self_attn_layernorm=post_norm,
        post_mlp_layernorm=post_norm,
        depth_scaled_residual=depth_scaling,
    )


def _attention_layer(config, layer_number, post_norm=_PostNorm):
    from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add

    return BeamTransformerLayer(
        config,
        BeamTransformerLayerSubmodules(
            self_attention=_Branch,
            self_attn_bda=get_bias_dropout_add,
            post_self_attn_layernorm=post_norm,
            post_mlp_layernorm=post_norm,
        ),
        layer_number=layer_number,
        pg_collection=SimpleNamespace(tp=None, pp=None),
        add_layer_offset=False,
    )


def _mlp_layer(config, layer_number, post_norm=_PostNorm):
    from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add

    return BeamMLPLayer(
        config,
        BeamTransformerLayerSubmodules(
            mlp=_Branch,
            mlp_bda=get_bias_dropout_add,
            post_self_attn_layernorm=post_norm,
            post_mlp_layernorm=post_norm,
        ),
        layer_number=layer_number,
        pg_collection=SimpleNamespace(tp=None, pp=None),
        add_layer_offset=False,
    )


@pytest.mark.parametrize("beam_layer", [0, 3])
@pytest.mark.parametrize(
    "post_norm,depth_scaling", [(True, True), (True, False), (False, True), (False, False)]
)
def test_split_layers_forward_backward(beam_layer, post_norm, depth_scaling):
    """Beam layer ``i`` = attention layer ``2i + 1`` then MLP layer ``2i + 2``; adds at ``2i + 2`` and ``2i + 3``."""
    torch.manual_seed(42)
    config = _layer_config(post_norm, depth_scaling)
    attn = _attention_layer(config, 2 * beam_layer + 1)
    mlp = _mlp_layer(config, 2 * beam_layer + 2)
    if post_norm:
        assert isinstance(attn.post_self_attn_layernorm, _PostNorm)
        assert isinstance(mlp.post_mlp_layernorm, _PostNorm)
    else:
        assert attn.post_self_attn_layernorm is None and mlp.post_mlp_layernorm is None
    # Each layer only builds the norm of the sublayer it owns.
    assert attn.post_mlp_layernorm is None and mlp.post_self_attn_layernorm is None
    x = torch.randn(5, 2, 8, requires_grad=True)
    hidden, _ = attn(x)
    actual, _ = mlp(hidden)
    expected = x
    for index, (branch, norm) in enumerate(
        [(attn.self_attention, attn.post_self_attn_layernorm), (mlp.mlp, mlp.post_mlp_layernorm)],
        start=2 * beam_layer + 2,
    ):
        out = torch.nn.functional.linear(expected, branch.weight, branch.bias)
        if post_norm:
            out = out * torch.rsqrt(out.square().mean(-1, keepdim=True) + config.layernorm_epsilon)
            out = out * norm.weight
        expected = (
            out / math.sqrt(index) + expected * math.sqrt((index - 1) / index)
            if depth_scaling
            else out + expected
        )
    torch.testing.assert_close(actual, expected)
    params = (x, *attn.parameters(), *mlp.parameters())
    actual_grads = torch.autograd.grad(actual.square().sum(), params)
    expected_grads = torch.autograd.grad(expected.square().sum(), params)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-4, atol=1e-5)
        assert torch.isfinite(actual_grad).all() and actual_grad.count_nonzero() > 0


@pytest.mark.parametrize("factory", [_attention_layer, _mlp_layer])
def test_beam_layer_released_without_cyclic_gc(factory):
    """A forked worker must not inherit a dead layer still holding process groups."""
    layer = factory(_layer_config(post_norm=True, depth_scaling=True), 1)
    ref = weakref.ref(layer)
    del layer
    assert ref() is None


def test_absent_sublayer_keeps_its_identity_bda():
    from megatron.core.transformer.identity_op import IdentityFuncOp

    config = _layer_config(True, True)
    assert isinstance(_attention_layer(config, 1).mlp_bda, IdentityFuncOp)
    assert isinstance(_mlp_layer(config, 2).self_attn_bda, IdentityFuncOp)


@pytest.mark.unit
@pytest.mark.parametrize(
    "factory,scope", [(_attention_layer, "attn"), (_mlp_layer, "mlp"), (_mlp_layer, "moe")]
)
@pytest.mark.parametrize("post_norm", [False, True])
@pytest.mark.parametrize("whole_layer", [False, True])
def test_graph_replay_hooks_cover_captured_parameters(factory, scope, post_norm, whole_layer):
    from megatron.training.utils.cuda_graph import set_cuda_graph_modules

    layer = factory(_layer_config(post_norm, True), 1)
    if scope == "moe":
        layer.is_moe_layer = True
    set_cuda_graph_modules(layer.config, [] if whole_layer else [scope])
    called = []
    layer.setup_manual_hooks(lambda: lambda module: called.append(module))
    for hook, args in layer.te_cuda_graph_manual_hooks:
        hook(*args)
    expected = [
        module
        for module in layer.modules()
        if next(module.parameters(recurse=False), None) is not None
    ]
    assert {id(module) for module in called} == {id(module) for module in expected}
    assert len(called) == len(expected)


@pytest.mark.unit
@pytest.mark.parametrize("scopes", [["moe_router"], ["moe_router", "moe_preprocess"]])
def test_router_graph_hooks_leave_eager_post_norm_outside_capture(scopes):
    from megatron.training.utils.cuda_graph import set_cuda_graph_modules

    layer = _mlp_layer(_layer_config(True, True), 2)
    # Use the inherited MoE hook selection with real parameter-owning modules.
    layer.is_moe_layer = True
    layer.mlp.router = torch.nn.Linear(8, 4, bias=False)
    set_cuda_graph_modules(layer.config, scopes)
    layer.setup_manual_hooks(lambda: lambda module: None)
    covered = [args[0] for _, args in layer.te_cuda_graph_manual_hooks]
    assert layer.post_mlp_layernorm not in covered
    assert layer.mlp.router in covered


def test_depth_scaling_rejects_a_layer_with_both_sublayers():
    from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add

    submodules = BeamTransformerLayerSubmodules(
        self_attention=_Branch,
        self_attn_bda=get_bias_dropout_add,
        mlp=_Branch,
        mlp_bda=get_bias_dropout_add,
        post_self_attn_layernorm=_PostNorm,
        post_mlp_layernorm=_PostNorm,
    )
    with pytest.raises(NotImplementedError, match="split hybrid layers"):
        BeamTransformerLayer(
            _layer_config(True, True),
            submodules,
            layer_number=1,
            pg_collection=SimpleNamespace(tp=None, pp=None),
        )


def test_dropout_follows_the_post_norm():
    """bias -> norm -> dropout -> add: normalizing after dropout would undo its 1/(1-p) rescale."""
    torch.manual_seed(0)
    layer = _attention_layer(_layer_config(True, False, hidden_dropout=0.5), 1).train()
    bda = layer.self_attn_bda(True, False)
    out, residual = torch.randn(64, 1, 8), torch.zeros(64, 1, 8)
    torch.manual_seed(1)
    got = bda((out, None), residual, 0.5)
    torch.manual_seed(1)
    expected = torch.nn.functional.dropout(layer.post_self_attn_layernorm(out), p=0.5)
    torch.testing.assert_close(got, expected)


def test_enabled_post_norm_needs_a_norm_module():
    from megatron.core.transformer.identity_op import IdentityOp

    with pytest.raises(ValueError, match="normalization module"):
        _attention_layer(_layer_config(True, False), 1, post_norm=IdentityOp)


def test_state_dict_names_match_the_bridge_mappings():
    config = _layer_config(True, True)
    assert "post_self_attn_layernorm.weight" in _attention_layer(config, 1).state_dict()
    assert "post_mlp_layernorm.weight" in _mlp_layer(config, 2).state_dict()


# ---------------------------------------------------------------------------
# fp32 router
# ---------------------------------------------------------------------------

ROUTER = dict(
    num_layers=2,
    hidden_size=12,
    num_attention_heads=4,
    num_moe_experts=4,
    moe_router_topk=2,
    moe_router_load_balancing_type="aux_loss",
    moe_aux_loss_coeff=0,
    moe_token_dispatcher_type="alltoall",
    use_cpu_initialization=True,
    bf16=True,
    params_dtype=torch.bfloat16,
    add_bias_linear=False,  # tests that want a router bias opt in
)


def _router_config(**kw):
    return _config(**{**ROUTER, **kw})


def _cpu_router(config):
    return BeamTopKRouter(config, pg_collection=ProcessGroupCollection())


class TestRouterParameters:
    @pytest.mark.parametrize("flag", [False, True])
    @pytest.mark.parametrize("with_bias", [False, True])
    def test_parameter_dtype_and_marks(self, flag, with_bias):
        cfg = _router_config(
            moe_router_fp32_params=flag, moe_router_dtype="fp32", add_bias_linear=with_bias
        )
        router = _cpu_router(cfg)
        expected = torch.float32 if flag else torch.bfloat16
        assert (router.bias is not None) == with_bias
        for param in router.parameters():
            assert param.dtype == expected
            assert getattr(param, "keep_in_fp32", False) == flag
            assert param.sequence_parallel is False

    def test_float16_wrapper_keeps_router_fp32(self):
        cfg = _router_config(
            moe_router_fp32_params=True, moe_router_dtype="fp32", add_bias_linear=True
        )
        wrapped = Float16Module(cfg, _cpu_router(cfg))
        assert wrapped.module.weight.dtype == wrapped.module.bias.dtype == torch.float32


@pytest.mark.unit
class TestExpertBiasUpdates:
    @pytest.fixture(autouse=True)
    def _cpu_buffers(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")

    @staticmethod
    def _router(rate):
        return _cpu_router(
            _router_config(
                moe_router_enable_expert_bias=True,
                moe_router_bias_update_rate=rate,
                moe_router_score_function="sigmoid",
                moe_router_load_balancing_type="none",
            )
        )

    def test_fixed_bias_preserves_routing_without_update_collective(self):
        from megatron.core.distributed.finalize_model_grads import _update_router_expert_bias

        router = self._router(0.0)
        router.expert_bias.copy_(torch.tensor([0.2, -0.1, 0.3, -0.2]))
        logits = torch.zeros(3, 4, requires_grad=True)
        probs, routing = router.routing(logits)
        expected_routing = torch.tensor([[True, False, True, False]]).expand(3, -1)
        torch.testing.assert_close(routing, expected_routing)
        before = router.expert_bias.clone()
        with mock.patch(
            "torch.distributed.all_reduce",
            side_effect=AssertionError("Fixed bias needs no collective"),
        ):
            _update_router_expert_bias([router], router.config, tp_dp_cp_group=object())
        torch.testing.assert_close(router.expert_bias, before, rtol=0, atol=0)
        after_probs, after_routing = router.routing(logits)
        torch.testing.assert_close(after_probs, probs, rtol=0, atol=0)
        torch.testing.assert_close(after_routing, routing)

    def test_nonzero_rate_keeps_native_collective_and_update(self):
        from megatron.core.distributed.finalize_model_grads import _update_router_expert_bias

        router = self._router(0.1)
        router.local_tokens_per_expert.copy_(torch.tensor([0, 2, 4, 2]))
        group = object()
        with mock.patch("torch.distributed.all_reduce") as reduce:
            _update_router_expert_bias([router], router.config, tp_dp_cp_group=group)
        reduce.assert_called_once()
        assert reduce.call_args.kwargs["group"] is group
        torch.testing.assert_close(router.expert_bias, torch.tensor([0.1, 0.0, -0.1, 0.0]))

    @pytest.mark.parametrize("rate", [0.0, 0.1])
    def test_checkpoint_retains_bias_and_reconstructs_update_behavior(self, rate):
        router = self._router(rate)
        router.expert_bias.copy_(torch.tensor([0.2, -0.1, 0.3, -0.2]))
        state = router.state_dict()
        assert "expert_bias" in state
        assert "local_tokens_per_expert" not in state
        restored = self._router(rate)
        restored.load_state_dict(state, strict=True)
        torch.testing.assert_close(restored.expert_bias, router.expert_bias, rtol=0, atol=0)
        assert restored.frozen_expert_bias is (rate == 0.0)

    def test_disabled_bias_keeps_normal_construction(self):
        router = _cpu_router(_router_config(moe_router_enable_expert_bias=False))
        assert router.expert_bias is None and not router.frozen_expert_bias


class TestGatingTorchPath:
    """Force the torch GEMM path even when TE is installed."""

    @pytest.fixture(autouse=True)
    def _torch_path(self, monkeypatch):
        from megatron.core.transformer.moe import moe_utils

        monkeypatch.setattr(moe_utils, "te_general_gemm", None)

    @pytest.mark.parametrize("flag", [False, True])
    def test_loaded_weights_logits_and_gradients(self, flag):
        router = _cpu_router(_router_config(moe_router_fp32_params=flag, moe_router_dtype="fp32"))
        raw = torch.randn(4, 12, generator=torch.Generator().manual_seed(0))
        assert not torch.equal(raw.bfloat16().float(), raw)
        with torch.no_grad():
            router.weight.copy_(raw)
        assert torch.equal(router.weight.float(), raw) == flag
        expected_weight = raw if flag else raw.bfloat16().float()
        x = torch.randn(5, 12).bfloat16().requires_grad_(True)
        logits = beam_router_gating_linear(x, router.weight, router.bias, torch.float32)
        assert logits.dtype == torch.float32
        torch.testing.assert_close(logits, x.float() @ expected_weight.t(), rtol=0, atol=0)
        logits.sum().backward()
        assert router.weight.grad.dtype == router.weight.dtype
        assert x.grad.dtype == torch.bfloat16
        torch.testing.assert_close(
            router.weight.grad, (torch.ones(5, 4).t() @ x.float()).to(router.weight.dtype)
        )

    def test_router_gating_uses_the_bridge_function(self):
        router = _cpu_router(_router_config(moe_router_fp32_params=True, moe_router_dtype="fp32"))
        x = torch.randn(3, 12).bfloat16()
        with mock.patch.object(
            modeling_beam, "beam_router_gating_linear", wraps=beam_router_gating_linear
        ) as spy:
            with mock.patch("torch.cuda.current_device", return_value="cpu"):
                logits = router.gating(x)
        spy.assert_called_once()
        assert logits.dtype == torch.float32


@pytest.mark.unit
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available"),
        ),
    ],
)
@pytest.mark.parametrize("router_dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("backward_autocast", [False, True])
def test_router_dtype_survives_autocast(device, router_dtype, with_bias, backward_autocast):
    generator = torch.Generator(device=device).manual_seed(29)
    inp = torch.randn(17, 12, device=device, generator=generator).bfloat16().requires_grad_(True)
    weight = torch.randn(4, 12, device=device, generator=generator, requires_grad=True)
    bias = (
        torch.randn(4, device=device, generator=generator, requires_grad=True)
        if with_bias
        else None
    )
    with torch.autocast(device_type=device, dtype=torch.bfloat16):
        actual = beam_router_gating_linear(inp, weight, bias, router_dtype)
    assert actual.dtype == router_dtype
    with torch.autocast(device_type=device, enabled=False):
        expected = torch.nn.functional.linear(
            inp.to(router_dtype),
            weight.to(router_dtype),
            bias.to(router_dtype) if bias is not None else None,
        )
    torch.testing.assert_close(actual, expected)
    grad = torch.randn(actual.shape, device=device, dtype=router_dtype, generator=generator)
    params = (inp, weight, bias) if with_bias else (inp, weight)
    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=backward_autocast):
        actual_grads = torch.autograd.grad(actual, params, grad)
    with torch.autocast(device_type=device, enabled=False):
        expected_grads = torch.autograd.grad(expected, params, grad)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        assert actual_grad.dtype == expected_grad.dtype
        torch.testing.assert_close(actual_grad, expected_grad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize(
    "router_dtype,weight_dtype",
    [
        (torch.bfloat16, torch.bfloat16),
        (torch.float32, torch.bfloat16),
        (torch.float64, torch.bfloat16),
        (torch.float32, torch.float32),
    ],
)
def test_router_gating_linear_matches_reference(router_dtype, weight_dtype):
    """Compare against FP64 under an explicit FP32 math policy, including loaded FP32 weights."""
    precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        torch.manual_seed(0)
        input_shape, experts = (
            ((3, 2, 12), 4) if weight_dtype == torch.float32 else ((4096, 7168), 256)
        )
        inp = torch.randn(input_shape, dtype=torch.bfloat16, device="cuda").requires_grad_(True)
        weight = torch.randn(
            (experts, input_shape[-1]), dtype=weight_dtype, device="cuda"
        ).requires_grad_(True)
        grad = torch.randn((*input_shape[:-1], experts), dtype=router_dtype, device="cuda")
        out = beam_router_gating_linear(inp, weight, None, router_dtype)
        assert out.dtype == router_dtype
        out.backward(grad)
        assert inp.grad.dtype == inp.dtype and weight.grad.dtype == weight.dtype

        ref_inp, ref_weight = inp.detach().double().requires_grad_(
            True
        ), weight.detach().double().requires_grad_(True)
        ref = ref_inp @ ref_weight.t()
        ref.backward(grad.double())
        tols = dict(rtol=2.0e-2, atol=1.0e-4 if weight_dtype == torch.float32 else 1.0e-3)
        torch.testing.assert_close(out.double(), ref, **tols)
        torch.testing.assert_close(inp.grad.double(), ref_inp.grad, rtol=2.0e-2, atol=1.0e-1)
        torch.testing.assert_close(weight.grad.double(), ref_weight.grad, rtol=2.0e-2, atol=1.0)
    finally:
        torch.set_float32_matmul_precision(precision)


@pytest.mark.unit
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("matmul_precision", ["highest", "high"])
def test_fp32_router_matches_hf_gating_and_expert_selection(matmul_precision):
    """Production-width FP32 weights must follow HF's F.linear math policy, including gradients."""
    precision = torch.get_float32_matmul_precision()
    teardown = _distributed_context()
    try:
        torch.set_float32_matmul_precision(matmul_precision)
        generator = torch.Generator(device="cuda").manual_seed(1234)
        router = _cpu_router(
            _router_config(
                hidden_size=5120,
                num_attention_heads=48,
                num_query_groups=8,
                kv_channels=128,
                num_moe_experts=256,
                moe_router_topk=8,
                moe_router_num_groups=8,
                moe_router_group_topk=4,
                moe_router_topk_scaling_factor=2.5,
                moe_router_score_function="sigmoid",
                moe_router_load_balancing_type="none",
                moe_router_enable_expert_bias=True,
                moe_router_bias_update_rate=0.0,
                moe_router_dtype="fp32",
                moe_router_fp32_params=True,
                moe_router_fusion=False,
            )
        ).cuda()
        raw_weight = torch.randn(256, 5120, generator=generator, device="cuda") * 0.02
        assert not torch.equal(raw_weight.bfloat16().float(), raw_weight)
        router.load_state_dict(
            {
                "weight": raw_weight,
                "expert_bias": torch.linspace(-0.18, 0.18, 256, device="cuda").roll(73),
            },
            strict=True,
        )
        inp = torch.randn(1024, 1, 5120, generator=generator, device="cuda", dtype=torch.bfloat16)
        inp.requires_grad_()
        ref_inp = inp.detach().clone().requires_grad_()
        ref_weight = raw_weight.detach().clone().requires_grad_()
        expected = torch.nn.functional.linear(ref_inp.float(), ref_weight)
        actual = router.gating(inp)
        upstream = torch.randn(expected.shape, generator=generator, device="cuda") / 16
        actual.backward(upstream)
        expected.backward(upstream)
        assert actual.dtype == router.weight.dtype == router.weight.grad.dtype == torch.float32
        assert inp.grad.dtype == torch.bfloat16
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(router.weight.grad, ref_weight.grad, rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(
            inp.grad, ref_inp.grad, rtol=2 * torch.finfo(torch.bfloat16).eps, atol=2e-6
        )

        # Independent HF group selection: correction bias selects experts but never weights them.
        scores = expected.detach().reshape(-1, 256).sigmoid()
        selection = scores + router.expert_bias
        grouped = selection.reshape(-1, 8, 32)
        group_scores = grouped.topk(2, dim=-1).values.sum(-1)
        groups = group_scores.topk(4, dim=-1).indices
        allowed = torch.zeros_like(group_scores, dtype=torch.bool).scatter(1, groups, True)
        masked = selection.masked_fill(
            ~allowed[:, :, None].expand_as(grouped).reshape_as(selection), -torch.inf
        )
        experts = masked.topk(8, dim=-1).indices
        sorted_groups = group_scores.sort(descending=True).values
        sorted_experts = masked.sort(descending=True).values
        assert ((sorted_groups[:, 3] - sorted_groups[:, 4]) > 0).all()
        assert ((sorted_experts[:, 7] - sorted_experts[:, 8]) > 0).all()
        expected_routes = torch.zeros_like(scores, dtype=torch.bool).scatter(1, experts, True)
        selected_probs = scores.gather(1, experts)
        selected_probs = selected_probs / (selected_probs.sum(-1, keepdim=True) + 1e-20) * 2.5
        expected_probs = torch.zeros_like(scores).scatter(1, experts, selected_probs)
        probs, routes = router.routing(actual.detach())
        torch.testing.assert_close(routes, expected_routes, rtol=0, atol=0)
        torch.testing.assert_close(probs, expected_probs, rtol=2e-5, atol=2e-6)
    finally:
        torch.set_float32_matmul_precision(precision)
        teardown()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize(
    "router_dtype", [torch.float32, torch.bfloat16], ids=["fp32_router", "bf16_router"]
)
@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.bfloat16])
def test_router_gating_backward_accepts_expanded_grad_output(weight_dtype, router_dtype):
    """A stride-0 gradient from sum().backward() must match the contiguous case.

    An FP32 router dtype runs Torch GEMMs. A BF16 one runs Transformer Engine's general_gemm,
    which reads raw storage, so that path relies on the backward making the gradient contiguous.
    """
    from megatron.core.transformer.moe import moe_utils

    if router_dtype is torch.bfloat16 and moe_utils.te_general_gemm is None:
        pytest.skip("Transformer Engine's general_gemm is not available")
    x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], device="cuda").bfloat16()
    w0 = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], device="cuda").to(weight_dtype)
    expected_w = torch.tensor([[5.0, 7.0, 9.0], [5.0, 7.0, 9.0]], device="cuda")
    expected_x = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]], device="cuda")
    for kind in ("contiguous", "expanded"):
        w = w0.clone().requires_grad_(True)
        xi = x.clone().requires_grad_(True)
        out = beam_router_gating_linear(xi, w, None, router_dtype)
        if kind == "contiguous":
            out.backward(torch.ones_like(out))
        else:
            out.sum().backward()
        torch.testing.assert_close(w.grad.float(), expected_w, rtol=0, atol=0, msg=kind)
        torch.testing.assert_close(xi.grad.float(), expected_x, rtol=0, atol=0, msg=kind)


@pytest.mark.unit
class TestDistributedOptimizerGroupIndexMap:
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    def test_frozen_optimizer_after_fp32_router_construction(self):
        """A Beam router must not break empty optimizers used for frozen model chunks."""
        from megatron.core.distributed import DistributedDataParallelConfig
        from megatron.core.optimizer import OptimizerConfig
        from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer

        teardown = _distributed_context()
        try:
            _cpu_router(_router_config(moe_router_fp32_params=True, moe_router_dtype="fp32"))
            optimizer = DistributedOptimizer(
                optimizer=None,
                config=OptimizerConfig(bf16=True, use_distributed_optimizer=True),
                grad_scaler=None,
                init_state_fn=None,
                model_chunks=[SimpleNamespace(ddp_config=DistributedDataParallelConfig())],
                per_model_buffers={},
                data_parallel_group=torch.distributed.group.WORLD,
                data_parallel_group_gloo=None,
                data_parallel_group_idx=0,
                distributed_optimizer_instance_id=0,
            )
            assert optimizer.is_stub_optimizer
            assert optimizer.get_parameters() == []
            optimizer.zero_grad()
        finally:
            teardown()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    def test_mixed_dtype_param_group_lookup(self):
        """Mixed bf16/fp32 groups must resolve each parameter to its own optimizer shard."""
        from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
        from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
        from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
        from megatron.core.transformer.transformer_config import TransformerConfig

        teardown = _distributed_context()
        try:

            class Mixed(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.a = torch.nn.Linear(
                        64, 64, bias=False, dtype=torch.bfloat16, device="cuda"
                    )
                    self.gate = _cpu_router(
                        _router_config(
                            hidden_size=64,
                            num_moe_experts=8,
                            moe_router_fp32_params=True,
                            moe_router_dtype="fp32",
                        )
                    ).cuda()
                    self.b = torch.nn.Linear(
                        64, 32, bias=False, dtype=torch.bfloat16, device="cuda"
                    )

            model = Mixed()
            fills = {"a.weight": 1.0, "gate.weight": 2.0, "b.weight": 3.0}
            with torch.no_grad():
                for name, param in model.named_parameters():
                    param.fill_(fills[name])
            ddp = DistributedDataParallel(
                TransformerConfig(num_attention_heads=1, num_layers=1, bf16=True),
                DistributedDataParallelConfig(use_distributed_optimizer=True),
                model,
            )
            optim = get_megatron_optimizer(
                OptimizerConfig(
                    optimizer="adam", lr=1e-3, bf16=True, use_distributed_optimizer=True
                ),
                [ddp],
            )
            dist_optim = (
                optim.chained_optimizers[0] if hasattr(optim, "chained_optimizers") else optim
            )
            assert isinstance(dist_optim, DistributedOptimizer)
            names = {id(param): name for name, param in model.named_parameters()}
            for model_param in dist_optim.model_param_gbuf_map:
                name = names[id(model_param)]
                main = dist_optim._get_main_param_and_optimizer_states(model_param)["param"]
                local = dist_optim._get_model_param_range_map(model_param)["gbuf_local"]
                assert main.numel() == local.end - local.start, (name, main.numel(), local)
                assert main.dtype == torch.float32, (name, main.dtype)
                assert torch.all(main == fills[name]), (name, main.unique().tolist())
        finally:
            teardown()


# ---------------------------------------------------------------------------
# Layer spec
# ---------------------------------------------------------------------------


def _spec_config(**kw):
    defaults = dict(
        num_layers=8,  # 4 Beam layers: attention + MLP each
        hidden_size=64,
        num_attention_heads=4,
        num_query_groups=2,
        num_moe_experts=8,
        moe_grouped_gemm=True,
        moe_token_dispatcher_type="alltoall",
        qk_layernorm=True,
        normalization="RMSNorm",
        attention_output_gate=True,
        attention_output_gate_bias=True,
        moe_router_dtype="fp32",
        moe_router_fp32_params=True,
        post_self_attn_layernorm=True,
        post_mlp_layernorm=True,
        depth_scaled_residual=True,
        no_rope_freq=[0, 0, 1, 0, 0, 0, 1, 0],
        ssmax=True,
    )
    defaults.update(kw)
    return _config(**defaults)


def test_hybrid_stack_spec_uses_the_beam_modules():
    from megatron.core.models.hybrid.hybrid_block import HybridStack
    from megatron.core.transformer.identity_op import IdentityOp
    from megatron.core.transformer.mlp import MLP
    from megatron.core.transformer.moe.moe_layer import MoELayer

    spec = beam_hybrid_stack_spec(_spec_config())
    assert spec.module is HybridStack
    attention, mlp, moe = (
        spec.submodules.attention_layer,
        spec.submodules.mlp_layer,
        spec.submodules.moe_layer,
    )
    for layer_spec, module in (
        (attention, BeamTransformerLayer),
        (mlp, BeamMLPLayer),
        (moe, BeamMoETransformerLayer),
    ):
        assert layer_spec.module is module
        assert isinstance(layer_spec.submodules, BeamTransformerLayerSubmodules)

    sub = attention.submodules
    assert sub.self_attention.module is BeamSelfAttention
    assert sub.self_attention.submodules.core_attention is modeling_beam.BeamTEDotProductAttention
    assert sub.self_attention.submodules.q_layernorm is not IdentityOp
    assert sub.post_self_attn_layernorm is modeling_beam.TENorm
    assert sub.mlp is IdentityOp

    sub = mlp.submodules
    mlp_cls = getattr(sub.mlp, "module", getattr(sub.mlp, "func", None))
    assert sub.self_attention is IdentityOp and getattr(mlp_cls, "__self__", mlp_cls) is MLP
    assert sub.post_mlp_layernorm is modeling_beam.TENorm

    sub = moe.submodules
    assert sub.self_attention is IdentityOp and sub.pre_mlp_layernorm is not IdentityOp
    assert sub.mlp.func is MoELayer and sub.mlp.keywords["submodules"].router is BeamTopKRouter
    assert sub.post_mlp_layernorm is modeling_beam.TENorm


def test_hybrid_stack_spec_without_experts_has_no_moe_layer():
    spec = beam_hybrid_stack_spec(_spec_config(num_moe_experts=None, moe_router_fp32_params=False))
    assert spec.submodules.moe_layer is None


def test_hybrid_stack_spec_validates_the_config():
    config = _spec_config()
    config.attention_output_gate = False
    with pytest.raises(ValueError, match="attention_output_gate_bias requires"):
        beam_hybrid_stack_spec(config)


def test_hybrid_stack_spec_requires_transformer_engine():
    with pytest.raises(NotImplementedError, match="Transformer Engine"):
        beam_hybrid_stack_spec(_spec_config(transformer_impl="local"))


# ---------------------------------------------------------------------------
# SSMax inside a real SelfAttention (GPU)
# ---------------------------------------------------------------------------

SEQ, BATCH, HEADS, HDIM = 8, 2, 4, 16


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
class TestSSMaxInSelfAttention:
    """The query that reaches TE attention is exactly the unscaled query times the SSMax factor."""

    def setup_method(self, method):
        from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

        self._teardown = _distributed_context()
        model_parallel_cuda_manual_seed(1234)
        torch.manual_seed(0)

    def teardown_method(self, method):
        self._teardown()

    def _attention(self, nope, **kw):
        from megatron.core.transformer.enums import AttnMaskType

        defaults = dict(
            num_layers=1,
            hidden_size=HEADS * HDIM,
            num_attention_heads=HEADS,
            kv_channels=HDIM,
            use_cpu_initialization=True,
            bf16=False,
            params_dtype=torch.float32,
            attention_dropout=0.0,
            hidden_dropout=0.0,
            no_rope_freq=[int(nope)],
            ssmax=nope,
        )
        defaults.update(kw)
        config = _config(**defaults)
        spec = beam_hybrid_stack_spec(config).submodules.attention_layer.submodules.self_attention
        attn = BeamSelfAttention(
            config=config,
            submodules=spec.submodules,
            layer_number=1,
            attn_mask_type=AttnMaskType.causal,
        )
        return attn.cuda().eval()

    def _queries(self, attn, hidden, **kwargs):
        """Queries handed to TE with the SSMax hook off and on."""
        te_forward = modeling_beam.TEDotProductAttention.forward
        queries, outputs = [], []

        def spy(module, query, *args, **kw):
            queries.append(query.detach().clone())
            return te_forward(module, query, *args, **kw)

        with (
            torch.no_grad(),
            mock.patch.object(modeling_beam.TEDotProductAttention, "forward", spy),
        ):
            for flag in (False, True):
                attn.core_attention._beam_ssmax = flag
                outputs.append(attn(hidden, attention_mask=None, **kwargs)[0])
        return queries, outputs

    def test_only_nope_layers_are_scaled(self):
        attn = self._attention(nope=False)
        assert attn.core_attention._beam_ssmax is False
        assert isinstance(attn.core_attention, modeling_beam.BeamTEDotProductAttention)

    def test_query_scaling_on_a_nope_layer(self):
        attn = self._attention(nope=True)
        hidden = torch.randn(SEQ, BATCH, HEADS * HDIM, device="cuda")
        (q_base, q_on), (out_base, out_on) = self._queries(attn, hidden)
        positions = torch.arange(SEQ, device="cuda", dtype=torch.float32)
        scale = torch.exp(0.1 * torch.log1p((positions + 1) / 2048)).view(SEQ, 1, 1, 1)
        expected = q_base * scale
        assert not torch.equal(expected, q_base) and not torch.equal(out_base, out_on)
        torch.testing.assert_close(q_on, expected, rtol=0, atol=0)

    def test_packed_thd_query_uses_per_sequence_positions(self):
        """thd batch of two sequences: the scale restarts at the second sequence."""
        from megatron.core.packed_seq_params import PackedSeqParams

        cu = torch.tensor([0, 128, 320], dtype=torch.int32, device="cuda")
        packed = PackedSeqParams(
            qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_q=192, max_seqlen_kv=192
        )
        attn = self._attention(
            nope=True, bf16=True, params_dtype=torch.bfloat16
        )  # fused thd attention needs bf16
        hidden = torch.randn(320, 1, HEADS * HDIM, device="cuda", dtype=torch.bfloat16)
        (q_base, q_on), _ = self._queries(attn, hidden, packed_seq_params=packed)
        assert q_base.dim() == 3 and q_base.shape[0] == 320
        positions = torch.cat([torch.arange(128), torch.arange(192)]).cuda().float()
        scale = torch.exp(0.1 * torch.log1p((positions + 1) / 2048)).view(320, 1, 1)
        expected = (q_base.float() * scale).to(q_base.dtype)
        assert not torch.equal(expected, q_base)
        torch.testing.assert_close(q_on, expected, rtol=0, atol=0)

    def test_gate_bias_is_applied_per_head(self):
        attn = self._attention(
            nope=False, attention_output_gate=True, attention_output_gate_bias=True
        )
        assert isinstance(attn.output_gate_bias, AttentionOutputGateBias)
        hidden = torch.randn(SEQ, BATCH, HEADS * HDIM, device="cuda")
        with torch.no_grad():
            before = attn(hidden, attention_mask=None)[0]
            attn.output_gate_bias.bias.copy_(torch.linspace(-2.0, 2.0, HEADS))
            after = attn(hidden, attention_mask=None)[0]
        assert not torch.equal(before, after)
