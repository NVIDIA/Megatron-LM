# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.


import math
from types import SimpleNamespace

import pytest
import torch

import megatron.core.parallel_state as parallel_state
import megatron.core.transformer.multi_latent_attention as mla_module
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.attention import CrossAttention
from megatron.core.transformer.dot_product_attention import DotProductAttention
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.multi_latent_attention import MLASelfAttention
from megatron.core.transformer.transformer_config import MLATransformerConfig
from tests.unit_tests.test_utilities import Utils

""" 

@pytest.fixture
def core_attention(transformer_config):
    return CrossAttention(transformer_config)


class TestCoreAttention:
    def test_constructor(self, core_attention):
        assert isinstance(core_attention, CrossAttention)
        assert core_attention.layer_number == 1

        num_weights = sum([p.numel() for p in core_attention.parameters()])
        assert num_weights == 0

    def test_cpu_forward(self, core_attention):
        # we can't currently do this because the global memory buffer is on GPU
        pass

    def test_gpu_forward(self, core_attention):

        # destroy_global_memory_buffer()
        # _set_global_memory_buffer()
        # model_parallel_cuda_manual_seed(123)

        core_attention.cuda()
        config = core_attention.config
        sequence_length = 32
        micro_batch_size = 2
        # query_layer (float): [sequence_length, micro_batch_size, num_attention_heads, hidden_size / num_attention_heads]
        query_layer = torch.ones(
            (
                sequence_length,
                micro_batch_size,
                config.num_attention_heads,
                config.hidden_size // config.num_attention_heads,
            )
        ).cuda()

        key_layer = torch.ones_like(query_layer).cuda()

        value_layer = torch.ones_like(query_layer).cuda()

        attention_mask = torch.ones((1, 1, sequence_length, sequence_length), dtype=bool).cuda()

        context_layer = core_attention(
            query_layer=query_layer, key_layer=key_layer, value_layer=value_layer, attention_mask=attention_mask
        )

        assert context_layer.shape[0] == sequence_length
        assert context_layer.shape[1] == micro_batch_size
        assert context_layer.shape[2] == config.hidden_size
        assert context_layer.device.type == 'cuda'
        assert context_layer.dtype == torch.float32

"""


@pytest.mark.single_rank
class TestDotProductAttentionSoftcap:
    """The cap must reach the softmax at the configured magnitude.

    apply_query_key_layer_scaling divides softmax_scale by layer_number and defers the
    matching multiply to scale_mask_softmax, so a cap applied between the two has to be
    divided as well. Otherwise the softmax sees an effective cap of cap * layer_number,
    which grows with depth and quietly stops capping in the layers that need it most.
    """

    _CAP = 0.5
    _LAYER_NUMBER = 8

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def _attention(self, qk_layer_scaling, cap=_CAP):
        config = TransformerConfig(
            num_layers=1,
            hidden_size=128,
            num_attention_heads=4,
            use_cpu_initialization=True,
            fp16=True,
            params_dtype=torch.float16,
            attn_logit_softcapping=cap,
            apply_query_key_layer_scaling=qk_layer_scaling,
            # Dropout would give each forward a different mask, which both hides the cap
            # difference and satisfies the separation check below on noise alone.
            attention_dropout=0.0,
        )
        return DotProductAttention(
            config=config,
            layer_number=self._LAYER_NUMBER,
            attn_mask_type=AttnMaskType.causal,
            attention_type="self",
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(required_pgs=['tp']),
        ).cuda()

    def _qkv(self, seed=7):
        torch.manual_seed(seed)
        # Large values so the logits saturate the cap; that is where a wrong magnitude shows.
        shape = (16, 2, 4, 32)
        return tuple(
            (8.0 * torch.randn(shape, dtype=torch.float16, device="cuda")) for _ in range(3)
        )

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_cap_magnitude_is_independent_of_qk_layer_scaling(self):
        """The same configured cap must produce the same attention either way."""
        q, k, v = self._qkv()
        without = self._attention(qk_layer_scaling=False)(q, k, v, None).float()
        with_scaling = self._attention(qk_layer_scaling=True)(q, k, v, None).float()

        # Anti-vacuity: a cap that is wrong by exactly layer_number must be distinguishable,
        # otherwise this comparison would pass no matter what the code did.
        wrong = self._attention(qk_layer_scaling=False, cap=self._CAP * self._LAYER_NUMBER)(
            q, k, v, None
        ).float()
        assert (without - wrong).abs().max() > 1e-3, "inputs do not separate the two caps"

        torch.testing.assert_close(with_scaling, without, rtol=1e-2, atol=1e-2)


class TestDotProductAttentionAsymmetricChannels:
    """DotProductAttention must honor separate k_channels and v_channels (e.g. MLA)."""

    @staticmethod
    def _make_attention(
        config, *, tp_size=1, k_channels=None, v_channels=None, softmax_scale=None, layer_number=1
    ):
        pg_collection = ProcessGroupCollection(tp=SimpleNamespace(size=lambda: tp_size))
        return DotProductAttention(
            config=config,
            layer_number=layer_number,
            attn_mask_type=AttnMaskType.causal,
            attention_type="self",
            softmax_scale=softmax_scale,
            pg_collection=pg_collection,
            k_channels=k_channels,
            v_channels=v_channels,
        )

    @pytest.mark.single_rank
    def test_channel_attributes_and_default_softmax_scale(self):
        config = TransformerConfig(
            num_layers=1, hidden_size=512, num_attention_heads=8, use_cpu_initialization=True
        )
        assert config.kv_channels == 64

        default_attn = self._make_attention(config)
        assert default_attn.hidden_size_per_attention_head == 64
        assert default_attn.hidden_size_per_attention_head_v == 64
        assert default_attn.hidden_size_per_partition == 8 * 64
        assert default_attn.softmax_scale == pytest.approx(1.0 / math.sqrt(64))

        mla_attn = self._make_attention(config, tp_size=2, k_channels=192, v_channels=128)
        assert mla_attn.hidden_size_per_attention_head == 192
        assert mla_attn.hidden_size_per_attention_head_v == 128
        assert mla_attn.hidden_size_per_partition == 4 * 128
        assert mla_attn.softmax_scale == pytest.approx(1.0 / math.sqrt(192))

        k_only_attn = self._make_attention(config, k_channels=192)
        assert k_only_attn.hidden_size_per_attention_head == 192
        assert k_only_attn.hidden_size_per_attention_head_v == 64
        assert k_only_attn.hidden_size_per_partition == 8 * 64
        assert k_only_attn.softmax_scale == pytest.approx(1.0 / math.sqrt(192))

        v_only_attn = self._make_attention(config, v_channels=128)
        assert v_only_attn.hidden_size_per_attention_head == 64
        assert v_only_attn.hidden_size_per_attention_head_v == 128
        assert v_only_attn.hidden_size_per_partition == 8 * 128
        assert v_only_attn.softmax_scale == pytest.approx(1.0 / math.sqrt(64))

        # Positional callers up through pg_collection must remain compatible.
        pg_collection = ProcessGroupCollection(tp=SimpleNamespace(size=lambda: 1))
        positional_attn = DotProductAttention(
            config, 1, AttnMaskType.causal, "self", 0.0, 0.25, None, pg_collection
        )
        assert positional_attn.tp_group is pg_collection.tp
        assert positional_attn.softmax_scale == 0.25
        assert positional_attn.hidden_size_per_partition == 8 * 64

    @pytest.mark.single_rank
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_asymmetric_channels_forward_matches_reference(self):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        try:
            config = TransformerConfig(
                num_layers=1,
                hidden_size=32,
                num_attention_heads=4,
                attention_dropout=0.0,
                use_cpu_initialization=True,
            )
            k_channels, v_channels = 24, 16
            attn = DotProductAttention(
                config=config,
                layer_number=1,
                attn_mask_type=AttnMaskType.causal,
                attention_type="self",
                pg_collection=ProcessGroupCollection.use_mpu_process_groups(required_pgs=['tp']),
                k_channels=k_channels,
                v_channels=v_channels,
            ).cuda()

            torch.manual_seed(7)
            sq, b, np = 8, 2, config.num_attention_heads
            q = torch.randn(sq, b, np, k_channels, device="cuda", requires_grad=True)
            # Transpose [sq, np, b, channels] -> [sq, b, np, channels] before splitting so
            # merging batch and heads requires reshape() rather than view().
            kv = torch.randn(sq, np, b, k_channels + v_channels, device="cuda", requires_grad=True)
            k, v = torch.split(kv.transpose(1, 2), [k_channels, v_channels], dim=-1)

            out = attn(q, k, v, attention_mask=None)
            assert out.shape == (sq, b, np * v_channels)
            out.sum().backward()
            assert q.grad is not None and torch.isfinite(q.grad).all()
            assert kv.grad is not None and torch.isfinite(kv.grad).all()

            def _reference(scale):
                q_bns = q.detach().permute(1, 2, 0, 3)
                k_bns = k.detach().permute(1, 2, 0, 3)
                v_bns = v.detach().permute(1, 2, 0, 3)
                scores = torch.matmul(q_bns, k_bns.transpose(-1, -2)) * scale
                causal = torch.triu(torch.ones(sq, sq, device=q.device, dtype=torch.bool), 1)
                probs = torch.softmax(scores.masked_fill(causal, float("-inf")), dim=-1)
                return (
                    torch.matmul(probs, v_bns).permute(2, 0, 1, 3).reshape(sq, b, np * v_channels)
                )

            expected = _reference(1.0 / math.sqrt(k_channels))
            wrong_scale = _reference(1.0 / math.sqrt(config.kv_channels))
            assert (expected - wrong_scale).abs().max() > 1e-2
            torch.testing.assert_close(out.detach(), expected, rtol=1e-3, atol=1e-3)
        finally:
            Utils.destroy_model_parallel()

    @pytest.mark.single_rank
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    @pytest.mark.parametrize("q_lora_rank,qk_layernorm", [(64, False), (64, True), (None, False)])
    def test_mla_self_attention_local_spec(self, monkeypatch, q_lora_rank, qk_layernorm):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        # Exercise the local-spec path as if Transformer Engine were unavailable.
        monkeypatch.setattr(mla_module, "QuantizedTensor", None)
        try:
            config = MLATransformerConfig(
                num_layers=1,
                hidden_size=64,
                num_attention_heads=4,
                q_lora_rank=q_lora_rank,
                kv_lora_rank=32,
                qk_head_dim=24,
                qk_pos_emb_head_dim=8,
                v_head_dim=20,
                qk_layernorm=qk_layernorm,
                attention_dropout=0.0,
                use_cpu_initialization=True,
            )
            submodules = get_gpt_layer_local_spec(
                multi_latent_attention=True,
                qk_layernorm=qk_layernorm,
                normalization=config.normalization,
            ).submodules.self_attention.submodules
            attention = MLASelfAttention(
                config,
                submodules=submodules,
                layer_number=0,
                attn_mask_type=AttnMaskType.causal,
                pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            ).cuda()

            assert isinstance(attention.core_attention, DotProductAttention)
            assert attention.core_attention.hidden_size_per_attention_head == 32
            assert attention.core_attention.hidden_size_per_attention_head_v == 20
            assert attention.core_attention.hidden_size_per_partition == 4 * 20

            torch.manual_seed(7)
            hidden_states = torch.randn(8, 2, config.hidden_size, device="cuda", requires_grad=True)
            output, bias = attention(hidden_states, attention_mask=None)
            assert output.shape == (8, 2, config.hidden_size)
            assert bias.shape == (config.hidden_size,)
            assert torch.isfinite(output).all()
            output.sum().backward()
            assert hidden_states.grad is not None and torch.isfinite(hidden_states.grad).all()
        finally:
            Utils.destroy_model_parallel()

    @pytest.mark.parametrize("qk_layernorm,sequence_parallel", [(True, False), (False, True)])
    def test_mla_self_attention_local_spec_tp_matches_single_rank(
        self, monkeypatch, qk_layernorm, sequence_parallel
    ):
        if not torch.cuda.is_available() or Utils.world_size < 2 or Utils.world_size % 2:
            pytest.skip("Requires CUDA with an even world_size >= 2")

        monkeypatch.setattr(mla_module, "QuantizedTensor", None)

        def _build(tp_size, sp):
            config = MLATransformerConfig(
                num_layers=1,
                hidden_size=64,
                num_attention_heads=4,
                q_lora_rank=64,
                kv_lora_rank=32,
                qk_head_dim=24,
                qk_pos_emb_head_dim=8,
                v_head_dim=20,
                qk_layernorm=qk_layernorm,
                attention_dropout=0.0,
                hidden_dropout=0.0,
                use_cpu_initialization=True,
                tensor_model_parallel_size=tp_size,
                sequence_parallel=sp,
            )
            submodules = get_gpt_layer_local_spec(
                multi_latent_attention=True,
                qk_layernorm=qk_layernorm,
                normalization=config.normalization,
            ).submodules.self_attention.submodules
            return MLASelfAttention(
                config,
                submodules=submodules,
                layer_number=1,
                attn_mask_type=AttnMaskType.causal,
                pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            ).cuda()

        try:
            Utils.initialize_model_parallel(1, 1)
            model_parallel_cuda_manual_seed(123)
            torch.manual_seed(42)
            ref_attn = _build(tp_size=1, sp=False)
            ref_weights = {name: p.detach().clone() for name, p in ref_attn.named_parameters()}

            torch.manual_seed(7)
            full_hidden = torch.randn(8, 2, 64).cuda()
            full_grad_out = torch.randn(8, 2, 64).cuda()

            x_ref = full_hidden.clone().requires_grad_(True)
            out_ref, bias_ref = ref_attn(x_ref, attention_mask=None)
            ((out_ref + bias_ref) * full_grad_out).sum().backward()
            ref_out = out_ref.detach().clone()
            ref_x_grad = x_ref.grad.detach().clone()
            ref_grads = {name: p.grad.detach().clone() for name, p in ref_attn.named_parameters()}
            Utils.destroy_model_parallel()

            Utils.initialize_model_parallel(2, 1)
            model_parallel_cuda_manual_seed(123)
            tp_group = parallel_state.get_tensor_model_parallel_group()
            tp_rank = parallel_state.get_tensor_model_parallel_rank()
            tp_attn = _build(tp_size=2, sp=sequence_parallel)

            with torch.no_grad():
                for name, p_tp in tp_attn.named_parameters():
                    p_ref = ref_weights[name]
                    if p_tp.shape == p_ref.shape:
                        p_tp.copy_(p_ref)
                    elif p_tp.shape[0] * 2 == p_ref.shape[0] and p_tp.shape[1:] == p_ref.shape[1:]:
                        p_tp.copy_(p_ref.chunk(2, dim=0)[tp_rank])
                    else:
                        assert p_tp.ndim == 2 and p_tp.shape[1] * 2 == p_ref.shape[1]
                        p_tp.copy_(p_ref.chunk(2, dim=1)[tp_rank])

            if sequence_parallel:
                x_tp = full_hidden.chunk(2, dim=0)[tp_rank].clone().requires_grad_(True)
                grad_out_tp = full_grad_out.chunk(2, dim=0)[tp_rank]
                expected_out = ref_out.chunk(2, dim=0)[tp_rank]
                expected_x_grad = ref_x_grad.chunk(2, dim=0)[tp_rank]
            else:
                x_tp = full_hidden.clone().requires_grad_(True)
                grad_out_tp = full_grad_out
                expected_out = ref_out
                expected_x_grad = ref_x_grad

            out_tp, bias_tp = tp_attn(x_tp, attention_mask=None)
            ((out_tp + bias_tp) * grad_out_tp).sum().backward()

            torch.testing.assert_close(out_tp.detach(), expected_out, rtol=5e-3, atol=1e-4)
            torch.testing.assert_close(x_tp.grad, expected_x_grad, rtol=5e-3, atol=1e-4)

            for name, p_tp in tp_attn.named_parameters():
                g_tp = p_tp.grad
                g_ref = ref_grads[name]
                if p_tp.shape == g_ref.shape:
                    if sequence_parallel:
                        g_tp = g_tp.clone()
                        torch.distributed.all_reduce(g_tp, group=tp_group)
                    expected_g = g_ref
                elif p_tp.shape[0] * 2 == g_ref.shape[0] and p_tp.shape[1:] == g_ref.shape[1:]:
                    expected_g = g_ref.chunk(2, dim=0)[tp_rank]
                else:
                    expected_g = g_ref.chunk(2, dim=1)[tp_rank]
                torch.testing.assert_close(
                    g_tp,
                    expected_g,
                    rtol=5e-3,
                    atol=1e-4,
                    msg=lambda m, param=name: f"{param}: {m}",
                )

            # Specifically guard the rotary rows of linear_kv_down_proj (owned by tp_rank == 1).
            if tp_rank == 1:
                rotary_dim = tp_attn.config.qk_pos_emb_head_dim
                rotary_grad = tp_attn.linear_kv_down_proj.weight.grad[-rotary_dim:]
                expected_rotary_grad = ref_grads["linear_kv_down_proj.weight"][-rotary_dim:]
                torch.testing.assert_close(rotary_grad, expected_rotary_grad, rtol=1e-2, atol=1e-5)
        finally:
            Utils.destroy_model_parallel()
