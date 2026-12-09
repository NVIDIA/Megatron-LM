# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit tests for ``num_floating_point_operations`` and the packed-sequence
``sum(L_i ** 2)`` accumulator.

The TFLOPs formula for self-attention has a token-linear part (QKV / output
projections) and a core-attention L^2 part (``QK^T`` and ``softmax(QK^T) V``).
For unpacked BSHD with a full causal mask the L^2 work is exactly
``batch_size * seq_length^2``. For THD packed sequences with chunks of length
``L_i`` the work is ``sum_i(L_i^2)``, strictly less when the chunks are short.

These tests pin both code paths and the accumulator math.
"""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

import megatron.training.training as training_module
from megatron.core.models.hybrid.hybrid_layer_specs import gdp_stack_spec
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.experimental_attention_variant.dsa import (
    dsa_attention_flops,
    dsa_indexer_flops,
)
from megatron.core.transformer.transformer_config import MLATransformerConfig
from megatron.training.models import GPTModelConfig, HybridModelConfig, T5ModelConfig
from megatron.training.training import (
    accumulate_seqlen_stats,
    consume_seqlen_stats_in_iteration,
    num_floating_point_operations,
    set_seqlen_stats_in_iteration,
    update_seqlen_stats_from_cu_seqlens,
)


def _reset_seqlen_accumulator():
    """Tear down the per-iteration accumulator between tests."""
    training_module._seqlen_stats_in_iteration = None
    training_module._seqlen_stats_active = False
    training_module._seqlen_stats_are_global = False
    training_module._seqlen_stats_recording_enabled = True


def _make_gpt_config(
    *,
    num_layers=4,
    hidden_size=512,
    num_attention_heads=8,
    seq_length=1024,
    swiglu=True,
    ffn_hidden_size=None,
    padded_vocab_size=32000,
):
    """Dense MHA Transformer (no GQA, MoE, MLA, or MTP)."""
    return GPTModelConfig(
        transformer=TransformerConfig(
            num_layers=num_layers,
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            ffn_hidden_size=ffn_hidden_size if ffn_hidden_size is not None else 4 * hidden_size,
            gated_linear_unit=swiglu,
            activation_func=torch.nn.functional.silu if swiglu else torch.nn.functional.gelu,
        ),
        seq_length=seq_length,
        vocab_size=padded_vocab_size,
    )


def _make_hybrid_config(*, num_layers=4, hidden_size=512, num_attention_heads=8, seq_length=1024):
    """Minimal args for a 2-attn + 2-mamba hybrid model."""
    args = _make_gpt_config(
        num_layers=num_layers,
        hidden_size=hidden_size,
        num_attention_heads=num_attention_heads,
        seq_length=seq_length,
    )
    # ``M`` = Mamba, ``*`` = attention, ``-`` = MLP.
    args.transformer.mamba_state_dim = 128
    args.transformer.mamba_head_dim = 64
    args.transformer.mamba_num_groups = 8
    args.transformer.mamba_num_heads = 128
    args.transformer.gdp_num_householder = 3
    return HybridModelConfig(
        transformer=args.transformer,
        seq_length=seq_length,
        vocab_size=args.vocab_size,
        hybrid_layer_pattern="*M*M",
    )


class TestBSHDBackwardCompat:
    """For unpacked BSHD, the new optional arg must not change the result."""

    @pytest.mark.parametrize("decoder_length,expected_length", [(None, 32), (16, 16)])
    def test_t5_preserves_decoder_length_estimate(self, decoder_length, expected_length):
        reference = _make_gpt_config()
        model = T5ModelConfig(
            transformer=reference.transformer,
            seq_length=reference.seq_length,
            vocab_size=reference.vocab_size,
            encoder_num_layers=4,
            encoder_seq_length=32,
            decoder_seq_length=decoder_length,
        )
        assert num_floating_point_operations(model, 2, sequence_length=32) == (
            num_floating_point_operations(reference, 2, sequence_length=expected_length)
        )

    def test_default_matches_explicit_bshd(self):
        args = _make_gpt_config()
        batch_size = 8

        default_flops = num_floating_point_operations(
            args, batch_size, sequence_length=args.seq_length
        )
        explicit_flops = num_floating_point_operations(
            args,
            batch_size,
            sequence_length=args.seq_length,
            seqlen_squared_sum_in_batch=batch_size * args.seq_length * args.seq_length,
        )

        assert default_flops == explicit_flops

    def test_hybrid_default_matches_explicit_bshd(self):
        args = _make_hybrid_config()
        batch_size = 4

        default_flops = num_floating_point_operations(
            args, batch_size, sequence_length=args.seq_length
        )
        explicit_flops = num_floating_point_operations(
            args,
            batch_size,
            sequence_length=args.seq_length,
            seqlen_squared_sum_in_batch=batch_size * args.seq_length * args.seq_length,
        )

        assert default_flops == explicit_flops

    def test_mla_default_matches_explicit_bshd(self):
        """MLA self-attention also splits into token-linear + L^2 parts."""
        args = _make_gpt_config(num_attention_heads=8)
        args.transformer = MLATransformerConfig(
            num_layers=args.num_layers,
            hidden_size=args.hidden_size,
            num_attention_heads=args.num_attention_heads,
            ffn_hidden_size=args.ffn_hidden_size,
            activation_func=torch.nn.functional.silu,
            gated_linear_unit=True,
            q_lora_rank=None,
            qk_head_dim=64,
            qk_pos_emb_head_dim=32,
            kv_lora_rank=256,
            v_head_dim=64,
        )
        batch_size = 4

        default_flops = num_floating_point_operations(
            args, batch_size, sequence_length=args.seq_length
        )
        explicit_flops = num_floating_point_operations(
            args,
            batch_size,
            sequence_length=args.seq_length,
            seqlen_squared_sum_in_batch=batch_size * args.seq_length * args.seq_length,
        )

        assert default_flops == explicit_flops

    def test_multimodal_defaults_use_decoder_sequence_length(self):
        multimodal_args = _make_gpt_config(seq_length=256)
        language_args = _make_gpt_config(seq_length=4096)

        assert num_floating_point_operations(
            multimodal_args, batch_size=8, sequence_length=4096
        ) == num_floating_point_operations(
            language_args, batch_size=8, sequence_length=language_args.seq_length
        )


class TestTHDScaling:
    """Only the L^2 attention term should depend on ``seqlen_squared_sum_in_batch``."""

    def test_doubling_seqlen_squared_sum_increases_only_attention(self):
        args = _make_gpt_config()
        batch_size = 8
        bshd_sum = batch_size * args.seq_length * args.seq_length

        flops_bshd = num_floating_point_operations(
            args, batch_size, sequence_length=args.seq_length, seqlen_squared_sum_in_batch=bshd_sum
        )
        flops_doubled = num_floating_point_operations(
            args,
            batch_size,
            sequence_length=args.seq_length,
            seqlen_squared_sum_in_batch=2 * bshd_sum,
        )

        delta = flops_doubled - flops_bshd
        # The delta is exactly the BSHD core-attention contribution.
        # Compute that contribution independently from the formula:
        # 4 * num_layers * h_q_proj * fwd_bwd(3) * fma(2) / 2 * 2 * sum(L^2)
        # = 6 * num_layers * (kv_channels * num_attention_heads) * sum(L^2).
        q_proj_size = args.kv_channels * args.num_attention_heads
        expected_one_bshd_core = 6 * args.num_layers * q_proj_size * bshd_sum
        assert delta == expected_one_bshd_core

    def test_thd_packed_below_bshd_when_chunks_shorter(self):
        """A packed batch with shorter chunks does less attention work."""
        args = _make_gpt_config()
        batch_size = 8
        s = args.seq_length

        # 1 packed sample of length s, sliced into 4 equal real chunks of s/4 each.
        sum_l_sq = 4 * (s // 4) ** 2  # sum(L_i^2) per sample
        thd_sum = batch_size * sum_l_sq

        bshd_sum = batch_size * s * s

        flops_thd = num_floating_point_operations(
            args, batch_size, sequence_length=args.seq_length, seqlen_squared_sum_in_batch=thd_sum
        )
        flops_bshd = num_floating_point_operations(
            args, batch_size, sequence_length=args.seq_length
        )

        # THD must be strictly less than BSHD (attention contribution shrinks).
        assert flops_thd < flops_bshd
        # The L^2 work is 1/4 of BSHD (4 chunks of s/4); the rest is unchanged.
        q_proj_size = args.kv_channels * args.num_attention_heads
        expected_savings = 6 * args.num_layers * q_proj_size * (bshd_sum - thd_sum)
        assert flops_bshd - flops_thd == expected_savings

    def test_thd_zero_seqlen_squared_sum_removes_core_attn(self):
        args = _make_gpt_config()
        batch_size = 8

        flops_no_core = num_floating_point_operations(
            args, batch_size, sequence_length=args.seq_length, seqlen_squared_sum_in_batch=0
        )
        flops_default = num_floating_point_operations(
            args, batch_size, sequence_length=args.seq_length
        )

        q_proj_size = args.kv_channels * args.num_attention_heads
        bshd_sum = batch_size * args.seq_length * args.seq_length
        expected_core = 6 * args.num_layers * q_proj_size * bshd_sum

        assert flops_default - flops_no_core == expected_core


class TestHybridTHDScaling:
    """The hybrid attn_layer_flops path also must respond to seqlen_squared_sum."""

    def test_hybrid_thd_below_bshd(self):
        args = _make_hybrid_config()
        batch_size = 4
        s = args.seq_length

        thd_sum = batch_size * 4 * (s // 4) ** 2  # 4 chunks of s/4
        flops_thd = num_floating_point_operations(
            args, batch_size, sequence_length=args.seq_length, seqlen_squared_sum_in_batch=thd_sum
        )
        flops_bshd = num_floating_point_operations(
            args, batch_size, sequence_length=args.seq_length
        )

        assert flops_thd < flops_bshd

    def test_hybrid_attention_layers_count(self):
        """Mamba/MLP/MoE layers are L-linear, so the L^2 delta is exactly the
        attention layers' core-attention contribution."""
        args = _make_hybrid_config()
        batch_size = 4

        bshd_sum = batch_size * args.seq_length * args.seq_length
        flops_bshd = num_floating_point_operations(
            args, batch_size, sequence_length=args.seq_length
        )
        flops_doubled = num_floating_point_operations(
            args,
            batch_size,
            sequence_length=args.seq_length,
            seqlen_squared_sum_in_batch=2 * bshd_sum,
        )

        # Pattern "*M*M" -> 2 attention layers.
        num_attn_layers = 2
        # attn_layer_flops core part: 2 * sum(L^2) * h * p, with p = num_heads*kv_channels/h
        # = 2 * sum(L^2) * kv_channels * num_heads.
        # Then fwd+bwd = *3.
        h = args.hidden_size
        n = args.num_attention_heads
        kv = args.kv_channels
        expected_delta_per_layer_per_unit_sum = 2 * kv * n * 3  # *3 for fwd+bwd
        expected_delta = num_attn_layers * expected_delta_per_layer_per_unit_sum * bshd_sum
        assert flops_doubled - flops_bshd == expected_delta


class TestGatedDeltaProductFlops:
    """GDP FLOPs must use the Householder count from the model configuration."""

    def test_householder_count_changes_flops(self):
        args = _make_hybrid_config()
        args.hybrid_stack_spec = gdp_stack_spec
        batch_size = 4

        flops_m3 = num_floating_point_operations(args, batch_size, sequence_length=args.seq_length)
        args.gdp_num_householder = 4
        flops_m4 = num_floating_point_operations(args, batch_size, sequence_length=args.seq_length)

        total_tokens = batch_size * args.seq_length
        d_inner = args.mamba_num_heads * args.mamba_head_dim
        group_state_dim = args.mamba_num_groups * args.mamba_state_dim
        forward_delta_per_layer = (
            2
            * total_tokens
            * (
                args.hidden_size * (d_inner + group_state_dim + args.mamba_num_heads)
                + 4 * (d_inner + group_state_dim)
            )
            + 4 * total_tokens * d_inner * args.mamba_state_dim
        )
        num_gdp_layers = 2
        expected_delta = 3 * num_gdp_layers * forward_delta_per_layer

        assert flops_m4 - flops_m3 == expected_delta


class TestPaddingRemoval:
    """``total_real_tokens_in_batch`` removes padding from token-linear FLOPs.

    With THD, the dataloader pads sequences for CP alignment and for
    end-of-sequence packing. The padded slot count (``batch_size *
    args.seq_length``) over-counts both kinds of padding as useful compute. By
    threading the real token count ``sum_i(L_i)`` through every token-linear
    term (MLP, MoE, projections, MTP, logits) we report only useful FLOPs.
    """

    def test_default_total_tokens_matches_bshd(self):
        """When ``total_real_tokens_in_batch`` is ``None`` the default is
        ``batch_size * args.seq_length``, recovering the old BSHD result."""
        args = _make_gpt_config()
        batch_size = 8
        default_flops = num_floating_point_operations(
            args, batch_size, sequence_length=args.seq_length
        )
        explicit_flops = num_floating_point_operations(
            args,
            batch_size,
            sequence_length=args.seq_length,
            total_real_tokens_in_batch=batch_size * args.seq_length,
            seqlen_squared_sum_in_batch=batch_size * args.seq_length * args.seq_length,
        )
        assert default_flops == explicit_flops

    def test_lower_total_tokens_reduces_token_linear_flops(self):
        """Halving the real token count must halve every token-linear term.
        The core-attention L^2 term is unchanged (we hold ``seqlen_sq`` fixed)."""
        args = _make_gpt_config()
        batch_size = 8
        full_tokens = batch_size * args.seq_length
        full_sum_sq = batch_size * args.seq_length * args.seq_length

        flops_full = num_floating_point_operations(
            args,
            batch_size,
            sequence_length=args.seq_length,
            total_real_tokens_in_batch=full_tokens,
            seqlen_squared_sum_in_batch=full_sum_sq,
        )
        flops_half = num_floating_point_operations(
            args,
            batch_size,
            sequence_length=args.seq_length,
            total_real_tokens_in_batch=full_tokens // 2,
            seqlen_squared_sum_in_batch=full_sum_sq,
        )

        # The token-linear part should halve; the L^2 term is the same in
        # both calls, so the difference equals 1/2 of the token-linear part.
        # In particular: flops_full > flops_half AND flops_half > full_sum_sq
        # contribution alone (because the L^2 term is unaffected).
        assert flops_half < flops_full
        # Token-linear part of ``flops_full`` is ``flops_full - L2_contrib``.
        # ``flops_half`` = (token_linear_full / 2) + L2_contrib.
        # So ``2 * flops_half - flops_full == L2_contrib``.
        q_proj_size = args.kv_channels * args.num_attention_heads
        l2_contrib = 6 * args.num_layers * q_proj_size * full_sum_sq
        assert 2 * flops_half - flops_full == l2_contrib

    def test_padding_removal_independent_of_attention(self):
        """Removing only the projection/MLP padding (``total_real_tokens``
        drops) must NOT change the core-attention contribution. Pin that the
        two parameters are independent."""
        args = _make_gpt_config()
        batch_size = 8
        full_tokens = batch_size * args.seq_length
        full_sum_sq = batch_size * args.seq_length * args.seq_length

        # Fix sum_sq (attention work); vary token count (projection work).
        flops_a = num_floating_point_operations(
            args,
            batch_size,
            sequence_length=args.seq_length,
            total_real_tokens_in_batch=full_tokens,
            seqlen_squared_sum_in_batch=full_sum_sq,
        )
        flops_b = num_floating_point_operations(
            args,
            batch_size,
            sequence_length=args.seq_length,
            total_real_tokens_in_batch=full_tokens * 3 // 4,  # 25% padding
            seqlen_squared_sum_in_batch=full_sum_sq,
        )
        # Difference comes purely from the token-linear delta.
        per_token_linear_factor = (flops_a - flops_b) / (full_tokens - full_tokens * 3 // 4)
        # Sanity check it's positive and that a 1-token swing scales linearly.
        flops_c = num_floating_point_operations(
            args,
            batch_size,
            sequence_length=args.seq_length,
            total_real_tokens_in_batch=full_tokens - 1,
            seqlen_squared_sum_in_batch=full_sum_sq,
        )
        assert flops_a - flops_c == pytest.approx(per_token_linear_factor)

    def test_hybrid_padding_removal(self):
        """The hybrid path also threads ``total_tokens`` through every layer
        helper (mamba, gdn, mlp, moe, attn projections, logits)."""
        args = _make_hybrid_config()
        batch_size = 4
        full_tokens = batch_size * args.seq_length
        full_sum_sq = batch_size * args.seq_length * args.seq_length

        flops_full = num_floating_point_operations(
            args,
            batch_size,
            sequence_length=args.seq_length,
            total_real_tokens_in_batch=full_tokens,
            seqlen_squared_sum_in_batch=full_sum_sq,
        )
        flops_half = num_floating_point_operations(
            args,
            batch_size,
            sequence_length=args.seq_length,
            total_real_tokens_in_batch=full_tokens // 2,
            seqlen_squared_sum_in_batch=full_sum_sq,
        )
        # Token-linear contribution halves; L^2 attention term is unchanged.
        assert flops_half < flops_full


class TestAccumulator:
    """``update_seqlen_stats_from_cu_seqlens`` and ``consume_seqlen_stats_in_iteration``."""

    def setup_method(self):
        _reset_seqlen_accumulator()

    def teardown_method(self):
        _reset_seqlen_accumulator()

    def test_update_computes_both_stats(self):
        # cu_seqlens [0, 100, 250, 400] -> lengths [100, 150, 150]
        cu = torch.tensor([0, 100, 250, 400], dtype=torch.int32)
        update_seqlen_stats_from_cu_seqlens(cu)
        expected_sum = 100 + 150 + 150
        expected_sum_sq = 100**2 + 150**2 + 150**2
        total_real_tokens, seqlen_squared_sum = consume_seqlen_stats_in_iteration()
        assert total_real_tokens == expected_sum
        assert seqlen_squared_sum == expected_sum_sq

    def test_update_accumulates_across_microbatches(self):
        cu1 = torch.tensor([0, 100, 200], dtype=torch.int32)  # sum=200, sum^2=20000
        cu2 = torch.tensor([0, 50, 250], dtype=torch.int32)  # sum=250, sum^2=42500
        update_seqlen_stats_from_cu_seqlens(cu1)
        update_seqlen_stats_from_cu_seqlens(cu2)
        total_real_tokens, seqlen_squared_sum = consume_seqlen_stats_in_iteration()
        assert total_real_tokens == 200 + 250
        assert seqlen_squared_sum == 20000 + 42500

    def test_consume_resets_accumulator(self):
        cu = torch.tensor([0, 100, 200], dtype=torch.int32)
        update_seqlen_stats_from_cu_seqlens(cu)
        _ = consume_seqlen_stats_in_iteration()
        # After draining, next consume must report BSHD (no work seen) by
        # returning ``(None, None)`` so ``num_floating_point_operations`` takes
        # the closed-form defaults.
        assert consume_seqlen_stats_in_iteration() == (None, None)

    def test_no_updates_returns_none(self):
        """BSHD path: never calling update must NOT issue a collective. The
        flag stays ``False`` and consume returns ``(None, None)``."""
        assert consume_seqlen_stats_in_iteration() == (None, None)
        # Flag stayed False -> the GPU tensor was never even allocated.
        assert training_module._seqlen_stats_in_iteration is None
        assert training_module._seqlen_stats_active is False

    def test_update_none_cu_seqlens_is_noop(self):
        update_seqlen_stats_from_cu_seqlens(None)
        # Still BSHD (no real update happened).
        assert consume_seqlen_stats_in_iteration() == (None, None)
        assert training_module._seqlen_stats_active is False

    def test_update_single_entry_cu_seqlens_is_noop(self):
        """``cu_seqlens.numel() < 2`` (no real chunks) must be ignored."""
        update_seqlen_stats_from_cu_seqlens(torch.tensor([0], dtype=torch.int32))
        assert consume_seqlen_stats_in_iteration() == (None, None)
        assert training_module._seqlen_stats_active is False

    def test_bshd_equivalent_when_chunks_fill_seq_length(self):
        """A packed batch with one chunk of length s per sample matches BSHD."""
        batch_size = 4
        s = 1024
        # Each "sample" is one packed sequence of one chunk of length s.
        for _ in range(batch_size):
            cu = torch.tensor([0, s], dtype=torch.int32)
            update_seqlen_stats_from_cu_seqlens(cu)
        total_real_tokens, seqlen_squared_sum = consume_seqlen_stats_in_iteration()
        assert total_real_tokens == batch_size * s
        assert seqlen_squared_sum == batch_size * s * s

    def test_unpadded_cu_seqlens_excludes_padding(self):
        """When the dataloader pads (cu_seqlens_padded > cu_seqlens), passing the
        REAL cu_seqlens to update() makes both stats reflect only real tokens."""
        # 2 real chunks of length 100 + 200 = 300 tokens, padded slot of 400.
        cu_real = torch.tensor([0, 100, 300], dtype=torch.int32)
        # cu_padded would be [0, 128, 400] in production (chunk pad + end pad),
        # but the accumulator must only see ``cu_real``.
        update_seqlen_stats_from_cu_seqlens(cu_real)
        total_real_tokens, seqlen_squared_sum = consume_seqlen_stats_in_iteration()
        # Real token count, NOT 400 (padded slot size).
        assert total_real_tokens == 100 + 200
        assert seqlen_squared_sum == 100**2 + 200**2

    def test_update_keeps_accumulator_on_gpu_when_input_on_gpu(self):
        """No per-micro-batch CPU sync: the accumulator tensor lives on the
        device of the first ``cu_seqlens`` we see. Only the final consume()
        moves data to host."""
        if not torch.cuda.is_available():
            pytest.skip("requires CUDA")
        cu = torch.tensor([0, 100, 300], dtype=torch.int32, device='cuda')
        update_seqlen_stats_from_cu_seqlens(cu)
        tensor = training_module._seqlen_stats_in_iteration
        assert tensor is not None
        assert tensor.is_cuda
        assert tensor.shape == (2,)  # [sum_L, sum_L_sq]
        assert training_module._seqlen_stats_active is True
        # Drain.
        _ = consume_seqlen_stats_in_iteration()
        # Tensor stays allocated for reuse, but the flag flips back to False.
        assert training_module._seqlen_stats_active is False
        assert training_module._seqlen_stats_in_iteration is not None
        assert training_module._seqlen_stats_in_iteration.tolist() == [0.0, 0.0]


class _FakeChunk:
    """Stand-in for one virtual model chunk. Only ``vp_stage`` matters here."""

    def __init__(self, vp_stage) -> None:
        self.vp_stage = vp_stage


class _FakeModuleWrapper:
    """Stand-in for DDP / Float16Module: exposes the chunk through ``.module``.

    ``get_attr_wrapped_model`` walks this chain, so the gate must find
    ``vp_stage`` on the wrapped chunk exactly as it does in production.
    """

    def __init__(self, module) -> None:
        self.module = module


class _ChunkWithoutVpStage:
    """A model class that defines no ``vp_stage`` and has no ``.module``.

    ``MimoModel`` is the in-tree example; it only acquires a ``vp_stage`` when
    ``Float16Module`` wraps it, which happens for fp16/bf16 runs only. The gate
    must degrade to "not interleaved" instead of raising.
    """


def _make_unguarded_forward_step(cu_seqlens, seen=None):
    """Build a user ``forward_step`` that records UNCONDITIONALLY.

    This matches ``pretrain_gpt.py``: no ``vp_stage`` or ``model.training``
    guard at the call site. The signature matches every shape the schedules
    use -- ``(data_iterator, model)``,
    ``(data_iterator, model, checkpoint_activations_microbatch)`` and
    ``(data_iterator, model, return_schedule_plan=True)``.
    """

    def forward_step(data_iterator, model, *args, **kwargs):
        if seen is not None:
            seen.append((model, args, kwargs))
        update_seqlen_stats_from_cu_seqlens(cu_seqlens)
        return "output_tensor", "loss_func"

    return forward_step


def _record_like_forward_step(cu_seqlens, vp_stage, wrap=True):
    """Drive the REAL gate over an unguarded user ``forward_step``.

    This exercises the shipped mechanism rather than a copy of it:
    ``train_step`` wraps the user callable with
    ``_gate_seqlen_stats_by_vp_stage``, and the schedule then invokes it once
    per (micro-batch, model chunk) with a SINGLE chunk as the second positional
    argument. ``wrap=False`` reproduces the un-gated legacy behaviour.
    """
    forward_step = _make_unguarded_forward_step(cu_seqlens)
    if wrap:
        forward_step = training_module._gate_seqlen_stats_by_vp_stage(forward_step)
    return forward_step(iter([]), _FakeModuleWrapper(_FakeChunk(vp_stage)))


class TestAccumulatorVirtualPipeline:
    """Interleaved (virtual) pipeline parallelism and evaluation must not inflate stats.

    With ``virtual_pipeline_model_parallel_size = V``, the schedule calls the
    user ``forward_step`` once per (micro-batch, model chunk) and every chunk
    observes an identical micro-batch through its own data iterator. The
    whole-model FLOPs formula already covers all layers, so only the primary
    chunk may contribute -- otherwise reported FLOPs inflate by exactly ``V``.
    The gate lives in ``megatron/training/training.py``: ``train_step`` wraps
    ``forward_step_func`` with ``_gate_seqlen_stats_by_vp_stage`` and
    ``evaluate`` suspends recording via ``_suspend_seqlen_stats_recording``.
    """

    def setup_method(self):
        _reset_seqlen_accumulator()

    def teardown_method(self):
        _reset_seqlen_accumulator()

    def test_only_virtual_stage_zero_records(self):
        cu = torch.tensor([0, 100, 300], dtype=torch.int32)
        # Simulate VPP=4: the same micro-batch is seen by four model chunks.
        for vp_stage in range(4):
            _record_like_forward_step(cu, vp_stage)
        total_real_tokens, seqlen_squared_sum = consume_seqlen_stats_in_iteration()
        # Counted once, not four times.
        assert total_real_tokens == 100 + 200
        assert seqlen_squared_sum == 100**2 + 200**2

    def test_none_vp_stage_means_no_interleaving(self):
        cu = torch.tensor([0, 100, 300], dtype=torch.int32)
        _record_like_forward_step(cu, None)
        total_real_tokens, seqlen_squared_sum = consume_seqlen_stats_in_iteration()
        assert total_real_tokens == 100 + 200
        assert seqlen_squared_sum == 100**2 + 200**2

    def test_non_primary_chunk_alone_records_nothing(self):
        cu = torch.tensor([0, 100, 300], dtype=torch.int32)
        _record_like_forward_step(cu, 1)
        assert training_module._seqlen_stats_active is False
        total_real_tokens, seqlen_squared_sum = consume_seqlen_stats_in_iteration()
        assert total_real_tokens is None
        assert seqlen_squared_sum is None

    def test_accumulate_seqlen_stats_is_also_gated(self):
        """Direct callers of ``accumulate_seqlen_stats`` obey the same VPP gate."""
        stats = torch.tensor([7.0, 25.0], dtype=torch.float64)

        def direct_step(data_iterator, model):
            accumulate_seqlen_stats(stats)

        gated = training_module._gate_seqlen_stats_by_vp_stage(direct_step)
        for vp_stage in range(4):
            gated(iter([]), _FakeModuleWrapper(_FakeChunk(vp_stage)))
        assert consume_seqlen_stats_in_iteration() == (7.0, 25.0)

    def test_multiple_microbatches_on_stage_zero_accumulate(self):
        """VPP gating must not drop legitimate per-micro-batch accumulation."""
        cu_a = torch.tensor([0, 100, 300], dtype=torch.int32)
        cu_b = torch.tensor([0, 50], dtype=torch.int32)
        for cu in (cu_a, cu_b):
            for vp_stage in range(2):  # VPP=2
                _record_like_forward_step(cu, vp_stage)
        total_real_tokens, seqlen_squared_sum = consume_seqlen_stats_in_iteration()
        assert total_real_tokens == (100 + 200) + 50
        assert seqlen_squared_sum == (100**2 + 200**2) + 50**2

    def test_unwrapped_forward_step_keeps_legacy_behaviour(self):
        """Without the wrapper the gate stays open, so direct callers still record."""
        cu = torch.tensor([0, 100, 300], dtype=torch.int32)
        for vp_stage in range(4):
            _record_like_forward_step(cu, vp_stage, wrap=False)
        total_real_tokens, seqlen_squared_sum = consume_seqlen_stats_in_iteration()
        assert total_real_tokens == 4 * (100 + 200)
        assert seqlen_squared_sum == 4 * (100**2 + 200**2)

    def test_gate_is_scoped_to_the_wrapped_call(self):
        """The override must not leak past the forward step it applies to."""
        cu = torch.tensor([0, 100, 300], dtype=torch.int32)
        _record_like_forward_step(cu, 3)  # last chunk of a VPP=4 run
        assert training_module._seqlen_stats_recording_enabled is True
        update_seqlen_stats_from_cu_seqlens(cu)
        total_real_tokens, seqlen_squared_sum = consume_seqlen_stats_in_iteration()
        assert total_real_tokens == 100 + 200
        assert seqlen_squared_sum == 100**2 + 200**2

    def test_gate_is_restored_when_forward_step_raises(self):
        """The rerun state machine retries failed steps; a raise must not stick."""

        def exploding_forward_step(data_iterator, model, *args, **kwargs):
            raise RuntimeError("boom")

        gated = training_module._gate_seqlen_stats_by_vp_stage(exploding_forward_step)
        with pytest.raises(RuntimeError, match="boom"):
            gated(iter([]), _FakeModuleWrapper(_FakeChunk(2)))
        assert training_module._seqlen_stats_recording_enabled is True

    def test_suspend_disables_recording_even_through_primary_chunk_gate(self):
        """``evaluate`` suspends recording so validation cannot leak into training."""
        cu = torch.tensor([0, 100, 300], dtype=torch.int32)
        gated = training_module._gate_seqlen_stats_by_vp_stage(_make_unguarded_forward_step(cu))
        with training_module._suspend_seqlen_stats_recording():
            update_seqlen_stats_from_cu_seqlens(cu)
            accumulate_seqlen_stats(torch.tensor([7.0, 25.0], dtype=torch.float64))
            # Even a wrapped stage-0 chunk must stay suppressed during evaluation.
            gated(iter([]), _FakeModuleWrapper(_FakeChunk(0)))
        assert training_module._seqlen_stats_recording_enabled is True
        assert consume_seqlen_stats_in_iteration() == (None, None)

        # Exceptions inside the suspended scope also restore recording.
        with pytest.raises(RuntimeError, match="eval boom"):
            with training_module._suspend_seqlen_stats_recording():
                raise RuntimeError("eval boom")
        assert training_module._seqlen_stats_recording_enabled is True

    def test_model_without_vp_stage_does_not_raise(self):
        """``get_attr_wrapped_model`` raises when nothing in the chain has the
        attribute (e.g. an fp32 ``MimoModel``, which only gets ``vp_stage`` from
        ``Float16Module``). The gate must treat that as "not interleaved"
        instead of failing training over a reporting metric."""
        cu = torch.tensor([0, 100, 300], dtype=torch.int32)
        gated = training_module._gate_seqlen_stats_by_vp_stage(_make_unguarded_forward_step(cu))
        gated(iter([]), _ChunkWithoutVpStage())
        total_real_tokens, seqlen_squared_sum = consume_seqlen_stats_in_iteration()
        assert total_real_tokens == 100 + 200
        assert seqlen_squared_sum == 100**2 + 200**2

    def test_vp_stage_is_read_through_the_module_chain(self):
        """DDP / FSDP / Float16Module nest the chunk under ``.module``."""
        cu = torch.tensor([0, 100, 300], dtype=torch.int32)
        gated = training_module._gate_seqlen_stats_by_vp_stage(_make_unguarded_forward_step(cu))
        # Two levels of wrapping around a non-primary chunk.
        gated(iter([]), _FakeModuleWrapper(_FakeModuleWrapper(_FakeChunk(1))))
        assert training_module._seqlen_stats_active is False

    def test_wrapper_forwards_every_schedule_call_shape(self):
        """The schedules call the user step with 2 or 3 positional args, or with
        ``return_schedule_plan=True``. All must pass through untouched."""
        cu = torch.tensor([0, 100, 300], dtype=torch.int32)
        seen = []
        gated = training_module._gate_seqlen_stats_by_vp_stage(
            _make_unguarded_forward_step(cu, seen=seen)
        )
        chunk = _FakeModuleWrapper(_FakeChunk(0))
        assert gated(iter([]), chunk) == ("output_tensor", "loss_func")
        gated(iter([]), chunk, 0.5)  # checkpoint_activations_microbatch
        gated(iter([]), chunk, return_schedule_plan=True)
        assert [(a, k) for _, a, k in seen] == [
            ((), {}),
            ((0.5,), {}),
            ((), {"return_schedule_plan": True}),
        ]

    def test_wrapper_preserves_identity_and_is_idempotent(self):
        """``functools.wraps`` keeps the user step introspectable, and wrapping
        an already-gated callable must not nest a second gate."""

        def my_forward_step(data_iterator, model):
            """Docstring."""
            return None

        gated = training_module._gate_seqlen_stats_by_vp_stage(my_forward_step)
        assert gated.__name__ == "my_forward_step"
        assert gated.__doc__ == "Docstring."
        assert training_module._gate_seqlen_stats_by_vp_stage(gated) is gated

    @pytest.mark.parametrize("vp_size", [1, 2, 4, 8])
    def test_reported_flops_are_invariant_to_virtual_pipeline_size(self, vp_size):
        """The reported FLOPs must not depend on how the model is chunked."""
        cfg = _make_gpt_config()
        num_microbatches = 3
        cu = torch.tensor([0, 100, 300], dtype=torch.int32)

        for _ in range(num_microbatches):
            for chunk in range(vp_size):
                _record_like_forward_step(cu, None if vp_size == 1 else chunk)
        total_real_tokens, seqlen_squared_sum = consume_seqlen_stats_in_iteration()

        # Each micro-batch counted exactly once, whatever vp_size is.
        assert total_real_tokens == num_microbatches * (100 + 200)
        assert seqlen_squared_sum == num_microbatches * (100**2 + 200**2)

        flops = num_floating_point_operations(
            cfg,
            num_microbatches,
            sequence_length=cfg.seq_length,
            seqlen_squared_sum_in_batch=seqlen_squared_sum,
            total_real_tokens_in_batch=total_real_tokens,
        )

        # ... and the user-visible number matches the unchunked reference.
        _reset_seqlen_accumulator()
        for _ in range(num_microbatches):
            _record_like_forward_step(cu, None)
        ref_tokens, ref_squared_sum = consume_seqlen_stats_in_iteration()
        reference_flops = num_floating_point_operations(
            cfg,
            num_microbatches,
            sequence_length=cfg.seq_length,
            seqlen_squared_sum_in_batch=ref_squared_sum,
            total_real_tokens_in_batch=ref_tokens,
        )
        assert flops == reference_flops


class TestAccumulatorDistributed:
    """SUM all-reduce scoped to the pure data-parallel group (CP excluded).

    Each rank in a DP group sees identical ``cu_seqlens`` (broadcast across model
    parallelism), so a sum over the pure-DP group -- ``TP``/``CP``/``PP`` peers
    excluded -- visits each distinct micro-batch exactly once and yields the
    global-batch total with no divisor. CP is excluded because CP ranks share the
    same ``cu_seqlens`` and would double-count. When the DP group holds a single
    rank, or stats were seeded globally, the collective is skipped entirely. Run
    with at least 2 ranks via ``torchrun --nproc_per_node=2``; the mixed TP x DP
    case needs >= 4.
    """

    def setup_method(self):
        _reset_seqlen_accumulator()

    def teardown_method(self):
        from tests.unit_tests.test_utilities import Utils

        _reset_seqlen_accumulator()
        Utils.destroy_model_parallel()

    def test_pure_dp_sums_across_ranks(self):
        from tests.unit_tests.test_utilities import Utils

        if Utils.world_size < 2:
            pytest.skip("requires >= 2 ranks")
        # Pure DP: TP=CP=PP=1, so the DP group spans the world and every rank's
        # contribution sums.
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )

        # Each rank simulates its own micro-batch with chunks [100, 200].
        cu = torch.tensor([0, 100, 300], dtype=torch.int32, device='cuda')
        update_seqlen_stats_from_cu_seqlens(cu)

        per_rank_sum = 100 + 200
        per_rank_sum_sq = 100**2 + 200**2
        total_real_tokens, seqlen_squared_sum = consume_seqlen_stats_in_iteration()
        assert total_real_tokens == per_rank_sum * Utils.world_size
        assert seqlen_squared_sum == per_rank_sum_sq * Utils.world_size

    def test_mixed_tp_dp_reduces_over_the_dp_group(self):
        """TP x DP: the sum spans the DP dim only, so TP replicas cannot inflate it.

        Also pins the *scope*: exactly one all-reduce, issued on the pure-DP
        group. A regression to a world reduce (even with a compensating divisor)
        or to the CP-inclusive group changes the group identity and fails here.
        """
        from megatron.core import mpu
        from tests.unit_tests.test_utilities import Utils

        if Utils.world_size < 4 or Utils.world_size % 2 != 0:
            pytest.skip("requires an even world size >= 4")
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=2, pipeline_model_parallel_size=1
        )

        dp_group = mpu.get_data_parallel_group(with_context_parallel=False)
        dp_size = Utils.world_size // 2
        assert dp_size == dp_group.size()

        # Every rank contributes the same micro-batch; the two TP peers of each
        # DP rank are duplicates and must be counted once, not twice.
        cu = torch.tensor([0, 100, 300], dtype=torch.int32, device="cuda")
        update_seqlen_stats_from_cu_seqlens(cu)

        original_all_reduce = torch.distributed.all_reduce
        groups = []

        def spy(tensor, *args, **kwargs):
            groups.append(kwargs.get("group", args[1] if len(args) > 1 else None))
            return original_all_reduce(tensor, *args, **kwargs)

        torch.distributed.all_reduce = spy
        try:
            total_real_tokens, seqlen_squared_sum = consume_seqlen_stats_in_iteration()
        finally:
            torch.distributed.all_reduce = original_all_reduce

        per_rank_sum = 100 + 200
        per_rank_sum_sq = 100**2 + 200**2
        assert groups == [dp_group], "consume must reduce exactly once, over the pure-DP group"
        assert total_real_tokens == per_rank_sum * dp_size
        assert seqlen_squared_sum == per_rank_sum_sq * dp_size

    @pytest.mark.launch_on_gb200
    def test_hybrid_sft_flops_use_document_lengths_before_padding(self, run_config, monkeypatch):
        from unittest.mock import Mock

        import pretrain_hybrid
        from megatron.core.datasets.data_schedule import wrap_data_iterator
        from megatron.core.process_groups_config import ProcessGroupCollection
        from megatron.training.datasets.sft_dataset import SFTDataset, SFTDatasetConfig
        from tests.unit_tests.test_utilities import Utils

        if Utils.world_size < 2 or Utils.world_size % 2:
            pytest.skip("requires pairs of tensor-parallel ranks")
        Utils.initialize_model_parallel(tensor_model_parallel_size=2)
        pg = ProcessGroupCollection.use_mpu_process_groups()
        run_config.train.micro_batch_size = 1
        config = run_config.model.transformer
        config.tensor_model_parallel_size = 2
        config.max_seqlen_per_dp_cp_rank = 8
        tokenizer = Mock(pad=0, eod=99)
        documents = [torch.arange(1, 4), torch.arange(1, 5)]
        tokenizer.tokenize_conversation.side_effect = [(doc, doc) for doc in documents]
        dataset = object.__new__(SFTDataset)
        dataset.config = run_config.data.dataset = SFTDatasetConfig(
            sequence_length=12,
            random_seed=1,
            tokenizer=tokenizer,
            reset_position_ids=False,
            reset_attention_mask=False,
            eod_mask_loss=False,
            create_attention_mask=False,
        )
        dataset.dataset = [[{"role": "system"}, {"role": "system"}]]
        dataset.indices = [0]
        dataset.padding_divisor = 4
        sample = torch.utils.data.default_collate([dataset[0]])
        # The two documents occupy 4 and 8 physical positions after padding.
        assert sample["cu_seqlens"][0, :3].tolist() == [0, 4, 12]
        model = Mock(vp_stage=None, pg_collection=pg, training=True, cp_required_layouts=())
        monkeypatch.setattr(pretrain_hybrid, "get_timers", Mock())
        for scheduler in (None, "dp_balanced"):
            config.sequence_packing_scheduler = scheduler
            iterator = iter([sample.copy()]) if pg.tp.rank() == 0 else None
            count = 1
            if scheduler is not None:
                iterator, count, tokens, squares = wrap_data_iterator(iterator, config, count, pg)
                set_seqlen_stats_in_iteration(tokens, squares)
            for _ in range(count):
                pretrain_hybrid.forward_step(iterator, model)
            assert consume_seqlen_stats_in_iteration() == (7 * pg.dp.size(), 25 * pg.dp.size())

        # Virtual stages read identical microbatches; only stage 0 may contribute.
        config.sequence_packing_scheduler = None
        for vp_stage in (0, 1):
            stage_model = Mock(
                vp_stage=vp_stage, pg_collection=pg, training=True, cp_required_layouts=()
            )
            iterator = iter([sample.copy()]) if pg.tp.rank() == 0 else None
            pretrain_hybrid.forward_step(iterator, stage_model)
        assert consume_seqlen_stats_in_iteration() == (7 * pg.dp.size(), 25 * pg.dp.size())

        # Evaluation passes must not record stats into the training accumulator.
        eval_model = Mock(vp_stage=0, pg_collection=pg, training=False, cp_required_layouts=())
        iterator = iter([sample.copy()]) if pg.tp.rank() == 0 else None
        pretrain_hybrid.forward_step(iterator, eval_model)
        assert consume_seqlen_stats_in_iteration() == (None, None)

    def test_bshd_path_skips_collective(self):
        """If no rank ever calls ``update_*``, ``consume_*`` must return
        ``(None, None)`` *without* issuing any collective. A spy on
        ``all_reduce`` catches a regression that would otherwise hang in
        production when one rank is in THD mode and another in BSHD (the
        current contract assumes all ranks agree)."""
        from tests.unit_tests.test_utilities import Utils

        if Utils.world_size < 2:
            pytest.skip("requires >= 2 ranks")
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )

        original_all_reduce = torch.distributed.all_reduce
        calls = []

        def spy(tensor, *args, **kwargs):
            calls.append(tensor)
            return original_all_reduce(tensor, *args, **kwargs)

        torch.distributed.all_reduce = spy
        try:
            result = consume_seqlen_stats_in_iteration()
        finally:
            torch.distributed.all_reduce = original_all_reduce

        assert result == (None, None)
        assert calls == [], "consume must not issue all_reduce when no update happened"

    def test_single_rank_dp_group_skips_collective(self):
        """With a 1-rank DP group the local value is already the global-batch
        total, so ``consume_*`` must return it *without* any collective."""
        from megatron.core import mpu
        from tests.unit_tests.test_utilities import Utils

        if Utils.world_size < 2:
            pytest.skip("requires >= 2 ranks")
        # TP spans the world -> the pure-DP group has exactly one member.
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=Utils.world_size, pipeline_model_parallel_size=1
        )
        assert mpu.get_data_parallel_world_size(with_context_parallel=False) == 1

        cu = torch.tensor([0, 100, 300], dtype=torch.int32, device="cuda")
        update_seqlen_stats_from_cu_seqlens(cu)

        original_all_reduce = torch.distributed.all_reduce
        calls = []

        def spy(tensor, *args, **kwargs):
            calls.append(tensor)
            return original_all_reduce(tensor, *args, **kwargs)

        torch.distributed.all_reduce = spy
        try:
            total_real_tokens, seqlen_squared_sum = consume_seqlen_stats_in_iteration()
        finally:
            torch.distributed.all_reduce = original_all_reduce

        assert calls == [], "consume must not issue all_reduce for a 1-rank DP group"
        assert total_real_tokens == 100 + 200
        assert seqlen_squared_sum == 100**2 + 200**2

    def test_global_stats_skip_collective(self):
        """Stats seeded by ``set_seqlen_stats_in_iteration`` are already global."""
        from tests.unit_tests.test_utilities import Utils

        if Utils.world_size < 2:
            pytest.skip("requires >= 2 ranks")
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )
        set_seqlen_stats_in_iteration(300.0, 50000.0)

        original_all_reduce = torch.distributed.all_reduce
        calls = []

        def spy(tensor, *args, **kwargs):
            calls.append(tensor)
            return original_all_reduce(tensor, *args, **kwargs)

        torch.distributed.all_reduce = spy
        try:
            result = consume_seqlen_stats_in_iteration()
        finally:
            torch.distributed.all_reduce = original_all_reduce

        assert calls == [], "consume must not issue all_reduce for pre-reduced global stats"
        assert result == (300.0, 50000.0)


# 8-GPU topology matrix. Each tuple is ``(tp, cp, pp)`` with ``dp = 8 / (tp*cp*pp)``.
# The matrix covers every model-parallel dim in isolation and the pairwise /
# three-way combinations that fit in 8 GPUs. This pins the contract that:
#   - ``cu_seqlens`` is broadcast-replicated across the TP/CP/PP dims (every
#     rank within one DP group accumulates the same value), and
#   - ``consume_*`` recovers the global DP-summed value by summing over the
#     pure-DP group, which visits each distinct micro-batch exactly once.
_TOPOLOGY_8GPU_PARAMS = [
    # (tp, cp, pp)
    pytest.param(1, 1, 1, id="dp8"),
    pytest.param(2, 1, 1, id="tp2_dp4"),
    pytest.param(1, 2, 1, id="cp2_dp4"),
    pytest.param(1, 1, 2, id="pp2_dp4"),
    pytest.param(2, 2, 1, id="tp2_cp2_dp2"),
    pytest.param(2, 1, 2, id="tp2_pp2_dp2"),
    pytest.param(1, 2, 2, id="cp2_pp2_dp2"),
    pytest.param(2, 2, 2, id="tp2_cp2_pp2_dp1"),
]


class TestAccumulatorTopology:
    """End-to-end correctness across the (TP, CP, PP, DP) matrix on 8 GPUs.

    Production invariant: within one DP group all ranks (TP * CP * PP of them)
    see the SAME ``cu_seqlens`` because it is broadcast across the
    model-parallel dimensions; across DP groups the data differs. The test
    simulates that by making every rank's contribution depend ONLY on its DP
    rank, and asserts the global sum matches the closed-form expectation.
    Catches regressions where the reduction group picks up a replicated dim --
    folding CP in, for instance, doubles every ``cp2`` row.

    Skipped unless launched with ``torchrun --nproc_per_node 8``.
    """

    def setup_method(self):
        _reset_seqlen_accumulator()

    def teardown_method(self):
        from tests.unit_tests.test_utilities import Utils

        _reset_seqlen_accumulator()
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize("tp,cp,pp", _TOPOLOGY_8GPU_PARAMS)
    def test_dp_sum_across_topology(self, tp, cp, pp):
        from megatron.core import mpu
        from tests.unit_tests.test_utilities import Utils

        if Utils.world_size != 8:
            pytest.skip(f"requires exactly 8 ranks; got {Utils.world_size}")
        if tp * cp * pp > Utils.world_size:
            pytest.skip(f"tp*cp*pp={tp*cp*pp} > world_size={Utils.world_size}")

        Utils.initialize_model_parallel(
            tensor_model_parallel_size=tp, pipeline_model_parallel_size=pp, context_parallel_size=cp
        )

        dp_size = Utils.world_size // (tp * cp * pp)
        assert dp_size == mpu.get_data_parallel_world_size()
        dp_rank = mpu.get_data_parallel_rank()

        # Per-DP-group ``cu_seqlens``: a 2-chunk packed sequence whose lengths
        # depend on ``dp_rank`` so that every DP group contributes a DIFFERENT
        # ``sum(L)`` AND ``sum(L^2)``. Every rank in the same DP group must
        # produce the same value -- the replication consume() must not sum.
        len_a = 100 * (dp_rank + 1)
        len_b = 200 * (dp_rank + 1)
        cu = torch.tensor([0, len_a, len_a + len_b], dtype=torch.int32, device='cuda')
        update_seqlen_stats_from_cu_seqlens(cu)

        # Closed-form expected: sum over DP groups of (len_a + len_b) and
        # (len_a^2 + len_b^2). With len_a = 100*(r+1), len_b = 200*(r+1) -->
        # sum_L per DP = 300*(r+1), sum_L_sq per DP = 50000*(r+1)^2.
        expected_total_tokens = sum(300 * (r + 1) for r in range(dp_size))
        expected_sum_sq = sum(50000 * (r + 1) ** 2 for r in range(dp_size))
        total_real_tokens, seqlen_squared_sum = consume_seqlen_stats_in_iteration()
        assert total_real_tokens == pytest.approx(expected_total_tokens), (
            f"topology tp={tp} cp={cp} pp={pp} dp={dp_size}: "
            f"got total_real_tokens={total_real_tokens}, expected {expected_total_tokens}"
        )
        assert seqlen_squared_sum == pytest.approx(expected_sum_sq), (
            f"topology tp={tp} cp={cp} pp={pp} dp={dp_size}: "
            f"got seqlen_squared_sum={seqlen_squared_sum}, expected {expected_sum_sq}"
        )


def _make_dsa_args(dsa_indexer_loss_coeff=0.01, dsa_indexer_use_sparse_loss=False):
    """Minimal MLA + DSA args (GLM-5.2 style, small scale).

    Uses ``dsa_indexer_topk_freq=1`` and ``dsa_indexer_skip_topk_offset=0``
    so every layer computes its own top-k index -- the golden reference can
    set ``num_indexer_layers = num_layers`` without importing the skip-layer
    predicate from megatron.core.

    ``dsa_indexer_loss_coeff`` drives the indexer's fwd/bwd expansion: the
    indexer only has a backward pass when its KL loss is enabled. The default
    here matches the in-tree functional test configs.
    ``dsa_indexer_use_sparse_loss`` selects the sparse (top-k only) KL
    variant, which shrinks the scoring backward to the selected pairs.
    """
    args = GPTModelConfig(
        transformer=MLATransformerConfig(
            num_layers=4,
            hidden_size=512,
            num_attention_heads=8,
            ffn_hidden_size=2048,
            gated_linear_unit=True,
            activation_func=torch.nn.functional.silu,
        ),
        seq_length=256,
        vocab_size=1024,
    )
    cfg = SimpleNamespace(tokenizer=SimpleNamespace(padded_vocab_size=1024))
    args.q_lora_rank = 128
    args.kv_lora_rank = 64
    args.qk_head_dim = 48
    args.qk_pos_emb_head_dim = 16
    args.v_head_dim = 64
    args.experimental_attention_variant = "dsa"
    args.dsa_indexer_n_heads = 4
    args.dsa_indexer_head_dim = 32
    args.dsa_indexer_topk = 16
    args.dsa_indexer_topk_freq = 1
    args.dsa_indexer_skip_topk_offset = 0
    args.dsa_indexer_loss_coeff = dsa_indexer_loss_coeff
    args.dsa_indexer_use_sparse_loss = dsa_indexer_use_sparse_loss
    return args, cfg


def _dsa_golden_layer_terms(
    args, total_tokens, seqlen_squared_sum, num_dsa_layers, num_indexer_layers
):
    """Golden DSA attention terms: ``(token_linear, core)`` coefficients.

    Independent reimplementation of the per-DSA-layer absorbed-MLA projections,
    top-k-scaled sparse core attention, and the indexer (with its own
    KL-loss-dependent expansion). Multiply ``token_linear`` by the real token
    count and ``core`` by ``sum(L^2)``. Shared by the standard-path golden
    (``_dsa_golden_flops``) and the hybrid-path tests.
    """
    fwd_bwd = 3
    fma = 2
    nh = args.num_attention_heads

    # ---- MLA projections (token-linear, per layer) ----
    q_output_dim = nh * (args.qk_head_dim + args.qk_pos_emb_head_dim)
    if args.q_lora_rank is None:
        q_term = args.hidden_size * q_output_dim
    else:
        q_term = args.q_lora_rank * (args.hidden_size + q_output_dim + 1)
    kv_term = (
        args.kv_lora_rank * (args.hidden_size + nh * (args.qk_head_dim + args.v_head_dim) + 1)
        + args.hidden_size * args.qk_pos_emb_head_dim
    )
    o_term = nh * args.v_head_dim * args.hidden_size
    mla_proj_per_layer = fwd_bwd * fma * (q_term + kv_term + o_term)

    # ---- Core attention: absorbed-MLA cost scaled down to top-k sparse pairs.
    # DSA executes ``AbsorbedMLASelfAttention``: QK^T over the compressed KV
    # latent (kv_lora_rank + rope per head) and AV over kv_lora_rank.
    raw_core = nh * (args.kv_lora_rank + args.qk_pos_emb_head_dim) / 2 + nh * args.kv_lora_rank / 2
    mean_seqlen = seqlen_squared_sum / total_tokens
    topk = args.dsa_indexer_topk
    if mean_seqlen <= topk:
        sparse_scale = 1.0
    else:
        dense_pairs = mean_seqlen * mean_seqlen / 2
        topk_pairs = topk * mean_seqlen - topk * topk / 2
        sparse_scale = topk_pairs / dense_pairs
    sparse_core_per_layer = fwd_bwd * fma * raw_core * sparse_scale

    # ---- DSA indexer: only layers that compute their own top-k index ----
    idx_dim = args.dsa_indexer_n_heads * args.dsa_indexer_head_dim
    idx_token = num_indexer_layers * (
        (args.hidden_size if args.q_lora_rank is None else args.q_lora_rank) * idx_dim  # wq_b
        + args.hidden_size * args.dsa_indexer_head_dim  # wk
        + args.hidden_size * args.dsa_indexer_n_heads  # weights_proj
    )
    idx_core = num_indexer_layers * idx_dim / 2
    # The indexer only runs a backward pass when its KL loss is on, and its
    # inputs are detached: projections pay fwd + wgrad, scoring pays fwd + dq + dk.
    # Forward scoring is always dense; with the sparse KL loss the score
    # gradient is nonzero only on the top-k pairs, so dq + dk shrink by the
    # same top-k / dense pair ratio as core attention.
    if (args.dsa_indexer_loss_coeff or 0.0) > 0:
        idx_token_expansion = 2
        if getattr(args, "dsa_indexer_use_sparse_loss", False):
            idx_core_expansion = 1 + 2 * sparse_scale
        else:
            idx_core_expansion = 3
    else:
        idx_token_expansion, idx_core_expansion = 1, 1
    dsa_extra_token = idx_token_expansion * fma * idx_token
    dsa_extra_core = idx_core_expansion * fma * idx_core

    self_attn_term = mla_proj_per_layer * num_dsa_layers + dsa_extra_token
    self_attn_core_term = sparse_core_per_layer * num_dsa_layers + dsa_extra_core
    return self_attn_term, self_attn_core_term


def _dsa_golden_flops(args, cfg, total_tokens, seqlen_squared_sum, num_indexer_layers=None):
    """Independent golden calculator for standard-path DSA FLOPs.

    Reimplements the formula from ``num_floating_point_operations`` so that
    the test does not just call the same code twice. Assumes dense MLPs.
    ``num_indexer_layers`` defaults to every layer, which is what
    ``dsa_indexer_topk_freq=1`` / ``dsa_indexer_skip_topk_offset=0`` give;
    cross-layer sharing cases pass the expected count explicitly.
    """
    fwd_bwd = 3
    fma = 2
    ffn_exp = 3 if args.gated_linear_unit else 2
    mtp_num_layers = args.mtp_num_layers or 0
    num_layers = args.num_layers + mtp_num_layers

    if num_indexer_layers is None:
        num_indexer_layers = num_layers
    self_attn_term, self_attn_core_term = _dsa_golden_layer_terms(
        args, total_tokens, seqlen_squared_sum, num_layers, num_indexer_layers
    )

    mlp = fwd_bwd * fma * args.hidden_size * (args.ffn_hidden_size * ffn_exp * num_layers)
    logit = (
        fwd_bwd * fma * args.hidden_size * cfg.tokenizer.padded_vocab_size * (mtp_num_layers + 1)
    )
    mtp = fwd_bwd * fma * mtp_num_layers * (3 * args.hidden_size + 2 * args.hidden_size**2)

    # Match the public counter's integer result after summing all FLOPs terms.
    return int(
        total_tokens * (mlp + self_attn_term + mtp + logit)
        + seqlen_squared_sum * self_attn_core_term
    )


class TestDSA:
    """DSA sparse-attention FLOPs against an independent golden calculator."""

    def test_bshd(self):
        """BSHD (uniform sequences) must match the golden calculator."""
        args, cfg = _make_dsa_args()
        batch_size = 2
        total_tokens = batch_size * args.seq_length
        sum_sq = batch_size * args.seq_length**2

        flops = num_floating_point_operations(args, batch_size, sequence_length=args.seq_length)
        expected = _dsa_golden_flops(args, cfg, total_tokens, sum_sq)
        assert flops == expected

    def test_thd(self):
        """THD (packed variable-length subsequences) must match the golden
        calculator and be strictly less than BSHD due to the L^2 terms
        (indexer scoring and sparse core attention)."""
        args, cfg = _make_dsa_args()
        batch_size = 2
        packed_lengths = [64, 64, 128, 256]
        total_tokens = sum(packed_lengths)
        thd_sum_sq = sum(L**2 for L in packed_lengths)

        flops = num_floating_point_operations(
            args,
            batch_size,
            sequence_length=args.seq_length,
            seqlen_squared_sum_in_batch=thd_sum_sq,
            total_real_tokens_in_batch=total_tokens,
        )
        expected = _dsa_golden_flops(args, cfg, total_tokens, thd_sum_sq)
        assert isinstance(flops, int)
        assert flops == expected
        # THD must be strictly less than BSHD.
        bshd_flops = num_floating_point_operations(
            args, batch_size, sequence_length=args.seq_length
        )
        assert flops < bshd_flops

    @pytest.mark.parametrize("loss_coeff", [0.0, None])
    def test_indexer_without_loss_is_forward_only(self, loss_coeff):
        """With the indexer KL loss disabled the indexer has no backward pass.

        ``DSAttention.forward`` runs it under ``torch.no_grad()`` in that case,
        so its terms must drop from 2x/3x to 1x rather than keep the global
        fwd+bwd factor. Everything outside the indexer is unchanged.
        """
        args, cfg = _make_dsa_args(dsa_indexer_loss_coeff=loss_coeff)
        batch_size = 2
        total_tokens = batch_size * args.seq_length
        sum_sq = batch_size * args.seq_length**2

        flops = num_floating_point_operations(args, batch_size, sequence_length=args.seq_length)
        assert flops == _dsa_golden_flops(args, cfg, total_tokens, sum_sq)
        # A frozen indexer must cost strictly less than a trained one.
        trained, trained_cfg = _make_dsa_args(0.01)
        assert flops < num_floating_point_operations(
            trained, sequence_length=trained.seq_length, batch_size=batch_size
        )

    @pytest.mark.parametrize("seq_length", [256, 8192])
    def test_sparse_indexer_loss_shrinks_scoring_backward(self, seq_length):
        """``dsa_indexer_use_sparse_loss`` only back-propagates through the
        top-k scores, so the indexer scoring backward must scale with the
        top-k pair ratio instead of staying dense (3x).

        With ``seq_length <= topk`` top-k selects everything and both loss
        variants must agree exactly; past top-k the sparse variant must be
        strictly cheaper and still match the golden calculator.
        """
        batch_size = 2
        total_tokens = batch_size * seq_length
        sum_sq = batch_size * seq_length**2

        dense_args, dense_cfg = _make_dsa_args(dsa_indexer_use_sparse_loss=False)
        sparse_args, sparse_cfg = _make_dsa_args(dsa_indexer_use_sparse_loss=True)
        dense_args.seq_length = sparse_args.seq_length = seq_length

        dense = num_floating_point_operations(
            dense_args, batch_size, sequence_length=dense_args.seq_length
        )
        sparse = num_floating_point_operations(
            sparse_args, batch_size, sequence_length=sparse_args.seq_length
        )
        assert sparse == _dsa_golden_flops(sparse_args, sparse_cfg, total_tokens, sum_sq)
        if seq_length <= sparse_args.dsa_indexer_topk:
            assert sparse == dense
        else:
            assert sparse < dense
            # The sparse backward still costs more than a frozen indexer.
            frozen, frozen_cfg = _make_dsa_args(
                dsa_indexer_loss_coeff=0.0, dsa_indexer_use_sparse_loss=True
            )
            frozen.seq_length = seq_length
            assert sparse > num_floating_point_operations(
                frozen, batch_size, sequence_length=frozen.seq_length
            )

    def test_sparse_loss_ignored_without_indexer_loss(self):
        """Sparse vs dense KL is moot when the indexer loss is off: the
        indexer is forward-only either way and the flag must not change the
        count."""
        batch_size = 2
        off_dense, off_dense_cfg = _make_dsa_args(
            dsa_indexer_loss_coeff=0.0, dsa_indexer_use_sparse_loss=False
        )
        off_sparse, off_sparse_cfg = _make_dsa_args(
            dsa_indexer_loss_coeff=0.0, dsa_indexer_use_sparse_loss=True
        )
        assert num_floating_point_operations(
            off_dense, batch_size, sequence_length=off_dense.seq_length
        ) == (
            num_floating_point_operations(
                off_sparse, batch_size, sequence_length=off_sparse.seq_length
            )
        )

    def test_cross_layer_index_sharing(self):
        """Only layers that compute their own top-k index pay for the indexer.

        ``dsa_indexer_topk_freq=1`` makes ``is_dsa_skip_topk_layer``
        unconditionally False, so the layer-counting logic is only actually
        exercised with sharing on. Here ``freq=4, offset=1`` leaves layers 1 and
        5 computing out of 8, and the Training execution count has to stay in
        lockstep with the predicate in megatron.core.
        """
        args, cfg = _make_dsa_args()
        args.num_layers = 8
        args.dsa_indexer_topk_freq = 4
        args.dsa_indexer_skip_topk_offset = 1
        batch_size = 2
        total_tokens = batch_size * args.seq_length
        sum_sq = batch_size * args.seq_length**2

        # Layers 1..8 compute when (max(L - 1, 0) % 4) == 0, i.e. layers 1 and 5.
        expected = _dsa_golden_flops(args, cfg, total_tokens, sum_sq, num_indexer_layers=2)
        assert (
            num_floating_point_operations(args, batch_size, sequence_length=args.seq_length)
            == expected
        )

        # Sharing must be cheaper than every layer running its own indexer.
        no_sharing, no_sharing_cfg = _make_dsa_args()
        no_sharing.num_layers = 8
        assert num_floating_point_operations(
            args, batch_size, sequence_length=args.seq_length
        ) < num_floating_point_operations(
            no_sharing, batch_size, sequence_length=no_sharing.seq_length
        )

    def test_topk_caps_long_context_growth(self):
        """Pin the bug: a long sequence must not be charged dense ``L^2 / 2``.

        With ``seq_length`` well past ``dsa_indexer_topk`` the old behaviour
        (plain dense MLA core, no top-k scaling) grows quadratically; the
        corrected sparse core term is capped by top-k and only the indexer's
        dense scoring keeps a (much smaller) quadratic component.
        """
        args, cfg = _make_dsa_args()
        args.seq_length = 8192
        batch_size = 1

        corrected = num_floating_point_operations(args, batch_size, sequence_length=args.seq_length)

        # Same model reading as plain MLA (the branch DSA used to fall into).
        dense = deepcopy(args)
        dense.transformer.experimental_attention_variant = None
        assert corrected < num_floating_point_operations(
            dense, batch_size, sequence_length=dense.seq_length
        )

    @pytest.mark.parametrize(
        "mtp_layers, topk_freq, offset, repeated, num_indexer_layers",
        [
            (0, 4, 1, False, 2),
            (2, 4, 1, False, 3),
            (5, 4, 1, False, 4),
            (2, 4, 3, False, 5),
            (2, 1, 0, False, 7),
            (3, 4, 1, True, 5),
        ],
    )
    def test_mtp_layers_use_block_local_numbering(
        self, mtp_layers, topk_freq, offset, repeated, num_indexer_layers
    ):
        """Decoder and MTP layers each start at 1, matching model construction.

        With five decoder layers, freq=4 and offset=1, decoder layers 1 and 5
        compute an index. Two MTP layers add their own layer 1. Repeated MTP
        executes that same layer 1 at every depth. A non-aligned decoder count
        distinguishes restarting MTP numbering from continuing the decoder.
        """
        args, cfg = _make_dsa_args()
        args.num_layers = 5
        args.mtp_num_layers = mtp_layers
        args.mtp_use_repeated_layer = repeated
        args.dsa_indexer_topk_freq = topk_freq
        args.dsa_indexer_skip_topk_offset = offset
        batch = 2
        expected = _dsa_golden_flops(
            args,
            cfg,
            batch * args.seq_length,
            batch * args.seq_length**2,
            num_indexer_layers=num_indexer_layers,
        )
        assert (
            num_floating_point_operations(args, batch, sequence_length=args.seq_length) == expected
        )


class TestDSAHelperEdgeCases:
    """Direct coverage of the helper guards and hybrid variant handling."""

    @pytest.mark.parametrize(
        "loss_coeff,sparse_loss,topk,expected",
        [
            (0.0, False, 16, 22_020_096),
            (0.0, True, 16, 22_020_096),
            (0.01, False, 16, 48_234_496),
            (0.01, True, 16, 41_811_968),
            (0.01, True, 128, 48_234_496),
        ],
    )
    def test_indexer_flops_sparse_loss_expansion(self, loss_coeff, sparse_loss, topk, expected):
        """Projections cost 69,632 FLOPs/token and scoring costs 128 FLOPs/pair.

        Loss doubles projections; scoring pays x3 for dense KL or x(1+2*15/64)
        for top-k=16 at L=128. The sparse flag has no effect without the loss.
        """
        args, _ = _make_dsa_args(loss_coeff, sparse_loss)
        args.dsa_indexer_topk = topk
        assert (
            dsa_indexer_flops(
                args.transformer,
                total_real_tokens_in_batch=256,
                seqlen_squared_sum_in_batch=32768,
                include_backward=True,
            )
            == expected
        )

    def test_sparse_core_scale_degenerate_inputs(self):
        """Zero tokens or an unset top-k fall back to the dense scale of 1.0."""
        from megatron.core.transformer.experimental_attention_variant.dsa import (
            _dsa_sparse_core_scale,
        )

        assert _dsa_sparse_core_scale(0, 0, 2048) == 1.0
        assert _dsa_sparse_core_scale(512, 512 * 4096, None) == 1.0
        # Packed lengths 1 and 2 both fit inside a 128-key window.
        assert _dsa_sparse_core_scale(3, 5, 128) == 1.0

    def test_hybrid_dsa_variant_attribute_ignored(self):
        """Hybrid DSA accounting keys off the 'D' symbols in the layer
        pattern, not ``args.experimental_attention_variant``: on the hybrid
        path a 'D' pattern sets the variant only in the config kwargs (never
        back onto ``args``), so a real ``--hybrid-layer-pattern "D..."``
        launch reaches this code with the attribute still ``None``."""
        args, cfg = _make_hybrid_dsa_args()
        args.hybrid_layer_pattern = "D-D-"
        with_none = num_floating_point_operations(args, 2, sequence_length=args.seq_length)
        args.experimental_attention_variant = "dsa"
        with_variant = num_floating_point_operations(args, 2, sequence_length=args.seq_length)
        assert with_none == pytest.approx(with_variant)


def _make_hybrid_dsa_args(dsa_indexer_loss_coeff=0.01, dsa_indexer_use_sparse_loss=False):
    """DSA args extended with the fields the hybrid FLOPs path reads.

    ``experimental_attention_variant`` is cleared because real hybrid
    launches set the variant only in the config kwargs, never on ``args``.
    """
    args, cfg = _make_dsa_args(
        dsa_indexer_loss_coeff=dsa_indexer_loss_coeff,
        dsa_indexer_use_sparse_loss=dsa_indexer_use_sparse_loss,
    )
    args.experimental_attention_variant = None
    args.mamba_state_dim = 128
    args.mamba_head_dim = 64
    args.mamba_num_groups = 8
    args.mamba_num_heads = 128
    args.gdp_num_householder = 1
    model = HybridModelConfig(
        transformer=args.transformer,
        seq_length=args.seq_length,
        vocab_size=args.vocab_size,
        hybrid_layer_pattern="D-D-",
    )
    return model, cfg


class TestDSAFlopsHelpers:
    """Attention is a single-layer forward count; indexers include backward work."""

    @pytest.mark.parametrize("q_lora_rank", [None, 128])
    @pytest.mark.parametrize("lengths", [(256, 256), (64, 64, 128, 256)])
    def test_attention_is_single_layer_forward(self, q_lora_rank, lengths):
        """The layer counter excludes both indexer work and backward expansion."""
        args, _ = _make_dsa_args()
        args.q_lora_rank = q_lora_rank
        total_tokens = sum(lengths)
        sum_sq = sum(length**2 for length in lengths)
        token_term, core_term = _dsa_golden_layer_terms(
            args, total_tokens, sum_sq, num_dsa_layers=1, num_indexer_layers=0
        )
        expected = (total_tokens * token_term + sum_sq * core_term) / 3
        assert dsa_attention_flops(
            args.transformer,
            total_real_tokens_in_batch=total_tokens,
            seqlen_squared_sum_in_batch=sum_sq,
        ) == pytest.approx(expected, rel=1e-15)

    @pytest.mark.parametrize("pattern, num_indexer_layers", [(None, 2), ("D-D-|D-D-/D-/D-", 4)])
    @pytest.mark.parametrize("loss_coeff", [0.0, 0.01])
    @pytest.mark.parametrize("sparse_loss", [False, True])
    def test_indexer_training_terms(self, pattern, num_indexer_layers, loss_coeff, sparse_loss):
        """Model-wide counting handles pipeline positions, index sharing, and MTP.

        Standard decoder layer 1 and MTP layer 1 compute an index. The hybrid
        main pattern computes at positions 1 and 5, plus position 1 in each MTP depth.
        Pipeline separators must not affect that numbering.
        """
        args, cfg = _make_hybrid_dsa_args(loss_coeff, sparse_loss)
        args.hybrid_layer_pattern = pattern
        args.experimental_attention_variant = "dsa" if pattern is None else None
        args.num_layers = 4 if pattern is None else 8
        args.mtp_num_layers = 2
        args.dsa_indexer_topk_freq = 4
        args.dsa_indexer_skip_topk_offset = 1
        total_tokens = 2 * args.seq_length
        sum_sq = 2 * args.seq_length**2
        actual = num_floating_point_operations(args, 2, sequence_length=args.seq_length)
        if pattern is None:
            expected = _dsa_golden_flops(
                args, cfg, total_tokens, sum_sq, num_indexer_layers=num_indexer_layers
            )
        else:
            # Removing only DSA positions leaves the MLPs and output heads unchanged.
            args.hybrid_layer_pattern = pattern.replace("D", "")
            actual -= num_floating_point_operations(args, 2, sequence_length=args.seq_length)
            token_term, core_term = _dsa_golden_layer_terms(
                args, total_tokens, sum_sq, num_dsa_layers=6, num_indexer_layers=num_indexer_layers
            )
            expected = total_tokens * token_term + sum_sq * core_term
        assert actual == pytest.approx(expected, rel=1e-15)

    def test_no_dsa_layers(self):
        """Non-DSA models need no indexer configuration or estimates."""
        args, _ = _make_hybrid_dsa_args()
        args.hybrid_layer_pattern = "--"
        expected = num_floating_point_operations(args, 2, sequence_length=args.seq_length)
        for name in list(vars(args.transformer)):
            if name.startswith("dsa_"):
                setattr(args.transformer, name, None)
        assert num_floating_point_operations(args, 2, sequence_length=args.seq_length) == expected


class TestHybridDSA:
    """Hybrid-path ('D' layers in --hybrid-layer-pattern) DSA accounting.

    'D' layers contribute attention and indexer FLOPs; deleting them from the
    pattern leaves every other term unchanged. The delta against the
    D-less pattern therefore isolates exactly the DSA terms.
    """

    def _delta(self, args, cfg, pattern_with_d, pattern_without_d, batch=2):
        args.hybrid_layer_pattern = pattern_without_d
        base = num_floating_point_operations(args, batch, sequence_length=args.seq_length)
        args.hybrid_layer_pattern = pattern_with_d
        total = num_floating_point_operations(args, batch, sequence_length=args.seq_length)
        return total - base

    def test_dsa_terms_golden(self):
        """'D' layers add exactly the golden absorbed-MLA + sparse-core +
        indexer cost on top of the same pattern with 'D' positions removed."""
        args, cfg = _make_hybrid_dsa_args()
        batch = 2
        total_tokens = batch * args.seq_length
        sum_sq = batch * args.seq_length**2

        # freq=1 (from _make_dsa_args): both D layers compute their own index.
        delta = self._delta(args, cfg, "D-D-", "--", batch=batch)
        token_term, core_term = _dsa_golden_layer_terms(
            args, total_tokens, sum_sq, num_dsa_layers=2, num_indexer_layers=2
        )
        assert delta == pytest.approx(total_tokens * token_term + sum_sq * core_term)

    def test_sparse_indexer_loss_shrinks_scoring_backward(self):
        """The hybrid call site must apply the same sparse-KL rule as the
        standard path: past top-k the indexer scoring backward covers only
        the selected pairs, so the 'D' delta is strictly smaller than with
        the dense KL and still matches the golden terms."""
        batch = 1
        seq_length = 8192
        total_tokens = batch * seq_length
        sum_sq = batch * seq_length**2

        sparse_args, sparse_cfg = _make_hybrid_dsa_args(dsa_indexer_use_sparse_loss=True)
        dense_args, dense_cfg = _make_hybrid_dsa_args(dsa_indexer_use_sparse_loss=False)
        sparse_args.seq_length = dense_args.seq_length = seq_length

        sparse_delta = self._delta(sparse_args, sparse_cfg, "D-D-", "--", batch=batch)
        dense_delta = self._delta(dense_args, dense_cfg, "D-D-", "--", batch=batch)
        token_term, core_term = _dsa_golden_layer_terms(
            sparse_args, total_tokens, sum_sq, num_dsa_layers=2, num_indexer_layers=2
        )
        assert sparse_delta == pytest.approx(total_tokens * token_term + sum_sq * core_term)
        assert sparse_delta < dense_delta

    def test_cross_layer_index_sharing_uses_block_local_numbers(self):
        """The skip predicate runs on the block's own 1-indexed layer numbers
        (non-DSA positions advance the numbering but never pay the indexer).
        Pattern 'DDDDD' with freq=4, offset=1 computes at layers 1 and 5."""
        args, cfg = _make_hybrid_dsa_args()
        args.dsa_indexer_topk_freq = 4
        args.dsa_indexer_skip_topk_offset = 1
        batch = 2
        total_tokens = batch * args.seq_length
        sum_sq = batch * args.seq_length**2

        from megatron.core.transformer.experimental_attention_variant.dsa import (
            is_dsa_skip_topk_layer,
        )

        expected_indexer_layers = sum(1 for n in range(1, 6) if not is_dsa_skip_topk_layer(n, 1, 4))
        assert expected_indexer_layers == 2

        delta = self._delta(args, cfg, "DDDDD", "", batch=batch)
        token_term, core_term = _dsa_golden_layer_terms(
            args, total_tokens, sum_sq, num_dsa_layers=5, num_indexer_layers=expected_indexer_layers
        )
        assert delta == pytest.approx(total_tokens * token_term + sum_sq * core_term)

    def test_mtp_depths_restart_numbering(self):
        """Hybrid MTP blocks build their inner layers with block-local
        numbers restarting at 1 per depth (``pp_layer_offset=0``), so each
        depth's leading 'D' pays the indexer independently of the main
        pattern. Main 'D-D-' (computes at 1) + 'D-' x 2 depths (each
        computes at 1) with freq=4, offset=1 -> 3 indexer layers of 4 D
        layers total."""
        args, cfg = _make_hybrid_dsa_args()
        args.dsa_indexer_topk_freq = 4
        args.dsa_indexer_skip_topk_offset = 1
        batch = 2
        total_tokens = batch * args.seq_length
        sum_sq = batch * args.seq_length**2

        # Main: D at 1, 3; compute layers are 1, 5, ... -> only 1 pays.
        # Each MTP depth: D at 1 -> pays. Total 1 + 2 = 3.
        delta = self._delta(args, cfg, "D-D-/D-/D-", "--/-/-", batch=batch)
        token_term, core_term = _dsa_golden_layer_terms(
            args, total_tokens, sum_sq, num_dsa_layers=4, num_indexer_layers=3
        )
        assert delta == pytest.approx(total_tokens * token_term + sum_sq * core_term)


def _kpool_golden_scales(mean_length, pool_size, topk, select_tail):
    """Enumerate complete causal pools, independent of the closed-form counter."""
    lower = int(mean_length)
    fraction = mean_length - lower
    counts = []
    for length in (lower, lower + 1):
        attention_pairs = indexer_pairs = dense_pairs = 0
        for query_end in range(1, length + 1):
            pool_ends = list(range(pool_size, query_end + 1, pool_size))
            indexer_pairs += len(pool_ends)
            attention_pairs += len(pool_ends[: topk // pool_size]) * pool_size
            if select_tail:
                attention_pairs += query_end - (pool_ends[-1] if pool_ends else 0)
            dense_pairs += query_end
        compressed_tokens = len(range(pool_size, length + 1, pool_size)) * pool_size
        counts.append((attention_pairs, indexer_pairs, dense_pairs, compressed_tokens))
    attention, indexer, dense, compressed = (
        (1 - fraction) * a + fraction * b for a, b in zip(*counts)
    )
    return attention / dense, indexer / dense, compressed / mean_length


class TestDSAKPool:
    """KPool changes selection, gate/compression work, and forward-only scoring."""

    @pytest.mark.parametrize("length", [3, 4, 7, 17, 33])
    @pytest.mark.parametrize("select_tail", [False, True])
    def test_attention_pairs_match_runtime_selection(self, length, select_tail):
        from megatron.core.transformer.experimental_attention_variant.dsa import (
            _dsa_kpool_attention_scale,
            fused_qk_topk_kpool,
        )

        _, indices = fused_qk_topk_kpool(
            q=torch.ones(length, 1, 2, 8),
            k=torch.ones(length, 1, 8),
            weights=torch.ones(length, 1, 2),
            index_topk=16,
            pool_size=4,
            gate_score=torch.zeros(length, 1, 8),
            ape=torch.zeros(4, 8),
            varlen_starts=torch.zeros(length, dtype=torch.int64),
            varlen_ends=torch.arange(1, length + 1),
            always_select_tail=select_tail,
            return_index_scores=False,
        )
        expected = (indices >= 0).sum().item() / (length * (length + 1) / 2)
        attention_scale = _dsa_kpool_attention_scale(length, length**2, 16, 4, select_tail)
        assert attention_scale == pytest.approx(expected)

    @pytest.mark.parametrize("pool_size", [2, 4, 8])
    @pytest.mark.parametrize("length", [1, 3, 4, 5, 8, 9, 16, 17, 33, 256, 5 / 3, 12.5])
    @pytest.mark.parametrize("select_tail", [False, True])
    def test_causal_pool_counts(self, pool_size, length, select_tail):
        from megatron.core.transformer.experimental_attention_variant.dsa import (
            _dsa_kpool_attention_scale,
        )

        attention, scoring, compression = _kpool_golden_scales(length, pool_size, 16, select_tail)
        actual = _dsa_kpool_attention_scale(2 * length, 2 * length**2, 16, pool_size, select_tail)
        args, _ = _make_dsa_args(dsa_indexer_loss_coeff=0)
        args.dsa_indexer_kpool = pool_size
        projections = 2 * (128 * 4 * 32 + 512 * 32 + 512 * 4 + 512 * 32)
        expected = 2 * length * (projections + 2 * 32 * compression) + 2 * length**2 * (
            4 * 32 * scoring
        )
        flops = dsa_indexer_flops(
            args.transformer,
            total_real_tokens_in_batch=2 * length,
            seqlen_squared_sum_in_batch=2 * length**2,
        )
        assert actual == pytest.approx(attention)
        assert flops == pytest.approx(expected)
        assert 0 <= actual <= 1
        if select_tail and length <= 16:
            assert actual == pytest.approx(1)
        if length < pool_size - 1:
            assert flops == 2 * length * projections

    @pytest.mark.parametrize("q_lora_rank", [None, 128])
    @pytest.mark.parametrize("length", [3, 4, 19, 256])
    def test_forward_indexer_cost(self, q_lora_rank, length):
        args, _ = _make_dsa_args(dsa_indexer_loss_coeff=0)
        args.q_lora_rank = q_lora_rank
        args.dsa_indexer_kpool = 4
        tokens, sum_sq = 2 * length, 2 * length**2
        _, scoring_scale, compression_scale = _kpool_golden_scales(length, 4, 16, True)
        # Ordinary Q/K/weight projections plus one extra hidden -> head_dim gate.
        index_dim = args.dsa_indexer_n_heads * args.dsa_indexer_head_dim
        projections = (
            2
            * tokens
            * (
                (args.hidden_size if q_lora_rank is None else q_lora_rank) * index_dim
                + 2 * args.hidden_size * args.dsa_indexer_head_dim
                + args.hidden_size * args.dsa_indexer_n_heads
            )
        )
        compression = 2 * tokens * compression_scale * args.dsa_indexer_head_dim
        scoring = sum_sq * index_dim * scoring_scale
        assert dsa_indexer_flops(
            args.transformer, total_real_tokens_in_batch=tokens, seqlen_squared_sum_in_batch=sum_sq
        ) == pytest.approx(projections + compression + scoring)

    @pytest.mark.parametrize("pool_size", [2, 4, 8])
    @pytest.mark.parametrize("select_tail", [False, True])
    @pytest.mark.parametrize("lengths", [(3, 3), (256, 256), (17, 19, 25)])
    @pytest.mark.parametrize(
        "pattern, decoder_layers, mtp_layers, repeated, attention_layers, indexer_layers",
        [
            (None, 5, 2, False, 7, 3),
            (None, 5, 3, True, 8, 5),
            ("D-D-D-D-/D-/D-", 8, 2, False, 6, 4),
        ],
    )
    def test_standard_and_hybrid_totals(
        self,
        pool_size,
        select_tail,
        lengths,
        pattern,
        decoder_layers,
        mtp_layers,
        repeated,
        attention_layers,
        indexer_layers,
    ):
        args, cfg = _make_hybrid_dsa_args(dsa_indexer_loss_coeff=0)
        args.experimental_attention_variant = "dsa" if pattern is None else None
        args.hybrid_layer_pattern = pattern
        args.num_layers = decoder_layers
        args.mtp_num_layers = mtp_layers
        args.mtp_use_repeated_layer = repeated
        args.dsa_indexer_topk_freq = 4
        args.dsa_indexer_skip_topk_offset = 1
        args.dsa_indexer_kpool = 1
        tokens, sum_sq = sum(lengths), sum(length**2 for length in lengths)
        stats = dict(total_real_tokens_in_batch=tokens, seqlen_squared_sum_in_batch=sum_sq)
        before = num_floating_point_operations(args, 2, sequence_length=args.seq_length, **stats)
        _, old_core = _dsa_golden_layer_terms(
            args, tokens, sum_sq, attention_layers, indexer_layers
        )
        attention_scale, scoring_scale, compression_scale = _kpool_golden_scales(
            sum_sq / tokens, pool_size, args.dsa_indexer_topk, select_tail
        )
        new_core = (
            3
            * attention_layers
            * args.num_attention_heads
            * (2 * args.kv_lora_rank + args.qk_pos_emb_head_dim)
            * attention_scale
            + indexer_layers * args.dsa_indexer_n_heads * args.dsa_indexer_head_dim * scoring_scale
        )
        extra_projection_and_compression = (
            2
            * tokens
            * indexer_layers
            * args.dsa_indexer_head_dim
            * (args.hidden_size + compression_scale)
        )
        expected_delta = extra_projection_and_compression + sum_sq * (new_core - old_core)
        args.dsa_indexer_kpool = pool_size
        args.dsa_indexer_kpool_always_select_tail = select_tail
        after = num_floating_point_operations(args, 2, sequence_length=args.seq_length, **stats)
        assert isinstance(after, int)
        # Each public total is independently truncated to an integer.
        assert after - before == pytest.approx(expected_delta, rel=0, abs=1)

    def test_invalid_indexer_loss(self):
        args, _ = _make_dsa_args()
        args.dsa_indexer_kpool = 4
        with pytest.raises(ValueError, match="indexer loss to be disabled"):
            dsa_indexer_flops(
                args.transformer,
                total_real_tokens_in_batch=512,
                seqlen_squared_sum_in_batch=131072,
                include_backward=True,
            )

    @pytest.mark.parametrize("topk", [None, 0, 3])
    def test_invalid_pool_budget(self, topk):
        from megatron.core.transformer.experimental_attention_variant.dsa import (
            _dsa_kpool_attention_scale,
        )

        with pytest.raises(ValueError, match="positive top-k divisible"):
            _dsa_kpool_attention_scale(512, 131072, topk, 4, True)

    def test_empty_batch(self):
        from megatron.core.transformer.experimental_attention_variant.dsa import (
            _dsa_kpool_attention_scale,
        )

        assert _dsa_kpool_attention_scale(0, 0, 16, 4, True) == 0
        args, _ = _make_dsa_args(dsa_indexer_loss_coeff=0)
        args.dsa_indexer_kpool = 4
        assert (
            dsa_indexer_flops(
                args.transformer, total_real_tokens_in_batch=0, seqlen_squared_sum_in_batch=0
            )
            == 0
        )
