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
from megatron.core.activations import situlu
from megatron.core.models.hybrid.hybrid_layer_specs import gdp_stack_spec
from megatron.core.ssm.gated_delta_product import GatedDeltaProductMixer
from megatron.core.ssm.mamba_mixer import MambaMixer
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.attention import SelfAttention
from megatron.core.transformer.experimental_attention_variant.dsa import (
    DSAIndexer,
    DSAttention,
    dsa_attention_flops,
)
from megatron.core.transformer.experimental_attention_variant.dsa import (
    dsa_indexer_flops as core_dsa_indexer_flops,
)
from megatron.core.transformer.transformer_config import MLATransformerConfig
from megatron.training.logging.dsa_flops import dsa_indexer_flops
from megatron.training.models import GPTModelConfig, HybridModelConfig, T5ModelConfig
from megatron.training.training import (
    accumulate_seqlen_stats,
    consume_seqlen_stats_in_iteration,
    consume_vision_model_flops_stats,
    num_floating_point_operations,
    reset_seqlen_stats_in_iteration,
    set_seqlen_stats_in_iteration,
    update_seqlen_stats_from_cu_seqlens,
    update_seqlen_stats_from_padding_mask,
    update_vision_model_flops_stats,
    validate_vision_flops_metadata,
)
from tests.unit_tests.test_utilities import make_flops_test_layer, make_hybrid_flops_test_chunk

pytestmark = pytest.mark.launch_on_gb200


def _reset_seqlen_accumulator():
    """Tear down the per-iteration accumulator between tests."""
    training_module._seqlen_stats_in_iteration = None
    training_module._seqlen_stats_active = False
    training_module._seqlen_stats_are_global = False
    training_module._seqlen_stats_recording_enabled = True


def _reset_vision_flops_accumulator():
    """Tear down the per-iteration vision FLOPs accumulator between tests."""
    training_module._vision_flops_stats_in_iteration = None
    training_module._vision_flops_missing_runtime_stats_warned = False


def _make_gpt_args(
    *,
    num_layers=4,
    hidden_size=512,
    num_attention_heads=8,
    seq_length=1024,
    swiglu=True,
    ffn_hidden_size=None,
    padded_vocab_size=32000,
):
    """Minimal args for a dense MHA Transformer (no GQA, no MoE, no MLA, no MTP)."""
    args = SimpleNamespace()
    args.num_layers = num_layers
    args.hidden_size = hidden_size
    args.num_attention_heads = num_attention_heads
    args.seq_length = seq_length
    args.decoder_seq_length = None
    args.swiglu = swiglu
    args.ffn_hidden_size = ffn_hidden_size if ffn_hidden_size is not None else 4 * hidden_size
    args.kv_channels = hidden_size // num_attention_heads
    args.group_query_attention = False
    args.num_query_groups = num_attention_heads
    args.attention_output_gate = False
    args.gated_attention_proj_granularity = "elementwise"
    args.enable_attention_residuals = False
    args.attn_res_block_layers = None
    args.multi_latent_attention = False
    # MoE / MTP disabled.
    args.num_experts = None
    args.moe_layer_freq = 1
    args.moe_router_topk = 0
    args.moe_ffn_hidden_size = None
    args.moe_latent_size = None
    args.moe_shared_expert_intermediate_size = None
    args.mtp_num_layers = None
    args.mtp_use_repeated_layer = False
    args.mtp_detach_heads = False
    # Linear attention disabled.
    args.experimental_attention_variant = None
    args.linear_attention_freq = None
    args.linear_key_head_dim = None
    args.linear_value_head_dim = None
    args.linear_num_key_heads = None
    args.linear_num_value_heads = None
    args.linear_conv_kernel_dim = None
    args.gdp_num_householder = 3
    args.kda_f_lora_rank = None
    args.kda_gate_lora_rank = None
    # MLA fields (unused but referenced).
    args.q_lora_rank = None
    args.qk_head_dim = None
    args.qk_pos_emb_head_dim = None
    args.kv_lora_rank = None
    args.v_head_dim = None
    # Not a hybrid model.
    args.hybrid_layer_pattern = None

    cfg = SimpleNamespace(tokenizer=SimpleNamespace(padded_vocab_size=padded_vocab_size))

    return args, cfg


def _make_hybrid_args(*, num_layers=4, hidden_size=512, num_attention_heads=8, seq_length=1024):
    """Minimal args for a 2-attn + 2-mamba hybrid model."""
    args, cfg = _make_gpt_args(
        num_layers=num_layers,
        hidden_size=hidden_size,
        num_attention_heads=num_attention_heads,
        seq_length=seq_length,
    )
    # ``M`` = Mamba, ``*`` = attention, ``-`` = MLP.
    args.hybrid_layer_pattern = "*M*M"
    args.mamba_state_dim = 128
    args.mamba_head_dim = 64
    args.mamba_num_groups = 8
    args.mamba_num_heads = 128
    return args, cfg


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


def _make_hybrid_model(mixer_type=MambaMixer):
    """Build a FLOP-reporting chunk with alternating attention and mixer layers."""
    args = _make_gpt_config()
    # ``M`` = Mamba, ``*`` = attention, ``-`` = MLP.
    args.transformer.mamba_state_dim = 128
    args.transformer.mamba_head_dim = 64
    args.transformer.mamba_num_groups = 8
    args.transformer.mamba_num_heads = 128
    args.transformer.gdp_num_householder = 3
    config = args.transformer
    model_config = HybridModelConfig(
        transformer=config,
        seq_length=args.seq_length,
        vocab_size=args.vocab_size,
        hybrid_layer_pattern="*M*M",
    )
    layers = []
    for _ in range(2):
        layers.append(make_flops_test_layer(SelfAttention, config))
        if mixer_type is MambaMixer:
            mixer = make_flops_test_layer(
                MambaMixer,
                config,
                d_model=config.hidden_size,
                d_inner=config.mamba_num_heads * config.mamba_head_dim,
                nheads=config.mamba_num_heads,
            )
        else:
            mixer = make_flops_test_layer(mixer_type, config)
        layers.append(mixer)
    return model_config, [make_hybrid_flops_test_chunk(config, layers, vocab_size=args.vocab_size)]


def _args_model_config(args, cfg):
    """Build a model-config view of a flat, dev-style ``args`` namespace.

    ``num_floating_point_operations`` reads a model config with a nested
    ``transformer`` config. The flat fixtures map onto it field for field,
    except for the names the config API derives differently: the GLU
    activation, the MoE expert count, the GQA group count, and the vocab.
    """
    situ_glu = getattr(args, "situ_glu", False)
    transformer = SimpleNamespace(**vars(args))
    transformer.gated_linear_unit = bool(args.swiglu or situ_glu)
    if situ_glu:
        transformer.activation_func = situlu
    elif args.swiglu:
        transformer.activation_func = torch.nn.functional.silu
    else:
        transformer.activation_func = torch.nn.functional.gelu
    transformer.num_moe_experts = args.num_experts
    if not args.group_query_attention:
        transformer.num_query_groups = args.num_attention_heads
    transformer.tensor_model_parallel_size = 1
    return SimpleNamespace(
        transformer=transformer,
        hybrid_layer_pattern=args.hybrid_layer_pattern,
        seq_length=args.seq_length,
        vocab_size=cfg.tokenizer.padded_vocab_size,
        should_pad_vocab=False,
        make_vocab_size_divisible_by=1,
    )


def _flops(args, cfg, batch_size, **kwargs):
    """Call ``num_floating_point_operations`` with an ``(args, cfg)`` fixture pair.

    Model configs (``GPTModelConfig`` / ``HybridModelConfig``) pass through
    unchanged. Flat ``args`` namespaces go through ``_args_model_config`` and
    also supply the vision-encoder metadata.
    """
    if hasattr(args, "transformer"):
        model_config = args
    else:
        model_config = _args_model_config(args, cfg)
        kwargs.setdefault("vision_args", args)
    decoder_seq_length = getattr(args, "decoder_seq_length", None)
    kwargs.setdefault(
        "sequence_length", decoder_seq_length if decoder_seq_length is not None else args.seq_length
    )
    return num_floating_point_operations(model_config, batch_size, **kwargs)


def _make_kda_hybrid_args():
    """Minimal KDA dimensions for hybrid FLOPs tests."""
    args, cfg = _make_hybrid_args()
    args.hybrid_layer_pattern = "K"
    args.linear_key_head_dim = 32
    args.linear_value_head_dim = 32
    args.kda_f_lora_rank = 16
    args.kda_gate_lora_rank = None
    args.linear_num_key_heads = 8
    args.linear_num_value_heads = 8
    args.linear_conv_kernel_dim = 4
    return args, cfg


def _make_mla_hybrid_args():
    """Minimal head-wise gated MLA dimensions for hybrid FLOPs tests."""
    args, cfg = _make_hybrid_args()
    args.hybrid_layer_pattern = "+"
    args.q_lora_rank = 128
    args.qk_head_dim = 48
    args.qk_pos_emb_head_dim = 16
    args.kv_lora_rank = 256
    args.v_head_dim = 64
    args.attention_output_gate = True
    args.gated_attention_proj_granularity = "headwise"
    return args, cfg


def test_situ_glu_counts_the_same_ffn_gemms_as_swiglu():
    swiglu_args, swiglu_cfg = _make_gpt_args(swiglu=True)
    situ_glu_args, situ_glu_cfg = _make_gpt_args(swiglu=False)
    situ_glu_args.situ_glu = True

    assert _flops(situ_glu_args, situ_glu_cfg, batch_size=8) == _flops(
        swiglu_args, swiglu_cfg, batch_size=8
    )


def _enable_qwen35_vision_flops(args, validate=True):
    """Attach a small Qwen3.5-VL vision configuration to decoder args.

    Mirrors what ``examples/multimodal_dev/models/qwen35_vl/factory.py:
    set_vision_flops_metadata`` sets on ``args``, including calling
    ``validate_vision_flops_metadata`` (unless ``validate=False``, used by
    tests that want to construct an invalid config and validate it
    themselves after further mutating a field).
    """
    args.count_vision_model_flops = True
    args.vision_flops_variant = "qwen35_vl"
    args.vision_num_layers = 2
    args.vision_hidden_size = 8
    args.vision_ffn_hidden_size = 16
    args.vision_num_attention_heads = 2
    args.vision_kv_channels = 4
    args.vision_in_channels = 3
    args.vision_patch_size = 2
    args.vision_temporal_patch_size = 2
    args.vision_spatial_merge_size = 2
    args.vision_out_hidden_size = 12
    args.image_size = 8
    if validate:
        validate_vision_flops_metadata(args)
    return args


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
        args, chunks = _make_hybrid_model()
        batch_size = 4

        default_flops = num_floating_point_operations(
            args, batch_size, hybrid_models=chunks, sequence_length=args.seq_length
        )
        explicit_flops = num_floating_point_operations(
            args,
            batch_size,
            hybrid_models=chunks,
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


class TestMTPE2ETVFlops:
    """E2E TV adds one frozen target-output projection to the FLOPs count."""

    @pytest.mark.parametrize("hybrid", [False, True])
    def test_counts_one_forward_only_target_projection(self, hybrid):
        args, cfg = _make_hybrid_args() if hybrid else _make_gpt_args()
        args.mtp_num_layers = 3
        args.mtp_loss_type = "cross_entropy"
        batch_size = 2
        cross_entropy_flops = _flops(args, cfg, batch_size)

        args.mtp_loss_type = "e2e_tv"
        e2e_tv_flops = _flops(args, cfg, batch_size)

        expected_extra = (
            2 * batch_size * args.seq_length * args.hidden_size * cfg.tokenizer.padded_vocab_size
        )
        assert e2e_tv_flops - cross_entropy_flops == expected_extra


class TestQwen35VisionFlops:
    """Qwen3.5-VL vision work is additive to either decoder FLOPs path."""

    @pytest.mark.parametrize(
        "args, cfg",
        [
            pytest.param(*_make_gpt_args(), id="standard-decoder"),
            pytest.param(*_make_hybrid_args(), id="hybrid-decoder"),
        ],
    )
    def test_runtime_grid_stats_add_exact_vision_flops(self, args, cfg):
        batch_size = 2
        decoder_flops = _flops(args, cfg, batch_size)
        _enable_qwen35_vision_flops(args)

        # Equivalent to grids [[2, 4, 4], [1, 2, 4]]:
        # patches = 2*16 + 1*8 = 40
        # attention sumsq = 2*16^2 + 1*8^2 = 576
        # merged tokens = 2*(2*2) + 1*(1*2) = 10
        vision_stats = {
            "vision_total_tokens_in_batch": 40,
            "vision_seqlen_squared_sum_in_batch": 576,
            "vision_merged_tokens_in_batch": 10,
        }
        multimodal_flops = _flops(args, cfg, batch_size, **vision_stats)

        # Hand-computed for the tiny config set by _enable_qwen35_vision_flops
        # (hidden=8, ffn=16, heads=2, kv_channels=4, in_channels=3, patch=2,
        # temporal_patch=2, spatial_merge=2, out_hidden=12, num_layers=2) --
        # an independent oracle a wrong factor in the implementation cannot
        # influence, unlike re-deriving the same formula here.
        #   projection_size = kv_channels * heads = 4 * 2 = 8
        #   patch_dim = in_channels * temporal_patch * patch * patch = 3*2*2*2 = 24
        #   merge_dim = hidden * spatial_merge^2 = 8 * 2^2 = 32
        #   matmul_factor = 3 (fwd+bwd) * 2 (fma) = 6
        #   patch_embed = matmul_factor * total_patches * patch_dim * hidden
        #               = 6 * 40 * 24 * 8 = 46080
        #   per_layer_proj = matmul_factor * total_patches
        #       * (hidden*3*projection_size + projection_size*hidden + hidden*ffn + ffn*hidden)
        #       = 6 * 40 * (8*24 + 64 + 128 + 128) = 6 * 40 * 512 = 122880
        #   per_layer_attn = 3 * 4 * attention_sum_sq * projection_size
        #       = 12 * 576 * 8 = 55296
        #   transformer = num_layers * (per_layer_proj + per_layer_attn)
        #       = 2 * (122880 + 55296) = 356352
        #   merger = matmul_factor * merged_tokens * (merge_dim*merge_dim + merge_dim*out_hidden)
        #       = 6 * 10 * (1024 + 384) = 84480
        #   total = patch_embed + transformer + merger = 46080 + 356352 + 84480 = 486912
        assert multimodal_flops - decoder_flops == 486912

    def test_missing_runtime_stats_omit_vision_flops(self):
        # No nominal fallback: without runtime grid_thw statistics the vision
        # contribution is excluded rather than synthesised from --image-size
        # and vision_temporal_patch_size, which describe a patch kernel depth
        # and a mock-data resolution, not the runtime (T, H, W) grid.
        args, cfg = _make_gpt_args()
        batch_size = 3
        decoder_flops = _flops(args, cfg, batch_size)

        _enable_qwen35_vision_flops(args)
        assert _flops(args, cfg, batch_size) == decoder_flops

    def test_temporal_extent_independent_of_temporal_patch_size(self):
        # T is whatever the processor emitted, never vision_temporal_patch_size.
        # Same total patch count, different temporal split -> same token-linear
        # work but different per-frame attention work.
        args, cfg = _make_gpt_args()
        _enable_qwen35_vision_flops(args)
        common = dict(vision_total_tokens_in_batch=32, vision_merged_tokens_in_batch=8)

        # T=1, 4x8 grid: one 32-long sequence -> sum(L^2) = 1024.
        one_frame = _flops(args, cfg, 2, vision_seqlen_squared_sum_in_batch=1024, **common)
        # T=4, 4x2 grid: four 8-long sequences -> sum(L^2) = 4 * 64 = 256.
        four_frames = _flops(args, cfg, 2, vision_seqlen_squared_sum_in_batch=256, **common)
        # Only the attention term differs: 2 layers * 3 * 4 * dsum * proj(=8).
        assert one_frame - four_frames == 2 * 12 * (1024 - 256) * 8

    def test_partial_runtime_stats_fail_loudly(self):
        args, cfg = _make_gpt_args()
        _enable_qwen35_vision_flops(args)
        with pytest.raises(ValueError, match="must be provided together"):
            _flops(args, cfg, batch_size=2, vision_total_tokens_in_batch=40)

    def test_invalid_vision_metadata_fails_loudly(self):
        # Metadata is validated eagerly (at model-construction time), not
        # inside num_floating_point_operations -- see validate_vision_flops_metadata.
        args, _ = _make_gpt_args()
        _enable_qwen35_vision_flops(args, validate=False)
        args.vision_spatial_merge_size = 0
        with pytest.raises(ValueError, match="metadata must be positive"):
            validate_vision_flops_metadata(args)

    def test_negative_runtime_stats_fail_loudly(self):
        args, cfg = _make_gpt_args()
        _enable_qwen35_vision_flops(args)
        with pytest.raises(ValueError, match="must be non-negative"):
            _flops(
                args,
                cfg,
                batch_size=2,
                vision_total_tokens_in_batch=-1,
                vision_seqlen_squared_sum_in_batch=0,
                vision_merged_tokens_in_batch=0,
            )

    def test_unvalidated_metadata_fails_with_an_actionable_error(self):
        # An entry point that sets count_vision_model_flops without routing
        # through validate_vision_flops_metadata must get a pointer to the
        # validator, not a bare AttributeError at iteration 1.
        args, cfg = _make_gpt_args()
        _enable_qwen35_vision_flops(args, validate=False)
        with pytest.raises(ValueError, match="validate_vision_flops_metadata"):
            _flops(
                args,
                cfg,
                batch_size=2,
                vision_total_tokens_in_batch=40,
                vision_seqlen_squared_sum_in_batch=576,
                vision_merged_tokens_in_batch=10,
            )

    def test_enabled_unknown_variant_fails_loudly(self):
        args, _ = _make_gpt_args()
        _enable_qwen35_vision_flops(args, validate=False)
        args.vision_flops_variant = "unknown"
        with pytest.raises(ValueError, match="Unsupported vision FLOPs variant"):
            validate_vision_flops_metadata(args)

    def test_disabled_vision_preserves_decoder_only_result(self):
        args, cfg = _make_gpt_args()
        decoder_flops = _flops(args, cfg, batch_size=2)
        args.count_vision_model_flops = False
        args.vision_flops_variant = "unknown"
        assert _flops(args, cfg, batch_size=2) == decoder_flops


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
    """The constructed hybrid attention layers respond to the squared sequence lengths."""

    def test_hybrid_thd_below_bshd(self):
        args, chunks = _make_hybrid_model()
        batch_size = 4
        s = args.seq_length

        thd_sum = batch_size * 4 * (s // 4) ** 2  # 4 chunks of s/4
        flops_thd = num_floating_point_operations(
            args,
            batch_size,
            hybrid_models=chunks,
            sequence_length=args.seq_length,
            seqlen_squared_sum_in_batch=thd_sum,
        )
        flops_bshd = num_floating_point_operations(
            args, batch_size, hybrid_models=chunks, sequence_length=args.seq_length
        )

        assert flops_thd < flops_bshd

    def test_hybrid_attention_layers_count(self):
        """Mamba/MLP/MoE layers are L-linear, so the L^2 delta is exactly the
        attention layers' core-attention contribution."""
        args, chunks = _make_hybrid_model()
        batch_size = 4

        bshd_sum = batch_size * args.seq_length * args.seq_length
        flops_bshd = num_floating_point_operations(
            args, batch_size, hybrid_models=chunks, sequence_length=args.seq_length
        )
        flops_doubled = num_floating_point_operations(
            args,
            batch_size,
            hybrid_models=chunks,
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

    def test_mla_attention_variants_are_counted(self):
        """Regression: DSv4 MLA attention variants (CSA 'C', HCA 'H', Window 'W',
        DS_ATTENTION 'D') must contribute attention FLOPs. Previously these symbols
        were omitted, so a pattern made entirely of C/H/W layers reported zero
        attention FLOPs -- roughly halving the throughput estimate."""
        args, cfg = _make_hybrid_args()
        args.multi_latent_attention = True
        # MLA dims (DSv4-like; values only need to be self-consistent and positive).
        args.q_lora_rank = 256
        args.kv_lora_rank = 32
        args.qk_head_dim = 64
        args.qk_pos_emb_head_dim = 32
        args.v_head_dim = 64
        batch_size = 4

        # MLA attention variants (C, H) must be counted exactly like dense MLA '+'.
        # Both patterns are 2 MLA + 2 Mamba layers, so they yield identical FLOPs.
        # Regular attention '*' is intentionally not the reference: hybrid grammar
        # assigns different projection work to '*' and '+'.
        args.hybrid_layer_pattern = "CMHM"
        flops_mla_variants = _flops(args, cfg, batch_size)
        args.hybrid_layer_pattern = "+M+M"
        flops_dense_mla = _flops(args, cfg, batch_size)

        assert flops_mla_variants == flops_dense_mla
        # And attention must be a non-trivial contributor: dropping the two
        # attention layers entirely (all Mamba) changes the estimate.
        args.hybrid_layer_pattern = "MMMM"
        flops_no_attn = _flops(args, cfg, batch_size)
        assert flops_mla_variants != flops_no_attn


class TestHybridMatchesStandard:
    """The hybrid-model path (``hybrid_flops`` / ``mla_attn_layer_flops``) must
    agree with the standard-model path (``transformer_flops``) for an equivalent
    architecture.

    A dense Transformer with ``N`` layers has ``N`` attention sub-layers and
    ``N`` MLP sub-layers. The hybrid path models those as separate layers, so the
    matching hybrid pattern is ``N`` attention layers interleaved with ``N`` MLP
    layers (``"*-" * N``). With identical hidden / head / ffn / vocab dims the
    two estimates must be bit-for-bit equal -- this pins ``mla_attn_layer_flops``
    (and the dense ``attn_layer_flops``) against the reference MLA / MHA / GQA
    terms in ``transformer_flops`` (see GitHub PR #5358), both for BSHD and for
    the THD ``sum(L_i^2)`` / real-token scaling.
    """

    @staticmethod
    def _equivalent_pair(configure, num_layers=3):
        """Build (standard_args, standard_cfg, hybrid_args, hybrid_cfg) for one architecture."""
        standard, standard_cfg = _make_gpt_args(num_layers=num_layers)
        configure(standard)

        hybrid, hybrid_cfg = _make_gpt_args(num_layers=num_layers)
        configure(hybrid)
        # The hybrid path reads Mamba dims even when no Mamba layers are present.
        hybrid.mamba_state_dim = 128
        hybrid.mamba_head_dim = 64
        hybrid.mamba_num_groups = 8
        hybrid.mamba_num_heads = 128
        hybrid.gdp_num_householder = 3
        # Match the standard model's attention implementation explicitly:
        # '*' is regular attention and '+' is dense MLA in the hybrid grammar.
        attention_symbol = "+" if hybrid.multi_latent_attention else "*"
        hybrid.hybrid_layer_pattern = (attention_symbol + "-") * num_layers
        return standard, standard_cfg, hybrid, hybrid_cfg

    def _assert_match(self, configure):
        standard, standard_cfg, hybrid, hybrid_cfg = self._equivalent_pair(configure)
        batch_size = 4

        # BSHD: closed-form defaults.
        assert _flops(standard, standard_cfg, batch_size) == _flops(hybrid, hybrid_cfg, batch_size)

        # THD: both paths must consume the ragged stats identically.
        s = standard.seq_length
        thd_sum_sq = batch_size * 4 * (s // 4) ** 2
        thd_tokens = batch_size * s * 3 // 4
        assert _flops(
            standard,
            standard_cfg,
            batch_size,
            seqlen_squared_sum_in_batch=thd_sum_sq,
            total_real_tokens_in_batch=thd_tokens,
        ) == _flops(
            hybrid,
            hybrid_cfg,
            batch_size,
            seqlen_squared_sum_in_batch=thd_sum_sq,
            total_real_tokens_in_batch=thd_tokens,
        )

    def test_dense_mha(self):
        self._assert_match(lambda args: None)

    def test_gqa(self):
        def configure(args):
            args.group_query_attention = True
            args.num_query_groups = 2

        self._assert_match(configure)

    def test_mla_with_q_lora(self):
        def configure(args):
            args.multi_latent_attention = True
            args.group_query_attention = False
            args.q_lora_rank = 256
            args.qk_head_dim = 64
            args.qk_pos_emb_head_dim = 32
            args.kv_lora_rank = 256
            args.v_head_dim = 64

        self._assert_match(configure)

    def test_mla_without_q_lora(self):
        def configure(args):
            args.multi_latent_attention = True
            args.group_query_attention = False
            args.q_lora_rank = None
            args.qk_head_dim = 64
            args.qk_pos_emb_head_dim = 32
            args.kv_lora_rank = 256
            args.v_head_dim = 64

        self._assert_match(configure)

    @pytest.mark.parametrize("gate_granularity", ("elementwise", "headwise"))
    def test_mla_output_gate(self, gate_granularity):
        def configure(args):
            args.multi_latent_attention = True
            args.group_query_attention = False
            args.q_lora_rank = 256
            args.qk_head_dim = 64
            args.qk_pos_emb_head_dim = 32
            args.kv_lora_rank = 256
            args.v_head_dim = 64
            args.attention_output_gate = True
            args.gated_attention_proj_granularity = gate_granularity

        self._assert_match(configure)


class TestMTPLogitFlops:
    """MTP head detachment removes draft wgrad without changing the final LM head."""

    @pytest.mark.parametrize(
        "make_args", (_make_gpt_args, _make_hybrid_args), ids=("standard", "hybrid")
    )
    @pytest.mark.parametrize("mtp_loss_type", ("cross_entropy", "e2e_tv"))
    def test_detached_draft_heads_omit_only_weight_gradient(self, make_args, mtp_loss_type):
        args, cfg = make_args()
        args.mtp_num_layers = 3
        args.mtp_loss_type = mtp_loss_type
        batch_size = 2
        total_tokens = batch_size * args.seq_length

        args.mtp_detach_heads = False
        attached_flops = _flops(args, cfg, batch_size)
        args.mtp_detach_heads = True
        detached_flops = _flops(args, cfg, batch_size)

        # One FMA-counted output-projection pass (wgrad) disappears per draft
        # head. Forward and hidden-state dgrad remain.
        expected_removed_wgrad = (
            2
            * total_tokens
            * args.hidden_size
            * cfg.tokenizer.padded_vocab_size
            * args.mtp_num_layers
        )
        assert attached_flops - detached_flops == expected_removed_wgrad

    @pytest.mark.parametrize(
        "make_args", (_make_gpt_args, _make_hybrid_args), ids=("standard", "hybrid")
    )
    def test_detached_heads_preserve_e2e_tv_target_projection(self, make_args):
        args, cfg = make_args()
        args.mtp_num_layers = 3
        args.mtp_detach_heads = True
        batch_size = 2

        args.mtp_loss_type = "cross_entropy"
        cross_entropy_flops = _flops(args, cfg, batch_size)
        args.mtp_loss_type = "e2e_tv"
        e2e_tv_flops = _flops(args, cfg, batch_size)

        # The frozen target projection adds one forward pass, independent of
        # the number of draft heads and their omitted weight gradients.
        expected_target_projection = (
            2 * batch_size * args.seq_length * args.hidden_size * cfg.tokenizer.padded_vocab_size
        )
        assert e2e_tv_flops - cross_entropy_flops == expected_target_projection

    @pytest.mark.parametrize(
        "make_args", (_make_gpt_args, _make_hybrid_args), ids=("standard", "hybrid")
    )
    def test_detach_flag_does_not_change_final_lm_head(self, make_args):
        args, cfg = make_args()
        args.mtp_num_layers = None
        batch_size = 2

        args.mtp_detach_heads = False
        attached_flops = _flops(args, cfg, batch_size)
        args.mtp_detach_heads = True
        detached_flops = _flops(args, cfg, batch_size)

        assert attached_flops == detached_flops

    @pytest.mark.parametrize(
        "make_args", (_make_gpt_args, _make_hybrid_args), ids=("standard", "hybrid")
    )
    def test_missing_detach_flag_keeps_legacy_three_pass_count(self, make_args):
        args, cfg = make_args()
        args.mtp_num_layers = 3
        batch_size = 2

        del args.mtp_detach_heads
        legacy_flops = _flops(args, cfg, batch_size)
        args.mtp_detach_heads = False
        explicit_attached_flops = _flops(args, cfg, batch_size)

        assert legacy_flops == explicit_attached_flops


class TestKimiDeltaAttentionFlops:
    """KDA layers must contribute their projection and kernel work."""

    @pytest.mark.parametrize(
        ("f_lora_rank", "gate_lora_rank"),
        [(None, None), (16, None), (16, 24), (None, 24)],
        ids=["legacy-fused", "kimi-k3", "both-low-rank", "low-rank-gate-only"],
    )
    def test_projection_formula(self, f_lora_rank, gate_lora_rank):
        args, cfg = _make_kda_hybrid_args()
        args.kda_f_lora_rank = f_lora_rank
        args.kda_gate_lora_rank = gate_lora_rank
        batch_size = 2
        total_tokens = batch_size * args.seq_length
        qk_dim = args.linear_key_head_dim * args.linear_num_key_heads
        v_dim = args.linear_value_head_dim * args.linear_num_value_heads
        f_projection_flops = args.hidden_size * qk_dim
        if f_lora_rank is not None:
            f_projection_flops = args.hidden_size * f_lora_rank + f_lora_rank * qk_dim
        gate_projection_flops = args.hidden_size * v_dim
        if gate_lora_rank is not None:
            gate_projection_flops = args.hidden_size * gate_lora_rank + gate_lora_rank * v_dim
        projection_flops = (
            args.hidden_size * (2 * qk_dim + v_dim + args.linear_num_key_heads)
            + f_projection_flops
            + gate_projection_flops
            + args.hidden_size * v_dim
        )
        kda_forward = (
            2
            * total_tokens
            * (projection_flops + args.linear_conv_kernel_dim * (2 * qk_dim + v_dim))
        )
        kda_forward += (
            8
            * total_tokens
            * args.linear_num_key_heads
            * args.linear_key_head_dim
            * args.linear_value_head_dim
        )
        logits_forward = 2 * total_tokens * args.hidden_size * cfg.tokenizer.padded_vocab_size

        assert _flops(args, cfg, batch_size) == 3 * (kda_forward + logits_forward)


class TestMLAHeadwiseOutputGateFlops:
    """Head-wise gated MLA must account for gate projection and ragged attention work."""

    def test_uses_ragged_attention_work(self):
        args, cfg = _make_mla_hybrid_args()
        batch_size = 2
        bshd_sum = batch_size * args.seq_length**2
        flops_full = _flops(args, cfg, batch_size, seqlen_squared_sum_in_batch=bshd_sum)
        flops_half = _flops(args, cfg, batch_size, seqlen_squared_sum_in_batch=bshd_sum // 2)
        expected_delta = (
            3
            * (bshd_sum // 2)
            * args.num_attention_heads
            * (args.qk_head_dim + args.qk_pos_emb_head_dim + args.v_head_dim)
        )
        assert flops_full - flops_half == expected_delta

    def test_headwise_gate_projection_work(self):
        args, cfg = _make_mla_hybrid_args()
        batch_size = 2
        total_tokens = batch_size * args.seq_length

        args.attention_output_gate = False
        ungated_flops = _flops(args, cfg, batch_size)
        args.attention_output_gate = True
        gated_flops = _flops(args, cfg, batch_size)

        expected_delta = 3 * 2 * total_tokens * args.hidden_size * args.num_attention_heads
        assert gated_flops - ungated_flops == expected_delta


class TestHybridAttentionOutputGateFlops:
    """Regular attention output gating must use the regular attention projection width."""

    @pytest.mark.parametrize(
        ("gate_granularity", "gate_projection_size"), (("elementwise", 512), ("headwise", 8))
    )
    def test_projection_work(self, gate_granularity, gate_projection_size):
        args, cfg = _make_hybrid_args()
        args.hybrid_layer_pattern = "*"
        # The model-wide MLA flag is also enabled in mixed '*' / '+' models, but '*' remains
        # regular attention. Use a different MLA value-head width to make that distinction visible.
        args.multi_latent_attention = True
        args.v_head_dim = 32
        batch_size = 2
        total_tokens = batch_size * args.seq_length

        args.attention_output_gate = False
        ungated_flops = _flops(args, cfg, batch_size)
        args.attention_output_gate = True
        args.gated_attention_proj_granularity = gate_granularity
        gated_flops = _flops(args, cfg, batch_size)

        expected_delta = 3 * 2 * total_tokens * args.hidden_size * gate_projection_size
        assert gated_flops - ungated_flops == expected_delta


class TestGatedDeltaProductFlops:
    """GDP FLOPs must use the Householder count from the model configuration."""

    def test_householder_count_changes_flops(self):
        args, chunks = _make_hybrid_model(GatedDeltaProductMixer)
        batch_size = 4

        flops_m3 = num_floating_point_operations(
            args, batch_size, hybrid_models=chunks, sequence_length=args.seq_length
        )
        args.gdp_num_householder = 4
        flops_m4 = num_floating_point_operations(
            args, batch_size, hybrid_models=chunks, sequence_length=args.seq_length
        )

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


class TestAttentionResidualFlops:
    """AttnRes FLOPs must follow the runtime depth-source schedule."""

    @staticmethod
    def _enabled_delta(args, cfg, batch_size=2, block_layers=2, **flops_kwargs):
        # ``cfg`` only supplies ``tokenizer.padded_vocab_size`` to the FLOPs
        # formula and is never mutated here, so both calls share it; only the
        # ``args`` copies differ in the AttnRes flags.
        disabled_args = SimpleNamespace(**vars(args))
        disabled_args.enable_attention_residuals = False
        disabled_args.attn_res_block_layers = None
        disabled_flops = _flops(disabled_args, cfg, batch_size, **flops_kwargs)
        enabled_args = SimpleNamespace(**vars(args))
        enabled_args.enable_attention_residuals = True
        enabled_args.attn_res_block_layers = block_layers
        enabled_flops = _flops(enabled_args, cfg, batch_size, **flops_kwargs)
        return enabled_flops - disabled_flops

    @staticmethod
    def _source_visits(num_layers, block_layers, *, hybrid, mtp_depths=0, mtp_entries=2):
        """Simulate the residual-state transitions independently of the closed formula."""
        sources = ["embedding"]
        partial = []
        visits = 0
        for start in range(0, num_layers, block_layers):
            if partial:
                sources.append(tuple(partial))
            partial = []
            for layer in range(start, min(start + block_layers, num_layers)):
                visits += len(sources) + bool(partial)
                partial.append((layer, "attention"))
                if not hybrid:
                    visits += len(sources) + bool(partial)
                    partial.append((layer, "mlp"))
        trunk_history = (*sources, tuple(partial))
        visits += len(trunk_history)
        for depth in range(mtp_depths):
            # A fresh projection/partial per depth; never append it to trunk_history.
            depth_sources = (*trunk_history, (depth, "partial"))
            for _ in range(mtp_entries):
                visits += len(depth_sources)
            visits += len(depth_sources)  # The per-depth output aggregation.
        return visits

    @staticmethod
    def _hybrid_args(main_pattern, mtp_pattern=None, mtp_depths=0):
        args, cfg = _make_mla_hybrid_args()
        args.num_layers = len(main_pattern.replace("|", ""))
        args.hybrid_layer_pattern = main_pattern + (f"/{mtp_pattern}" * mtp_depths)
        args.mtp_num_layers = mtp_depths or None
        args.linear_key_head_dim = args.linear_value_head_dim = 32
        args.linear_num_key_heads = args.linear_num_value_heads = 8
        args.linear_conv_kernel_dim = 4
        args.num_experts = 4
        args.moe_router_topk = 2
        args.moe_ffn_hidden_size = 256
        return args, cfg

    def test_standard_transformer_counts_both_sublayers_and_final_head(self):
        args, cfg = _make_gpt_args(num_layers=4)
        total_tokens = 2 * args.seq_length

        # Source arities for block size 2:
        # attention = [1, 2, 2, 3], MLP = [2, 2, 3, 3], final = [3].
        total_source_arity = 21
        expected_delta = 3 * 4 * total_tokens * args.hidden_size * total_source_arity

        assert self._enabled_delta(args, cfg) == expected_delta

    def test_hybrid_counts_pattern_entries_and_final_head(self):
        args, cfg = _make_hybrid_args(num_layers=4)
        total_tokens = 2 * args.seq_length

        # A hybrid pattern entry is one sublayer. For block size 2, "*M*M"
        # therefore has per-entry arities [1, 2, 2, 3] and final arity 3.
        total_source_arity = 11
        expected_delta = 3 * 4 * total_tokens * args.hidden_size * total_source_arity

        assert self._enabled_delta(args, cfg) == expected_delta

    def test_standard_mtp_counts_three_aggregations_per_depth(self):
        args, cfg = _make_gpt_args(num_layers=4)
        args.mtp_num_layers = 2
        total_tokens = 2 * args.seq_length

        # The trunk contributes 21 source-visits. Its final history has arity
        # three; each MTP depth adds a fresh partial to three aggregations.
        total_source_arity = 21 + 2 * 3 * 4
        expected_delta = 3 * 4 * total_tokens * args.hidden_size * total_source_arity

        assert self._enabled_delta(args, cfg) == expected_delta

    @pytest.mark.parametrize("hybrid", [False, True], ids=["gpt", "hybrid"])
    @pytest.mark.parametrize("mtp_depths", [0, 1, 2])
    @pytest.mark.parametrize(
        ("num_layers", "block_layers"),
        [(1, 1), (1, 8), (3, 1), (4, 2), (5, 2), (5, 3), (7, 4), (32, 24)],
    )
    def test_matches_residual_state_transitions(self, hybrid, mtp_depths, num_layers, block_layers):
        if hybrid:
            args, cfg = self._hybrid_args("K" * num_layers, "+E", mtp_depths)
        else:
            args, cfg = _make_gpt_args(num_layers=num_layers)
            args.mtp_num_layers = mtp_depths or None
        visits = self._source_visits(num_layers, block_layers, hybrid=hybrid, mtp_depths=mtp_depths)
        expected = 3 * 4 * (2 * args.seq_length) * args.hidden_size * visits
        assert self._enabled_delta(args, cfg, block_layers=block_layers) == expected

    @pytest.mark.parametrize("mtp_pattern", ["+", "+E", "KE", "+EKE+E"])
    @pytest.mark.parametrize("mtp_depths", [1, 2])
    @pytest.mark.parametrize("block_layers", [1, 3, 24])
    def test_hybrid_mtp_entries_share_trunk_history(self, mtp_pattern, mtp_depths, block_layers):
        # Uneven pipeline segmentation must not add a source or reset depth history.
        args, cfg = self._hybrid_args("K-|KE+E", mtp_pattern, mtp_depths)
        visits = self._source_visits(
            6, block_layers, hybrid=True, mtp_depths=mtp_depths, mtp_entries=len(mtp_pattern)
        )
        expected = 3 * 4 * (2 * args.seq_length) * args.hidden_size * visits
        assert self._enabled_delta(args, cfg, block_layers=block_layers) == expected

    @pytest.mark.parametrize("block_layers", [1, 2, 5])
    @pytest.mark.parametrize("mtp_depths", [0, 1, 2])
    def test_equivalent_gpt_and_hybrid_block_units(self, block_layers, mtp_depths):
        gpt, gpt_cfg = _make_gpt_args(num_layers=4)
        gpt.mtp_num_layers = mtp_depths or None
        hybrid, hybrid_cfg = _make_hybrid_args(num_layers=8)
        hybrid.hybrid_layer_pattern = "*-|*-*-*-" + "/*-" * mtp_depths
        hybrid.mtp_num_layers = mtp_depths or None
        assert self._enabled_delta(gpt, gpt_cfg, block_layers=block_layers) == self._enabled_delta(
            hybrid, hybrid_cfg, block_layers=2 * block_layers
        )

    @pytest.mark.parametrize("hybrid", [False, True], ids=["gpt", "hybrid"])
    @pytest.mark.parametrize(("tokens", "sum_sq"), [(0, 0), (150, 12500), (150, 22500)])
    def test_packed_tokens_scale_linearly(self, hybrid, tokens, sum_sq):
        args, cfg = self._hybrid_args("K-+E", "+E", 2) if hybrid else _make_gpt_args(num_layers=4)
        args.mtp_num_layers = 2
        visits = self._source_visits(4, 2, hybrid=hybrid, mtp_depths=2)
        assert (
            self._enabled_delta(
                args, cfg, total_real_tokens_in_batch=tokens, seqlen_squared_sum_in_batch=sum_sq
            )
            == 3 * 4 * tokens * args.hidden_size * visits
        )

    @pytest.mark.parametrize("hybrid", [False, True], ids=["gpt", "hybrid"])
    @pytest.mark.parametrize("block_layers", [None, 0, -1, 1.5, True, "2"])
    def test_invalid_block_size(self, hybrid, block_layers):
        args, cfg = self._hybrid_args("K-+E", "+E", 2) if hybrid else _make_gpt_args()
        with pytest.raises(ValueError, match="positive integer"):
            self._enabled_delta(args, cfg, block_layers=block_layers)

    @pytest.mark.parametrize("hybrid", [False, True], ids=["gpt", "hybrid"])
    def test_missing_optional_flags_preserves_disabled_flops(self, hybrid):
        args, cfg = self._hybrid_args("K-+E", "+E", 2) if hybrid else _make_gpt_args()
        expected = _flops(args, cfg, 2)
        del args.enable_attention_residuals
        del args.attn_res_block_layers
        assert _flops(args, cfg, 2) == expected

    @pytest.mark.parametrize("backend", ["eager", "compile", "fla"])
    def test_nominal_flops_are_backend_independent(self, backend):
        args, cfg = _make_gpt_args(num_layers=4)
        args.attn_res_impl = backend
        expected_delta = 3 * 4 * (2 * args.seq_length) * args.hidden_size * 21
        assert self._enabled_delta(args, cfg) == expected_delta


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
        args, chunks = _make_hybrid_model()
        batch_size = 4
        full_tokens = batch_size * args.seq_length
        full_sum_sq = batch_size * args.seq_length * args.seq_length

        flops_full = num_floating_point_operations(
            args,
            batch_size,
            hybrid_models=chunks,
            sequence_length=args.seq_length,
            total_real_tokens_in_batch=full_tokens,
            seqlen_squared_sum_in_batch=full_sum_sq,
        )
        flops_half = num_floating_point_operations(
            args,
            batch_size,
            hybrid_models=chunks,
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

    def test_scheduler_totals_are_not_added_again_by_forward(self):
        cu = torch.tensor([0, 65536], dtype=torch.int32)
        totals = (8 * 65536, 8 * 65536**2)
        training_module.set_seqlen_stats_in_iteration(*totals)
        for _ in range(8):
            update_seqlen_stats_from_cu_seqlens(cu)
        assert consume_seqlen_stats_in_iteration() == totals

        # The next iteration can still use ordinary microbatch accumulation.
        update_seqlen_stats_from_cu_seqlens(cu)
        assert consume_seqlen_stats_in_iteration() == (65536, 65536**2)

    def test_update_from_padding_mask_counts_real_tokens_only(self):
        # Two right-padded SBHD-validation samples of length 8 with 5 and 3
        # real tokens: the padded tail must not be counted as useful work.
        padding_mask = torch.tensor(
            [[False] * 5 + [True] * 3, [False] * 3 + [True] * 5], dtype=torch.bool
        )
        update_seqlen_stats_from_padding_mask(padding_mask)
        total_real_tokens, seqlen_squared_sum = consume_seqlen_stats_in_iteration()
        assert total_real_tokens == 5 + 3
        assert seqlen_squared_sum == 5**2 + 3**2

    def test_update_from_padding_mask_matches_cu_seqlens(self):
        padding_mask = torch.zeros((3, 16), dtype=torch.bool)
        padding_mask[0, 10:] = True
        padding_mask[1, 16:] = True  # full-length sample, no padding
        padding_mask[2, 1:] = True
        update_seqlen_stats_from_padding_mask(padding_mask)
        from_mask = consume_seqlen_stats_in_iteration()
        update_seqlen_stats_from_cu_seqlens(torch.tensor([0, 10, 26, 27], dtype=torch.int32))
        assert consume_seqlen_stats_in_iteration() == from_mask

    def test_update_from_padding_mask_none_is_noop(self):
        update_seqlen_stats_from_padding_mask(None)
        assert consume_seqlen_stats_in_iteration() == (None, None)

    def test_reset_discards_pending_updates(self):
        # Statistics of a superseded train_step attempt or of evaluation forwards must not
        # reach the next training consumer.
        update_seqlen_stats_from_cu_seqlens(torch.tensor([0, 5, 8], dtype=torch.int32))
        reset_seqlen_stats_in_iteration()
        assert consume_seqlen_stats_in_iteration() == (None, None)

    def test_reset_then_update_counts_only_the_new_attempt(self):
        # Evaluation (or a retried attempt) with real lengths [5, 3], then one training
        # micro-batch with the same lengths: the consumer sees (8, 34), not (16, 68).
        padding_mask = torch.tensor(
            [[False] * 5 + [True] * 3, [False] * 3 + [True] * 5], dtype=torch.bool
        )
        update_seqlen_stats_from_padding_mask(padding_mask)
        reset_seqlen_stats_in_iteration()
        update_seqlen_stats_from_padding_mask(padding_mask)
        assert consume_seqlen_stats_in_iteration() == (8, 34)

    def test_two_microbatches_of_one_attempt_still_add_up(self):
        cu = torch.tensor([0, 5, 8], dtype=torch.int32)
        update_seqlen_stats_from_cu_seqlens(cu)
        update_seqlen_stats_from_cu_seqlens(cu)
        assert consume_seqlen_stats_in_iteration() == (16, 68)

    def test_reset_clears_a_global_seed(self):
        set_seqlen_stats_in_iteration(100, 10000)
        reset_seqlen_stats_in_iteration()
        assert consume_seqlen_stats_in_iteration() == (None, None)
        assert training_module._seqlen_stats_are_global is False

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


class TestVisionFlopsAccumulator:
    """Actual per-microbatch vision grids feed the global FLOPs estimate."""

    def setup_method(self):
        _reset_vision_flops_accumulator()

    def teardown_method(self):
        _reset_vision_flops_accumulator()

    def test_variable_grids_accumulate_exact_stats(self):
        update_vision_model_flops_stats(
            torch.tensor([[2, 4, 4], [1, 2, 4]], dtype=torch.int64), spatial_merge_size=2
        )
        update_vision_model_flops_stats(
            torch.tensor([[1, 6, 2]], dtype=torch.int64), spatial_merge_size=2
        )

        total_patches, attention_sum_sq, merged_tokens = consume_vision_model_flops_stats(True)
        assert total_patches == 40 + 12
        assert attention_sum_sq == 576 + 12**2
        assert merged_tokens == 10 + 3

    def test_no_vision_inputs_returns_none(self):
        assert consume_vision_model_flops_stats(True) == (None, None, None)

    def test_disabled_returns_none_without_touching_state(self):
        """count_vision_model_flops=False must short-circuit before touching
        the accumulator, even if an update happened to land earlier (e.g. a
        stale value from before the feature was toggled off)."""
        update_vision_model_flops_stats(
            torch.tensor([[1, 4, 4]], dtype=torch.int64), spatial_merge_size=2
        )
        assert consume_vision_model_flops_stats(False) == (None, None, None)
        # The (still-active) accumulator is untouched -- draining it with the
        # feature enabled recovers the same update.
        assert consume_vision_model_flops_stats(True) == (16.0, 256.0, 4.0)

    def test_explicit_text_only_microbatch_returns_zeros(self):
        update_vision_model_flops_stats(None, spatial_merge_size=2)
        assert consume_vision_model_flops_stats(True) == (0.0, 0.0, 0.0)

    def test_consume_resets_accumulator(self):
        update_vision_model_flops_stats(
            torch.tensor([[1, 4, 4]], dtype=torch.int64), spatial_merge_size=2
        )
        consume_vision_model_flops_stats(True)
        assert consume_vision_model_flops_stats(True) == (None, None, None)

    def test_multi_image_microbatch_sums_every_grid_row(self):
        # One microbatch carrying three images of different resolutions.
        update_vision_model_flops_stats(
            torch.tensor([[1, 4, 4], [1, 2, 6], [3, 2, 2]], dtype=torch.int64), spatial_merge_size=2
        )
        total_patches, attention_sum_sq, merged_tokens = consume_vision_model_flops_stats(True)
        assert total_patches == 16 + 12 + 3 * 4
        assert attention_sum_sq == 16**2 + 12**2 + 3 * 4**2
        assert merged_tokens == (2 * 2) + (1 * 3) + 3 * (1 * 1)

    def test_text_only_and_image_microbatches_mix(self):
        update_vision_model_flops_stats(None, spatial_merge_size=2)
        update_vision_model_flops_stats(
            torch.tensor([[1, 4, 4]], dtype=torch.int64), spatial_merge_size=2
        )
        update_vision_model_flops_stats(
            torch.empty((0, 3), dtype=torch.int64), spatial_merge_size=2
        )
        assert consume_vision_model_flops_stats(True) == (16.0, 256.0, 4.0)

    @pytest.mark.parametrize(
        "grid,merge,error",
        [
            (torch.tensor([1, 4, 4]), 2, "shape"),
            (torch.tensor([[1, 4, 4]]), 0, "positive"),
            (torch.tensor([[1, 4, 4]]), None, "positive"),
        ],
    )
    def test_malformed_grid_shape_fails_eagerly(self, grid, merge, error):
        with pytest.raises(ValueError, match=error):
            update_vision_model_flops_stats(grid, spatial_merge_size=merge)

    @pytest.mark.parametrize(
        "grid",
        [
            pytest.param(torch.tensor([[1, 3, 4]]), id="height-not-divisible"),
            pytest.param(torch.tensor([[1, 4, 5]]), id="width-not-divisible"),
            pytest.param(torch.tensor([[0, 4, 4]]), id="zero-temporal"),
            pytest.param(torch.tensor([[1, -4, 4]]), id="negative-height"),
        ],
    )
    def test_invalid_grid_values_raise_at_consume(self, grid):
        # Value validation is device-side and deferred to ``consume_*`` so that
        # production CUDA grids get the same checking as CPU ones without
        # paying a per-microbatch device-to-host sync.
        update_vision_model_flops_stats(grid, spatial_merge_size=2)
        with pytest.raises(ValueError, match="non-positive extent"):
            consume_vision_model_flops_stats(True)
        # ...and the error does not leak into the next iteration.
        assert consume_vision_model_flops_stats(True) == (None, None, None)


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

    def test_distributed_rank_is_global(self):
        """Multi-node runs must not reuse node-local ranks in the world group."""
        import os

        from tests.unit_tests.test_utilities import Utils

        assert Utils.rank == int(os.environ.get('RANK', os.environ.get('LOCAL_RANK', '0')))

    @pytest.mark.parametrize(
        "global_rank,local_rank,world_size,expected_rank",
        [(6, 2, 8, 6), (6, 2, 4, -1), (6, None, 8, 6), (None, 2, 8, 2)],
    )
    def test_resize_uses_global_rank(
        self, monkeypatch, global_rank, local_rank, world_size, expected_rank
    ):
        """Resizing a test world must select global, not per-node, participants."""
        from tests.unit_tests.test_utilities import Utils

        monkeypatch.setattr(Utils, 'rank', Utils.rank)
        monkeypatch.setattr(Utils, 'world_size', Utils.world_size)
        monkeypatch.setattr(torch.distributed, 'is_initialized', lambda: False)
        for name, value in [('RANK', global_rank), ('LOCAL_RANK', local_rank)]:
            if value is None:
                monkeypatch.delenv(name, raising=False)
            else:
                monkeypatch.setenv(name, str(value))
        Utils.set_world_size(world_size=world_size)
        assert Utils.rank == expected_rank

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
        # NOTE(nightly-sync 2026-12-29): dev's forward_step (dev #6058) passes the model's
        # config to prepare_packed_seq_params, so the stub models carry the real transformer
        # config instead of a Mock attribute.
        model = Mock(
            vp_stage=None, pg_collection=pg, training=True, cp_required_layouts=(), config=config
        )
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
                vp_stage=vp_stage,
                pg_collection=pg,
                training=True,
                cp_required_layouts=(),
                config=config,
            )
            iterator = iter([sample.copy()]) if pg.tp.rank() == 0 else None
            pretrain_hybrid.forward_step(iterator, stage_model)
        assert consume_seqlen_stats_in_iteration() == (7 * pg.dp.size(), 25 * pg.dp.size())

        # Evaluation passes must not record stats into the training accumulator.
        eval_model = Mock(
            vp_stage=0, pg_collection=pg, training=False, cp_required_layouts=(), config=config
        )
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


class TestVisionFlopsAccumulatorDistributed:
    """Vision FLOPs collective entry is gated on config, not on the local flag.

    Regression coverage for the desync fix: entering the all-reduce in
    ``consume_vision_model_flops_stats`` must depend ONLY on
    ``count_vision_model_flops`` (identical on every rank), never on whether
    THIS rank happened to call ``update_vision_model_flops_stats`` locally
    this iteration (e.g. its data iterator ran dry). A regression here would
    hang in production with >=2 ranks; run with ``torchrun --nproc_per_node=2``.
    """

    def setup_method(self):
        _reset_vision_flops_accumulator()

    def teardown_method(self):
        from tests.unit_tests.test_utilities import Utils

        _reset_vision_flops_accumulator()
        Utils.destroy_model_parallel()

    def test_enters_collective_even_when_this_rank_never_updated(self):
        from tests.unit_tests.test_utilities import Utils

        if Utils.world_size < 2:
            pytest.skip("requires >= 2 ranks")
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )

        # Only rank 0 reports a grid this iteration; every other rank's data
        # iterator is simulated as exhausted (never calls update_*). Before
        # the fix, only rank 0 would enter the all_reduce here -> hang.
        if Utils.rank == 0:
            update_vision_model_flops_stats(
                torch.tensor([[1, 4, 4]], dtype=torch.int64, device='cuda'), spatial_merge_size=2
            )

        total_patches, attention_sum_sq, merged_tokens = consume_vision_model_flops_stats(True)
        # Pure DP (TP=CP=PP=1): no dedup, sums across ranks. Only rank 0
        # contributed, so the global sum equals rank 0's single update.
        assert total_patches == 16
        assert attention_sum_sq == 256
        assert merged_tokens == 4

    def test_no_updates_anywhere_still_returns_none(self):
        from tests.unit_tests.test_utilities import Utils

        if Utils.world_size < 2:
            pytest.skip("requires >= 2 ranks")
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )

        # No rank calls update_* this iteration -- must still enter the
        # (cheap) collective without hanging, and report that nothing was
        # collected so the caller omits the vision terms entirely.
        assert consume_vision_model_flops_stats(True) == (None, None, None)

    def test_differing_activity_across_ranks_still_deduplicates(self):
        """Activity differs across ranks AND model parallelism is on.

        Rank 0 of each TP group reports a grid while the others never call
        ``update_*``. Consumption must complete (no hang) and the ``TP*CP*PP``
        dedup must still be applied to whatever was reported.
        """
        from megatron.core import mpu
        from tests.unit_tests.test_utilities import Utils

        if Utils.world_size < 2:
            pytest.skip("requires >= 2 ranks")
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=Utils.world_size, pipeline_model_parallel_size=1
        )

        # Only the first rank in the TP group has runtime data. The world sum
        # is therefore ONE grid, but consume divides by tp_size -- so the
        # reported value is deliberately 1/tp of a grid. This pins the
        # contract that dedup is unconditional, and documents why every rank
        # in a model-parallel group is expected to report the same grids.
        tp_size = mpu.get_tensor_model_parallel_world_size()
        if mpu.get_tensor_model_parallel_rank() == 0:
            update_vision_model_flops_stats(
                torch.tensor([[1, 4, 4]], dtype=torch.int64, device='cuda'), spatial_merge_size=2
            )

        total_patches, attention_sum_sq, merged_tokens = consume_vision_model_flops_stats(True)
        assert total_patches == pytest.approx(16 / tp_size)
        assert attention_sum_sq == pytest.approx(256 / tp_size)
        assert merged_tokens == pytest.approx(4 / tp_size)

    def test_invalid_grid_on_one_rank_raises_on_all_ranks(self):
        """A bad grid anywhere must surface everywhere, not just on its rank.

        The malformed-row counter rides in the all-reduced tensor, so every
        rank raises. A rank-local raise would leave the peers waiting in the
        next collective.
        """
        from tests.unit_tests.test_utilities import Utils

        if Utils.world_size < 2:
            pytest.skip("requires >= 2 ranks")
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )

        if Utils.rank == 0:
            update_vision_model_flops_stats(
                torch.tensor([[1, 3, 4]], dtype=torch.int64, device='cuda'), spatial_merge_size=2
            )
        else:
            update_vision_model_flops_stats(
                torch.tensor([[1, 4, 4]], dtype=torch.int64, device='cuda'), spatial_merge_size=2
            )

        with pytest.raises(ValueError, match="non-positive extent"):
            consume_vision_model_flops_stats(True)


# 8-GPU topology matrix. Each tuple is ``(tp, cp, pp)`` with ``dp = 8 / (tp*cp*pp)``.
# The matrix covers every model-parallel dim in isolation and the pairwise /
# three-way combinations that fit in 8 GPUs. This pins the contract that:
#   - ``cu_seqlens`` is broadcast-replicated across the TP/CP/PP dims (every
#     rank within one DP group accumulates the same value), and
#   - ``consume_*`` recovers the global DP-summed value by all-reducing across
#     the world and dividing by ``TP * CP * PP``.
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
    """End-to-end correctness across model- and data-parallel topologies.

    Production invariant: within one DP group all ranks (TP * CP * PP of them)
    see the SAME ``cu_seqlens`` because it is broadcast across the
    model-parallel dimensions; across DP groups the data differs. The test
    simulates that by making every rank's contribution depend ONLY on its DP
    rank, and asserts the global sum matches the closed-form expectation.
    Catches regressions where the reduction group picks up a replicated dim --
    folding CP in, for instance, doubles every ``cp2`` row.
    """

    def setup_method(self):
        _reset_seqlen_accumulator()

    def teardown_method(self):
        from tests.unit_tests.test_utilities import Utils

        _reset_seqlen_accumulator()
        Utils.destroy_model_parallel()

    @pytest.mark.launch_on_gb200
    @pytest.mark.parametrize("vpp,cp", [(2, 1), (None, 2), (2, 2)], ids=["vpp", "cp", "vpp-cp"])
    def test_hybrid_packed_flops_stats(self, vpp, cp, run_config, monkeypatch):
        from unittest.mock import Mock

        import pretrain_hybrid
        from megatron.core.datasets.data_schedule import wrap_data_iterator
        from megatron.core.process_groups_config import ProcessGroupCollection
        from megatron.training.datasets.sft_dataset import SFTDatasetConfig
        from tests.unit_tests.test_utilities import Utils

        if Utils.world_size != 4:
            pytest.skip("requires four ranks")
        pp = 2 if vpp else 1
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=2 if cp == 1 else 1,
            pipeline_model_parallel_size=pp,
            virtual_pipeline_model_parallel_size=vpp,
            context_parallel_size=cp,
        )
        pg = ProcessGroupCollection.use_mpu_process_groups()
        run_config.train.micro_batch_size = 1
        config = run_config.model.transformer
        config.tensor_model_parallel_size = pg.tp.size()
        config.pipeline_model_parallel_size = pp
        config.microbatch_group_size_per_vp_stage = pp
        config.virtual_pipeline_model_parallel_size = vpp
        config.context_parallel_size = cp
        config.max_seqlen_per_dp_cp_rank = 8
        run_config.data.dataset = SFTDatasetConfig(
            sequence_length=12,
            random_seed=1,
            reset_position_ids=False,
            reset_attention_mask=False,
            eod_mask_loss=False,
            create_attention_mask=False,
        )
        monkeypatch.setattr(pretrain_hybrid, "get_timers", Mock())

        tokens = torch.arange(12, device="cuda").unsqueeze(0)
        cu = torch.tensor([[0, 4, 12]], dtype=torch.int32, device="cuda")
        sample = dict(
            tokens=tokens,
            labels=tokens,
            position_ids=tokens,
            loss_mask=torch.ones_like(tokens).float(),
            cu_seqlens=cu,
            cu_seqlens_padded=cu,
            max_seqlen=cu.diff().max().reshape(1),
        )
        stages = range(vpp) if vpp else (None,)
        # Each DP replica contributes one copy of the two documents.
        expected = ((4 + 8) * pg.dp.size(), (4**2 + 8**2) * pg.dp.size())
        for scheduler in (None, "dp_balanced"):
            config.sequence_packing_scheduler = scheduler
            iterators = [iter([sample.copy()]) if pg.tp.rank() == 0 else None for _ in stages]
            count = 1
            if scheduler is not None:
                packed, count, real_tokens, squared_lengths = wrap_data_iterator(
                    iterators if vpp else iterators[0], config, count, pg
                )
                training_module.set_seqlen_stats_in_iteration(real_tokens, squared_lengths)
                iterators = packed if vpp else [packed]
            else:
                # Validation uses the same forward step before training resumes.
                # NOTE(nightly-sync 2026-12-29): dev's forward_step passes the model's config
                # to prepare_packed_seq_params, so the stub models carry the real transformer
                # config instead of a Mock attribute.
                model = Mock(
                    vp_stage=stages[0],
                    pg_collection=pg,
                    training=False,
                    cp_required_layouts=(),
                    config=config,
                )
                pretrain_hybrid.forward_step(iter([sample.copy()]), model)
            for stage, iterator in zip(stages, iterators):
                model = Mock(
                    vp_stage=stage,
                    pg_collection=pg,
                    training=True,
                    cp_required_layouts=(),
                    config=config,
                )
                for _ in range(count):
                    pretrain_hybrid.forward_step(iterator, model)

            assert consume_seqlen_stats_in_iteration() == expected, scheduler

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


class TestVisionFlopsAccumulatorTopology:
    """``TP*CP*PP`` dedup for the vision accumulator across the 8-GPU matrix.

    Same production invariant as :class:`TestAccumulatorTopology`: every rank
    within a DP group sees the SAME ``image_grid_thw`` (it is broadcast across
    the model-parallel dims, and the vision encoder is additionally replicated
    across CP by design), while DP groups see different samples.

    Skipped unless launched with ``torchrun --nproc_per_node 8``.
    """

    def setup_method(self):
        _reset_vision_flops_accumulator()

    def teardown_method(self):
        from tests.unit_tests.test_utilities import Utils

        _reset_vision_flops_accumulator()
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize("tp,cp,pp", _TOPOLOGY_8GPU_PARAMS)
    def test_dedup_across_topology(self, tp, cp, pp):
        from megatron.core import mpu
        from tests.unit_tests.test_utilities import Utils

        if Utils.world_size != 8:
            pytest.skip(f"requires exactly 8 ranks; got {Utils.world_size}")

        Utils.initialize_model_parallel(
            tensor_model_parallel_size=tp, pipeline_model_parallel_size=pp, context_parallel_size=cp
        )

        dp_size = Utils.world_size // (tp * cp * pp)
        assert dp_size == mpu.get_data_parallel_world_size()
        dp_rank = mpu.get_data_parallel_rank()

        # Per-DP-group grid: a 2-image microbatch whose extents grow with the
        # DP rank so every DP group contributes a different amount to all
        # three statistics.
        scale = dp_rank + 1
        grid = torch.tensor(
            [[1, 2 * scale, 2 * scale], [2, 2, 4 * scale]], dtype=torch.int64, device='cuda'
        )
        update_vision_model_flops_stats(grid, spatial_merge_size=2)

        expected_patches = sum((2 * (r + 1)) ** 2 + 2 * (2 * 4 * (r + 1)) for r in range(dp_size))
        expected_sum_sq = sum(
            ((2 * (r + 1)) ** 2) ** 2 + 2 * (2 * 4 * (r + 1)) ** 2 for r in range(dp_size)
        )
        expected_merged = sum((r + 1) ** 2 + 2 * (1 * 2 * (r + 1)) for r in range(dp_size))

        total_patches, attention_sum_sq, merged_tokens = consume_vision_model_flops_stats(True)
        context = f"topology tp={tp} cp={cp} pp={pp} dp={dp_size}"
        assert total_patches == pytest.approx(expected_patches), context
        assert attention_sum_sq == pytest.approx(expected_sum_sq), context
        assert merged_tokens == pytest.approx(expected_merged), context


def _make_dsv4_args():
    """Minimal args for a DSv4-hybrid MLA model with sparse attention.

    4 layers with compress_ratios [0, 4, 128, 128] (1 r0, 1 r4, 2 r128).
    No MoE / MTP to keep the golden reference simple.
    """
    args, cfg = _make_gpt_args(
        num_layers=4,
        hidden_size=512,
        num_attention_heads=8,
        seq_length=256,
        ffn_hidden_size=2048,
        padded_vocab_size=1024,
    )
    args.multi_latent_attention = True
    args.group_query_attention = False
    args.q_lora_rank = 128
    args.qk_head_dim = 64
    args.qk_pos_emb_head_dim = 32
    args.kv_lora_rank = 64
    args.v_head_dim = 64
    args.o_lora_rank = 64
    args.o_groups = 2
    args.experimental_attention_variant = "dsv4_hybrid"
    args.csa_window_size = 64
    args.csa_compress_ratios = [0, 4, 128, 128]
    args.dsa_indexer_n_heads = 4
    args.dsa_indexer_head_dim = 32
    args.dsa_indexer_topk = 16
    return args, cfg


def _dsv4_golden_flops(args, cfg, total_tokens, seqlen_squared_sum):
    """Independent golden calculator for DSv4-hybrid FLOPs.

    Reimplements the formula from ``num_floating_point_operations`` so that the
    test does not just call the same code twice. Assumes no MoE / MTP.
    """
    fwd_bwd = 3
    fma = 2
    ffn_exp = 3 if args.swiglu else 2

    # ---- MLA projections (token-linear, per layer) ----
    q_term = args.q_lora_rank * (args.hidden_size + args.num_attention_heads * args.v_head_dim + 1)
    kv_term = args.hidden_size * args.v_head_dim + args.v_head_dim
    o_term = (
        args.num_attention_heads * args.v_head_dim * args.o_lora_rank
        + args.o_groups * args.o_lora_rank * args.hidden_size
    )
    mla_proj_per_layer = fwd_bwd * fma * (q_term + kv_term + o_term)

    # ---- DSv4 sparse attention extra (token-linear + L^2) ----
    ratios = args.csa_compress_ratios
    n_r0 = sum(1 for r in ratios if r == 0)
    n_r4 = sum(1 for r in ratios if r == 4)
    n_r128 = sum(1 for r in ratios if r == 128)
    nh = args.num_attention_heads
    vhd = args.v_head_dim
    w = args.csa_window_size

    # Token-linear sparse attention
    sparse_r0 = n_r0 * nh * w * vhd * 2
    sparse_r128_win = n_r128 * nh * w * vhd * 2
    if n_r4 > 0:
        eff_topk = min(args.dsa_indexer_topk, args.seq_length // 4)
        avg_comp_4 = eff_topk * (1 - eff_topk * 4 / (2 * args.seq_length))
        sparse_r4 = n_r4 * nh * (w + avg_comp_4) * vhd * 2
        idx_tok = (
            n_r4 * args.hidden_size * (2 * args.dsa_indexer_head_dim) * 2
            + n_r4 * args.q_lora_rank * args.dsa_indexer_n_heads * args.dsa_indexer_head_dim
            + n_r4 * args.hidden_size * args.dsa_indexer_n_heads
        )
        idx_core = n_r4 * args.dsa_indexer_n_heads * args.dsa_indexer_head_dim / 4
    else:
        sparse_r4, idx_tok, idx_core = 0, 0, 0

    compressor = n_r4 * args.hidden_size * (2 * vhd) * 2 + n_r128 * args.hidden_size * (1 * vhd) * 2
    dsv4_token = fwd_bwd * fma * (sparse_r0 + sparse_r4 + sparse_r128_win + compressor + idx_tok)
    # L^2 core: r=128 compressed-KV + r=4 indexer scoring
    r128_core = n_r128 * nh * vhd / 128
    dsv4_core = fwd_bwd * fma * (r128_core + idx_core)

    # ---- Aggregation ----
    num_layers = args.num_layers
    self_attn_term = mla_proj_per_layer * num_layers + dsv4_token
    self_attn_core_term = dsv4_core  # standard core is 0 for DSv4

    mlp = fwd_bwd * fma * args.hidden_size * (args.ffn_hidden_size * ffn_exp * num_layers)
    logit = fwd_bwd * fma * args.hidden_size * cfg.tokenizer.padded_vocab_size

    return total_tokens * (mlp + self_attn_term + logit) + seqlen_squared_sum * self_attn_core_term


class TestDSv4Hybrid:
    """DSv4 hybrid sparse-attention FLOPs against an independent golden calculator."""

    def test_bshd(self):
        """BSHD (uniform sequences) must match the golden calculator."""
        args, cfg = _make_dsv4_args()
        batch_size = 2
        total_tokens = batch_size * args.seq_length
        sum_sq = batch_size * args.seq_length**2

        flops = _flops(args, cfg, batch_size)
        expected = _dsv4_golden_flops(args, cfg, total_tokens, sum_sq)
        assert flops == expected

    def test_thd(self):
        """THD (packed variable-length subsequences) must match the golden
        calculator and be strictly less than BSHD due to the L^2 sparse-attention
        components (r=128 compressed-KV, r=4 indexer scoring)."""
        args, cfg = _make_dsv4_args()
        batch_size = 2
        packed_lengths = [64, 64, 128, 256]
        total_tokens = sum(packed_lengths)
        thd_sum_sq = sum(L**2 for L in packed_lengths)

        flops = _flops(
            args,
            cfg,
            batch_size,
            seqlen_squared_sum_in_batch=thd_sum_sq,
            total_real_tokens_in_batch=total_tokens,
        )
        expected = _dsv4_golden_flops(args, cfg, total_tokens, thd_sum_sq)
        assert flops == expected
        # THD must be strictly less than BSHD.
        bshd_flops = _flops(args, cfg, batch_size)
        assert flops < bshd_flops

    @pytest.mark.parametrize(
        ("mtp_use_repeated_layer", "expected_ratio_counts"), [(False, (2, 3, 2)), (True, (1, 5, 1))]
    )
    def test_mtp_repeated_layer_reuses_first_mtp_ratio(
        self, monkeypatch, mtp_use_repeated_layer, expected_ratio_counts
    ):
        """DSv4 FLOPs count the compression ratio the repeated layer executes."""
        args, cfg = _make_dsv4_args()
        args.mtp_num_layers = 3
        args.mtp_use_repeated_layer = mtp_use_repeated_layer
        args.csa_compress_ratios = [0, 4, 128, 4, 4, 128, 0]
        observed_ratio_counts = []
        original_dsv4_flops = training_module._dsv4_hybrid_self_attention_flops

        def capture_ratio_counts(**kwargs):
            observed_ratio_counts.append(
                (kwargs["n_layers_r0"], kwargs["n_layers_r4"], kwargs["n_layers_r128"])
            )
            return original_dsv4_flops(**kwargs)

        monkeypatch.setattr(
            training_module, "_dsv4_hybrid_self_attention_flops", capture_ratio_counts
        )

        _flops(args, cfg, batch_size=2)

        assert observed_ratio_counts == [expected_ratio_counts]


# ``compress_ratio -> hybrid attention symbol``: Window (r0) / CSA (r4) / HCA (r128).
_RATIO_TO_SYMBOL = {0: "W", 4: "C", 128: "H"}


def _make_dsv4_pair(*, ratios, mtp, moe):
    """Build (standard_args, standard_cfg, hybrid_args, hybrid_cfg) for the SAME DSv4 model.

    The standard-model path expresses it as ``len(ratios)`` fused layers
    (MLA attention + FFN per layer, ``experimental_attention_variant`` =
    ``dsv4_hybrid``); the hybrid-model path expresses the identical model as a
    pattern with one attention layer (W/C/H per ratio) and one FFN layer (MoE
    ``E`` or dense ``-``) each. With one MTP depth, the standard path appends a
    fused MTP layer (ratio 0 / Window) and the hybrid path appends ``/W<ffn>``.
    """
    ffn_symbol = "E" if moe else "-"

    def _configure(args):
        args.multi_latent_attention = True
        args.group_query_attention = False
        args.q_lora_rank = 256
        args.qk_head_dim = 64
        args.qk_pos_emb_head_dim = 32
        args.kv_lora_rank = 64
        args.v_head_dim = 64
        args.o_lora_rank = 64
        args.o_groups = 2
        args.experimental_attention_variant = "dsv4_hybrid"
        args.csa_window_size = 64
        args.dsa_indexer_n_heads = 4
        args.dsa_indexer_head_dim = 32
        args.dsa_indexer_topk = 16
        if moe:
            args.num_experts = 256
            args.moe_layer_freq = 1
            args.moe_router_topk = 6
            args.moe_ffn_hidden_size = 2048
            args.moe_shared_expert_intermediate_size = 2048

    # ---- standard-model args (fused layers) ----
    standard, standard_cfg = _make_gpt_args(
        num_layers=len(ratios),
        hidden_size=512,
        num_attention_heads=8,
        seq_length=256,
        ffn_hidden_size=2048,
        padded_vocab_size=1024,
    )
    _configure(standard)
    # ``csa_compress_ratios`` must cover main + MTP layers; the MTP layer is a
    # Window (ratio 0) attention layer.
    standard.csa_compress_ratios = list(ratios) + [0] * mtp
    standard.mtp_num_layers = mtp if mtp else None

    # ---- hybrid-model args (split layers, same dims) ----
    hybrid, hybrid_cfg = _make_gpt_args(
        num_layers=len(ratios),
        hidden_size=512,
        num_attention_heads=8,
        seq_length=256,
        ffn_hidden_size=2048,
        padded_vocab_size=1024,
    )
    _configure(hybrid)
    hybrid.mamba_state_dim = 128
    hybrid.mamba_head_dim = 64
    hybrid.mamba_num_groups = 8
    hybrid.mamba_num_heads = 128
    hybrid.gdp_num_householder = 3
    main_pattern = "".join(_RATIO_TO_SYMBOL[r] + ffn_symbol for r in ratios)
    mtp_pattern = ("/" + "W" + ffn_symbol) * mtp  # MTP layer = Window attention
    hybrid.hybrid_layer_pattern = main_pattern + mtp_pattern
    hybrid.mtp_num_layers = mtp if mtp else None
    return standard, standard_cfg, hybrid, hybrid_cfg


class TestDSv4HybridMatchesStandard:
    """The hybrid-model path and the standard-model path must agree for a DSv4
    model with sparse attention.

    Regression for GitHub PR #5485: ``hybrid_flops`` previously routed DSv4
    attention through the plain full-MLA helper, which (a) computes the full
    ``O(L^2)`` core attention that DSv4 actually replaces with sparse attention,
    and (b) uses the dense output projection instead of DSv4's grouped low-rank
    one. That inflated the hybrid-model FLOPs estimate by ~30% vs. the
    (correct) standard-model ``dsv4_hybrid`` estimate, even though both describe
    the same model. Both paths now share ``_dsv4_hybrid_self_attention_flops``,
    so they must match bit-for-bit -- for BSHD and THD, with and without MTP,
    and for dense and MoE FFN layers.
    """

    @staticmethod
    def _assert_match(*, ratios, mtp, moe):
        standard, standard_cfg, hybrid, hybrid_cfg = _make_dsv4_pair(
            ratios=ratios, mtp=mtp, moe=moe
        )
        batch_size = 2

        # BSHD (closed-form defaults).
        assert _flops(standard, standard_cfg, batch_size) == _flops(hybrid, hybrid_cfg, batch_size)

        # THD: both paths must consume the ragged stats identically.
        s = standard.seq_length
        thd_sum_sq = batch_size * 4 * (s // 4) ** 2
        thd_tokens = batch_size * s * 3 // 4
        assert _flops(
            standard,
            standard_cfg,
            batch_size,
            seqlen_squared_sum_in_batch=thd_sum_sq,
            total_real_tokens_in_batch=thd_tokens,
        ) == _flops(
            hybrid,
            hybrid_cfg,
            batch_size,
            seqlen_squared_sum_in_batch=thd_sum_sq,
            total_real_tokens_in_batch=thd_tokens,
        )

    def test_dense_no_mtp(self):
        self._assert_match(ratios=[0, 4, 128], mtp=0, moe=False)

    def test_dense_with_mtp(self):
        self._assert_match(ratios=[0, 4, 128], mtp=1, moe=False)

    def test_moe_no_mtp(self):
        self._assert_match(ratios=[0, 4, 128, 128], mtp=0, moe=True)

    def test_moe_with_mtp(self):
        # Production-like: MoE FFN, window/CSA/HCA mix, one MTP depth.
        self._assert_match(ratios=[0, 0, 4, 128, 4, 128], mtp=1, moe=True)

    def test_hybrid_overcount_is_gone(self):
        """The OLD bug made the hybrid estimate strictly larger than the standard
        one (phantom full-MLA O(L^2) core attention). Pin that they are equal,
        not merely close."""
        standard, standard_cfg, hybrid, hybrid_cfg = _make_dsv4_pair(
            ratios=[0, 4, 128, 128], mtp=1, moe=True
        )
        batch_size = 2
        std_flops = _flops(standard, standard_cfg, batch_size)
        hyb_flops = _flops(hybrid, hybrid_cfg, batch_size)
        assert hyb_flops == std_flops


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


def _dsa_golden_flops(args, cfg, total_tokens, seqlen_squared_sum, num_indexer_layers=None):
    """Independent golden calculator for DSA FLOPs.

    Reimplements the formula from ``num_floating_point_operations`` so that
    the test does not just call the same code twice. Assumes no MoE / MTP.
    ``num_indexer_layers`` defaults to every layer, which is what
    ``dsa_indexer_topk_freq=1`` / ``dsa_indexer_skip_topk_offset=0`` give;
    cross-layer sharing cases pass the expected count explicitly.
    """
    fwd_bwd = 3
    fma = 2
    ffn_exp = 3 if args.gated_linear_unit else 2
    num_layers = args.num_layers
    nh = args.num_attention_heads

    # ---- MLA projections (token-linear, per layer) ----
    q_term = args.q_lora_rank * (
        args.hidden_size + nh * (args.qk_head_dim + args.qk_pos_emb_head_dim) + 1
    )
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
    if num_indexer_layers is None:
        num_indexer_layers = num_layers
    idx_dim = args.dsa_indexer_n_heads * args.dsa_indexer_head_dim
    idx_token = num_indexer_layers * (
        args.q_lora_rank * idx_dim  # wq_b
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

    # ---- Aggregation ----
    mlp = fwd_bwd * fma * args.hidden_size * (args.ffn_hidden_size * ffn_exp * num_layers)
    logit = fwd_bwd * fma * args.hidden_size * cfg.tokenizer.padded_vocab_size
    self_attn_term = mla_proj_per_layer * num_layers + dsa_extra_token
    self_attn_core_term = sparse_core_per_layer * num_layers + dsa_extra_core

    # The public TrainState FLOPs counter is integral. Preserve the independent
    # formula's fractional estimates until converting the complete sum once.
    return int(
        total_tokens * (mlp + self_attn_term + logit) + seqlen_squared_sum * self_attn_core_term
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

    @pytest.mark.parametrize(
        ("num_decoder_layers", "mtp_use_repeated_layer", "expected_indexer_executions"),
        [(78, False, 23), (78, True, 28), (80, False, 24), (80, True, 22)],
    )
    def test_cross_layer_index_sharing_with_repeated_mtp(
        self, monkeypatch, num_decoder_layers, mtp_use_repeated_layer, expected_indexer_executions
    ):
        """MTP indexer FLOPs follow runtime layer numbering in repeated mode."""
        args, cfg = _make_dsa_args()
        args.num_layers = num_decoder_layers
        args.mtp_num_layers = 7
        args.mtp_use_repeated_layer = mtp_use_repeated_layer
        args.dsa_indexer_topk_freq = 4
        args.dsa_indexer_skip_topk_offset = 3
        observed_indexer_executions = []
        original_indexer_flops = training_module._dsa_indexer_flops

        def capture_indexer_count(**kwargs):
            observed_indexer_executions.append(kwargs["num_indexer_layers"])
            return original_indexer_flops(**kwargs)

        monkeypatch.setattr(training_module, "_dsa_indexer_flops", capture_indexer_count)

        _flops(args, cfg, batch_size=2)

        assert observed_indexer_executions == [expected_indexer_executions]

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


class TestDSAHelperEdgeCases:
    """Direct coverage of the helper guards and the hybrid rejections."""

    def test_indexer_flops_zero_layers(self):
        """No indexer layers contribute nothing."""
        from megatron.training.training import _dsa_indexer_flops

        assert _dsa_indexer_flops(
            hidden_size=512,
            q_lora_rank=128,
            n_heads=4,
            head_dim=32,
            num_indexer_layers=0,
            dsa_indexer_loss_enabled=True,
        ) == (0, 0)

    def test_indexer_flops_sparse_loss_expansion(self):
        """Direct check of the fwd/bwd expansion factors on the scoring term:
        dense KL pays 3x, sparse KL pays ``1 + 2 * sparse_core_scale``, and a
        frozen indexer pays 1x regardless of the loss variant."""
        from megatron.training.training import _dsa_indexer_flops

        common = dict(
            hidden_size=512, q_lora_rank=128, n_heads=4, head_dim=32, num_indexer_layers=1
        )
        fma = 2
        core = 4 * 32 / 2
        _, off = _dsa_indexer_flops(**common, dsa_indexer_loss_enabled=False)
        _, dense = _dsa_indexer_flops(**common, dsa_indexer_loss_enabled=True)
        _, sparse = _dsa_indexer_flops(
            **common,
            dsa_indexer_loss_enabled=True,
            dsa_indexer_use_sparse_loss=True,
            sparse_core_scale=0.25,
        )
        _, sparse_dense_scale = _dsa_indexer_flops(
            **common,
            dsa_indexer_loss_enabled=True,
            dsa_indexer_use_sparse_loss=True,
            sparse_core_scale=1.0,
        )
        assert off == 1 * fma * core
        assert dense == 3 * fma * core
        assert sparse == (1 + 2 * 0.25) * fma * core
        assert sparse_dense_scale == dense
        # The flag is a no-op without the loss.
        assert _dsa_indexer_flops(
            **common, dsa_indexer_loss_enabled=False, dsa_indexer_use_sparse_loss=True
        ) == _dsa_indexer_flops(**common, dsa_indexer_loss_enabled=False)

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
    def test_dsa_indexer_estimate_flops_sparse_loss_expansion(
        self, loss_coeff, sparse_loss, topk, expected
    ):
        """Projections cost 69,632 FLOPs/token and scoring costs 128 FLOPs/pair.
        Loss doubles projections; scoring pays x3 for dense KL or x(1+2*15/64)
        for top-k=16 at L=128. The sparse flag has no effect without the loss.
        """
        args, _ = _make_dsa_args(loss_coeff, sparse_loss)
        args.dsa_indexer_topk = topk
        assert (
            core_dsa_indexer_flops(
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
            _dsa_sparse_core_scale as core_dsa_sparse_core_scale,
        )
        from megatron.training.training import _dsa_sparse_core_scale

        assert _dsa_sparse_core_scale(0, 0, 2048) == 1.0
        assert _dsa_sparse_core_scale(512, 512 * 4096, None) == 1.0
        assert core_dsa_sparse_core_scale(0, 0, 2048) == 1.0
        assert core_dsa_sparse_core_scale(512, 512 * 4096, None) == 1.0
        # Packed lengths 1 and 2 both fit inside a 128-key window.
        assert core_dsa_sparse_core_scale(3, 5, 128) == 1.0

    def test_hybrid_implicit_dsa_rejected(self):
        """A model-wide 'dsa' variant without explicit 'D' layers binds DSA to
        other attention layers through a custom spec (e.g. DSA over GQA), which
        has no FLOPs model on the hybrid path. It must fail loud rather than
        be counted as dense attention."""
        args, cfg = _make_dsa_args()
        args.hybrid_layer_pattern = "+-+-"
        args.mamba_state_dim = 128
        args.mamba_head_dim = 64
        args.mamba_num_groups = 8
        args.mamba_num_heads = 128

        with pytest.raises(AssertionError, match="hybrid-model path"):
            _flops(args, cfg, 2)

    def test_hybrid_dsa_conflicting_variant_rejected(self):
        """Explicit 'D' layers must not be silently counted under a
        conflicting model-wide attention variant."""
        args, cfg = _make_dsa_args()
        args.experimental_attention_variant = "gdn"
        args.hybrid_layer_pattern = "D-D-"
        args.mamba_state_dim = 128
        args.mamba_head_dim = 64
        args.mamba_num_groups = 8
        args.mamba_num_heads = 128

        with pytest.raises(ValueError, match="Hybrid DSA FLOPs"):
            _flops(args, cfg, 2)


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
        """Both models have six DSA layers but different indexer counts.

        Standard decoder layer 1 and MTP layer 1 compute an index. The hybrid
        main pattern computes at positions 1 and 5, plus position 1 in each MTP depth.
        Pipeline separators must not affect that numbering.
        """
        args, _ = _make_hybrid_dsa_args(loss_coeff, sparse_loss)
        args.hybrid_layer_pattern = pattern
        args.num_layers = 4 if pattern is None else 8
        args.mtp_num_layers = 2
        args.dsa_indexer_topk_freq = 4
        args.dsa_indexer_skip_topk_offset = 1
        total_tokens = 2 * args.seq_length
        sum_sq = 2 * args.seq_length**2
        token_term, core_term = _dsa_golden_layer_terms(
            args, total_tokens, sum_sq, num_dsa_layers=0, num_indexer_layers=num_indexer_layers
        )
        assert dsa_indexer_flops(
            total_tokens=total_tokens,
            seqlen_squared_sum=sum_sq,
            hidden_size=args.hidden_size,
            q_lora_rank=args.q_lora_rank,
            dsa_indexer_n_heads=args.dsa_indexer_n_heads,
            dsa_indexer_head_dim=args.dsa_indexer_head_dim,
            dsa_indexer_topk=args.dsa_indexer_topk,
            num_dsa_layers=6,
            dsa_indexer_loss_coeff=loss_coeff,
            dsa_indexer_use_sparse_loss=sparse_loss,
            dsa_indexer_skip_topk_offset=args.dsa_indexer_skip_topk_offset,
            dsa_indexer_topk_freq=args.dsa_indexer_topk_freq,
            hybrid_layer_pattern=pattern,
            mtp_num_layers=args.mtp_num_layers,
        ) == (total_tokens * token_term + sum_sq * core_term)

    def test_no_dsa_layers(self):
        """Zero indexers cost nothing; non-DSA models need no indexer configuration."""
        assert (
            dsa_indexer_flops(
                total_tokens=512,
                seqlen_squared_sum=131072,
                hidden_size=512,
                q_lora_rank=128,
                dsa_indexer_n_heads=4,
                dsa_indexer_head_dim=32,
                dsa_indexer_topk=16,
                num_dsa_layers=0,
            )
            == 0
        )

        args, cfg = _make_hybrid_dsa_args()
        args.hybrid_layer_pattern = "--"
        expected = num_floating_point_operations(args, 2, sequence_length=args.seq_length)
        for name in list(vars(args.transformer)):
            if name.startswith("dsa_"):
                setattr(args.transformer, name, None)
        assert num_floating_point_operations(args, 2, sequence_length=args.seq_length) == expected


def _make_dsa_chunk(config, computes_index):
    layers = [
        make_flops_test_layer(
            DSAttention,
            config,
            indexer=make_flops_test_layer(DSAIndexer, config) if owns_indexer else None,
        )
        for owns_indexer in computes_index
    ]
    return make_hybrid_flops_test_chunk(config, layers, post_process=False)


@pytest.mark.parametrize("loss_coeff", [0.0, 0.01])
@pytest.mark.parametrize("sparse_loss", [False, True])
@pytest.mark.parametrize("share_index", [False, True])
def test_pattern_chunk_counts_only_its_constructed_dsa_indexers(
    loss_coeff, sparse_loss, share_index
):
    args, _ = _make_dsa_args(loss_coeff, sparse_loss)
    args.num_layers = 2
    model_config = HybridModelConfig(
        transformer=args.transformer, hybrid_layer_pattern="DD", vocab_size=args.vocab_size
    )
    config = model_config.transformer
    chunk = _make_dsa_chunk(config, (True, not share_index))
    tokens, sum_sq = 2 * args.seq_length, 2 * args.seq_length**2
    token_term, core_term = _dsa_golden_layer_terms(
        args, tokens, sum_sq, num_dsa_layers=2, num_indexer_layers=1 if share_index else 2
    )
    actual = num_floating_point_operations(
        model_config, 2, sequence_length=args.seq_length, hybrid_models=[chunk]
    )
    assert actual == pytest.approx(tokens * token_term + sum_sq * core_term, rel=1e-15)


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
        flops = core_dsa_indexer_flops(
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
        assert core_dsa_indexer_flops(
            args.transformer, total_real_tokens_in_batch=tokens, seqlen_squared_sum_in_batch=sum_sq
        ) == pytest.approx(projections + compression + scoring)

    @pytest.mark.parametrize("pool_size", [2, 4, 8])
    @pytest.mark.parametrize("select_tail", [False, True])
    @pytest.mark.parametrize("lengths", [(3, 3), (256, 256), (17, 19, 25)])
    @pytest.mark.parametrize(
        "mtp_layers, repeated, attention_layers, indexer_layers",
        # Global layer numbers: decoder 1..5 index on layers 1 and 5. MTP layers
        # 6..7 (repeated MTP reuses layer 6) share the most recent top-k.
        [(2, False, 7, 2), (3, True, 8, 2)],
    )
    def test_standard_totals(
        self,
        pool_size,
        select_tail,
        lengths,
        mtp_layers,
        repeated,
        attention_layers,
        indexer_layers,
    ):
        """The public counter applies KPool selection, gate and compression terms."""
        args, cfg = _make_dsa_args(dsa_indexer_loss_coeff=0)
        args.num_layers = 5
        args.mtp_num_layers = mtp_layers
        args.mtp_use_repeated_layer = repeated
        args.dsa_indexer_topk_freq = 4
        args.dsa_indexer_skip_topk_offset = 1
        args.dsa_indexer_kpool = 1
        tokens, sum_sq = sum(lengths), sum(length**2 for length in lengths)
        stats = dict(total_real_tokens_in_batch=tokens, seqlen_squared_sum_in_batch=sum_sq)
        before = _flops(args, cfg, 2, **stats)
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
        after = _flops(args, cfg, 2, **stats)
        assert isinstance(after, int)
        # Each public total is independently truncated to an integer.
        assert after - before == pytest.approx(expected_delta, rel=0, abs=1)

    def test_invalid_indexer_loss(self):
        args, _ = _make_dsa_args()
        args.dsa_indexer_kpool = 4
        with pytest.raises(ValueError, match="indexer loss to be disabled"):
            core_dsa_indexer_flops(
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
            core_dsa_indexer_flops(
                args.transformer, total_real_tokens_in_batch=0, seqlen_squared_sum_in_batch=0
            )
            == 0
        )


def _as_dsa_hybrid(args, pattern):
    """Express a standard-path DSA model through an explicit hybrid layer pattern.

    The hybrid model gets its own copy of the transformer config, so later edits of either
    model (which the model configs forward to their transformer config) stay apart.
    """
    hybrid = HybridModelConfig(
        transformer=deepcopy(args.transformer),
        seq_length=args.seq_length,
        vocab_size=args.vocab_size,
        hybrid_layer_pattern=pattern,
    )
    hybrid.num_layers = len(pattern.split("/")[0].replace("|", ""))
    hybrid.mamba_state_dim = 128
    hybrid.mamba_head_dim = 64
    hybrid.mamba_num_groups = 8
    hybrid.mamba_num_heads = 128
    hybrid.gdp_num_householder = 3
    return hybrid


class TestHybridDSA:
    """Explicit hybrid 'D' layers are counted with the standard-path DSA terms."""

    @pytest.mark.parametrize("variant", [None, "dsa"])
    @pytest.mark.parametrize("loss_coeff", [0.0, 0.01])
    @pytest.mark.parametrize("sparse_loss", [False, True])
    @pytest.mark.parametrize("mtp_num_layers", [None, 1])
    def test_explicit_d_matches_standard_pool_one(
        self, variant, loss_coeff, sparse_loss, mtp_num_layers
    ):
        """Each standard DSA layer is one 'D' plus one '-' hybrid layer.

        A real hybrid launch leaves ``experimental_attention_variant`` unset on
        ``args``; an explicit 'dsa' must give the same count.
        """
        standard, cfg = _make_dsa_args(loss_coeff, sparse_loss)
        standard.mtp_num_layers = mtp_num_layers
        pattern = "D-" * standard.num_layers + ("/D-" if mtp_num_layers else "")
        hybrid = _as_dsa_hybrid(standard, pattern)
        hybrid.experimental_attention_variant = variant
        assert _flops(hybrid, cfg, 2) == _flops(standard, cfg, 2)
        stats = dict(total_real_tokens_in_batch=384, seqlen_squared_sum_in_batch=32768)
        assert _flops(hybrid, cfg, 2, **stats) == _flops(standard, cfg, 2, **stats)

    @pytest.mark.parametrize("select_tail", [False, True])
    @pytest.mark.parametrize("lengths", [(256, 256), (17, 19, 25)])
    def test_standard_and_hybrid_kpool_match(self, select_tail, lengths):
        """KPool selection, gate and pool compression match the standard path."""
        args, cfg = _make_dsa_args(dsa_indexer_loss_coeff=0.0)
        args.dsa_indexer_kpool = 4
        args.dsa_indexer_kpool_always_select_tail = select_tail
        hybrid = _as_dsa_hybrid(args, "D-" * args.num_layers)
        stats = dict(
            total_real_tokens_in_batch=sum(lengths),
            seqlen_squared_sum_in_batch=sum(length**2 for length in lengths),
        )
        assert _flops(hybrid, cfg, 2, **stats) == _flops(args, cfg, 2, **stats)

    def test_indexer_uses_physical_main_and_mtp_layer_numbers(self, monkeypatch):
        """Indexer executions follow DSAttention's layer numbers.

        Main 'D' layers sit at pattern positions 1, 3 and 5 (pipes stripped);
        the MTP 'D' layer is number ``num_layers + 1 = 7`` at both depths. With
        frequency four only layers 1 and 5 compute their own top-k. Restarting
        the MTP numbering at 1 would wrongly add one execution per depth.
        """
        args, cfg = _make_dsa_args(0.0)
        args = _as_dsa_hybrid(args, "D-DE|DE/DE/DE")
        args.dsa_indexer_topk_freq = 4
        args.mtp_num_layers = 2
        counts = []
        original = training_module._dsa_indexer_flops

        def capture(**kwargs):
            counts.append(kwargs["num_indexer_layers"])
            return original(**kwargs)

        monkeypatch.setattr(training_module, "_dsa_indexer_flops", capture)
        _flops(args, cfg, 2)
        assert counts == [2]

    @pytest.mark.parametrize(
        "topk, loss_coeff, error",
        [(6, 0.0, "positive top-k divisible"), (8, 0.1, "indexer loss to be disabled")],
    )
    def test_invalid_kpool_is_not_silently_estimated(self, topk, loss_coeff, error):
        """KPool without a pool-aligned top-k, or with the dense indexer loss, is rejected."""
        args, cfg = _make_dsa_args(loss_coeff, dsa_indexer_use_sparse_loss=False)
        args = _as_dsa_hybrid(args, "D-")
        args.dsa_indexer_kpool = 4
        args.dsa_indexer_topk = topk
        with pytest.raises(ValueError, match=error):
            _flops(args, cfg, 2)
