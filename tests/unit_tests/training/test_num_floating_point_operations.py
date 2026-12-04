# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""FLOPs must use the decoder's final attention type for every MTP depth."""

import pytest
import torch

from megatron.core.ssm.gated_delta_net import GatedDeltaNet2
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.attention import SelfAttention
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.experimental_attention_variant.deepseek_v4_hybrid_attention import (
    DSv4HybridSelfAttention,
)
from megatron.core.transformer.mlp import MLP
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.multi_latent_attention import mla_attention_flops
from megatron.core.transformer.multi_token_prediction import (
    MultiTokenPredictionBlock,
    MultiTokenPredictionLayer,
)
from megatron.core.transformer.transformer_config import MLATransformerConfig
from megatron.training.models import GPTModelConfig, HybridModelConfig
from megatron.training.training import num_floating_point_operations
from tests.unit_tests.test_utilities import make_flops_test_layer, make_hybrid_flops_test_chunk


def _make_config(transformer_cls=TransformerConfig, **overrides):
    kwargs = dict(
        attention_output_gate=True,
        experimental_attention_variant="gdn",
        ffn_hidden_size=16,
        hidden_size=8,
        kv_channels=4,
        linear_attention_freq=4,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=2,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_value_head_dim=3,
        moe_ffn_hidden_size=10,
        moe_latent_size=None,
        moe_layer_freq=[0, 1] * 20,
        moe_router_topk=2,
        moe_shared_expert_intermediate_size=4,
        mtp_num_layers=None,
        multi_latent_attention=False,
        num_attention_heads=2,
        num_moe_experts=4,
        num_layers=40,
        num_query_groups=1,
        gated_linear_unit=True,
        activation_func=torch.nn.functional.silu,
    )
    kwargs.update(overrides)
    return GPTModelConfig(transformer=transformer_cls(**kwargs), vocab_size=32, seq_length=64)


def _expected_flops(tokens, squared_lengths, layer_counts, mtp_depth):
    """Hand-calculated coefficients for the fixed small model in _make_args."""
    gdn, full, dense, moe = layer_counts
    # All coefficients include forward/backward (3) and multiply/add (2).
    # Full: Q/K/V/gate widths 8/4/4/8, output 8 -> hidden 8.
    full_projections = 1536  # 6 * (8 * (8 + 4 + 4 + 8) + 8 * 8)
    full_core = 48  # 6 * query width 8, including causal masking.
    # GDN: input width 20, convolution 40, recurrence 48, output projection 48.
    gdn_attention = 1776  # 6 * (8 * 20 + 40 + 48 + 48)
    dense_mlp = 2304  # SwiGLU: 6 * hidden 8 * intermediate 16 * 3.
    moe_mlp = 3456  # Routed and shared: 6 * 8 * 3 * (10 * topk 2 + 4).
    mtp_norms_and_projection = 912  # 6 * (3 * 8 + 2 * 8 * 8).
    logits = 1536  # 6 * hidden 8 * vocabulary 32.
    return (
        tokens
        * (
            gdn * gdn_attention
            + full * full_projections
            + dense * dense_mlp
            + moe * moe_mlp
            + mtp_depth * mtp_norms_and_projection
            + (1 + mtp_depth) * logits
        )
        + squared_lengths * full * full_core
    )


def _batch_stats(layout):
    if layout == "bshd":
        # Three ordinary sequences of length eight, using the default arguments.
        return {}, 24, 192
    # Unequal packed subsequences [3, 5, 7], shorter than the BSHD allocation.
    return {"total_real_tokens_in_batch": 15, "seqlen_squared_sum_in_batch": 83}, 15, 83


@pytest.mark.parametrize("layout", ["bshd", "thd"])
@pytest.mark.parametrize("pattern_form", ["int", "list"])
@pytest.mark.parametrize(
    "num_layers,mtp_depth,expected_counts",
    [
        # Counts are (GDN, full attention, dense MLP, MoE MLP).
        # Forty decoder layers end in full attention and MoE.
        (40, None, (30, 10, 20, 20)),
        (40, 0, (30, 10, 20, 20)),
        (40, 1, (30, 11, 20, 21)),
        (40, 2, (30, 12, 20, 22)),
        # Three decoder layers end in GDN and a dense MLP. MTP stays GDN,
        # even though extending the integer frequency would next produce full attention.
        (3, None, (3, 0, 2, 1)),
        (3, 0, (3, 0, 2, 1)),
        (3, 1, (4, 0, 3, 1)),
        (3, 2, (5, 0, 4, 1)),
    ],
)
def test_mtp_repeats_final_decoder_attention_type(
    layout, pattern_form, num_layers, mtp_depth, expected_counts
):
    pattern = [1, 1, 1, 0] * 10 if num_layers == 40 else [1, 1, 1]
    original_pattern = pattern.copy()
    config = _make_config(
        num_layers=num_layers,
        mtp_num_layers=mtp_depth,
        linear_attention_freq=4 if pattern_form == "int" else pattern,
        moe_layer_freq=[0, 1] * 20 if num_layers == 40 else [0, 1, 0],
    )
    stats, tokens, squared_lengths = _batch_stats(layout)

    actual = num_floating_point_operations(config, batch_size=3, sequence_length=8, **stats)

    assert actual == _expected_flops(tokens, squared_lengths, expected_counts, mtp_depth or 0)
    # Keep T fixed and change only Q to isolate the number of full-attention layers.
    merged = num_floating_point_operations(
        config,
        batch_size=3,
        sequence_length=8,
        total_real_tokens_in_batch=tokens,
        seqlen_squared_sum_in_batch=tokens**2,
    )
    assert merged - actual == 48 * expected_counts[1] * (tokens**2 - squared_lengths)
    # A list describes decoder layers only; counting MTP must not append to it.
    assert pattern == original_pattern


@pytest.mark.parametrize("layout", ["bshd", "thd"])
@pytest.mark.parametrize("mtp_depth", [None, 0, 1, 2])
def test_plain_attention_and_dense_mlp_flops_are_unchanged(layout, mtp_depth):
    config = _make_config(
        experimental_attention_variant=None,
        linear_attention_freq=None,
        num_layers=3,
        num_moe_experts=None,
        mtp_num_layers=mtp_depth,
    )
    stats, tokens, squared_lengths = _batch_stats(layout)
    depth = mtp_depth or 0

    actual = num_floating_point_operations(config, batch_size=3, sequence_length=8, **stats)

    assert actual == _expected_flops(tokens, squared_lengths, (0, 3 + depth, 3 + depth, 0), depth)


@pytest.mark.parametrize("hybrid_pattern", [False, True])
def test_non_silu_glu_flops(hybrid_pattern):
    config = _make_config(
        num_layers=2 if hybrid_pattern else 1,
        num_moe_experts=None,
        experimental_attention_variant=None,
        linear_attention_freq=None,
        attention_output_gate=False,
        activation_func=torch.nn.functional.gelu,
    )
    chunks = None
    # GPT reporting uses the legacy two-projection FFN coefficient for non-SiLU GLU.
    expected = 21744
    if hybrid_pattern:
        transformer = config.transformer
        config = HybridModelConfig(
            transformer=transformer, hybrid_layer_pattern="*-", vocab_size=32
        )
        attention = make_flops_test_layer(SelfAttention, transformer)
        mlp = make_flops_test_layer(MLP, transformer, _fc1_dims=(8, 32), _fc2_dims=(16, 8))
        chunks = [make_hybrid_flops_test_chunk(transformer, [attention, mlp])]
        # The constructed MLP has a gated first projection: 6 * 5 * 8 * 16 additional FLOPs.
        expected += 3840

    assert (
        num_floating_point_operations(
            config,
            batch_size=1,
            sequence_length=8,
            total_real_tokens_in_batch=5,
            seqlen_squared_sum_in_batch=13,
            hybrid_models=chunks,
        )
        == expected
    )
    assert config.transformer.gated_linear_unit is True


@pytest.mark.parametrize("q_lora_rank,expected", [(None, 2222), (3, 2092)])
def test_mla_forward_flops_with_optional_query_projection(q_lora_rank, expected):
    config = _make_config(
        transformer_cls=MLATransformerConfig,
        experimental_attention_variant=None,
        linear_attention_freq=None,
        multi_latent_attention=True,
        attention_output_gate=False,
        apply_rope_fusion=False,
        num_query_groups=2,
        q_lora_rank=q_lora_rank,
        kv_lora_rank=4,
        qk_head_dim=2,
        qk_pos_emb_head_dim=2,
        v_head_dim=3,
    ).transformer

    # Projection MACs per token are 204 without Q LoRA, or 191 with it.
    # Causal attention contributes 14 FLOPs per squared sequence length.
    assert (
        mla_attention_flops(config, total_real_tokens_in_batch=5, seqlen_squared_sum_in_batch=13)
        == expected
    )


@pytest.mark.parametrize(
    "layer_type,overrides,expected",
    [
        # GDN2: 344 MACs per token across projections, convolution and recurrence.
        (GatedDeltaNet2, {"experimental_attention_variant": "gdn2"}, 3440),
        # MoE: 480 routed + 128 latent projections + 192 shared FLOPs per token.
        (MoELayer, {"moe_latent_size": 4}, 4000),
    ],
)
def test_layer_forward_flops_include_variant_projections(layer_type, overrides, expected):
    config = _make_config(**overrides).transformer
    layer = make_flops_test_layer(layer_type, config)
    assert (
        layer.estimate_flops(total_real_tokens_in_batch=5, seqlen_squared_sum_in_batch=13)
        == expected
    )


def _make_dsv4_config(pattern, **overrides):
    """A small HybridModel whose FLOPs have independently calculated coefficients."""
    kwargs = dict(
        attention_output_gate=False,
        experimental_attention_variant=None,
        num_layers=len(pattern.split('/')[0].replace('|', '')),
        moe_layer_freq=1,
        multi_latent_attention=True,
        num_query_groups=2,
        apply_rope_fusion=False,
        q_lora_rank=2,
        # A native SBHD indexer uses dense score gradients.
        attention_backend=AttnBackend.unfused,
        # DSv4 uses v_head_dim even when the stack config retains the MLA default.
        qk_head_dim=128,
        qk_pos_emb_head_dim=2,
        v_head_dim=8,
        output_projection_groups=2,
        output_projection_lora_rank=3,
        csa_window_size=2,
        csa_dense_mode=False,
        dsa_indexer_n_heads=2,
        dsa_indexer_head_dim=4,
        dsa_indexer_topk=2,
        mamba_state_dim=4,
        mamba_head_dim=2,
        mamba_num_groups=1,
        mamba_num_heads=2,
        gdp_num_householder=1,
    )
    kwargs.update(overrides)
    config = _make_config(transformer_cls=MLATransformerConfig, **kwargs)
    return HybridModelConfig(
        transformer=config.transformer, hybrid_layer_pattern=pattern, vocab_size=32, seq_length=256
    )


@pytest.mark.parametrize('symbol', ['W', 'C', 'H'])
@pytest.mark.parametrize('packed', [False, True])
def test_dsv4_attention_flops_use_pattern_and_real_token_statistics(symbol, packed):
    config = _make_dsv4_config(symbol)
    transformer = config.transformer
    # BSHD: two L=256 sequences. Packed: L=128 and L=384 in a padded allocation.
    tokens = 512
    squared_lengths = 128**2 + 384**2 if packed else 2 * 256**2
    stats = (
        dict(total_real_tokens_in_batch=tokens, seqlen_squared_sum_in_batch=squared_lengths)
        if packed
        else {}
    )
    if symbol != 'C':
        transformer.dsa_indexer_n_heads = transformer.dsa_indexer_head_dim = (
            transformer.dsa_indexer_topk
        ) = None
    # Per-layer projection coefficient is 218 MACs; window is 64. C adds
    # compressor/indexer coefficients 256/160 and a capped sparse core. H adds
    # compressor coefficient 128 and a 1/128 compressed-attention core.
    coefficients = {'W': (1692, 0), 'C': (4572, 12), 'H': (2460, 0.75)}
    token_coefficient, core_coefficient = coefficients[symbol]
    expected = (token_coefficient + 1536) * tokens + core_coefficient * squared_lengths
    if symbol == 'C':
        expected -= 1536 * tokens**2 / squared_lengths
    attention = make_flops_test_layer(
        DSv4HybridSelfAttention,
        transformer,
        _dsv4_compress_ratio={'W': 0, 'C': 4, 'H': 128}[symbol],
    )
    chunk = make_hybrid_flops_test_chunk(transformer, [attention])
    before = vars(transformer).copy()
    assert num_floating_point_operations(
        config, batch_size=2, sequence_length=256, hybrid_models=[chunk], **stats
    ) == pytest.approx(expected)
    assert vars(transformer) == before
    if packed:
        assert num_floating_point_operations(
            config, batch_size=32, sequence_length=2048, hybrid_models=[chunk], **stats
        ) == pytest.approx(expected)


def test_dsv4_flops_count_repeated_mtp_attention_and_projection():
    config = _make_dsv4_config('W/C/C', mtp_num_layers=2, mtp_use_repeated_layer=True)
    transformer = config.transformer
    main = make_flops_test_layer(DSv4HybridSelfAttention, transformer, _dsv4_compress_ratio=0)
    prediction = make_flops_test_layer(DSv4HybridSelfAttention, transformer, _dsv4_compress_ratio=4)
    depth = make_flops_test_layer(
        MultiTokenPredictionLayer, transformer, mtp_model_layer=prediction
    )
    chunk = make_hybrid_flops_test_chunk(transformer, [main])
    chunk.mtp = make_flops_test_layer(
        MultiTokenPredictionBlock,
        transformer,
        layers=torch.nn.ModuleList([depth]),
        mtp_use_repeated_layer=True,
    )
    chunk.mtp_process = True
    tokens, squared_lengths = 512, 2 * 256**2
    # W + two C executions, two MTP projections/norms, and three vocabulary heads.
    expected = (1692 + 2 * 4572 + 2 * 912 + 3 * 1536) * tokens
    expected += 24 * squared_lengths - 3072 * tokens**2 / squared_lengths
    assert (
        num_floating_point_operations(
            config, batch_size=2, sequence_length=256, hybrid_models=[chunk]
        )
        == expected
    )


def test_dsv4_dense_csa_flops_do_not_require_an_indexer():
    config = _make_dsv4_config(
        'C',
        csa_dense_mode=True,
        dsa_indexer_n_heads=None,
        dsa_indexer_head_dim=None,
        dsa_indexer_topk=None,
    )
    # Dense ratio-4 CSA: projections/window/compressor=538 MACs per token,
    # plus the full compressed attention core; logits add1536 FLOPs per token.
    expected = (6 * 538 + 1536) * 512 + 24 * (2 * 256**2)
    attention = make_flops_test_layer(
        DSv4HybridSelfAttention, config.transformer, _dsv4_compress_ratio=4
    )
    chunk = make_hybrid_flops_test_chunk(config.transformer, [attention])
    assert (
        num_floating_point_operations(
            config, batch_size=2, sequence_length=256, hybrid_models=[chunk]
        )
        == expected
    )
