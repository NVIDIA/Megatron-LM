# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Global-batch work of Bridge decoder components, independent of TP partitioning."""

from types import SimpleNamespace

import pytest
import torch
from transformers import PretrainedConfig

pytest.importorskip("transformers", minversion="5.23")
pytest.importorskip("fla")

from megatron.bridge.models.beam.modeling.model import AttentionOutputGateBias
from megatron.bridge.models.gemma.modeling_gemma4.model import Gemma4DenseTransformerLayer
from megatron.bridge.models.inkling.inkling2.modeling.attention import Inkling2Attention
from megatron.bridge.models.inkling.inkling2.modeling.layers import Inkling2MoELayer
from megatron.bridge.models.kimi.kimi_k3.modeling.layers import KimiK3Attention
from megatron.bridge.models.kimi.kimi_k3.modeling.stack import KimiK3Layer, KimiK3Stack
from megatron.bridge.models.qwen.qwen4_exp.modeling.gated_residual import (
    GatedResidualHyperConnection,
    GatedResidualOutputMixer,
)
from megatron.bridge.models.qwen.qwen4_exp.modeling.model import (
    Qwen4ExpHybridStack,
    Qwen4ExpTransformerLayer,
)
from megatron.bridge.models.qwen.qwen4_exp.modeling.per_layer_embedding import (
    NGramEmbedding,
    PerLayerEmbedding,
)
from megatron.bridge.models.qwen.qwen4_exp.modeling.qsa import (
    QSACoreAttention,
    QSAIndexer,
    QSASelection,
    QwenSparseSelfAttention,
    _qsa_mask_mod_factory,
)
from megatron.bridge.models.qwen.qwen4_exp.modeling.qsa_selection import select_document_blocks
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.mlp import MLP
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils


def bare(cls, cfg, **attributes):
    """Retain real estimator dispatch without constructing GPU parameters."""
    layer = object.__new__(cls)
    torch.nn.Module.__init__(layer)
    layer.config = cfg
    for name, value in attributes.items():
        setattr(layer, name, value)
    return layer


def config(**kwargs):
    """Use explicit small widths so projection tables can be checked by hand."""
    return SimpleNamespace(
        hidden_size=16,
        num_attention_heads=4,
        num_query_groups=2,
        kv_channels=4,
        q_lora_rank=8,
        kv_lora_rank=6,
        qk_head_dim=4,
        qk_pos_emb_head_dim=2,
        v_head_dim=3,
        kimi_linear_num_heads=4,
        kimi_linear_head_dim=4,
        kimi_linear_conv_kernel_size=3,
        inkling2_sconv_kernel_size=3,
        **kwargs,
    )


pytestmark = [pytest.mark.unit, pytest.mark.launch_on_gb200]

STATS = dict(total_real_tokens_in_batch=12, seqlen_squared_sum_in_batch=80)


def test_beam_gate_has_no_additional_matrix_work():
    layer = bare(AttentionOutputGateBias, config())
    assert layer.estimate_flops(**STATS, include_backward=True) == 0


@pytest.mark.parametrize("backward", [False, True])
@pytest.mark.parametrize("tp_size", [1, 2])
@pytest.mark.parametrize("kda", [False, True], ids=["mla", "kda"])
def test_kimi_attention_projection_geometry(kda, tp_size, backward):
    layer = bare(KimiK3Attention, config(), is_kda=kda, tp_size=tp_size)
    if kda:
        # Q,K,V, beta, decay-down/up, output gate and output projection.
        matrices = [(16, 16)] * 3 + [(16, 4), (16, 4), (4, 16), (16, 16), (16, 16)]
        convolution = 2 * 12 * 3 * (16 + 16 + 16)
        recurrence = 2 * 12 * 4 * 4 * 16
        extra = convolution + recurrence
    else:
        # Q-down/up, compressed-KV, KV-up, gate and output; no RoPE rotation.
        matrices = [(16, 8), (8, 24), (16, 8), (6, 28), (16, 12), (12, 16)]
        extra = 80 * 4 * (6 + 3)  # causal QK and AV
    forward = 2 * 12 * sum(rows * cols for rows, cols in matrices) + extra
    assert layer.estimate_flops(**STATS, include_backward=backward) == forward * (
        3 if backward else 1
    )


@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("tp_size", [1, 2])
@pytest.mark.parametrize("backward", [False, True])
def test_inkling_attention_counts_relative_logits_and_convolutions(local, tp_size, backward):
    layer = bare(
        Inkling2Attention,
        config(),
        is_local=local,
        tp_size=tp_size,
        num_heads=4,
        num_kv_heads=2,
        head_dim=4,
        rel_dim=2,
        rel_extent=4 if local else 8,
        window=4 if local else None,
        conv_width=3,
    )
    # Q,K,V,R,gate,sink,out and relative logits for all four heads.
    matrices = [(16, 16), (16, 8), (16, 8), (16, 8), (16, 16), (16, 4), (16, 16)]
    matrices += [(2, 4 if local else 8)] * 4
    if not local:
        matrices += [(16, 6)] * 2  # two dynamic-tap projections
    forward = 2 * 12 * sum(rows * cols for rows, cols in matrices)
    forward += 2 * 12 * 3 * (8 + 8 + 16)  # K,V and output depthwise convolutions
    # Continuous causal pairs: L²/2; capped at four keys for local attention.
    pairs = 4 * 12 - 4 * 4 * 12 * 12 / (2 * 80) if local else 80 / 2
    forward += 4 * pairs * 4 * 4
    assert layer.estimate_flops(**STATS, include_backward=backward) == pytest.approx(
        forward * (3 if backward else 1)
    )


def test_kimi_split_layers_and_stack_count_each_branch_once():
    cfg = TransformerConfig(num_layers=2, hidden_size=16, num_attention_heads=4)
    attention = bare(KimiK3Attention, config(), is_kda=False)
    mlp = bare(MLP, cfg, _fc1_dims=(16, 32), _fc2_dims=(32, 16))
    layers = [
        bare(KimiK3Layer, cfg, attention=True, self_attention=attention),
        bare(KimiK3Layer, cfg, attention=False, mlp=mlp),
    ]
    stack = bare(KimiK3Stack, cfg, layers=torch.nn.ModuleList(layers))
    expected = attention.estimate_flops(**STATS, include_backward=True) + 6 * 12 * 1024
    assert stack.estimate_flops(**STATS, include_backward=True) == expected


def test_inkling_moe_includes_output_convolution():
    cfg = TransformerConfig(num_layers=2, hidden_size=16, num_attention_heads=4)
    cfg.inkling2_sconv_kernel_size = 3
    layer = bare(
        Inkling2MoELayer,
        cfg,
        self_attention=IdentityOp(),
        cross_attention=IdentityOp(),
        mlp=bare(MLP, cfg, _fc1_dims=(16, 32), _fc2_dims=(32, 16)),
    )
    assert layer.estimate_flops(**STATS, include_backward=True) == 6 * 12 * (1024 + 16 * 3)


@pytest.mark.parametrize("backward", [False, True])
@pytest.mark.parametrize("combine", [False, True])
def test_qwen_gated_residual_matrices(backward, combine):
    layer = bare(
        GatedResidualHyperConnection if combine else GatedResidualOutputMixer,
        config(),
        n=2,
        hidden_size=16,
        rank=4,
        use_combine=combine,
    )
    expected = 2 * 12 * (32 * 4 + 4 * 32 + (32 * 2 if combine else 0))
    assert layer.estimate_flops(**STATS, include_backward=backward) == expected * (
        3 if backward else 1
    )


@pytest.mark.parametrize("frozen", [False, True])
def test_qwen_ple_frozen_embeddings_skip_projection_input_gradients(frozen):
    layer = bare(
        PerLayerEmbedding,
        config(ple_freeze_ngram_embeddings=frozen),
        n=2,
        hidden_size=16,
        embed_dim=8,
        conv_kernel_size=3,
    )
    # Key/value projections, depthwise convolution and the query-key gate dot product.
    projections = 2 * 12 * (8 * 32 + 8 * 16)
    other = 2 * 12 * (32 * 3 + 32)
    assert layer.estimate_flops(**STATS) == projections + other
    assert (
        layer.estimate_flops(**STATS, include_backward=True)
        == projections * (2 if frozen else 3) + 3 * other
    )
    lookup = bare(NGramEmbedding, config())
    assert lookup.estimate_flops(**STATS, include_backward=True) == 0


@pytest.mark.parametrize("backward", [False, True])
def test_qsa_indexer_is_forward_only(backward):
    layer = bare(
        QSAIndexer, config(), n_heads=2, kv_heads=1, head_dim=4, compress_ratio=2, block_topk=1
    )
    # Frozen QK projection; each query scores every compressed key block before masking.
    assert (
        layer.estimate_flops(**STATS, include_backward=backward)
        == 2 * 12 * 16 * 12 + 2 * 80 * 2 * 4 / 2
    )


@pytest.mark.parametrize("backward", [False, True])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize(
    "length,budget,ratio",
    [
        (512, 32, 32),
        (65, 32, 32),
        (63, 32, 32),
        (64, 32, 32),
        (67, 65, 32),
        (17, 8, 4),
        (32, 8, 4),
        (8, 64, 4),
        (16, 2, 1),
    ],
)
def test_qsa_core_matches_selected_mask(length, budget, ratio, packed, backward):
    # Two equal-length documents: batching and packing must count the same useful work.
    docs = torch.arange(2).repeat_interleave(length)
    positions = torch.arange(length).repeat(2)
    blocks = length // ratio
    bits, all_selected = select_document_blocks(
        torch.ones(2 * length, 1, 1),
        torch.ones(2, blocks, 1),
        torch.ones(2, blocks, dtype=torch.bool),
        docs,
        positions,
        compress_ratio=ratio,
        block_topk=budget // ratio,
    )
    shape = (1, 2 * length) if packed else (2, length)
    selection = QSASelection(
        doc_ids=docs.reshape(shape),
        positions=positions.reshape(shape),
        selected_bits=bits.flatten(),
        bits_per_row=bits.shape[1],
        bits_per_row_t=torch.tensor(bits.shape[1]),
        compress_ratio=ratio,
        all_selected=all_selected,
    )
    mask = _qsa_mask_mod_factory(selection)
    rows = torch.arange(shape[1])
    pairs = (
        mask(torch.arange(shape[0])[:, None, None], 0, rows[None, :, None], rows[None, None, :])
        .sum()
        .item()
    )
    if length == 512:
        assert pairs == 2 * 23328
    layer = bare(
        QSACoreAttention, config(qsa_indexer_budget=budget, qsa_indexer_compress_ratio=ratio)
    )
    expected = 4 * pairs * 4 * 4 * (3 if backward else 1)
    assert (
        layer.estimate_flops(
            total_real_tokens_in_batch=2 * length,
            seqlen_squared_sum_in_batch=2 * length**2,
            include_backward=backward,
        )
        == expected
    )


@pytest.mark.parametrize("indexer_ran", [False, True])
def test_qsa_attention_adds_indexer_without_backward(indexer_ran):
    cfg = config(
        qsa_indexer_budget=2,
        qsa_indexer_compress_ratio=2,
        qsa_force_sparse=False,
        attention_output_gate=True,
    )
    core = bare(QSACoreAttention, cfg)
    indexer = bare(
        QSAIndexer, cfg, n_heads=2, kv_heads=1, head_dim=4, compress_ratio=2, block_topk=1
    )
    layer = bare(QwenSparseSelfAttention, cfg, core_attention=core, indexer=indexer)
    # Q,K,V, output and output gate projections, plus independently tested children.
    projections = 2 * 12 * (16 * 16 + 16 * 8 + 16 * 8 + 16 * 16 + 16 * 16)
    expected = 3 * projections + core.estimate_flops(**STATS, include_backward=True)
    if indexer_ran:
        expected += indexer.estimate_flops(**STATS)
    assert layer.estimate_flops(
        **STATS, include_backward=True, indexer_ran=indexer_ran
    ) == pytest.approx(expected)


def test_qwen_layer_and_stack_include_auxiliary_modules_once():
    cfg = TransformerConfig(num_layers=1, hidden_size=16, num_attention_heads=4)
    mix = bare(GatedResidualHyperConnection, cfg, n=2, hidden_size=16, rank=4, use_combine=True)
    final = bare(GatedResidualOutputMixer, cfg, n=2, hidden_size=16, rank=4, use_combine=False)
    ple = bare(
        PerLayerEmbedding,
        config(ple_freeze_ngram_embeddings=False),
        n=2,
        hidden_size=16,
        embed_dim=8,
        conv_kernel_size=3,
    )
    layer = bare(
        Qwen4ExpTransformerLayer,
        cfg,
        self_attention=IdentityOp(),
        cross_attention=IdentityOp(),
        mlp=IdentityOp(),
        self_attention_hyper_connection=mix,
        mlp_hyper_connection=mix,
        per_layer_embedding=ple,
    )
    stack = bare(
        Qwen4ExpHybridStack,
        cfg,
        layers=torch.nn.ModuleList([layer]),
        post_process=True,
        post_layer_norm=True,
        final_norm=final,
    )
    expected = (
        2 * mix.estimate_flops(**STATS)
        + ple.estimate_flops(**STATS)
        + final.estimate_flops(**STATS)
    )
    assert stack.estimate_flops(**STATS) == expected
    stack.post_process = False
    assert stack.estimate_flops(**STATS) == expected - final.estimate_flops(**STATS)


def model_config(family):
    """Build tiny configurations covering each family's decoder components."""
    if family == "kimi":
        from megatron.bridge.models.kimi.kimi_k3.kimi_k3_bridge import KimiK3Bridge
        from tests.unit_tests.bridge.kimi.test_kimi_k3_round_trip import _toy_config

        return KimiK3Bridge().hf_config_to_model_config(_toy_config())
    if family == "inkling":
        from megatron.bridge.models.inkling.inkling2 import Inkling2Bridge, Inkling2Config
        from tests.unit_tests.bridge.inkling.test_inkling2_bridge import TEXT

        text = dict(
            TEXT,
            num_hidden_layers=2,
            local_layer_ids=[0],
            n_routed_experts=2,
            num_experts_per_tok=1,
        )
        hf = Inkling2Config.from_dict(
            dict(
                text_config=text,
                vision_config={"text_hidden_size": text["hidden_size"]},
                architectures=["Inkling2ForConditionalGeneration"],
            )
        )
        hf.vision_config = None  # Exercise the decoder-only builder.
        return Inkling2Bridge().hf_config_to_model_config(hf)
    from megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_bridge import Qwen4ExpTextBridge
    from tests.unit_tests.bridge.qwen.test_qwen4_exp_bridge import _text_config_dict

    values = _text_config_dict(2)
    values.update(
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        hc_count=2,
        hc_lowrank=8,
        indexer_budget=8,
        indexer_compress_ratio=2,
        indexer_head_dim=16,
        indexer_n_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        max_position_embeddings=64,
        moe_intermediate_size=32,
        mtp_num_hidden_layers=0,
        ngram_vocab_size_base=128,
        num_experts=2,
        num_experts_per_tok=1,
        ple_embed_dim=64,
        heads_per_ngram=1,
        ple_layer_ids=[1],
        shared_expert_intermediate_size=32,
        split_ngram_parts=1,
        vocab_size=128,
        bos_token_id=1,
        eos_token_id=1,
        layer_types=["linear_attention", "qwen_sparse_attention"],
        rope_parameters=dict(rope_type="default", rope_theta=10000, partial_rotary_factor=1.0),
        torch_dtype="bfloat16",
    )
    return Qwen4ExpTextBridge().hf_config_to_model_config(PretrainedConfig(**values))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Real Bridge builders require CUDA")
@pytest.mark.parametrize("family", ["kimi", "inkling", "qwen"])
def test_real_bridge_builder_estimates_before_any_forward(family):
    """Catch missing dispatch and configuration fields on actual constructed models."""
    Utils.initialize_model_parallel(1, 1)
    try:
        model_parallel_cuda_manual_seed(123)
        cfg = model_config(family)
        cfg.seq_length = 32
        cfg.transformer.params_dtype = torch.bfloat16
        cfg.transformer.bf16 = True
        cfg.transformer.fp16 = False
        cfg.transformer.moe_token_dispatcher_type = "alltoall"
        cfg.transformer.moe_router_pre_softmax = True
        cfg.finalize()
        groups = ProcessGroupCollection.use_mpu_process_groups()
        model = cfg.get_builder_cls()(cfg).build_model(groups)
        stats = dict(total_real_tokens_in_batch=32, seqlen_squared_sum_in_batch=1024)
        forward = model.estimate_flops(**stats)
        training = model.estimate_flops(**stats, include_backward=True)
        assert 0 < forward < training < float("inf")
        # Estimates must be repeatable without running forward or allocating activations.
        assert model.estimate_flops(**stats, include_backward=True) == training
        assert (
            model.estimate_flops(total_real_tokens_in_batch=0, seqlen_squared_sum_in_batch=0) == 0
        )
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("ple_dim", [0, 4])
@pytest.mark.parametrize("backward", [False, True])
def test_gemma_dense_layer_includes_ple_projections(ple_dim, backward):
    cfg = TransformerConfig(num_layers=1, hidden_size=16, num_attention_heads=4)
    cfg.per_layer_embed_dim = ple_dim
    mlp = bare(MLP, cfg, _fc1_dims=(16, 32), _fc2_dims=(32, 16))
    layer = bare(
        Gemma4DenseTransformerLayer,
        cfg,
        self_attention=IdentityOp(),
        cross_attention=IdentityOp(),
        mlp=mlp,
        per_layer_input_gate=torch.nn.Identity() if ple_dim else None,
    )
    expected = 2 * 12 * (1024 + 2 * 16 * ple_dim)
    assert layer.estimate_flops(**STATS, include_backward=backward) == expected * (
        3 if backward else 1
    )
