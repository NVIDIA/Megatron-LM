# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""FLOP estimates compose actual children without constructing CUDA model state."""

import pytest
import torch

from megatron.core.models.hybrid.hybrid_block import HybridStack
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.models.hybrid.layers.hybrid_hyper_connection import HyperConnectionHybridLayer
from megatron.core.models.hybrid.layers.utils import Symbols, create_layer_config
from megatron.core.models.hybrid.shortcut_block import ShortcutMoEBlock
from megatron.core.ssm.gated_delta_net.kda import KimiDeltaAttention
from megatron.core.ssm.kda_layer_config import KDALayerConfig
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.mlp import MLP
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.multi_latent_attention import MLASelfAttention
from megatron.core.transformer.multi_token_prediction import (
    MultiTokenPredictionBlock,
    MultiTokenPredictionLayer,
)
from megatron.core.transformer.transformer_config import MLATransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer
from tests.unit_tests.models.hybrid.external_layer import ExternalGainConfig, ExternalGainLayer

BATCH_STATS = dict(total_real_tokens_in_batch=7, seqlen_squared_sum_in_batch=25)


def _config(**kwargs):
    return ExternalGainConfig(num_layers=3, hidden_size=16, num_attention_heads=2, **kwargs)


def _bare(module_type, config, **attributes):
    module = module_type.__new__(module_type)
    MegatronModule.__init__(module, config)
    for name, value in attributes.items():
        setattr(module, name, value)
    return module


def _mlp(config):
    hidden, ffn = config.hidden_size, config.ffn_hidden_size
    fc1_width = 2 * ffn if config.gated_linear_unit else ffn
    return _bare(MLP, config, _fc1_dims=(hidden, fc1_width), _fc2_dims=(ffn, hidden))


def _stack(config, layers):
    return _bare(HybridStack, config, layers=torch.nn.ModuleList(layers))


def _model(config, layers, *, mtp=None, post_process=True):
    return _bare(
        HybridModel,
        config,
        decoder=_stack(config, layers),
        mtp=mtp,
        mtp_process=mtp is not None,
        post_process=post_process,
        vocab_size=32,
        share_embeddings_and_output_weights=False,
        output_layer=torch.nn.Linear(config.hidden_size, 32, bias=False, device="meta"),
    )


@pytest.mark.parametrize("shared_weights", [False, True])
@pytest.mark.parametrize("include_backward,expected", [(False, 66_304), (True, 199_296)])
def test_mtp_counts_executions_and_output_heads(shared_weights, include_backward, expected):
    config = _config(ffn_hidden_size=64, mtp_num_layers=2, mtp_use_repeated_layer=shared_weights)
    decoder = [_bare(ExternalGainLayer, config), _mlp(config), _bare(ExternalGainLayer, config)]
    mtp_layers = [
        _bare(
            MultiTokenPredictionLayer,
            config,
            mtp_model_layer=_stack(config, [_bare(ExternalGainLayer, config)]),
        )
        for _ in range(1 if shared_weights else 2)
    ]
    mtp = _bare(
        MultiTokenPredictionBlock,
        config,
        layers=torch.nn.ModuleList(mtp_layers),
        mtp_use_repeated_layer=shared_weights,
    )
    # T=7: four gain executions=448, FFN=28672, MTP=15680, three heads=21504.
    model = _model(config, decoder, mtp=mtp)
    assert model.estimate_flops(**BATCH_STATS, include_backward=include_backward) == expected


@pytest.mark.parametrize(
    "ce,kl,training,compute_mtp_loss,detach_heads,forward_heads,training_matmuls",
    [
        (0, 0, True, True, False, 1, 3),
        (0, 1, True, True, False, 4, 10),
        (1, 1, True, True, True, 4, 8),
        (1, 1, True, False, False, 1, 3),
        (1, 1, False, True, False, 3, 9),
        (0, 1, False, True, False, 1, 3),
    ],
)
def test_mtp_counts_active_objectives(
    ce, kl, training, compute_mtp_loss, detach_heads, forward_heads, training_matmuls
):
    config = _config(
        ffn_hidden_size=32,
        mtp_num_layers=2,
        mtp_ce_loss_weight=ce,
        mtp_kl_loss_weight=kl,
        mtp_detach_heads=detach_heads,
    )
    model = _model(config, [], mtp=_stack(config, [_mlp(config)]))
    model.train(training)
    # One FFN for the MTP block and one matmul per vocabulary projection/gradient.
    mtp_forward = 14_336 if compute_mtp_loss else 0
    for backward, matmuls in [(False, forward_heads), (True, training_matmuls)]:
        mtp_backward = backward and (training or ce > 0)
        expected = (3 if mtp_backward else 1) * mtp_forward + matmuls * 7168
        assert (
            model.estimate_flops(
                **BATCH_STATS, include_backward=backward, compute_mtp_loss=compute_mtp_loss
            )
            == expected
        )


@pytest.mark.parametrize(
    "compute_mtp_loss,has_mtp_targets,mtp_flops,head_matmuls",
    [(False, True, 0, 1), (True, True, 3 * 14_336, 5), (True, False, 14_336, 1)],
)
def test_frozen_backbone_counts_only_mtp_gradients(
    compute_mtp_loss, has_mtp_targets, mtp_flops, head_matmuls
):
    config = _config(
        ffn_hidden_size=32, mtp_num_layers=1, freeze_base_model_for_mtp=True, mtp_kl_loss_weight=1
    )
    model = _model(config, [_mlp(config)], mtp=_stack(config, [_mlp(config)]))
    model.output_layer.requires_grad_(False)
    # With targets, main and student heads propagate gradients and the KL teacher runs once.
    # Without targets, the MTP block runs forward and its output is discarded.
    expected = 14_336 + mtp_flops + head_matmuls * 7168
    assert (
        model.estimate_flops(
            **BATCH_STATS,
            include_backward=True,
            compute_mtp_loss=compute_mtp_loss,
            has_mtp_targets=has_mtp_targets,
        )
        == expected
    )


@pytest.mark.parametrize(
    "training,forward_grad_enabled,backward,expected",
    [
        (True, None, False, 1),
        (True, False, False, 0),
        (True, None, True, 2),
        (False, None, False, 0),
        (False, True, False, 2),
    ],
)
def test_mode_reaches_custom_layers_in_decoder_and_mtp(
    training, forward_grad_enabled, backward, expected
):
    class GradDependentLayer(MegatronModule):
        def estimate_flops(self, *, forward_grad_enabled, include_backward, **batch_stats):
            return int(forward_grad_enabled) + int(include_backward)

    config = _config(mtp_num_layers=1, freeze_base_model_for_mtp=True)
    model = _model(
        config,
        [_bare(GradDependentLayer, config)],
        mtp=_stack(config, [_bare(GradDependentLayer, config)]),
        post_process=False,
    ).train(training)
    for ambient_grad_enabled in (False, True):
        with torch.set_grad_enabled(ambient_grad_enabled):
            assert (
                model.estimate_flops(
                    **BATCH_STATS,
                    include_backward=backward,
                    forward_grad_enabled=forward_grad_enabled,
                )
                == expected
            )


def test_last_token_projection_preserves_decoder_flops():
    config = _config(ffn_hidden_size=32)
    model = _model(config, [_mlp(config)]).eval()
    # The FFN processes all 2,048 prompt tokens; a single last row reaches the main head.
    decoder = 4 * 2048 * 16 * 32
    head = 2 * 1 * 16 * 32
    assert (
        model.estimate_flops(
            total_real_tokens_in_batch=2048,
            seqlen_squared_sum_in_batch=2048**2,
            num_output_tokens=1,
        )
        == decoder + head
    )


@pytest.mark.parametrize("include_backward", [False, True])
def test_mtp_counts_each_mhc_hidden_stream(include_backward):
    config = _config(enable_mhc_connections=True, mhc_num_residual_streams=4)
    layer = _bare(MultiTokenPredictionLayer, config, mtp_model_layer=IdentityOp())
    # Four hidden streams plus one embedding projection. Norms also include the final output.
    forward = 2 * 7 * (5 * 16**2 + 6 * 16)
    assert (
        layer.estimate_flops(**BATCH_STATS, include_backward=include_backward)
        == (3 if include_backward else 1) * forward
    )


@pytest.mark.parametrize("include_backward,expected", [(False, 28_896), (True, 86_880)])
def test_nested_custom_children_and_wrappers_count_once(include_backward, expected):
    class ForwardingGainLayer(ExternalGainLayer):
        def estimate_flops(self, **kwargs):
            return super().estimate_flops(**kwargs)

    config = _config(ffn_hidden_size=64)
    transformer = _bare(
        TransformerLayer,
        config,
        self_attention=_bare(ForwardingGainLayer, config),
        cross_attention=IdentityOp(),
        mlp=_mlp(config),
    )
    wrapped = _bare(HyperConnectionHybridLayer, config, inner_layer=transformer)
    shortcut = _bare(
        ShortcutMoEBlock, config, compute_layer=wrapped, moe_layer=_bare(ExternalGainLayer, config)
    )
    model = _model(config, [shortcut], post_process=False)
    # Two gain executions plus one FFN, with no output head on this stage.
    assert model.estimate_flops(**BATCH_STATS, include_backward=include_backward) == expected


@pytest.mark.parametrize("include_backward,expected", [(False, 39_536), (True, 118_704)])
def test_mixed_ffn_widths_use_actual_child_configs(include_backward, expected):
    config = _config()
    narrow = _mlp(_config(ffn_hidden_size=24))
    wide = _mlp(_config(ffn_hidden_size=48))
    model = _model(config, [narrow, wide, _bare(ExternalGainLayer, config)])
    assert model.estimate_flops(**BATCH_STATS, include_backward=include_backward) == expected


@pytest.mark.parametrize(
    "two_stage_gates,include_backward,expected",
    [(False, False, 14_000), (False, True, 42_000), (True, False, 13_104), (True, True, 39_312)],
)
def test_kda_gate_projections_in_model_estimate(two_stage_gates, include_backward, expected):
    config = KDALayerConfig(
        num_layers=1,
        hidden_size=16,
        num_attention_heads=2,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        linear_conv_kernel_dim=3,
        kda_two_stage_gates=two_stage_gates,
    )
    layer = _bare(
        TransformerLayer,
        config,
        self_attention=_bare(KimiDeltaAttention, config),
        cross_attention=IdentityOp(),
        mlp=IdentityOp(),
    )
    model = _model(config, [layer], post_process=False)
    # MACs per token: QKV 384, beta 32, convolution 72, recurrence 128, output 128.
    # Direct gates add 256 MACs; the two 16 -> 4 -> 8 gates add 192.
    assert model.estimate_flops(**BATCH_STATS, include_backward=include_backward) == expected


@pytest.mark.parametrize("stack_attention_variant", [None, "dsa"])
@pytest.mark.parametrize("include_backward,expected", [(False, 3024), (True, 9072)])
def test_mla_layer_counts_dense_attention(stack_attention_variant, include_backward, expected):
    """A '+' layer is dense MLA, also when a D layer makes the stack's attention variant DSA."""
    stack_config = MLATransformerConfig(
        num_layers=2,
        hidden_size=8,
        num_attention_heads=2,
        num_query_groups=2,
        ffn_hidden_size=16,
        multi_latent_attention=True,
        q_lora_rank=3,
        kv_lora_rank=4,
        qk_head_dim=2,
        qk_pos_emb_head_dim=2,
        v_head_dim=3,
        apply_rope_fusion=False,
        add_bias_linear=False,
        experimental_attention_variant=stack_attention_variant,
        dsa_indexer_n_heads=2,
        dsa_indexer_head_dim=4,
        dsa_indexer_topk=1,
    )
    # HybridStack builds each '+' layer from its own config.
    config = create_layer_config(stack_config, Symbols.MLA)
    attention = _bare(MLASelfAttention, config, core_attention=IdentityOp())
    layer = _bare(
        TransformerLayer,
        config,
        self_attention=attention,
        cross_attention=IdentityOp(),
        mlp=IdentityOp(),
    )
    model = _model(config, [layer], post_process=False)
    # MACs per token: Q LoRA 51, KV LoRA 76, RoPE key 16, output 48. Causal attention adds
    # 2 heads * (4 + 3) per squared sequence length. Top-k 1 would make sparse DSA smaller.
    assert model.estimate_flops(**BATCH_STATS, include_backward=include_backward) == expected


@pytest.mark.parametrize(
    "post_process,include_backward,expected",
    [(False, False, 0), (False, True, 0), (True, False, 7168), (True, True, 21_504)],
)
def test_empty_stages_count_only_local_heads(post_process, include_backward, expected):
    config = _config(mtp_num_layers=2)
    # Global MTP depth does not create work on chunks without an MTP block.
    model = _model(config, [], post_process=post_process)
    assert model.estimate_flops(**BATCH_STATS, include_backward=include_backward) == expected


def test_missing_layer_hook_fails_explicitly():
    config = _config()
    model = _model(config, [_bare(MegatronModule, config)])
    with pytest.raises(NotImplementedError):
        model.estimate_flops(**BATCH_STATS)
