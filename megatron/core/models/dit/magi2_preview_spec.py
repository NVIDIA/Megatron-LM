# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""MAGI-2 Preview main-transformer specification.

Architecture reference: SandAI-org/MAGI-2-preview revision
f68a0f9bbccbea56e0177a9bd912abc3b18ffe61. Runtime dimensions remain explicit
native TransformerConfig values; this factory does not silently replace them.
"""

from megatron.core.transformer.spec_utils import ModuleSpec, build_module

from .multistream_model import MultiStreamDiTConfig, MultiStreamDiTModel


def get_magi2_preview_config(**overrides):
    """Return released main-model extras, permitting explicit proxy dimensions."""
    return MultiStreamDiTConfig(**overrides)


def _config_from_args(args, transformer):
    """Resolve the released topology with native MoE dimensions for full/proxy runs."""
    if transformer.num_layers < 5:
        raise ValueError("MAGI-2 Preview requires at least five layers to include latent MoE")
    return MultiStreamDiTConfig(
        in_channels=args.dit_in_channels,
        audio_in_channels=args.dit_audio_in_channels,
        text_dim=args.dit_text_dim,
        patch_size=tuple(args.dit_patch_size),
        modality_layers=(0, 1, transformer.num_layers - 2, transformer.num_layers - 1),
        moe_head_parallel_size=getattr(args, "dit_moe_head_parallel_size", 1),
        moe_layers=tuple(range(2, transformer.num_layers - 2)),
        num_experts=transformer.num_moe_experts,
        top_k=transformer.moe_router_topk,
        expert_intermediate_size=transformer.moe_ffn_hidden_size,
        shared_expert_intermediate_size=transformer.moe_ffn_hidden_size,
        modality_expert_intermediate_size=transformer.moe_ffn_hidden_size,
    )


def _prepare_batch(samples, dit_config, *, noise_config, seed=0):
    """Select the main model's nine-coordinate, per-token-timestep cache contract."""
    from .multimodal_batch import prepare_multistream_batch

    return prepare_multistream_batch(samples, dit_config, noise_config=noise_config, seed=seed)


def _batch_flops(transformer, dit, batch):
    """Count active GEMM/attention forward+backward work, excluding recomputation.

    All routed experts are stored, but only top-k experts per latent head are
    evaluated. Routing projection, shared experts and mHC GEMMs are included.
    Elementwise normalization, sorting and Sinkhorn operations are excluded.
    """
    h, a = transformer.hidden_size, transformer.num_attention_heads * transformer.kv_channels
    kv = transformer.num_query_groups * transformer.kv_channels
    latent = dit.moe_hidden_size or h
    streams = dit.num_streams
    total = 0
    for text, video, audio in batch.token_counts:
        rows = text + video + audio
        # Inputs have no gradient; each adapter needs forward and weight-gradient GEMMs.
        input_forward = (
            2
            * streams
            * h
            * (text * dit.text_dim + video * dit.video_patch_dim + audio * dit.audio_in_channels)
        )
        output_forward = (
            2 * streams * h * (video * dit.video_patch_dim + audio * dit.audio_in_channels)
        )
        attention = 2 * rows * h * (2 * a + 2 * kv + transformer.num_attention_heads)
        attention += 4 * rows * rows * a
        # Two mHC coefficient projections and their pre/residual/post contractions.
        mixing = 4 * rows * streams * h * (2 * streams + streams * streams)
        mixing += 4 * rows * h * (streams * streams + 2 * streams)
        for layer in range(transformer.num_layers):
            if layer in dit.moe_layers:
                feedforward = 2 * rows * latent * dit.num_experts
                feedforward += 6 * rows * latent * dit.top_k * dit.expert_intermediate_size
                feedforward += 4 * rows * h * latent
                feedforward += (
                    6
                    * rows
                    * h
                    * (dit.shared_expert_intermediate_size + dit.modality_expert_intermediate_size)
                )
            else:
                feedforward = 6 * rows * h * transformer.ffn_hidden_size
            total += 3 * (attention + feedforward + mixing)
        total += 2 * input_forward + 3 * output_forward
    return float(total)


def get_magi2_preview_spec(model_config):
    """Build the native ModuleSpec only after typed configuration is resolved."""
    return get_magi2_preview_model_spec(model_config.transformer, model_config.dit)


get_magi2_preview_spec.metainfo = {
    "config_factory": _config_from_args,
    "prepare_batch": _prepare_batch,
    "flops": _batch_flops,
    "cache_profile": "wan22_preview",
}


def get_magi2_preview_model_spec(config, dit_config):
    """Bind the complete trainable main model while preserving its checkpoint names."""
    dit_config.validate_transformer_config(config)
    return ModuleSpec(
        module=MultiStreamDiTModel,
        params={"dit_config": dit_config},
        metainfo=dict(get_magi2_preview_spec.metainfo),
    )


def build_magi2_preview_model(config, dit_config, pg_collection=None, **kwargs):
    """Construct the main model for native training, checkpoint tools or parity tests."""
    return build_module(
        get_magi2_preview_model_spec(config, dit_config),
        config=config,
        pg_collection=pg_collection,
        **kwargs,
    )
