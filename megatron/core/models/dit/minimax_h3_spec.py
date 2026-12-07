# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""MiniMax H3 defaults and specifications for the shared DiT implementation.

Architecture/arithmetic reference:
The reference derives from diffusers 0.42.1 MiniMaxH3Transformer3DModel.
"""

import torch
from torch import nn

from megatron.core.transformer.spec_utils import ModuleSpec, build_module

from .config import DiTConfig, DiTDataLayout
from .layers import (
    AdaLNModulation,
    AdaLNOutput,
    DiTAttention,
    DiTFeedForward,
    RotaryEmbedding3D,
    TimestepEmbedding,
)
from .model import DiTModel, DiTModelSubmodules
from .transformer_layer import DiTTransformerLayer, DiTTransformerLayerSubmodules

MINIMAX_H3_DATA_LAYOUT = DiTDataLayout(
    rope_frame_rescale=5 / 3,
    rope_frames_per_latent=(1, 4, 4, 4, 4),
    rope_spatial_scale=32,
    audio_rope_step=1.0,
    keyframe_timestep=0.999,
)
"""Fixed positional and keyframe-conditioning conventions of the released H3 model."""


def get_minimax_h3_config(**overrides):
    """Return released H3-specific dimensions and data layout with explicit overrides."""
    defaults = {
        "num_refiner_layers": 2,
        "in_channels": 24,
        "audio_in_channels": 32,
        "patch_size": (1, 2, 2),
        "text_dim": 5120,
        "freq_dim": 256,
        "time_embed_hidden_dim": 5376,
        "time_embed_dim": 2688,
        "rope_dims": (32, 32, 32),
        "rope_theta": 10000.0,
        "qk_norm_eps": 1e-5,
        "final_norm_eps": 1e-5,
        "modality_count": 3,
        "data_layout": MINIMAX_H3_DATA_LAYOUT,
    }
    unknown = overrides.keys() - defaults.keys()
    if unknown:
        raise TypeError(f"Unknown MiniMax H3 configuration fields: {sorted(unknown)}")
    return DiTConfig.from_dict(defaults | overrides)


def get_minimax_h3_spec(model_config):
    """Return the H3 ModuleSpec from an already resolved training model config.

    The CLI reads this factory's metainfo while resolving configuration; it
    calls the factory only later, during model construction.
    """
    return get_minimax_h3_model_spec(model_config.transformer, model_config.dit)


def _config_from_args(args, transformer):
    """Resolve this specification's architecture fields from the native parser."""
    required = ("dit_num_refiner_layers", "dit_freq_dim", "dit_time_embed_dim", "dit_rope_dims")
    missing = [name.replace("_", "-") for name in required if getattr(args, name) is None]
    if missing:
        raise ValueError("This DiT specification requires: " + ", ".join("--" + n for n in missing))
    return DiTConfig(
        num_refiner_layers=args.dit_num_refiner_layers,
        in_channels=args.dit_in_channels,
        audio_in_channels=args.dit_audio_in_channels,
        text_dim=args.dit_text_dim,
        patch_size=tuple(args.dit_patch_size),
        freq_dim=args.dit_freq_dim,
        time_embed_hidden_dim=(
            transformer.hidden_size
            if args.dit_time_embed_hidden_dim is None
            else args.dit_time_embed_hidden_dim
        ),
        time_embed_dim=args.dit_time_embed_dim,
        rope_dims=tuple(args.dit_rope_dims),
        modality_count=3,
        data_layout=MINIMAX_H3_DATA_LAYOUT,
        rope_theta=args.rotary_base,
        qk_norm_eps=transformer.layernorm_epsilon,
        final_norm_eps=transformer.layernorm_epsilon,
    )


def _batch_flops(transformer, dit_config, batch):
    from .flops import dit_sample_flops

    return sum(dit_sample_flops(transformer, dit_config, *counts) for counts in batch.token_counts)


from .batch import prepare_dit_batch

get_minimax_h3_spec.metainfo = {
    "data_layout": MINIMAX_H3_DATA_LAYOUT,
    "config_factory": _config_from_args,
    "prepare_batch": prepare_dit_batch,
    "flops": _batch_flops,
    "cache_profile": None,
}


def get_minimax_h3_layer_spec(config, dit_config, *, modulated=True):
    """Select H3 attention, affine RMSNorm, SwiGLU and optional six-table AdaLN."""
    if config.normalization != "RMSNorm":
        raise ValueError("MiniMax H3 requires normalization='RMSNorm'")
    norm = ModuleSpec(
        module=nn.RMSNorm,
        params={
            "normalized_shape": config.hidden_size,
            "eps": config.layernorm_epsilon,
            "dtype": config.params_dtype,
        },
    )
    return ModuleSpec(
        module=DiTTransformerLayer,
        submodules=DiTTransformerLayerSubmodules(
            norm1=norm,
            attention=ModuleSpec(module=DiTAttention, params={"dit_config": dit_config}),
            norm2=norm,
            mlp=ModuleSpec(module=DiTFeedForward),
            modulation=(
                ModuleSpec(module=AdaLNModulation, params={"dit_config": dit_config})
                if modulated
                else None
            ),
        ),
    )


def get_minimax_h3_model_spec(config, dit_config):
    """Select H3 model components and its FP32 input/time/output boundaries."""
    c = dit_config

    def projection(input_size, output_size, dtype):
        """Specify a biased dense projection without allocating parameters."""
        return ModuleSpec(
            module=nn.Linear,
            params={"in_features": input_size, "out_features": output_size, "dtype": dtype},
        )

    return ModuleSpec(
        module=DiTModel,
        metainfo={**get_minimax_h3_spec.metainfo, "data_layout": c.data_layout},
        params={
            "dit_config": c,
            "keep_in_fp32_modules": (
                "proj_in",
                "audio_proj_in",
                "time_embedder",
                "proj_out",
                "audio_proj_out",
            ),
        },
        submodules=DiTModelSubmodules(
            proj_in=projection(c.video_patch_dim, config.hidden_size, torch.float32),
            audio_proj_in=projection(c.audio_in_channels, config.hidden_size, torch.float32),
            context_embedder=projection(c.text_dim, config.hidden_size, config.params_dtype),
            time_embedder=ModuleSpec(
                module=TimestepEmbedding,
                params={
                    "freq_dim": c.freq_dim,
                    "hidden_dim": c.time_embed_hidden_dim,
                    "output_dim": c.time_embed_dim,
                    "dtype": torch.float32,
                },
            ),
            rope=ModuleSpec(
                module=RotaryEmbedding3D, params={"rope_dims": c.rope_dims, "theta": c.rope_theta}
            ),
            refiner_layer=get_minimax_h3_layer_spec(config, c, modulated=False),
            refiner_norm=ModuleSpec(
                module=nn.RMSNorm,
                params={
                    "normalized_shape": config.hidden_size,
                    "eps": c.final_norm_eps,
                    "dtype": config.params_dtype,
                },
            ),
            transformer_layer=get_minimax_h3_layer_spec(config, c),
            norm_out=ModuleSpec(module=AdaLNOutput, params={"dit_config": c}),
            proj_out=projection(config.hidden_size, c.video_patch_dim, torch.float32),
            audio_proj_out=projection(config.hidden_size, c.audio_in_channels, torch.float32),
        ),
    )


def build_minimax_h3_model(config, dit_config, pg_collection=None, **kwargs):
    """Build the shared DiT model from the H3 specification."""
    return build_module(
        get_minimax_h3_model_spec(config, dit_config),
        config=config,
        pg_collection=pg_collection,
        **kwargs,
    )
