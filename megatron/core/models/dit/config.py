# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Configuration for a packed, single-stream audio/video diffusion transformer."""

import math
from dataclasses import dataclass, fields


def validate_dit_activation_config(config):
    """Validate DiT activation recomputation and CPU offloading settings."""
    if config.cpu_offloading or config.fine_grained_activation_offloading:
        raise ValueError("DiT does not support CPU activation offloading")
    if config.recompute_granularity is None:
        if config.recompute_method is not None or config.recompute_num_layers is not None:
            raise ValueError("DiT recompute_method/num_layers require full recomputation")
    elif (
        config.recompute_granularity != "full"
        or config.recompute_method != "uniform"
        or config.recompute_num_layers != 1
    ):
        raise ValueError(
            "DiT supports recompute_granularity='full', recompute_method='uniform', "
            "recompute_num_layers=1 only"
        )


@dataclass(frozen=True)
class DiTDataLayout:
    """Modality tags, rotary coordinates and keyframe conditioning for packed media.

    Dataset readers own codec geometry. Audio rows are channel-major; each
    sample supplies its mono/stereo channel count to the packer.
    """

    rope_frame_rescale: float
    rope_frames_per_latent: tuple[int, ...]
    rope_spatial_scale: float
    audio_rope_step: float
    keyframe_timestep: float
    video_tag: int = 0
    text_tag: int = 1
    audio_tag: int = 2

    def __post_init__(self):
        """Reject invalid rotary coordinates, tags and conditioning metadata."""
        object.__setattr__(self, "rope_frames_per_latent", tuple(self.rope_frames_per_latent))
        for name in ("rope_frame_rescale", "rope_spatial_scale", "audio_rope_step"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not self.rope_frames_per_latent or any(
            type(value) is not int or value < 1 for value in self.rope_frames_per_latent
        ):
            raise ValueError("rope_frames_per_latent must contain positive integers")
        tags = (self.video_tag, self.text_tag, self.audio_tag)
        if any(type(tag) is not int or tag < 0 for tag in tags) or len(set(tags)) != len(tags):
            raise ValueError("Modality tags must be distinct nonnegative integers")
        if not 0 <= self.keyframe_timestep <= 1:
            raise ValueError("keyframe_timestep must be in [0, 1]")


@dataclass(frozen=True)
class DiTConfig:
    """DiT-specific dimensions and layout, independent of component specifications.

    Shared transformer dimensions and runtime settings belong to TransformerConfig.
    This configuration describes the supported single-stream audio/video model,
    with an optional text refiner and per-modality adaptive normalization.
    """

    num_refiner_layers: int
    in_channels: int
    audio_in_channels: int
    patch_size: tuple[int, int, int]
    text_dim: int
    freq_dim: int
    time_embed_hidden_dim: int
    time_embed_dim: int
    rope_dims: tuple[int, int, int]
    """Actual rotating channels for the time, height and width axes.

    Zero disables an axis. The total may equal the full head width and must not
    exceed TransformerConfig.kv_channels, as checked by runtime validation.
    """
    modality_count: int
    data_layout: DiTDataLayout
    rope_theta: float = 10000.0
    qk_norm_eps: float = 1e-5
    final_norm_eps: float = 1e-5

    def __post_init__(self):
        """Reject inconsistent architecture dimensions before constructing parameters."""
        object.__setattr__(self, "patch_size", tuple(self.patch_size))
        object.__setattr__(self, "rope_dims", tuple(self.rope_dims))
        if len(self.rope_dims) != 3 or any(
            type(dim) is not int or dim < 0 or dim % 2 for dim in self.rope_dims
        ):
            raise ValueError("rope_dims must contain three nonnegative even integers")
        dimensions = (
            "in_channels",
            "audio_in_channels",
            "text_dim",
            "freq_dim",
            "time_embed_hidden_dim",
            "time_embed_dim",
            "modality_count",
        )
        for name in dimensions:
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.num_refiner_layers, int) or self.num_refiner_layers < 0:
            raise ValueError("num_refiner_layers must be a non-negative integer")
        if len(self.patch_size) != 3 or any(
            not isinstance(x, int) or x < 1 for x in self.patch_size
        ):
            raise ValueError("patch_size must contain three positive integers")
        if not isinstance(self.data_layout, DiTDataLayout):
            raise ValueError("data_layout must be a DiTDataLayout")
        if (
            max(self.data_layout.video_tag, self.data_layout.text_tag, self.data_layout.audio_tag)
            >= self.modality_count
        ):
            raise ValueError("All data modality tags must index the modulation table")
        if self.freq_dim % 2:
            raise ValueError("freq_dim must be even")
        if self.rope_theta <= 0 or min(self.qk_norm_eps, self.final_norm_eps) <= 0:
            raise ValueError("Rotary base and normalization epsilons must be positive")

    @property
    def video_patch_dim(self) -> int:
        """Number of latent channels in one video patch."""
        return self.in_channels * math.prod(self.patch_size)

    @classmethod
    def from_dict(cls, values):
        """Read a complete architecture and its serialized data layout."""
        names = {field.name for field in fields(cls)}
        kwargs = {name: value for name, value in values.items() if name in names}
        if "patch_size" in kwargs:
            kwargs["patch_size"] = tuple(kwargs["patch_size"])
        if isinstance(kwargs.get("data_layout"), dict):
            layout = dict(kwargs["data_layout"])
            layout["rope_frames_per_latent"] = tuple(layout["rope_frames_per_latent"])
            kwargs["data_layout"] = DiTDataLayout(**layout)
        return cls(**kwargs)

    def validate_transformer_config(self, config):
        """Require the exact architecture and supported FSDP/context-parallel layout."""
        for name in (
            "num_layers",
            "hidden_size",
            "num_attention_heads",
            "kv_channels",
            "ffn_hidden_size",
        ):
            value = getattr(config, name)
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"TransformerConfig.{name} must be a positive integer")
        if sum(self.rope_dims) > config.kv_channels:
            raise ValueError("Rotary width sum(rope_dims) exceeds TransformerConfig.kv_channels")
        if config.layernorm_epsilon <= 0:
            raise ValueError("TransformerConfig.layernorm_epsilon must be positive")
        for name in (
            "tensor_model_parallel_size",
            "pipeline_model_parallel_size",
            "expert_model_parallel_size",
            "gtp_weight_remat_size",
        ):
            if getattr(config, name) != 1:
                raise ValueError(f"DiT currently requires {name}=1")
        if type(config.context_parallel_size) is not int or config.context_parallel_size < 1:
            raise ValueError("DiT context_parallel_size must be a positive integer")
        if config.dynamic_context_parallel:
            raise ValueError("DiT does not support dynamic context parallelism")
        if config.context_parallel_size > 1:
            if config.transformer_impl != "transformer_engine" or not config.bf16:
                raise ValueError(
                    "DiT context_parallel_size > 1 requires Transformer Engine and BF16"
                )
            if config.attention_cp_layout != "zigzag":
                raise ValueError("DiT context parallelism requires zigzag attention layout")
            comm_types = config.cp_comm_type
            if not isinstance(comm_types, list):
                comm_types = [comm_types]
            if any(kind not in (None, "p2p") for kind in comm_types):
                raise ValueError("DiT context parallelism currently supports p2p only")
        if config.virtual_pipeline_model_parallel_size is not None:
            raise ValueError("DiT does not support virtual pipeline parallelism")
        if config.sequence_parallel or config.num_moe_experts is not None:
            raise ValueError("DiT requires dense, non-sequence-parallel layers")
        if config.num_query_groups != config.num_attention_heads:
            raise ValueError("DiT uses ordinary multi-head attention, not grouped-query attention")
        if config.hidden_dropout or config.attention_dropout:
            raise ValueError("DiT requires hidden_dropout=attention_dropout=0")
        if config.fp16 or config.fp8 is not None or config.fp4 is not None:
            raise ValueError("DiT supports FP32 or BF16 compute, not FP16/FP8/FP4")
        if config.cuda_graph_impl != "none":
            raise ValueError("DiT currently supports eager execution (cuda_graph_impl=none)")
        validate_dit_activation_config(config)
        if config.transformer_impl not in ("local", "transformer_engine"):
            raise ValueError("DiT requires local or transformer_engine implementation")
