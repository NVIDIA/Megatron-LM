# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Configuration dataclass for MemT-1.0-Pro memory-native training."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

VALID_GDN_VERSIONS: tuple[str, ...] = ("stable_gdn2", "gdn2")
VALID_HEAD_MODES: tuple[str, ...] = ("mha", "gqa")
VALID_QKV_PROJECTIONS: tuple[str, ...] = ("dense_v1",)
VALID_FUSION_MODES: tuple[str, ...] = ("attn_gate_mem_norm", "learnable_gate")
VALID_UPDATE_MODES: tuple[str, ...] = ("token",)
VALID_COMMIT_POLICIES: tuple[str, ...] = ("fixed_tokens_v1",)
VALID_TAIL_POLICIES: tuple[str, ...] = ("commit", "drop")
VALID_KERNEL_BACKENDS: tuple[str, ...] = ("auto", "triton", "reference")
VALID_TRITON_PRECISIONS: tuple[str, ...] = ("tf32", "tf32x3", "ieee")


@dataclass
class MemTConfig:
    """Configuration for MemT-1.0-Pro native memory branches on HybridModel attention layers.

    All options default to the validated MemT-1.0-Pro recipe (``stable_gdn2`` with symmetrized
    sqrt erase/write, MHA memory heads, dense erase/write gates, rank-512 decay/output gates,
    half-life range [128, 32768], ``attn_gate_mem_norm`` fusion, and ``fixed_tokens_v1`` chunking
    with chunk size 2048 and ``tail_policy="commit"``), while ``enabled`` defaults to ``False``
    so existing models are completely unaffected unless explicitly enabled.
    """

    enabled: bool = False
    """Enable MemT-1.0-Pro memory branches on attention layers using ``memt_hybrid_stack_spec``."""

    gdn_version: Literal["stable_gdn2", "gdn2"] = "stable_gdn2"
    """GDN2 recurrence variant: ``"stable_gdn2"`` (symmetrized erase/write) or ``"gdn2"``."""

    stable_gdn2_sqrt_b: bool = True
    """For ``stable_gdn2``, scale keys by ``sqrt(sigmoid(b))`` instead of ``sigmoid(b)``."""

    head_mode: Literal["mha", "gqa"] = "mha"
    """Memory KV head geometry: ``"mha"`` matches query heads; ``"gqa"`` follows KV groups."""

    num_kv_heads: int | None = None
    """Optional explicit memory KV head count; overrides ``head_mode`` when set."""

    qkv_projection: Literal["dense_v1"] = "dense_v1"
    """Projection layout for memory Q/K/V (fused dense projection)."""

    erase_gate_rank: int = 0
    """Low-rank bottleneck for the erase gate ``b`` (``0`` means dense full-width projection)."""

    write_gate_rank: int = 0
    """Low-rank bottleneck for the write gate ``w`` (``0`` means dense full-width projection)."""

    decay_gate_rank: int = 512
    """Low-rank bottleneck for the decay gate ``f`` (``0`` means dense full-width projection)."""

    output_gate_rank: int = 512
    """Low-rank bottleneck for the output gate ``g`` (``0`` means dense full-width projection)."""

    gate_latent_norm: bool = False
    """Apply RMSNorm to low-rank gate latents before up-projection."""

    output_gate_bias: bool = False
    """Include a learnable bias on the output gate projection."""

    output_gate_bias_init: float | None = None
    """Optional constant initializer for output gate bias when ``output_gate_bias=True``."""

    output_gate_softcap_enabled: bool = True
    """Apply smooth tanh softcapping to the gated RMSNorm output gate."""

    output_gate_softcap_limit: float = 2.0
    """Positive softcap limit when ``output_gate_softcap_enabled=True``."""

    min_half_life_steps: float = 128.0
    """Minimum log-uniform half-life (in tokens) used to initialize per-channel decay biases."""

    max_half_life_steps: float = 32768.0
    """Maximum log-uniform half-life (in tokens) used to initialize per-channel decay biases."""

    min_decay_scale: float = 1.0
    """Minimum per-head decay rate multiplier at initialization."""

    max_decay_scale: float = 1.0
    """Maximum per-head decay rate multiplier at initialization."""

    fusion_mode: Literal["attn_gate_mem_norm", "learnable_gate"] = "attn_gate_mem_norm"
    """Strategy for combining memory readout with core attention output before ``linear_proj``."""

    update_mode: Literal["token"] = "token"
    """Memory recurrence update granularity."""

    commit_policy: Literal["fixed_tokens_v1"] = "fixed_tokens_v1"
    """Chunking policy defining forward/commit separation boundaries."""

    chunk_tokens: int = 2048
    """Number of tokens per committed chunk under ``fixed_tokens_v1``."""

    tail_policy: Literal["commit", "drop"] = "commit"
    """Whether a trailing chunk shorter than ``chunk_tokens`` is committed or dropped."""

    sub_chunk_tokens: int = 64
    """Internal WY recurrence sub-chunk size (power of two in [16, 64] for Triton scan)."""

    kernel_backend: Literal["auto", "triton", "reference"] = "auto"
    """Recurrence kernel backend: ``"auto"`` prefers Triton on CUDA and falls back to PyTorch."""

    triton_precision: Literal["tf32", "tf32x3", "ieee"] = "tf32"
    """Tensor-core FP32 matmul precision for the Triton WY scan kernel."""

    freeze_backbone: bool = False
    """Convenience flag indicating backbone weights should be frozen during MemT training."""

    seed_qkv_from_backbone: bool = True
    """Whether backbone Q/K/V weights should warm-start the memory Q/K/V projection rows."""

    layer_ids: tuple[int, ...] | None = None
    """Optional 0-based global layer indices where MemT attaches; ``None`` attaches to all."""

    rms_norm_eps: float = 1e-6
    """Epsilon for memory gated RMSNorm and L2 normalization."""

    def __post_init__(self) -> None:
        """Validate all MemT configuration fields and invariants."""
        if not isinstance(self.enabled, bool):
            raise TypeError(
                f"MemTConfig.enabled must be a bool, got {type(self.enabled).__name__}."
            )
        if self.gdn_version not in VALID_GDN_VERSIONS:
            raise ValueError(
                f"gdn_version must be one of {VALID_GDN_VERSIONS}, got {self.gdn_version!r}."
            )
        if not isinstance(self.stable_gdn2_sqrt_b, bool):
            raise TypeError("stable_gdn2_sqrt_b must be a bool.")
        if self.head_mode not in VALID_HEAD_MODES:
            raise ValueError(
                f"head_mode must be one of {VALID_HEAD_MODES}, got {self.head_mode!r}."
            )
        if self.num_kv_heads is not None and (
            isinstance(self.num_kv_heads, bool)
            or not isinstance(self.num_kv_heads, int)
            or self.num_kv_heads <= 0
        ):
            raise ValueError(
                f"num_kv_heads must be a positive int or None, got {self.num_kv_heads!r}."
            )
        if self.qkv_projection not in VALID_QKV_PROJECTIONS:
            raise ValueError(
                f"qkv_projection must be one of {VALID_QKV_PROJECTIONS}, "
                f"got {self.qkv_projection!r}."
            )
        for rank_name in (
            "erase_gate_rank",
            "write_gate_rank",
            "decay_gate_rank",
            "output_gate_rank",
        ):
            rank_val = getattr(self, rank_name)
            if isinstance(rank_val, bool) or not isinstance(rank_val, int) or rank_val < 0:
                raise ValueError(f"{rank_name} must be a non-negative int, got {rank_val!r}.")
        if not isinstance(self.gate_latent_norm, bool):
            raise TypeError("gate_latent_norm must be a bool.")
        if not isinstance(self.output_gate_bias, bool):
            raise TypeError("output_gate_bias must be a bool.")
        if self.output_gate_bias_init is not None:
            if not self.output_gate_bias:
                raise ValueError("output_gate_bias_init requires output_gate_bias=True.")
            if isinstance(self.output_gate_bias_init, bool) or not math.isfinite(
                float(self.output_gate_bias_init)
            ):
                raise ValueError(
                    "output_gate_bias_init must be a finite number, "
                    f"got {self.output_gate_bias_init!r}."
                )
        if not isinstance(self.output_gate_softcap_enabled, bool):
            raise TypeError("output_gate_softcap_enabled must be a bool.")
        if (
            isinstance(self.output_gate_softcap_limit, bool)
            or not math.isfinite(float(self.output_gate_softcap_limit))
            or float(self.output_gate_softcap_limit) <= 0.0
        ):
            raise ValueError(
                "output_gate_softcap_limit must be finite and positive, "
                f"got {self.output_gate_softcap_limit!r}."
            )
        if (
            isinstance(self.min_half_life_steps, bool)
            or isinstance(self.max_half_life_steps, bool)
            or not math.isfinite(float(self.min_half_life_steps))
            or not math.isfinite(float(self.max_half_life_steps))
            or self.min_half_life_steps <= 0.0
            or self.min_half_life_steps > self.max_half_life_steps
        ):
            raise ValueError(
                "half-life bounds must satisfy 0 < min_half_life_steps <= max_half_life_steps, "
                f"got ({self.min_half_life_steps!r}, {self.max_half_life_steps!r})."
            )
        if (
            isinstance(self.min_decay_scale, bool)
            or isinstance(self.max_decay_scale, bool)
            or not math.isfinite(float(self.min_decay_scale))
            or not math.isfinite(float(self.max_decay_scale))
            or self.min_decay_scale <= 0.0
            or self.min_decay_scale > self.max_decay_scale
        ):
            raise ValueError(
                "decay scale bounds must satisfy 0 < min_decay_scale <= max_decay_scale, "
                f"got ({self.min_decay_scale!r}, {self.max_decay_scale!r})."
            )
        if self.fusion_mode not in VALID_FUSION_MODES:
            raise ValueError(
                f"fusion_mode must be one of {VALID_FUSION_MODES}, got {self.fusion_mode!r}."
            )
        if self.update_mode not in VALID_UPDATE_MODES:
            raise ValueError(
                f"update_mode must be one of {VALID_UPDATE_MODES}, got {self.update_mode!r}."
            )
        if self.commit_policy not in VALID_COMMIT_POLICIES:
            raise ValueError(
                f"commit_policy must be one of {VALID_COMMIT_POLICIES}, got {self.commit_policy!r}."
            )
        if (
            isinstance(self.chunk_tokens, bool)
            or not isinstance(self.chunk_tokens, int)
            or self.chunk_tokens <= 0
        ):
            raise ValueError(f"chunk_tokens must be a positive int, got {self.chunk_tokens!r}.")
        if self.tail_policy not in VALID_TAIL_POLICIES:
            raise ValueError(
                f"tail_policy must be one of {VALID_TAIL_POLICIES}, got {self.tail_policy!r}."
            )
        if (
            isinstance(self.sub_chunk_tokens, bool)
            or not isinstance(self.sub_chunk_tokens, int)
            or self.sub_chunk_tokens <= 0
        ):
            raise ValueError(
                f"sub_chunk_tokens must be a positive int, got {self.sub_chunk_tokens!r}."
            )
        if self.kernel_backend not in VALID_KERNEL_BACKENDS:
            raise ValueError(
                f"kernel_backend must be one of {VALID_KERNEL_BACKENDS}, "
                f"got {self.kernel_backend!r}."
            )
        if self.triton_precision not in VALID_TRITON_PRECISIONS:
            raise ValueError(
                f"triton_precision must be one of {VALID_TRITON_PRECISIONS}, "
                f"got {self.triton_precision!r}."
            )
        if self.layer_ids is not None:
            normalized_ids = tuple(self.layer_ids)
            if any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in normalized_ids):
                raise ValueError(
                    f"layer_ids must contain non-negative ints, got {self.layer_ids!r}."
                )
            if len(set(normalized_ids)) != len(normalized_ids):
                raise ValueError(f"layer_ids must not contain duplicates, got {self.layer_ids!r}.")
            self.layer_ids = normalized_ids
        if not math.isfinite(float(self.rms_norm_eps)) or float(self.rms_norm_eps) <= 0.0:
            raise ValueError(
                f"rms_norm_eps must be finite and positive, got {self.rms_norm_eps!r}."
            )

    def resolve_num_kv_heads(self, num_attention_heads: int, num_query_groups: int) -> int:
        """Resolve the number of memory KV heads for a given attention geometry.

        Args:
            num_attention_heads: Total number of query heads in the attention layer.
            num_query_groups: Number of KV head groups in the backbone attention layer.

        Returns:
            Number of memory KV heads dividing ``num_attention_heads``.
        """
        if self.num_kv_heads is not None:
            kv_heads = self.num_kv_heads
        elif self.head_mode == "mha":
            kv_heads = num_attention_heads
        else:
            kv_heads = num_query_groups
        if num_attention_heads % kv_heads != 0:
            raise ValueError(
                f"MemT num_kv_heads ({kv_heads}) must divide num_attention_heads "
                f"({num_attention_heads})."
            )
        return kv_heads

    def applies_to_layer(self, layer_index_zero_based: int) -> bool:
        """Return whether a MemT memory branch attaches to the given 0-based global layer index."""
        if not self.enabled:
            return False
        if self.layer_ids is None:
            return True
        return layer_index_zero_based in self.layer_ids
