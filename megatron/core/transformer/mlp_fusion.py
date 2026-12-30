# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Resolve TE MLP fusion requests without changing the legacy flags.

Older configs can select the linear and grouped dense implementations separately.
Keep those choices intact, including when reading configs without te_mlp_op_fusion.
"""

from typing import TYPE_CHECKING, Literal

import torch.nn.functional as F

if TYPE_CHECKING:
    from megatron.core.transformer.transformer_config import TransformerConfig


MLPFusionTarget = Literal["dense", "shared_expert", "routed_expert"]


def requests_dense_fusion(config: object) -> bool:
    """Whether the user explicitly selected dense MLPs in the new API."""
    return "dense" in getattr(config, "te_mlp_op_fusion", ())


def use_dense_op_fuser(config: object) -> bool:
    """Select TE operations in builders that also support the legacy global flag."""
    return requests_dense_fusion(config) or getattr(
        config, "use_transformer_engine_op_fuser", False
    )


def use_grouped_dense_mlp(config: "TransformerConfig") -> bool:
    """Prefer a single grouped GEMM for bias-free, unsharded SwiGLU MLPs."""
    if not requests_dense_fusion(config):
        return getattr(config, "use_grouped_gemm_for_dense_mlp", False)
    return (
        config.tensor_model_parallel_size == 1
        and not config.add_bias_linear
        and config.gated_linear_unit
        and config.activation_func is F.silu
    )


def use_shared_expert_op_fuser(config: "TransformerConfig") -> bool:
    """Whether a separately executed shared expert uses the TE grouped MLP."""
    return getattr(
        config, "use_grouped_gemm_for_shared_expert", False
    ) or "shared_expert" in getattr(config, "te_mlp_op_fusion", ())


def use_routed_expert_op_fuser(config: "TransformerConfig") -> bool:
    """Whether the native routed expert MLP uses TE operations."""
    return getattr(config, "use_transformer_engine_op_fuser", False) or "routed_expert" in getattr(
        config, "te_mlp_op_fusion", ()
    )
