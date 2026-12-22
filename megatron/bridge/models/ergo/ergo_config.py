# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Declarative HybridModel configuration for Amazon Ergo."""

from dataclasses import dataclass
from typing import ClassVar

from megatron.bridge.models.common.hybrid import BridgeHybridModelConfig
from megatron.bridge.models.common.transformer_config import TransformerConfig
from megatron.core.transformer.utils import is_layer_window_attention


@dataclass
class ErgoTransformerConfig(TransformerConfig):
    """Optional Q/K scaling applies only on the global NoPE layers."""

    ergo_global_attention_scale: float | None = None


@dataclass(kw_only=True)
class ErgoModelConfig(BridgeHybridModelConfig):
    """Build each Ergo block as consecutive attention and feed-forward Hybrid layers."""

    transformer_config_class: ClassVar[type] = ErgoTransformerConfig
    builder: ClassVar[str] = "megatron.bridge.models.ergo.ergo_builder.ErgoModelBuilder"

    def finalize(self):
        cfg = self.transformer
        if cfg.context_parallel_size > 1 and cfg.cp_comm_type is None:
            cfg.cp_comm_type = "all_gather"
        super().finalize()
        if cfg.context_parallel_size > 1:
            for i in range(cfg.num_layers):
                comm = (
                    cfg.cp_comm_type[i] if isinstance(cfg.cp_comm_type, list) else cfg.cp_comm_type
                )
                local = is_layer_window_attention(cfg.window_size, cfg.window_attn_skip_freq, i + 1)
                if local and comm not in ("all_gather", "a2a"):
                    raise ValueError(
                        f"Ergo sliding-window layer {i + 1} requires all_gather or a2a CP."
                    )
        if cfg.expert_tensor_parallel_size != 1:
            raise ValueError(
                "Ergo's per-expert output RMSNorm requires expert_tensor_parallel_size=1."
            )
        if cfg.moe_shared_expert_overlap:
            raise ValueError(
                "Ergo's shared-expert post-normalization requires shared expert overlap off."
            )
        if cfg.transformer_impl != "transformer_engine" or not cfg.moe_grouped_gemm:
            raise ValueError("Ergo requires Transformer Engine attention and grouped expert GEMMs.")
        if not cfg.fp32_residual_connection or cfg.hidden_dropout or cfg.attention_dropout:
            raise ValueError("Ergo requires an FP32 residual stream and zero dropout.")
        if cfg.moe_apply_probs_on_input or cfg.moe_router_topk < 2:
            raise ValueError(
                "Ergo requires normalized top-k routing after expert output normalization."
            )
