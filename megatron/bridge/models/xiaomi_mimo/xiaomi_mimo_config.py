# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Builder-backed configuration for the xiaomi-mimo V2 text decoder."""

from dataclasses import dataclass, field
from typing import Any

from megatron.bridge.models.common.hybrid.model_config import BridgeHybridModelConfig
from megatron.bridge.models.common.transformer_config import TransformerConfig


@dataclass
class XiaomiMiMoTransformerConfig(TransformerConfig):
    """Architecture fields absent from the common transformer contract."""

    xiaomi_mimo_swa_pattern: list[int] = field(default_factory=list)
    xiaomi_mimo_moe_pattern: list[int] = field(default_factory=list)
    xiaomi_mimo_swa_heads: int = 64
    xiaomi_mimo_swa_groups: int = 8
    xiaomi_mimo_swa_head_dim: int = 192
    xiaomi_mimo_value_dim: int = 128
    xiaomi_mimo_swa_value_dim: int = 128
    xiaomi_mimo_rotary_fraction: float = 0.334
    xiaomi_mimo_global_rope_base: float = 10000000.0
    xiaomi_mimo_swa_rope_base: float = 10000.0
    xiaomi_mimo_window: int = 128
    xiaomi_mimo_value_scale: float = 0.707
    xiaomi_mimo_swa_sink: bool = True
    xiaomi_mimo_global_sink: bool = False


@dataclass(kw_only=True)
class XiaomiMiMoModelConfig(BridgeHybridModelConfig):
    """xiaomi-mimo configuration using the shared Hybrid builder and a static layer spec."""

    transformer_config_class = XiaomiMiMoTransformerConfig
    hf_config: dict[str, Any] = field(default_factory=dict)

    def finalize(self) -> None:
        """Reject unsupported execution paths and derive complete PP block segments."""
        t = self.transformer
        n = len(t.xiaomi_mimo_swa_pattern)
        if not n or len(t.xiaomi_mimo_moe_pattern) != n:
            raise ValueError(
                "xiaomi-mimo attention and MoE schedules must have equal nonzero lengths."
            )
        if set(t.xiaomi_mimo_swa_pattern + t.xiaomi_mimo_moe_pattern) - {0, 1}:
            raise ValueError("xiaomi-mimo schedules must contain only 0 and 1.")
        if t.mtp_num_layers or t.virtual_pipeline_model_parallel_size:
            raise ValueError(
                "The initial xiaomi-mimo text bridge does not support MTP or virtual PP."
            )
        if t.expert_tensor_parallel_size != 1:
            raise ValueError("xiaomi-mimo initially requires expert_tensor_parallel_size=1.")
        if t.fp8 or t.fp4 or t.cuda_graph_impl != "none" or t.overlap_moe_expert_parallel_comm:
            raise ValueError(
                "Validate xiaomi-mimo in BF16 without CUDA graphs or EP overlap first."
            )
        if t.transformer_impl != "transformer_engine":
            raise ValueError("xiaomi-mimo requires Transformer Engine.")
        if t.moe_expert_capacity_factor is not None or t.moe_apply_probs_on_input:
            raise ValueError(
                "xiaomi-mimo requires dropless routing with probabilities applied on output."
            )
        if t.xiaomi_mimo_window < 1:
            raise ValueError("xiaomi-mimo sliding window must be positive.")
        tp, cp, pp = (
            t.tensor_model_parallel_size,
            t.context_parallel_size,
            t.pipeline_model_parallel_size,
        )
        for swa in set(t.xiaomi_mimo_swa_pattern):
            heads = t.xiaomi_mimo_swa_heads if swa else t.num_attention_heads
            groups = t.xiaomi_mimo_swa_groups if swa else t.num_query_groups
            dim = t.xiaomi_mimo_swa_head_dim if swa else t.kv_channels
            if heads % tp or groups % tp:
                raise ValueError(
                    "xiaomi-mimo initially requires TP to divide both query and KV head counts."
                )
            if int(dim * t.xiaomi_mimo_rotary_fraction) % 2:
                raise ValueError("xiaomi-mimo rotary dimension must be even.")
            sink = t.xiaomi_mimo_swa_sink if swa else t.xiaomi_mimo_global_sink
            if cp > 1 and (swa or sink) and (heads % (tp * cp) or groups % (tp * cp)):
                raise ValueError(
                    "xiaomi-mimo all-to-all CP requires TP*CP to divide query and KV heads."
                )
        if n % pp:
            raise ValueError(
                "xiaomi-mimo PP stages must divide the number of complete decoder blocks."
            )
        blocks = ["*E" if moe else "*-" for moe in t.xiaomi_mimo_moe_pattern]
        t.cp_comm_type = []
        for swa in t.xiaomi_mimo_swa_pattern:
            sink = t.xiaomi_mimo_swa_sink if swa else t.xiaomi_mimo_global_sink
            t.cp_comm_type.extend(["a2a" if swa or sink else "p2p", "p2p"])
        per_stage = n // pp
        self.hybrid_layer_pattern = "|".join(
            "".join(blocks[i : i + per_stage]) for i in range(0, n, per_stage)
        )
        super().finalize()
        # Core resolves "auto" and legacy CP aliases during finalization.
        if t.dynamic_context_parallel or any(
            layout != "zigzag"
            for layout in (t.global_cp_layout, t.linear_attention_cp_layout, t.attention_cp_layout)
        ):
            raise ValueError("xiaomi-mimo currently supports static CP with zigzag layouts.")
