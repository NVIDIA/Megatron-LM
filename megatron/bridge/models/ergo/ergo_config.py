# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Hugging Face metadata and declarative HybridModel configuration for Amazon Ergo."""

from dataclasses import dataclass
from typing import ClassVar

from transformers import AutoConfig, PretrainedConfig
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from megatron.bridge.models.common.hybrid import BridgeHybridModelConfig
from megatron.bridge.models.common.transformer_config import TransformerConfig
from megatron.core.transformer.utils import is_layer_window_attention

if "ergo" in CONFIG_MAPPING:
    ErgoConfig = CONFIG_MAPPING["ergo"]
else:

    class ErgoConfig(PretrainedConfig):
        """Metadata-only configuration for the Amazon-FMR Ergo safetensors format."""

        model_type = "ergo"
        attribute_map = {"local_attention_window": "sliding_window"}

        # HF save_pretrained omits default-valued entries. These are the public
        # ErgoConfig defaults, including its shorter pre-extension context.
        vocab_size: int = 262144
        hidden_size: int = 8192
        num_hidden_layers: int = 64
        num_attention_heads: int = 64
        num_key_value_heads: int = 8
        first_dense_intermediate_size: int = 32768
        num_dense_blocks: int = 1
        moe_intermediate_size: int = 4096
        shared_intermediate_size: int = 8192
        num_experts: int = 256
        num_experts_per_tok: int = 8
        moe_routed_scaling_factor: float = 8**0.5
        max_position_embeddings: int = 524288
        initializer_range: float = 0.02
        rms_norm_eps: float = 1e-12
        sliding_window: int = 512
        global_attention_every_n_layers: int = 4
        global_attention_scale: float | None = None

    AutoConfig.register("ergo", ErgoConfig)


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
