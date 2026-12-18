# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from dataclasses import dataclass
from typing import Any, Literal


@dataclass(kw_only=True)
class ModelTransformConfig:
    """Serializable ModelOpt setup used to construct and transform a model."""

    default_te_spec: bool = False
    """Use the stock Transformer Engine layer spec instead of the ModelOpt-local spec.

    The ModelOpt-local spec keeps layernorms as separate modules, but always loads and saves
    them under the fused Transformer Engine keys (e.g. ``linear_qkv.layer_norm_weight``), so
    its checkpoints are interchangeable with Transformer Engine spec checkpoints."""

    force_local_attention: bool = False
    """Use Megatron Core attention in the ModelOpt-local GPT layer spec."""

    real_quant_cfg: Literal["None", "fp8_real_quant", "fp8_blockwise_real_quant"] = "None"
    """Select the real-quantized transformer layer implementation."""

    moe_grouped_gemm: bool = True
    """Use grouped MoE experts; disable for transforms that address individual experts."""

    qad_train_target: Literal["mtp", "base", "both"] | None = None
    """Select the trainable portion of an MTP model."""

    lsq_scale_lr: float | None = None
    """Enable optimizer overrides for learned quantization scales."""

    original_num_layers: int | None = None
    """Offline speculative decoding: the base model's layer count. The model is built with
    ``num_layers=0``, and ModelOpt reads this from the built ``TransformerConfig``."""

    def validate(self, transformer_or_impl: Any = None) -> None:
        """Validate transformation settings before allocating models or loading checkpoints.

        Args:
            transformer_or_impl: The model's ``TransformerConfig``, or its ``transformer_impl``
                string when validating only the implementation backend.
        """
        if isinstance(transformer_or_impl, str) or transformer_or_impl is None:
            transformer_impl = transformer_or_impl
            pp_size, vp_size = 1, None
        else:
            transformer_impl = getattr(transformer_or_impl, "transformer_impl", None)
            pp_size = getattr(transformer_or_impl, "pipeline_model_parallel_size", 1)
            vp_size = getattr(transformer_or_impl, "virtual_pipeline_model_parallel_size", None)
        if self.qad_train_target not in (None, "mtp", "base", "both"):
            raise ValueError(f"Unsupported qad_train_target: {self.qad_train_target}")
        if self.real_quant_cfg not in ("None", "fp8_real_quant", "fp8_blockwise_real_quant"):
            raise ValueError(f"Unsupported real_quant_cfg: {self.real_quant_cfg}")
        if transformer_impl == "inference_optimized":
            raise ValueError(
                "ModelOpt transformations require the ModelOpt layer spec and cannot be "
                "combined with transformer_impl='inference_optimized'."
            )
        if pp_size > 1 and vp_size is not None:
            raise ValueError(
                "ModelOpt integration does not currently support virtual pipeline parallel."
            )
