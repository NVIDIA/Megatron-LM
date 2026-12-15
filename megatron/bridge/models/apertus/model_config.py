# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Dense Apertus attention/MLP composition using an Apertus-specific Hybrid builder."""

from copy import deepcopy
from dataclasses import dataclass, field
from functools import partial
from typing import Callable, ClassVar

from megatron.bridge.models.apertus.modeling.mlp import ApertusMLP
from megatron.bridge.models.apertus.modeling.xielu import xielu
from megatron.bridge.models.common.hybrid import BridgeHybridModelConfig
from megatron.core.extensions.transformer_engine import (
    TELayerNormColumnParallelLinear,
    TERowParallelLinear,
)
from megatron.core.extensions.transformer_engine_spec_provider import TESpecProvider
from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec
from megatron.core.transformer.mlp import MLPSubmodules
from megatron.core.transformer.spec_utils import ModuleSpec


def apertus_hybrid_stack_spec() -> ModuleSpec:
    """Compose per-head Q/K RMSNorm and the model-specific xIELU MLP."""
    spec = deepcopy(hybrid_stack_spec)
    attention = spec.submodules.attention_layer.submodules.self_attention.submodules
    attention.q_layernorm = TESpecProvider().layer_norm(for_qk=True)
    attention.k_layernorm = TESpecProvider().layer_norm(for_qk=True)
    spec.submodules.mlp_layer.submodules.mlp = partial(
        ApertusMLP.as_mlp_submodule,
        submodules=MLPSubmodules(
            linear_fc1=TELayerNormColumnParallelLinear, linear_fc2=TERowParallelLinear
        ),
    )
    return spec


@dataclass(kw_only=True)
class ApertusModelConfig(BridgeHybridModelConfig):
    """Apertus config with one attention/MLP pair per HF decoder block."""

    builder: ClassVar[str] = "megatron.bridge.models.apertus.apertus_builder.ApertusModelBuilder"

    hybrid_stack_spec: (
        ModuleSpec
        | Callable[[], ModuleSpec]
        | Callable[[BridgeHybridModelConfig], ModuleSpec]
        | None
    ) = field(default_factory=lambda: apertus_hybrid_stack_spec)

    rope_scaling: bool = False
    """Apply Apertus llama3 rotary frequency scaling."""
    rope_scaling_factor: float = 8.0
    """Scale factor for llama3 RoPE when enabled."""
    output_vocab_size: int | None = None
    """Logical output width; None preserves the input width and existing padding behavior."""

    pad_token_id: int | None = 3
    """HF export metadata; sequence padding follows the standard Megatron data path."""

    def finalize(self) -> None:
        """Validate the dense pattern and derive equal pipeline segments when omitted."""
        if self.mtp_num_layers or self.mtp_hybrid_override_pattern or self.mtp_use_repeated_layer:
            raise ValueError("Apertus does not support MTP.")
        pattern = self.hybrid_layer_pattern or ""
        flat = pattern.replace("|", "")
        if not flat or flat != "*-" * (len(flat) // 2):
            raise ValueError("Apertus requires a dense '*-' pattern without MTP.")
        if self.virtual_pipeline_model_parallel_size is not None:
            raise ValueError("The standard Apertus Hybrid builder does not support VPP.")
        if self.pipeline_model_parallel_layout is not None:
            raise ValueError("Use '|' in hybrid_layer_pattern for custom Apertus pipeline layouts.")
        if self.init_model_with_meta_device:
            raise ValueError(
                "Apertus requires materialized initialization: the standard builder runs HF "
                "loading before meta tensors are materialized. Use CPU or CUDA initialization."
            )
        pp_size = self.pipeline_model_parallel_size
        if "|" in pattern:
            segments = pattern.split("|")
            if len(segments) != pp_size:
                raise ValueError("Apertus requires exactly one pattern segment per pipeline rank.")
            if any(not segment or segment != "*-" * (len(segment) // 2) for segment in segments):
                raise ValueError("Each Apertus pipeline segment must contain complete '*-' blocks.")
        elif pp_size > 1:
            if len(flat) % (2 * pp_size):
                raise ValueError("Apertus blocks must divide evenly across pipeline stages.")
            self.hybrid_layer_pattern = "|".join(["*-" * (len(flat) // (2 * pp_size))] * pp_size)
        super().finalize()
        if self.activation_func is not xielu or self.gated_linear_unit:
            raise ValueError("Apertus requires non-gated xIELU.")
