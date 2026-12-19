# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bridge model builder for MemT-1.0-Pro hybrid models."""

from __future__ import annotations

from megatron.bridge.models.common.hybrid.hybrid_builder import (
    BridgeHybridModelBuilder,
    configure_mamba_chunk_size,
    use_local_core_attention,
)
from megatron.bridge.models.memt.modeling.layer_specs import memt_hybrid_stack_spec
from megatron.core.transformer import ModuleSpec
from megatron.core.transformer.enums import AttnBackend


class MemTModelBuilder(BridgeHybridModelBuilder):
    """Build a Core ``HybridModel`` stage using the compile-time ``memt_hybrid_stack_spec``."""

    def _resolve_hybrid_stack_spec(self) -> ModuleSpec:
        """Resolve the MemT hybrid stack spec with optional local attention and Mamba chunk size."""
        model_config = self._model_config
        if model_config.hybrid_stack_spec is not None:
            return super()._resolve_hybrid_stack_spec()

        resolved_spec = memt_hybrid_stack_spec
        transformer = model_config.transformer
        if transformer.attention_backend in {AttnBackend.local, "local"}:
            resolved_spec = use_local_core_attention(resolved_spec)
        return configure_mamba_chunk_size(resolved_spec, model_config.mamba_chunk_size)


__all__ = ["MemTModelBuilder"]
