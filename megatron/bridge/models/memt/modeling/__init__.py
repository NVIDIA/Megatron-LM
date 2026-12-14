# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bridge-local modeling components for MemT-1.0-Pro."""

from megatron.bridge.models.memt.modeling.attention import MemTSelfAttention
from megatron.bridge.models.memt.modeling.checkpoint import (
    DELTA_SCHEMA_VERSION,
    collect_local_memt_state,
    load_memt_delta_checkpoint,
    save_memt_delta_checkpoint,
)
from megatron.bridge.models.memt.modeling.context_parallel import MemTHeadParallelContext
from megatron.bridge.models.memt.modeling.freeze import (
    MEMT_MODULE_ATTR,
    MEMT_PARAM_MARKER,
    freeze_backbone_except_memt,
    get_memt_param_groups,
    is_memt_parameter_name,
    iter_memt_blocks,
    seed_all_memt_from_backbone,
    seed_memt_from_self_attention,
)
from megatron.bridge.models.memt.modeling.layer_specs import memt_hybrid_stack_spec
from megatron.bridge.models.memt.modeling.layout import (
    MemTLayout,
    build_fixed_token_layout,
    build_sbhd_layout,
    get_active_memt_layout,
    memt_layout_scope,
)
from megatron.bridge.models.memt.modeling.memory_block import (
    MemTGatedRMSNorm,
    MemTMemoryBlock,
    MemTMemoryOutput,
)

__all__ = [
    "DELTA_SCHEMA_VERSION",
    "MEMT_MODULE_ATTR",
    "MEMT_PARAM_MARKER",
    "MemTGatedRMSNorm",
    "MemTHeadParallelContext",
    "MemTLayout",
    "MemTMemoryBlock",
    "MemTMemoryOutput",
    "MemTSelfAttention",
    "build_fixed_token_layout",
    "build_sbhd_layout",
    "collect_local_memt_state",
    "freeze_backbone_except_memt",
    "get_active_memt_layout",
    "get_memt_param_groups",
    "is_memt_parameter_name",
    "iter_memt_blocks",
    "load_memt_delta_checkpoint",
    "memt_hybrid_stack_spec",
    "memt_layout_scope",
    "save_memt_delta_checkpoint",
    "seed_all_memt_from_backbone",
    "seed_memt_from_self_attention",
]
