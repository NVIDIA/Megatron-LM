# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Source https://github.com/inclusionAI/megatron-lm/commit/ff74d2a351b1ba02b7144eea28ce92e48d26d5fb
# BSD-3-Clause, see LICENSE.
"""Bind packed operators to MCore without modifying the default attention spec."""

import importlib.util

import torch

from ..dsa_layout import get_packed_qk_cu_seqlens
from .layout import can_fuse_packed_kpool_rope
from .ops.absorbed_value_projection import project_absorbed_values

__all__ = [
    "project_absorbed_values",
    "supports_indexer",
    "rotate_indexer",
    "project_and_rotate",
    "selection_options",
    "prepare_indices",
    "can_fuse_packed_kpool_rope",
]


def supports_indexer(indexer, x, packed, cp_group):
    """The indexer uses a RoPE prefix and requires at least one content channel."""
    return (
        indexer.config.dsa_indexer_rope_interleaved
        and indexer.index_head_dim > indexer.qk_pos_emb_head_dim
        and can_fuse_packed_kpool_rope(x, indexer.config, packed, cp_group)
    )


def rotate_indexer(
    x, rotary_pos_emb, mscale, *, cu_seqlens, max_seqlen, rotary_pos_cos, rotary_pos_sin, cp_group
):
    """Rotate the packed Q or K prefix with the eager BF16 rounding convention."""
    from .rope import fused_mla_rope_concat

    rope, nope = x.squeeze(1).split([64, x.size(-1) - 64], dim=-1)
    return fused_mla_rope_concat(
        nope,
        rope,
        rotary_pos_cos,
        rotary_pos_sin,
        cu_seqlens,
        cp_group.rank(),
        cp_group.size(),
        rope_first=True,
        round_products=True,
    ).unsqueeze(1)


def project_and_rotate(q, weight, kv, k_pe, cos, sin, cu_q, cu_kv, group, round_products):
    """Project the absorbed query directly into the output and rotate Q/K."""
    from .rope import fused_mla_project_query_rope, fused_mla_rope_concat

    rank, size = group.rank(), group.size()
    return (
        fused_mla_project_query_rope(
            q, weight, cos, sin, cu_q, rank, size, round_products=round_products
        ),
        fused_mla_rope_concat(kv, k_pe, cos, sin, cu_kv, rank, size, round_products=round_products),
    )


def _common_grid(packed, tokens):
    """Prove complete Q/K document coverage without synchronizing the device."""
    if packed is None or packed.qkv_format != "thd":
        return None
    q, k = get_packed_qk_cu_seqlens(packed)
    if (
        q.numel() == k.numel() == 2
        and isinstance(packed.max_seqlen_q, int)
        and isinstance(packed.max_seqlen_kv, int)
        and packed.max_seqlen_q == packed.max_seqlen_kv == tokens
    ):
        return (0, tokens)
    host = getattr(packed, "thd_cp_host_cu_seqlens_q", None)
    if (
        host
        and host[0] == 0
        and host[-1] == tokens
        and host == getattr(packed, "thd_cp_host_cu_seqlens_kv", None)
    ):
        return host
    return None


def selection_options(indexer, packed, group, tp_size, tokens):
    """Only trim score windows for known, complete zigzag query stripes."""
    layout = None
    if group is not None and group.size() > 1 and tp_size == 1:
        grid = _common_grid(packed, tokens)
        if grid is not None:
            layout = (grid, group.size(), group.rank())
    return dict(kpool_ops=indexer._kpool_ops, packed_cp_layout=layout)


def prepare_indices(layer, indices, packed, global_rows, tokens):
    """Sort disjoint complete pools before the causal tail for FlashMLA."""
    if (
        layer.config.dsa_kernel_backend == "cudnn"
        and layer.indexer.index_kpool == 4
        and layer.index_topk == 2048
        and layer.indexer.index_kpool_always_select_tail
        and global_rows == tokens
        and indices.is_cuda
        and indices.is_contiguous()
        and indices.dtype == torch.int32
        and indices.ndim == 3
        and indices.size(-1) == 2051
        and indices.numel() > 0
        and importlib.util.find_spec("triton") is not None
        and torch.cuda.get_device_capability(indices.device) == (10, 0)
        and _common_grid(packed, tokens) is not None
    ):
        from .ops.kpool_indices import prepare_pool_indices

        return prepare_pool_indices(indices)
    return indices, None
