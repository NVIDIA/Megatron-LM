# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Source https://github.com/inclusionAI/megatron-lm/commit/ff74d2a351b1ba02b7144eea28ce92e48d26d5fb
# BSD-3-Clause, see LICENSE.

"""Eligibility and local score windows for the packed zigzag layout."""

import importlib.util

import torch

from ..dsa_layout import _host_packed_cp_spans, get_packed_qk_cu_seqlens


def can_fuse_packed_kpool_rope(x, config, packed, cp_group):
    """Check the packed eager-RoPE layout using host metadata only.

    The fused position lookup expects complete rank-local zigzag rows and
    per-document frequency tables. Leave padding, asymmetric Q/K layouts
    and partial rotary dimensions on the general implementation.
    """
    if (
        packed is None
        or packed.qkv_format != "thd"
        or x.ndim != 3
        or x.size(1) != 1
        or not x.is_cuda
        or torch.is_inference_mode_enabled()
        or importlib.util.find_spec("triton") is None
        or x.dtype != torch.bfloat16
        or config.rope_type not in ("yarn", "rope")
        or config.apply_rope_fusion
        or config.experimental_attention_variant != "dsa"
        or config.dsa_indexer_kpool <= 1
        or config.rotary_interleaved
        or config.rotary_percent != 1.0
        or config.qk_pos_emb_head_dim != 64
        or config.tensor_model_parallel_size != 1
        or cp_group is None
        or not isinstance(packed.max_seqlen_q, int)
        or packed.max_seqlen_q != packed.max_seqlen_kv
        or torch.cuda.get_device_capability(x.device) != (10, 0)
    ):
        return False
    cp_size = cp_group.size()
    tokens = x.size(0) * cp_size
    cu_q, cu_k = get_packed_qk_cu_seqlens(packed)
    if (
        cu_q.device != x.device
        or cu_k.device != x.device
        or not (cu_q.is_contiguous() and cu_k.is_contiguous())
    ):
        return False
    if cu_q.numel() == cu_k.numel() == 2 and packed.max_seqlen_q == tokens:
        return True
    host = getattr(packed, "thd_cp_host_cu_seqlens_q", None)
    return (
        host is not None
        and host == getattr(packed, "thd_cp_host_cu_seqlens_kv", None)
        and len(host) >= 2
        and host[0] == 0
        and host[-1] == tokens
        and max(b - a for a, b in zip(host, host[1:])) == packed.max_seqlen_q
        and all(offset % cp_size == 0 for offset in host)
    )


def packed_kpool_score_ranges(host_cu, rows, keys, cp_size, cp_rank):
    """Bound the complete pools visible to each local zigzag span without a device readback.

    The packed pool grid restarts at document boundaries. Aligned documents allow their
    first pool to be computed from the global token offset. A large number of short
    documents is cheaper to process in a single masked batch.
    """
    if (
        not host_cu
        or len(host_cu) > 5
        or keys < 2048
        or any(b <= a for a, b in zip(host_cu, host_cu[1:]))
        or cp_size < 2
        or host_cu[0] != 0
        or host_cu[-1] != keys
        or rows * cp_size != keys
        or any(n % (2 * cp_size) or n % 4 for n in host_cu)
    ):
        return ()
    spans = _host_packed_cp_spans(host_cu, cp_size, cp_rank)
    ranges = []
    row = 0
    for doc, (start, length) in enumerate(spans):
        doc_start = host_cu[doc // 2]
        first = min(doc_start // 4, keys // 4 - 512)
        # Round up to a complete scorer tile and retain at least k columns for torch.topk.
        visible = (start + length) // 4 - first
        last = min(keys // 4, first + max(512, (visible + 127) // 128 * 128))
        ranges.append((row, row + length, first, last))
        row += length
    return tuple(ranges)
