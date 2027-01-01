# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Adapted from NVIDIA/Megatron-LM #8224 (Megatron-LM license, see LICENSE).
# https://github.com/NVIDIA/Megatron-LM/blob/1660ee658659627f889ed9cf3f2b7fdcecb6f251/megatron/bridge/models/deepseek/deepseek_v41/modeling/attention/csa2_indexer.py

"""DeepSeek-V4.1 kernels for the selected compressed keys. Imported only on the fused path."""

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _log_teacher(
    query,
    keys,
    lse,
    selected,
    output,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    SLOTS: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    slots = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    ids = tl.load(selected + row * SLOTS + slots, slots < SLOTS, -1)
    d = tl.arange(0, DIM)
    k = tl.load(keys + ids[None, :].to(tl.int64) * DIM + d[:, None], ids[None, :] >= 0, 0)
    h = tl.arange(0, BLOCK_H)
    denominator = tl.load(lse + row * HEADS + h, h < HEADS, float("inf"))
    # Shift all heads of the query together. A per-head shift would change their
    # relative contributions when most attention mass belongs to the window or sink.
    anchor = tl.min(denominator, 0)
    q = tl.load(
        query + (row.to(tl.int64) * HEADS + h[:, None]) * DIM + d[None, :], h[:, None] < HEADS, 0
    )
    logits = tl.dot(q, k) * SCALE - (denominator - anchor)[:, None]
    maximum = tl.max(logits, 0)
    log_mass = maximum + tl.log(tl.sum(tl.exp(logits - maximum[None, :]), 0))
    tl.store(
        output + row * SLOTS + slots, tl.where(ids >= 0, log_mass, -float("inf")), slots < SLOTS
    )


def selected_teacher(
    query: Tensor, keys: Tensor, lse: Tensor, rows: Tensor, scale: float
) -> Tensor:
    """Normalize the head-summed attention on global key IDs, including very small masses.

    The last dimension of rows holds the selected keys, padded with -1. Empty
    rows have no teacher and must also contribute zero to the indexer gradient.
    """
    heads, dim = query.shape[-2:]
    slots = rows.size(-1)
    logs = torch.empty_like(rows, dtype=torch.float32)
    tile = 128 if heads == 64 and slots >= 512 else 32
    _log_teacher[(rows.numel() // slots, triton.cdiv(slots, tile))](
        query.contiguous(),
        keys.contiguous(),
        lse.contiguous(),
        rows,
        logs,
        heads,
        dim,
        slots,
        scale,
        max(16, triton.next_power_of_2(heads)),
        tile,
    )
    valid = rows >= 0
    logs.masked_fill_(~valid.any(dim=-1, keepdim=True), 0.0)
    return logs.softmax(-1).masked_fill_(~valid, 0.0)


def quantize(x: Tensor) -> tuple[Tensor, Tensor]:
    """Quantize a BF16 selection input, keeping one logical E8M0 scale per 32 values."""
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer

    width = x.size(-1)
    flat = x.reshape(-1, width).contiguous()
    rows = flat.size(0)
    if rows % 32:
        flat = torch.nn.functional.pad(flat, (0, 0, 0, -rows % 32))
    quantizer = MXFP8Quantizer(fp8_dtype=tex.DType.kFloat8E4M3, rowwise=True, columnwise=False)
    quantizer.optimize_for_gemm = False
    result = quantizer.make_empty(flat.shape, dtype=flat.dtype, device=flat.device)
    quantizer.update_quantized(flat, result)
    data = result._rowwise_data.view(torch.float8_e4m3fn)[:rows].view(x.shape)
    return data, result._rowwise_scale_inv[:rows, : width // 32].view(torch.uint8).contiguous()


def packed_scales(scales: Tensor, prefix: Tensor, heads: int) -> tuple[Tensor, Tensor]:
    """cuDNN's 128-row tiles for a batch of equally sized, 128-wide inputs."""
    batch = prefix.numel() - 1
    scales = scales.reshape(batch, -1, 4)
    rows = scales.size(1)
    if rows % 128:
        scales = torch.nn.functional.pad(scales, (0, 0, 0, -rows % 128))
    tiles = scales.view(-1, 4, 32, 4).transpose(1, 2).contiguous()
    packed = tiles.view(1, -1, 4).view(torch.float8_e8m0fnu)
    return packed, prefix * (scales.size(1) // heads)


@triton.jit
def _score_blocks(
    query,
    keys,
    weights,
    q_scale,
    k_scale,
    blocks,
    visible,
    scores,
    LENGTH: tl.constexpr,
    POSITIONS: tl.constexpr,
    HEADS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCKS: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.program_id(1) * TILE + tl.arange(0, TILE)
    width: tl.constexpr = BLOCKS * BLOCK_SIZE
    block = tl.load(blocks + row * BLOCKS + cols // BLOCK_SIZE, cols < width, -1)
    key = block * BLOCK_SIZE + cols % BLOCK_SIZE
    valid = (block >= 0) & (key < POSITIONS) & (key < tl.load(visible + row))
    key = key + (row // LENGTH) * POSITIONS
    head = row.to(tl.int64) * HEADS + tl.arange(0, HEADS)
    d = tl.arange(0, 128)
    q = tl.load(query + head[:, None] * 128 + d[None, :])
    k = tl.load(keys + key[:, None] * 128 + d[None, :], valid[:, None], 0.0)
    if q_scale is None:
        dots = tl.dot(k, tl.trans(q))
    else:
        groups = tl.arange(0, 4)
        qs = tl.load(q_scale + head[:, None] * 4 + groups[None, :])
        ks = tl.load(k_scale + key[:, None] * 4 + groups[None, :], valid[:, None], 127)
        # Scaled MMA needs at least 128 rows. Put the candidate keys on that axis.
        dots = tl.dot_scaled(k, ks, "e4m3", tl.trans(q), qs, "e4m3")
    w = tl.load(weights + head).to(tl.float32)
    value = tl.sum(tl.maximum(dots, 0.0) * w[None, :], 1)
    tl.store(scores + row * width + cols, tl.where(valid, value, -float("inf")), cols < width)


def score_blocks(
    query: Tensor,
    keys: Tensor,
    weights: Tensor,
    q_scale: Tensor | None,
    k_scale: Tensor | None,
    blocks: Tensor,
    visible: Tensor,
    block_size: int,
) -> Tensor:
    """Score only retained blocks, in ascending key order, masking future positions."""
    batch, length, heads, _ = query.shape
    width = blocks.size(-1) * block_size
    scores = query.new_empty((batch, length, width), dtype=torch.float32)
    # On GB300 the H32 Reindex scorer benefits from twice as many candidate
    # rows per load of Q. Keep the smaller tile for H64 and short selections.
    tile = 256 if heads == 32 and width >= 256 else 128
    _score_blocks[(batch * length, triton.cdiv(width, tile))](
        query,
        keys,
        weights,
        q_scale,
        k_scale,
        blocks.contiguous(),
        visible.contiguous(),
        scores,
        length,
        keys.size(1),
        heads,
        block_size,
        blocks.size(-1),
        tile,
    )
    return scores
