# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Packed headwise GDN for Qwen4's Q, K, V, Z, beta and alpha projection."""

import torch
from torch import Tensor

from megatron.bridge.models.qwen.qwen4_exp.modeling.context_parallel import PermuteRows
from megatron.core.inference.utils import InferenceMode
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.ssm.gated_delta_net.common import _build_thd_cp_a2a_perm
from megatron.core.tensor_parallel.mappings import all_to_all

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


_SECTIONS = (2048, 2048, 4096, 4096, 32, 32)
_WIDTH = sum(_SECTIONS)


def _physical(padded: Tensor | None, actual: Tensor | None) -> Tensor | None:
    return padded if padded is not None else actual


def supported(layer, x: Tensor, params: PackedSeqParams | None, group) -> bool:
    """Only enter this path on the packed geometry the two kernels implement."""
    if (
        triton is None
        or params is None
        or params.qkv_format != "thd"
        or params.cp_partition_mode == "contiguous"
        or group is None
        or group.size() not in (4, 8)
        or layer.tp_size != 1
        or layer.config.linear_cp_mode != "headwise"
        or not layer.gdn_pre_gated_delta_rule_fusion
        or layer.config.linear_attention_output_gate_activation != "sigmoid"
        or layer.in_proj_split_sections != _SECTIONS
        or layer.config.deterministic_mode
        or InferenceMode.is_active()
        or torch.is_inference_mode_enabled()
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.size(1) != 1
        # The pack kernel uses int32 addressing and four rows per tile.
        or not 0 < x.size(0) * _WIDTH < 2**31
        or x.size(0) % 4
    ):
        return False
    q = _physical(params.cu_seqlens_q_padded, params.cu_seqlens_q)
    kv = _physical(params.cu_seqlens_kv_padded, params.cu_seqlens_kv)
    return all(
        cu is not None
        and cu.device == x.device
        and cu.dtype == torch.int32
        and not cu.is_inference()
        for cu in (q, kv)
    )


def packed_layout(layer, params: PackedSeqParams, size: int, total: int):
    """Validate Q and KV once per physical pack and reuse Core's permutation across layers."""
    q = _physical(params.cu_seqlens_q_padded, params.cu_seqlens_q)
    kv = _physical(params.cu_seqlens_kv_padded, params.cu_seqlens_kv)
    key = (q._version, kv._version, size, total)
    cached = getattr(params, "_qwen4_gdn_layout", None)
    if cached is not None and cached[0] is q and cached[1] is kv and cached[2] == key:
        return q, *cached[3]
    layer._resolve_cu_seqlens(
        params.cu_seqlens_q_padded, params.cu_seqlens_q, total, "cu_seqlens_q", size
    )
    if kv is not q:
        layer._resolve_cu_seqlens(
            params.cu_seqlens_kv_padded, params.cu_seqlens_kv, total, "cu_seqlens_kv", size
        )
        if not torch.equal(q, kv):
            raise ValueError("Packed headwise GDN requires identical Q and KV boundaries.")
    lengths = q.diff()
    if q.numel() < 2 or ((q[0] != 0) | (lengths < 0) | (lengths % (2 * size) != 0)).any():
        raise ValueError(f"Packed zigzag GDN requires document lengths divisible by {2 * size}.")
    permutation = _build_thd_cp_a2a_perm(q, size, total)
    params._qwen4_gdn_layout = (q, kv, key, permutation)
    return q, *permutation


if triton is not None:

    @triton.jit
    def _copy_section(
        source,
        destination,
        rows,
        peer,
        tokens,
        CP: tl.constexpr,
        OFFSET: tl.constexpr,
        WIDTH: tl.constexpr,
        REVERSE: tl.constexpr,
    ):
        # A peer receives 1/CP of each contiguous projection section.
        cols = tl.arange(0, WIDTH // CP)[None, :]
        projected = rows[:, None] * 12352 + OFFSET + peer * (WIDTH // CP) + cols
        packed = (peer * tokens + rows[:, None]) * (12352 // CP) + OFFSET // CP + cols
        if REVERSE:
            tl.store(destination + projected, tl.load(source + packed))
        else:
            tl.store(destination + packed, tl.load(source + projected))

    @triton.jit
    def _pack_kernel(source, destination, tokens, CP: tl.constexpr, REVERSE: tl.constexpr):
        rows = tl.program_id(0) * 4 + tl.arange(0, 4)
        peer = tl.program_id(1)
        _copy_section(source, destination, rows, peer, tokens, CP, 0, 2048, REVERSE)
        _copy_section(source, destination, rows, peer, tokens, CP, 2048, 2048, REVERSE)
        _copy_section(source, destination, rows, peer, tokens, CP, 4096, 4096, REVERSE)
        _copy_section(source, destination, rows, peer, tokens, CP, 8192, 4096, REVERSE)
        _copy_section(source, destination, rows, peer, tokens, CP, 12288, 32, REVERSE)
        _copy_section(source, destination, rows, peer, tokens, CP, 12320, 32, REVERSE)

    @triton.jit
    def _sigmoid_kernel(x, z, y, dy, dx, dz, n, CHANNELS: tl.constexpr, STRIDE: tl.constexpr):
        i = tl.program_id(0) * 2048 + tl.arange(0, 2048)
        value = tl.load(x + i, i < n, 0.0).to(tl.float32)
        offset = (i // CHANNELS) * STRIDE + i % CHANNELS
        gate = tl.sigmoid(tl.load(z + offset, i < n, 0.0).to(tl.float32))
        if dy is None:
            tl.store(y + i, value * gate, i < n)
        else:
            grad = tl.load(dy + i, i < n, 0.0).to(tl.float32)
            tl.store(dx + i, grad * gate, i < n)
            tl.store(dz + i, (grad * value) * (1.0 - gate) * gate, i < n)


def _reorder(x: Tensor, size: int, reverse: bool) -> Tensor:
    if size not in (4, 8) or not 0 < x.numel() < 2**31 or x.numel() % (4 * _WIDTH):
        raise ValueError("GDN exchange expects complete groups of four rows and CP4 or CP8.")
    tokens = x.numel() // _WIDTH
    shape = (tokens, 1, _WIDTH) if reverse else (size * tokens, _WIDTH // size)
    out = x.new_empty(shape)
    _pack_kernel[(tokens // 4, size)](x.contiguous(), out, tokens, size, reverse, num_warps=4)
    return out


class _Pack(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, size):
        ctx.size = size
        return _reorder(x, size, False)

    @staticmethod
    def backward(ctx, grad):
        return _reorder(grad, ctx.size, True), None


def to_head_parallel(x: Tensor, group, rows: Tensor, inverse: Tensor) -> Tensor:
    """Send a slice of each feature section, then restore document order."""
    received = all_to_all(group, _Pack.apply(x, group.size()))
    return PermuteRows.apply(received.unsqueeze(1), rows, inverse)


def to_context_parallel(x: Tensor, group, rows: Tensor, inverse: Tensor) -> Tensor:
    """Send zigzag rows to their owners, joining the received head shards."""
    send = PermuteRows.apply(x.reshape(rows.numel(), -1), inverse, rows)
    received = all_to_all(group, send)
    return (
        received.view(group.size(), -1, send.size(1))
        .transpose(0, 1)
        .contiguous()
        .view(-1, 1, group.size() * send.size(1))
    )


class SigmoidGate(torch.autograd.Function):
    """Read Z directly from the strided projection view and recompute its sigmoid in backward."""

    @staticmethod
    def forward(ctx, x, z):
        if not (
            x.is_contiguous()
            and x.is_cuda
            and x.device == z.device
            and x.numel() == z.numel()
            and z.ndim == 4
            and z.size(0) == 1
            and z.stride(-1) == 1
            and z.stride(-2) == z.size(-1)
            and 0 < z.size(1) * z.stride(1) < 2**31
        ):
            raise ValueError(
                "GDN sigmoid gate requires contiguous channels in a single packed row."
            )
        ctx.save_for_backward(x, z)
        out = torch.empty_like(x)
        _sigmoid_kernel[(triton.cdiv(x.numel(), 2048),)](
            x, z, out, None, None, None, x.numel(), z.size(2) * z.size(3), z.stride(1)
        )
        return out

    @staticmethod
    def backward(ctx, grad):
        x, z = ctx.saved_tensors
        dx = torch.empty_like(x)
        dz = torch.empty_like(z, memory_format=torch.contiguous_format)
        _sigmoid_kernel[(triton.cdiv(x.numel(), 2048),)](
            x, z, None, grad.contiguous(), dx, dz, x.numel(), z.size(2) * z.size(3), z.stride(1)
        )
        return dx, dz
