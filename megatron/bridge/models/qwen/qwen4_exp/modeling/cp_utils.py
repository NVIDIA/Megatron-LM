# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Context-parallel zigzag metadata, KV gather, and Triton PLE halo convolution for Qwen4-Exp."""

from __future__ import annotations

import weakref
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.distributed as dist
from torch import Tensor

from megatron.core.packed_seq_params import PackedSeqParams, resolve_tp_cp_group
from megatron.core.utils import get_pg_rank, get_pg_size

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:  # pragma: no cover
    triton = None
    tl = None
    HAVE_TRITON = False

_CPU_THD_META_CACHE: dict[tuple, "CPZigzagMeta"] = {}
_THD_META_OWNERS: list[weakref.ref] = []
_SBHD_META_CACHE: dict[tuple, "CPZigzagMeta"] = {}
_GRID_MAP_CACHE: list[tuple[weakref.ref, weakref.ref, weakref.ref, tuple[int, ...]]] = []
_MAX_META_CACHE = 8
_MAX_HALO_PLANS = 16


def clear_cp_meta_cache(cache_owner: object | None = None) -> None:
    """Clear cached zigzag CP metadata (all caches, or for a single ``cache_owner``)."""
    if cache_owner is not None:
        cache = getattr(cache_owner, "_qsa_cp_meta_cache", None)
        if isinstance(cache, dict):
            cache.clear()
        return
    _CPU_THD_META_CACHE.clear()
    _SBHD_META_CACHE.clear()
    for ref in _THD_META_OWNERS:
        owner = ref()
        if owner is not None:
            cache = getattr(owner, "_qsa_cp_meta_cache", None)
            if isinstance(cache, dict):
                cache.clear()
    _THD_META_OWNERS.clear()


def _fallback_build_thd_cp_a2a_perm(
    cu_seqlens: Tensor, cp_size: int, t_global: int
) -> tuple[Tensor, Tensor]:
    cu = cu_seqlens.to(dtype=torch.long)
    t_local = t_global // cp_size
    positions = torch.arange(t_global, device=cu.device)
    seq_idx = torch.bucketize(positions, cu[1:], right=True)
    seq_lens = torch.diff(cu)
    halves = seq_lens // (2 * cp_size)
    local_starts = cu[:-1] // cp_size
    global_starts = cu[:-1]
    half_i = halves[seq_idx]
    pos_in_seq = positions - global_starts[seq_idx]
    natural_chunk = pos_in_seq // half_i
    offset = pos_in_seq - natural_chunk * half_i
    lb_chunk = torch.where(
        natural_chunk < cp_size, 2 * natural_chunk, 4 * cp_size - 2 * natural_chunk - 1
    )
    rank = lb_chunk // 2
    half_within_rank = lb_chunk - 2 * rank
    k = half_within_rank * half_i + offset
    idx = rank * t_local + local_starts[seq_idx] + k
    inv = torch.empty_like(idx)
    inv[idx] = positions
    return idx, inv


try:
    from megatron.core.ssm.gated_delta_net.common import (
        _build_thd_cp_a2a_perm as _mcore_thd_cp_perm,
    )
except Exception:  # pragma: no cover
    _mcore_thd_cp_perm = _fallback_build_thd_cp_a2a_perm


@dataclass
class CPZigzagMeta:
    """Cached per-batch zigzag CP index maps shared across QSA and PLE layers."""

    is_thd: bool
    s_local: int
    s_full: int
    batch_size: int
    cp_size: int
    cp_rank: int
    idx_unzigzag: Tensor
    idx_rezigzag: Tensor
    local_to_global: Tensor
    doc_local: Tensor
    pos_local: Tensor
    doc_starts_local: Tensor
    global_qpos_local: Tensor
    doc_full: Tensor
    pos_full: Tensor
    max_doc_len: int
    cu_phys: Optional[Tensor] = None
    cu_phys_mod4_aligned: bool = False
    halo_plans: dict = field(default_factory=dict, repr=False)
    doc_starts_full: Optional[Tensor] = None
    mrope_cache: Optional[tuple] = None


def get_cp_zigzag_meta_from_cu(
    s_local: int,
    batch_size: int,
    cu_orig: Optional[Tensor],
    cp_group: dist.ProcessGroup,
    device: torch.device,
    *,
    cache_owner: object | None = None,
) -> CPZigzagMeta:
    """Return cached zigzag CP index metadata for THD (``cu_orig``) or unpacked SBHD.

    For THD inputs, caching is scoped to ``cache_owner`` (typically ``PackedSeqParams``) or
    keyed by exact CPU values when ``cu_orig`` is on host memory, preventing stale metadata
    when collectives reuse pre-allocated GPU buffers across microbatches.
    """
    cp_size = get_pg_size(cp_group)
    cp_rank = get_pg_rank(cp_group)
    s_full = s_local * cp_size

    if cu_orig is not None:
        assert batch_size == 1, "THD packing flattens the batch into a single row"
        owner_cache: dict[tuple, CPZigzagMeta] | None = None
        cpu_key: tuple | None = None
        owner_key: tuple | None = None

        if cache_owner is not None:
            owner_cache = getattr(cache_owner, "_qsa_cp_meta_cache", None)
            if owner_cache is None:
                owner_cache = {}
                setattr(cache_owner, "_qsa_cp_meta_cache", owner_cache)
                _THD_META_OWNERS[:] = [ref for ref in _THD_META_OWNERS if ref() is not None]
                _THD_META_OWNERS.append(weakref.ref(cache_owner))
            if cu_orig.device.type == "cpu":
                owner_key = (s_local, cp_size, cp_rank, device, "cpu", tuple(cu_orig.tolist()))
            else:
                owner_key = (
                    s_local,
                    cp_size,
                    cp_rank,
                    device,
                    "gpu",
                    cu_orig.data_ptr(),
                    cu_orig._version,
                    tuple(cu_orig.shape),
                    cu_orig.dtype,
                )
            hit = owner_cache.get(owner_key)
            if hit is not None:
                return hit
        elif cu_orig.device.type == "cpu":
            cpu_key = (s_local, cp_size, cp_rank, device, tuple(cu_orig.tolist()))
            hit = _CPU_THD_META_CACHE.get(cpu_key)
            if hit is not None:
                return hit

        cu_phys = cu_orig.to(device=device, dtype=torch.int64, copy=True).reshape(-1)
        if cu_phys.numel() < 2:
            raise ValueError(f"cu_seqlens must contain at least 2 elements, got {cu_phys.numel()}.")
        cu_start = int(cu_phys[0].item())
        if cu_start != 0:
            raise ValueError(f"cu_seqlens must start at 0, got cu_seqlens[0]={cu_start}.")
        cu_end = int(cu_phys[-1].item())
        if cu_end != s_full:
            raise ValueError(
                f"cu_seqlens[-1] ({cu_end}) must equal full sequence length ({s_full})."
            )
        seq_lens = cu_phys[1:] - cu_phys[:-1]
        if bool((seq_lens < 0).any().item()):
            raise ValueError("cu_seqlens must be non-decreasing (negative document length).")
        if bool(((seq_lens % (2 * cp_size)) != 0).any().item()):
            raise ValueError(
                f"Zigzag CP (cp_size={cp_size}) requires every packed document length to be "
                f"divisible by 2 * cp_size ({2 * cp_size})."
            )
        positions_full = torch.arange(s_full, device=device, dtype=torch.int64)
        doc_full_1d = torch.bucketize(positions_full, cu_phys[1:], right=True).clamp(
            0, cu_phys.numel() - 2
        )
        doc_starts_full = cu_phys[doc_full_1d]
        pos_full_1d = positions_full - doc_starts_full
        max_doc_len = int(seq_lens.max().item()) if seq_lens.numel() > 0 else 0
        cu_phys_mod4_aligned = bool(((cu_phys & 3) == 0).all().item())

        idx_unzigzag, idx_rezigzag = _mcore_thd_cp_perm(cu_phys, cp_size, s_full)
        local_to_global = idx_rezigzag[cp_rank * s_local : (cp_rank + 1) * s_local].contiguous()
        doc_local_1d = doc_full_1d.index_select(0, local_to_global)
        pos_local_1d = pos_full_1d.index_select(0, local_to_global)
        doc_starts_local = doc_starts_full.index_select(0, local_to_global)
        global_qpos_local = doc_starts_local + pos_local_1d

        meta = CPZigzagMeta(
            is_thd=True,
            s_local=s_local,
            s_full=s_full,
            batch_size=1,
            cp_size=cp_size,
            cp_rank=cp_rank,
            idx_unzigzag=idx_unzigzag,
            idx_rezigzag=idx_rezigzag,
            local_to_global=local_to_global,
            doc_local=doc_local_1d.unsqueeze(0).to(torch.int32),
            pos_local=pos_local_1d.unsqueeze(0).to(torch.int32),
            doc_starts_local=doc_starts_local,
            global_qpos_local=global_qpos_local,
            doc_full=doc_full_1d.unsqueeze(0).to(torch.int32),
            pos_full=pos_full_1d.unsqueeze(0).to(torch.int32),
            max_doc_len=max_doc_len,
            cu_phys=cu_phys,
            cu_phys_mod4_aligned=cu_phys_mod4_aligned,
        )
        if owner_cache is not None and owner_key is not None:
            if len(owner_cache) >= _MAX_META_CACHE:
                owner_cache.pop(next(iter(owner_cache)))
            owner_cache[owner_key] = meta
        elif cpu_key is not None:
            if len(_CPU_THD_META_CACHE) >= _MAX_META_CACHE:
                _CPU_THD_META_CACHE.pop(next(iter(_CPU_THD_META_CACHE)))
            _CPU_THD_META_CACHE[cpu_key] = meta
        return meta

    if s_full % (2 * cp_size) != 0:
        raise ValueError(
            f"Zigzag CP (cp_size={cp_size}) requires full sequence length ({s_full}) to be "
            f"divisible by 2 * cp_size ({2 * cp_size})."
        )
    sbhd_key = (s_local, batch_size, cp_size, cp_rank, device)
    cached = _SBHD_META_CACHE.get(sbhd_key)
    if cached is not None:
        return cached

    cu_sbhd = torch.tensor([0, s_full], device=device, dtype=torch.int64)
    idx_unzigzag, idx_rezigzag = _mcore_thd_cp_perm(cu_sbhd, cp_size, s_full)
    local_to_global = idx_rezigzag[cp_rank * s_local : (cp_rank + 1) * s_local].contiguous()

    doc_full = (
        torch.arange(batch_size, device=device, dtype=torch.int32)
        .unsqueeze(1)
        .expand(batch_size, s_full)
        .contiguous()
    )
    pos_full = (
        torch.arange(s_full, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .expand(batch_size, s_full)
        .contiguous()
    )
    doc_local = (
        torch.arange(batch_size, device=device, dtype=torch.int32)
        .unsqueeze(1)
        .expand(batch_size, s_local)
        .contiguous()
    )
    pos_local = (
        local_to_global.to(torch.int32).unsqueeze(0).expand(batch_size, s_local).contiguous()
    )
    doc_starts_local = torch.zeros(batch_size * s_local, device=device, dtype=torch.int64)
    global_qpos_local = pos_local.reshape(-1).to(torch.int64)

    meta = CPZigzagMeta(
        is_thd=False,
        s_local=s_local,
        s_full=s_full,
        batch_size=batch_size,
        cp_size=cp_size,
        cp_rank=cp_rank,
        idx_unzigzag=idx_unzigzag,
        idx_rezigzag=idx_rezigzag,
        local_to_global=local_to_global,
        doc_local=doc_local,
        pos_local=pos_local,
        doc_starts_local=doc_starts_local,
        global_qpos_local=global_qpos_local,
        doc_full=doc_full,
        pos_full=pos_full,
        max_doc_len=s_full,
        cu_phys=None,
        cu_phys_mod4_aligned=True,
    )
    if len(_SBHD_META_CACHE) >= _MAX_META_CACHE:
        _SBHD_META_CACHE.pop(next(iter(_SBHD_META_CACHE)))
    _SBHD_META_CACHE[sbhd_key] = meta
    return meta


def get_cp_zigzag_meta(
    s_local: int,
    batch_size: int,
    packed_seq_params,
    cp_group: dist.ProcessGroup,
    device: torch.device,
) -> CPZigzagMeta:
    """Resolve ``cu_seqlens`` from ``packed_seq_params`` and return :class:`CPZigzagMeta`."""
    cu_orig = None
    if packed_seq_params is not None and packed_seq_params.qkv_format == "thd":
        cu_orig = (
            packed_seq_params.cu_seqlens_q_padded
            if packed_seq_params.cu_seqlens_q_padded is not None
            else packed_seq_params.cu_seqlens_q
        )
    return get_cp_zigzag_meta_from_cu(
        s_local, batch_size, cu_orig, cp_group, device, cache_owner=packed_seq_params
    )


class CPGatherUnzigzag(torch.autograd.Function):
    """Differentiable CP all_gather + un-zigzag along dim 0 (re-zigzag + reduce_scatter bwd)."""

    @staticmethod
    def forward(
        ctx,
        x_local: Tensor,
        cp_group: dist.ProcessGroup,
        idx_unzigzag: Tensor,
        idx_rezigzag: Tensor,
    ) -> Tensor:
        cp_size = cp_group.size()
        s_local = x_local.shape[0]
        x_contig = x_local.contiguous()
        gathered = torch.empty(
            (cp_size * s_local, *x_contig.shape[1:]), dtype=x_contig.dtype, device=x_contig.device
        )
        dist.all_gather_into_tensor(gathered, x_contig, group=cp_group)
        ctx.cp_group = cp_group
        ctx.s_local = s_local
        ctx.save_for_backward(idx_rezigzag)
        return gathered.index_select(0, idx_unzigzag)

    @staticmethod
    def backward(ctx, grad_full: Optional[Tensor]):
        if grad_full is None:
            return None, None, None, None
        (idx_rezigzag,) = ctx.saved_tensors
        grad_reordered = grad_full.index_select(0, idx_rezigzag).contiguous()
        grad_local = torch.empty(
            (ctx.s_local, *grad_reordered.shape[1:]),
            dtype=grad_reordered.dtype,
            device=grad_reordered.device,
        )
        dist.reduce_scatter_tensor(
            grad_local, grad_reordered, op=dist.ReduceOp.SUM, group=ctx.cp_group
        )
        return grad_local, None, None, None


def gather_unzigzag_nograd(
    x_local: Tensor, cp_group: dist.ProcessGroup, idx_unzigzag: Tensor
) -> Tensor:
    """No-grad CP all_gather + un-zigzag along dim 0."""
    x_contig = x_local.detach().contiguous()
    gathered = torch.empty(
        (cp_group.size() * x_contig.shape[0], *x_contig.shape[1:]),
        dtype=x_contig.dtype,
        device=x_contig.device,
    )
    dist.all_gather_into_tensor(gathered, x_contig, group=cp_group)
    return gathered.index_select(0, idx_unzigzag)


class _AllToAllHalo(torch.autograd.Function):
    """Differentiable unequal-split ``all_to_all_single`` for sparse PLE conv halos."""

    @staticmethod
    def forward(
        ctx,
        group: dist.ProcessGroup,
        send_buf: Tensor,
        recv_splits: list[int],
        send_splits: list[int],
    ) -> Tensor:
        ctx.group = group
        ctx.recv_splits = recv_splits
        ctx.send_splits = send_splits
        if group.size() == 1:
            return send_buf
        send_contig = send_buf.contiguous()
        recv_buf = send_contig.new_empty((sum(recv_splits), *send_contig.shape[1:]))
        dist.all_to_all_single(
            recv_buf,
            send_contig,
            output_split_sizes=recv_splits,
            input_split_sizes=send_splits,
            group=group,
        )
        return recv_buf

    @staticmethod
    def backward(ctx, grad_recv: Optional[Tensor]):
        if grad_recv is None:
            return None, None, None, None
        if ctx.group.size() == 1:
            return None, grad_recv, None, None
        grad_contig = grad_recv.contiguous()
        grad_send = grad_contig.new_empty((sum(ctx.send_splits), *grad_contig.shape[1:]))
        dist.all_to_all_single(
            grad_send,
            grad_contig,
            output_split_sizes=ctx.send_splits,
            input_split_sizes=ctx.recv_splits,
            group=ctx.group,
        )
        return None, grad_send, None, None


@dataclass
class _PLEHaloPlan:
    total_edges: int
    send_local_idx: Tensor
    send_splits: list[int]
    recv_splits: list[int]
    tap_pool_idx: tuple[Optional[Tensor], ...]
    tap_valid: tuple[Optional[Tensor], ...]
    fwd_idx: Optional[Tensor] = None
    bwd_idx: Optional[Tensor] = None


if HAVE_TRITON:

    @triton.jit
    def _ple_conv_gather_mul_sum_kernel(
        src_ptr, w_kd_ptr, idx_ptr, out_ptr, S_out, B, D, K: tl.constexpr, BLOCK_D: tl.constexpr
    ):
        """Zero-intermediate gather-multiply-sum over ``K`` causal dilated taps."""
        r = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        pid_d = tl.program_id(2).to(tl.int64)
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d_offs < D

        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        idx_base = idx_ptr + r * K
        bd_stride = tl.cast(B, tl.int64) * tl.cast(D, tl.int64)
        b_off = tl.cast(b, tl.int64) * tl.cast(D, tl.int64)
        d_i64 = tl.cast(D, tl.int64)
        for k in tl.static_range(0, K):
            src_r = tl.load(idx_base + k).to(tl.int64)
            if src_r >= 0:
                x_val = tl.load(
                    src_ptr + src_r * bd_stride + b_off + d_offs, mask=d_mask, other=0.0
                ).to(tl.float32)
                w_val = tl.load(w_kd_ptr + k * d_i64 + d_offs, mask=d_mask, other=0.0).to(
                    tl.float32
                )
                acc += x_val * w_val
        tl.store(
            out_ptr + r * bd_stride + b_off + d_offs, acc.to(out_ptr.dtype.element_ty), mask=d_mask
        )

    @triton.jit
    def _ple_conv_dw_partial_kernel(
        x_pool_ptr,
        dy_ptr,
        fwd_idx_ptr,
        part_dw_ptr,
        S_out,
        B,
        D,
        CHUNK_T,
        K: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Zero-atomic per-partition FP32 weight gradient accumulation for PLE conv."""
        pid_s = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        k = tl.program_id(2).to(tl.int64)
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d_offs < D

        t_start = pid_s * CHUNK_T
        t_end = tl.minimum(t_start + CHUNK_T, S_out)
        bd_stride = tl.cast(B, tl.int64) * tl.cast(D, tl.int64)
        d_i64 = tl.cast(D, tl.int64)

        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for t in range(t_start, t_end):
            t64 = tl.cast(t, tl.int64)
            src_r = tl.load(fwd_idx_ptr + t64 * K + k).to(tl.int64)
            if src_r >= 0:
                for b in range(0, B):
                    b_off = tl.cast(b, tl.int64) * d_i64
                    dy_val = tl.load(
                        dy_ptr + t64 * bd_stride + b_off + d_offs, mask=d_mask, other=0.0
                    ).to(tl.float32)
                    x_val = tl.load(
                        x_pool_ptr + src_r * bd_stride + b_off + d_offs, mask=d_mask, other=0.0
                    ).to(tl.float32)
                    acc += dy_val * x_val
        tl.store(part_dw_ptr + (pid_s * K + k) * d_i64 + d_offs, acc, mask=d_mask)


class FusedPLEHaloConv(torch.autograd.Function):
    """Fused zero-intermediate Triton forward + zero-atomic backward for PLE causal dilated conv."""

    @staticmethod
    def forward(
        ctx, x_pool: Tensor, weight_dk: Tensor, fwd_idx: Tensor, bwd_idx: Tensor, kernel_size: int
    ) -> Tensor:
        x_pool_c = x_pool if x_pool.is_contiguous() else x_pool.contiguous()
        w_kd = weight_dk.transpose(0, 1).contiguous()
        s_out = int(fwd_idx.shape[0])
        b_sz = int(x_pool_c.shape[1])
        d_sz = int(x_pool_c.shape[2])
        out = torch.empty((s_out, b_sz, d_sz), dtype=x_pool_c.dtype, device=x_pool_c.device)
        if s_out > 0 and b_sz > 0 and d_sz > 0:
            block_d = min(1024, triton.next_power_of_2(d_sz))
            warps = 8 if block_d >= 512 else 4
            grid = (s_out, b_sz, triton.cdiv(d_sz, block_d))
            with torch.cuda.device(x_pool_c.device):
                _ple_conv_gather_mul_sum_kernel[grid](
                    x_pool_c,
                    w_kd,
                    fwd_idx,
                    out,
                    s_out,
                    b_sz,
                    d_sz,
                    K=kernel_size,
                    BLOCK_D=block_d,
                    num_warps=warps,
                )
        ctx.save_for_backward(x_pool_c, w_kd, fwd_idx, bwd_idx)
        ctx.kernel_size = kernel_size
        ctx.weight_dtype = weight_dk.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out: Optional[Tensor]):
        if grad_out is None:
            return None, None, None, None, None
        x_pool_c, w_kd, fwd_idx, bwd_idx = ctx.saved_tensors
        kernel_size = ctx.kernel_size
        dy_c = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        s_out, b_sz, d_sz = dy_c.shape
        s_pool = int(x_pool_c.shape[0])

        dx_pool = None
        if ctx.needs_input_grad[0]:
            dx_pool = torch.empty(
                (s_pool, b_sz, d_sz), dtype=x_pool_c.dtype, device=x_pool_c.device
            )
            if s_pool > 0 and b_sz > 0 and d_sz > 0:
                block_d = min(1024, triton.next_power_of_2(d_sz))
                warps = 8 if block_d >= 512 else 4
                grid = (s_pool, b_sz, triton.cdiv(d_sz, block_d))
                with torch.cuda.device(x_pool_c.device):
                    _ple_conv_gather_mul_sum_kernel[grid](
                        dy_c,
                        w_kd,
                        bwd_idx,
                        dx_pool,
                        s_pool,
                        b_sz,
                        d_sz,
                        K=kernel_size,
                        BLOCK_D=block_d,
                        num_warps=warps,
                    )

        dw = None
        if ctx.needs_input_grad[1]:
            if s_out > 0 and b_sz > 0 and d_sz > 0:
                block_d = min(256, triton.next_power_of_2(d_sz))
                warps = 4 if block_d >= 128 else 2
                num_splits = min(64, max(1, triton.cdiv(s_out, 128)))
                chunk_t = triton.cdiv(s_out, num_splits)
                part_dw = torch.empty(
                    (num_splits, kernel_size, d_sz), dtype=torch.float32, device=x_pool_c.device
                )
                grid_dw = (num_splits, triton.cdiv(d_sz, block_d), kernel_size)
                with torch.cuda.device(x_pool_c.device):
                    _ple_conv_dw_partial_kernel[grid_dw](
                        x_pool_c,
                        dy_c,
                        fwd_idx,
                        part_dw,
                        s_out,
                        b_sz,
                        d_sz,
                        chunk_t,
                        K=kernel_size,
                        BLOCK_D=block_d,
                        num_warps=warps,
                    )
                dw = part_dw.sum(dim=0).transpose(0, 1).to(ctx.weight_dtype)
            else:
                dw = torch.zeros(
                    (d_sz, kernel_size), dtype=ctx.weight_dtype, device=x_pool_c.device
                )

        return dx_pool, dw, None, None, None


def _resolve_ple_comm_context(
    ple,
    cp_group: dist.ProcessGroup,
    device: torch.device,
    *,
    tp_cp_group: Optional[dist.ProcessGroup] = None,
    packed_seq_params: Optional[PackedSeqParams] = None,
):
    """Return ``(comm_group, tp_eff, tp_rank_eff, logical_to_group_tuple)``."""
    cp_size = get_pg_size(cp_group)
    use_sp = bool(ple.config.sequence_parallel) and get_pg_size(ple.tp_group) > 1
    if not use_sp:
        return cp_group, 1, 0, tuple(range(cp_size))

    tp_group = ple.tp_group
    tp_size = get_pg_size(tp_group)
    tp_rank = get_pg_rank(tp_group)
    if tp_cp_group is None:
        tp_cp_group = resolve_tp_cp_group(
            getattr(ple, "_tp_cp_group", None),
            packed_seq_params,
            sequence_parallel=True,
            tp_group=tp_group,
        )
    if tp_cp_group is None:
        from megatron.core import parallel_state

        tp_cp_group = parallel_state.get_tensor_and_context_parallel_group(check_initialized=False)
    if tp_cp_group is None:
        raise RuntimeError("CP+SP PLE requires pg_collection.tp_cp or initialized tp_cp_group.")

    alive = []
    cached = None
    for r_cp, r_tp, r_tpcp, mapping_val in _GRID_MAP_CACHE:
        o_cp, o_tp, o_tpcp = r_cp(), r_tp(), r_tpcp()
        if o_cp is not None and o_tp is not None and o_tpcp is not None:
            alive.append((r_cp, r_tp, r_tpcp, mapping_val))
            if o_cp is cp_group and o_tp is tp_group and o_tpcp is tp_cp_group:
                cached = mapping_val
    _GRID_MAP_CACHE[:] = alive[-_MAX_META_CACHE:]
    if cached is not None:
        return tp_cp_group, tp_size, tp_rank, cached

    try:
        from megatron.core.context_parallel.layout import _get_layout_parallel_context

        ctx = _get_layout_parallel_context(cp_group, True, tp_group, tp_cp_group)
        mapping = ctx.group_rank_by_logical_rank
    except (ImportError, AttributeError):
        group_size = tp_cp_group.size()
        local_coord = torch.tensor(
            [get_pg_rank(cp_group), tp_rank], dtype=torch.int64, device=device
        )
        all_coords = torch.empty((group_size, 2), dtype=torch.int64, device=device)
        dist.all_gather_into_tensor(all_coords, local_coord, group=tp_cp_group)
        table = [0] * (cp_size * tp_size)
        for g_rank, (c_r, t_r) in enumerate(all_coords.tolist()):
            table[c_r * tp_size + t_r] = g_rank
        mapping = tuple(table)

    _GRID_MAP_CACHE.append(
        (weakref.ref(cp_group), weakref.ref(tp_group), weakref.ref(tp_cp_group), mapping)
    )
    return tp_cp_group, tp_size, tp_rank, mapping


@torch.no_grad()
def _get_ple_halo_plan(
    meta: CPZigzagMeta,
    kernel_size: int,
    dilation: int,
    s_sp: int,
    tp_eff: int,
    tp_rank_eff: int,
    logical_to_group: tuple[int, ...],
) -> _PLEHaloPlan:
    if s_sp * tp_eff != meta.s_local:
        raise ValueError(
            f"PLE sequence-parallel chunk size s_sp ({s_sp}) * tp_eff ({tp_eff}) "
            f"must equal meta.s_local ({meta.s_local})."
        )
    plan_key = (kernel_size, dilation, s_sp, tp_eff, tp_rank_eff, logical_to_group)
    cached = meta.halo_plans.get(plan_key)
    if cached is not None:
        return cached

    device = meta.idx_unzigzag.device
    s_full = meta.s_full
    group_size = meta.cp_size * tp_eff
    my_logical = meta.cp_rank * tp_eff + tp_rank_eff

    owner_logical = torch.div(meta.idx_unzigzag, s_sp, rounding_mode="floor")
    owner_local = meta.idx_unzigzag - owner_logical * s_sp
    pos_full_1d = meta.pos_full[0].to(torch.int64)
    l2g = torch.tensor(logical_to_group, dtype=torch.int64, device=device)

    edge_chunks = []
    for tap in range(kernel_size - 1):
        offset = (kernel_size - 1 - tap) * dilation
        if offset <= 0 or offset >= s_full:
            continue
        dst_l = owner_logical[offset:]
        src_l = owner_logical[:-offset]
        need = (pos_full_1d[offset:] >= offset) & (src_l != dst_l)
        if need.any():
            src_g = torch.nonzero(need, as_tuple=False).flatten()
            edge_chunks.append(dst_l[need] * s_full + src_g)

    if edge_chunks:
        edges = torch.unique(torch.cat(edge_chunks, dim=0), sorted=True)
    else:
        edges = torch.empty(0, dtype=torch.int64, device=device)

    total_edges = int(edges.numel())
    if total_edges > 0:
        edge_dst_l = torch.div(edges, s_full, rounding_mode="floor")
        edge_src_g = edges - edge_dst_l * s_full
        edge_src_l = owner_logical.index_select(0, edge_src_g)

        send_mask = edge_src_l == my_logical
        if send_mask.any():
            s_dst_g = l2g.index_select(0, edge_dst_l[send_mask])
            s_src_g = edge_src_g[send_mask]
            s_order = torch.argsort(s_dst_g * s_full + s_src_g, stable=True)
            s_dst_g = s_dst_g.index_select(0, s_order)
            s_src_g = s_src_g.index_select(0, s_order)
            send_local_idx = owner_local.index_select(0, s_src_g)
            send_splits = torch.bincount(s_dst_g, minlength=group_size).tolist()
        else:
            send_local_idx = torch.empty(0, dtype=torch.int64, device=device)
            send_splits = [0] * group_size

        recv_mask = edge_dst_l == my_logical
        if recv_mask.any():
            r_src_grp = l2g.index_select(0, edge_src_l[recv_mask])
            r_src_g = edge_src_g[recv_mask]
            r_order = torch.argsort(r_src_grp * s_full + r_src_g, stable=True)
            r_src_grp = r_src_grp.index_select(0, r_order)
            recv_src_g = r_src_g.index_select(0, r_order)
            recv_splits = torch.bincount(r_src_grp, minlength=group_size).tolist()
            recv_g_sorted, recv_sort_perm = torch.sort(recv_src_g, stable=True)
        else:
            recv_splits = [0] * group_size
            recv_g_sorted = torch.empty(0, dtype=torch.int64, device=device)
            recv_sort_perm = torch.empty(0, dtype=torch.int64, device=device)
    else:
        send_local_idx = torch.empty(0, dtype=torch.int64, device=device)
        send_splits = [0] * group_size
        recv_splits = [0] * group_size
        recv_g_sorted = torch.empty(0, dtype=torch.int64, device=device)
        recv_sort_perm = torch.empty(0, dtype=torch.int64, device=device)

    sp_start = tp_rank_eff * s_sp
    my_global = meta.local_to_global[sp_start : sp_start + s_sp]
    my_pos = pos_full_1d.index_select(0, my_global)

    tap_pool_idx: list[Optional[Tensor]] = []
    tap_valid: list[Optional[Tensor]] = []
    for tap in range(kernel_size):
        offset = (kernel_size - 1 - tap) * dilation
        if offset == 0:
            tap_pool_idx.append(None)
            tap_valid.append(None)
            continue
        valid = my_pos >= offset
        src_g = (my_global - offset).clamp_min(0)
        src_l = owner_logical.index_select(0, src_g)
        is_local = src_l == my_logical
        pool_idx = torch.zeros(s_sp, dtype=torch.int64, device=device)
        local_valid = valid & is_local
        if local_valid.any():
            pool_idx[local_valid] = owner_local.index_select(0, src_g[local_valid])
        remote_valid = valid & (~is_local)
        if remote_valid.any():
            r_pos = torch.searchsorted(recv_g_sorted, src_g[remote_valid])
            pool_idx[remote_valid] = s_sp + recv_sort_perm.index_select(0, r_pos)
        tap_pool_idx.append(pool_idx)
        tap_valid.append(valid)

    n_recv = sum(recv_splits) if total_edges > 0 else 0
    s_pool = s_sp + n_recv
    fwd_idx = torch.full((s_sp, kernel_size), -1, dtype=torch.int32, device=device)
    bwd_idx = torch.full((s_pool, kernel_size), -1, dtype=torch.int32, device=device)
    t_arange = torch.arange(s_sp, dtype=torch.int32, device=device)
    for tap in range(kernel_size):
        p_idx = tap_pool_idx[tap]
        if p_idx is None:
            fwd_idx[:, tap] = t_arange
            bwd_idx[:s_sp, tap] = t_arange
        else:
            valid = tap_valid[tap]
            p_i32 = p_idx.to(torch.int32)
            fwd_idx[:, tap] = torch.where(valid, p_i32, -1)
            if valid.any():
                bwd_idx[p_idx[valid], tap] = t_arange[valid]

    plan = _PLEHaloPlan(
        total_edges=total_edges,
        send_local_idx=send_local_idx,
        send_splits=send_splits,
        recv_splits=recv_splits,
        tap_pool_idx=tuple(tap_pool_idx),
        tap_valid=tuple(tap_valid),
        fwd_idx=fwd_idx,
        bwd_idx=bwd_idx,
    )
    if len(meta.halo_plans) >= _MAX_HALO_PLANS and plan_key not in meta.halo_plans:
        meta.halo_plans.pop(next(iter(meta.halo_plans)))
    meta.halo_plans[plan_key] = plan
    return plan


def cp_causal_dilated_conv(
    ple,
    x: Tensor,
    *,
    cp_group: Optional[dist.ProcessGroup] = None,
    tp_cp_group: Optional[dist.ProcessGroup] = None,
    packed_seq_params: Optional[PackedSeqParams] = None,
) -> Tensor:
    """CP-sharded causal dilated depthwise conv via sparse AllToAll halo + Triton gather-mul-sum."""
    from megatron.core.utils import ensure_params_ready

    ensure_params_ready((ple.conv1d.weight,))
    s_sp = x.shape[0]
    meta = ple._cp_ple_meta
    kernel_size, dilation = ple.conv_kernel_size, ple.conv_dilation
    weight = ple.conv1d.weight.squeeze(1).to(x.dtype)  # [D, K]

    if ple.halo == 0:
        out = torch.zeros_like(x, dtype=torch.float32)
        for tap in range(kernel_size):
            out = out + x.float() * weight[:, tap].float()
        return out.to(x.dtype)

    active_cp_group = (
        cp_group if cp_group is not None else getattr(ple, "_active_cp_group", None) or ple.cp_group
    )
    active_tp_cp_group = (
        tp_cp_group if tp_cp_group is not None else getattr(ple, "_active_tp_cp_group", None)
    )
    comm_group, tp_eff, tp_rank_eff, logical_to_group = _resolve_ple_comm_context(
        ple,
        active_cp_group,
        x.device,
        tp_cp_group=active_tp_cp_group,
        packed_seq_params=packed_seq_params,
    )
    plan = _get_ple_halo_plan(
        meta, kernel_size, dilation, s_sp, tp_eff, tp_rank_eff, logical_to_group
    )

    if plan.total_edges > 0:
        send_buf = x.index_select(0, plan.send_local_idx)
        recv_buf = _AllToAllHalo.apply(comm_group, send_buf, plan.recv_splits, plan.send_splits)
        x_pool = torch.cat([x, recv_buf], dim=0)
    else:
        x_pool = x

    if (
        HAVE_TRITON
        and x_pool.is_cuda
        and plan.fwd_idx is not None
        and plan.bwd_idx is not None
        and 1 <= kernel_size <= 8
    ):
        return FusedPLEHaloConv.apply(x_pool, weight, plan.fwd_idx, plan.bwd_idx, kernel_size)

    out = torch.zeros_like(x, dtype=torch.float32)
    for tap in range(kernel_size):
        pool_idx = plan.tap_pool_idx[tap]
        if pool_idx is None:
            out = out + x.float() * weight[:, tap].float()
        else:
            src = x_pool.index_select(0, pool_idx)
            valid = plan.tap_valid[tap].view(-1, 1, 1)
            out = out + torch.where(valid, src.float(), 0.0) * weight[:, tap].float()
    return out.to(x.dtype)


__all__ = [
    "CPGatherUnzigzag",
    "CPZigzagMeta",
    "FusedPLEHaloConv",
    "HAVE_TRITON",
    "clear_cp_meta_cache",
    "cp_causal_dilated_conv",
    "gather_unzigzag_nograd",
    "get_cp_zigzag_meta",
    "get_cp_zigzag_meta_from_cu",
]
