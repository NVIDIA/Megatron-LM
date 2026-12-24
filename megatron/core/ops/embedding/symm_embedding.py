# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Generic symmetric-memory token-routed embedding lookup and gradient scatter.

Accelerates any vocabulary-row-sharded embedding table distributed across a
``torch.distributed.ProcessGroup`` that supports ``torch.distributed._symmetric_memory``
(NVLink / MNNVL direct peer access) — such as GTP, Megatron-FSDP, or custom ZeRO-3 /
row-sharded embeddings — replacing full-table all-gather (forward) and full-table
zero/scatter + reduce-scatter (backward) with direct peer-shard reads and FP32
system-scope atomic gradient scatters.

All kernels operate on static tensor shapes and constant device pointer tables allocated
once during warmup, so forward, backward, and gradient flush are fully compatible with
CUDA-graph capture and replay. When Triton or symmetric memory is unavailable for the
supplied process group, :meth:`SymmShardedEmbedding.try_create` returns ``None`` so
callers can fall back transparently.
"""

from __future__ import annotations

import logging
from typing import Optional
from unittest.mock import MagicMock

import torch
import torch.distributed as dist

from megatron.core.utils import log_single_rank, null_decorator, nvtx_range_pop, nvtx_range_push

logger = logging.getLogger(__name__)

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:
    HAVE_TRITON = False
    triton = MagicMock()
    triton.jit = null_decorator
    tl = MagicMock()

try:
    import torch.distributed._symmetric_memory as _symm_mem

    HAVE_SYMM_MEM = True
except ImportError:
    _symm_mem = None
    HAVE_SYMM_MEM = False


_SIGNAL_STRIDE = tl.constexpr(4)
_BARRIER_CLOCK_INTERVAL = tl.constexpr(256)
_BARRIER_TIMEOUT_NS = tl.constexpr(60_000_000_000)
_SUPPORTED_WEIGHT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


@triton.jit
def _check_barrier_timeout(start, polls, LABEL: tl.constexpr):
    polls += 1
    if polls % _BARRIER_CLOCK_INTERVAL == 0:
        now = tl.extra.cuda.globaltimer()
        if (now - start).to(tl.uint64) >= _BARRIER_TIMEOUT_NS:
            tl.inline_asm_elementwise(
                f"trap; // {LABEL}\n", "=l,0", [now], dtype=tl.int64, is_pure=False, pack=1
            )
    return polls


@triton.jit
def _handshake(address, valid, dummy_ptr, compare, flipped, SEM: tl.constexpr, LABEL: tl.constexpr):
    pending = valid
    cmp_val = tl.full(address.shape, compare, dtype=tl.int32)
    val_val = tl.full(address.shape, flipped, dtype=tl.int32)
    start = tl.extra.cuda.globaltimer()
    polls = 0
    while tl.sum(pending.to(tl.int32), 0) > 0:
        target = tl.where(pending, address, dummy_ptr.to(tl.int64)).to(tl.pointer_type(tl.int32))
        previous = tl.atomic_cas(target, cmp_val, val_val, sem=SEM, scope="sys")
        pending = pending & (previous != cmp_val)
        polls = _check_barrier_timeout(start, polls, LABEL)


@triton.jit(do_not_specialize=["rank"])
def _symm_barrier_kernel(signal_bases, dummy_ptr, rank, WORLD: tl.constexpr, BLOCK_P: tl.constexpr):
    """Single-CTA system-scope release/acquire barrier across all ranks in the shard group."""
    tl.debug_barrier()
    peers = tl.arange(0, BLOCK_P)
    valid = peers < WORLD
    signals = signal_bases.to(tl.pointer_type(tl.int64))
    remote = tl.load(signals + peers, mask=valid, other=0) + rank * _SIGNAL_STRIDE
    local = tl.load(signals + rank) + peers * _SIGNAL_STRIDE
    _handshake(remote, valid, dummy_ptr, 0, 1, "release", "symm embedding barrier release")
    _handshake(local, valid, dummy_ptr, 1, 0, "acquire", "symm embedding barrier acquire")
    tl.debug_barrier()


@triton.jit(do_not_specialize=["rank"])
def _symm_embedding_fwd_kernel(
    ids_ptr,
    out_ptr,
    local_weight_ptr,
    weight_peer_ptrs,
    rank,
    v_local,
    hidden,
    total_vocab,
    BLOCK_H: tl.constexpr,
):
    """Gather embedding rows directly from peer symmetric weight shards."""
    tok_idx = tl.program_id(0)
    h_blk = tl.program_id(1)

    tok_id = tl.load(ids_ptr + tok_idx).to(tl.int64)
    valid_tok = (tok_id >= 0) & (tok_id < total_vocab)
    safe_tok = tl.where(valid_tok, tok_id, 0)
    owner = safe_tok // v_local
    local_row = safe_tok - owner * v_local

    remote_base = tl.load(weight_peer_ptrs.to(tl.pointer_type(tl.int64)) + owner)
    peer_base = tl.where(owner == rank, local_weight_ptr.to(tl.int64), remote_base)
    h_offs = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < hidden

    src_ptr = peer_base.to(out_ptr.dtype) + local_row * hidden + h_offs
    vals = tl.load(src_ptr, mask=valid_tok & h_mask, other=0)
    tl.store(out_ptr + tok_idx.to(tl.int64) * hidden + h_offs, vals, mask=h_mask)


@triton.jit(do_not_specialize=["rank", "padding_idx"])
def _symm_embedding_bwd_kernel(
    ids_ptr,
    grad_out_ptr,
    local_grad_ptr,
    grad_peer_ptrs,
    rank,
    v_local,
    hidden,
    total_vocab,
    padding_idx,
    BLOCK_H: tl.constexpr,
):
    """Scatter-accumulate FP32 embedding gradients directly into peer symmetric grad shards."""
    tok_idx = tl.program_id(0)
    h_blk = tl.program_id(1)

    tok_id = tl.load(ids_ptr + tok_idx).to(tl.int64)
    valid_tok = (tok_id >= 0) & (tok_id < total_vocab) & (tok_id != padding_idx)
    safe_tok = tl.where(valid_tok, tok_id, 0)
    owner = safe_tok // v_local
    local_row = safe_tok - owner * v_local

    remote_base = tl.load(grad_peer_ptrs.to(tl.pointer_type(tl.int64)) + owner)
    peer_base = tl.where(owner == rank, local_grad_ptr.to(tl.int64), remote_base)
    h_offs = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < hidden

    grad_vals = tl.load(
        grad_out_ptr + tok_idx.to(tl.int64) * hidden + h_offs, mask=valid_tok & h_mask, other=0.0
    ).to(tl.float32)
    dst_ptr = peer_base.to(tl.pointer_type(tl.float32)) + local_row * hidden + h_offs
    tl.atomic_add(dst_ptr, grad_vals, mask=valid_tok & h_mask, sem="relaxed", scope="sys")


def can_use_symm_embedding(
    local_weight: torch.Tensor,
    group: Optional[dist.ProcessGroup],
    *,
    total_vocab: Optional[int] = None,
) -> bool:
    """Return whether ``local_weight`` and ``group`` meet prerequisites for symmetric lookup."""
    if not (HAVE_TRITON and HAVE_SYMM_MEM):
        return False
    if group is None:
        return False
    world_size = dist.get_world_size(group=group)
    if (
        world_size <= 1
        or not local_weight.is_cuda
        or local_weight.ndim != 2
        or not local_weight.is_contiguous()
        or local_weight.dtype not in _SUPPORTED_WEIGHT_DTYPES
    ):
        return False
    v_local = int(local_weight.shape[0])
    hidden = int(local_weight.shape[1])
    if v_local <= 0 or hidden <= 0:
        return False
    if total_vocab is not None and (total_vocab <= 0 or v_local * world_size < total_vocab):
        return False
    return True


def _validate_nvlink_peer_handle(hdl, world_size: int, min_sig_bytes: int, label: str) -> None:
    """Verify every rank in ``group`` is directly load/store accessible (single NVLink domain)."""
    if (
        hdl.buffer_ptrs_dev == 0
        or hdl.signal_pad_ptrs_dev == 0
        or hdl.signal_pad_size < min_sig_bytes
    ):
        raise RuntimeError(
            f"Symmetric memory {label} handle lacks required peer pointers or signal pad "
            "(all ranks in group must lie within a single NVLink/MNNVL domain)."
        )
    # Device pointer arrays can be non-null even when individual non-NVLink peer entries are 0.
    buf_ptrs = getattr(hdl, "buffer_ptrs", None)
    if buf_ptrs is None or len(buf_ptrs) != world_size or any(int(p) == 0 for p in buf_ptrs):
        raise RuntimeError(
            f"Symmetric memory {label} handle does not expose direct peer pointers for all "
            f"{world_size} ranks (group must lie within a single NVLink/MNNVL domain)."
        )
    sig_ptrs = getattr(hdl, "signal_pad_ptrs", None)
    if sig_ptrs is not None and (len(sig_ptrs) != world_size or any(int(p) == 0 for p in sig_ptrs)):
        raise RuntimeError(
            f"Symmetric memory {label} handle does not expose signal-pad pointers for all "
            f"{world_size} ranks (group must lie within a single NVLink/MNNVL domain)."
        )


class SymmShardedEmbedding:
    """Persistent symmetric-memory windows for a row-sharded 2D embedding table.

    Requires all ranks in ``group`` to reside within a **single NVLink / MNNVL domain**
    supporting direct peer loads, stores, and system-scope atomics via
    ``torch.distributed._symmetric_memory`` (cross-domain InfiniBand/Ethernet groups cannot
    use direct peer pointers; use :meth:`try_create` for automatic fallback).

    Rank ``r`` in ``group`` owns vocabulary rows
    ``[r * v_local, min((r + 1) * v_local, total_vocab))`` of shape ``(v_local, hidden)``.
    The table is parallelism-agnostic: any caller (GTP, Megatron-FSDP, ZeRO-3, or a custom
    distributed module) supplies the shard ``ProcessGroup`` and drives the explicit lifecycle:

    1. :meth:`forward` (lazily calls :meth:`publish_weight` on the first lookup of a step).
    2. :meth:`backward` (lazily zeroes the symmetric FP32 grad shard on the first backward
       and accumulates across multiple calls such as MTP or gradient accumulation).
    3. :meth:`flush_grad` (barriers and folds/returns the local FP32 gradient shard).
    4. :meth:`mark_weight_stale` (at iteration/eval boundaries before weights change).
    """

    def __init__(
        self,
        group: dist.ProcessGroup,
        v_local: int,
        hidden: int,
        dtype: torch.dtype,
        *,
        total_vocab: Optional[int] = None,
        device: Optional[torch.device] = None,
        nvtx_prefix: str = "symm_embedding",
    ) -> None:
        if not (HAVE_TRITON and HAVE_SYMM_MEM):
            raise RuntimeError("Triton and torch.distributed._symmetric_memory are required.")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Cannot initialize SymmShardedEmbedding during CUDA-graph capture.")
        if dtype not in _SUPPORTED_WEIGHT_DTYPES:
            raise ValueError(
                f"Unsupported embedding dtype {dtype}; expected {_SUPPORTED_WEIGHT_DTYPES}."
            )

        self.group = group
        self.world_size = dist.get_world_size(group=group)
        if self.world_size <= 1:
            raise ValueError(
                f"SymmShardedEmbedding requires group world_size > 1, got {self.world_size}."
            )
        self.rank = dist.get_rank(group=group)
        self.block_p = max(2, 1 << (self.world_size - 1).bit_length())
        self.v_local = int(v_local)
        self.hidden = int(hidden)
        self.total_vocab = (
            int(total_vocab) if total_vocab is not None else self.v_local * self.world_size
        )
        if self.v_local <= 0 or self.hidden <= 0 or self.total_vocab <= 0:
            raise ValueError(
                f"Invalid table dimensions v_local={self.v_local}, hidden={self.hidden}, "
                f"total_vocab={self.total_vocab}."
            )
        if self.v_local * self.world_size < self.total_vocab:
            raise ValueError(
                f"v_local * world_size ({self.v_local} * {self.world_size}) "
                f"< total_vocab ({self.total_vocab})."
            )
        self.dtype = dtype
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if device is None
            else torch.device(device)
        )
        self.nvtx_prefix = nvtx_prefix
        self.block_h = min(1024, max(32, triton.next_power_of_2(self.hidden)))

        # Ensure the group's NCCL communicator exists before symmetric rendezvous.
        dist.all_reduce(torch.zeros(1, device=self.device), group=group)
        min_sig_bytes = self.world_size * 4
        last_err: Optional[Exception] = None
        for backend in ("NCCL", "CUDA"):
            try:
                if _symm_mem.get_backend(self.device) != backend:
                    _symm_mem.set_backend(backend)
                w_buf = _symm_mem.empty(
                    (self.v_local, self.hidden), dtype=self.dtype, device=self.device
                )
                w_hdl = _symm_mem.rendezvous(w_buf, group)
                _validate_nvlink_peer_handle(w_hdl, self.world_size, min_sig_bytes, "weight")
                g_buf = _symm_mem.empty(
                    (self.v_local, self.hidden), dtype=torch.float32, device=self.device
                )
                g_hdl = _symm_mem.rendezvous(g_buf, group)
                _validate_nvlink_peer_handle(g_hdl, self.world_size, min_sig_bytes, "grad")
                self.symm_weight_buf = w_buf
                self.weight_hdl = w_hdl
                self.symm_grad_buf = g_buf
                self.grad_hdl = g_hdl
                self.backend = backend
                last_err = None
                break
            except Exception as exc:
                last_err = exc
        if last_err is not None:
            raise RuntimeError(
                "SymmShardedEmbedding requires all ranks in group to lie within a single "
                f"NVLink/MNNVL domain with direct symmetric-memory peer access: {last_err}"
            ) from last_err

        self.weight_peer_ptrs = int(self.weight_hdl.buffer_ptrs_dev)
        self.weight_sig_ptrs = int(self.weight_hdl.signal_pad_ptrs_dev)
        self.grad_peer_ptrs = int(self.grad_hdl.buffer_ptrs_dev)
        self.grad_sig_ptrs = int(self.grad_hdl.signal_pad_ptrs_dev)
        self.barrier_dummy = torch.zeros(1, dtype=torch.int32, device=self.device)

        self.weight_published = False
        self.grad_dirty = False

    @classmethod
    def try_create(
        cls,
        local_weight: torch.Tensor,
        group: Optional[dist.ProcessGroup],
        *,
        total_vocab: Optional[int] = None,
        debug_name: str = "embedding",
        nvtx_prefix: str = "symm_embedding",
    ) -> Optional["SymmShardedEmbedding"]:
        """Create a :class:`SymmShardedEmbedding` for ``local_weight``, or ``None`` on fallback."""
        if torch.cuda.is_current_stream_capturing():
            return None
        if not can_use_symm_embedding(local_weight, group, total_vocab=total_vocab):
            return None
        table: Optional["SymmShardedEmbedding"] = None
        err: Optional[Exception] = None
        try:
            table = cls(
                group=group,
                v_local=int(local_weight.shape[0]),
                hidden=int(local_weight.shape[1]),
                dtype=local_weight.dtype,
                total_vocab=total_vocab,
                device=local_weight.device,
                nvtx_prefix=nvtx_prefix,
            )
        except Exception as exc:
            err = exc

        # Ensure all ranks agree to enable or fall back together (prevents mixed-path hangs).
        ok = torch.tensor(
            [1 if table is not None else 0], dtype=torch.int32, device=local_weight.device
        )
        dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group)
        if int(ok.item()) == 0:
            if table is not None:
                table.destroy()
            reason = (
                str(err)
                if err is not None
                else "one or more peers in group lack direct NVLink/MNNVL symmetric memory access"
            )
            log_single_rank(
                logger, logging.WARNING, f"[SymmEmbedding] falling back for {debug_name}: {reason}"
            )
            return None

        log_single_rank(
            logger,
            logging.INFO,
            f"[SymmEmbedding] enabled for {debug_name} "
            f"(shard=({table.v_local}, {table.hidden}), vocab={table.total_vocab}, "
            f"world={table.world_size}, dtype={table.dtype}, backend={table.backend})",
        )
        return table

    def barrier(self, sig_ptrs: int) -> None:
        """Run a single-CTA system-scope barrier over ``sig_ptrs``."""
        _symm_barrier_kernel[(1,)](
            sig_ptrs,
            self.barrier_dummy,
            self.rank,
            WORLD=self.world_size,
            BLOCK_P=self.block_p,
            num_warps=1,
        )

    def publish_weight(self, local_weight: torch.Tensor, *, force: bool = False) -> None:
        """Copy this rank's weight shard into the symmetric window with pre/post barriers."""
        if self.weight_published and not force:
            return
        # Pre-copy barrier prevents overwriting a shard still read by a prior eval/train step;
        # post-copy barrier publishes this rank's fresh weight shard to all peers.
        self.barrier(self.weight_sig_ptrs)
        self.symm_weight_buf.copy_(local_weight)
        self.barrier(self.weight_sig_ptrs)
        self.weight_published = True

    def mark_weight_stale(self) -> None:
        """Mark the published symmetric weight window stale before weights are updated."""
        self.weight_published = False

    def forward(
        self, ids: torch.Tensor, local_weight: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Lookup ``ids`` directly from peers' symmetric weight shards."""
        nvtx_tag = f"{self.nvtx_prefix}_fwd"
        nvtx_range_push(nvtx_tag)
        if not self.weight_published:
            if local_weight is None:
                raise RuntimeError(
                    "SymmShardedEmbedding.forward requires local_weight when weight "
                    "is not yet published."
                )
            self.publish_weight(local_weight)

        ids_flat = ids.reshape(-1).contiguous()
        num_tokens = ids_flat.numel()
        out = torch.empty((*ids.shape, self.hidden), dtype=self.dtype, device=ids.device)
        if num_tokens > 0:
            grid = (num_tokens, triton.cdiv(self.hidden, self.block_h))
            _symm_embedding_fwd_kernel[grid](
                ids_flat,
                out,
                self.symm_weight_buf,
                self.weight_peer_ptrs,
                self.rank,
                self.v_local,
                self.hidden,
                self.total_vocab,
                BLOCK_H=self.block_h,
                num_warps=8,
            )
        nvtx_range_pop(nvtx_tag)
        return out

    def backward(
        self, ids: torch.Tensor, grad_output: torch.Tensor, *, padding_idx: int = -1
    ) -> None:
        """Scatter-accumulate ``grad_output`` into peer symmetric FP32 gradient shards."""
        nvtx_tag = f"{self.nvtx_prefix}_bwd"
        nvtx_range_push(nvtx_tag)
        if not self.grad_dirty:
            # Pre-zero barrier prevents clobbering a peer's prior flush read; post-zero barrier
            # ensures every peer's grad shard is zeroed before any remote atomic add arrives.
            self.barrier(self.grad_sig_ptrs)
            self.symm_grad_buf.zero_()
            self.barrier(self.grad_sig_ptrs)
            self.grad_dirty = True

        ids_flat = ids.reshape(-1).contiguous()
        grad_flat = grad_output.reshape(-1, self.hidden).contiguous()
        num_tokens = ids_flat.numel()
        if num_tokens > 0:
            grid = (num_tokens, triton.cdiv(self.hidden, self.block_h))
            _symm_embedding_bwd_kernel[grid](
                ids_flat,
                grad_flat,
                self.symm_grad_buf,
                self.grad_peer_ptrs,
                self.rank,
                self.v_local,
                self.hidden,
                self.total_vocab,
                int(padding_idx),
                BLOCK_H=self.block_h,
                num_warps=8,
            )
        nvtx_range_pop(nvtx_tag)

    def flush_grad(
        self,
        dst: Optional[torch.Tensor] = None,
        *,
        scale: float = 1.0,
        accumulate: bool = True,
        out_dtype: Optional[torch.dtype] = None,
    ) -> Optional[torch.Tensor]:
        """Wait for all peers' remote gradient scatters and fold into ``dst`` or return a tensor.

        Returns ``None`` if no gradients were scattered since the last flush.
        When ``dst`` is provided, writes into ``dst`` (accumulating if ``accumulate=True``)
        and returns ``dst``. Otherwise returns a fresh tensor of dtype ``out_dtype or self.dtype``.
        """
        if not self.grad_dirty:
            return None

        nvtx_tag = f"{self.nvtx_prefix}_bwd_flush"
        nvtx_range_push(nvtx_tag)
        # Barrier guarantees every peer's remote atomic adds to this rank's shard are visible.
        self.barrier(self.grad_sig_ptrs)
        if dst is not None:
            if accumulate:
                dst.add_(self.symm_grad_buf, alpha=scale)
            elif scale == 1.0:
                dst.copy_(self.symm_grad_buf)
            elif dst.dtype == torch.float32:
                torch.mul(self.symm_grad_buf, scale, out=dst)
            else:
                dst.copy_(self.symm_grad_buf * scale)
            ret: Optional[torch.Tensor] = dst
        else:
            target_dtype = self.dtype if out_dtype is None else out_dtype
            # Always allocate a fresh tensor so callers never alias self.symm_grad_buf.
            ret = (self.symm_grad_buf * scale).to(target_dtype)

        self.grad_dirty = False
        nvtx_range_pop(nvtx_tag)
        return ret

    def destroy(self) -> None:
        """Release symmetric memory handles and device buffers."""
        self.weight_hdl = None
        self.grad_hdl = None
        self.symm_weight_buf = None
        self.symm_grad_buf = None
        self.barrier_dummy = None
        self.weight_published = False
        self.grad_dirty = False


class SymmShardedEmbeddingFunction(torch.autograd.Function):
    """Parallelism-agnostic autograd Function backed by :class:`SymmShardedEmbedding`."""

    @staticmethod
    def forward(
        ctx,
        ids: torch.Tensor,
        local_weight: torch.Tensor,
        table: SymmShardedEmbedding,
        padding_idx: int,
        grad_scale: float,
        accumulate_grad: bool,
        grad_dst: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Perform symmetric-memory sharded embedding lookup."""
        out = table.forward(ids, local_weight)
        ctx.table = table
        ctx.padding_idx = padding_idx
        ctx.grad_scale = grad_scale
        ctx.accumulate_grad = accumulate_grad
        ctx.grad_dst = grad_dst
        ctx.save_for_backward(ids, local_weight)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        """Scatter-accumulate embedding gradients into peers' symmetric FP32 grad shards."""
        ids, local_weight = ctx.saved_tensors
        table: SymmShardedEmbedding = ctx.table
        table.backward(ids, grad_output, padding_idx=ctx.padding_idx)

        grad_weight = None
        if not ctx.accumulate_grad:
            flushed = table.flush_grad(
                dst=ctx.grad_dst,
                scale=ctx.grad_scale,
                accumulate=True,
                out_dtype=local_weight.dtype,
            )
            if ctx.grad_dst is None:
                grad_weight = flushed
        return None, grad_weight, None, None, None, None, None


def symm_sharded_embedding(
    ids: torch.Tensor,
    local_weight: torch.Tensor,
    table: SymmShardedEmbedding,
    *,
    padding_idx: Optional[int] = None,
    grad_scale: float = 1.0,
    accumulate_grad: bool = False,
    grad_dst: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Autograd embedding lookup over a row-sharded weight via :class:`SymmShardedEmbedding`.

    Requires ``table``'s process group to lie within a single NVLink / MNNVL domain.

    Args:
        ids: Integer token indices of arbitrary shape ``(...)``.
        local_weight: This rank's contiguous 2D embedding weight shard ``(v_local, hidden)``.
        table: Initialized :class:`SymmShardedEmbedding` for the weight's shard group.
        padding_idx: Optional token index whose gradient is masked to zero in backward.
        grad_scale: Scalar multiplier applied when flushing gradients (e.g. ``1.0 / world_size``).
        accumulate_grad: If ``True``, backward scatters into ``table.symm_grad_buf`` and returns
            ``None``; the caller invokes ``table.flush_grad(...)`` once accumulation finishes.
        grad_dst: Optional destination tensor (e.g. FP32 ``main_grad``) to accumulate flushed
            gradients into in-place when ``accumulate_grad=False`` (returns ``None`` to autograd).
    """
    pad_idx = -1 if padding_idx is None else int(padding_idx)
    return SymmShardedEmbeddingFunction.apply(
        ids, local_weight, table, pad_idx, float(grad_scale), bool(accumulate_grad), grad_dst
    )
