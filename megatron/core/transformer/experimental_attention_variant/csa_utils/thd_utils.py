# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Native packed-THD indexing shared by DSv4 and CSA2.

Common helpers define segment indices, compression groups and static capacity.
CSA2 layouts add validity masks, rotary positions and metadata snapshots
for shared state. Logical cumulative lengths describe valid sequence prefixes;
padded cumulative lengths describe physical addresses. As in DSv4, a dummy
sequence registered in both sets of prefixes is processed as an ordinary sequence.
"""

import os
from dataclasses import dataclass
from typing import Callable

import torch
from torch import Tensor

from megatron.core.env_flags import env_flag
from megatron.core.packed_seq_params import PackedSeqParams


def batch_of_row(cu_seqlens_q: Tensor, total_q: int | None = None) -> Tensor:
    """For a THD-packed query of length ``total_q``, return a ``(total_q,)``
    int64 tensor where entry ``i`` is the index of the segment that owns
    query row ``i`` (i.e. the unique ``b`` with
    ``cu_seqlens_q[b] <= i < cu_seqlens_q[b+1]``).

    When ``total_q`` exceeds ``cu_seqlens_q[-1]`` (e.g. after
    ``pad_thd_for_cuda_graph`` pads token tensors to a static capacity),
    orphan rows are clamped to the last segment so the returned indices
    are always in ``[0, B-1]`` and never cause OOB on per-segment arrays.

    Used by every helper that needs to translate between per-row indices
    and per-segment cumulative tensors.

    Args:
        cu_seqlens_q: ``(B+1,)`` int — cumulative Q lengths.
        total_q: optional row count override; defaults to
            ``int(cu_seqlens_q[-1].item())`` (forces a GPU→CPU sync).

    Returns:
        ``(total_q,)`` int64.
    """
    if total_q is None:
        total_q = int(cu_seqlens_q[-1].item())
    num_sequences = cu_seqlens_q.shape[0] - 1
    row_idx = torch.arange(total_q, device=cu_seqlens_q.device, dtype=torch.int64)
    return torch.bucketize(row_idx, cu_seqlens_q[1:], right=True).clamp(
        max=max(num_sequences - 1, 0)
    )


def get_thd_compressed_capacity(
    total_tokens: int, max_seqlen: int, num_sequences: int, ratio: int
) -> int:
    """Return DSv4's host-known upper bound on packed compressed rows.

    The bound uses both physical token capacity and sequence metadata capacity,
    without reading cumulative lengths from the device. The exact compressed
    endpoint remains in the device-side compressed cumulative lengths.
    """
    return min(int(total_tokens) // ratio, num_sequences * (int(max_seqlen) // ratio))


def get_thd_compressed_cu_seqlens(cu_seqlens: Tensor, ratio: int) -> Tensor:
    """Return physical compressed prefixes, dropping each segment's incomplete tail."""
    seq_lens = cu_seqlens[1:] - cu_seqlens[:-1]
    seg_compressed_lens = seq_lens // ratio
    return torch.cat(
        [
            torch.zeros(1, dtype=cu_seqlens.dtype, device=cu_seqlens.device),
            seg_compressed_lens.cumsum(0).to(cu_seqlens.dtype),
        ]
    )


def get_thd_compressed_group_indices(
    cu_seqlens: Tensor, cu_seqlens_compressed: Tensor, ratio: int, total_comp: int
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Map compressed capacity rows to DSv4's per-segment token groups.

    Args:
        cu_seqlens: Physical token prefixes, shape [num_sequences + 1].
        cu_seqlens_compressed: Physical compressed prefixes of matching shape.
        ratio: Number of source tokens per compressed group.
        total_comp: Host-known compressed capacity, possibly beyond the true
            compressed endpoint.

    Returns:
        ``(gather_idx, local_pos, batch_ids, valid_comp)``. Gather indices have
        shape [total_comp, ratio]; the other tensors have shape [total_comp].
        ``local_pos`` is a sequence-local group ID, before multiplication by the
        ratio for rotary positions. Unused capacity rows retain DSv4's gather
        indices [0, ..., ratio - 1], local position zero, and valid_comp=False.
        Validity here describes physical groups, not logical token padding.
    """
    device = cu_seqlens.device
    row_idx = torch.arange(total_comp, device=device, dtype=cu_seqlens_compressed.dtype)
    batch_ids = batch_of_row(cu_seqlens_compressed, total_q=total_comp)
    valid_comp = row_idx < cu_seqlens_compressed[-1]
    local_pos = row_idx - cu_seqlens_compressed[batch_ids]
    local_pos = torch.where(valid_comp, local_pos, torch.zeros_like(local_pos))
    base = cu_seqlens[batch_ids].unsqueeze(1) + local_pos.unsqueeze(1) * ratio
    base = torch.where(valid_comp.unsqueeze(1), base, torch.zeros_like(base))
    offsets = torch.arange(ratio, device=device, dtype=base.dtype).unsqueeze(0)
    gather_idx = base + offsets
    return gather_idx, local_pos, batch_ids, valid_comp


# THD padding rows must reach the attention kernels and the following projection as zeros.
# With MCORE_CSA2_SPARSE_PAD_ZERO on (the default), CSA2 writes zeros into only those rows,
# in place, instead of building a masked copy of each whole tensor; =0 restores masked_fill.
# Both write the same +0 values, so results are bit-identical.
SPARSE_PAD_ZERO = env_flag("MCORE_CSA2_SPARSE_PAD_ZERO", True)

# MCORE_CSA2_FUSED_PAD_MASK=1 (opt-in; read once at import) makes CSA2's THD padding-row work one
# launch per step (up to three tensors each), with work that follows the padding rows instead of
# whole tensors (the Triton kernels of megatron.core.ops.attention.csa.padding_rows): the
# padding-row list (padding_rows), zeroing the listed rows (zero_rows_, zero_padding_rows_ and the
# gradient hooks), saving and restoring the backward's rows (zero_backward_padding_rows_), and
# masked copies (mask_padding_rows). CSA2 also masks x and qr only in the layers that read them
# (its Full and Reindex layers). Every write is the same as the default path's (row copies as
# integer words, +0 zeros), so results are bit-identical. Only contiguous CUDA tensors take the
# kernels; others keep the ATen ops.
FUSED_PAD_MASK = env_flag("MCORE_CSA2_FUSED_PAD_MASK", False)
_PAD_KERNELS = None


def _pad_kernels():
    """The padding-row kernels, imported on first use (they need Triton)."""
    global _PAD_KERNELS
    if _PAD_KERNELS is None:
        from megatron.core.ops.attention.csa import padding_rows as kernels

        _PAD_KERNELS = kernels
    return _PAD_KERNELS


def _fused_pad_rows(*tensors: Tensor) -> bool:
    """Whether the fused padding-row kernels handle ``tensors`` (MCORE_CSA2_FUSED_PAD_MASK)."""
    return FUSED_PAD_MASK and all(t.is_cuda and t.is_contiguous() for t in tensors)


def _pad_row_capacity() -> int:
    """Parse MCORE_CSA2_PAD_ROW_CAPACITY, a positive integer (default 512)."""
    value = os.environ.get("MCORE_CSA2_PAD_ROW_CAPACITY")
    if value is None:
        return 512
    try:
        capacity = int(value)
    except ValueError:
        capacity = 0
    if capacity < 1:
        raise ValueError(
            f"Environment variable MCORE_CSA2_PAD_ROW_CAPACITY={value!r} is not a positive integer"
        )
    return capacity


# Static number of padding rows one zeroing call handles (the row list has a fixed shape, so
# it can be captured in CUDA graphs). More padding rows in one call trip a device assert.
PAD_ROW_CAPACITY = _pad_row_capacity()


def padding_rows(invalid: Tensor) -> tuple[Tensor, Tensor]:
    """List the rows flagged in ``invalid`` (one flag per row) for :func:`zero_rows_`.

    The list has a static shape and is built without host syncs, so it can run inside CUDA
    graphs. Returns ``rows`` of length ``PAD_ROW_CAPACITY`` and a per-entry ``keep`` flag.
    Unused entries name the first valid row with ``keep`` set, so writing that row back
    leaves it unchanged; when every row is padding, they name row 0 with ``keep`` unset.
    """
    invalid = invalid.reshape(-1)
    count = invalid.numel()
    capacity = PAD_ROW_CAPACITY
    message = (
        "CSA2 THD padding rows exceed MCORE_CSA2_PAD_ROW_CAPACITY; raise it or set "
        "MCORE_CSA2_SPARSE_PAD_ZERO=0"
    )
    if invalid.dtype == torch.bool and _fused_pad_rows(invalid):
        # The same list and device assert from one kernel (MCORE_CSA2_FUSED_PAD_MASK).
        return _pad_kernels().padding_rows(invalid, capacity, message)
    position = invalid.cumsum(0) - 1
    if count:
        torch._assert_async(position[-1] < capacity, message)
    slot = torch.where(invalid & (position < capacity), position, capacity)
    rows = torch.full((capacity + 1,), -1, dtype=torch.long, device=invalid.device)
    rows = rows.scatter(0, slot, torch.arange(count, device=invalid.device))[:capacity]
    used = rows >= 0
    if count:
        # index_select, not invalid[anchor]: indexing with a 0-dim tensor syncs with the host.
        anchor = (~invalid).int().argmax().view(1)
        anchor_valid = ~invalid.index_select(0, anchor)
    else:
        anchor = torch.zeros(1, dtype=torch.long, device=invalid.device)
        anchor_valid = torch.zeros(1, dtype=torch.bool, device=invalid.device)
    keep = ~used & anchor_valid
    return torch.where(used, rows, anchor), keep


def zero_rows_(tensor: Tensor, rows: Tensor, keep: Tensor) -> Tensor:
    """Zero ``tensor[rows]`` where ``keep`` is unset, in place along dim 0, outside autograd.

    Writes go through ``.data``, so tensors that other autograd nodes saved stay usable;
    callers keep the gradients of padding rows at zero themselves (see
    :func:`zero_padding_rows_`). Returns ``tensor``.
    """
    if tensor.numel() == 0:
        # Empty THD batches: view(0, -1) is ambiguous, and padding_rows names row 0.
        return tensor
    if _fused_pad_rows(tensor):
        _pad_kernels().zero_rows_((tensor,), rows, keep)
        return tensor
    flat = tensor.data.view(tensor.shape[0], -1)
    # where, not a 0/1 product: padding rows may hold NaN or inf, and NaN * 0 is NaN.
    flat.index_copy_(0, rows, torch.where(keep[:, None], flat.index_select(0, rows), 0))
    return tensor


def save_rows(tensor: Tensor, rows: Tensor) -> Tensor | None:
    """Copy ``tensor[rows]`` along dim 0, outside autograd, for :func:`restore_rows_`."""
    if tensor.numel() == 0:
        return None
    return tensor.data.view(tensor.shape[0], -1).index_select(0, rows)


def restore_rows_(tensor: Tensor, rows: Tensor, saved: Tensor | None) -> Tensor:
    """Write rows copied by :func:`save_rows` back in place, undoing a :func:`zero_rows_`.

    Duplicate row entries carry identical values, so their write order does not matter.
    """
    if saved is not None:
        tensor.data.view(tensor.shape[0], -1).index_copy_(0, rows, saved)
    return tensor


def zero_padding_rows_(
    invalid: Tensor | None, *tensors: Tensor, rows: tuple[Tensor, Tensor] | None = None
) -> tuple[Tensor, ...]:
    """In-place counterpart of ``masked_fill(invalid, 0)`` over dim 0 for contiguous tensors.

    Zeroes the padding rows of each tensor and, through a gradient hook, the same rows of
    each tensor's gradient, as masked_fill's backward does. ``rows``, the
    :func:`padding_rows` of ``invalid`` built earlier, replaces ``invalid``.
    """
    rows, keep = padding_rows(invalid) if rows is None else rows

    def zero_grad_rows(grad):
        """Zero the padding rows of an incoming gradient."""
        return zero_rows_(grad.contiguous(), rows, keep)

    if _fused_pad_rows(*tensors):
        # One launch for all of them (MCORE_CSA2_FUSED_PAD_MASK).
        _pad_kernels().zero_rows_(tensors, rows, keep)
    else:
        for tensor in tensors:
            zero_rows_(tensor, rows, keep)
    for tensor in tensors:
        if tensor.requires_grad:
            tensor.register_hook(zero_grad_rows)
    return tensors


def zero_backward_padding_rows_(
    q: Tensor, grad: Tensor, lse: Tensor, rows: Tensor, keep: Tensor
) -> tuple[Tensor, Tensor, Callable[[], None]]:
    """The packed attention backward's padding-row writes with the fused kernels
    (MCORE_CSA2_FUSED_PAD_MASK, CUDA tensors): save the padding rows of ``grad`` and ``lse`` (one
    launch), then zero them and those of ``q`` (if contiguous; one launch).

    Returns the contiguous ``grad`` and ``lse`` for the kernel, and a callable that writes the
    saved rows back in one launch (after the kernel: the gradient may be shared with another
    autograd consumer, and ``lse`` is a saved tensor). Writes the same values as :func:`save_rows`,
    :func:`zero_rows_` and :func:`restore_rows_` do, row by row.
    """
    kernels = _pad_kernels()
    grad, lse = grad.contiguous(), lse.contiguous()
    saved = kernels.save_rows((grad, lse), rows, keep)
    kernels.zero_rows_((q, grad, lse) if q.is_contiguous() else (grad, lse), rows, keep)

    def restore():
        kernels.restore_rows_((grad, lse), rows, keep, saved)

    return grad, lse, restore


def mask_padding_rows(tensor: Tensor, valid_rows: Tensor) -> Tensor:
    """``tensor.masked_fill(~valid_rows, 0)`` with ``valid_rows`` flagging dim 0, forward and
    backward. With MCORE_CSA2_FUSED_PAD_MASK and a contiguous CUDA tensor, one kernel copies the
    valid rows and zeroes the others (the same bits), in each direction."""
    if valid_rows.dtype == torch.bool and _fused_pad_rows(tensor, valid_rows):
        return _pad_kernels().MaskRows.apply(tensor, valid_rows)
    return tensor.masked_fill(~valid_rows.view(-1, *[1] * (tensor.ndim - 1)), 0)


# MCORE_CSA2_COPY_KERNELS=1 (opt-in; read once at import) removes the device-to-device memcpy
# nodes that CSA2's own code puts into a captured CUDA graph (in CSA2's full-iteration graph the
# device idles about 1.3 us after a memcpy node against 0.55 us between two kernels):
# out-of-place masked_fill on integer metadata the code has just computed (each a clone, i.e. a
# memcpy node, and a kernel) runs in place on that temporary (masked_fill_owned): the packed
# token metadata, the compression layouts, the CP projection maps and the indexer's visible
# counts; the backward lengths (clone and masked_fill_) become one torch.where; the shared-KV
# buffer's head and tail copies and the layout's prefix snapshots run as a Triton copy kernel
# (megatron.core.ops.attention.csa.device_copy: integer words, bit for bit); and the candidate
# source writes each chunk's selections straight into its output rows. Every value is the same,
# so outputs and gradients are bit-identical.
COPY_KERNELS = env_flag("MCORE_CSA2_COPY_KERNELS", False)

# MCORE_CSA2_FUSED_GROUP_MASKS=1 (opt-in; read once at import) runs the compressor's and the
# indexer's own row masks (masked_fill(~valid, 0) over the rows of compressed groups or tokens:
# the CP halo rows and the pooling inputs and output, the normalized latent, the indexer's key
# latent, the THD RoPE outputs, the sequence-major gather of the shared K and the indexer
# inputs) with MCORE_CSA2_FUSED_PAD_MASK's MaskRows kernel
# (megatron.core.ops.attention.csa.padding_rows), forward and backward: one launch each way
# instead of a memcpy node (two for some [C, 1, 512] latents) and a strided masked_fill pass.
# Valid rows are copied as integer words and invalid rows written as +0, as masked_fill does,
# so results are bit-identical. Only contiguous CUDA tensors take the kernel.
FUSED_GROUP_MASKS = env_flag("MCORE_CSA2_FUSED_GROUP_MASKS", False)
_COPY_KERNEL_MODULE = None


def _device_copy():
    """The copy kernel module, imported on first use (it needs Triton)."""
    global _COPY_KERNEL_MODULE
    if _COPY_KERNEL_MODULE is None:
        from megatron.core.ops.attention.csa import device_copy

        _COPY_KERNEL_MODULE = device_copy
    return _COPY_KERNEL_MODULE


def masked_fill_owned(tensor: Tensor, mask: Tensor, value) -> Tensor:
    """``tensor.masked_fill(mask, value)`` of a temporary the caller has just computed and owns
    (no other reference reads it later; no autograd). With MCORE_CSA2_COPY_KERNELS the fill runs
    in place on it (no memcpy node). ``mask`` must broadcast to ``tensor``'s shape."""
    if COPY_KERNELS:
        return tensor.masked_fill_(mask, value)
    return tensor.masked_fill(mask, value)


def copy_into_(dst: Tensor, src: Tensor) -> Tensor:
    """``dst.copy_(src)``; with MCORE_CSA2_COPY_KERNELS a copy kernel instead of a memcpy node
    for contiguous CUDA tensors (no autograd: callers copy into workspace buffers)."""
    if COPY_KERNELS and _device_copy_supported(dst, src):
        return _device_copy().copy_(dst, src)
    return dst.copy_(src)


def _device_copy_supported(dst: Tensor, src: Tensor) -> bool:
    return (
        dst.is_cuda
        and src.is_cuda
        and dst.dtype == src.dtype
        and dst.shape == src.shape
        and dst.is_contiguous()
        and src.is_contiguous()
    )


def clone_metadata(tensor: Tensor) -> Tensor:
    """``tensor.clone()`` of non-differentiable metadata; with MCORE_CSA2_COPY_KERNELS a copy
    kernel instead of a memcpy node for contiguous CUDA tensors."""
    if COPY_KERNELS and tensor.is_cuda and tensor.is_contiguous():
        return _device_copy().clone(tensor)
    return tensor.clone()


# 0-dim ones per (device, dtype) for lengths_with_padding_rows: torch.where with a Python scalar
# materializes it on the device with a fill kernel per call; a CUDA 0-dim tensor made outside
# graph capture (and kept alive for the graphs that read it) needs none.
_ONES: dict = {}


def _one(like: Tensor) -> Tensor | int:
    key = (like.device, like.dtype)
    one = _ONES.get(key)
    if one is None:
        if like.is_cuda and torch.cuda.is_current_stream_capturing():
            return 1  # first use inside a capture: the scalar (one more kernel), no cached tensor
        one = _ONES[key] = torch.ones((), dtype=like.dtype, device=like.device)
    return one


def lengths_with_padding_rows(topk_length: Tensor, q_padding_mask: Tensor | None) -> Tensor:
    """``topk_length`` with the padding rows set to 1 (cuDNN DSA's backward lengths), as a new
    tensor: ``clone`` and ``masked_fill_``, or one ``torch.where`` kernel with
    MCORE_CSA2_COPY_KERNELS (the same values, no memcpy node)."""
    if COPY_KERNELS and q_padding_mask is not None:
        return torch.where(q_padding_mask, _one(topk_length), topk_length)
    length = topk_length.clone()
    if q_padding_mask is not None:
        length.masked_fill_(q_padding_mask, 1)
    return length


def mask_group_rows(tensor: Tensor, valid_rows: Tensor) -> Tensor:
    """``tensor.masked_fill(~valid_rows, 0)`` with ``valid_rows`` flagging dim 0, forward and
    backward, for the MCORE_CSA2_FUSED_GROUP_MASKS call sites (which check the switch): with a
    bool ``valid_rows`` of one flag per row and a contiguous CUDA tensor, one MaskRows kernel
    each way (the same bits), else masked_fill."""
    if (
        valid_rows.dtype == torch.bool
        and valid_rows.ndim == 1
        and valid_rows.numel() == tensor.shape[0]
        and tensor.is_cuda
        and valid_rows.is_cuda
        and tensor.is_contiguous()
        and valid_rows.is_contiguous()
    ):
        return _pad_kernels().MaskRows.apply(tensor, valid_rows)
    return tensor.masked_fill(~valid_rows.view(-1, *[1] * (tensor.ndim - 1)), 0)


# Device-side validation of packed THD metadata: every check is a compare/reduce plus a
# torch._assert_async launch, about 17 per layout build, captured CUDA graphs included. The
# checks never change a tensor, and a failing one aborts the CUDA context without a Python
# stack, so they are a debugging aid and off by default; MCORE_CSA2_DEVICE_CHECKS=1 turns
# them on (recommended for new data pipelines). Metadata held on the CPU is always validated.
DEVICE_CHECKS = env_flag("MCORE_CSA2_DEVICE_CHECKS", False)


def metadata_checks_enabled(device: torch.device) -> bool:
    """Whether THD metadata on ``device`` is validated: always on the host, on CUDA only
    with ``MCORE_CSA2_DEVICE_CHECKS=1``."""
    return DEVICE_CHECKS or device.type != "cuda"


def _check_values(condition_fn, message: str, device: torch.device) -> None:
    """Validate metadata on ``device`` without transferring CUDA scalars to the host.

    ``condition_fn`` builds the condition tensor. It is not called when the check is
    disabled, so a disabled device check launches no kernel.
    """
    if not metadata_checks_enabled(device):
        return
    condition = condition_fn()
    if condition.is_cuda:
        torch._assert_async(condition, message)
    elif not bool(condition):
        raise ValueError(message)


def get_thd_token_metadata(
    cu_seqlens: Tensor, cu_seqlens_padded: Tensor, global_rows: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Map global packed rows, including left halos, to sequence IDs, positions and validity."""
    num_sequences = cu_seqlens.numel() - 1
    if num_sequences == 0:
        return (
            torch.full_like(global_rows, -1),
            torch.zeros_like(global_rows),
            torch.zeros_like(global_rows, dtype=torch.bool),
        )
    sequence_ids = torch.bucketize(global_rows, cu_seqlens_padded[1:], right=True).clamp_max(
        num_sequences - 1
    )
    positions = global_rows - cu_seqlens_padded[sequence_ids].to(torch.int64)
    assigned = (global_rows >= 0) & (global_rows < cu_seqlens_padded[-1])
    valid = assigned & (positions < cu_seqlens.diff()[sequence_ids])
    # Both are new tensors of this function (bucketize/clamp_max and the subtraction).
    return (
        masked_fill_owned(sequence_ids, ~assigned, -1),
        masked_fill_owned(positions, ~valid, 0),
        valid,
    )


@dataclass(frozen=True)
class CSA2THDCompressionLayout:
    """Physical compression slots and their sequence-local rotary positions.

    ``cu_seqlens_padded`` reserves ``floor(physical_length / ratio)`` slots per
    sequence, following DSv4. ``capacity`` can additionally include unused tail
    slots. ``cu_seqlens`` counts groups within each logical sequence length;
    ``cu_seqlens_padded`` defines their physical addresses. Consumers must retain
    ``valid_groups`` and must not renumber the sequence-local groups.
    Invalid slots have safe source indices and zero rotary positions.
    Local CP compact layouts set ``cp_rank/cp_size`` and retain original
    sequence positions despite using local compressed prefixes.
    """

    ratio: int
    total_tokens: int
    capacity: int
    max_seqlen: int
    cu_seqlens: torch.Tensor
    cu_seqlens_padded: torch.Tensor
    sequence_ids: torch.Tensor
    position_ids: torch.Tensor
    source_indices: torch.Tensor
    valid_groups: torch.Tensor
    cp_rank: int = 0
    cp_size: int = 1


@dataclass(frozen=True)
class CSA2THDLayout:
    """One forward's immutable snapshot of the packed self-attention layout.

    Tensor fields must be treated as read-only. Sequence IDs remain physical
    sequence IDs for padding within a sequence; unassigned capacity has ID -1.
    Invalid token rotary positions are zero. ``valid_tokens`` follows DSv4's
    logical lengths within each physical segment.
    """

    total_tokens: int
    max_seqlen: int
    cu_seqlens: torch.Tensor
    cu_seqlens_padded: torch.Tensor
    sequence_ids: torch.Tensor
    position_ids: torch.Tensor
    valid_tokens: torch.Tensor
    cp_rank: int = 0
    cp_size: int = 1

    @property
    def global_start(self) -> int:
        """First global physical token row owned by this contiguous CP partition."""
        return self.cp_rank * self.total_tokens

    @property
    def global_total_tokens(self) -> int:
        """Physical capacity across all equal-sized CP partitions."""
        return self.cp_size * self.total_tokens

    def for_compression(self, ratio: int) -> CSA2THDCompressionLayout:
        """Build canonical global r1/r2 groups without crossing sequence boundaries.

        Under CP, source indices address the global packed buffer. Local
        projection uses the separate CP compact layout and its halo indices.
        """
        if type(ratio) is not int or ratio not in (1, 2):
            raise ValueError("CSA2 THD compression ratio must be 1 or 2")
        num_sequences = self.cu_seqlens.numel() - 1
        capacity = get_thd_compressed_capacity(
            self.global_total_tokens, self.max_seqlen, num_sequences, ratio
        )
        cu_physical = get_thd_compressed_cu_seqlens(self.cu_seqlens_padded, ratio)
        sources, local_groups, sequence_ids, assigned = get_thd_compressed_group_indices(
            self.cu_seqlens_padded, cu_physical, ratio, capacity
        )
        # Keep DSv4's physical addresses while excluding groups past the logical
        # sequence length. Dummy sequences remain ordinary logical segments.
        # (sources, the product below and sequence_ids are new tensors of this call.)
        sources = masked_fill_owned(sources.to(torch.int64), ~assigned[:, None], 0)
        if self.cp_size == 1:
            source_valid = self.valid_tokens[sources]
        else:
            _, _, source_valid = get_thd_token_metadata(
                self.cu_seqlens, self.cu_seqlens_padded, sources
            )
        valid_groups = assigned & source_valid.all(dim=-1)
        positions = masked_fill_owned(local_groups.to(torch.int64) * ratio, ~valid_groups, 0)
        sequence_ids = masked_fill_owned(sequence_ids, ~assigned, -1)

        return CSA2THDCompressionLayout(
            ratio=ratio,
            total_tokens=self.global_total_tokens,
            capacity=capacity,
            max_seqlen=self.max_seqlen // ratio,
            cu_seqlens=get_thd_compressed_cu_seqlens(self.cu_seqlens, ratio),
            cu_seqlens_padded=cu_physical,
            sequence_ids=sequence_ids,
            position_ids=positions,
            source_indices=sources,
            valid_groups=valid_groups,
        )

    def validate_compatible(
        self,
        packed_seq_params: PackedSeqParams,
        total_tokens: int,
        cp_group: torch.distributed.ProcessGroup | None = None,
    ) -> None:
        """Reject reusing a forward state with a different packed layout.

        Snapshotted prefixes also detect in-place mutation of the caller's
        original metadata. CUDA value comparisons remain on the device.
        """
        other = build_csa2_thd_layout(packed_seq_params, total_tokens, cp_group=cp_group)
        self.validate_layout(other)

    def validate_layout(self, other: "CSA2THDLayout") -> None:
        """Validate another snapshot before sharing compressed state with it."""
        if self is other:
            return
        if (
            self.total_tokens != other.total_tokens
            or self.cp_rank != other.cp_rank
            or self.cp_size != other.cp_size
            or self.max_seqlen != other.max_seqlen
            or self.cu_seqlens.shape != other.cu_seqlens.shape
            or self.cu_seqlens.dtype != other.cu_seqlens.dtype
            or self.cu_seqlens.device != other.cu_seqlens.device
        ):
            raise ValueError("CSA2 state cannot be reused with a different THD layout")
        for name in ("cu_seqlens", "cu_seqlens_padded", "valid_tokens"):
            _check_values(
                lambda: (getattr(self, name) == getattr(other, name)).all(),
                "CSA2 state cannot be reused with a different THD layout",
                self.cu_seqlens.device,
            )


def build_csa2_thd_layout(
    packed_seq_params: PackedSeqParams,
    total_tokens: int,
    *,
    cp_group: torch.distributed.ProcessGroup | None = None,
) -> CSA2THDLayout:
    """Resolve local token validity and positions from global packed prefixes.

    Args:
        packed_seq_params: Self-attention metadata in THD format. Query and KV
            layouts must agree. Padded prefixes fall back to logical prefixes.
        total_tokens: Local physical token capacity, including padding. With CP,
            ranks own equal contiguous intervals of the global packed buffer.
        cp_group: Static CP group when it is not specified by the packed metadata.

    Returns:
        An independent metadata snapshot with token validity and positions.
    """
    if packed_seq_params.qkv_format != "thd":
        raise ValueError("CSA2 THD layout requires qkv_format='thd'")
    if type(total_tokens) is not int or total_tokens < 0:
        raise ValueError("CSA2 THD total_tokens must be a non-negative integer")
    group = packed_seq_params.cp_group if packed_seq_params.cp_group is not None else cp_group
    cp_size, cp_rank = (group.size(), group.rank()) if group is not None else (1, 0)
    if packed_seq_params.local_cp_size not in (None, cp_size):
        raise ValueError("CSA2 THD local_cp_size requires a matching explicit CP group")
    if cp_size < 1 or not 0 <= cp_rank < cp_size:
        raise ValueError("CSA2 THD requires valid CP group membership")
    # Main stores the layout on TransformerConfig, not PackedSeqParams. The
    # CSA2 config/attention wrapper validates contiguous CP before this helper.
    global_total = total_tokens * cp_size

    cu_q = packed_seq_params.cu_seqlens_q
    cu_kv = packed_seq_params.cu_seqlens_kv
    physical_q = packed_seq_params.cu_seqlens_q_padded
    physical_kv = packed_seq_params.cu_seqlens_kv_padded
    physical_q = cu_q if physical_q is None else physical_q
    physical_kv = cu_kv if physical_kv is None else physical_kv
    prefixes = (cu_q, cu_kv, physical_q, physical_kv)
    for prefix in prefixes:
        if not isinstance(prefix, torch.Tensor) or prefix.ndim != 1 or prefix.numel() == 0:
            raise ValueError("CSA2 THD cumulative lengths must be non-empty 1D tensors")
        if prefix.dtype not in (torch.int32, torch.int64):
            raise ValueError("CSA2 THD cumulative lengths must have int32 or int64 dtype")
        if global_total > torch.iinfo(prefix.dtype).max:
            raise ValueError("CSA2 THD token capacity exceeds cumulative-length dtype limits")
        if prefix.shape != cu_q.shape or prefix.dtype != cu_q.dtype or prefix.device != cu_q.device:
            raise ValueError(
                "CSA2 THD query/KV metadata must have matching shape, dtype and device"
            )
        _check_values(
            lambda: prefix[0] == 0, "CSA2 THD cumulative lengths must start at zero", prefix.device
        )
        _check_values(
            lambda: (prefix.diff() >= 0).all(),
            "CSA2 THD cumulative lengths must be monotonic",
            prefix.device,
        )
        _check_values(
            lambda: prefix[-1] <= global_total,
            "CSA2 THD metadata exceeds physical token capacity",
            prefix.device,
        )
    device = cu_q.device
    _check_values(
        lambda: (cu_q == cu_kv).all(),
        "CSA2 THD self-attention requires equal query/KV lengths",
        device,
    )
    _check_values(
        lambda: (physical_q == physical_kv).all(),
        "CSA2 THD self-attention requires equal query/KV physical lengths",
        device,
    )
    _check_values(
        lambda: (cu_q.diff() <= physical_q.diff()).all(),
        "CSA2 THD valid sequence length exceeds its physical segment",
        device,
    )
    max_seqlen = packed_seq_params.max_seqlen_q
    max_seqlen_kv = packed_seq_params.max_seqlen_kv
    for limit in (max_seqlen, max_seqlen_kv):
        if type(limit) is not int or limit < 0:
            raise ValueError("CSA2 THD max_seqlen_q/kv must be non-negative host integers")
        _check_values(
            lambda: (physical_q.diff() <= limit).all(),
            "CSA2 THD physical sequence length exceeds max_seqlen_q/kv",
            device,
        )
    if max_seqlen != max_seqlen_kv:
        raise ValueError("CSA2 THD self-attention requires equal max_seqlen_q/kv")

    # Snapshot metadata so a shared state cannot silently observe a subsequent
    # microbatch's in-place replacement of static cumulative-length buffers.
    cu_q = clone_metadata(cu_q)
    physical_q = clone_metadata(physical_q)
    rows = (
        torch.arange(total_tokens, device=cu_q.device, dtype=torch.int64) + cp_rank * total_tokens
    )
    sequence_ids, positions, valid_tokens = get_thd_token_metadata(cu_q, physical_q, rows)

    return CSA2THDLayout(
        total_tokens=total_tokens,
        max_seqlen=max_seqlen,
        cu_seqlens=cu_q,
        cu_seqlens_padded=physical_q,
        sequence_ids=sequence_ids,
        position_ids=positions,
        valid_tokens=valid_tokens,
        cp_rank=cp_rank,
        cp_size=cp_size,
    )


def get_window_topk_idxs_thd(window_size: int, cu_seqlens: Tensor, *, total_q: int) -> Tensor:
    """Return document-relative windows for a packed native reference."""
    rows = torch.arange(total_q, device=cu_seqlens.device)
    sequence = batch_of_row(cu_seqlens, total_q)
    position = rows - cu_seqlens[sequence]
    keys = (position - window_size + 1).clamp_min(0)[:, None] + torch.arange(
        window_size, device=rows.device
    )
    valid = (rows < cu_seqlens[-1])[:, None] & (keys <= position[:, None])
    return keys.masked_fill(~valid, -1).int()
