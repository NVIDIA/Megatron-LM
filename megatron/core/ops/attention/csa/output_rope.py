# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""CSA output rotation and alias-safe backward reconstruction.

The attention Function owns and rotates its output in place. By default, backward
reconstructs both the raw output and its gradient into private storage. Reconstruction
trades one additional low-precision rotation for not retaining a second output activation.
Two opt-in switches un-rotate in place instead, rewriting only the rotary columns:
MCORE_OUTPUT_ROPE_DO_INPLACE for the gradient and MCORE_OUTPUT_ROPE_O_INPLACE for the
saved output (see undo_output_rope_for_backward).
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl
from torch import Tensor

from megatron.core.env_flags import env_flag
from megatron.core.fusions.fused_mla_yarn_rope_apply import (
    _autotuned_mla_rope_bwd_inplace_kernel,
    _autotuned_mla_rope_fwd_inplace_kernel,
    _get_thd_token_idx,
    fused_mla_rope_out_of_place,
)

# Read once at import, both off by default; undo_output_rope_for_backward dispatches on them.
# MCORE_OUTPUT_ROPE_DO_INPLACE un-rotates the incoming output gradient in place, as
# NVIDIA/Megatron-LM#7036 does, instead of copying all of it into a fresh buffer.
OUTPUT_ROPE_DO_INPLACE = env_flag("MCORE_OUTPUT_ROPE_DO_INPLACE", False)
# MCORE_OUTPUT_ROPE_O_INPLACE does the same for the saved output, where its producer allows it
# (OutputRopeParams.backward_may_overwrite_output).
OUTPUT_ROPE_O_INPLACE = env_flag("MCORE_OUTPUT_ROPE_O_INPLACE", False)


@triton.jit
def _mla_rope_reconstruct_output_kernel(
    DO,
    OUT,
    COS,
    SIN,
    nope_dim,
    emb_dim: tl.constexpr,
    head_num: tl.constexpr,
    batch_size,
    seq_num,
    cu_seqlens_q,
    position_ids,
    stride_x_seq,
    stride_x_nheads,
    stride_cos_seq,
    stride_sin_seq,
    cp_rank,
    cp_size,
    INVERSE: tl.constexpr,
    REMOVE_INTERLEAVING: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_NOPE: tl.constexpr,
    COPY_NOPE: tl.constexpr,
):
    """Undo the output rotation into OUT, and copy the non-rotary prefix when COPY_NOPE.

    OUT may alias DO, with COPY_NOPE off. With REMOVE_INTERLEAVING, each element is stored to
    the offsets it was loaded from, after its own loads (a data dependence); without it, the
    barrier before the stores finishes all loads first. Programs touch disjoint rows and heads.
    """
    pid_m = tl.program_id(axis=0)
    pid_head = tl.program_id(axis=1)

    if position_ids is not None:
        token_idx = tl.load(position_ids + pid_m)
    elif cu_seqlens_q is None:
        token_idx = pid_m // batch_size
    else:
        token_idx = _get_thd_token_idx(cu_seqlens_q, pid_m, seq_num, cp_rank, cp_size)

    cos_left = tl.load(COS + token_idx * stride_cos_seq + tl.arange(0, emb_dim // 2))
    sin_left = tl.load(SIN + token_idx * stride_sin_seq + tl.arange(0, emb_dim // 2))
    cos_right = tl.load(
        COS + token_idx * stride_cos_seq + emb_dim // 2 + tl.arange(0, emb_dim // 2)
    )
    sin_right = tl.load(
        SIN + token_idx * stride_sin_seq + emb_dim // 2 + tl.arange(0, emb_dim // 2)
    )
    if INVERSE:
        sin_left = -sin_left
        sin_right = -sin_right
    cos_left = cos_left.expand_dims(0).broadcast_to(BLOCK_H, emb_dim // 2)
    sin_left = sin_left.expand_dims(0).broadcast_to(BLOCK_H, emb_dim // 2)
    cos_right = cos_right.expand_dims(0).broadcast_to(BLOCK_H, emb_dim // 2)
    sin_right = sin_right.expand_dims(0).broadcast_to(BLOCK_H, emb_dim // 2)

    row_off = pid_m * stride_x_seq + pid_head * BLOCK_H * stride_x_nheads
    DO = DO + row_off
    OUT = OUT + row_off

    x_off = tl.arange(0, BLOCK_H)[:, None] * stride_x_nheads + nope_dim
    mask = (pid_head * BLOCK_H + tl.arange(0, BLOCK_H))[:, None] < head_num
    if REMOVE_INTERLEAVING:
        x_1_off = x_off + tl.arange(0, emb_dim // 2)[None, :] * 2
        x_2_off = x_1_off + 1
        x_left = tl.load(DO + x_1_off, mask=mask)
        x_right = tl.load(DO + x_2_off, mask=mask)
    else:
        x_left_off = x_off + tl.arange(0, emb_dim // 2)[None, :]
        x_right_off = x_left_off + emb_dim // 2
        x_left = tl.load(DO + x_left_off, mask=mask)
        x_right = tl.load(DO + x_right_off, mask=mask)
        x_1_off = x_off + tl.arange(0, emb_dim // 2)[None, :] * 2
        x_2_off = x_1_off + 1

    x_1 = x_left * cos_left + x_right * sin_right
    x_2 = -x_left * sin_left + x_right * cos_right

    if not REMOVE_INTERLEAVING:
        # The split input and interleaved output layouts alias. Finish all loads
        # before any warp stores to the overlapping destination addresses.
        tl.debug_barrier()
    tl.store(OUT + x_1_off, x_1, mask=mask)
    tl.store(OUT + x_2_off, x_2, mask=mask)

    if COPY_NOPE:
        # Preserve the non-rotary prefix in the same launch as output reconstruction.
        nope_idx = tl.arange(0, BLOCK_NOPE)[None, :]
        nope_off = tl.arange(0, BLOCK_H)[:, None] * stride_x_nheads + nope_idx
        nope_mask = mask & (nope_idx < nope_dim)
        tl.store(OUT + nope_off, tl.load(DO + nope_off, mask=nope_mask), mask=nope_mask)


_autotuned_mla_rope_reconstruct_output_kernel = triton.autotune(
    configs=[triton.Config({"BLOCK_H": heads}) for heads in (1, 2, 4, 8, 16, 32)],
    key=["emb_dim", "head_num", "nope_dim"],
)(_mla_rope_reconstruct_output_kernel)


def _raw_output_rope(
    t,
    cos,
    sin,
    nope_dim,
    emb_dim,
    cu_seqlens_q=None,
    cp_rank=0,
    cp_size=1,
    inverse=False,
    remove_interleaving=False,
    position_ids=None,
    undo=False,
):
    if cu_seqlens_q is None:
        _, batch_size, nheads, head_dim = t.shape
        x = t.view(-1, nheads, head_dim)
        seq_num = None
    else:
        x = t
        batch_size = None
        seq_num = cu_seqlens_q.numel() - 1
    if x.stride(-1) != 1 or x.shape[-1] != nope_dim + emb_dim:
        raise ValueError("Output RoPE requires contiguous head dimensions.")
    if x.numel() == 0:
        return t
    kernel = (
        _autotuned_mla_rope_bwd_inplace_kernel if undo else _autotuned_mla_rope_fwd_inplace_kernel
    )
    grid = lambda meta: (x.shape[0], triton.cdiv(x.shape[1], meta["BLOCK_H"]))
    kernel[grid](
        x,
        cos,
        sin,
        nope_dim,
        emb_dim,
        x.shape[1],
        batch_size,
        seq_num,
        cu_seqlens_q,
        position_ids,
        x.stride(0),
        x.stride(1),
        cos.stride(0),
        sin.stride(0),
        cp_rank,
        cp_size,
        INVERSE=inverse,
        REMOVE_INTERLEAVING=remove_interleaving,
    )
    return t


def mla_rope_apply_raw_(t, cos, sin, nope_dim, emb_dim, **kwargs):
    """Rotate an attention-owned output without adding an autograd node."""
    return _raw_output_rope(t, cos, sin, nope_dim, emb_dim, **kwargs)


def mla_rope_unapply_raw(
    t,
    cos,
    sin,
    nope_dim,
    emb_dim,
    out=None,
    cu_seqlens_q=None,
    cp_rank=0,
    cp_size=1,
    inverse=False,
    remove_interleaving=False,
    position_ids=None,
):
    """Undo output RoPE, fusing non-rotary copy when rebuilding saved output.

    ``out`` may also cover exactly the memory of ``t`` (``t`` itself or a view of it). The
    reconstruction kernel then rewrites only the rotary columns, in place, with the launch
    configuration its out-of-place launches tune for the same shape and dtypes. Only launch it
    so once such a launch has run: a first, autotuning launch would rotate ``t`` repeatedly.
    """
    if out is None:
        return _raw_output_rope(
            t,
            cos,
            sin,
            nope_dim,
            emb_dim,
            cu_seqlens_q=cu_seqlens_q,
            cp_rank=cp_rank,
            cp_size=cp_size,
            inverse=inverse,
            remove_interleaving=remove_interleaving,
            position_ids=position_ids,
            undo=True,
        )
    if out.shape != t.shape or out.stride() != t.stride() or out.dtype != t.dtype:
        raise ValueError("Output reconstruction requires matching tensor metadata.")
    if t.numel() == 0:
        return out
    if cu_seqlens_q is None:
        _, batch_size, nheads, head_dim = t.shape
        x, y = t.view(-1, nheads, head_dim), out.view(-1, nheads, head_dim)
        seq_num = None
    else:
        x, y = t, out
        batch_size, seq_num = None, cu_seqlens_q.numel() - 1
    grid = lambda meta: (x.shape[0], triton.cdiv(x.shape[1], meta["BLOCK_H"]))
    _autotuned_mla_rope_reconstruct_output_kernel[grid](
        x,
        y,
        cos,
        sin,
        nope_dim,
        emb_dim,
        x.shape[1],
        batch_size,
        seq_num,
        cu_seqlens_q,
        position_ids,
        x.stride(0),
        x.stride(1),
        cos.stride(0),
        sin.stride(0),
        cp_rank,
        cp_size,
        INVERSE=inverse,
        REMOVE_INTERLEAVING=remove_interleaving,
        BLOCK_NOPE=triton.next_power_of_2(nope_dim),
        # In place the non-rotary prefix is already there. COPY_NOPE is not part of the
        # autotune key, so both forms share one tuned configuration.
        COPY_NOPE=out.data_ptr() != t.data_ptr(),
    )
    return out


@dataclass
class OutputRopeParams:
    """Inverse-RoPE applied to the attention output inside the fused Functions.

    DSv4 undoes the query-side RoPE on the attention output.  Folding that into
    the sparse-attention ``Function`` lets the rotation happen in place on the
    tensor the Function already saves for backward, instead of on a private
    clone, which removes one full ``(rows, heads, v_head_dim)`` buffer per layer
    from the forward-to-backward live set.

    The rotation is orthogonal only when the cos/sin were built with
    ``mscale=1.0`` (DSv4's "pure rotation" contract).  That is what makes
    :meth:`undo` an inverse up to floating-point rounding, so backward can
    recover the pre-RoPE output and gradient.

    ``sbhd_batch_size`` is required for the sbhd layout, where the flat
    ``(sq * b, ...)`` rows are sq-major and the kernel derives the token index
    as ``row // batch_size``.  For thd it must be None and ``cu_seqlens_q``
    supplies the segment boundaries instead.

    ``backward_may_overwrite_output`` is the producer's promise that every other
    reader of the rotated output (or of a view of it) is done with it before the
    attention backward runs. MCORE_OUTPUT_ROPE_O_INPLACE then lets that backward
    un-rotate the saved output in place.
    """

    cos: Tensor
    sin: Tensor
    nope_dim: int
    pos_dim: int
    cu_seqlens_q: Optional[Tensor] = None
    cp_rank: int = 0
    cp_size: int = 1
    position_ids: Optional[Tensor] = None
    sbhd_batch_size: Optional[int] = None
    backward_may_overwrite_output: bool = False

    def _kernel_view(self, out_flat: Tensor) -> Tensor:
        """View a flat ``(rows, heads, head_dim)`` output the way the kernel wants it."""
        if out_flat.shape[-1] != self.nope_dim + self.pos_dim:
            raise ValueError(
                "Output inverse-RoPE expects head_dim == nope_dim + pos_dim, got "
                f"{out_flat.shape[-1]} != {self.nope_dim} + {self.pos_dim}."
            )
        if self.cu_seqlens_q is not None:
            return out_flat
        if self.sbhd_batch_size is None:
            raise ValueError("sbhd_batch_size is required when cu_seqlens_q is None.")
        rows, nheads, head_dim = out_flat.shape
        return out_flat.view(rows // self.sbhd_batch_size, self.sbhd_batch_size, nheads, head_dim)

    def _launch_key(self, t: Tensor) -> tuple:
        """What the reconstruction autotuner keys on for ``t`` (its key and argument dtypes)."""
        return (
            t.dtype,
            t.shape[-2],
            self.nope_dim,
            self.pos_dim,
            self.cos.dtype,
            self.sin.dtype,
            None if self.cu_seqlens_q is None else self.cu_seqlens_q.dtype,
            None if self.position_ids is None else self.position_ids.dtype,
        )

    def _kernel_kwargs(self) -> dict:
        return dict(
            cu_seqlens_q=self.cu_seqlens_q,
            cp_rank=self.cp_rank,
            cp_size=self.cp_size,
            inverse=True,
            remove_interleaving=True,
            position_ids=self.position_ids,
        )

    def apply_(self, out_flat: Tensor) -> Tensor:
        """Inverse-RoPE a ``(rows, heads, head_dim)`` attention output in place."""
        mla_rope_apply_raw_(
            self._kernel_view(out_flat),
            self.cos,
            self.sin,
            self.nope_dim,
            self.pos_dim,
            **self._kernel_kwargs(),
        )
        return out_flat

    def apply(self, out_flat: Tensor) -> Tensor:
        """Rotate a native fallback with autograd rather than mutating its saved output."""
        if out_flat.numel() == 0:
            return out_flat
        return fused_mla_rope_out_of_place(
            self._kernel_view(out_flat),
            self.cos,
            self.sin,
            self.nope_dim,
            self.pos_dim,
            **self._kernel_kwargs(),
        ).view_as(out_flat)

    def undo(self, t: Tensor, out: Optional[Tensor] = None) -> Tensor:
        """Recover the pre-RoPE values of ``t``, in place or into ``out``.

        Pass ``out`` whenever ``t`` is aliased by a tensor that another autograd
        node still expects to hold the rotated values, which is the case for the
        saved attention output. ``out=t`` un-rotates in place with the
        reconstruction kernel (see :func:`mla_rope_unapply_raw`).
        """
        mla_rope_unapply_raw(
            self._kernel_view(t),
            self.cos,
            self.sin,
            self.nope_dim,
            self.pos_dim,
            out=None if out is None else self._kernel_view(out),
            **self._kernel_kwargs(),
        )
        return t if out is None else out


# Launch keys (OutputRopeParams._launch_key) the reconstruction kernel has run out of place with,
# recorded while an in-place switch is on. The first launch for a key autotunes: Triton runs every
# candidate configuration on the launch's own arguments, which would rotate an aliased buffer once
# per benchmark run. An in-place launch is therefore issued only for a recorded key, which also
# gives it the configuration (BLOCK_H) of the out-of-place launches, and so the same rounding.
_TUNED_LAUNCH_KEYS = set()


def _unrotate_for_backward(out_rope: OutputRopeParams, t: Tensor, in_place: bool) -> Tensor:
    """Return the pre-RoPE values of ``t``: ``t`` itself when un-rotated in place, else a copy."""
    key = None
    if (OUTPUT_ROPE_DO_INPLACE or OUTPUT_ROPE_O_INPLACE) and t.numel() > 0:
        key = out_rope._launch_key(t)
        if in_place and key in _TUNED_LAUNCH_KEYS:
            return out_rope.undo(t, out=t)
    unrotated = torch.empty_like(t)
    out_rope.undo(t, out=unrotated)
    if key is not None:
        _TUNED_LAUNCH_KEYS.add(key)
    return unrotated


def undo_output_rope_for_backward(
    out_rope: Optional[OutputRopeParams], out_flat: Tensor, dO_flat: Tensor
) -> Tuple[Tensor, Tensor]:
    """Reconstruct the cuDNN inputs: the pre-RoPE output and its gradient.

    By default neither the saved output nor the upstream gradient changes. Either may be
    shared with another autograd consumer, and ``contiguous()`` alone does not establish
    exclusive ownership, so both are reconstructed into separate destinations.

    MCORE_OUTPUT_ROPE_DO_INPLACE un-rotates the gradient in place (after ``contiguous()``,
    which copies only a non-contiguous gradient). The caller must own it: no other autograd
    consumer, hook or retained ``.grad`` may see it. In DSv4 attention it is the fresh input
    gradient of the grouped output projection.

    MCORE_OUTPUT_ROPE_O_INPLACE un-rotates the saved output in place when its producer
    allows it (``backward_may_overwrite_output``), and bumps its autograd version. A saved
    tensor that refers to it and is unpacked later, as in a second backward through the
    graph, then raises instead of reading the raw values. Plain references kept past this
    backward (a weight gradient deferred to ``backward_dw``, say) are not detected: the
    producer has to rule them out.

    In place, only the rotary columns are read and written, by the same kernel code and
    launch configuration as the out-of-place reconstruction, so the values match it bit for
    bit. The first launch for each shape and dtype stays out of place (see
    ``_TUNED_LAUNCH_KEYS``).
    """
    if out_rope is None:
        return out_flat, dO_flat
    o_unrot = _unrotate_for_backward(
        out_rope, out_flat, OUTPUT_ROPE_O_INPLACE and out_rope.backward_may_overwrite_output
    )
    if o_unrot is out_flat:
        torch.autograd.graph.increment_version(out_flat)
    dO_flat = dO_flat.contiguous()
    return o_unrot, _unrotate_for_backward(out_rope, dO_flat, OUTPUT_ROPE_DO_INPLACE)
