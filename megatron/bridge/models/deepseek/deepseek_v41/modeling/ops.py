# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# The arithmetic in this module follows DeepSeek's reference implementation of DeepSeek-V4.1:
# https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py
# https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/engram.py
# Source license: MIT (Copyright (c) 2023 DeepSeek); see LICENSE.deepseek in this directory.

"""Tensor arithmetic of DeepSeek-V4.1, free of Megatron and Transformer Engine imports.

Every function takes batch-major tensors (``[batch, sequence, ...]``) and processes each row as
one causal document. The functions cover full-sequence execution only: there is no incremental
decoding state. Unlike the reference, nothing here quantizes activations to FP8 or FP4.
"""

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

ENGRAM_DEAD_TOKEN = -1
"""Compressed token ID of a position that takes no part in any n-gram."""

_SCORE_CHUNK_BYTES = 256 << 20
"""Budget for one chunk of indexer scores or gathered attention keys."""


class _RMSNorm(torch.autograd.Function):
    """:func:`rms_norm` with a backward pass that keeps the input only, in its own dtype.

    Autograd would keep two FP32 copies of the activations for the backward pass; this
    recomputes them from the input instead.
    """

    @staticmethod
    def forward(ctx: Any, x: Tensor, weight: Tensor, eps: float) -> Tensor:
        """Normalize in FP32 and return the dtype of ``x``."""
        wide = x.float()
        rstd = torch.rsqrt(wide.square().mean(-1, keepdim=True) + eps)
        ctx.save_for_backward(x, weight, rstd)
        return (weight.float() * (wide * rstd)).to(x.dtype)

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor | None, Tensor | None, None]:
        """Gradients of the input and the weight."""
        x, weight, rstd = ctx.saved_tensors
        grad, wide = grad.float(), x.float()
        grad_x = grad_weight = None
        if ctx.needs_input_grad[1]:
            grad_weight = (grad * wide * rstd).flatten(0, -2).sum(0).to(weight.dtype)
        if ctx.needs_input_grad[0]:
            scaled = grad * weight.float()
            # d rstd / d x = -rstd ** 3 * x / dim
            pull = (scaled * wide).mean(-1, keepdim=True) * rstd**3
            grad_x = (scaled * rstd - wide * pull).to(x.dtype)
        return grad_x, grad_weight, None


def rms_norm(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    """RMS-normalize ``x`` over its last dimension in FP32 and return it in its own dtype."""
    return _RMSNorm.apply(x, weight, eps)


def rope_angular_frequencies(
    rope_dim: int,
    *,
    base: float,
    original_seq_len: int = 0,
    factor: float = 1.0,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
) -> Tensor:
    """Radians per position of every rotary channel pair: ``[rope_dim // 2]`` FP32 on the CPU.

    ``original_seq_len > 0`` applies YaRN: dimensions whose wavelength fits in the training
    context keep their frequency, those far beyond it are divided by ``factor``, and the band
    between ``beta_fast`` and ``beta_slow`` rotations is interpolated linearly.
    """
    freqs = 1.0 / (base ** (torch.arange(0, rope_dim, 2, dtype=torch.float32) / rope_dim))
    if original_seq_len > 0:

        def corrected_dim(rotations: float) -> float:
            return (
                rope_dim
                * math.log(original_seq_len / (rotations * 2 * math.pi))
                / (2 * math.log(base))
            )

        low = max(math.floor(corrected_dim(beta_fast)), 0)
        high = min(math.ceil(corrected_dim(beta_slow)), rope_dim - 1)
        ramp = (
            (torch.arange(rope_dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)
        ).clamp(0, 1)
        smooth = 1 - ramp
        freqs = freqs / factor * (1 - smooth) + freqs * smooth
    return freqs


def rope_rotations(angular_frequencies: Tensor, positions: Tensor) -> Tensor:
    """Rotations of ``positions`` as complex exponentials, on the device of the frequencies.

    Args:
        angular_frequencies: ``[rope_dim // 2]`` from :func:`rope_angular_frequencies`.
        positions: ``[...]`` positions of the tokens in their documents.

    Returns:
        ``[..., rope_dim // 2]`` complex.
    """
    angles = positions.to(angular_frequencies).unsqueeze(-1) * angular_frequencies
    return torch.polar(torch.ones_like(angles), angles)


def rope_frequencies(
    rope_dim: int, num_positions: int, *, device: torch.device | None = None, **frequencies: Any
) -> Tensor:
    """Rotations of the first ``num_positions`` positions: ``[num_positions, rope_dim // 2]``.

    ``frequencies`` are the settings of :func:`rope_angular_frequencies`.
    """
    angular = rope_angular_frequencies(rope_dim, **frequencies).to(device)
    return rope_rotations(angular, torch.arange(num_positions, device=device))


def rotate_tail(x: Tensor, freqs_cis: Tensor, rope_dim: int, inverse: bool = False) -> Tensor:
    """Rotate the last ``rope_dim`` channels of ``x``; the leading channels pass through.

    Args:
        x: ``[batch, sequence, dim]`` or ``[batch, sequence, heads, dim]``.
        freqs_cis: ``[sequence, rope_dim // 2]`` complex rotations, one row per position of
            ``x``, or ``[batch, sequence, rope_dim // 2]`` when the rows of ``x`` start at
            different positions.
        rope_dim: Number of trailing channels that carry the rotary position.
        inverse: Apply the conjugate rotation, which removes a rotation applied earlier.
    """
    head, tail = x[..., :-rope_dim], x[..., -rope_dim:]
    pairs = torch.view_as_complex(tail.float().unflatten(-1, (-1, 2)).contiguous())
    if inverse:
        freqs_cis = freqs_cis.conj()
    freqs_cis = freqs_cis.view(
        -1 if freqs_cis.ndim == 3 else 1, x.size(1), *([1] * (x.ndim - 3)), rope_dim // 2
    )
    tail = torch.view_as_real(pairs * freqs_cis).flatten(-2).to(x.dtype)
    return torch.cat([head, tail], dim=-1)


def _rotate_tails_in_place(
    x: Tensor, freqs_cis: Tensor, heads: int, rope_dim: int, inverse: bool
) -> None:
    tail = x.unflatten(-1, (heads, -1))[..., -rope_dim:]
    pairs = torch.view_as_complex(tail.float().unflatten(-1, (-1, 2)).contiguous())
    if inverse:
        freqs_cis = freqs_cis.conj()
    freqs_cis = freqs_cis.view(-1 if freqs_cis.ndim == 3 else 1, x.size(1), 1, rope_dim // 2)
    tail.copy_(torch.view_as_real(pairs * freqs_cis).flatten(-2))


class _RotateTailsInPlace(torch.autograd.Function):
    """:func:`rotate_tail` of every head, written into the input instead of a copy of it."""

    @staticmethod
    def forward(
        ctx: Any, x: Tensor, freqs_cis: Tensor, heads: int, rope_dim: int, inverse: bool
    ) -> Tensor:
        """Rotate ``[batch, sequence, heads * dim]`` where it is."""
        ctx.freqs_cis, ctx.heads, ctx.rope_dim, ctx.inverse = freqs_cis, heads, rope_dim, inverse
        _rotate_tails_in_place(x, freqs_cis, heads, rope_dim, inverse)
        # A second handle on the same memory, to autograd an ordinary output. Declared as an
        # in-place change of ``x``, the rotation of a view (a reshaped projection output is
        # one) would have its gradient copied whole, twice, to rewrite a part of it.
        return x.detach()

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor, None, None, None, None]:
        """A rotation is orthogonal: the gradient takes the opposite one."""
        grad = grad.clone()
        _rotate_tails_in_place(grad, ctx.freqs_cis, ctx.heads, ctx.rope_dim, not ctx.inverse)
        return grad, None, None, None, None


def rotate_tail_(
    x: Tensor, freqs_cis: Tensor, rope_dim: int, heads: int = 1, inverse: bool = False
) -> Tensor:
    """:func:`rotate_tail` in the memory of ``x``, for a wide tensor that nothing else reads.

    :func:`rotate_tail` writes a rotated copy of its input, and its backward pass assembles
    the gradient from the two parts of that copy. Here only the rotated channels are written,
    in both directions. The caller gives ``x`` up: it must not read it again, and whatever
    produced ``x`` must not need it in its backward pass (a projection does not).

    Args:
        x: ``[batch, sequence, heads * dim]``, for instance the output of a projection; every
            head's last ``rope_dim`` channels are rotated where they are.
        freqs_cis: As for :func:`rotate_tail`.
        rope_dim: Number of trailing channels of a head that carry the rotary position.
        heads: Heads in the last dimension of ``x``.
        inverse: Apply the conjugate rotation.

    Returns:
        The rotated tensor, in the memory of ``x``.
    """
    return _RotateTailsInPlace.apply(x, freqs_cis, heads, rope_dim, inverse)


class _GroupedProjection(torch.autograd.Function):
    """Strided batched GEMMs read and write the token-major layout directly."""

    @staticmethod
    def forward(ctx: Any, x: Tensor, weight: Tensor) -> Tensor:
        """``[rows, groups, dim]`` and ``[groups, rank, dim]`` to ``[rows, groups, rank]``."""
        ctx.save_for_backward(x, weight)
        y = x.new_empty(x.size(0), x.size(1), weight.size(1))
        torch.bmm(x.transpose(0, 1), weight.transpose(1, 2), out=y.transpose(0, 1))
        return y

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor | None, Tensor | None]:
        """Gradients of the rows and of the weight, group by group."""
        x, weight = ctx.saved_tensors
        grad = grad.transpose(0, 1)
        grad_x = grad_weight = None
        if ctx.needs_input_grad[0]:
            grad_x = torch.empty_like(x)
            torch.bmm(grad, weight, out=grad_x.transpose(0, 1))
        if ctx.needs_input_grad[1]:
            grad_weight = torch.bmm(grad.transpose(1, 2), x.transpose(0, 1))
        return grad_x, grad_weight


def grouped_projection(x: Tensor, weight: Tensor) -> Tensor:
    """Project every group of channels with its own matrix.

    The groups are the batch dimension of each GEMM. Transposed views of the
    inputs and destinations avoid copying the groups into separate matrices.

    Args:
        x: ``[..., groups, dim]``.
        weight: ``[groups, rank, dim]``.

    Returns:
        ``[..., groups, rank]``.
    """
    rows = x.reshape(-1, *x.shape[-2:])
    return _GroupedProjection.apply(rows, weight).unflatten(0, x.shape[:-2])


def window_indices(seq_len: int, window: int, device: torch.device | None = None) -> Tensor:
    """Positions of each query's causal sliding window, ``[seq_len, min(seq_len, window)]``.

    Query ``t`` sees positions ``max(0, t - window + 1) .. t``. A slot before the start of the
    sequence holds -1.
    """
    end = torch.arange(seq_len, device=device).unsqueeze(1)
    idxs = (end - window + 1).clamp(min=0) + torch.arange(min(seq_len, window), device=device)
    return torch.where(idxs > end, -1, idxs)


def pool_compressed_kv(kv: Tensor, gate: Tensor, ratio: int) -> Tensor:
    """Pool every ``ratio`` consecutive positions into one latent with a per-channel softmax gate.

    Args:
        kv: ``[batch, sequence, dim]`` values.
        gate: ``[batch, sequence, dim]`` gate logits.
        ratio: Group size. A trailing incomplete group is dropped.

    Returns:
        ``[batch, sequence // ratio, dim]``.
    """
    cutoff = kv.size(1) - kv.size(1) % ratio
    kv = kv[:, :cutoff].unflatten(1, (-1, ratio))
    gate = gate[:, :cutoff].unflatten(1, (-1, ratio))
    return (kv * gate.softmax(dim=2)).sum(dim=2)


def visible_compressed_lengths(
    seq_len: int, ratio: int, device: torch.device | None = None
) -> Tensor:
    """Number of compressed positions each query can attend to, ``[seq_len, 1]``.

    A group of ``ratio`` tokens becomes visible to the query at its last token and to every
    later query.
    """
    return (torch.arange(1, seq_len + 1, device=device) // ratio).unsqueeze(-1)


def indexer_scores(
    query: Tensor, keys: Tensor, head_weights: Tensor, visible_lengths: Tensor
) -> Tensor:
    """Score every compressed position for every query.

    Each indexer head scores a position by a rectified dot product; the heads are combined with
    the per-token ``head_weights``. Positions a query cannot reach yet score ``-inf``.

    Args:
        query: ``[batch, sequence, heads, dim]`` rotated indexer queries.
        keys: ``[batch, positions, dim]`` rotated indexer keys, one shared head.
        head_weights: ``[batch, sequence, heads]``, already scaled.
        visible_lengths: ``[sequence, 1]`` from :func:`visible_compressed_lengths`, or
            ``[batch, sequence, 1]`` when the rows start at different positions.

    Returns:
        ``[batch, sequence, positions]`` in the dtype of ``query``.
    """
    batch, seq_len, heads, _ = query.shape
    positions = keys.size(1)
    per_query = max(batch * heads * positions * query.element_size(), 1)
    chunk = max(1, _SCORE_CHUNK_BYTES // per_query)
    scores = query.new_empty(batch, seq_len, positions)
    for start in range(0, seq_len, chunk):
        stop = min(start + chunk, seq_len)
        per_head = torch.einsum("bshd,btd->bsht", query[:, start:stop], keys).relu_()
        scores[:, start:stop] = (per_head * head_weights[:, start:stop].unsqueeze(-1)).sum(dim=2)
    reachable = torch.arange(positions, device=query.device) < visible_lengths
    return scores.masked_fill_(~reachable, -torch.inf)


def stable_topk(scores: Tensor, k: int) -> tuple[Tensor, Tensor]:
    """The ``k`` largest entries of the last dimension; among equal scores the lowest index wins.

    ``torch.topk`` leaves the order of ties to the backend. Rectified indexer scores tie at zero
    all the time, so the selection would otherwise depend on the device and the tensor shape.

    Args:
        scores: ``[..., sequence, positions]``.
        k: Entries to keep per query, at most ``positions``.

    Returns:
        Values and int64 indices, both ``[..., sequence, k]``, best first.
    """
    row_bytes = max(scores[..., :1, :].numel() * (scores.element_size() + 8), 1)
    chunk = max(1, _SCORE_CHUNK_BYTES // row_bytes)
    values, indices = [], []
    for start in range(0, scores.size(-2), chunk):
        ordered = scores[..., start : start + chunk, :].sort(dim=-1, descending=True, stable=True)
        values.append(ordered.values[..., :k])
        indices.append(ordered.indices[..., :k])
    if not values:
        empty = scores[..., :k]
        return empty, torch.zeros_like(empty, dtype=torch.long)
    return torch.cat(values, dim=-2), torch.cat(indices, dim=-2)


def candidate_block_scores(scores: Tensor, visible_lengths: Tensor, block_size: int) -> Tensor:
    """Reduce each query's scores to one value per block.

    A block scores as its best position. The block that holds a query's newest position is always
    kept, since it may be only partly filled. Blocks a query cannot reach are never kept.

    Args:
        scores: ``[..., sequence, positions]`` with unreachable positions at ``-inf``.
        visible_lengths: ``[sequence, 1]`` from :func:`visible_compressed_lengths`, or
            ``[batch, sequence, 1]``.
        block_size: Positions per block.

    Returns:
        One score per block. The newest visible block gets the largest finite value.
    """
    width = scores.size(-1)
    blocks = F.pad(scores, (0, -width % block_size), value=-torch.inf)
    blocks = blocks.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = blocks.size(-1)
    newest = (visible_lengths - 1) // block_size
    return blocks.masked_fill_(
        torch.arange(num_blocks, device=scores.device) == newest, torch.finfo(scores.dtype).max
    )


def select_candidate_blocks(
    scores: Tensor, visible_lengths: Tensor, topk_blocks: int, block_size: int
) -> Tensor:
    """Return the best block IDs in ascending order, padded with -1."""
    blocks = candidate_block_scores(scores, visible_lengths, block_size)
    lengths = (visible_lengths + block_size - 1) // block_size
    return select_topk_positions(blocks, lengths, topk_blocks, 0)


def candidate_mask(indices: Tensor, block_size: int, positions: int) -> Tensor:
    """Expand block IDs only for the PyTorch path that supervises dense scores."""
    blocks = -(-positions // block_size)
    mask = torch.zeros(*indices.shape[:-1], blocks + 1, dtype=torch.bool, device=indices.device)
    mask.scatter_(-1, indices.masked_fill(indices < 0, blocks), True)
    return mask[..., :blocks].repeat_interleave(block_size, dim=-1)[..., :positions]


def select_topk_positions(
    scores: Tensor, visible_lengths: Tensor, topk: int, offset: int
) -> Tensor:
    """Pick each query's ``topk`` best compressed positions, in position order.

    Args:
        scores: ``[batch, sequence, positions]``.
        visible_lengths: ``[sequence, 1]`` from :func:`visible_compressed_lengths`.
        topk: Number of positions to keep per query.
        offset: Added to every kept position; the index of the first compressed row in the
            key/value tensor that :func:`sparse_attention` reads.

    Returns:
        ``[batch, sequence, min(topk, positions)]`` int64, with -1 in unused slots.
    """
    values, idxs = stable_topk(scores, min(topk, scores.size(-1)))
    # Unreachable and non-candidate positions score -inf; a query with fewer real choices than
    # slots leaves the rest unused. Unused slots sort last, so the kept ones stay in position
    # order.
    idxs = torch.where(values > -torch.inf, idxs, scores.size(-1)).sort(dim=-1).values
    return torch.where(idxs < scores.size(-1), idxs + offset, -1)


def selected_positions_mask(selected: Tensor, offset: int, positions: int) -> Tensor:
    """Mask of the compressed positions named by a selection.

    Args:
        selected: ``[batch, sequence, slots]`` rows from :func:`select_topk_positions`.
        offset: The offset that selection added to every position.
        positions: Number of compressed positions.

    Returns:
        ``[batch, sequence, positions]`` bool.
    """
    mask = torch.zeros(*selected.shape[:2], positions + 1, dtype=torch.bool, device=selected.device)
    mask.scatter_(-1, torch.where(selected < 0, positions, selected - offset), True)
    return mask[..., :positions]


def indexer_supervision_loss(
    scores: Tensor,
    supervised: Tensor,
    query: Tensor,
    window_kv: Tensor,
    compressed_kv: Tensor,
    attn_sink: Tensor,
    window: int,
    scale: float,
    valid: Tensor | None = None,
    positions_in_document: Tensor | None = None,
) -> Tensor:
    """KL divergence from the attention's distribution over compressed keys to the indexer's.

    The teacher is what the attention would do with every supervised key in reach: per head, a
    softmax over the sink, the query's window and the supervised compressed keys; the mass on
    the compressed keys, summed over the heads and renormalized over the supervised set, is the
    target. The student is the softmax of the indexer scores over the same set. Nothing flows
    into the teacher: the caller passes detached attention tensors.

    Args:
        scores: ``[batch, sequence, positions]`` indexer scores, with gradient.
        supervised: ``[batch, sequence, positions]`` bool, the keys each query is trained on.
        query: ``[batch, sequence, heads, dim]`` rotated attention queries.
        window_kv: ``[batch, sequence, dim]`` rotated per-token keys/values.
        compressed_kv: ``[batch, positions, dim]`` rotated compressed keys/values.
        attn_sink: ``[heads]`` sink logits.
        window: Sliding-window length.
        scale: Multiplier of the attention logits.
        positions_in_document: Per-token offsets for aligned packed graph inputs.
        valid: ``[batch, sequence]`` bool of the real tokens; None counts every token.

    Returns:
        The FP32 scalar sum over the real tokens.
    """
    batch, seq_len, heads, dim = query.shape
    positions = compressed_kv.size(1)
    per_query = max(batch * heads * (positions + window) * 8, 1)
    chunk = max(1, _SCORE_CHUNK_BYTES // per_query)
    keys = compressed_kv.float()
    window_kv = window_kv.float()
    sink = attn_sink.float().view(1, 1, heads, 1)
    total = scores.new_zeros((), dtype=torch.float32)
    for start in range(0, seq_len, chunk):
        stop = min(start + chunk, seq_len)
        mask = supervised[:, start:stop]
        q = query[:, start:stop].float()
        to_keys = torch.einsum("bshd,bpd->bshp", q, keys) * scale
        to_keys = to_keys.masked_fill(~mask.unsqueeze(2), -torch.inf)
        ids = window_indices(seq_len, window, query.device)[start:stop]
        to_window = torch.einsum("bshd,bswd->bshw", q, window_kv[:, ids.clamp(min=0)]) * scale
        to_window = to_window.masked_fill((ids < 0).view(1, stop - start, 1, -1), -torch.inf)
        if positions_in_document is not None:
            first = (
                torch.arange(start, stop, device=query.device)
                - positions_in_document[:, start:stop]
            )
            to_window = to_window.masked_fill(
                ids[None, :, None, :] < first[..., None, None], -torch.inf
            )
        denominator = torch.cat(
            [to_keys, to_window, sink.expand(batch, stop - start, heads, 1)], dim=-1
        ).logsumexp(dim=-1, keepdim=True)
        # Keep the relative mass of different heads even when the sink dominates.
        some = mask.any(dim=-1, keepdim=True)
        centered = denominator - denominator.amin(dim=2, keepdim=True)
        log_mass = (to_keys - centered).logsumexp(dim=2)
        target = log_mass.masked_fill(~some, 0.0).softmax(dim=-1).masked_fill(~mask, 0.0)
        # A query with nothing to supervise contributes zero; keep its row finite for autograd.
        student = scores[:, start:stop].float().masked_fill(~mask & some, -torch.inf)
        student = student.log_softmax(dim=-1)
        terms = target * (target.clamp_min(1e-10).log() - student)
        tokens = torch.where(mask, terms, 0.0).sum(dim=-1)
        if valid is not None:
            tokens = torch.where(valid[:, start:stop], tokens, 0.0)
        total = total + tokens.sum()
    return total


class _GatherRows(torch.autograd.Function):
    """``kv.gather`` along the rows, with a backward pass that adds up in FP32.

    Many queries read the same row. Autograd would add their gradients in the dtype of the
    row, and a BF16 sum keeps eight bits of it and depends on the order of the additions.
    """

    @staticmethod
    def forward(ctx: Any, kv: Tensor, rows: Tensor) -> Tensor:
        """Gather ``[batch, n]`` ``rows`` of the ``[batch, rows, dim]`` ``kv``."""
        ctx.save_for_backward(rows)
        ctx.shape, ctx.dtype = kv.shape, kv.dtype
        return kv.gather(1, rows.unsqueeze(-1).expand(-1, -1, kv.size(-1)))

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor, None]:
        """Add the gradients of every read of a row, then round once."""
        (rows,) = ctx.saved_tensors
        batch, num_rows, dim = ctx.shape
        # One table for all batch rows: index_add_ is deterministic when PyTorch is asked to be.
        table = rows + torch.arange(batch, device=rows.device).unsqueeze(1) * num_rows
        total = grad.new_zeros(batch * num_rows, dim, dtype=torch.float32)
        total.index_add_(0, table.reshape(-1), grad.reshape(-1, dim).float())
        return total.view(ctx.shape).to(ctx.dtype), None


def sparse_attention(
    query: Tensor, kv: Tensor, attn_sink: Tensor, indices: Tensor, scale: float
) -> Tensor:
    """Attend each query to the rows of ``kv`` named by ``indices``.

    One latent per position serves as both key and value for every head. ``attn_sink`` is a
    per-head logit that takes part in the softmax without contributing a value, so a query
    whose slots are all empty gets a zero output.

    Args:
        query: ``[batch, sequence, heads, dim]``.
        kv: ``[batch, rows, dim]``.
        attn_sink: ``[heads]``.
        indices: ``[batch, sequence, slots]`` row numbers into ``kv``; -1 marks an empty slot.
        scale: Multiplier of the attention logits.

    Returns:
        ``[batch, sequence, heads, dim]`` in the dtype of ``query``.
    """
    batch, seq_len, heads, dim = query.shape
    slots = indices.size(-1)
    per_query = max(batch * slots * (dim + heads * 4) * kv.element_size(), 1)
    chunk = max(1, _SCORE_CHUNK_BYTES // per_query)
    sink = attn_sink.float().view(1, 1, heads, 1)
    outputs = []
    for start in range(0, seq_len, chunk):
        ids = indices[:, start : start + chunk]
        length = ids.size(1)
        gathered = _GatherRows.apply(kv, ids.clamp(min=0).reshape(batch, -1))
        gathered = gathered.view(batch, length, slots, dim)
        logits = torch.einsum("bshd,bskd->bshk", query[:, start : start + chunk], gathered)
        logits = (logits.float() * scale).masked_fill((ids < 0).unsqueeze(2), -torch.inf)
        probs = torch.cat([logits, sink.expand(batch, length, heads, 1)], dim=-1).softmax(dim=-1)
        probs = probs[..., :-1].to(gathered.dtype)
        outputs.append(torch.einsum("bshk,bskd->bshd", probs, gathered).to(query.dtype))
    return torch.cat(outputs, dim=1)


def ngram_hash_rows(
    compressed_ids: Tensor,
    multipliers: Tensor,
    primes: Tensor,
    pad_id: int,
    *,
    positions_in_document: Tensor | None = None,
) -> Tensor:
    """Hash the n-grams ending at every position into rows of their own tables.

    A position is hashed with the ``multipliers.numel() - 1`` positions before it. The running
    XOR after ``i`` lookbacks is the hash of the ``(i + 1)``-gram, and each of its heads reduces
    that hash modulo its own prime. Lookback stops at the start of the row and at any dead
    position, so an n-gram never spans either.

    Args:
        compressed_ids: ``[batch, sequence]`` int64 compressed token IDs;
            :data:`ENGRAM_DEAD_TOKEN` marks a dead position.
        multipliers: ``[max_ngram_size]`` int64 hash multipliers of one Engram layer.
        primes: ``[max_ngram_size - 1, heads]`` int64 table sizes of that layer.
        pad_id: Compressed ID that stands in for a blocked lookback.
        positions_in_document: Per-token positions if a row holds several documents.

    Returns:
        ``[batch, sequence, (max_ngram_size - 1) * heads]`` int64 rows, each inside its table.
    """
    batch, seq_len = compressed_ids.shape
    positions = torch.arange(seq_len, device=compressed_ids.device).expand(batch, seq_len)
    blocked = torch.zeros_like(positions, dtype=torch.bool)
    tokens = []
    for shift in range(multipliers.numel()):
        source = compressed_ids.gather(1, (positions - shift).clamp_min(0))
        blocked = blocked | (positions < shift) | (source == ENGRAM_DEAD_TOKEN)
        if positions_in_document is not None:
            blocked = blocked | (positions_in_document < shift)
        tokens.append(torch.where(blocked, pad_id, source))
    products = torch.stack(tokens, dim=-1) * multipliers
    rolling, rows = products[..., 0], []
    for order in range(1, multipliers.numel()):
        rolling = torch.bitwise_xor(rolling, products[..., order])
        rows.append(rolling.unsqueeze(-1) % primes[order - 1])
    return torch.cat(rows, dim=-1)


def engram_gated_residual(
    streams: Tensor,
    key: Tensor,
    value: Tensor,
    gamma: Tensor,
    eps: float,
    clamp: float = 1e-6,
    token_mask: Tensor | None = None,
) -> Tensor:
    """Add the Engram value to every residual stream, gated by how well the stream matches its key.

    The gate is the sigmoid of the signed square root of a normalized dot product. The stream
    and the key are each RMS-normalized per (token, stream) over ``dim``.

    Args:
        streams: ``[..., streams, dim]`` residual streams.
        key: ``[..., streams, dim]`` one key per stream.
        value: ``[..., dim]`` value shared by the streams.
        gamma: ``[streams, dim]`` elementwise weight of the dot product.
        eps: Epsilon inside both normalizations.
        clamp: Lower bound of the dot product's magnitude before the square root.
        token_mask: ``[...]`` bool; False closes the gate so the position passes through.

    Returns:
        The updated streams in the dtype of ``streams``.
    """
    hidden, key = streams.float(), key.float()
    rstd = torch.rsqrt(hidden.square().mean(-1) + eps) * torch.rsqrt(key.square().mean(-1) + eps)
    dot = (hidden * gamma.float() * key).sum(-1) * rstd * hidden.size(-1) ** -0.5
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(clamp).sqrt(), dot))
    if token_mask is not None:
        gate = gate.masked_fill(~token_mask.unsqueeze(-1), 0)
    return (hidden + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(streams.dtype)


class _ProjectStreams(torch.autograd.Function):
    """:func:`project_streams` with a backward pass that keeps the streams in their own dtype."""

    @staticmethod
    def forward(ctx: Any, streams: Tensor, weight: Tensor, eps: float) -> Tensor:
        """Project and normalize in FP32."""
        wide = streams.float()
        projected = F.linear(wide, weight.float())
        rstd = torch.rsqrt(wide.square().mean(-1, keepdim=True) + eps)
        ctx.save_for_backward(streams, weight, projected, rstd)
        return projected * rstd

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor | None, Tensor | None, None]:
        """Gradients of the streams and the projection."""
        streams, weight, projected, rstd = ctx.saved_tensors
        wide = streams.float()
        scaled = grad * rstd
        grad_streams = grad_weight = None
        if ctx.needs_input_grad[1]:
            grad_weight = (scaled.flatten(0, -2).t() @ wide.flatten(0, -2)).to(weight.dtype)
        if ctx.needs_input_grad[0]:
            # d rstd / d streams = -rstd ** 3 * streams / width
            pull = (grad * projected).sum(-1, keepdim=True) * rstd**3 / wide.size(-1)
            grad_streams = (scaled @ weight.float() - wide * pull).to(streams.dtype)
        return grad_streams, grad_weight, None


def project_streams(streams: Tensor, weight: Tensor, eps: float) -> Tensor:
    """Project the RMS-normalized, flattened residual streams onto the mixing logits.

    Args:
        streams: ``[..., width]`` flattened residual streams.
        weight: ``[mixes, width]`` projection.
        eps: Epsilon inside the square root of the normalization.

    Returns:
        FP32 ``[..., mixes]``: ``streams @ weight.T * rsqrt(mean(streams ** 2) + eps)``.
    """
    return _ProjectStreams.apply(streams, weight, eps)


def hyper_connection_mixes(
    streams: Tensor,
    weight: Tensor,
    bias: Tensor,
    alpha_pre: Tensor,
    alpha_post: Tensor,
    alpha_res: Tensor,
    num_streams: int,
    norm_eps: float,
    eps: float,
    sinkhorn_iterations: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Derive the three hyper-connection coefficient sets from the residual streams.

    One projection of the RMS-normalized, flattened streams yields the weights that collapse
    the streams into a sublayer input (``pre``), those that write a sublayer output back to
    every stream (``post``), and a stream-to-stream matrix (``comb``) made doubly stochastic by
    Sinkhorn iterations. In single-pass hyper connections a sublayer uses its own ``post`` and
    ``comb`` and hands its ``pre`` to the next sublayer.

    Args:
        streams: ``[..., num_streams * dim]``.
        weight: ``[num_streams ** 2 + 2 * num_streams, num_streams * dim]`` projection.
        bias: ``[num_streams ** 2 + 2 * num_streams]``.
        alpha_pre: Scalar scale of the ``pre`` logits.
        alpha_post: Scalar scale of the ``post`` logits.
        alpha_res: Scalar scale of the ``comb`` logits.
        num_streams: Number of residual streams.
        norm_eps: Epsilon inside the square root of the stream normalization.
        eps: Epsilon of the ``pre`` weights and of the Sinkhorn normalizations.
        sinkhorn_iterations: Number of column normalizations of ``comb``.

    Returns:
        FP32 ``pre`` and ``post`` shaped ``[..., num_streams]`` and ``comb`` shaped
        ``[..., num_streams, num_streams]``.
    """
    n = num_streams
    mixes = project_streams(streams, weight, norm_eps)
    bias = bias.float()
    pre = torch.sigmoid(mixes[..., :n] * alpha_pre.float() + bias[:n]) + eps
    post = 2 * torch.sigmoid(mixes[..., n : 2 * n] * alpha_post.float() + bias[n : 2 * n])
    comb = (mixes[..., 2 * n :] * alpha_res.float() + bias[2 * n :]).unflatten(-1, (n, n))
    comb = comb.softmax(dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iterations - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb


def initial_pre_mix(streams: Tensor, num_streams: int) -> Tensor:
    """The ``pre`` weights of the first sublayer: all weight on the first stream."""
    pre = streams.new_zeros(*streams.shape[:-1], num_streams, dtype=torch.float32)
    pre[..., 0] = 1.0
    return pre


def aggregate_streams(streams: Tensor, pre: Tensor, num_streams: int) -> Tensor:
    """Collapse ``[..., num_streams * dim]`` streams into ``[..., dim]`` with the ``pre`` weights."""
    split = streams.unflatten(-1, (num_streams, -1))
    return (pre.unsqueeze(-1) * split.float()).sum(dim=-2).to(streams.dtype)


def mix_streams(
    branch: Tensor, streams: Tensor, post: Tensor, comb: Tensor, num_streams: int
) -> Tensor:
    """Write a sublayer output to every stream and mix the previous streams through ``comb``.

    Stream ``j`` of the result is ``post[j] * branch + sum_k comb[k, j] * streams[k]``.

    Args:
        branch: ``[..., dim]`` sublayer output.
        streams: ``[..., num_streams * dim]`` streams the sublayer read.
        post: ``[..., num_streams]``.
        comb: ``[..., num_streams, num_streams]``.
        num_streams: Number of residual streams.

    Returns:
        ``[..., num_streams * dim]`` in the dtype of ``streams``.
    """
    residual = streams.unflatten(-1, (num_streams, -1)).float()
    mixed = torch.einsum("...kj,...kc->...jc", comb, residual)
    mixed = mixed + post.unsqueeze(-1) * branch.float().unsqueeze(-2)
    return mixed.flatten(-2).to(streams.dtype)
