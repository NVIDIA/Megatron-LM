# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Fused GPU kernels for DeepSeek-V4.1 attention and hyper connections, as drop-ins for :mod:`.ops`.

:mod:`.ops` defines the arithmetic in plain PyTorch, where the sparse attention gathers every
selected key of every query and the indexer loss scores every compressed position. This module
runs the two through the kernels that Megatron Core's DeepSeek-V4 attention uses instead:

* FlashMLA's sparse attention forward with cuDNN's backward for it;
* cuDNN's indexer scores and radix top-k for the selection of compressed positions;
* a log-space teacher on the selected keys and cuDNN's sparse indexer gradients.

The hyper connections of :mod:`.ops` mix the full-width residual streams in FP32 and keep those
copies for the backward pass; :func:`hyper_connection_mixes`, :func:`aggregate_streams` and
:func:`mix_streams` run the same mixing on Megatron Core's fused mHC operations, which keep the
streams in their own dtype. Where the streams have a width they are built for,
:func:`single_pass_collapse` and :func:`single_pass_mix` run a whole sublayer's mixing on the
fused single-pass kernels (``modeling.fused_mhc_single_pass``) instead: three
kernels forward, and one pass over the streams for all of their gradients.

The kernels need a CUDA device, BF16 activations and 512-wide attention heads;
:func:`unavailable_reason` says whether a model can use them. A FlashMLA build carries kernels
for some GPU generations only, and nothing but running one tells which. A model that leaves the
choice open therefore gets the kernels on compute capability 10.x (Blackwell), where they are
tested, and plain PyTorch elsewhere; asking for them by name also takes them on 9.0 (Hopper).
Importing the module needs PyTorch only: Megatron Core's wrappers are loaded on first use.
"""

import functools
import inspect
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from megatron.bridge.models.deepseek.deepseek_v41.modeling import ops

HEAD_DIM = 512
"""Width of the key/value latent that FlashMLA's sparse attention kernel is built for."""

INDEX_HEAD_DIM = 128
"""Width of an indexer head that cuDNN's sparse indexer backward is built for."""

INDEX_HEADS = (32, 64)
"""Numbers of indexer heads that cuDNN's BF16 indexer scores are built for."""

TESTED_CAPABILITY = 10
"""Major CUDA compute capability (Blackwell) that the kernel path is tested on."""

_BACKWARD_BLOCK = 128
"""Selected positions per block of cuDNN's sparse indexer backward."""

_OUTPUT_ROTATION_ELEMENTS = 2**31
"""Elements of an attention output from which Megatron Core's Triton kernels cannot remove the
query rotation: they form row offsets in int32, which wrap (NVIDIA/Megatron-LM#10861)."""


def unavailable_reason(config: Any, requested: bool = False) -> str | None:
    """Why the fused kernels cannot run a model here, or None when they can.

    Args:
        config: Transformer config with ``v_head_dim``, ``num_attention_heads`` and
            ``params_dtype``.
        requested: Whether the model asks for the kernels by name. Unasked, they are used on
            the GPU generation they are tested on only.
    """
    if not torch.cuda.is_available():
        return "no CUDA device is available"
    capability = torch.cuda.get_device_capability()
    if capability[0] < TESTED_CAPABILITY and not requested:
        return (
            f"the kernels are tested on compute capability {TESTED_CAPABILITY}.x, and the "
            f"installed FlashMLA may have none for {capability[0]}.{capability[1]}"
        )
    if getattr(config, "deterministic_mode", False):
        return "deterministic_mode is not supported by the DeepSeek-V4.1 kernel path yet"
    if config.v_head_dim != HEAD_DIM:
        return f"FlashMLA needs {HEAD_DIM}-wide attention heads, not {config.v_head_dim}"
    if config.params_dtype != torch.bfloat16:
        return f"the kernels run in BF16, not {config.params_dtype}"
    from megatron.core.transformer.experimental_attention_variant import dsa_cudnn_kernels
    from megatron.core.utils import _missing_cudnn_dsa_kernel_dependencies

    missing = _missing_cudnn_dsa_kernel_dependencies()
    if missing:
        return f"missing packages: {', '.join(missing)}"
    if dsa_cudnn_kernels._flash_mla_head_padding(config.num_attention_heads) is None:
        return (
            f"FlashMLA cannot run {config.num_attention_heads} attention heads on a device of "
            f"compute capability {capability[0]}.{capability[1]}"
        )
    return None


def sparse_attention(
    query: Tensor,
    kv: Tensor,
    attn_sink: Tensor,
    indices: Tensor,
    scale: float,
    unrotate: Tensor | None = None,
    *,
    selected: Tensor | None = None,
    layout: Any | None = None,
) -> tuple[Tensor, Tensor]:
    """:func:`.ops.sparse_attention` on FlashMLA, differentiable through cuDNN's backward.

    Args:
        query: ``[batch, sequence, heads, dim]`` BF16.
        kv: ``[batch, rows, dim]`` BF16.
        attn_sink: ``[heads]`` FP32.
        indices: ``[batch, sequence, slots]`` row numbers into ``kv``; -1 marks an empty slot.
        scale: Multiplier of the attention logits.
        selected: Compressed rows appended after each query's sliding window.
        layout: Forward-local owner of the last compacted selection.
        unrotate: Complex rotations of the query positions, ``[sequence, rotary // 2]`` or
            ``[batch, sequence, rotary // 2]``. Given, they are removed from the last
            ``rotary`` channels of every output head, as :func:`.ops.rotate_tail` does with
            ``inverse=True``. Megatron Core's Triton kernel does it in the tensor that the
            attention keeps for its backward pass, which saves a copy of the output. An output
            too large for that kernel is rotated by :func:`.ops.rotate_tail` itself.

    Returns:
        The ``[batch, sequence, heads, dim]`` output, and the FP32 ``[batch, sequence, heads]``
        log-sum-exp of each head's logits over its keys, the sink excluded and detached.
    """
    from megatron.core.ops.attention.csa import output_rope
    from megatron.core.transformer.experimental_attention_variant.csa_utils import (
        packed_sparse_attention,
    )

    batch, seq_len, heads, dim = query.shape
    in_kernel = None
    fits_kernel = query.numel() < _OUTPUT_ROTATION_ELEMENTS
    if unrotate is not None and output_rope.HAVE_TRITON and fits_kernel:
        rotations = unrotate.reshape(-1, unrotate.size(-1))
        position = torch.arange(batch * seq_len, dtype=torch.int32, device=query.device)
        in_kernel = output_rope.OutputRopeParams(
            # One table row per position; the two halves hold the pairs' first and second factor.
            cos=torch.cat([rotations.real, rotations.real], dim=-1).contiguous(),
            sin=torch.cat([rotations.imag, rotations.imag], dim=-1).contiguous(),
            nope_dim=dim - 2 * unrotate.size(-1),
            pos_dim=2 * unrotate.size(-1),
            # The rows are one flat run of queries whose table rows are named one by one.
            # (Computed on the device: a CUDA graph cannot capture a copy from host memory.)
            cu_seqlens_q=position[:2] * (batch * seq_len),
            position_ids=position if unrotate.ndim == 3 else position % seq_len,
        )
    rows = kv.size(1)
    # A Reuse layer consumes the very same selection and window. Keep only
    # the latest compact plan. Recompute produces new selections and misses.
    cached = layout.packed_indices if layout is not None else None
    if cached is not None and cached[0] is indices and cached[1] is selected and cached[2] == rows:
        flat, used = cached[3:]
    else:
        window = indices
        if selected is not None:
            indices = torch.cat([indices, selected], dim=-1)
        if batch > 1:
            first_row = torch.arange(batch, device=indices.device).view(batch, 1, 1) * rows
            indices = torch.where(indices >= 0, indices + first_row, -1)
        flat = indices.reshape(batch * seq_len, -1).int()
        flat, used = packed_sparse_attention._compact_flat_topk_idxs(flat)
        if layout is not None:
            layout.packed_indices = (window, selected, rows, flat, used)
    output, lse, _ = packed_sparse_attention.CSASparseAttnFunc.apply(
        query.reshape(batch * seq_len, heads, dim),
        kv.reshape(batch * rows, dim),
        attn_sink.float(),
        flat,
        used,
        scale,
        0,
        None,
        None,
        in_kernel,
    )
    output = output.view(batch, seq_len, heads, -1)
    if unrotate is not None and in_kernel is None:
        output = ops.rotate_tail(output, unrotate, 2 * unrotate.size(-1), inverse=True)
    return output, lse.detach().view(batch, seq_len, heads).float()


class _SparseIndexerLoss(torch.autograd.Function):
    """Sum over the queries of ``KL(attention || indexer)`` on each query's selected positions.

    The forward pass computes the teacher in log space and the indexer gradients
    with cuDNN. The backward pass scales the stored gradients.
    """

    @staticmethod
    def forward(
        ctx: Any,
        index_query: Tensor,
        index_keys: Tensor,
        head_weights: Tensor,
        scores: Tensor,
        selected: Tensor,
        query: Tensor,
        compressed_kv: Tensor,
        lse: Tensor,
        scale: float,
    ) -> Tensor:
        """See :func:`sparse_indexer_loss` for the arguments."""
        from megatron.core.transformer.experimental_attention_variant import dsa_cudnn_kernels

        dsa_cudnn_kernels._ensure_dsa_namespace()
        batch, seq_len, slots = selected.shape
        positions = index_keys.size(1)
        queries = batch * seq_len
        tiny = torch.finfo(torch.float32).tiny

        supervised = selected >= 0
        student = scores.float()
        some = supervised.any(dim=-1, keepdim=True)
        student = (
            student.masked_fill(~supervised, -torch.inf).masked_fill(~some, 0.0).log_softmax(dim=-1)
        )

        # One table of keys for all rows, as in the attention itself.
        first_row = torch.arange(batch, device=selected.device).view(batch, 1, 1) * positions
        table_rows = torch.where(supervised, selected + first_row, -1).view(1, queries, slots)
        from megatron.bridge.models.deepseek.deepseek_v41.modeling.indexer_kernels import (
            selected_teacher,
        )

        target = selected_teacher(query, compressed_kv, lse, table_rows, scale).view_as(student)
        terms = target * (target.clamp_min(1e-10).log() - student)
        loss = torch.where(supervised, terms, 0.0).sum()

        # cuDNN averages over the queries; the coefficient turns that into their sum. A slot
        # with no key points at row 0 with zero attention and (almost) zero indexer mass.
        predict = student.exp().masked_fill(~supervised, 0.0).clamp_min(tiny)
        padded_query, padded_weights, index_heads = (
            dsa_cudnn_kernels._pad_indexer_heads_for_backward(
                index_query.reshape(1, queries, *index_query.shape[2:]),
                head_weights.reshape(1, queries, -1),
            )
        )
        target, predict, table_rows = dsa_cudnn_kernels._pad_sparse_backward_topk(
            target.view(1, queries, slots),
            predict.view(1, queries, slots),
            table_rows.int(),
            _BACKWARD_BLOCK,
        )
        grad_query, grad_weights, grad_keys = dsa_cudnn_kernels._run_sparse_indexer_backward(
            padded_query.contiguous(),
            padded_weights.contiguous(),
            index_keys.reshape(1, batch * positions, -1),
            target.contiguous(),
            predict.contiguous(),
            table_rows.contiguous(),
            loss_coeff=float(queries),
            grad_loss=torch.ones((), dtype=torch.float32, device=selected.device),
            block_i=_BACKWARD_BLOCK,
        )
        grad_query, grad_weights = dsa_cudnn_kernels._slice_indexer_backward_head_grads(
            grad_query, grad_weights, index_heads
        )
        ctx.save_for_backward(
            grad_query.view_as(index_query).to(index_query.dtype),
            grad_keys.view_as(index_keys).to(index_keys.dtype),
            grad_weights.view_as(head_weights).to(head_weights.dtype),
        )
        return loss

    @staticmethod
    def backward(ctx: Any, grad_loss: Tensor) -> tuple[Tensor | None, ...]:
        """Scale the gradients that the forward pass stored."""
        grad_query, grad_keys, grad_weights = ctx.saved_tensors
        return (
            grad_query * grad_loss,
            grad_keys * grad_loss,
            grad_weights * grad_loss,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def sparse_indexer_loss(
    index_query: Tensor,
    index_keys: Tensor,
    head_weights: Tensor,
    scores: Tensor,
    selected: Tensor,
    query: Tensor,
    compressed_kv: Tensor,
    attn_sink: Tensor,
    lse: Tensor,
    scale: float,
    valid: Tensor | None = None,
) -> Tensor:
    """:func:`.ops.indexer_supervision_loss` for an indexer trained on its own selection.

    The attention then attends to exactly the supervised keys, so the teacher's normalizer is
    the one the attention kernel returned. Gradients reach the three indexer inputs only.

    Args:
        index_query: ``[batch, sequence, index_heads, index_dim]`` BF16 rotated indexer queries.
        index_keys: ``[batch, positions, index_dim]`` BF16 rotated indexer keys.
        head_weights: ``[batch, sequence, index_heads]`` BF16, already scaled.
        scores: ``[batch, sequence, slots]`` unquantized scores on the selected keys.
        selected: ``[batch, sequence, slots]`` selected compressed positions, used slots first;
            -1 marks an unused slot.
        query: ``[batch, sequence, heads, dim]`` BF16 rotated attention queries.
        compressed_kv: ``[batch, positions, dim]`` BF16 rotated compressed keys/values.
        attn_sink: ``[heads]`` sink logits.
        lse: ``[batch, sequence, heads]`` from :func:`sparse_attention` run on the query's
            window and ``selected``.
        scale: Multiplier of the attention logits.
        valid: ``[batch, sequence]`` bool of the real tokens; None counts every token.

    Returns:
        The FP32 scalar sum over the real tokens.
    """
    if valid is not None:
        selected = selected.masked_fill(~valid.unsqueeze(-1), -1)
    # cuDNN walks the selection in whole blocks.
    padding = -selected.size(-1) % _BACKWARD_BLOCK
    if padding:
        selected = F.pad(selected, (0, padding), value=-1)
        scores = F.pad(scores, (0, padding))
    heads = attn_sink.numel()
    return _SparseIndexerLoss.apply(
        index_query,
        index_keys,
        head_weights,
        scores.detach(),
        selected,
        query.detach(),
        compressed_kv.detach(),
        torch.logaddexp(lse, attn_sink.detach().float().view(1, 1, heads)),
        scale,
    )


def indexer_scores(
    query: Tensor,
    keys: Tensor,
    head_weights: Tensor,
    visible_lengths: Tensor,
    *,
    q_scale: Tensor | None = None,
    k_scale: Tensor | None = None,
) -> Tensor:
    """:func:`.ops.indexer_scores` on cuDNN's indexer kernel, without the per-head scores.

    The kernel scores every position of a row for every query of that row; the queries' reach
    is applied afterwards, as in :mod:`.ops`, so that the rows may start anywhere in their
    documents. The scores carry no gradient.

    Args:
        query: ``[batch, sequence, heads, dim]`` rotated indexer queries.
        keys: ``[batch, positions, dim]`` rotated indexer keys, one shared head.
        q_scale: Logical rowwise scales of MXFP8 queries, or None for BF16.
        k_scale: Packed scales of the shared MXFP8 keys, or None for BF16.
        head_weights: ``[batch, sequence, heads]`` BF16, already scaled.
        visible_lengths: ``[sequence, 1]`` or ``[batch, sequence, 1]`` number of positions each
            query can reach.

    Returns:
        ``[batch, sequence, positions]`` FP32, ``-inf`` at positions out of reach.
    """
    from cudnn import DSA

    batch, seq_len, heads, dim = query.shape
    positions = keys.size(1)
    rows = torch.arange(batch + 1, device=query.device, dtype=torch.int32)
    precision = {}
    if q_scale is not None:
        if k_scale is None:
            raise ValueError("MXFP8 index scoring requires key and query scales.")
        from megatron.bridge.models.deepseek.deepseek_v41.modeling.indexer_kernels import (
            packed_scales,
        )

        scales, prefix = packed_scales(q_scale, rows, heads)
        precision = dict(
            precision="mxfp8",
            q_scale=scales,
            k_scale=k_scale,
            cu_seqlens_q_scale_padded=prefix,
            cu_seqlens_k_scale_padded=rows * (k_scale.size(1) // batch),
        )
    scores = DSA.indexer_forward_wrapper(
        query.detach().reshape(batch * seq_len, heads, dim).contiguous(),
        keys.detach().reshape(batch * positions, 1, dim).contiguous(),
        head_weights.detach().reshape(batch * seq_len, heads).contiguous(),
        ratio=1,
        cu_seqlens_q=rows * seq_len,
        cu_seqlens_k=rows * positions,
        max_seqlen_q=seq_len,
        max_seqlen_k=positions,
        # Every key of the row is in reach for the kernel.
        q_causal_offsets=torch.full_like(rows[:-1], positions),
        **precision,
    )["scores"].view(batch, seq_len, positions)
    reachable = torch.arange(positions, device=query.device) < visible_lengths
    return scores.masked_fill_(~reachable, -torch.inf)


@functools.cache
def _stable_topk_options() -> dict[str, Any]:
    """Options of cuDNN's top-k that keep the lowest positions among equal scores at the cut.

    Empty for a cuDNN frontend whose top-k has no such options yet.
    """
    from cudnn import DSA

    parameters = inspect.signature(DSA.indexer_top_k_wrapper).parameters
    if "tie_break" in parameters and "deterministic" in parameters:
        # As cuDNN documents them: 1 keeps the smaller positions among equal scores, and
        # ``deterministic`` makes the selection at the cut repeatable.
        return {"tie_break": 1, "deterministic": True}
    return {}


def select_topk_positions(
    scores: Tensor, visible_lengths: Tensor, topk: int, offset: int
) -> Tensor:
    """:func:`.ops.select_topk_positions` on cuDNN's radix top-k.

    Among equal scores at the cut :mod:`.ops` keeps the lowest positions. The kernel does so
    too where the installed cuDNN frontend can be told to (see :func:`_stable_topk_options`).
    Older releases leave the choice to the kernel: it selects the same number of positions
    with the same scores, but not always the same positions, and not always the positions
    that another call on the same scores selects.

    Args:
        scores: ``[batch, sequence, positions]``, ``-inf`` where a query has no choice.
        visible_lengths: ``[sequence, 1]`` or ``[batch, sequence, 1]`` number of positions each
            query can reach.
        topk: Number of positions to keep per query.
        offset: Added to every kept position.

    Returns:
        ``[batch, sequence, min(topk, positions)]`` int64 in position order, -1 in unused slots.
    """
    from cudnn import DSA

    from megatron.core.transformer.experimental_attention_variant.csa_utils import packed_layout

    batch, seq_len, positions = scores.shape
    slots = min(topk, positions)
    flat = scores.reshape(batch * seq_len, positions).contiguous()
    lengths = visible_lengths.expand(batch, seq_len, 1).reshape(-1).clamp(max=positions)
    lengths = lengths.to(torch.int32).contiguous()
    # The radix kernel loads eight floats per vector, including on ragged rows.
    if flat.stride(0) % 8:
        flat = F.pad(flat, (0, -positions % 8), value=-torch.inf)
    picked = DSA.indexer_top_k_wrapper(
        flat, lengths, top_k=slots, next_n=1, return_val=False, **_stable_topk_options()
    )["indices"]
    # Drops the slots past a query's reach and the positions that score -inf.
    picked, _ = packed_layout.sanitize_topk(picked, flat, lengths)
    picked = torch.where(picked >= 0, picked.long(), positions).sort(dim=-1).values
    return torch.where(picked < positions, picked + offset, -1).view(batch, seq_len, slots)


@torch.no_grad()
def select_indexer_keys(
    query: Tensor,
    keys: Tensor,
    weights: Tensor,
    visible: Tensor,
    topk: int,
    *,
    candidates: Tensor | None,
    block_size: int,
    publish_blocks: int,
    mxfp8: bool,
    supervised: bool,
    first_key: Tensor | None = None,
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    """Select sorted, document-local IDs without keeping a full score matrix.

    A Full layer can publish a compact list of block IDs for later Reindex
    layers. MXFP8 affects only the ranking. Supervision always uses the original
    projections on the winning keys, keeping its gradients at model precision.
    """
    from megatron.bridge.models.deepseek.deepseek_v41.modeling import indexer_kernels

    batch, length, heads, _ = query.shape
    positions = keys.size(1)
    width = positions if candidates is None else candidates.size(-1) * block_size
    slots = min(topk, positions)
    visible = visible.expand(batch, length, 1).clamp(max=positions).contiguous()
    selected = torch.empty((batch, length, slots), device=query.device, dtype=torch.long)
    published = None
    if publish_blocks:
        count = min(publish_blocks, -(-positions // block_size))
        published = selected.new_empty(batch, length, count)

    k, k_scale = keys.contiguous(), None
    if mxfp8:
        if torch.cuda.get_device_capability(query.device)[0] < TESTED_CAPABILITY:
            raise ValueError("MXFP8 index selection requires a Blackwell or newer GPU.")
        k, k_scale = indexer_kernels.quantize(k)
        if candidates is None:
            rows = torch.arange(batch + 1, device=query.device, dtype=torch.int32)
            k_scale, _ = indexer_kernels.packed_scales(k_scale, rows, 1)

    # Limit the largest FP32 score allocation, including the wider candidate
    # source. The radix scratch on a Reindex tile also scales with its row count.
    chunk = max(1, (152 << 20) // (4 * batch * width))
    if candidates is not None:
        chunk = min(chunk, 2048)
    for start in range(0, length, chunk):
        part = slice(start, start + chunk)
        q, q_scale = query[:, part].contiguous(), None
        w = weights[:, part].contiguous()
        reach = visible[:, part]
        if mxfp8:
            q, q_scale = indexer_kernels.quantize(q)
        if candidates is None:
            scores = indexer_scores(q, k, w, reach, q_scale=q_scale, k_scale=k_scale)
            if first_key is not None:
                scores.masked_fill_(
                    torch.arange(positions, device=query.device) < first_key[:, part], -torch.inf
                )
            selected[:, part] = select_topk_positions(scores, reach, slots, 0)
            if published is not None:
                blocks = ops.candidate_block_scores(scores, reach, block_size)
                lengths = (reach + block_size - 1) // block_size
                select = (
                    select_topk_positions if _stable_topk_options() else ops.select_topk_positions
                )
                published[:, part] = select(blocks, lengths, publish_blocks, 0)
        else:
            blocks = candidates[:, part]
            scores = indexer_kernels.score_blocks(
                q, k, w, q_scale, k_scale, blocks, reach, block_size
            )
            # Candidate IDs are sorted. Unavailable and future positions
            # already score -inf, including the tail of the newest block.
            winners = select_topk_positions(scores, reach, slots, 0)
            ids = blocks.gather(-1, winners.clamp_min(0) // block_size)
            local = ids * block_size + winners % block_size
            selected[:, part] = local.masked_fill_(winners < 0, -1)
        del scores

    prediction = None
    if supervised:
        prediction = indexer_kernels.score_blocks(
            query.contiguous(),
            keys.contiguous(),
            weights.contiguous(),
            None,
            None,
            selected,
            visible,
            1,
        )
    return selected, published, prediction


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
    """:func:`.ops.hyper_connection_mixes` with Megatron Core's fused Sinkhorn iterations.

    Args:
        streams: ``[..., num_streams * dim]`` residual streams.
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
    from megatron.core.fusions import fused_mhc_kernels as fused

    n = num_streams
    mixes = ops.project_streams(streams, weight, norm_eps)
    bias = bias.float()
    pre = torch.sigmoid(mixes[..., :n] * alpha_pre.float() + bias[:n]) + eps
    post = 2 * torch.sigmoid(mixes[..., n : 2 * n] * alpha_post.float() + bias[n : 2 * n])
    comb = mixes[..., 2 * n :] * alpha_res.float() + bias[2 * n :]
    # The fused operations take [sequence, batch, ...]: every token is its own sequence entry.
    comb = fused.fused_sinkhorn(comb.reshape(-1, 1, n, n), sinkhorn_iterations, eps)
    return pre, post, comb.reshape(*mixes.shape[:-1], n, n)


def single_pass_supported(streams: Tensor, weight: Tensor, num_streams: int) -> bool:
    """Whether the fused single-pass kernels take these streams and this projection.

    They are built for BF16 streams of ``[batch, sequence, num_streams * dim]`` with four
    streams, an FP32 projection and widths that their launch tiles divide.
    """
    from megatron.bridge.models.deepseek.deepseek_v41.modeling import fused_mhc_single_pass

    return fused_mhc_single_pass.single_pass_fast_supports(streams, num_streams, weight)


def single_pass_collapse(
    streams: Tensor,
    pre_mix: Tensor,
    weight: Tensor,
    bias: Tensor,
    alpha_pre: Tensor,
    alpha_post: Tensor,
    alpha_res: Tensor,
    num_streams: int,
    norm_eps: float,
    eps: float,
    sinkhorn_iterations: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Any]:
    """Collapse the streams for a sublayer and derive its mixes, in one fused function.

    :func:`.ops.aggregate_streams` and :func:`.ops.hyper_connection_mixes` of the same streams.
    The streams' gradient is returned whole by this function's backward pass: that of
    :func:`single_pass_mix`, which must follow on the same streams, reaches it through the
    returned stash instead of autograd.

    Args:
        streams: ``[batch, sequence, num_streams * dim]`` BF16 residual streams.
        pre_mix: ``[batch, sequence, num_streams]`` FP32 collapse weights.
        weight: ``[num_streams ** 2 + 2 * num_streams, num_streams * dim]`` FP32 projection.
        bias: ``[num_streams ** 2 + 2 * num_streams]`` FP32.
        alpha_pre: Scalar scale of the ``pre`` logits.
        alpha_post: Scalar scale of the ``post`` logits.
        alpha_res: Scalar scale of the ``comb`` logits.
        num_streams: Number of residual streams.
        norm_eps: Epsilon inside the square root of the stream normalization.
        eps: Epsilon of the ``pre`` weights and of the Sinkhorn normalizations.
        sinkhorn_iterations: Number of column normalizations of ``comb``.

    Returns:
        The collapsed ``[batch, sequence, dim]`` input, FP32 ``pre`` for the next sublayer,
        ``post`` and ``comb`` of this one, and the stash for :func:`single_pass_mix`.
    """
    from megatron.bridge.models.deepseek.deepseek_v41.modeling.fused_mhc_single_pass import (
        ResidualGradStash,
        SinglePassPreFunction,
    )

    stash = ResidualGradStash() if torch.is_grad_enabled() and streams.requires_grad else None
    collapsed, pre, post, comb = SinglePassPreFunction.apply(
        streams,
        pre_mix,
        weight,
        alpha_pre,
        alpha_post,
        alpha_res,
        bias,
        num_streams,
        norm_eps,
        eps,
        eps,
        sinkhorn_iterations,
        stash,
        None,
    )
    return collapsed, pre, post, comb, stash


def single_pass_mix(
    branch: Tensor, streams: Tensor, post: Tensor, comb: Tensor, num_streams: int, stash: Any
) -> Tensor:
    """:func:`.ops.mix_streams` on the fused single-pass kernel.

    Args:
        branch: ``[batch, sequence, dim]`` BF16 sublayer output.
        streams: The streams that :func:`single_pass_collapse` read.
        post: ``post`` of that call.
        comb: ``comb`` of that call.
        num_streams: Number of residual streams.
        stash: The stash of that call.

    Returns:
        ``[batch, sequence, num_streams * dim]`` BF16 streams.
    """
    from megatron.bridge.models.deepseek.deepseek_v41.modeling.fused_mhc_single_pass import (
        SinglePassBDAFunction,
    )

    if stash is not None:
        # The collapse's backward pass, which runs next, adds this gradient in its own pass.
        stash.active = True
    return SinglePassBDAFunction.apply(comb, streams, post, branch, num_streams, stash, None)


def aggregate_streams(streams: Tensor, pre: Tensor, num_streams: int) -> Tensor:
    """:func:`.ops.aggregate_streams` on Megatron Core's fused aggregation."""
    from megatron.core.fusions import fused_mhc_kernels as fused

    n = num_streams
    split = streams.reshape(-1, 1, n, streams.size(-1) // n)
    collapsed = fused.fused_h_aggregate(split, pre.reshape(-1, 1, n))
    return collapsed.reshape(*streams.shape[:-1], -1)


def mix_streams(
    branch: Tensor, streams: Tensor, post: Tensor, comb: Tensor, num_streams: int
) -> Tensor:
    """:func:`.ops.mix_streams` on Megatron Core's fused write-back."""
    from megatron.core.fusions import fused_mhc_kernels as fused

    n = num_streams
    mixed = fused.fused_h_post_bda(
        comb.reshape(-1, 1, n, n),
        streams.reshape(-1, 1, n, streams.size(-1) // n),
        post.reshape(-1, 1, n),
        branch.reshape(-1, 1, branch.size(-1)),
        None,
    )
    # The Triton write-back returns FP32.
    return mixed.to(streams.dtype).reshape(streams.shape)
