# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Explicit state that DeepSeek-V4.1 layers hand down the stack, and its pipeline packing.

A layer reads what earlier layers left behind: the hyper-connection collapse weights of the
previous sublayer, the compressed keys/values and index keys of the last CSA2 KV source, the
selection of the last index source, the candidate blocks, and the token IDs that Engram hashes.
The stack threads these through its layers as a tuple of tensors. A tuple, unlike state kept on
modules, can be saved and replayed by activation recomputation and can cross a pipeline stage.

Megatron sends exactly one activation tensor between pipeline stages, so at a stage boundary
the state is packed into extra channels of the residual streams. Activations travel unchanged.
Integers, and the FP32 collapse weights and their gradients, travel one byte per channel:
every byte value is exact in BF16, survives the zero-padded additions of autograd, and so
arrives bit for bit. A compressed position travels in the row of its group's last token, so
with context parallelism every rank sends the positions it computed and the receiving stage
shares them among its ranks again.

The fields that hold one entry per document row follow :class:`~.layout.DocumentLayout`: a
row is a whole document, or with context parallelism the stretch of it on this rank.

This module is torch-only.
"""

from typing import Any, NamedTuple

import torch
from torch import Tensor

from megatron.bridge.models.deepseek.deepseek_v41.modeling import ops
from megatron.bridge.models.deepseek.deepseek_v41.modeling.layout import DocumentLayout
from megatron.bridge.models.deepseek.deepseek_v41.modeling.sparse_attention import CSA2State

_HEADER = ("ratio", "has_kv", "has_keys", "has_topk", "has_candidates", "positions", "slots")
_HEADER_BYTES = 4
_INDEX_BYTES = 3
"""Selected rows, candidate blocks and token IDs stay below 2**24 - 1."""


class V41State(NamedTuple):
    """What the layers of one forward pass hand to the layers after them.

    Every field is a tensor, so the tuple passes through ``checkpoint`` unchanged. A field
    nobody has written yet is empty, and ``meta`` says which ones are present. ``meta`` follows
    from the model's layers alone, not from the data, and lives in host memory: the layers
    branch on it without reading the device, also inside a CUDA graph capture.
    """

    pre_mix: Tensor
    """``[sequence, batch, streams]`` FP32 collapse weights left by the previous sublayer."""

    compressed_kv: Tensor
    """``[rows, positions, head_dim]`` rotated compressed keys/values of each row's document."""

    index_keys: Tensor
    """``[rows, positions, index_head_dim]`` rotated index keys of each row's document."""

    topk_indices: Tensor
    """``[rows, length, slots]`` int64 selection of the last index source."""

    candidates: Tensor
    """``[rows, length, positions]`` bool candidate mask of the candidate source."""

    token_ids: Tensor
    """``[rows, length]`` int64 token IDs, or ``[rows, 0]`` when no layer needs them."""

    meta: Tensor
    """int64 ``[ratio, has_kv, has_keys, has_topk, has_candidates]``, on the CPU."""

    indexer_loss: Tensor
    """FP32 scalar: the indexer supervision losses of this stage's layers so far."""


def initial_state(
    streams: Tensor,
    layout: DocumentLayout,
    num_streams: int,
    head_dim: int,
    index_head_dim: int,
    input_ids: Tensor | None,
) -> V41State:
    """State before the first layer: the first stream is the collapse, nothing is published.

    Args:
        streams: ``[sequence, batch, streams * hidden]`` residual streams.
        layout: Document layout of the forward pass.
        num_streams: Residual streams.
        head_dim: Width of a compressed key/value.
        index_head_dim: Width of an index key.
        input_ids: ``[batch, sequence]`` token IDs, when a layer hashes them.
    """
    documents, length = layout.shape
    device = streams.device
    if input_ids is None:
        token_ids = torch.empty(documents, 0, dtype=torch.long, device=device)
    else:
        token_ids = layout.document_ids(input_ids)
    return V41State(
        pre_mix=ops.initial_pre_mix(streams, num_streams),
        compressed_kv=streams.new_empty(documents, 0, head_dim),
        index_keys=streams.new_empty(documents, 0, index_head_dim),
        topk_indices=torch.empty(documents, length, 0, dtype=torch.long, device=device),
        candidates=torch.empty(documents, length, 0, dtype=torch.bool, device=device),
        token_ids=token_ids,
        meta=torch.zeros(5, dtype=torch.long),
        indexer_loss=torch.zeros((), dtype=torch.float32, device=device),
    )


def csa2_state(state: V41State, layout: DocumentLayout | None = None) -> CSA2State:
    """The mutable view of the CSA2 fields that an attention layer reads and updates.

    Args:
        state: State handed to the layer.
        layout: Document layout of the forward pass; it tells the real tokens from padding.
    """
    ratio, has_kv, has_keys, has_topk, has_candidates = state.meta.tolist()
    return CSA2State(
        compressed_kv=state.compressed_kv if has_kv else None,
        index_keys=state.index_keys if has_keys else None,
        topk_indices=state.topk_indices if has_topk else None,
        candidates=state.candidates if has_candidates else None,
        compress_ratio=ratio,
        valid_tokens=layout.valid_tokens() if layout is not None else None,
        layout=layout,
    )


def with_csa2(state: V41State, csa2: CSA2State) -> V41State:
    """``state`` with the CSA2 fields an attention layer left behind."""
    present = [
        csa2.compressed_kv is not None,
        csa2.index_keys is not None,
        csa2.topk_indices is not None,
        csa2.candidates is not None,
    ]
    return state._replace(
        compressed_kv=state.compressed_kv if csa2.compressed_kv is None else csa2.compressed_kv,
        index_keys=state.index_keys if csa2.index_keys is None else csa2.index_keys,
        topk_indices=state.topk_indices if csa2.topk_indices is None else csa2.topk_indices,
        candidates=state.candidates if csa2.candidates is None else csa2.candidates,
        meta=torch.tensor([csa2.compress_ratio, *present], dtype=torch.long),
        indexer_loss=(
            state.indexer_loss
            if csa2.indexer_loss is None
            else state.indexer_loss + csa2.indexer_loss
        ),
    )


def encode_integers(values: Tensor, num_bytes: int, dtype: torch.dtype) -> Tensor:
    """``[...]`` integers of at least -1 to ``[..., num_bytes]`` floats holding one byte each."""
    shifted = values.long() + 1
    return torch.stack([(shifted >> (8 * byte)) & 0xFF for byte in range(num_bytes)], dim=-1).to(
        dtype
    )


def decode_integers(encoded: Tensor) -> Tensor:
    """Inverse of :func:`encode_integers`: ``[..., num_bytes]`` to ``[...]`` int64."""
    digits = encoded.round().long()
    value = torch.zeros_like(digits[..., 0])
    for byte in range(digits.size(-1)):
        value |= digits[..., byte] << (8 * byte)
    return value - 1


def _float_bytes(values: Tensor, dtype: torch.dtype) -> Tensor:
    """FP32 ``[..., n]`` to ``[..., 4 * n]`` floats holding the bytes of every value."""
    bits = values.float().contiguous().view(torch.int32).long() & 0xFFFFFFFF
    return (
        torch.stack([(bits >> (8 * byte)) & 0xFF for byte in range(4)], dim=-1)
        .flatten(-2)
        .to(dtype)
    )


def _bytes_float(encoded: Tensor) -> Tensor:
    """Inverse of :func:`_float_bytes`: ``[..., 4 * n]`` to FP32 ``[..., n]``."""
    digits = encoded.round().long().unflatten(-1, (-1, 4))
    bits = torch.zeros_like(digits[..., 0])
    for byte in range(4):
        bits |= digits[..., byte] << (8 * byte)
    # Reinterpret the low 32 bits; values of 2**31 and above are negative as int32.
    return (bits - ((bits >> 31) << 32)).to(torch.int32).view(torch.float32)


class _SendExact(torch.autograd.Function):
    """FP32 values to byte channels; their gradients come back the same way."""

    @staticmethod
    def forward(ctx: Any, values: Tensor, like: Tensor) -> Tensor:
        """Encode ``values`` in the dtype of ``like``."""
        return _float_bytes(values, like.dtype)

    @staticmethod
    def backward(ctx: Any, grad_encoded: Tensor) -> tuple[Tensor, None]:
        """Decode the gradient that the receiving stage encoded."""
        return _bytes_float(grad_encoded), None


class _ReceiveExact(torch.autograd.Function):
    """Byte channels to FP32 values; their gradients go back the same way."""

    @staticmethod
    def forward(ctx: Any, encoded: Tensor) -> Tensor:
        """Decode the FP32 values of the sending stage."""
        ctx.dtype = encoded.dtype
        return _bytes_float(encoded)

    @staticmethod
    def backward(ctx: Any, grad_values: Tensor) -> Tensor:
        """Encode the FP32 gradient for the sending stage."""
        return _float_bytes(grad_values, ctx.dtype)


def _block_indices(candidates: Tensor, block_size: int, capacity: int) -> Tensor:
    """Candidate mask ``[documents, length, positions]`` to kept block IDs, -1 padded."""
    blocks = candidates[..., ::block_size]
    num_blocks = blocks.size(-1)
    ids = torch.arange(num_blocks, device=candidates.device).expand_as(blocks)
    ordered = torch.where(blocks, ids, num_blocks).sort(dim=-1).values[..., :capacity]
    return torch.where(ordered < num_blocks, ordered, -1)


def _block_mask(indices: Tensor, block_size: int, positions: int) -> Tensor:
    """Inverse of :func:`_block_indices`."""
    num_blocks = -(-positions // block_size)
    mask = torch.zeros(*indices.shape[:-1], num_blocks + 1, dtype=torch.bool, device=indices.device)
    mask.scatter_(-1, torch.where(indices < 0, num_blocks, indices), True)
    return mask[..., :num_blocks].repeat_interleave(block_size, dim=-1)[..., :positions]


def pack_boundary(
    streams: Tensor,
    state: V41State,
    layout: DocumentLayout,
    *,
    candidate_block_size: int,
    candidate_capacity: int,
) -> Tensor:
    """Pack the streams and the state into the one tensor a pipeline stage sends on.

    Args:
        streams: ``[sequence, batch, streams * hidden]`` residual streams.
        state: State after the last layer of the stage.
        layout: Document layout of the forward pass.
        candidate_block_size: Positions per candidate block.
        candidate_capacity: Most candidate blocks a query keeps.

    Returns:
        ``[sequence, batch, width]`` in the dtype of ``streams``.
    """
    dtype = streams.dtype
    positions, slots = state.compressed_kv.size(1), state.topk_indices.size(-1)
    ratio = int(state.meta[0])

    def per_token(tensor: Tensor) -> Tensor:
        return layout.sequence(tensor)

    def per_position(tensor: Tensor) -> Tensor:
        if not tensor.size(1):
            return tensor.new_zeros(*streams.shape[:2], tensor.size(-1))
        # Each position rides with the last token of its group, which this rank owns.
        return layout.sequence(layout.tokens_from_positions(tensor, ratio))

    header = torch.cat([state.meta, state.meta.new_tensor([positions, slots])])
    header = encode_integers(header, _HEADER_BYTES, dtype).flatten().to(streams.device)
    parts = [
        streams,
        header.expand(*streams.shape[:2], -1),
        _SendExact.apply(state.pre_mix, streams),
        per_position(state.compressed_kv),
        per_position(state.index_keys.to(dtype)),
        per_token(encode_integers(state.topk_indices, _INDEX_BYTES, dtype).flatten(-2)),
    ]
    if bool(state.meta[4]):
        kept = _block_indices(state.candidates, candidate_block_size, candidate_capacity)
        parts.append(per_token(encode_integers(kept, _INDEX_BYTES, dtype).flatten(-2)))
    if state.token_ids.size(1):
        parts.append(per_token(encode_integers(state.token_ids, _INDEX_BYTES, dtype)))
    return torch.cat(parts, dim=-1)


def unpack_boundary(
    packed: Tensor,
    layout: DocumentLayout,
    *,
    stream_width: int,
    num_streams: int,
    head_dim: int,
    index_head_dim: int,
    candidate_block_size: int,
    candidate_capacity: int,
) -> tuple[Tensor, V41State]:
    """Inverse of :func:`pack_boundary` on the receiving stage.

    Args:
        packed: ``[sequence, batch, width]`` tensor received from the previous stage.
        layout: Document layout of the forward pass.
        stream_width: ``streams * hidden``.
        num_streams: Residual streams.
        head_dim: Width of a compressed key/value.
        index_head_dim: Width of an index key.
        candidate_block_size: Positions per candidate block.
        candidate_capacity: Most candidate blocks a query keeps.

    Returns:
        The residual streams and the state before the first layer of this stage.
    """
    cursor = 0

    def take(width: int) -> Tensor:
        nonlocal cursor
        chunk = packed[..., cursor : cursor + width]
        cursor += width
        return chunk

    def per_position(width: int, present: int) -> Tensor:
        tokens = layout.documents(take(width))
        # Whether a field is present is the same on every context-parallel rank, so all of
        # them share it again, including a rank whose documents have no position yet.
        return layout.positions_from_tokens(tokens, ratio) if present else tokens[:, :0]

    streams = take(stream_width)
    header = decode_integers(
        take(len(_HEADER) * _HEADER_BYTES)[0, 0].unflatten(-1, (-1, _HEADER_BYTES))
    )
    *meta, positions, slots = header.tolist()
    ratio = meta[0]
    pre_mix = _ReceiveExact.apply(take(4 * num_streams))
    compressed_kv = per_position(head_dim, meta[1])
    index_keys = per_position(index_head_dim, meta[2])
    topk = decode_integers(
        layout.documents(take(slots * _INDEX_BYTES)).unflatten(-1, (slots, _INDEX_BYTES))
    )
    documents, length = layout.shape
    if meta[4]:
        capacity = min(candidate_capacity, -(-positions // candidate_block_size))
        kept = decode_integers(
            layout.documents(take(capacity * _INDEX_BYTES)).unflatten(-1, (capacity, _INDEX_BYTES))
        )
        candidates = _block_mask(kept, candidate_block_size, positions)
    else:
        candidates = torch.empty(documents, length, 0, dtype=torch.bool, device=packed.device)
    if cursor < packed.size(-1):
        token_ids = layout.document_ids(decode_integers(take(_INDEX_BYTES)).transpose(0, 1))
    else:
        token_ids = torch.empty(documents, 0, dtype=torch.long, device=packed.device)
    if cursor != packed.size(-1):
        raise ValueError(
            f"A DeepSeek-V4.1 stage received {packed.size(-1)} channels but its state "
            f"describes {cursor}."
        )
    state = V41State(
        pre_mix=pre_mix,
        compressed_kv=compressed_kv,
        index_keys=index_keys,
        topk_indices=topk,
        candidates=candidates,
        token_ids=token_ids,
        meta=torch.tensor(meta, dtype=torch.long),
        # Each stage hands its own indexer loss to the backward pass before it sends on.
        indexer_loss=torch.zeros((), dtype=torch.float32, device=packed.device),
    )
    return streams, state
