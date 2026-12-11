# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Where the tokens of a forward pass sit: documents, context-parallel slices and their halos.

Megatron hands a layer sequence-major activations. The DeepSeek-V4.1 arithmetic (:mod:`.ops`)
works on batch-major rows, each a causal stretch of one document. :class:`DocumentLayout`
converts between the two for the shapes a microbatch can take:

* ordinary ``[sequence, batch]`` inputs hold one document per batch entry;
* packed (``thd``) inputs hold the documents back to back in one row;
* with context parallelism a rank holds one contiguous slice of either, the same slice in
  every layer.

A context-parallel rank computes its own tokens only. A token, though, reads the few tokens
before it (its attention window, the tokens pooled into its compressed position, its n-gram)
and every compressed position its document has produced so far. So every layer fetches a
*halo*, the last rows of the previous rank, and a layer that compresses its input shares the
result with all ranks. Gradients return along the same routes.

This module is torch-only.
"""

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor


class ContextParallelLink:
    """The two collectives of a context-parallel rank.

    Args:
        group: ``torch.distributed`` process group whose ranks are ordered along the sequence.
    """

    def __init__(self, group: Any) -> None:
        self.group = group
        self.size = group.size()
        self.rank = group.rank()

    def shift(self, payload: Tensor, towards_end: bool) -> Tensor:
        """Pass ``payload`` one rank along the sequence and return what the other neighbor passed.

        Args:
            payload: A tensor of the same shape and dtype on every rank.
            towards_end: Send to the next rank and receive from the previous one; otherwise the
                reverse.

        Returns:
            The neighbor's payload; zeros on the rank that has no such neighbor.
        """
        import torch.distributed as dist

        # A fresh buffer in index order: the payload may be a view whose memory order differs.
        received = payload.new_zeros(payload.shape)
        source, target = (
            (self.rank - 1, self.rank + 1) if towards_end else (self.rank + 1, self.rank - 1)
        )
        operations = []
        if payload.numel():
            if 0 <= source < self.size:
                peer = dist.get_global_rank(self.group, source)
                operations.append(dist.P2POp(dist.irecv, received, peer, self.group))
            if 0 <= target < self.size:
                peer = dist.get_global_rank(self.group, target)
                operations.append(dist.P2POp(dist.isend, payload.contiguous(), peer, self.group))
        if operations:
            for request in dist.batch_isend_irecv(operations):
                request.wait()
        return received

    def sum(self, tensor: Tensor) -> Tensor:
        """Elementwise sum of every rank's ``tensor``."""
        import torch.distributed as dist

        total = tensor.contiguous().clone()
        dist.all_reduce(total, group=self.group)
        return total


class _WithHalo(torch.autograd.Function):
    """Prepend the last rows of the previous rank; their gradients return to that rank."""

    @staticmethod
    def forward(ctx: Any, local: Tensor, rows: int, link: Any) -> Tensor:
        """``[length, ...]`` to ``[rows + length, ...]``."""
        ctx.rows, ctx.link = rows, link
        halo = link.shift(local[local.size(0) - rows :], towards_end=True)
        return torch.cat([halo, local], dim=0)

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor, None, None]:
        """Hand the halo's gradient to its owner and add what the next rank hands back."""
        rows = ctx.rows
        returned = ctx.link.shift(grad[:rows], towards_end=False)
        local = grad[rows:].clone()
        local[local.size(0) - rows :] += returned
        return local, None, None


class _SumOverRanks(torch.autograd.Function):
    """Sum a tensor over the ranks; every rank's gradient reaches every contributor."""

    @staticmethod
    def forward(ctx: Any, tensor: Tensor, link: Any) -> Tensor:
        """Each entry is nonzero on one rank at most, so the sum is exact in any dtype."""
        ctx.link = link
        return link.sum(tensor)

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor, None]:
        """Add the ranks' gradients in FP32 and round once."""
        return ctx.link.sum(grad.float()).to(grad.dtype), None


@dataclass(frozen=True)
class _CompressedGroups:
    """Index arithmetic of one compression ratio: which groups a rank computes, and where they go."""

    rows: Tensor
    """``[owned]`` row of every group whose last token is this rank's."""

    slots: Tensor
    """``[owned]`` index of the group among the groups of its row."""

    last: Tensor
    """``[owned]`` column of the group's last token."""

    numbers: Tensor
    """``[owned]`` index of the group among the groups of its document."""

    shared: Tensor
    """``[owned]`` index of the group among all groups of the microbatch."""

    table: Tensor
    """``[rows, positions]`` shared index of every group of each row's document; ``total`` past
    the end of a shorter document."""

    total: int
    """Groups in the microbatch, over all documents and ranks."""


class DocumentLayout:
    """Convert Megatron's sequence-major activations to batch-major document rows and back.

    Every row is a stretch of one document. Without context parallelism it is the whole
    document, zero-padded to the longest one. With it, a row is the part of a document on this
    rank; the row of a document that began on an earlier rank also starts with a halo, the
    tokens just before the rank's first one.

    Packed inputs follow Megatron's convention: ``cu_seqlens_q_padded`` (or ``cu_seqlens_q``
    when it is absent) gives where each document sits in the packed row, ``cu_seqlens_q`` how
    many of its tokens are real, and rows past the last document are padding. With context
    parallelism both describe the whole microbatch, of which this rank holds an equal slice.

    Args:
        hidden_states: ``[sequence, batch, ...]`` activations of this rank.
        packed_seq_params: Megatron's packed-sequence description, or None.
        link: Collectives of the context-parallel group; None without context parallelism.
        reach: Tokens before a query that a layer reads directly (window and n-gram lookback).
        alignment: A multiple of every compression ratio in use. A halo starts on a multiple
            of it, so that the groups of a row line up with the groups of its document.

    Attributes:
        shape: ``(rows, length)`` of the batch-major view.
        token_positions: ``[rows, length]`` position of every column in its document, or None
            when every row starts its document.
    """

    def __init__(
        self,
        hidden_states: Tensor,
        packed_seq_params: Any | None,
        *,
        link: Any | None = None,
        reach: int = 0,
        alignment: int = 1,
    ) -> None:
        self.link = link if link is not None and link.size > 1 else None
        size, rank = (self.link.size, self.link.rank) if self.link is not None else (1, 0)
        length, batch = hidden_states.shape[:2]
        device = hidden_states.device
        self.packed = packed_seq_params is not None and packed_seq_params.qkv_format == "thd"
        self._plain = not self.packed and self.link is None
        self._local_shape = (length, batch)
        self._wire = reach + alignment - 1 if self.link is not None else 0
        if self._wire > length:
            raise ValueError(
                f"A context-parallel rank holds {length} tokens, fewer than the {self._wire} "
                "that the next rank reads from it."
            )
        first, total = rank * length, size * length
        steps = torch.arange(length, device=device)

        if self.packed:
            if batch != 1:
                raise ValueError("Packed DeepSeek-V4.1 inputs must hold all documents in one row.")
            real_ends = packed_seq_params.cu_seqlens_q
            bounds = packed_seq_params.cu_seqlens_q_padded
            bounds = real_ends if bounds is None else bounds
            bounds = bounds.reshape(-1).to(device=device, dtype=torch.long)
            real_lengths = real_ends.reshape(-1).to(device=device, dtype=torch.long).diff()
            if bounds.numel() < 2 or int(bounds[0]) != 0 or int(bounds[-1]) > total:
                raise ValueError(
                    f"The packed documents must start at 0 and fit in {total} positions, got "
                    f"boundaries {bounds.tolist()}."
                )
            lengths = bounds.diff()
            if int(lengths.min()) <= 0:
                raise ValueError("Every packed document must hold at least one position.")
            if real_lengths.shape != lengths.shape or bool((real_lengths > lengths).any()):
                raise ValueError("A packed document cannot hold more real tokens than positions.")
            if int(bounds[-1]) < total:
                # Rows past the last document are padding; they form one more document.
                bounds = torch.cat([bounds, bounds.new_tensor([total])])
                real_lengths = torch.cat([real_lengths, real_lengths.new_zeros(1)])
                lengths = bounds.diff()
            tokens = first + steps
            document = torch.bucketize(tokens, bounds[1:], right=True)
            position = tokens - bounds[document]
            start = _row_start(int(position[0]), reach, alignment)
            halo = int(position[0]) - start
            rows = document - document[0]
            columns = position - (rows == 0) * start
            starts = torch.zeros(int(rows[-1]) + 1, dtype=torch.long, device=device)
            starts[0] = start
            real = position < real_lengths[document]
            halo_rows = torch.zeros(halo, dtype=torch.long, device=device)
            halo_columns = torch.arange(halo, device=device)
            self._row_documents = int(document[0]) + torch.arange(starts.numel(), device=device)
            self._document_lengths = lengths
        else:
            start = _row_start(first, reach, alignment)
            halo = first - start
            # Sequence-major order: all batch entries of a token, then the next token.
            rows = torch.arange(batch, device=device).repeat(length)
            columns = (halo + steps).repeat_interleave(batch)
            starts = torch.full((batch,), start, dtype=torch.long, device=device)
            real = torch.ones(length * batch, dtype=torch.bool, device=device)
            halo_rows = torch.arange(batch, device=device).repeat(halo)
            halo_columns = torch.arange(halo, device=device).repeat_interleave(batch)
            self._row_documents = torch.arange(batch, device=device)
            self._document_lengths = torch.full((batch,), total, dtype=torch.long, device=device)

        self.shape = (starts.numel(), int(columns.max()) + 1)
        self._rows, self._columns, self._halo = rows, columns, halo
        self._all_rows = torch.cat([halo_rows, rows])
        self._all_columns = torch.cat([halo_columns, columns])
        self._starts = starts
        self._local = torch.zeros(self.shape, dtype=torch.bool, device=device)
        self._local[rows, columns] = True
        self._real = torch.zeros(self.shape, dtype=torch.bool, device=device)
        self._real[rows, columns] = real
        # None when every row starts its document, so that a column is its own position.
        self.token_positions = (
            starts.unsqueeze(1) + torch.arange(self.shape[1], device=device)
            if bool(starts.any())
            else None
        )
        self._groups: dict[int, _CompressedGroups] = {}

    def documents(self, hidden_states: Tensor) -> Tensor:
        """``[sequence, batch, ...]`` to ``[rows, length, ...]``; halos and padding are zero."""
        if self._plain:
            return hidden_states.transpose(0, 1)
        rows = hidden_states.new_zeros(*self.shape, *hidden_states.shape[2:])
        rows[self._rows, self._columns] = hidden_states.flatten(0, 1)
        return rows

    def with_halo(self, hidden_states: Tensor) -> Tensor:
        """:meth:`documents` with the halos filled from the previous rank.

        Every rank of the group must call this at the same point of its forward pass. The
        halo's gradient returns to the rank that owns the tokens.
        """
        if not self._wire:
            return self.documents(hidden_states)
        extended = _WithHalo.apply(hidden_states, self._wire, self.link)
        rows = hidden_states.new_zeros(*self.shape, *hidden_states.shape[2:])
        rows[self._all_rows, self._all_columns] = extended[self._wire - self._halo :].flatten(0, 1)
        return rows

    def sequence(self, rows: Tensor) -> Tensor:
        """``[rows, length, ...]`` to ``[sequence, batch, ...]``, this rank's tokens only."""
        if self._plain:
            return rows.transpose(0, 1)
        return rows[self._rows, self._columns].unflatten(0, self._local_shape)

    def document_ids(self, input_ids: Tensor) -> Tensor:
        """``[batch, sequence]`` token IDs to ``[rows, length]``, halos included.

        Every rank of the group must call this at the same point of its forward pass.
        """
        if self._plain:
            return input_ids
        ids = input_ids.transpose(0, 1)
        if not self._wire:
            return self.documents(ids)
        halo = self.link.shift(ids[ids.size(0) - self._wire :], towards_end=True)
        rows = ids.new_zeros(self.shape)
        halo = halo[self._wire - self._halo :]
        rows[self._all_rows, self._all_columns] = torch.cat([halo, ids]).flatten(0, 1)
        return rows

    def valid_tokens(self) -> Tensor | None:
        """``[rows, length]`` bool of this rank's real tokens; None when every entry is one."""
        return None if self._plain else self._real

    def publish(self, values: Tensor, ratio: int) -> Tensor:
        """Share the compressed positions that this rank computed with the whole group.

        Args:
            values: ``[rows, length // ratio, dim]``, one entry per group of ``ratio`` columns.
            ratio: Tokens per compressed position.

        Returns:
            ``[rows, positions, dim]``: for each row, every compressed position of its document,
            whichever rank computed it; zero past the end of a shorter document. Without
            context parallelism this is ``values`` itself.
        """
        if self.link is None:
            return values
        groups = self._compressed_groups(ratio)
        return self._spread(values[groups.rows, groups.slots], groups)

    def tokens_from_positions(self, published: Tensor, ratio: int) -> Tensor:
        """Lay this rank's compressed positions out per token, each at its group's last token.

        Args:
            published: ``[rows, positions, dim]`` from :meth:`publish`.
            ratio: Tokens per compressed position.

        Returns:
            ``[rows, length, dim]``, zero at tokens that do not end a group.
        """
        groups = self._compressed_groups(ratio)
        tokens = published.new_zeros(*self.shape, published.size(-1))
        tokens[groups.rows, groups.last] = published[groups.rows, groups.numbers]
        return tokens

    def positions_from_tokens(self, tokens: Tensor, ratio: int) -> Tensor:
        """Inverse of :meth:`tokens_from_positions`, sharing the positions with the group again.

        Every rank of the group must call this at the same point of its forward pass.
        """
        groups = self._compressed_groups(ratio)
        return self._spread(tokens[groups.rows, groups.last], groups)

    def _spread(self, owned: Tensor, groups: _CompressedGroups) -> Tensor:
        """``[owned, dim]`` values of this rank's groups to ``[rows, positions, dim]``."""
        shared = owned.new_zeros(groups.total + 1, owned.size(-1))
        shared[groups.shared] = owned
        if self.link is not None:
            shared = _SumOverRanks.apply(shared, self.link)
        return shared[groups.table]

    def _compressed_groups(self, ratio: int) -> _CompressedGroups:
        if ratio not in self._groups:
            device = self._starts.device
            # A row starts on a multiple of the ratio, so its groups are its document's.
            last = (torch.arange(self.shape[1] // ratio, device=device) + 1) * ratio - 1
            rows, slots = self._local[:, last].nonzero(as_tuple=True)
            numbers = self._starts[rows] // ratio + slots
            counts = self._document_lengths // ratio
            offsets = counts.cumsum(0) - counts
            total = int(counts.sum())
            row_counts = counts[self._row_documents]
            position = torch.arange(int(row_counts.max()), device=device)
            table = torch.where(
                position < row_counts.unsqueeze(1),
                offsets[self._row_documents].unsqueeze(1) + position,
                total,
            )
            self._groups[ratio] = _CompressedGroups(
                rows=rows,
                slots=slots,
                last=last[slots],
                numbers=numbers,
                shared=offsets[self._row_documents[rows]] + numbers,
                table=table,
                total=total,
            )
        return self._groups[ratio]


def _row_start(position: int, reach: int, alignment: int) -> int:
    """Document position at which the row of a document that began ``position`` tokens ago starts."""
    return max(position - reach, 0) // alignment * alignment
