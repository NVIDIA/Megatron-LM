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

Ordinary inputs give every row the same stretch of an equally long document, so their layout
follows from the shapes alone and nothing is read back from the device: a forward pass over
them can be captured in a CUDA graph. Aligned packs can also keep a single
row in a graph. Their document boundaries then mask windows, keys and n-grams on device.

This module is torch-only.
"""

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor


class ContextParallelLink:
    """The two collectives of a context-parallel rank.

    PyTorch keeps the memory of a tensor that a collective has touched until the collective's
    stream is known to be done with it; while a CUDA graph is captured, that is the end of the
    capture. A message is therefore copied through a buffer of the link, so that no activation
    is held through a slice of it.

    Args:
        group: ``torch.distributed`` process group whose ranks are ordered along the sequence.
        keep_buffers: Keep one buffer per message shape for as long as the link lives, and use
            one link for all forward passes. A step that is captured in a CUDA graph needs
            this: its messages have fixed shapes, and a buffer that it allocated would be held
            until the end of the capture. A kept buffer is never released, so leave this off
            where the shapes follow the data, as with packed documents; every message then
            gets a buffer of its own.
    """

    def __init__(self, group: Any, keep_buffers: bool = False) -> None:
        self.group = group
        self.size = group.size()
        self.rank = group.rank()
        self.keep_buffers = keep_buffers
        self._buffers: dict[tuple, Tensor] = {}

    def _buffer(self, role: str, like: Tensor, shape: tuple[int, ...] | None = None) -> Tensor:
        """A contiguous tensor for ``role``, typed like ``like``, of its or ``shape``."""
        shape = tuple(like.shape if shape is None else shape)
        if not self.keep_buffers:
            return like.new_empty(shape)
        key = (role, shape, like.dtype, like.device)
        if key not in self._buffers:
            self._buffers[key] = like.new_empty(shape)
        return self._buffers[key]

    def _result(self, buffer: Tensor) -> Tensor:
        """What a caller may keep of a message: a copy when the next message reuses ``buffer``."""
        return buffer.clone() if self.keep_buffers else buffer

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

        source, target = (
            (self.rank - 1, self.rank + 1) if towards_end else (self.rank + 1, self.rank - 1)
        )
        received, operations = None, []
        if payload.numel():
            if 0 <= source < self.size:
                received = self._buffer("received", payload)
                peer = dist.get_global_rank(self.group, source)
                operations.append(dist.P2POp(dist.irecv, received, peer, self.group))
            if 0 <= target < self.size:
                sent = self._buffer("sent", payload).copy_(payload)
                peer = dist.get_global_rank(self.group, target)
                operations.append(dist.P2POp(dist.isend, sent, peer, self.group))
        if operations:
            for request in dist.batch_isend_irecv(operations):
                request.wait()
        return payload.new_zeros(payload.shape) if received is None else self._result(received)

    def sum(self, tensor: Tensor) -> Tensor:
        """Elementwise sum of every rank's ``tensor``."""
        import torch.distributed as dist

        total = self._buffer("sum", tensor).copy_(tensor)
        dist.all_reduce(total, group=self.group)
        return self._result(total)

    def gather(self, tensor: Tensor) -> Tensor:
        """``[size, ...]``: every rank's ``tensor``, in rank order."""
        import torch.distributed as dist

        mine = self._buffer("gathered from", tensor).copy_(tensor)
        everyone = self._buffer("gathered", tensor, (self.size, *tensor.shape))
        dist.all_gather_into_tensor(everyone, mine, group=self.group)
        return self._result(everyone)

    def sum_of_own(self, tensor: Tensor) -> Tensor:
        """The sum over the ranks of the entry of their ``[size, ...]`` tensors for this rank."""
        import torch.distributed as dist

        everyone = self._buffer("summed from", tensor).copy_(tensor)
        mine = self._buffer("summed", tensor, tensor.shape[1:])
        dist.reduce_scatter_tensor(mine, everyone, group=self.group)
        return self._result(mine)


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


class _GatherOverRanks(torch.autograd.Function):
    """Line up the equally many entries of every rank; each gets the gradients of its own."""

    @staticmethod
    def forward(ctx: Any, owned: Tensor, link: Any) -> Tensor:
        """``[rows, owned, dim]`` to ``[rows, size * owned, dim]``, the ranks in order."""
        ctx.link = link
        return link.gather(owned).transpose(0, 1).flatten(1, 2)

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor, None]:
        """Add the ranks' gradients in FP32 and round once."""
        link = ctx.link
        per_rank = grad.float().unflatten(1, (link.size, -1)).transpose(0, 1)
        return link.sum_of_own(per_rank.contiguous()).to(grad.dtype), None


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
        graph_alignment: int | None = None,
    ) -> None:
        self.link = link if link is not None and link.size > 1 else None
        size, rank = (self.link.size, self.link.rank) if self.link is not None else (1, 0)
        length, batch = hidden_states.shape[:2]
        device = hidden_states.device
        thd = packed_seq_params is not None and packed_seq_params.qkv_format == "thd"
        self.packed = thd and graph_alignment is None
        self.document_starts: Tensor | None = None
        self._plain = not self.packed and self.link is None
        self._local_shape = (length, batch)
        self._wire = reach + alignment - 1 if self.link is not None else 0
        if self._wire > length:
            raise ValueError(
                f"A context-parallel rank holds {length} tokens, fewer than the {self._wire} "
                "that the next rank reads from it."
            )
        first, total = rank * length, size * length
        self._groups: dict[int, _CompressedGroups] = {}
        # Tensors derived only from this microbatch's positions. A new forward
        # owns a new layout, including when two microbatches have the same shape.
        self.rotations: dict[tuple, Tensor] = {}
        self.windows: dict[int, Tensor] = {}
        self.packed_indices: tuple | None = None

        if not self.packed:
            # Every row is the same stretch of an equally long document. The methods below
            # then only slice and transpose, and nothing here is read back from the device.
            start = _row_start(first, reach, alignment)
            self._start, self._total, self._halo = start, total, first - start
            self.shape = (batch, self._halo + length)
            columns = torch.arange(self.shape[1], device=device)
            self._starts = torch.full((batch,), start, dtype=torch.long, device=device)
            self._real = (columns >= self._halo).expand(self.shape)
            self.token_positions = (start + columns).expand(self.shape) if start else None
            if thd and graph_alignment is not None:
                self._packed_graph(packed_seq_params, graph_alignment, columns, start, total)
            return

        steps = torch.arange(length, device=device)
        if batch != 1:
            raise ValueError("Packed DeepSeek-V4.1 inputs must hold all documents in one row.")
        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise NotImplementedError(
                "Packed DeepSeek-V4.1 inputs cannot be captured in a CUDA graph: where the "
                "documents sit decides the shapes of the layers. Capture ordinary "
                "[sequence, batch] inputs."
            )
        assert packed_seq_params is not None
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
        self.shape = (starts.numel(), int(columns.max()) + 1)

        # Only the first row of a rank can start inside its document.
        self._start, self._total = start, total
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
            starts.unsqueeze(1) + torch.arange(self.shape[1], device=device) if start else None
        )

    def _packed_graph(
        self, params: Any, alignment: int, columns: Tensor, start: int, total: int
    ) -> None:
        """Keep the physical row intact. Aligned starts reset all compression groups
        and candidate blocks without a data-dependent gather or a host shape read.
        """
        if self.shape[0] != 1 or self._local_shape[0] % alignment:
            raise ValueError("Packed graph replay needs one aligned token row per CP rank.")
        logical = params.cu_seqlens_q.reshape(-1)
        bounds = params.cu_seqlens_q_padded
        bounds = logical if bounds is None else bounds.reshape(-1)
        if bounds.numel() < 2 or logical.shape != bounds.shape:
            raise ValueError("A packed graph needs one logical and physical span per document.")
        lengths = logical.diff()
        valid = (
            (bounds[0] == 0)
            & (logical[0] == 0)
            & (bounds[-1] == total)
            & (bounds % alignment == 0).all()
            & (lengths >= 0).all()
            & (lengths <= bounds.diff()).all()
        )
        torch._assert_async(valid, "Invalid or unaligned DeepSeek-V4.1 packed graph boundaries")
        physical = columns + start
        document = torch.bucketize(physical, bounds[1:], right=True).clamp_max(lengths.numel() - 1)
        self.document_starts = bounds[document].long().unsqueeze(0)
        self.token_positions = physical - self.document_starts
        self._real = self._real & (self.token_positions < lengths[document])
        self._plain = False

    def documents(self, hidden_states: Tensor) -> Tensor:
        """``[sequence, batch, ...]`` to ``[rows, length, ...]``; halos and padding are zero."""
        if self._plain:
            return hidden_states.transpose(0, 1)
        if not self.packed:
            trailing = (0, 0) * (hidden_states.dim() - 2)
            return F.pad(hidden_states.transpose(0, 1), (*trailing, self._halo, 0))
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
        if not self.packed:
            return extended[self._wire - self._halo :].transpose(0, 1)
        rows = hidden_states.new_zeros(*self.shape, *hidden_states.shape[2:])
        rows[self._all_rows, self._all_columns] = extended[self._wire - self._halo :].flatten(0, 1)
        return rows

    def sequence(self, rows: Tensor) -> Tensor:
        """``[rows, length, ...]`` to ``[sequence, batch, ...]``, this rank's tokens only."""
        if self._plain:
            return rows.transpose(0, 1)
        if not self.packed:
            return rows[:, self._halo :].transpose(0, 1)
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
        halo = halo[self._wire - self._halo :]
        if not self.packed:
            return torch.cat([halo, ids]).transpose(0, 1)
        rows = ids.new_zeros(self.shape)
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
        if not self.packed and self._local_shape[0] % ratio == 0:
            # Every rank computed equally many consecutive positions of each row's document.
            return _GatherOverRanks.apply(values[:, self._halo // ratio :], self.link)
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
            build = self._packed_groups if self.packed else self._uniform_groups
            self._groups[ratio] = build(ratio)
        return self._groups[ratio]

    def _packed_groups(self, ratio: int) -> _CompressedGroups:
        """Groups of packed documents, which start and end wherever the data puts them."""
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
        return _CompressedGroups(
            rows=rows,
            slots=slots,
            last=last[slots],
            numbers=numbers,
            shared=offsets[self._row_documents[rows]] + numbers,
            table=table,
            total=total,
        )

    def _uniform_groups(self, ratio: int) -> _CompressedGroups:
        """Groups of ordinary inputs: every row holds the same groups of an equally long document."""
        device = self._starts.device
        batch, length = self.shape
        per_document = self._total // ratio
        # A group whose last token lies in the halo belongs to the previous rank.
        slots = torch.arange(self._halo // ratio, length // ratio, device=device)
        rows = torch.arange(batch, device=device).repeat_interleave(slots.numel())
        slots = slots.repeat(batch)
        numbers = self._start // ratio + slots
        first = torch.arange(batch, device=device) * per_document
        return _CompressedGroups(
            rows=rows,
            slots=slots,
            last=(slots + 1) * ratio - 1,
            numbers=numbers,
            shared=rows * per_document + numbers,
            table=first.unsqueeze(1) + torch.arange(per_document, device=device),
            total=batch * per_document,
        )


def _row_start(position: int, reach: int, alignment: int) -> int:
    """Document position at which the row of a document that began ``position`` tokens ago starts."""
    return max(position - reach, 0) // alignment * alignment
