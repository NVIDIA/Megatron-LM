# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# The gated fusion follows DeepSeek's reference implementation of DeepSeek-V4.1:
# https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py
# Source license: MIT (Copyright (c) 2023 DeepSeek); see LICENSE.deepseek in this directory.
#
# The owner/request/return all-to-all lookup is adapted from the frozen EP n-gram table of
# megatron/bridge/models/qwen/qwen4_exp/modeling/ep_ngram_embedding.py, which in turn adapts
# Megatron-LM PR #7553 (https://github.com/NVIDIA/Megatron-LM/pull/7553, commit
# 1ce7e86a073c18bcb6ea2ca5542c91e270d06a12). The balanced row ranges match
# ``get_contiguous_row_range`` of Megatron-LM PR #9508 (https://github.com/NVIDIA/Megatron-LM/pull/9508).

"""DeepSeek-V4.1 Engram: a gated n-gram hash-table lookup written into the residual streams.

Every (n-gram order, hash head) pair of an Engram layer owns one prime-sized table, as in
Megatron Core's shared Engram, so the tables are named ``embedding.tables.<i>.weight``. Over
several expert-parallel ranks each table is split into balanced contiguous row ranges. A rank
fetches the rows it needs from their owners; when the tables train, the backward pass sends the
row gradients back the same way, so an owner accumulates the gradients of every rank that read
its rows.

How many rows a rank needs from each owner depends on the tokens. A CUDA graph can only replay
messages of fixed sizes, so a model that runs in one exchanges the rows another way (see
:meth:`V41EngramEmbedding._lookup_in_fixed_messages`).
"""

import math
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn

from megatron.bridge.models.deepseek.deepseek_v41.modeling import ops
from megatron.bridge.models.deepseek.deepseek_v41.modeling.projection import linear, project

if TYPE_CHECKING:
    from megatron.core.dist_checkpointing.mapping import ShardedStateDict

_TABLE_SHIFT = 40
"""Bit position of the table number in a packed (table, local row) request."""

_NO_ROW = torch.iinfo(torch.int64).max
"""Stands for "no row" among sorted rows: it sorts after every row of a table."""

_MESSAGE_SLACK = 1.5
_MESSAGE_MARGIN = 32
"""A fixed-size message to one owner holds this factor times an even share of a rank's
requests for a table, plus the margin. The rows of n-gram hashes spread evenly over the owners:
4,096 requests over 8 owners put 512 on each, give or take 21."""

_TOO_MANY_ROWS = (
    "An Engram lookup in fixed-size messages asked one expert-parallel rank for more distinct "
    "rows of a table than a message holds, or for a row outside its table."
)


def table_row_range(global_rows: int, rank: int, world_size: int) -> tuple[int, int]:
    """Balanced contiguous rows ``[start, end)`` of a table that ``rank`` owns.

    The first ``global_rows % world_size`` ranks hold one row more than the others.
    """
    base, remainder = divmod(global_rows, world_size)
    start = rank * base + min(rank, remainder)
    return start, start + base + int(rank < remainder)


class V41EngramTable(nn.Module):
    """This rank's rows of one hash table.

    Args:
        global_num_embeddings: Rows of the whole table.
        embedding_dim: Width of a row.
        ep_group: Expert-parallel group that shards the rows; None keeps the whole table.
        device: Device of the rows.
    """

    def __init__(
        self,
        global_num_embeddings: int,
        embedding_dim: int,
        ep_group: Any,
        device: torch.device | None,
    ) -> None:
        super().__init__()
        self.global_num_embeddings = global_num_embeddings
        self.ep_group = ep_group
        self.ep_rank = dist.get_rank(ep_group) if ep_group is not None else 0
        self.ep_size = dist.get_world_size(ep_group) if ep_group is not None else 1
        self.row_start, self.row_end = table_row_range(
            global_num_embeddings, self.ep_rank, self.ep_size
        )
        self.weight = nn.Parameter(
            torch.empty(self.row_end - self.row_start, embedding_dim, device=device)
        )

    def forward(self) -> Tensor:
        """Return this rank's rows.

        Lookups call the table instead of reading ``weight``, so that the module's forward
        pre-hooks run: Megatron's data-parallel wrapper finishes a pending parameter all-gather
        of the rows there.
        """
        return self.weight

    @torch.no_grad()
    def whole_table(self, keep: bool = True) -> Tensor | None:
        """All rows of the table, collected from the expert-parallel group.

        Every member of the group must call this, in the same order as its other collectives.

        Args:
            keep: Whether this rank wants the result; a rank that only serves its rows passes
                False and gets None.
        """
        if self.ep_size == 1:
            return self.weight.detach() if keep else None
        # Shards differ by at most one row; pad them to a common size for the collective.
        rows = -(-self.global_num_embeddings // self.ep_size)
        padded = self.weight.new_zeros(rows, self.weight.size(1))
        padded[: self.weight.size(0)] = self.weight
        gathered = self.weight.new_empty(self.ep_size * rows, self.weight.size(1))
        dist.all_gather_into_tensor(gathered, padded, group=self.ep_group)
        if not keep:
            return None
        shards = []
        for rank in range(self.ep_size):
            start, end = table_row_range(self.global_num_embeddings, rank, self.ep_size)
            shards.append(gathered[rank * rows : rank * rows + end - start])
        return torch.cat(shards)


class _RowExchange(torch.autograd.Function):
    """Return served table rows to their requesters; send row gradients back to the owners."""

    @staticmethod
    def forward(
        ctx: Any,
        served: Tensor,
        embedding: "V41EngramEmbedding",
        send_splits: list[int],
        receive_splits: list[int],
    ) -> Tensor:
        """Exchange ``served`` (rows this rank owns) for the rows this rank asked for."""
        ctx.embedding, ctx.send_splits, ctx.receive_splits = embedding, send_splits, receive_splits
        returned = served.new_empty(sum(send_splits), served.size(-1))
        embedding._all_to_all(returned, served.contiguous(), send_splits, receive_splits)
        return returned

    @staticmethod
    def backward(ctx: Any, grad_returned: Tensor) -> tuple[Tensor, None, None, None]:
        """The reverse exchange: gradients of the rows this rank served, from their users."""
        grad_served = grad_returned.new_empty(sum(ctx.receive_splits), grad_returned.size(-1))
        ctx.embedding._all_to_all(
            grad_served, grad_returned.contiguous(), ctx.receive_splits, ctx.send_splits
        )
        return grad_served, None, None, None


class _FixedSizeExchange(torch.autograd.Function):
    """Send every rank an equally sized block and return theirs; gradients travel back likewise."""

    @staticmethod
    def forward(ctx: Any, blocks: Tensor, embedding: "V41EngramEmbedding") -> Tensor:
        """Send block ``i`` of ``[ranks * block, ...]`` to rank ``i``; return those received."""
        ctx.embedding = embedding
        return embedding._exchange_blocks("rows", blocks)

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor, None]:
        """The reverse exchange."""
        return ctx.embedding._exchange_blocks("row gradients", grad), None


class _PickRows(torch.autograd.Function):
    """Read each request's row out of the returned blocks; requests for one row share its slot."""

    @staticmethod
    def forward(ctx: Any, returned: Tensor, slots: Tensor) -> Tensor:
        """``[slots, dim]`` and ``[...]`` slot numbers to ``[..., dim]``."""
        ctx.slots, ctx.count = slots, returned.size(0)
        return returned[slots]

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor, None]:
        """Add up the gradients of a slot's requests in FP32 and round once."""
        total = grad.new_zeros(ctx.count, grad.size(-1), dtype=torch.float32)
        total.index_add_(0, ctx.slots.reshape(-1), grad.reshape(-1, grad.size(-1)).float())
        return total.to(grad.dtype), None


class V41EngramEmbedding(nn.Module):
    """The hash tables of one Engram layer, row-sharded over an expert-parallel group.

    Args:
        table_sizes: Global row count of every table.
        embedding_dim: Width of a table row.
        ep_group: Expert-parallel group that shards the rows; None keeps whole tables.
        expt_dp_group: Expert data-parallel group whose members replicate this rank's rows.
        frozen: Whether the tables are excluded from training.
        init_method: Initializer of a row shard; None leaves the rows uninitialized.
        device: Device of the row shards.
        fixed_size_exchange: Fetch rows in messages whose sizes do not depend on the rows, as
            a CUDA graph needs (see :meth:`_lookup_in_fixed_messages`).
        fuse_gradient_accumulation: Add the row gradients straight into the gradient buffers
            of Megatron's data-parallel wrapper (``gradient_accumulation_fusion``) instead of
            building a gradient the size of each shard for the wrapper to add.
    """

    def __init__(
        self,
        table_sizes: Sequence[int],
        embedding_dim: int,
        *,
        ep_group: Any = None,
        expt_dp_group: Any = None,
        frozen: bool = False,
        init_method: Callable[[Tensor], Any] | None = None,
        device: torch.device | None = None,
        fixed_size_exchange: bool = False,
        fuse_gradient_accumulation: bool = False,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.fixed_size_exchange = fixed_size_exchange
        self.fuse_gradient_accumulation = fuse_gradient_accumulation
        self._exchange_buffers: dict[tuple, Tensor] = {}
        self.ep_group, self.expt_dp_group = ep_group, expt_dp_group
        self.ep_rank = dist.get_rank(ep_group) if ep_group is not None else 0
        self.ep_size = dist.get_world_size(ep_group) if ep_group is not None else 1
        if max(table_sizes) >= 1 << _TABLE_SHIFT:
            raise ValueError("An Engram table holds at most 2**40 rows.")
        if fixed_size_exchange and min(table_sizes) < self.ep_size:
            raise ValueError(
                "The fixed-size Engram exchange needs every rank to own a row of every table."
            )
        self.tables = nn.ModuleList(
            V41EngramTable(size, embedding_dim, ep_group, device) for size in table_sizes
        )
        # The released checkpoint stores a layer's tables back to back in one tensor.
        offset = 0
        for table in self.tables:
            table.fused_row_offset = offset
            offset += table.global_num_embeddings
        self.register_buffer(
            "_table_sizes", torch.tensor(list(table_sizes), dtype=torch.int64), persistent=False
        )
        # ``[tables, ep_size + 1]`` first global row of every owner's shard, then the table size.
        ranges = [
            [table_row_range(size, rank, self.ep_size)[0] for rank in range(self.ep_size)] + [size]
            for size in table_sizes
        ]
        self.register_buffer(
            "_range_starts", torch.tensor(ranges, dtype=torch.int64), persistent=False
        )
        for index, table in enumerate(self.tables):
            if init_method is not None:
                self._initialize(table, index, init_method)
            if frozen:
                table.weight.requires_grad_(False)
            if self.ep_size > 1:
                # Only expert data-parallel peers hold the same rows.
                table.weight.allreduce = False
            table.weight.is_embedding_or_output_parameter = True

    def _initialize(
        self, table: V41EngramTable, index: int, init_method: Callable[[Tensor], Any]
    ) -> None:
        """Initialize a shard without advancing the caller's random stream.

        Expert-parallel ranks own different numbers of rows, so drawing from the default
        generator would leave it in a different state on every rank.
        """
        seed = (torch.initial_seed() + 100003 * table.global_num_embeddings + self.ep_rank) % (
            2**63
        )
        devices = [table.weight.device] if table.weight.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            torch.default_generator.manual_seed(seed)
            if devices:
                with torch.cuda.device(table.weight.device):
                    torch.cuda.manual_seed(seed)
            init_method(table.weight)

    def forward(self, rows: Tensor) -> Tensor:
        """Look up one row of every table.

        Args:
            rows: ``[..., tables]`` int64 global row of each table.

        Returns:
            ``[..., tables, embedding_dim]``.
        """
        if rows.size(-1) != len(self.tables):
            raise ValueError(
                f"Expected one row for each of {len(self.tables)} tables, got {rows.size(-1)}."
            )
        if self.ep_size == 1:
            return torch.stack(
                [self._read(table, rows[..., i]) for i, table in enumerate(self.tables)], dim=-2
            )
        if self.fixed_size_exchange:
            return self._lookup_in_fixed_messages(rows)
        return self._lookup_from_owners(rows)

    def _read(self, table: V41EngramTable, rows: Tensor) -> Tensor:
        """``[..., embedding_dim]`` rows of this rank's shard of ``table``.

        Under Megatron's data-parallel wrapper with ``gradient_accumulation_fusion`` the
        backward pass adds the row gradients into the wrapper's gradient buffer itself, as
        Megatron Core's embeddings do.
        """
        weight = table()
        if (
            self.fuse_gradient_accumulation
            and weight.requires_grad
            and torch.is_grad_enabled()
            and hasattr(weight, "main_grad")
            and hasattr(weight, "grad_added_to_main_grad")
            and not getattr(weight, "zero_out_wgrad", False)
            and not hasattr(weight, "__fsdp_param__")
        ):
            from megatron.core.tensor_parallel.layers import EmbeddingWithGradAccumulationFusion

            return EmbeddingWithGradAccumulationFusion.apply(rows, weight)
        return F.embedding(rows, weight)

    def _buffer(self, role: str, like: Tensor, shape: tuple[int, ...] | None = None) -> Tensor:
        """This module's own tensor for ``role``, typed like ``like`` and of ``shape`` or its shape.

        The messages of the fixed-size exchange travel through these buffers, which live as
        long as the module: PyTorch keeps the memory of a tensor that a collective has touched
        until the collective's stream is known to be done with it, which while a CUDA graph is
        captured is the end of the capture.
        """
        shape = tuple(like.shape if shape is None else shape)
        key = (role, shape, like.dtype, like.device)
        if key not in self._exchange_buffers:
            self._exchange_buffers[key] = like.new_empty(shape)
        return self._exchange_buffers[key]

    def _owners(self, rows: Tensor) -> tuple[Tensor, Tensor]:
        """Owning expert-parallel rank and owner-local row of ``[requests, tables]`` rows."""
        base = self._table_sizes // self.ep_size
        remainder = self._table_sizes % self.ep_size
        # The first `remainder` ranks own `base + 1` rows each.
        boundary = remainder * (base + 1)
        owners = torch.where(
            rows < boundary, rows // (base + 1), remainder + (rows - boundary) // base.clamp(min=1)
        )
        starts = owners * base + torch.minimum(owners, remainder)
        return owners, rows - starts

    def _all_to_all(
        self, output: Tensor, source: Tensor, output_splits: list[int], input_splits: list[int]
    ) -> None:
        dist.all_to_all_single(
            output,
            source,
            output_split_sizes=output_splits,
            input_split_sizes=input_splits,
            group=self.ep_group,
        )

    def serve_rows(self, requests: Tensor) -> Tensor:
        """Read the rows other ranks asked this rank for, in the order asked.

        Args:
            requests: ``[requests]`` int64, each ``table << 40 | row`` with a row of this
                rank's shard of that table.

        Returns:
            ``[requests, embedding_dim]``; with trainable tables the backward pass adds the
            gradients of repeated rows into the tables.
        """
        with torch.no_grad():
            tables = requests >> _TABLE_SHIFT
            rows = requests & ((1 << _TABLE_SHIFT) - 1)
            # Read table by table, then put the rows back in the order they were asked for.
            by_table = torch.argsort(tables, stable=True)
            per_table = torch.bincount(tables, minlength=len(self.tables)).tolist()
            asked_order = torch.empty_like(by_table)
            asked_order[by_table] = torch.arange(by_table.numel(), device=by_table.device)
            rows = rows.index_select(0, by_table).split(per_table)
        return torch.cat(
            [table().index_select(0, mine) for table, mine in zip(self.tables, rows)]
        ).index_select(0, asked_order)

    def _lookup_from_owners(self, rows: Tensor) -> Tensor:
        """Fetch rows from the ranks that own them, in the order requested.

        Every member of the expert-parallel group must call this in the same order, including
        members with no rows to request. Duplicate rows are fetched once each; nothing is summed.

        With trainable tables the rows keep their autograd history across ranks: the owner
        reads them from its leaf weight, and the backward pass of the return exchange carries
        each requester's row gradients back to the owner. Every member must therefore also run
        its backward pass, in the same order.
        """
        num_tables = len(self.tables)
        flat = rows.reshape(-1, num_tables)
        with torch.no_grad():
            if bool(((flat < 0) | (flat >= self._table_sizes)).any()):
                raise ValueError("An Engram row lies outside its table.")
            owners, local_rows = self._owners(flat)
            table_ids = torch.arange(num_tables, device=flat.device).expand_as(flat)
            requests = (table_ids << _TABLE_SHIFT) | local_rows
            owners, requests = owners.reshape(-1), requests.reshape(-1)

            send_counts = torch.bincount(owners, minlength=self.ep_size)
            receive_counts = torch.empty_like(send_counts)
            self._all_to_all(receive_counts, send_counts, [1] * self.ep_size, [1] * self.ep_size)
            send_splits, receive_splits = send_counts.tolist(), receive_counts.tolist()

            order = torch.argsort(owners, stable=True)
            received = requests.new_empty(sum(receive_splits))
            self._all_to_all(
                received, requests.index_select(0, order).contiguous(), receive_splits, send_splits
            )
            requester_order = torch.empty_like(order)
            requester_order[order] = torch.arange(order.numel(), device=order.device)

        trainable = torch.is_grad_enabled() and any(t.weight.requires_grad for t in self.tables)
        with torch.set_grad_enabled(trainable):
            served = self.serve_rows(received)
            returned = _RowExchange.apply(served, self, send_splits, receive_splits)
            output = returned.index_select(0, requester_order)
        return output.view(*rows.shape, self.embedding_dim)

    def _exchange_blocks(self, role: str, blocks: Tensor) -> Tensor:
        """Send block ``i`` of ``[ep_size * block, ...]`` to rank ``i``; return the blocks received.

        The message travels through buffers that this module keeps (see :meth:`_buffer`).
        """
        outgoing = self._buffer(f"{role} sent", blocks).copy_(blocks)
        incoming = self._buffer(f"{role} received", blocks)
        splits = [blocks.size(0) // self.ep_size] * self.ep_size
        self._all_to_all(incoming, outgoing, splits, splits)
        return incoming.clone()

    def _plan_fixed_messages(self, flat: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Lay the rows that a rank needs out in one block of fixed size per owner and table.

        A rank asks for each distinct row of a table once. Sorted, the distinct rows that one
        owner holds are consecutive, because an owner holds a range of rows; its block is the
        first ``capacity`` of them.

        Args:
            flat: ``[requests, tables]`` global rows.

        Returns:
            ``[ep_size, tables, capacity]`` owner-local rows to ask each owner for (0 in an
            unused slot), ``[requests, tables]`` slot of every request in the flattened
            blocks, and the number of requests that do not fit: rows outside their table, and
            owners with more distinct rows than a block holds.
        """
        requests, tables = flat.shape
        device = flat.device
        capacity = min(
            requests, math.ceil(requests / self.ep_size * _MESSAGE_SLACK) + _MESSAGE_MARGIN
        )
        ordered, order = flat.sort(dim=0)
        first = torch.ones_like(ordered, dtype=torch.bool)
        first[1:] = ordered[1:] != ordered[:-1]
        # Number of each sorted request's row among the distinct rows of its table.
        number = first.cumsum(0) - 1
        distinct = torch.full_like(ordered, _NO_ROW).scatter_(0, number, ordered).t().contiguous()
        # ``[tables, ep_size + 1]``: how many distinct rows lie before each owner's range.
        starts = torch.searchsorted(distinct, self._range_starts)
        slots = starts[:, :-1, None] + torch.arange(capacity, device=device)
        asked = distinct.gather(1, slots.clamp(max=requests - 1).flatten(1)).view_as(slots)
        asked = asked - self._range_starts[:, :-1, None]
        asked = torch.where(slots < starts[:, 1:, None], asked, 0).transpose(0, 1).contiguous()
        violations = (starts.diff(dim=1) > capacity).sum()
        violations = violations + ((flat < 0) | (flat >= self._table_sizes)).sum()

        # A request's slot: its row's number, the owner whose run holds that number, and the
        # place in that run.
        place = torch.empty_like(order).scatter_(
            0, order, torch.arange(requests, device=device).unsqueeze(1).expand_as(order)
        )
        number = number.gather(0, place).t().contiguous()
        owner = torch.searchsorted(starts[:, 1:].contiguous(), number, right=True)
        owner = owner.clamp(max=self.ep_size - 1)
        offset = (number - starts.gather(1, owner)).clamp(0, capacity - 1)
        table = torch.arange(tables, device=device).unsqueeze(1)
        picks = ((owner * tables + table) * capacity + offset).t().contiguous()
        return asked, picks, violations

    def _reject(self, violations: Tensor) -> None:
        """Fail a lookup whose requests did not fit into its fixed-size messages."""
        if violations.is_cuda and torch.cuda.is_current_stream_capturing():
            # What a replay of the captured step finds is known afterwards only: Megatron's
            # training loop checks the values that its rerun state machine recorded here.
            from megatron.core.rerun_state_machine import get_rerun_state_machine

            get_rerun_state_machine().validate_result(
                result=violations.float(),
                rejection_func=lambda count: bool(count > 0),
                message=_TOO_MANY_ROWS,
                tolerance=0.0,
                fatal=True,
            )
        elif bool(violations):
            raise ValueError(_TOO_MANY_ROWS)

    def _lookup_in_fixed_messages(self, rows: Tensor) -> Tensor:
        """:meth:`_lookup_from_owners` in messages whose sizes do not depend on the rows.

        A rank sends every owner one block per table that holds the distinct rows it needs
        from that owner, up to a fixed capacity, and gets blocks of rows back. Nothing is read
        back from the device, so the lookup can be captured in a CUDA graph. A block holds
        ``_MESSAGE_SLACK`` times an even share of the requests; the rows are hashes, which
        spread evenly over the owners. A lookup that needs more distinct rows from one owner
        fails, as does a row outside its table: at once when run eagerly, and after the step
        when a captured step is replayed by Megatron's training loop.

        Every member of the expert-parallel group must call this in the same order with the
        same number of rows, and run its backward pass likewise.
        """
        num_tables = len(self.tables)
        flat = rows.reshape(-1, num_tables)
        with torch.no_grad():
            asked, picks, violations = self._plan_fixed_messages(flat)
            self._reject(violations)
            # ``[ep_size, tables, capacity]`` rows of this rank's shards that each rank asks for.
            wanted = self._exchange_blocks("requests", asked)

        trainable = torch.is_grad_enabled() and any(t.weight.requires_grad for t in self.tables)
        with torch.set_grad_enabled(trainable):
            served = torch.stack(
                [self._read(table, wanted[:, i]) for i, table in enumerate(self.tables)], dim=1
            )
            returned = _FixedSizeExchange.apply(served, self)
            output = _PickRows.apply(returned.flatten(0, 2), picks)
        return output.view(*rows.shape, self.embedding_dim)

    def sharded_state_dict(
        self, prefix: str = "", sharded_offsets: tuple = (), metadata: dict | None = None
    ) -> "ShardedStateDict":
        """Describe every table by its global shape and this rank's row offset."""
        from megatron.core.dist_checkpointing.mapping import ShardedTensor

        del metadata
        prepend = len(sharded_offsets)
        replica = dist.get_rank(self.expt_dp_group) if self.expt_dp_group is not None else 0
        state = {}
        for index, table in enumerate(self.tables):
            global_shape = [1] * prepend + [table.global_num_embeddings, self.embedding_dim]
            global_offset = [0] * prepend + [table.row_start, 0]
            for axis, rank_offset, fragmentation in sharded_offsets:
                global_shape[axis] = fragmentation
                global_offset[axis] = rank_offset
            key = f"{prefix}tables.{index}.weight"
            state[key] = ShardedTensor(
                key=key,
                data=table.weight,
                dtype=table.weight.dtype,
                local_shape=tuple(table.weight.shape),
                global_shape=tuple(global_shape),
                global_offset=tuple(global_offset),
                axis_fragmentations=None,
                replica_id=(0, 0, replica),
                prepend_axis_num=prepend,
            )
        return state


class V41Engram(nn.Module):
    """Look up the n-grams ending at every token and add a gated value to the residual streams.

    Args:
        config: Model config with the ``engram_*`` and hyper-connection settings.
        table_sizes: ``[n-gram order][head]`` global row counts of this layer's tables.
        multipliers: Hash multipliers of this layer, one per lookback distance.
        token_map: ``[vocab]`` compressed ID of every token.
        ep_group: Expert-parallel group that shards the table rows; None keeps whole tables.
        expt_dp_group: Expert data-parallel group whose members replicate a row shard.
        tp_group: Tensor-parallel group, recorded for distributed checkpoints.
        init_method: Initializer of the tables and the projection.
        device: Device of the table shards.
    """

    def __init__(
        self,
        config: Any,
        table_sizes: Sequence[Sequence[int]],
        multipliers: Sequence[int],
        token_map: Tensor,
        *,
        ep_group: Any = None,
        expt_dp_group: Any = None,
        tp_group: Any = None,
        init_method: Callable[[Tensor], Any] | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.tp_group = tp_group
        self.hidden_size = config.hidden_size
        self.n = config.mhc_num_residual_streams
        self.eps = config.layernorm_epsilon
        # The model's kernel backend also covers the gate (see ``dsa_kernel_backend``).
        self.fused = getattr(config, "dsa_kernel_backend", None) == "cudnn"
        if (
            len(multipliers) != config.engram_max_ngram_size
            or len(table_sizes) != len(multipliers) - 1
        ):
            raise ValueError(
                "An Engram layer needs one multiplier per lookback distance and one set of "
                "tables per n-gram order."
            )
        pad_token_id = config.engram_pad_token_id
        if not 0 <= pad_token_id < token_map.numel():
            raise ValueError("The Engram pad token must be inside the token map.")
        self.pad_id = int(token_map[pad_token_id])

        flat_sizes = [size for order in table_sizes for size in order]
        self.embedding = V41EngramEmbedding(
            flat_sizes,
            config.engram_head_dim,
            ep_group=ep_group,
            expt_dp_group=expt_dp_group,
            frozen=config.engram_freeze_tables,
            init_method=init_method,
            device=device,
            # A full-iteration CUDA graph replays the lookups of the captured step.
            fixed_size_exchange=getattr(config, "cuda_graph_impl", "none") == "full_iteration",
            fuse_gradient_accumulation=bool(getattr(config, "gradient_accumulation_fusion", False)),
        )
        # FP8 training quantizes the projection of the looked-up rows, as it does the attention's.
        self.wkv = linear(
            len(flat_sizes) * config.engram_head_dim,
            self.hidden_size * (self.n + 1),
            init_method,
            config,
        )
        if not getattr(config, "engram_projection_use_muon", True):
            self.wkv.weight.use_muon = False
        # Only their product is used; both are kept because the checkpoint stores both.
        self.q_weight = nn.Parameter(torch.ones(self.n * self.hidden_size))
        self.k_weight = nn.Parameter(torch.ones(self.n * self.hidden_size))
        self.register_buffer("token_map", token_map.long(), persistent=False)
        self.register_buffer(
            "multipliers", torch.tensor(list(multipliers), dtype=torch.int64), persistent=False
        )
        self.register_buffer(
            "primes", torch.tensor([list(order) for order in table_sizes]), persistent=False
        )

    def forward(self, streams: Tensor, input_ids: Tensor, layout: Any = None) -> Tensor:
        """Add the gated n-gram value to every stream.

        Args:
            streams: ``[batch, sequence, streams * hidden]`` residual streams; with ``layout``
                this rank's ``[sequence, batch, streams * hidden]``.
            input_ids: ``[batch, sequence]`` token IDs; each row is one document, or with
                ``layout`` the stretch of one that the layout lays out, halo included.
            layout: :class:`~.layout.DocumentLayout` of a context-parallel rank. The n-grams
                reach into the halo, but only this rank's tokens are looked up, so every rank
                looks up as many rows as it holds tokens.

        Returns:
            The updated streams, in the same shape and dtype.
        """
        rows = ops.ngram_hash_rows(
            self.token_map[input_ids],
            self.multipliers,
            self.primes,
            self.pad_id,
            positions_in_document=(
                layout.token_positions
                if getattr(layout, "document_starts", None) is not None
                else None
            ),
        )
        if layout is not None:
            rows = layout.sequence(rows)
        memory = self.embedding(rows).flatten(-2).to(self.wkv.weight.dtype)
        key_value = project(self.wkv, memory)
        if self.fused and layout is not None and streams.dtype == torch.bfloat16:
            from megatron.bridge.models.deepseek.deepseek_v41.modeling import fused_engram_gate

            if fused_engram_gate.HAVE_TRITON:
                # One kernel forward and three backward on the sequence-major streams, where
                # the arithmetic below takes some thirty passes over FP32 copies of them.
                return fused_engram_gate.fused_engram_gate(
                    streams,
                    key_value,
                    self.q_weight,
                    self.k_weight,
                    None,
                    self.n,
                    self.hidden_size,
                    self.eps,
                )
        key, value = key_value.split([self.n * self.hidden_size, self.hidden_size], dim=-1)
        gamma = (self.q_weight.float() * self.k_weight.float()).view(self.n, self.hidden_size)
        updated = ops.engram_gated_residual(
            streams.unflatten(-1, (self.n, self.hidden_size)),
            key.unflatten(-1, (self.n, self.hidden_size)),
            value,
            gamma,
            self.eps,
        )
        return updated.flatten(-2)

    def sharded_state_dict(
        self, prefix: str = "", sharded_offsets: tuple = (), metadata: dict | None = None
    ) -> "ShardedStateDict":
        """Replicated projection and gate weights, and the row-sharded tables."""
        from megatron.core.transformer.utils import (
            ensure_metadata_has_dp_cp_group,
            make_sharded_tensors_for_checkpoint,
        )

        metadata = ensure_metadata_has_dp_cp_group(metadata)
        replicated = {
            name: tensor
            for name, tensor in self.state_dict(prefix="", keep_vars=True).items()
            if not name.startswith("embedding.")
        }
        state = make_sharded_tensors_for_checkpoint(
            replicated,
            prefix,
            {},
            sharded_offsets,
            tp_group=self.tp_group,
            dp_cp_group=metadata["dp_cp_group"],
        )
        state.update(
            self.embedding.sharded_state_dict(f"{prefix}embedding.", sharded_offsets, metadata)
        )
        return state
