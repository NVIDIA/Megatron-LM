# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# The fixed-capacity routing and prepared exchange follow Hongxiao Bai's CUDA Graph work
# in https://github.com/NVIDIA/Megatron-LM/pull/7224 at 922768fb76 (BSD-3-Clause).
"""Graph-capturable lookup for multiple independently row-sharded Engram tables."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from megatron.core.utils import ensure_params_ready

from .distributed_embedding import EPShardedMultiTableEmbedding
from .symmetric_lookup import (
    _accumulates_into_main_grad,
    _transport_for,
    prepare_table_windows,
    select_row_accumulation,
)

if TYPE_CHECKING:
    from megatron.core.ops.engram import EngramDeviceTransport


def local_graph_lookup(embedding: EPShardedMultiTableEmbedding) -> Callable[[Tensor], Tensor]:
    """Keep the single-rank module and its hooks, with a fixed-shape sorted backward."""
    writer = select_row_accumulation()
    for table in embedding.tables:
        table.graph_row_writer = writer
    return embedding.__call__


def fixed_route(
    embedding: EPShardedMultiTableEmbedding, hash_ids: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Deduplicate in owner/table/row order without reading a CUDA scalar or resizing a tensor.

    Only the prefix described by the peer counts is communicated. The inverse (mapping) and
    stable source order restore the original positions and group their gradients in backward.
    """
    rows = hash_ids.reshape(-1).long()
    positions = torch.arange(rows.numel(), dtype=torch.long, device=rows.device)
    ranks = torch.arange(embedding.ep_size + 1, device=rows.device)
    if not rows.numel():
        return rows.new_empty((0, 2)), rows, positions, positions, ranks[:-1] * 0

    tables = positions % len(embedding.tables)
    base, remainder = embedding.table_row_base[tables], embedding.table_row_remainder[tables]
    large = (base + 1) * remainder
    owners = torch.where(
        rows < large, rows // (base + 1), remainder + (rows - large) // base.clamp_min(1)
    )
    local = rows - owners * base - torch.minimum(owners, remainder)
    stride = max(embedding.table_sizes)
    if stride * len(embedding.tables) * embedding.ep_size <= 2**63:
        keys = (owners * len(embedding.tables) + tables) * stride + rows
        order = torch.argsort(keys, stable=True)
    else:
        order = torch.argsort(rows, stable=True)
        for column in (tables, owners):
            order = order[torch.argsort(column[order], stable=True)]
    sorted_owners, sorted_tables, sorted_rows = owners[order], tables[order], local[order]
    first = torch.ones_like(rows, dtype=torch.bool)
    first[1:] = (
        (sorted_owners[1:] != sorted_owners[:-1])
        | (sorted_tables[1:] != sorted_tables[:-1])
        | (sorted_rows[1:] != sorted_rows[:-1])
    )
    prefix = torch.cat((rows.new_zeros(1), first.cumsum(0)))
    segments = prefix[1:] - 1
    mapping = torch.empty_like(rows).scatter_(0, order, segments)
    starts = torch.searchsorted(segments, positions)
    # A value of N denotes an unused slot after the last unique request.
    active = starts < rows.numel()
    starts = starts.clamp_max(rows.numel() - 1)
    requests = torch.stack((sorted_tables[starts], sorted_rows[starts]), dim=1)
    compact_owners = torch.where(active, sorted_owners[starts], -1)
    bounds = prefix[torch.searchsorted(sorted_owners, ranks)]
    return requests, compact_owners, mapping, order, bounds[1:] - bounds[:-1]


def apply_graph_gradients(
    weights: Sequence[Tensor],
    needs_grad: Sequence[bool],
    tables: Tensor,
    rows: Tensor,
    gradients: Tensor,
    accumulate: Callable[[Tensor, Tensor, Tensor, Tensor], bool],
) -> list[Tensor | None]:
    """Apply owner-local rows in stable requester order, skipping padding with table ID -1."""
    result = []
    for table, (weight, needed) in enumerate(zip(weights, needs_grad)):
        if not needed:
            result.append(None)
            continue
        direct = _accumulates_into_main_grad(weight)
        if direct and (getattr(weight, "zero_out_wgrad", False) or weight.grad is not None):
            raise RuntimeError("Engram graph main_grad requires DDP to release table gradients")
        target = weight.main_grad if direct else torch.zeros_like(weight)
        table_rows = torch.where(tables == table, rows, -1)
        if (
            table_rows.numel()
            and target.shape[0]
            and not accumulate(
                target, table_rows, torch.argsort(table_rows, stable=True), gradients
            )
        ):
            raise ValueError(
                "Engram graph accumulation requires row-major FP16/BF16/FP32 gradients"
            )
        if hasattr(weight, "grad_added_to_main_grad"):
            weight.grad_added_to_main_grad = direct
        result.append(weight.detach() if direct else target)
    return result


class _PreparedLookup:
    """Scratch shared by synchronous launches of one lookup shape on a row group.

    Prepared CuTe callables capture the buffer addresses. Data-dependent routes live in GPU
    tensors and are produced again on every replay. Autograd retains the route of each forward
    independently so another microbatch can reuse this scratch before the first backward.
    """

    def __init__(
        self,
        embedding: EPShardedMultiTableEmbedding,
        transport: EngramDeviceTransport,
        hash_ids: Tensor,
    ) -> None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warm up the Engram lookup and backward once before graph capture")
        self.embedding, self.transport = embedding, transport
        self.shape = tuple(hash_ids.shape)
        weights = tuple(table.weight for table in embedding.tables)
        if weights[0].dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError("Engram graph lookup requires FP16, BF16 or FP32 tables")
        self.width = embedding.embedding_dim
        self.accumulate = select_row_accumulation()
        long = embedding.table_row_base
        num_tables, peers = len(weights), transport.size
        # A requester can send at most min(its token count, local table rows) to this owner,
        # even if every request selects the same shard. Agree capacities once during warmup.
        tokens = long.new_full((peers, 1), hash_ids.numel() // num_tables)
        peer_tokens = transport.exchange(tokens, transport.uniform_plan).flatten().tolist()
        owner_capacity = max(
            1, sum(min(n, weight.shape[0]) for n in peer_tokens for weight in weights)
        )
        capacity = max(1, hash_ids.numel())
        self.requests = long.new_empty((capacity, 2))
        self.payload = weights[0].new_empty((capacity, self.width))
        self.send_counts = long.new_empty((peers, 1))
        self.recv_counts = torch.empty_like(self.send_counts)
        self.splits = long.new_empty((peers, 4))
        self.count_exchange = transport.prepare_exchange(
            self.send_counts, self.recv_counts, transport.uniform_plan.splits
        )
        metadata = prepare_table_windows(
            transport, embedding, weights, long.new_zeros((peers, num_tables))
        ).metadata
        self.local_gather = transport.prepare_gather(
            embedding, metadata, self.requests, self.splits, self.payload, local_requests=True
        )
        if transport.has_gin:
            self.remote_requests = long.new_empty((owner_capacity, 2))
            self.reverse_splits = torch.empty_like(self.splits)
            remote_payload = transport.reply_buffer(self.payload, (owner_capacity, self.width))
            self.request_exchange = transport.prepare_exchange(
                self.requests, self.remote_requests, self.splits, remote_only=True
            )
            self.owner_gather = transport.prepare_gather(
                embedding,
                metadata,
                self.remote_requests,
                self.splits,
                remote_payload,
                local_requests=False,
            )
            self.payload_exchange = transport.prepare_exchange(
                remote_payload, self.payload, self.reverse_splits, remote_only=True
            )
        if any(w.requires_grad for w in weights):
            # A packet carries its table and local row plus a float32 gradient. Owner padding
            # is masked in backward. Only the effective prefix enters the transport.
            packet_bytes = 16 + 8 * ((self.width + 1) // 2)
            self.outgoing = long.new_empty((capacity, packet_bytes), dtype=torch.uint8)
            self.incoming = self.outgoing.new_empty((owner_capacity, self.outgoing.shape[1]))
            self.gradient_exchange = transport.prepare_exchange(
                self.outgoing, self.incoming, self.splits
            )

    def fetch(self, ids: Tensor) -> tuple[Tensor, tuple[Tensor, Tensor, Tensor, Tensor]]:
        """Fetch unique rows over LSA/GIN and retain this microbatch's backward route."""
        requests, _, mapping, order, send = fixed_route(self.embedding, ids)
        self.requests[: requests.shape[0]].copy_(requests)
        self.send_counts[:, 0].copy_(send)
        self.count_exchange()
        recv = self.recv_counts[:, 0]
        splits = torch.stack((send.cumsum(0) - send, send, recv.cumsum(0) - recv, recv), dim=1)
        self.splits.copy_(splits)
        self.transport.barrier()
        self.local_gather()
        if self.transport.has_gin:
            self.request_exchange()
            self.owner_gather()
            self.reverse_splits.copy_(splits.roll(2, 1))
            self.payload_exchange()
        self.transport.barrier()
        result = self.payload.index_select(0, mapping).view(*ids.shape, self.width)
        return result, (requests, mapping, order, splits)

    def deliver(
        self,
        weights: Sequence[Tensor],
        needs_grad: Sequence[bool],
        route: tuple[Tensor, Tensor, Tensor, Tensor],
        grad_output: Tensor,
    ) -> list[Tensor | None]:
        """Reduce token gradients, exchange effective rows and accumulate at each owner."""
        requests, mapping, order, splits = route
        grad = grad_output.reshape(-1, self.width).contiguous()
        self.splits.copy_(splits)
        self.outgoing[: requests.shape[0], :16].copy_(requests.view(torch.uint8))
        unique_grad = self.outgoing[:, 16 : 16 + 4 * self.width].view(torch.float32)
        unique_grad.zero_()
        if mapping.numel():
            self.accumulate(unique_grad, mapping, order, grad)
        self.gradient_exchange()
        received = self.incoming[:, :16].view(torch.int64)
        gradients = self.incoming[:, 16 : 16 + 4 * self.width].view(torch.float32)
        valid = torch.arange(received.shape[0], device=received.device) < splits[:, 3].sum()
        tables = torch.where(valid, received[:, 0], -1)
        return apply_graph_gradients(
            weights, needs_grad, tables, received[:, 1], gradients, self.accumulate
        )


class _GraphRows(torch.autograd.Function):
    """Connect fixed-capacity remote reads to their owning parameters in autograd."""

    @staticmethod
    def forward(ctx, prepared: _PreparedLookup, ids: Tensor, *weights: Tensor) -> Tensor:
        """Fetch current rows and keep the GPU route alive until this forward's backward."""
        output, route = prepared.fetch(ids)
        ctx.prepared, ctx.weights = prepared, weights
        ctx.save_for_backward(*route)
        return output

    @staticmethod
    def backward(ctx, grad_output: Tensor) -> tuple[Tensor | None, ...]:
        """Deliver gradients to the owners selected by the corresponding forward."""
        grads = ctx.prepared.deliver(
            ctx.weights, ctx.needs_input_grad[2:], ctx.saved_tensors, grad_output
        )
        return (None, None, *grads)


class GraphEngramLookup:
    """Capture-safe symmetric lookup, bound to tables after DDP sets their storage."""

    def __init__(self, embedding: EPShardedMultiTableEmbedding) -> None:
        self.embedding = embedding
        self.prepared = None

    def __call__(self, hash_ids: Tensor) -> Tensor:
        """Prepare during eager warmup, then launch the replayable row lookup."""
        if hash_ids.shape[-1] != len(self.embedding.tables):
            raise ValueError("Engram graph hash head count must match the number of tables")
        weights = tuple(table.weight for table in self.embedding.tables)
        ensure_params_ready(weights)
        transport = _transport_for(self.embedding.ep_group)
        if self.prepared is None or self.prepared.transport is not transport:
            self.prepared = _PreparedLookup(self.embedding, transport, hash_ids)
        else:
            transport.check_graph_binding(
                self.embedding, weights, self.prepared.shape == tuple(hash_ids.shape)
            )
        return _GraphRows.apply(self.prepared, hash_ids, *weights)
