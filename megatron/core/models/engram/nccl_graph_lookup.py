# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Implements the fixed peer capacity design of Hongxiao Bai's Megatron-LM #7224,
# https://github.com/NVIDIA/Megatron-LM/commit/6aa294cb814c61ed8db7367d139d53209e47cea0
# under the NVIDIA Megatron-LM license (BSD-3-Clause).
"""CUDA Graph lookup with standard NCCL collectives and independently sharded tables."""

import torch
import torch.distributed as dist
from torch import Tensor

from megatron.core.utils import ensure_params_ready

from .distributed_embedding import EPShardedMultiTableEmbedding, get_contiguous_row_range
from .graph_lookup import apply_graph_gradients, fixed_route
from .symmetric_lookup import select_row_accumulation


class _PeerLayout:
    """Agree buffer sizes during warmup. Each peer can request at most one copy of each row."""

    def __init__(self, embedding: EPShardedMultiTableEmbedding, ids: Tensor) -> None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warm up the Engram NCCL lookup before CUDA Graph capture")
        group, peers = embedding.ep_group, embedding.ep_size
        rank = dist.get_rank(group)
        num_tokens = ids.numel() // len(embedding.tables)
        counts = ids.new_empty(peers, dtype=torch.long)
        dist.all_gather_into_tensor(counts, counts.new_full((1,), num_tokens), group=group)

        def capacity(tokens: int, owner: int) -> int:
            bounds = (
                get_contiguous_row_range(size, owner, peers) for size in embedding.table_sizes
            )
            return sum(min(tokens, end - start) for start, end in bounds)

        self.send = [capacity(num_tokens, owner) for owner in range(peers)]
        self.recv = [capacity(tokens, rank) for tokens in counts.tolist()]
        self.group = group
        self.shape = ids.shape
        self.accumulate = select_row_accumulation()
        sizes = counts.new_tensor(self.send)
        self.starts = sizes.cumsum(0) - sizes
        self.peers = torch.repeat_interleave(
            torch.arange(peers, device=ids.device), sizes, output_size=sum(self.send)
        )
        self.offsets = torch.arange(sum(self.send), device=ids.device) - self.starts[self.peers]

    def exchange(self, data: Tensor, *, reverse: bool = False) -> Tensor:
        """Exchange fixed rank blocks, reversing the peer layout for owner replies."""
        send, recv = (self.recv, self.send) if reverse else (self.send, self.recv)
        result = data.new_empty((sum(recv), *data.shape[1:]))
        dist.all_to_all_single(result, data.contiguous(), recv, send, group=self.group)
        return result

    def check_shape(self, ids: Tensor) -> None:
        """Reject an eager shape change across all ranks before any mismatched all-to-all."""
        changed = ids.shape != self.shape
        if not torch.cuda.is_current_stream_capturing():
            flag = ids.new_full((1,), int(changed), dtype=torch.int32)
            dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=self.group)
            changed = bool(flag.item())
        if changed:
            raise ValueError("Engram CUDA Graph lookup requires a fixed input shape after warmup")


class _NcclRows(torch.autograd.Function):
    """Associate the fixed-size NCCL forward route with its owner gradients."""

    @staticmethod
    def forward(ctx, layout, embedding, ids, *weights):
        """Send the deduplicated requests and unpack replies into token order."""
        requests, owners, inverse, order, counts = fixed_route(embedding, ids)
        starts = counts.cumsum(0) - counts
        # Empty slots select an appended sentinel, including when the local requester is empty.
        padded_indices = torch.where(
            layout.offsets < counts[layout.peers],
            starts[layout.peers] + layout.offsets,
            requests.shape[0],
        )
        requests = torch.cat((requests, requests.new_full((1, 2), -1)))
        received = layout.exchange(requests.index_select(0, padded_indices))
        tables, rows = received.unbind(1)
        reply = weights[0].new_zeros((rows.numel(), embedding.embedding_dim))
        for index, weight in enumerate(weights):
            if weight.shape[0]:
                values = weight.index_select(0, rows.clamp(0, weight.shape[0] - 1))
                reply = torch.where((tables == index).unsqueeze(1), values, reply)
        returned = layout.exchange(reply, reverse=True)
        token_owners = owners[inverse]
        slots = layout.starts[token_owners] + inverse - starts[token_owners]
        ctx.layout, ctx.weights = layout, weights
        ctx.save_for_backward(slots, order, tables, rows)
        return returned.index_select(0, slots).reshape(*ids.shape, embedding.embedding_dim)

    @staticmethod
    def backward(ctx, grad_output):
        """Sum local duplicates first, then return each gradient to the rank owning its row."""
        slots, order, tables, rows = ctx.saved_tensors
        layout = ctx.layout
        width = grad_output.shape[-1]
        outgoing = grad_output.new_zeros((sum(layout.send), width), dtype=torch.float32)
        if slots.numel() and not layout.accumulate(
            outgoing, slots, order, grad_output.reshape(-1, width).contiguous()
        ):
            raise RuntimeError(
                "Engram NCCL graph lookup requires row-major FP16/BF16/FP32 gradients"
            )
        received = layout.exchange(outgoing)
        grads = apply_graph_gradients(
            ctx.weights, ctx.needs_input_grad[3:], tables, rows, received, layout.accumulate
        )
        return None, None, None, *grads


class NcclGraphEngramLookup:
    """Return rows via fixed-split all-to-all without registering tables or device windows."""

    def __init__(self, embedding: EPShardedMultiTableEmbedding) -> None:
        self.embedding = embedding
        self.layout: _PeerLayout | None = None

    def __call__(self, hash_ids: Tensor) -> Tensor:
        """Initialize the NCCL split sizes during warmup and replay with device-resident IDs."""
        if hash_ids.shape[-1] != len(self.embedding.tables):
            raise ValueError("Engram graph lookup expects one ID column per table")
        weights = tuple(table.weight for table in self.embedding.tables)
        ensure_params_ready(weights)
        if weights[0].dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError("Engram NCCL graph lookup requires FP16, BF16 or FP32 tables")
        if self.layout is None:
            self.layout = _PeerLayout(self.embedding, hash_ids)
        else:
            self.layout.check_shape(hash_ids)
        return _NcclRows.apply(self.layout, self.embedding, hash_ids, *weights)
