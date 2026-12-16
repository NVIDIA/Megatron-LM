# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Native differentiable EP-sharded embedding lookup for Engram.

Adapted from NVIDIA/Megatron-LM#7231 by BestJuly, including uneven logical
checkpoint shapes and rank-local initialization that preserves replicated RNG.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable, Optional, cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.distributed import ProcessGroup

from megatron.core.dist_checkpointing.mapping import (
    ShardedStateDict,
    ShardedTensor,
    ShardedTensorFactory,
)
from megatron.core.fp8_utils import dequantize_fp8_tensor, is_mxfp8tensor
from megatron.core.models.engram.mxfp8 import copy_rows, decode_rows, gather_rows, make_weight
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import get_pg_rank, get_pg_size, nvtx_range_pop, nvtx_range_push


class _DifferentiableEngramAllToAll(torch.autograd.Function):
    """Variable-split all-to-all with Engram-specific forward/backward NVTX ranges."""

    @staticmethod
    def _exchange(
        group: ProcessGroup | None,
        input_: Tensor,
        output_splits: list[int],
        input_splits: list[int],
    ) -> Tensor:
        output = input_.new_empty((sum(output_splits), *input_.shape[1:]))
        torch.distributed.all_to_all_single(
            output,
            input_.contiguous(),
            output_split_sizes=output_splits,
            input_split_sizes=input_splits,
            group=group,
        )
        return output

    @staticmethod
    def forward(
        ctx: Any,
        group: ProcessGroup | None,
        input_: Tensor,
        output_splits: list[int],
        input_splits: list[int],
    ) -> Tensor:
        """Exchange owner embeddings while retaining peer splits for the reverse exchange."""
        ctx.group = group
        ctx.output_splits = output_splits
        ctx.input_splits = input_splits
        message = "engram.lookup.return-a2a.forward"
        nvtx_range_push(message)
        try:
            return _DifferentiableEngramAllToAll._exchange(
                group, input_, output_splits, input_splits
            )
        finally:
            nvtx_range_pop(message)

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> tuple[None, Tensor, None, None]:
        """Return embedding gradients to the owners using the reversed peer splits."""
        message = "engram.lookup.return-a2a.backward"
        nvtx_range_push(message)
        try:
            grad_input = _DifferentiableEngramAllToAll._exchange(
                ctx.group, grad_output, ctx.input_splits, ctx.output_splits
            )
        finally:
            nvtx_range_pop(message)
        return None, grad_input, None, None


class _DeterministicEmbedding(torch.autograd.Function):
    """Embedding lookup with sorted, segmented accumulation for repeated-row gradients."""

    @staticmethod
    def forward(
        ctx: Any,
        weight: Tensor,
        row_ids: Tensor,
        graph_writer: Callable[[Tensor, Tensor, Tensor, Tensor], bool] | None,
    ) -> Tensor:
        """Gather requested rows and save their IDs for deterministic accumulation."""
        ctx.save_for_backward(row_ids)
        ctx.graph_writer = graph_writer
        ctx.weight_shape = weight.shape
        ctx.weight_dtype = weight.dtype
        return weight.index_select(0, row_ids)

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Tensor, None, None]:
        """Sum duplicate-row gradients in sorted order and write each unique row once."""
        message = "engram.embedding.backward"
        nvtx_range_push(message)
        try:
            (row_ids,) = ctx.saved_tensors
            gradient = _embedding_grad(
                row_ids, grad_output, ctx.weight_shape, ctx.weight_dtype, ctx.graph_writer
            )
            return gradient, None, None
        finally:
            nvtx_range_pop(message)


def _embedding_grad(row_ids, grad_output, shape, dtype, graph_writer):
    """Accumulate repeated rows in FP32 using storage proportional to the requests."""
    accumulation_dtype = (
        torch.float32 if grad_output.dtype in (torch.float16, torch.bfloat16) else grad_output.dtype
    )
    # The table shard is large, so allocate the dense gradient once in its final dtype
    # and keep the higher-precision accumulation to the touched rows.
    grad_weight = torch.zeros(shape, dtype=dtype, device=grad_output.device)
    if row_ids.numel() > 0:
        order = torch.argsort(row_ids, stable=True)
        if graph_writer is not None:
            if not graph_writer(grad_weight, row_ids, order, grad_output.contiguous()):
                raise ValueError("Engram graph backward requires row-major FP16/BF16/FP32 weights")
            return grad_weight
        sorted_rows = row_ids.index_select(0, order)
        sorted_grads = grad_output.index_select(0, order).to(accumulation_dtype)
        unique_rows, counts = torch.unique_consecutive(sorted_rows, return_counts=True)
        row_grads = torch.segment_reduce(sorted_grads, "sum", lengths=counts)
        grad_weight.index_copy_(0, unique_rows, row_grads.to(dtype))
    return grad_weight


class _MXFP8ReturnRows(torch.autograd.Function):
    """Transport packed rows forward and route full-precision embedding gradients backward."""

    @staticmethod
    def forward(
        ctx, group, packed, send_splits, recv_splits, rows, order, counts, graph_writer, *weights
    ):
        """Return the requested rows in the consumer dtype."""
        ctx.group = group
        ctx.splits = (recv_splits, send_splits)
        ctx.counts = counts
        ctx.graph_writer = graph_writer
        ctx.shapes = [weight.shape for weight in weights]
        ctx.save_for_backward(rows, order)
        if group is not None:
            packed = _DifferentiableEngramAllToAll._exchange(
                group, packed, send_splits, recv_splits
            )
        width = weights[0].shape[1]
        return decode_rows(packed[:, :width], packed[:, width:], weights[0].dtype)

    @staticmethod
    def backward(ctx, grad_output):
        """Route each gradient to its owning table and accumulate repeated rows."""
        rows, order = ctx.saved_tensors
        if ctx.group is not None:
            grad_output = _DifferentiableEngramAllToAll._exchange(
                ctx.group, grad_output, *ctx.splits
            )
        if order is not None:
            grad_output = grad_output.index_select(0, order)
        gradients = [
            _embedding_grad(ids, grads, shape, grad_output.dtype, ctx.graph_writer)
            for ids, grads, shape in zip(
                rows.split(ctx.counts), grad_output.split(ctx.counts), ctx.shapes
            )
        ]
        return (None,) * 8 + tuple(gradients)


def get_contiguous_row_range(global_rows: int, rank: int, world_size: int) -> tuple[int, int]:
    """Return the balanced, unpadded contiguous row interval owned by ``rank``."""
    if global_rows < 0:
        raise ValueError(f"global_rows must be nonnegative, got {global_rows}.")
    if world_size <= 0:
        raise ValueError(f"world_size must be positive, got {world_size}.")
    if not 0 <= rank < world_size:
        raise ValueError(f"rank must be in [0, {world_size}), got {rank}.")
    base, remainder = divmod(global_rows, world_size)
    start = rank * base + min(rank, remainder)
    local_rows = base + int(rank < remainder)
    return start, start + local_rows


def row_owners_and_offsets(
    embedding: EPShardedMultiTableEmbedding, rows: Tensor, table_ids: Tensor
) -> tuple[Tensor, Tensor]:
    """Invert the balanced partition of get_contiguous_row_range for each request."""
    base = embedding.table_row_base.index_select(0, table_ids)
    remainder = embedding.table_row_remainder.index_select(0, table_ids)
    # The first remainder shards own an extra row. Later shards may be empty.
    large = (base + 1) * remainder
    owners = torch.where(
        rows < large, rows // (base + 1), remainder + (rows - large) // base.clamp_min(1)
    )
    return owners, rows - (owners * base + torch.minimum(owners, remainder))


def group_row_requests(
    embedding: EPShardedMultiTableEmbedding, rows: Tensor, table_ids: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Return owner-sorted (table, local row) pairs, their order and flat owner/table bins."""
    owners, local_rows = row_owners_and_offsets(embedding, rows, table_ids)
    order = torch.argsort(owners, stable=True)
    requests = torch.stack(
        (table_ids.index_select(0, order), local_rows.index_select(0, order)), dim=-1
    )
    buckets = owners.index_select(0, order) * len(embedding.tables) + requests[:, 0]
    return requests, order, buckets


class EPShardedEmbeddingTable(MegatronModule):
    """One prime-sized embedding table sharded over an explicit EP group."""

    def __init__(
        self,
        config: TransformerConfig,
        global_num_embeddings: int,
        embedding_dim: int,
        init_method: Callable[[Tensor], None] | None,
        ep_group: ProcessGroup | None = None,
        tp_group: ProcessGroup | None = None,
        expt_dp_group: ProcessGroup | None = None,
        fp8_storage: bool = False,
    ) -> None:
        super().__init__(config=config)
        self.fp8_storage = fp8_storage
        if fp8_storage and (
            embedding_dim % 32 or config.params_dtype not in (torch.float16, torch.bfloat16)
        ):
            raise ValueError(
                "Engram MXFP8 requires a width divisible by 32 and FP16/BF16 parameters."
            )
        self.global_num_embeddings = global_num_embeddings
        self.embedding_dim = embedding_dim
        self.tp_group = tp_group
        self.expt_dp_group = expt_dp_group
        self.deterministic_mode = getattr(config, "deterministic_mode", False)
        self.graph_row_writer: Callable[[Tensor, Tensor, Tensor, Tensor], bool] | None = None
        self.ep_rank = get_pg_rank(ep_group)
        self.ep_size = get_pg_size(ep_group)
        self.row_start, self.row_end = get_contiguous_row_range(
            global_num_embeddings, self.ep_rank, self.ep_size
        )

        device = (
            torch.device("cpu") if config.use_cpu_initialization else torch.cuda.current_device()
        )
        rows = self.local_num_embeddings
        if fp8_storage:
            rows = max(32, (rows + 31) // 32 * 32)
        self.weight = nn.Parameter(
            torch.empty((rows, embedding_dim), device=device, dtype=config.params_dtype)
        )
        if config.perform_initialization:
            if init_method is None:
                raise ValueError("Engram table initialization requires an init_method.")
            self._initialize_weight(init_method)

        if fp8_storage:
            with torch.no_grad():
                self.weight[self.local_num_embeddings :].zero_()
            self._materialize_mxfp8()

        # The row shard is distinct across EP and synchronized only over expert-DP.
        setattr(self.weight, "allreduce", False)
        setattr(self.weight, "is_engram_embedding", True)
        setattr(self.weight, "is_embedding_or_output_parameter", True)
        if config.sequence_parallel:
            setattr(self.weight, "sequence_parallel", True)

    def _materialize_mxfp8(self):
        """Convert a CUDA table to primary MXFP8; CPU initialization is deferred until .cuda()."""
        source = self.weight
        if source.device.type != "cuda" or is_mxfp8tensor(source):
            return
        self.weight = make_weight(source)
        if torch.is_grad_enabled():
            # The master-weight optimizer consumes and releases this CPU initializer.
            self._high_precision_init_val = source.detach().cpu()
            self.weight.get_high_precision_init_val = self._get_high_precision_init_val
            self.weight.clear_high_precision_init_val = self._clear_high_precision_init_val

    def _get_high_precision_init_val(self):
        return self._high_precision_init_val

    def _clear_high_precision_init_val(self):
        self._high_precision_init_val = None

    def _apply(self, fn, recurse=True):
        if not self.fp8_storage:
            return super()._apply(fn, recurse=recurse)
        # PyTorch can swap the parameter during device/type conversions. Preserve optimizer
        # and process-group annotations, while using the new tensor's internal TE buffers.
        annotations = {k: v for k, v in vars(self.weight).items() if not k.startswith("_")}
        result = super()._apply(fn, recurse=recurse)
        self._materialize_mxfp8()
        for name, value in annotations.items():
            setattr(self.weight, name, value)
        return result

    def _initialize_weight(self, init_method: Callable[[Tensor], None]) -> None:
        """Initialize the row shard on a forked RNG stream keyed by (table, EP rank).

        EP ranks own different row counts (prime table sizes never divide evenly), so drawing
        from the default generator would desynchronize it across EP ranks and silently diverge
        every subsequently initialized replicated parameter across data-parallel peers. The
        fork keeps the default stream untouched; the shard seed varies only with the globally
        unique prime table size and the EP rank, so TP and expert-DP replicas stay identical
        while EP shards are decorrelated.
        """
        base_seed = torch.initial_seed() % (2**31)
        shard_seed = base_seed + 100003 * self.global_num_embeddings + self.ep_rank
        devices = [self.weight.device] if self.weight.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            if devices:
                torch.cuda.manual_seed(shard_seed)
            else:
                # Seed only the CPU generator: torch.manual_seed would also reseed every CUDA
                # default generator with the EP-rank-dependent shard seed, and fork_rng([])
                # restores only the CPU state.
                torch.default_generator.manual_seed(shard_seed)
            init_method(
                self.weight[: self.local_num_embeddings] if self.fp8_storage else self.weight
            )

    @property
    def local_num_embeddings(self) -> int:
        """Number of rows owned by this rank."""
        return self.row_end - self.row_start

    @torch.no_grad()
    def load_rows(self, start: int, source: Tensor) -> None:
        """Load a slice of this rank's logical rows before constructing the optimizer."""
        if source.ndim != 2 or source.shape[1] != self.embedding_dim:
            raise ValueError(f"Expected rows of width {self.embedding_dim}, got {source.shape}.")
        end = start + source.shape[0]
        if start < 0 or end > self.local_num_embeddings:
            raise ValueError(f"Rows [{start}, {end}) exceed the local logical table.")
        if start == end:
            return
        if not is_mxfp8tensor(self.weight):
            # Includes CPU initialization before the deferred MXFP8 conversion.
            self.weight[start:end].copy_(source)
            return
        copy_rows(self.weight, start, source)
        initial = getattr(self, "_high_precision_init_val", None)
        if initial is not None:
            initial[start:end].copy_(source)

    def forward(self, local_row_ids: Tensor, packed: bool = False) -> Tensor:
        """Look up owner-local row IDs."""
        if is_mxfp8tensor(self.weight):
            rows = local_row_ids.reshape(-1)
            payload = gather_rows(self.weight, rows, self.local_num_embeddings)
            if packed:
                return payload
            return _MXFP8ReturnRows.apply(
                None,
                payload,
                None,
                None,
                rows,
                None,
                [rows.numel()],
                self.graph_row_writer,
                self.weight,
            ).view(*local_row_ids.shape, self.embedding_dim)
        weight = self.weight[: self.local_num_embeddings] if self.fp8_storage else self.weight
        if self.deterministic_mode or self.graph_row_writer is not None:
            return _DeterministicEmbedding.apply(weight, local_row_ids, self.graph_row_writer)
        return F.embedding(local_row_ids, weight)

    def _logical_weight(self, weight: Tensor) -> Tensor:
        if is_mxfp8tensor(weight):
            weight = dequantize_fp8_tensor(weight)
        return weight[: self.local_num_embeddings]

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        if self.fp8_storage:
            key = prefix + "weight"
            destination[key] = self._logical_weight(destination[key])

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        key = prefix + "weight"
        source = state_dict.get(key)
        pad = self.weight.shape[0] - self.local_num_embeddings
        if (
            self.fp8_storage
            and pad
            and isinstance(source, Tensor)
            and source.shape == (self.local_num_embeddings, self.embedding_dim)
        ):
            state_dict = {**state_dict, key: F.pad(source, (0, 0, 0, pad))}
        source = state_dict.get(key)
        if (
            is_mxfp8tensor(self.weight)
            and isinstance(source, Tensor)
            and source.shape == self.weight.shape
        ):
            # Keep TE storage and EP annotations when a caller requests assign=True.
            local_metadata = {**local_metadata, "assign_to_params_buffers": False}
            if getattr(self, "_high_precision_init_val", None) is not None:
                self._high_precision_init_val = source.detach().to(
                    device="cpu", dtype=self.weight.dtype, copy=True
                )
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def sharded_state_dict(
        self, prefix: str = "", sharded_offsets: tuple = (), metadata: Optional[dict] = None
    ) -> ShardedStateDict:
        """Represent this uneven EP row shard with its exact global logical shape."""
        del metadata
        prepend_axis_num = len(sharded_offsets)
        global_shape = [1] * prepend_axis_num + [self.global_num_embeddings, self.embedding_dim]
        global_offset = [0] * prepend_axis_num + [self.row_start, 0]
        for axis, rank_offset, axis_fragmentation in sharded_offsets:
            global_shape[axis] = axis_fragmentation
            global_offset[axis] = rank_offset

        replica_id = (0, get_pg_rank(self.tp_group), get_pg_rank(self.expt_dp_group))
        key = f"{prefix}weight"
        shard = ShardedTensor(
            key=key,
            data=None,
            dtype=self.weight.dtype,
            local_shape=(self.local_num_embeddings, self.embedding_dim),
            global_shape=tuple(global_shape),
            global_offset=tuple(global_offset),
            axis_fragmentations=None,
            replica_id=replica_id,
            prepend_axis_num=prepend_axis_num,
        )
        if not self.fp8_storage:
            return {key: replace(shard, data=self.weight)}

        @torch.no_grad()
        def build(key, data, replica_id, flattened_range):
            # Keep the factory linked to the physical parameter so the same transformation
            # applies to FP32 master weights and Adam moments. Checkpoints contain logical rows.
            logical = self._logical_weight(data)
            return [
                replace(
                    shard,
                    key=key,
                    data=logical,
                    dtype=logical.dtype,
                    replica_id=replica_id,
                    flattened_range=flattened_range,
                )
            ]

        def merge(parts):
            return F.pad(parts[0], (0, 0, 0, self.weight.shape[0] - self.local_num_embeddings))

        return {key: ShardedTensorFactory(key, self.weight, build, merge, replica_id)}


class EPShardedMultiTableEmbedding(MegatronModule):
    """Batch variable-size requests for multiple independently EP-sharded tables."""

    table_row_base: Tensor
    table_row_remainder: Tensor

    def __init__(
        self,
        config: TransformerConfig,
        table_sizes: tuple[int, ...],
        embedding_dim: int,
        init_method: Callable[[Tensor], None] | None,
        ep_group: ProcessGroup | None = None,
        tp_group: ProcessGroup | None = None,
        expt_dp_group: ProcessGroup | None = None,
        fp8_storage: bool = False,
    ) -> None:
        super().__init__(config=config)
        self.table_sizes = tuple(table_sizes)
        self.embedding_dim = embedding_dim
        self.ep_group = ep_group
        self.ep_size = get_pg_size(ep_group)
        self.tables = nn.ModuleList(
            [
                EPShardedEmbeddingTable(
                    config=config,
                    global_num_embeddings=table_size,
                    embedding_dim=embedding_dim,
                    init_method=init_method,
                    ep_group=ep_group,
                    tp_group=tp_group,
                    expt_dp_group=expt_dp_group,
                    fp8_storage=fp8_storage,
                )
                for table_size in self.table_sizes
            ]
        )

        # Per-table balanced-partition constants let forward resolve the owning EP rank of any
        # global row in closed form, without materializing per-request [N, ep_size] boundaries.
        device = cast(EPShardedEmbeddingTable, self.tables[0]).weight.device
        bases_and_remainders = [divmod(table_size, self.ep_size) for table_size in self.table_sizes]
        self.register_buffer(
            "table_row_base",
            torch.tensor(
                [base for base, _ in bases_and_remainders], dtype=torch.int64, device=device
            ),
            persistent=False,
        )
        self.register_buffer(
            "table_row_remainder",
            torch.tensor(
                [remainder for _, remainder in bases_and_remainders],
                dtype=torch.int64,
                device=device,
            ),
            persistent=False,
        )

    @property
    def local_parameter_count(self) -> int:
        """Local sparse parameter count."""
        return (
            sum(cast(EPShardedEmbeddingTable, table).local_num_embeddings for table in self.tables)
            * self.embedding_dim
        )

    @property
    def global_parameter_count(self) -> int:
        """Global logical sparse parameter count."""
        return sum(self.table_sizes) * self.embedding_dim

    def sharded_state_dict(
        self, prefix: str = "", sharded_offsets: tuple = (), metadata: Optional[dict] = None
    ) -> ShardedStateDict:
        """Preserve each table's irregular EP row metadata through the ModuleList container."""
        sharded_state_dict = {}
        for table_id, table in enumerate(self.tables):
            sharded_state_dict.update(
                cast(EPShardedEmbeddingTable, table).sharded_state_dict(
                    prefix=f"{prefix}tables.{table_id}.",
                    sharded_offsets=sharded_offsets,
                    metadata=metadata,
                )
            )
        return sharded_state_dict

    def _lookup_received_requests(self, requests: Tensor, table_counts: list[int], packed: bool):
        """Look up owner-local rows, grouping the received requests by table.

        ``table_counts`` comes from the request-count exchange, so no extra host
        synchronization is needed on the owner-side critical path.
        """
        order = torch.argsort(requests[:, 0], stable=True)
        sorted_rows = requests[:, 1].index_select(0, order)
        values = []
        start = 0
        for table, count in zip(self.tables, table_counts):
            ids = sorted_rows.narrow(0, start, count)
            values.append(table(ids, packed=True) if packed else table(ids))
            start += count
        values = torch.cat(values)
        output = torch.empty_like(values)
        output.index_copy_(0, order, values)
        return output, sorted_rows, order

    def forward(self, hash_ids: Tensor) -> Tensor:
        """Route global table rows to owners and restore token/head ordering.

        Args:
            hash_ids: Per-table row IDs with shape ``[..., num_tables]``.

        Returns:
            Retrieved embeddings with shape ``[..., num_tables, embedding_dim]``.
        """
        if hash_ids.shape[-1] != len(self.tables):
            raise ValueError(
                f"Expected {len(self.tables)} Engram hash heads, got {hash_ids.shape[-1]}."
            )
        original_shape = hash_ids.shape

        if self.ep_size == 1:
            # Per-table layout is statically known: no routing, sorting, or host sync needed.
            values = [
                table(hash_ids[..., table_id].reshape(-1).to(torch.int64))
                for table_id, table in enumerate(self.tables)
            ]
            return torch.stack(values, dim=-2).view(*original_shape, self.embedding_dim)

        rows = hash_ids.reshape(-1).to(torch.int64)
        table_ids = (
            torch.arange(len(self.tables), device=hash_ids.device, dtype=torch.int64)
            .view(*([1] * (hash_ids.ndim - 1)), -1)
            .expand(original_shape)
            .reshape(-1)
        )

        message = "engram.lookup.owner-map"
        nvtx_range_push(message)
        try:
            requests, owner_order, buckets = group_row_requests(self, rows, table_ids)
            # The fixed histogram avoids reading the bucket extrema on the host before NCCL.
            num_tables = len(self.tables)
            send_counts = buckets.new_zeros(self.ep_size * num_tables)
            send_counts.scatter_add_(0, buckets, torch.ones_like(buckets))
            recv_counts = torch.empty_like(send_counts)
        finally:
            nvtx_range_pop(message)

        message = "engram.lookup.count-a2a"
        nvtx_range_push(message)
        try:
            torch.distributed.all_to_all_single(recv_counts, send_counts, group=self.ep_group)
        finally:
            nvtx_range_pop(message)
        sent, received = torch.stack((send_counts, recv_counts)).tolist()
        peer_slices = [
            slice(peer * num_tables, (peer + 1) * num_tables) for peer in range(self.ep_size)
        ]
        send_splits = [sum(sent[peer]) for peer in peer_slices]
        recv_splits = [sum(received[peer]) for peer in peer_slices]
        table_counts = [
            sum(received[peer * num_tables + table] for peer in range(self.ep_size))
            for table in range(num_tables)
        ]

        received_requests = requests.new_empty((sum(recv_splits), 2))
        message = "engram.lookup.request-a2a"
        nvtx_range_push(message)
        try:
            torch.distributed.all_to_all_single(
                received_requests,
                requests.contiguous(),
                output_split_sizes=recv_splits,
                input_split_sizes=send_splits,
                group=self.ep_group,
            )
        finally:
            nvtx_range_pop(message)

        message = "engram.lookup.local-embedding"
        nvtx_range_push(message)
        try:
            packed = is_mxfp8tensor(self.tables[0].weight)
            owner_embeddings, sorted_rows, order = self._lookup_received_requests(
                received_requests, table_counts, packed
            )
        finally:
            nvtx_range_pop(message)
        if packed:
            sorted_embeddings = _MXFP8ReturnRows.apply(
                self.ep_group,
                owner_embeddings,
                send_splits,
                recv_splits,
                sorted_rows,
                order,
                table_counts,
                None,
                *(table.weight for table in self.tables),
            )
        else:
            sorted_embeddings = _DifferentiableEngramAllToAll.apply(
                self.ep_group, owner_embeddings, send_splits, recv_splits
            )
        output = torch.empty_like(sorted_embeddings)
        output.index_copy_(0, owner_order, sorted_embeddings)
        return output.view(*original_shape, self.embedding_dim)
