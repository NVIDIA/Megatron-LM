# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Reusable context-parallel schedules for one shared-prefix rollout pack."""

from collections.abc import Iterable
from dataclasses import dataclass, replace

import torch
from torch import Tensor
from torch.distributed import ProcessGroup

from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.tensor_parallel.mappings import all_to_all

from .shared_prefix import SharedPrefixPlan, SharedPrefixShard


@dataclass(frozen=True)
class _RowExchange:
    """The receive table is [owned rows, remote rows in ascending physical order]."""

    owned: int
    send: Tensor
    send_counts: tuple[int, ...]
    receive_counts: tuple[int, ...]
    enabled: bool

    def gather(self, local: Tensor, group: ProcessGroup) -> Tensor:
        """Send each owned row at most once to each consumer.

        In backward, all_to_all reverses the split sizes and index_select adds
        the adjoints from all consumers. Even ranks with zero splits participate.
        As elsewhere in CSA, bit-exact CUDA accumulation is not guaranteed.
        """
        if self.owned != local.size(0):
            raise ValueError("Unexpected number of owned rows.")
        if not self.enabled:
            return local
        remote = all_to_all(
            group,
            local.index_select(0, self.send),
            list(self.receive_counts),
            list(self.send_counts),
        )
        return torch.cat((local, remote))

    def to(self, device: torch.device | str) -> "_RowExchange":
        return replace(self, send=self.send.to(device))


def _schedule(
    rank: int, local_rows: int, owned: Tensor, requests: list[Tensor]
) -> tuple[_RowExchange, Tensor]:
    """Create one rank's send indices and global-to-receive map on the host."""
    sends, receives = [], []
    enabled = False
    for peer, rows in enumerate(requests):
        owners = rows // local_rows
        enabled |= bool((owners != peer).any())
        send = rows[owners == rank] if peer != rank else rows[:0]
        sends.append(torch.searchsorted(owned, send))
        if peer != rank:
            receives.append(requests[rank][requests[rank] // local_rows == peer])
        else:
            receives.append(rows[:0])
    exchange = _RowExchange(
        owned.numel(),
        torch.cat(sends),
        tuple(t.numel() for t in sends),
        tuple(t.numel() for t in receives),
        enabled,
    )
    table = torch.cat([owned, *receives])
    # The extra sentinel makes the input's -1 padding map to -1 as well.
    lookup = torch.full((len(requests) * local_rows + 1,), -1, dtype=torch.long, device="cpu")
    lookup[table] = torch.arange(table.numel(), device="cpu")
    return exchange, lookup


@dataclass(frozen=True)
class SharedPrefixContext:
    """Per-pack metadata. Build once on the CPU and reuse across equal-ratio layers."""

    rank: int
    size: int
    ratio: int
    shard: SharedPrefixShard
    window: Tensor
    compressor_rows: Tensor
    compressed_lookup: Tensor
    kv: _RowExchange
    hidden: _RowExchange
    compressed: _RowExchange
    cu_groups: Tensor
    max_position: int
    has_groups: bool

    def to(self, device: torch.device | str) -> "SharedPrefixContext":
        """Transfer indices alongside the local microbatch, outside the layer loop."""
        return replace(
            self,
            shard=self.shard.to(device),
            window=self.window.to(device),
            compressor_rows=self.compressor_rows.to(device),
            compressed_lookup=self.compressed_lookup.to(device),
            kv=self.kv.to(device),
            hidden=self.hidden.to(device),
            compressed=self.compressed.to(device),
            cu_groups=self.cu_groups.to(device),
        )

    def indices(self, start: int, stop: int, offset: int) -> Tensor:
        """Translate path-local group IDs after appending compressed KV to the window table."""
        visible = self.shard.visible_chunk(start, stop)
        slots = self.compressed_lookup[visible]
        compressed = torch.where(slots < 0, -1, slots + offset)
        return torch.cat((self.window[start:stop], compressed), dim=1).unsqueeze(0).int()


def build_shared_prefix_context(
    plan: SharedPrefixPlan, rank: int, *, window_size: int, ratio: int
) -> SharedPrefixContext:
    """Derive variable CP splits without exchanging metadata in the forward pass.

    All ranks must consume the same host plan. Use separate row sets for
    window KV, raw compressor inputs and completed entries. In particular,
    a remote window does not require shipping a full hidden state.
    """
    shard = plan.local(rank, window_size=window_size, ratio=ratio)
    windows, groups, entries = [], [], []
    for peer in range(plan.cp_size):
        other = shard if peer == rank else plan.local(peer, window_size=window_size, ratio=ratio)
        windows.append(other.needed_window)
        groups.append(other.compressor_rows.unique(sorted=True))
        entries.append(other.needed_entries)
    n = plan.local_rows
    owned = torch.arange(rank * n, (rank + 1) * n, device="cpu")
    kv, window_lookup = _schedule(rank, n, owned, windows)
    hidden, hidden_lookup = _schedule(rank, n, owned, groups)
    compressed, compressed_lookup = _schedule(rank, n, shard.entries, entries)
    return SharedPrefixContext(
        rank,
        plan.cp_size,
        ratio,
        shard,
        window_lookup[shard.window],
        hidden_lookup[shard.compressor_rows],
        compressed_lookup,
        kv,
        hidden,
        compressed,
        torch.tensor([0, max(1, shard.compressor_rows.size(0))], dtype=torch.int32, device="cpu"),
        int(plan.positions.max()) + 1,
        any(rows.numel() for rows in entries),
    )


@dataclass(kw_only=True)
class SharedPrefixPackedSeqParams(PackedSeqParams):
    """A single-fork pack passed through HybridModel's packed_seq_params argument.

    Physical activations retain a singleton batch dimension. There is no flat
    cu_seqlens representation of this layout. The same host plan supplies the
    RoPE positions and every layer's attention context.
    """

    contexts: dict[int, SharedPrefixContext]
    positions: Tensor

    def rotary_embedding(self, rotary: torch.nn.Module) -> Tensor:
        """Select the original trajectory positions, before any CP slicing."""
        table = rotary(self.max_seqlen_q, packed_seq=True)
        freqs = table[0] if isinstance(table, tuple) else table
        return freqs.index_select(0, self.positions)


def build_shared_prefix_params(
    plan: SharedPrefixPlan,
    rank: int,
    *,
    ratios: Iterable[int],
    window_size: int,
    device: torch.device | str,
) -> SharedPrefixPackedSeqParams:
    """Prepare one static CP rank's microbatch for a dense DSv4 decoder.

    Use contiguous CP partitions, RoPE, and zero dropout. Pack model inputs
    before the embedding layer. Keep labels and loss weights per trajectory,
    selecting owned logits with plan.logical_to_physical after the decoder.
    """
    contexts = {
        ratio: build_shared_prefix_context(plan, rank, window_size=window_size, ratio=ratio).to(
            device
        )
        for ratio in dict.fromkeys(ratios)
    }
    if not contexts:
        raise ValueError("At least one DSv4 compression ratio is required.")
    first = next(iter(contexts.values()))
    return SharedPrefixPackedSeqParams(
        qkv_format="sbhd",
        cp_partition_mode="contiguous",
        max_seqlen_q=first.max_position,
        max_seqlen_kv=first.max_position,
        contexts=contexts,
        positions=first.shard.positions.clamp_min(0),
    )
