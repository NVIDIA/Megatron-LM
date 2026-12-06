# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""DSA-over-GQA K/V cache in host memory, with per-request GPU hot buffers for decode.

Placement (one CUDA VA range, built with the driver's VMM API in ``host_memory``):

- The K/V pool (the context's ``memory_buffer``, ``[2, layers, blocks, block_size, 1, head_dim]``)
  is host memory on the GPU's own NUMA node (``cuMemCreate`` with ``HOST_NUMA``, 2 MiB pages),
  mapped for device access, so every existing writer (the K/V append) and reader works unchanged,
  over NVLink-C2C.
- Behind the pool, in HBM, sit the hot buffers (``C`` rows per hot slot and layer) and a prefill
  staging area (one layer's worth), mapped so that a hot or staging row has the same slot id in
  its layer's K and V views. Index keys and recurrent state stay in their own GPU allocations.

Decode-path rows (``dsa_gqa_flashinfer._decode_attention``): after the indexer's top-k,
``plan_and_gather`` runs the ``plan`` kernel (union + dedup of a request's rows, invalidation of
rewritten positions, lookup, deterministic LRU victims, miss list, remap into trtllm-gen's slot
table) and the ``gather`` copy of the misses, then trtllm-gen token-sparse attention reads the
hot rows. Shapes are fixed by the padded batch and counts live on the device, so the path runs
inside CUDA graphs.

Prefill tiles (``_union_core_attention``): the FA4 union core reads its groups' unions through a
page table that maps the step's prefill requests to the HBM staging area. ``stage_union`` copies
only the staging rows the unions reference (the rows a group selected), not the requests' whole
histories; a request that does not fit the staging area is read from the pool directly.

Hot slots belong to active requests: a request gets one when it is first scheduled and gives it
back when it is paused, finishes or is evicted. Requests without one (more active requests than
hot slots, dummy requests) read the pool directly, which is exact, only slower.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from . import dsa_kv_offload_kernels as kernels
from . import host_memory

logger = logging.getLogger(__name__)

_GB = 1024**3
_HOST_CHUNK = 16 << 30
_MAX_HOT_ROWS = 16384


def align_pool_blocks(num_blocks: int, num_layers: int, block_size: int, row_bytes: int) -> int:
    """The largest block count <= ``num_blocks`` whose per-half pool (``num_layers * blocks *
    block_size`` rows) is a whole number of 2 MiB pages (the VMM mapping granularity)."""
    granule = 2 << 20
    per_block = num_layers * block_size * row_bytes
    step = granule // math.gcd(granule, per_block)
    return num_blocks // step * step


@dataclass(frozen=True)
class DSAKVOffloadLayout:
    """Static sizes of an offload, derived from the inference config (``from_config``)."""

    hot_slots: int
    hot_rows: List[int]  # per attention layer
    stage_tokens: int
    max_context: int  # position-map length per (hot slot, layer)
    row_bytes: int
    num_layers: int

    @property
    def hbm_bytes(self) -> int:
        """HBM of hot rows, staging, position maps and per-slot tags/last-use (K and V rows)."""
        rows = self.hot_slots * sum(self.hot_rows) + self.stage_tokens
        maps = 2 * self.num_layers * self.hot_slots * self.max_context
        maps += 8 * self.hot_slots * -(-self.max_context // 32)  # plan scratch
        tags = 8 * self.hot_slots * sum(self.hot_rows)
        stamps = 4 * self.stage_tokens
        return 2 * rows * self.row_bytes + maps + tags + stamps

    @classmethod
    def from_config(
        cls,
        cfg,
        *,
        num_layers: int,
        index_topk: int,
        row_bytes: int,
        max_requests: int,
        max_tokens: int,
        lookahead: int,
    ) -> "DSAKVOffloadLayout":
        """Sizes for ``cfg`` (an ``InferenceConfig``) and a context's static bounds."""
        hot_rows = [
            index_topk
            * (
                cfg.dsa_kv_offload_hot_multiplier_first
                if layer < cfg.dsa_kv_offload_first_layers
                else cfg.dsa_kv_offload_hot_multiplier
            )
            for layer in range(num_layers)
        ]
        stage = cfg.dsa_kv_offload_stage_tokens
        if stage is None:
            # A full-length prefill history plus every request's partial last block.
            stage = cfg.max_sequence_length + lookahead + max_tokens
            stage += max_requests * cfg.block_size_tokens
        hot_slots = cfg.dsa_kv_offload_hot_slots or max_requests
        return cls(
            hot_slots=min(hot_slots, max_requests),
            hot_rows=hot_rows,
            stage_tokens=stage,
            max_context=cfg.max_sequence_length + lookahead + cfg.block_size_tokens,
            row_bytes=row_bytes,
            num_layers=num_layers,
        )


class DSAKVOffload:
    """Host K/V pool + GPU hot buffers + prefill staging of one dynamic inference context.

    Args:
        num_layers: Attention layer planes of the KV cache (including an MTP plane).
        num_blocks: KV blocks (the allocator's pool, including its dummy block); must be
            ``align_pool_blocks``-aligned.
        block_size: Tokens per KV block.
        head_dim: K/V head dim (one KV head per rank).
        dtype: K/V dtype.
        hot_slots: Requests that can hold hot buffers at once.
        hot_rows: Hot rows ``C`` per (request, layer), one entry per layer.
        index_topk: Keys each row selects (a power of two).
        decode_tokens: Most decode-path rows per request (1 + speculative tokens).
        max_context: Bound on positions (the position-map length).
        stage_blocks: KV blocks of the prefill staging area.
        max_requests: Block-table rows of a step.
        max_decode_rows: Decode-path rows of a step or MTP forward.
        page_table_columns: Columns of FlashInfer's page table.
        max_kv_blocks: Columns of the KV block table.
        max_misses: Misses filled per (request, layer) and forward (None: all).
        gather_sms: Programs (one per SM) of the gather and staging copies.
        side_stream_sms: 0 same stream; > 0 green-context side stream; -1 priority side stream.
        numa: Host NUMA node of the pool (None: the GPU's own).
    """

    def __init__(
        self,
        *,
        num_layers: int,
        num_blocks: int,
        block_size: int,
        head_dim: int,
        dtype: torch.dtype,
        hot_slots: int,
        hot_rows: Sequence[int],
        index_topk: int,
        decode_tokens: int,
        max_context: int,
        stage_blocks: int,
        max_requests: int,
        max_decode_rows: int,
        page_table_columns: int,
        max_kv_blocks: int,
        max_misses: Optional[int] = None,
        gather_sms: int = 16,
        side_stream_sms: int = 0,
        numa: Optional[int] = None,
    ):
        device = torch.device("cuda", torch.cuda.current_device())
        self.device = device
        self.num_layers, self.num_blocks, self.block_size = num_layers, num_blocks, block_size
        self.head_dim, self.dtype = head_dim, dtype
        self.row_bytes = head_dim * torch.tensor([], dtype=dtype).element_size()
        self.hot_slots, self.index_topk, self.decode_tokens = hot_slots, index_topk, decode_tokens
        self.hot_rows = [int(c) for c in hot_rows]
        if len(self.hot_rows) != num_layers:
            raise ValueError("DSA K/V offload needs one hot-row count per attention layer.")
        if index_topk & (index_topk - 1):
            raise ValueError(f"DSA K/V offload needs a power-of-two top-k, got {index_topk}.")
        for c in self.hot_rows:
            if c < decode_tokens * index_topk:
                raise ValueError(
                    f"DSA K/V offload hot buffers need at least (1 + k) * top-k = "
                    f"{decode_tokens * index_topk} rows so a forward's union always fits, got {c}."
                )
            if c > _MAX_HOT_ROWS:
                raise ValueError(
                    f"DSA K/V offload hot buffers hold at most {_MAX_HOT_ROWS} rows (int16 "
                    f"position map), got {c}."
                )
        self.max_context = max_context
        self.stage_blocks = stage_blocks
        self.max_requests, self.max_decode_rows = max_requests, max_decode_rows
        self.max_misses = max_misses if max_misses is not None else decode_tokens * index_topk
        self.gather_sms = gather_sms

        # ---- the VA range: [K pool | V pool | K hot + stage | gap | V hot + stage]
        self.numa = host_memory.host_numa_id(device.index) if numa is None else numa
        if self.numa < 0:
            raise host_memory.HostMemoryError(
                f"GPU {device.index} reports no host NUMA node; the DSA K/V offload needs a "
                "coherent CPU-GPU system (Grace Blackwell)."
            )
        granule = host_memory.granularity(self.numa, device.index)
        self.pool_rows = num_layers * num_blocks * block_size  # P: one of K or V
        pool_bytes = self.pool_rows * self.row_bytes
        if pool_bytes % granule:
            raise ValueError("DSA K/V offload pool is not page-aligned; use align_pool_blocks.")
        self.hot_offsets: List[int] = []
        offset = 0
        for c in self.hot_rows:
            self.hot_offsets.append(offset)
            offset += hot_slots * c
        self.stage_offset = offset
        self.stage_rows = stage_blocks * block_size
        extra_rows = offset + self.stage_rows
        extra_bytes = -(-extra_rows * self.row_bytes // granule) * granule
        self.extra_rows = extra_bytes // self.row_bytes
        if 3 * self.pool_rows + self.extra_rows >= 2**31:
            raise ValueError("DSA K/V offload pool exceeds the int32 slot range (~350 GB).")
        if self.extra_rows > self.pool_rows:
            raise ValueError(
                "DSA K/V offload hot buffers and staging exceed the host pool; lower the hot "
                "buffer multiples, hot slots or stage tokens, or raise the host pool."
            )
        self._pool_bytes, self._extra_bytes = pool_bytes, extra_bytes
        total_bytes = 3 * pool_bytes + extra_bytes
        self._range = host_memory.reserve(total_bytes, granule, device.index)
        self._host_mapped = self._device_mapped = False
        try:
            self._map_host()
            self._map_device()
        except Exception:
            self._range.release()
            raise
        self.base = self._range.base
        flat = host_memory.byte_view(self.base, total_bytes, device.index).view(dtype)
        rows = flat.view(-1, 1, 1, head_dim)
        P, E, NB = self.pool_rows, self.extra_rows, num_blocks * block_size
        self.memory_buffer = flat[: 2 * P * head_dim].view(
            2, num_layers, num_blocks, block_size, 1, head_dim
        )
        # Per layer: K and V views from the layer's pool base to the end of its hot/staging rows.
        self.key_rows = [rows[l * NB : 2 * P + E] for l in range(num_layers)]
        self.value_rows = [rows[P + l * NB : 3 * P + E] for l in range(num_layers)]
        self.hot_base = [2 * P + self.hot_offsets[l] - l * NB for l in range(num_layers)]
        self.stage_key_rows = rows[
            2 * P + self.stage_offset : 2 * P + self.stage_offset + max(self.stage_rows, 1)
        ]
        self.stage_value_rows = rows[
            3 * P + self.stage_offset : 3 * P + self.stage_offset + max(self.stage_rows, 1)
        ]
        self.host_bytes = 2 * pool_bytes
        self.hbm_bytes = 2 * extra_bytes

        # ---- hot-buffer state
        i32 = dict(dtype=torch.int32, device=device)
        self.tags = [torch.full((hot_slots, c), -1, **i32) for c in self.hot_rows]
        self.last_use = [torch.full((hot_slots, c), -1, **i32) for c in self.hot_rows]
        self.map = torch.full(
            (num_layers, hot_slots, max_context), -1, dtype=torch.int16, device=device
        )
        self.steps = torch.zeros(num_layers, **i32)
        self.miss_count = torch.zeros(num_layers, **i32)
        cap = max_decode_rows * index_topk
        self.miss_src = torch.zeros(cap, **i32)
        self.miss_dst = torch.zeros(cap, **i32)
        self.slot_tables = torch.full((max_decode_rows, 2, index_topk), -1, **i32)
        self.lengths = torch.zeros(max_decode_rows, **i32)
        self._victims = torch.zeros(max_requests, 1 << (max(self.hot_rows) - 1).bit_length(), **i32)
        # Plan scratch per hot slot: the misses' position bitmap (zero between calls) and its
        # per-word prefix counts.
        words = -(-max_context // 32)
        self._miss_bits = torch.zeros(hot_slots, words, **i32)
        self._miss_prefix = torch.zeros(hot_slots, words, **i32)
        # Cumulative per layer: union rows, hits, misses, overflow (int64, on the device).
        self.stats = torch.zeros(num_layers, 4, dtype=torch.int64, device=device)
        self.hot_slot_rows = torch.full((max_requests,), -1, **i32)
        self._hot_slot_rows_cpu = torch.full(
            (max_requests,), -1, dtype=torch.int32, pin_memory=True
        )
        self._free_slots = list(range(hot_slots - 1, -1, -1))
        self._slot_of_request: Dict[int, int] = {}
        self._pending_resets: List[int] = []
        self._hot_slot_rows_saved = torch.full((max_requests,), -1, **i32)
        self._hot_slots_enabled = True
        self.slotless_steps = 0  # request-steps that read the pool for lack of a hot slot

        # ---- prefill staging
        n = max(stage_blocks, 1)
        self.stage_req = torch.zeros(n, **i32)
        self.stage_blk = torch.zeros(n, **i32)
        self.stage_count = torch.zeros(1, **i32)
        self._stage_cpu = torch.zeros(2 * n + 1, dtype=torch.int32, pin_memory=True)
        self.stage_block_table = torch.zeros(max_requests, max_kv_blocks, **i32)
        self._stage_block_table_cpu = torch.zeros(
            max_requests, max_kv_blocks, dtype=torch.int32, pin_memory=True
        )
        self.stage_page_table = torch.zeros(max_requests, page_table_columns, **i32)
        self.staged = torch.zeros(max_requests, 1, dtype=torch.bool, device=device)
        self._staged_cpu = torch.zeros(max_requests, 1, dtype=torch.bool, pin_memory=True)
        self.core_page_table = torch.zeros(max_requests, page_table_columns, **i32)
        self.stage_stamps = torch.zeros(max(self.stage_rows, 1), **i32)
        self.stage_counter = torch.zeros(1, **i32)
        # Rows staged by the copies (device, int64): what the union core read from staging.
        self.staged_rows = torch.zeros(1, dtype=torch.int64, device=device)
        self._warned_stage = False
        self.unstaged_requests_total = 0
        self.history_rows_total = 0  # whole-history rows of staged forwards (per layer)
        self._stage_rows_planned = 0  # block-table rows staged this forward (0: no tiles)
        self._step_block_table: Optional[torch.Tensor] = None
        self.stage_tokens_peak = 0

        # ---- engine-level counters (CPU)
        self.paused_resumed = 0  # paused requests resumed with their K/V kept in the host pool
        # Device counters (union, hits, misses, overflow, staged rows) are read for telemetry
        # through a pinned buffer, one read behind, without synchronizing the step.
        self._counters = torch.zeros(5, dtype=torch.int64, device=device)
        self._counters_host = torch.zeros(5, dtype=torch.int64, pin_memory=True)
        self._counters_event: Optional[torch.cuda.Event] = None
        self._counters_seen = [0] * 5

        # ---- where plan/gather run
        self.side_mode = "same stream"
        self._side_stream = None
        if side_stream_sms > 0:
            try:
                from torch.cuda.green_contexts import GreenContext

                self._green = GreenContext.create(num_sms=side_stream_sms, device_id=device.index)
                self._side_stream = self._green.Stream()
                self.side_mode = f"green context ({side_stream_sms} SMs)"
            except Exception as e:  # pylint: disable=broad-except
                logger.warning(f"DSA K/V offload: no green context ({e}); using a priority stream.")
                side_stream_sms = -1
        if side_stream_sms < 0:
            _, high = torch.cuda.Stream.priority_range()
            self._side_stream = torch.cuda.Stream(priority=high)
            self.side_mode = "high-priority side stream"
        self.warmup()
        logger.info(
            f"DSA K/V offload: host pool {self.host_bytes / _GB:.1f} GiB on NUMA {self.numa}, "
            f"HBM hot+staging {self.hbm_bytes / _GB:.2f} GiB ({hot_slots} hot slots), map "
            f"{self.map.numel() * 2 / _GB:.2f} GiB, hot rows {self.hot_rows}, "
            f"stage {stage_blocks} blocks, plan/gather on {self.side_mode}"
        )

    def warmup(self) -> None:
        """Compile every kernel for every layer's buffers now (Triton compiles lazily: the first
        call of each variant would otherwise stall a serving step), leaving all state as it was."""
        dev = self.device
        rows, k = self.decode_tokens, self.index_topk
        plan = _WarmupPlan(
            decode_rows=rows,
            decode_requests=torch.zeros(rows, dtype=torch.int32, device=dev),
            decode_lengths=torch.zeros(rows, dtype=torch.int32, device=dev),  # no live rows
            page_table=torch.zeros(1, 64, dtype=torch.int32, device=dev),
        )
        sel = torch.full((rows, k), -1, dtype=torch.int32, device=dev)
        unions = torch.zeros(1, 128, dtype=torch.int32, device=dev)
        sizes = torch.zeros(1, dtype=torch.int32, device=dev)
        table = torch.zeros(1, 1, dtype=torch.int32, device=dev)
        self._step_block_table = table
        for layer in range(self.num_layers):
            self.plan_and_gather(layer, sel, plan)  # count 0: the gather copies nothing
            self.stage_union(layer, unions, sizes)  # stage count 0: nothing staged
            self.stage_all(layer)
        torch.cuda.synchronize(dev)
        self.steps.zero_()
        self.miss_count.zero_()
        self.stage_counter.zero_()
        self.stats.zero_()
        self.staged_rows.zero_()
        self._step_block_table = None

    # ------------------------------------------------------------------------------ memory
    def _map_host(self) -> None:
        self._range.map("host", 0, 2 * self._pool_bytes, True, self.numa, _HOST_CHUNK)
        self._host_mapped = True

    def _map_device(self) -> None:
        if self._extra_bytes:
            dev = self.device.index
            self._range.map(
                "hot_k", 2 * self._pool_bytes, self._extra_bytes, False, dev, _HOST_CHUNK
            )
            self._range.map(
                "hot_v", 3 * self._pool_bytes, self._extra_bytes, False, dev, _HOST_CHUNK
            )
        self._device_mapped = True

    def suspend(self, release_host: bool) -> None:
        """Give back the HBM of the hot buffers and staging area (and, with ``release_host``, the
        host pool), keeping the address range so captured CUDA graphs stay valid. Every hot row
        is dropped; ``resume`` maps fresh memory at the same addresses."""
        torch.cuda.synchronize(self.device)
        if self._device_mapped:
            self._range.unmap("hot_k")
            self._range.unmap("hot_v")
            self._device_mapped = False
        if release_host and self._host_mapped:
            self._range.unmap("host")
            self._host_mapped = False
        self.invalidate_all()

    def resume(self) -> None:
        """Map back what ``suspend`` released (the host pool's old contents are gone if it was
        released, which only RECOMPUTE allows)."""
        if not self._host_mapped:
            self._map_host()
        if not self._device_mapped:
            self._map_device()
        self.stage_stamps.zero_()
        self.stage_counter.zero_()

    @property
    def host_mapped(self) -> bool:
        """Whether the host pool is currently backed by memory."""
        return self._host_mapped

    def close(self) -> None:
        """Unmap and release the VA range (the context's memory_buffer becomes invalid)."""
        if getattr(self, "_range", None) is not None and self._range.base:
            torch.cuda.synchronize(self.device)
            self._range.release()

    def __del__(self):
        try:
            self.close()
        except Exception:  # pylint: disable=broad-except
            pass

    def layer_of(self, key_cache: torch.Tensor) -> int:
        """The layer plane of a pool K view (``memory_buffer[0, layer]``)."""
        offset = key_cache.data_ptr() - self.base
        layer, rem = divmod(offset, self.num_blocks * self.block_size * self.row_bytes)
        assert rem == 0 and 0 <= layer < self.num_layers, "not a K view of the offload pool"
        return layer

    # ---------------------------------------------------------------------- request lifecycle
    def release_requests(self, request_ids: Sequence[int]) -> None:
        """Free the hot slots of finished, evicted or paused requests."""
        for rid in request_ids:
            slot = self._slot_of_request.pop(int(rid), None)
            if slot is not None:
                self._free_slots.append(slot)

    def reset(self) -> None:
        """Free every hot slot (context reset)."""
        self._slot_of_request.clear()
        self._free_slots = list(range(self.hot_slots - 1, -1, -1))
        self._pending_resets = list(range(self.hot_slots))
        self._stage_rows_planned = 0

    def invalidate_all(self) -> None:
        """Drop every hot row (e.g. after the pool's contents changed outside the step path)."""
        self._pending_resets = list(range(self.hot_slots))

    @property
    def requests_with_hot_slots(self) -> int:
        """Requests currently holding a hot slot."""
        return len(self._slot_of_request)

    # ----------------------------------------------------------------------- per step (CPU)
    def update_hot_slots(self, request_ids: Sequence[int], padded_requests: int) -> None:
        """Stage the hot slot of each block-table row of a step.

        ``request_ids`` are the step's active requests in block-table order (empty for dummy
        steps, whose rows then read the pool). Requests that hold a slot but are no longer active
        (paused) give it back; active requests without one take a free slot (cold), or read the
        pool directly when none is left."""
        active = [int(r) for r in request_ids]
        if self._slot_of_request:
            keep = set(active)
            idle = [rid for rid in self._slot_of_request if rid not in keep]
            if idle:
                self.release_requests(idle)
        slots = self._hot_slot_rows_cpu
        slots[: max(padded_requests, len(active))].fill_(-1)
        for i, rid in enumerate(active):
            slot = self._slot_of_request.get(rid)
            if slot is None and self._free_slots:
                slot = self._free_slots.pop()
                self._slot_of_request[rid] = slot
                self._pending_resets.append(slot)
            if slot is None:
                self.slotless_steps += 1
                continue
            slots[i] = slot

    def update_stage(
        self, kv_lengths: Sequence[int], prefill_requests: np.ndarray, padded_requests: int
    ) -> None:
        """Plan the staging of a forward's prefill requests (their block-table rows): the union
        core reads them through staging pages. Requests are staged in order while the staging
        area has room; the union core reads any request that did not fit from the pool directly
        (exact, but much slower attention for that request)."""
        self._stage_rows_planned = 0
        if len(prefill_requests) == 0:
            return
        requests = np.asarray(prefill_requests, dtype=np.int64)
        kv = np.asarray(kv_lengths, dtype=np.int64)[requests]
        nblocks = -(-kv // self.block_size)
        fits = np.cumsum(nblocks) <= self.stage_blocks
        if not fits.all():
            self.unstaged_requests_total += int((~fits).sum())
            if not self._warned_stage:
                logger.warning(
                    f"DSA K/V offload: a step's prefill history needs {int(nblocks.sum())} staging "
                    f"blocks, more than the {self.stage_blocks} configured; the rest is read from "
                    "host memory (raise --inference-dsa-kv-offload-stage-tokens)."
                )
                self._warned_stage = True
        requests, kv, nblocks = requests[fits], kv[fits], nblocks[fits]
        total = int(nblocks.sum())
        self.stage_tokens_peak = max(self.stage_tokens_peak, int(kv.sum()))
        self.history_rows_total += int(kv.sum())
        starts = np.cumsum(nblocks) - nblocks
        cpu = self._stage_cpu.numpy()
        n = max(self.stage_blocks, 1)
        cpu[:total] = np.repeat(requests, nblocks)
        cpu[n : n + total] = np.arange(total) - np.repeat(starts, nblocks)
        cpu[2 * n] = total
        table = self._stage_block_table_cpu.numpy()
        staged = self._staged_cpu.numpy()
        staged[:padded_requests] = 0
        for r, s0, k in zip(requests, starts, nblocks):
            table[r, :k] = np.arange(s0, s0 + k)
            staged[r] = 1
        self._stage_rows_planned = padded_requests

    def transfer_hot_slots(self, non_blocking: bool) -> None:
        """Apply pending hot-slot resets and copy the step's hot slots (outside CUDA graphs)."""
        if self._pending_resets:
            # Through (cached, stream-tracked) pinned memory: a device tensor built from a list
            # would copy synchronously.
            idx = torch.tensor(self._pending_resets, dtype=torch.long).pin_memory()
            idx = idx.to(self.device, non_blocking=True)
            for l in range(self.num_layers):
                self.tags[l].index_fill_(0, idx, -1)
                self.last_use[l].index_fill_(0, idx, -1)
            self.map.index_fill_(1, idx, -1)
            self._pending_resets = []
        self.hot_slot_rows.copy_(self._hot_slot_rows_cpu, non_blocking=non_blocking)
        self._hot_slots_enabled = True

    def use_hot_slots(self, enabled: bool) -> None:
        """Turn the step's hot slots off (every row reads the pool directly) for forwards whose
        block-table rows are not the step's active requests, and back on."""
        if enabled == self._hot_slots_enabled:
            return
        if enabled:
            self.hot_slot_rows.copy_(self._hot_slot_rows_saved)
        else:
            self._hot_slot_rows_saved.copy_(self.hot_slot_rows)
            self.hot_slot_rows.fill_(-1)
        self._hot_slots_enabled = enabled

    def transfer_stage(self, block_table: torch.Tensor, non_blocking: bool) -> None:
        """Copy a forward's staging plan to the GPU (outside CUDA graphs)."""
        self._step_block_table = block_table
        if self._stage_rows_planned:
            n = max(self.stage_blocks, 1)
            cpu = self._stage_cpu
            self.stage_req.copy_(cpu[:n], non_blocking=non_blocking)
            self.stage_blk.copy_(cpu[n : 2 * n], non_blocking=non_blocking)
            self.stage_count.copy_(cpu[2 * n : 2 * n + 1], non_blocking=non_blocking)
            rows = self._stage_rows_planned
            self.stage_block_table[:rows].copy_(
                self._stage_block_table_cpu[:rows], non_blocking=non_blocking
            )
            from megatron.core.inference.contexts.attention_context.dsa_flashinfer_plan import (
                fill_page_table,
            )

            fill_page_table(self.stage_block_table[:rows], self.block_size, self.stage_page_table)
            self.staged[:rows].copy_(self._staged_cpu[:rows], non_blocking=non_blocking)
        else:
            self.stage_count.zero_()

    def snapshot_stage(self):
        """Opaque copy of the staged prefill plan (see ``FlashInferDSAMetadata.snapshot``)."""
        return (
            self.stage_req.clone(),
            self.stage_blk.clone(),
            self.stage_count.clone(),
            self.stage_page_table.clone(),
            self.staged.clone(),
            self._step_block_table,
            self._stage_rows_planned,
        )

    def restore_stage(self, state) -> None:
        """Put back a staged prefill plan saved by ``snapshot_stage``."""
        req, blk, count, pages, staged, table, rows = state
        self.stage_req.copy_(req)
        self.stage_blk.copy_(blk)
        self.stage_count.copy_(count)
        self.stage_page_table.copy_(pages)
        self.staged.copy_(staged)
        self._step_block_table, self._stage_rows_planned = table, rows

    # --------------------------------------------------------------------- per layer (GPU)
    def _side(self):
        if self._side_stream is None:
            return _NullStream()
        return _SideStream(self._side_stream)

    def plan_and_gather(self, layer: int, topk: torch.Tensor, plan):
        """Hot-buffer plan + host->HBM gather for the decode-path rows of ``plan`` at ``layer``.

        Returns:
            (slot tables ``[rows, 2, K]``, lengths ``[rows]``) for trtllm-gen over the layer's
            ``key_value_rows`` views.
        """
        rows = plan.decode_rows
        assert rows <= self.max_decode_rows
        if topk.dtype != torch.int32 or not topk.is_contiguous():
            topk = topk.to(torch.int32).contiguous()
        with self._side():
            kernels.bump(self.steps[layer : layer + 1], self.miss_count[layer : layer + 1])
            kernels.plan(
                topk,
                plan.decode_requests,
                plan.decode_lengths,
                self.hot_slot_rows,
                plan.page_table,
                self.tags[layer],
                self.last_use[layer],
                self.map[layer],
                self.steps[layer : layer + 1],
                self.miss_src,
                self.miss_dst,
                self.miss_count[layer : layer + 1],
                self.slot_tables,
                self.lengths,
                self.stats[layer],
                self._victims,
                self._miss_bits,
                self._miss_prefix,
                nreq=plan.page_table.size(0),
                rows_per_request=self.decode_tokens,
                max_misses=self.max_misses,
                hot_base=self.hot_base[layer],
            )
            kernels.copy_rows(
                self.key_rows[layer],
                self.value_rows[layer],
                self.miss_src,
                self.miss_dst,
                self.miss_count[layer : layer + 1],
                self.gather_sms,
            )
        return self.slot_tables[:rows], self.lengths[:rows]

    def staged_page_table(self, layer: int, page_table: torch.Tensor) -> torch.Tensor:
        """The union core's page table for ``layer``: the step's pages with staged requests'
        rows pointing into the staging area (``key_value_rows`` slot space)."""
        rows, cols = page_table.shape
        stage_page0 = self._stage_slot0(layer) // 64
        out = self.core_page_table[:rows, :cols]
        torch.where(
            self.staged[:rows],
            self.stage_page_table[:rows, :cols] + stage_page0,
            page_table,
            out=out,
        )
        return out

    def _stage_slot0(self, layer: int) -> int:
        return 2 * self.pool_rows + self.stage_offset - layer * self.num_blocks * self.block_size

    def stage_union(self, layer: int, unions: torch.Tensor, union_sizes: torch.Tensor) -> None:
        """Copy into the staging area the rows the union core's groups read (``unions``: slots
        of ``staged_page_table``'s slot space), from the layer's pool rows."""
        assert self._step_block_table is not None
        kernels.bump(self.stage_counter)
        kernels.mark_union(
            unions, union_sizes, self.stage_stamps, self.stage_counter, self._stage_slot0(layer)
        )
        self._stage(layer, marked_only=True)

    def stage_all(self, layer: int) -> None:
        """Copy the staged requests' whole histories of ``layer`` into the staging area."""
        assert self._step_block_table is not None
        self._stage(layer, marked_only=False)

    def _stage(self, layer: int, marked_only: bool) -> None:
        kernels.stage_rows(
            self.key_rows[layer],
            self.value_rows[layer],
            self.stage_key_rows,
            self.stage_value_rows,
            self.stage_stamps,
            self.stage_counter,
            self._step_block_table,
            self.stage_req,
            self.stage_blk,
            self.stage_count,
            self.staged_rows,
            self.block_size,
            self.gather_sms,
            marked_only,
        )

    def key_value_rows(self, layer: int):
        """Layer ``layer``'s K and V row views spanning pool, hot and staging rows."""
        return self.key_rows[layer], self.value_rows[layer]

    # ------------------------------------------------------------------------ telemetry
    def _device_counters(self, sync: bool) -> List[int]:
        """(union, hits, misses, overflow, staged rows), cumulative. With ``sync`` the current
        values; otherwise those of the last completed asynchronous read (no device sync), and a
        new read is started."""
        if sync:
            torch.cuda.synchronize(self.device)
            return self.stats.sum(0).tolist() + [int(self.staged_rows.item())]
        if self._counters_event is not None and self._counters_event.query():
            self._counters_seen = self._counters_host.tolist()
            self._counters_event = None
        if self._counters_event is None:
            torch.sum(self.stats, 0, out=self._counters[:4])
            self._counters[4:].copy_(self.staged_rows)
            self._counters_host.copy_(self._counters, non_blocking=True)
            self._counters_event = torch.cuda.Event()
            self._counters_event.record()
        return list(self._counters_seen)

    def stats_dict(self, sync: bool = True) -> dict:
        """Cumulative counters. ``sync=False`` (engine telemetry) does not synchronize the device
        and reports values up to a step or two old."""
        union, hits, misses, overflow, staged = self._device_counters(sync)
        return {
            "union_rows": union,
            "hits": hits,
            "misses": misses,
            "overflow": overflow,
            "hit_rate": hits / union if union else float("nan"),
            "gathered_bytes": misses * 2 * self.row_bytes,
            "staged_bytes": staged * 2 * self.row_bytes,
            "history_bytes": self.history_rows_total * 2 * self.row_bytes * self.num_layers,
            "stage_tokens_peak": self.stage_tokens_peak,
            "unstaged_requests": self.unstaged_requests_total,
            "slotless_request_steps": self.slotless_steps,
            "paused_resumed": self.paused_resumed,
            "hot_slots_in_use": self.requests_with_hot_slots,
        }

    def metrics(self) -> dict:
        """``stats_dict`` with the engine's ``inference/`` metric names (no device sync)."""
        s = self.stats_dict(sync=False)
        return {
            "kv_offload_hit_rate": float(s["hit_rate"]) if s["union_rows"] else 0.0,
            "kv_offload_gathered_gb": s["gathered_bytes"] / 1e9,
            "kv_offload_staged_gb": s["staged_bytes"] / 1e9,
            "kv_offload_history_gb": s["history_bytes"] / 1e9,
            "kv_offload_overflow_rows": s["overflow"],
            "kv_offload_unstaged_requests": s["unstaged_requests"],
            "kv_offload_paused_resumed": s["paused_resumed"],
            "kv_offload_host_pool_gb": self.host_bytes / 1e9,
        }


@dataclass
class _WarmupPlan:
    """The decode-plan fields ``plan_and_gather`` reads (``warmup``)."""

    decode_rows: int
    decode_requests: torch.Tensor
    decode_lengths: torch.Tensor
    page_table: torch.Tensor


class _NullStream:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _SideStream:
    """Run on ``stream`` after the current stream's work, and make the current stream wait."""

    def __init__(self, stream):
        self.stream = stream
        self.main = None
        self.ctx = None

    def __enter__(self):
        self.main = torch.cuda.current_stream()
        self.stream.wait_stream(self.main)
        self.ctx = torch.cuda.stream(self.stream)
        self.ctx.__enter__()
        return self

    def __exit__(self, *exc):
        self.ctx.__exit__(*exc)
        self.main.wait_stream(self.stream)
        return False
