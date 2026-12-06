# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""The dynamic inference context's single interface to the DSA K/V offload.

``DynamicInferenceContext`` owns one ``DSAKVOffloadManager`` when ``InferenceConfig.dsa_kv_offload``
is set and calls it at fixed points: configuration (``validate``), memory sizing
(``gpu_block_bytes``, ``hbm_bytes``, ``size_pool``), allocation (``allocate``), the step
(``update`` / ``transfer``), the request lifecycle (``admits`` / ``on_add`` / ``on_release`` /
``on_resumed`` / ``reset``), suspend/resume, and metrics. Everything offload-specific lives here
and in ``DSAKVOffload``.

GPU side vs host side. With the offload, a KV block's K/V lives in host memory and only its
index keys (and each request's recurrent state) live on the GPU, so the block pool is bounded by
both budgets. Paused requests keep their blocks in the pool (their K/V is parked in host memory),
so the pool is the resource to protect: ``admits`` admits a request only while every resident
request can reach its final length (prompt + tokens to generate) within the pool, so the GPU side
(index keys, recurrent state, hot buffers) is not over-committed: requests may still pause briefly
at a block boundary, but the pool does not fill with requests that cannot all finish.
"""

from __future__ import annotations

import logging
import math
from typing import Dict, Optional, Sequence

from .dsa_kv_offload import DSAKVOffload, DSAKVOffloadLayout, align_pool_blocks
from .host_memory import HostMemoryError, check_host_bytes, default_host_bytes, gpus_on_numa_node

logger = logging.getLogger(__name__)

_GB = 1024**3


class DSAKVOffloadManager:
    """See the module docstring.

    Args:
        config: The ``InferenceConfig``.
        num_layers: Attention layer planes of the KV cache.
        block_size: Tokens per KV block.
        head_dim: K/V head dim (one KV head per rank).
        dtype_bytes: Bytes per K/V element.
        index_topk: DSA top-k.
        num_speculative_tokens: MTP speculative tokens (0: none).
        lookahead: KV positions a decode step may write past a request's length.
        max_requests, max_tokens: The context's request and token bounds.
        max_kv_blocks: Columns of the KV block table.
    """

    def __init__(
        self,
        config,
        *,
        num_layers: int,
        block_size: int,
        head_dim: int,
        dtype_bytes: int,
        index_topk: int,
        num_speculative_tokens: int,
        lookahead: int,
        max_requests: int,
        max_tokens: int,
        max_kv_blocks: int,
    ):
        self.config = config
        self.num_layers, self.block_size, self.head_dim = num_layers, block_size, head_dim
        self.row_bytes = head_dim * dtype_bytes
        self.index_topk = index_topk
        self.decode_tokens = 1 + num_speculative_tokens
        self.lookahead = lookahead
        self.max_requests, self.max_tokens = max_requests, max_tokens
        self.max_kv_blocks = max_kv_blocks
        self.layout = DSAKVOffloadLayout.from_config(
            config,
            num_layers=num_layers,
            index_topk=index_topk,
            row_bytes=self.row_bytes,
            max_requests=max_requests,
            max_tokens=max_tokens,
            lookahead=lookahead,
        )
        self.kv_block_bytes = num_layers * block_size * self.row_bytes * 2  # K and V
        self.offload: Optional[DSAKVOffload] = None
        self.pool_blocks = 0
        self._reserved: Dict[int, int] = {}  # request id -> reserved blocks (admission)
        self._reserved_total = 0
        self.admission_waits = 0  # admission checks refused for lack of reserved capacity
        self.host_bytes_requested = 0

    # ---------------------------------------------------------------- configuration
    @staticmethod
    def validate(config, *, dsa_backend: str, cache_dsa_indexer_keys: bool, cache_mla_latent: bool):
        """Raise a clear error for unsupported combinations (before anything is allocated)."""
        if not cache_dsa_indexer_keys or dsa_backend != "flashinfer":
            raise ValueError(
                "dsa_kv_offload needs a DSA-over-GQA model (simplified indexer) with "
                "dsa_backend='flashinfer'."
            )
        if cache_mla_latent:
            raise ValueError("dsa_kv_offload does not support MLA latent caches.")
        if config.max_requests is None:
            raise ValueError("dsa_kv_offload needs max_requests (it sizes the hot buffers).")
        if config.unified_memory_level != 0:
            raise ValueError("dsa_kv_offload is incompatible with unified_memory_level > 0.")
        if config.disaggregation_role is not None:
            raise ValueError(
                "dsa_kv_offload does not support disaggregated prefill/decode serving yet: the "
                "KV receive path writes K/V and index keys into GPU pools and needs a two-tier "
                "(host K/V, GPU index keys) receive path first."
            )

    # ---------------------------------------------------------------- memory sizing
    def gpu_block_bytes(self, block_size_bytes: int) -> int:
        """GPU bytes of one KV block: the context's block bytes without its K/V (which lives in
        the host pool), i.e. the index keys."""
        return block_size_bytes - self.kv_block_bytes

    @property
    def hbm_bytes(self) -> int:
        """HBM the offload allocates outside the block pool (paid from ``buffer_size_gb``)."""
        return self.layout.hbm_bytes

    def host_pool_bytes(self, device: int) -> int:
        """Host pool bytes per GPU: the configured size, checked against what the GPU's NUMA
        node can provide, or a default share of it."""
        from .host_memory import host_numa_id

        numa = host_numa_id(device)
        if numa < 0:
            raise HostMemoryError(
                f"GPU {device} reports no host NUMA node; the DSA K/V offload needs a coherent "
                "CPU-GPU system (e.g. Grace Blackwell)."
            )
        sharing = gpus_on_numa_node(numa)
        if self.config.dsa_kv_offload_host_gb:
            requested = int(self.config.dsa_kv_offload_host_gb * _GB)
            check_host_bytes(requested, numa, sharing)
        else:
            requested = default_host_bytes(numa, sharing)
        self.host_bytes_requested = requested
        return requested

    def size_pool(self, block_count: int, paused_block_count: int, device: int):
        """Final (block_count, paused_block_count): the GPU-side block count (index keys) capped
        by the host pool, aligned to the 2 MiB mapping granularity; paused requests may retain
        the whole pool except a decode step of blocks per request."""
        host_blocks = self.host_pool_bytes(device) // self.kv_block_bytes
        blocks = align_pool_blocks(
            min(block_count, host_blocks), self.num_layers, self.block_size, self.row_bytes
        )
        if blocks < 2:
            raise ValueError(
                f"dsa_kv_offload: the pool holds {blocks} KV blocks (GPU side {block_count}, host "
                f"{host_blocks}); raise buffer_size_gb or the host pool."
            )
        # Without the reserve, a step where every request needs a block could pause all of them
        # with none able to resume (MTP's lookahead can need two blocks) and none over budget.
        step_blocks = 1 + math.ceil(self.lookahead / self.block_size)
        retain = max(0, blocks - 2 - self.max_requests * step_blocks)
        paused = (
            retain if self.config.paused_buffer_size_gb is None else min(paused_block_count, retain)
        )
        self.pool_blocks = blocks
        return blocks, paused

    def allocate(self, num_blocks: int, page_table_columns: int, dtype) -> DSAKVOffload:
        """Build the offload (once; later calls map back memory released by ``suspend``)."""
        if self.offload is not None:
            self.offload.resume()
            return self.offload
        lay = self.layout
        self.offload = DSAKVOffload(
            num_layers=self.num_layers,
            num_blocks=num_blocks,
            block_size=self.block_size,
            head_dim=self.head_dim,
            dtype=dtype,
            hot_slots=lay.hot_slots,
            hot_rows=lay.hot_rows,
            index_topk=self.index_topk,
            decode_tokens=self.decode_tokens,
            max_context=lay.max_context,
            stage_blocks=-(-lay.stage_tokens // self.block_size),
            max_requests=self.max_requests,
            max_decode_rows=self.max_requests * self.decode_tokens,
            page_table_columns=page_table_columns,
            max_kv_blocks=self.max_kv_blocks,
            max_misses=self.config.dsa_kv_offload_max_misses,
            gather_sms=self.config.dsa_kv_offload_gather_sms,
            side_stream_sms=self.config.dsa_kv_offload_side_stream_sms,
        )
        return self.offload

    # ---------------------------------------------------------------- admission
    def _final_blocks(self, req) -> int:
        prompt = len(req.prompt_tokens) if req.prompt_tokens is not None else 0
        tokens = prompt + (req.sampling_params.num_tokens_to_generate or 0) + self.lookahead
        # A request alone always fits (the pool holds at least one full-length request, or the
        # request is capped by max_sequence_length).
        return min(math.ceil(tokens / self.block_size), self.max_kv_blocks, self.pool_blocks - 1)

    def admits(self, req) -> bool:
        """Whether ``req`` can be admitted without over-committing the pool: every resident
        request (and ``req``) can reach its final length."""
        if req.request_id in self._reserved:
            return True
        ok = self._reserved_total + self._final_blocks(req) <= self.pool_blocks - 1
        if not ok:
            self.admission_waits += 1
        return ok

    def on_add(self, req) -> None:
        """Reserve ``req``'s final-length blocks (first chunk only)."""
        if req.request_id not in self._reserved:
            n = self._final_blocks(req)
            self._reserved[req.request_id] = n
            self._reserved_total += n

    def on_release(self, request_ids: Sequence[int]) -> None:
        """Finished or evicted requests: free their reservations and hot slots."""
        for rid in request_ids:
            n = self._reserved.pop(int(rid), None)
            if n is not None:
                self._reserved_total -= n
        if self.offload is not None:
            self.offload.release_requests(request_ids)

    def on_resumed(self, count: int) -> None:
        """Paused requests resumed with their K/V kept in the host pool."""
        if self.offload is not None:
            self.offload.paused_resumed += count

    def reset(self) -> None:
        """Context reset: no request is resident."""
        self._reserved.clear()
        self._reserved_total = 0
        if self.offload is not None:
            self.offload.reset()

    # ---------------------------------------------------------------- per step
    def update(self, active_request_ids: Sequence[int], padded_requests: int, dummy: bool) -> None:
        """Stage the step's hot slots (dummy steps' rows read the pool)."""
        self.offload.update_hot_slots([] if dummy else active_request_ids, padded_requests)

    def transfer(self, non_blocking: bool) -> None:
        """Copy the step's hot-slot table to the GPU (outside CUDA graphs)."""
        self.offload.transfer_hot_slots(non_blocking=non_blocking)

    # ---------------------------------------------------------------- suspend / resume
    def suspend(self, mode: str) -> None:
        """Release memory for an RL weight update (``mode``: the KV cache management mode).

        - persist: keep everything.
        - offload: requests stay resident and their K/V stays in the host pool; the hot buffers
          and the staging area give their HBM back (hot rows are rebuilt on demand).
        - recompute: requests are re-prefilled after resume, so the host pool is released too,
          unless ``dsa_kv_offload_keep_host_pool_on_suspend`` keeps it (to skip re-allocating it).
        The address range stays reserved, so captured CUDA graphs remain valid."""
        if self.offload is None or mode == "persist":
            return
        release_host = (
            mode == "recompute" and not self.config.dsa_kv_offload_keep_host_pool_on_suspend
        )
        self.offload.suspend(release_host=release_host)

    def resume(self) -> None:
        """Map back what ``suspend`` released."""
        if self.offload is not None:
            self.offload.resume()

    # ---------------------------------------------------------------- telemetry
    def metrics(self) -> dict:
        """Offload counters for the engine's metrics (no device sync; up to a step or two old)."""
        if self.offload is None:
            return {}
        out = self.offload.metrics()
        out["kv_offload_admission_waits"] = self.admission_waits
        out["kv_offload_reserved_blocks"] = self._reserved_total
        return out

    def log_suffix(self) -> str:
        """Console step-log suffix (cumulative; no device sync, up to a step or two old)."""
        if self.offload is None:
            return ""
        s = self.offload.stats_dict(sync=False)
        hit = s["hit_rate"] if s["union_rows"] else 0.0
        return (
            f" ... kv offload (cumul): hit {hit:.3f}, gathered {s['gathered_bytes'] / 1e9:.1f} GB, "
            f"staged {s['staged_bytes'] / 1e9:.1f} of {s['history_bytes'] / 1e9:.1f} GB history, "
            f"resumed {s['paused_resumed']}, "
            f"admission waits {self.admission_waits}"
        )
