# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import logging
import math
from collections import defaultdict, deque
from contextlib import nullcontext
from typing import Any, Dict, Optional, Tuple

import torch
from torch.autograd.graph import saved_tensors_hooks

from megatron.core._rank_utils import safe_get_rank
from megatron.core.tensor_parallel.random import is_checkpoint_without_output_tensor

# CPU offload implementation for pipeline parallelism
DEBUG = False
DEBUG_RANK = 0

try:
    from nemo.lens.helpers import trace_fn as _otel_trace_fn
except ImportError:
    from megatron.core.telemetry.fallbacks import trace_fn as _otel_trace_fn

from megatron.core.pipeline_parallel.pinned_activation_buffer import PinnedActivationBuffer
from megatron.core.transformer.cuda_graphs import is_graph_capturing
from megatron.core.utils import nvtx_range_pop, nvtx_range_push

logger = logging.getLogger(__name__)


def debug_rank(message):
    """Print debug message for a specific rank when DEBUG is enabled."""
    # pylint: disable=bad-builtin
    if not DEBUG:
        return
    assert torch.distributed.is_initialized()
    if torch.distributed.get_rank() == DEBUG_RANK:
        print(message)


def _capturing_graph_task_id() -> Optional[int]:
    """Return the autograd GraphTask id of a backward pass being captured, if any.

    TE captures every callable's backward with its own ``autograd.backward()``, so one
    GraphTask belongs to exactly one CUDA graph capture.
    """
    if not is_graph_capturing() or not torch.cuda.is_current_stream_capturing():
        return None
    return torch._C._current_graph_task_id()


def _te_do_not_offload(tensor):
    """Return whether TE marked a tensor-like object as non-offloadable."""
    if getattr(tensor, "_TE_do_not_offload", False):
        return True
    if not hasattr(tensor, "get_data_tensors"):
        return False
    try:
        data_tensors = tensor.get_data_tensors()
    except Exception:  # pragma: no cover - best effort for third-party tensor wrappers
        return False
    return any(
        data_tensor is not None and getattr(data_tensor, "_TE_do_not_offload", False)
        for data_tensor in data_tensors
    )


def _allocator_tracks_storage(tensor: torch.Tensor) -> bool:
    """Return whether ``record_stream`` protects the memory behind ``tensor``.

    The CUDA caching allocator only tracks stream uses of memory it allocated; it silently
    ignores ``record_stream`` for any other storage, such as the ``from_blob`` views that
    Transformer Engine's ``bulk_allocate`` carves out of one buffer (grouped GEMM split offsets,
    grouped MXFP8 data). Such storages are not resizable, while allocator-owned ones are.
    """
    try:
        return tensor.untyped_storage().resizable()
    except (RuntimeError, NotImplementedError):
        return False


def _covers_whole_storage(tensor: torch.Tensor) -> bool:
    """Return whether a contiguous tensor spans every byte of its underlying storage."""
    return (
        tensor.is_contiguous()
        and tensor.storage_offset() == 0
        and tensor.numel() * tensor.element_size() == tensor.untyped_storage().nbytes()
    )


def print_offload_summary_table(
    total_offload_bytes: Dict[str, int],
    local_duplicate_summary: Optional[Dict[str, Tuple[int, int]]] = None,
    process_group: Optional[torch.distributed.ProcessGroup] = None,
):
    """
    Print offload bytes and warn about duplicate copies across participating ranks.

    Gathers both summaries in one object collective and reports them on group rank 0.
    The table has rows representing ranks and columns representing groups.

    The reported bytes are every byte copied to CPU, so a redundant copy of an
    already-offloaded storage is counted like any other copy.

    Args:
        total_offload_bytes: Dict mapping group names to offload bytes for this rank.
        local_duplicate_summary: Dict mapping group names to redundant-copy counts
            and bytes for this rank.
        process_group: Ranks participating in fine-grained activation offloading.
    """
    # pylint: disable=bad-builtin
    assert torch.distributed.is_initialized()
    rank = torch.distributed.get_rank(group=process_group)
    world_size = torch.distributed.get_world_size(group=process_group)

    local_summary = {
        "offload_bytes": dict(total_offload_bytes),
        "duplicate_summary": dict(local_duplicate_summary or {}),
    }
    all_summaries = [None] * world_size
    torch.distributed.all_gather_object(all_summaries, local_summary, group=process_group)

    if rank == 0:
        details = []
        for summary_rank, summary in enumerate(all_summaries):
            for name, (copy_count, duplicate_bytes) in sorted(summary["duplicate_summary"].items()):
                details.append(
                    f"rank {summary_rank}, {name}: {copy_count} redundant copies, "
                    f"{duplicate_bytes / (1024 * 1024):.2f} MB"
                )
        if details:
            logger.warning(
                "Fine-grained activation offloading is copying the same tensor storage to CPU "
                "more than once within an offload group, wasting host memory and PCIe bandwidth "
                f"({', '.join(details)}). Offloading proceeds with the duplicated copies."
            )

        all_group_names = sorted(
            {name for summary in all_summaries for name in summary["offload_bytes"]}
        )
        all_bytes_list = [
            [summary["offload_bytes"].get(name, 0) for name in all_group_names]
            for summary in all_summaries
        ]

        # Calculate column widths
        col_width = max(12, max((len(name) for name in all_group_names), default=8) + 2)
        rank_col_width = max(6, len(f"Rank {world_size - 1}") + 2)

        # Build header
        header = "Rank".ljust(rank_col_width)
        header += "".join(name.rjust(col_width) for name in all_group_names)
        header += "Total".rjust(col_width)
        separator = "-" * len(header)

        print("\n" + "=" * len(header))
        print("Activation Offload Summary (MB)".center(len(header)))
        print("=" * len(header))
        print(header)
        print(separator)

        # Build rows for each rank
        grand_total = 0
        col_totals = [0] * len(all_group_names)
        for r in range(world_size):
            row_bytes = all_bytes_list[r]
            row_total = sum(row_bytes)
            grand_total += row_total
            for i, b in enumerate(row_bytes):
                col_totals[i] += b
            row_str = f"Rank {r}".ljust(rank_col_width)
            for b in row_bytes:
                row_str += f"{b / (1024 * 1024):.2f}".rjust(col_width)
            row_str += f"{row_total / (1024 * 1024):.2f}".rjust(col_width)
            print(row_str)

        # Print totals row
        print(separator)
        totals_row = "Total".ljust(rank_col_width)
        for ct in col_totals:
            totals_row += f"{ct / (1024 * 1024):.2f}".rjust(col_width)
        totals_row += f"{grand_total / (1024 * 1024):.2f}".rjust(col_width)
        print(totals_row)
        print("=" * len(header) + "\n")

    torch.distributed.barrier(group=process_group)


class OffloadTensorPool:
    """
    Memory pool for efficient allocation and deallocation of tensors.

    Features:
    - Supports multiple tensor shapes and dtypes, each with its own pool by default
    - Dynamic allocation: tensors are created on-demand during allocation
    - Efficient reuse: freed tensors are returned to the pool for reuse
    - Uses queue-based management for O(1) allocation and deallocation
    - Optional fixed pinned backing storage supports reuse across shapes and dtypes

    Example:
        pool = OffloadTensorPool(device='cuda:0')
        tensor = pool.allocate((128, 512), dtype=torch.float32)
        # ... use tensor ...
        pool.free(tensor)
    """

    def __init__(
        self, device: str = "cuda", pin_memory: bool = False, capacity_bytes: int = 0
    ) -> None:
        """
        Initialize offload tensor pool.

        Args:
            device: Device, default 'cuda'
            pin_memory: Whether to use pinned memory (mainly for CPU tensors)
            capacity_bytes: Fixed pinned capacity; zero selects the shape/dtype cache.
        """
        self.device = torch.device(device)
        self.pin_memory = pin_memory
        self._fixed_buffer: PinnedActivationBuffer | None = None

        # Maintain a separate pool for each (shape, dtype) combination
        # Structure: {(shape, dtype): {'free': deque, 'all': list, 'allocated_count': int}}
        self._pools: Dict[Tuple, Dict[str, Any]] = {}

        # Statistics
        self._stats = {
            'total_allocated': 0,  # Total number of tensors ever allocated
            'current_in_use': 0,  # Number of tensors currently in use
            'allocation_requests': 0,  # Number of allocation requests
            'free_requests': 0,  # Number of free requests
            'pool_hits': 0,  # Number of times a tensor was reused from pool
            'pool_misses': 0,  # Number of times a new tensor was created
        }

        if capacity_bytes:
            self.configure_fixed_buffer(capacity_bytes)

    def configure_fixed_buffer(self, capacity_bytes: int) -> None:
        """Select fixed pinned storage before the pool is first used.

        The manager configures its shared pool when the first model chunk supplies
        the offload configuration. Storage and events live as long as this pool.
        """
        if self.device.type != "cpu" or not self.pin_memory:
            raise ValueError("Fixed offload storage requires a pinned CPU pool")
        if self._fixed_buffer is not None or self._stats["allocation_requests"]:
            raise RuntimeError("Configure fixed offload storage only once, before allocations")
        self._fixed_buffer = PinnedActivationBuffer(capacity_bytes)
        self._stats["total_allocated"] = 1

    @property
    def uses_fixed_buffer(self) -> bool:
        """Whether this pool supports fixed-capacity reuse across tensor shapes."""
        return self._fixed_buffer is not None

    def _get_pool_key(self, shape: Tuple, dtype: torch.dtype) -> Tuple:
        """Generate a unique key for the pool based on shape and dtype."""
        return (shape, dtype)

    @staticmethod
    def _calculate_memory_size(shape: Tuple, dtype: torch.dtype) -> int:
        """Calculate memory size in bytes."""
        element_size = torch.tensor([], dtype=dtype).element_size()
        numel = 1
        for dim in shape:
            numel *= dim
        return numel * element_size

    def allocate(
        self,
        shape: Tuple,
        dtype: torch.dtype = torch.float32,
        *,
        stream: Optional[torch.cuda.Stream] = None,
    ) -> torch.Tensor:
        """
        Allocate a tensor with the specified shape and dtype.

        Args:
            shape: Shape of the tensor
            dtype: Data type of the tensor, default torch.float32
            stream: Already-active copy stream, avoiding repeated stream lookup for fixed storage.

        Returns:
            Allocated tensor. With fixed storage, its first write must use the
            current CUDA stream so reuse waits precede that write.
        """
        self._stats['allocation_requests'] += 1

        if self._fixed_buffer is not None:
            tensor = self._fixed_buffer.allocate(shape, dtype, stream=stream)
            self._stats["current_in_use"] += 1
            # Fixed allocations always reuse the one preallocated backing tensor.
            self._stats["pool_hits"] += 1
            return tensor

        pool_key = self._get_pool_key(shape, dtype)

        # Create pool for this (shape, dtype) if it doesn't exist
        if pool_key not in self._pools:
            self._pools[pool_key] = {
                'free': deque(),  # Queue of available tensors
                'all': [],  # List of all tensors (for tracking)
                'allocated_count': 0,  # Number of allocated tensors
            }

        pool = self._pools[pool_key]

        # Try to reuse a tensor from the pool
        if len(pool['free']) > 0:
            tensor = pool['free'].popleft()
            self._stats['pool_hits'] += 1
            debug_rank(
                f"OffloadTensorPool.allocate: Reused tensor from pool, "
                f"shape={shape}, dtype={dtype}, "
                f"remaining in pool={len(pool['free'])}"
            )
        else:
            # Allocate a new tensor
            tensor = torch.empty(shape, dtype=dtype, device=self.device, pin_memory=self.pin_memory)
            pool['all'].append(tensor)
            self._stats['total_allocated'] += 1
            self._stats['pool_misses'] += 1

            memory_mb = self._calculate_memory_size(shape, dtype) / (1024**2)
            debug_rank(
                f"OffloadTensorPool.allocate: Created new tensor, "
                f"shape={shape}, dtype={dtype}, "
                f"memory={memory_mb:.2f} MB, "
                f"total_created={len(pool['all'])}"
            )

        pool['allocated_count'] += 1
        self._stats['current_in_use'] += 1

        return tensor

    def free(self, tensor: torch.Tensor, *, stream: Optional[torch.cuda.Stream] = None):
        """
        Return a tensor to the pool for reuse.

        For fixed storage, call on the stream that enqueued the final H2D read.
        The buffer records that reader and delays subsequent writes until it finishes.

        Args:
            tensor: Tensor to free
            stream: Already-active H2D stream; defaults to the current stream.

        Raises:
            ValueError: If tensor doesn't belong to this pool
        """
        self._stats['free_requests'] += 1

        if self._fixed_buffer is not None:
            self._fixed_buffer.release(tensor, stream=stream)
            self._stats["current_in_use"] -= 1
            return

        shape = tensor.shape
        dtype = tensor.dtype

        pool_key = self._get_pool_key(shape, dtype)

        if pool_key not in self._pools:
            raise ValueError(
                f"No pool exists for shape={shape}, dtype={dtype}. "
                f"Available pools: {list(self._pools.keys())}"
            )

        pool = self._pools[pool_key]

        # Verify tensor belongs to this pool (use identity check, not value comparison)
        tensor_found = any(tensor is t for t in pool['all'])
        if not tensor_found:
            raise ValueError(
                f"Attempting to free a tensor that doesn't belong to this pool "
                f"(shape={shape}, dtype={dtype})"
            )

        # Return tensor to the free queue
        pool['free'].append(tensor)
        pool['allocated_count'] -= 1
        self._stats['current_in_use'] -= 1

        debug_rank(
            f"OffloadTensorPool.free: shape={shape}, dtype={dtype}, "
            f"available in pool={len(pool['free'])}"
        )

    def get_pool_status(self, shape: Tuple = None, dtype: torch.dtype = None) -> Dict[str, Any]:
        """
        Get the status of the memory pool.

        Args:
            shape: If specified along with dtype, return status for that specific pool
            dtype: Data type (required if shape is specified)

        Returns:
            Dictionary containing status information
        """
        if self._fixed_buffer is not None:
            if shape is not None or dtype is not None:
                raise ValueError("Fixed offload storage has no per-shape pools")
            return {
                "global_stats": self._stats.copy(),
                "pools": {},
                "fixed_buffer": {
                    "capacity_bytes": self._fixed_buffer.capacity_bytes,
                    "live_bytes": self._fixed_buffer.live_bytes,
                    "peak_live_bytes": self._fixed_buffer.peak_live_bytes,
                    "graph_reserved_bytes": self._fixed_buffer.graph_reserved_bytes,
                },
            }
        if shape is not None:
            if dtype is None:
                raise ValueError("dtype must be specified when shape is provided")

            pool_key = self._get_pool_key(shape, dtype)

            if pool_key not in self._pools:
                raise ValueError(f"No pool exists for shape={shape}, dtype={dtype}")

            pool = self._pools[pool_key]
            total_count = len(pool['all'])

            return {
                'shape': shape,
                'dtype': dtype,
                'total_count': total_count,
                'allocated_count': pool['allocated_count'],
                'free_count': len(pool['free']),
                'utilization': (
                    pool['allocated_count'] / total_count * 100 if total_count > 0 else 0
                ),
            }
        else:
            # Return status for all pools
            status = {'global_stats': self._stats.copy(), 'pools': {}}

            for pool_key in self._pools:
                shape, dtype = pool_key
                status['pools'][pool_key] = self.get_pool_status(shape, dtype)

            return status

    def reset(self):
        """Reset cached tensors; fixed storage reclaims only fully released epochs."""
        if self._fixed_buffer is not None:
            # Manager resets must not discard outstanding backups or the events
            # protecting their H2D readers. The allocator advances epochs itself.
            return
        debug_rank("OffloadTensorPool: Resetting pool...")

        for pool_key, pool in self._pools.items():
            # Clear and refill the free queue
            pool['free'].clear()
            for tensor in pool['all']:
                pool['free'].append(tensor)
            pool['allocated_count'] = 0

        self._stats['current_in_use'] = 0
        debug_rank("OffloadTensorPool: Reset complete")

    def clear(self, empty_cuda_cache: bool = True):
        """Clear cached tensors; fixed storage stays alive for captured graph reuse.

        ``empty_cuda_cache=False`` only drops the host tensors: their pinned blocks go back to
        PyTorch's host allocator, where the next pinned allocations of those sizes find them.
        """
        if self._fixed_buffer is not None:
            # Even an idle buffer can be referenced by a captured graph. Keep its
            # backing allocation and external events for the pool's lifetime.
            return
        debug_rank("OffloadTensorPool: Clearing pool...")

        for pool_key, pool in self._pools.items():
            # Clear all references, allowing PyTorch GC to reclaim memory
            pool['free'].clear()
            pool['all'].clear()

        self._pools.clear()
        self._stats['current_in_use'] = 0

        # Trigger GPU cache cleanup
        if empty_cuda_cache and torch.cuda.is_available():
            torch.cuda.empty_cache()

        debug_rank("OffloadTensorPool: Clear complete")

    def __del__(self):
        """Destructor to ensure resources are released."""
        self.clear()


class OffloadTensorGroup:
    """
    A group of tensors to be offloaded together.
    """

    def __init__(self, name):
        self._name = name
        self._tensors = {}
        self._offload_event = torch.cuda.Event()
        self._reload_event = torch.cuda.Event()
        # GraphTask that captured the latest reload event, or None when it was recorded
        # eagerly. A captured event can only be awaited by the same capture.
        self._reload_graph_task_id = None
        self.offload = True
        # Margin groups stay resident to provide compute time for the first reloads.
        self.is_offload_margin = False
        self.total_offload_bytes = 0
        self.total_tensor_count = 0
        self._offload_info_collected = False
        # Warmup-only bookkeeping for redundant copies within this group.
        self.duplicate_storage_tensor_count = 0
        self.duplicate_storage_bytes = 0
        # Whole-block capture: the device tensors this group copied out, kept until the main
        # stream joined the copies and released their blocks.
        self._block_capture_sources = []
        # Offloaded sources whose memory record_stream cannot protect (see
        # ChunkOffloadHandler.bulk_offload_group). The first offload hook of any chunk after their
        # D2H copies have finished drops them; the group's reload drops whatever is left.
        self._unrecorded_sources = []
        # Using memory pool is for the compatibility with cuda graph.
        # Variable MoE shapes bypass the shape/dtype cache. ChunkOffloadHandler
        # overrides this when the pool has fixed byte storage for cross-shape reuse.
        if name in ("expert_fc1", "moe_act", "fused_group_mlp", "fused_moe_op"):
            self.use_cpu_pool = False
        else:
            self.use_cpu_pool = True

    def push_tensor(self, tag, tensor):
        """Push a tensor to the group."""
        self._tensors[tag] = tensor

    def pop_tensor(self, tag):
        """Pop a tensor from the group."""
        return self._tensors.pop(tag)

    def record_offload_event(self, stream):
        """Record the offload event."""
        self._offload_event.record(stream)

    def wait_offload_event(self, stream):
        """Wait for the offload event."""
        stream.wait_event(self._offload_event)

    def hold_offload_source(self, tensor):
        """Keep the source of a pending D2H copy alive until release_offload_sources."""
        self._unrecorded_sources.append(tensor)

    def release_offload_sources(self, wait_stream=None, force=False):
        """Drop the held offload sources once their D2H copies can no longer be overtaken.

        With ``wait_stream``, that stream first waits for the offload event, so memory the
        allocator returns to it is only reused after the copies. With ``force``, the caller
        guarantees the ordering. Otherwise the sources are dropped only if the offload event
        has completed. Returns whether no source is held anymore.
        """
        if not self._unrecorded_sources:
            return True
        if wait_stream is not None:
            wait_stream.wait_event(self._offload_event)
        elif not force and not self._offload_event.query():
            return False
        self._unrecorded_sources.clear()
        return True

    def record_reload_event(self, stream):
        """Record the reload event."""
        self._reload_event.record(stream)

    def wait_reload_event(self, stream):
        """Wait for the reload event."""
        stream.wait_event(self._reload_event)

    def update_offload_info(self, num_bytes: int):
        """Account for a candidate transfer without allocating a CPU backup."""
        self.total_offload_bytes += num_bytes
        self.total_tensor_count += 1

    def set_duplicate_storage_info(self, tensor_count, duplicate_bytes):
        """Set redundant-copy statistics calculated for this group."""
        self.duplicate_storage_tensor_count = tensor_count
        self.duplicate_storage_bytes = duplicate_bytes


class PipelineOffloadManager:
    """
    Singleton manager for coordinating activation offloading across pipeline stages.
    Manages chunk handlers, synchronizes GPU-CPU transfers,
    and handles virtual pipeline parallelism.
    """

    OFFLOAD_MGR = None

    @classmethod
    def get_instance(cls):
        """Get the singleton instance of PipelineOffloadManager."""
        if cls.OFFLOAD_MGR is None:
            cls.OFFLOAD_MGR = PipelineOffloadManager()
        return cls.OFFLOAD_MGR

    @classmethod
    def reset_instance(cls):
        """Reset the singleton instance of PipelineOffloadManager."""
        cls.OFFLOAD_MGR = None
        cls.OFFLOAD_MGR = PipelineOffloadManager()

    def __init__(self):
        """Initialize the manager with queues and dedicated CUDA streams."""
        # Queue to store chunk handlers for backward pass
        self._queue = deque()
        # Cache chunk handlers for each virtual pipeline stage
        self._stages = None
        # allocate streams and events for synchronization
        self._d2h_stream = torch.cuda.Stream()
        self._h2d_stream = torch.cuda.Stream()
        # Shared CPU tensor pool for all chunks to improve reuse efficiency
        self._cpu_tensor_pool = OffloadTensorPool(device="cpu", pin_memory=True)
        self._offload_buffer_size_gib = None

        # Whether the manager is in warmup phase.
        self._is_warmup = True
        # Whether eligible group commits should be queued until explicitly flushed.
        self.defer_group_commits = False
        # Whole-block (chunk-wise TE CUDA graph) capture mode, see enter_block_capture().
        self._block_capture = False
        self._block_capture_keep_last_group = False
        self._block_capture_live_chunks = []
        # vpp_rank -> group index where the decoder chunk's groups end (the post-process
        # callable's groups follow them in the warm-up template).
        self._block_capture_decoder_end = {}
        # vpp_rank -> group index where the eager model-chunk forward's groups end (the groups
        # a backward-time recompute adds to the warm-up template follow them).
        self._block_capture_forward_end = {}
        # True between begin_block_capture_chunk and end_block_capture_chunk, i.e. while a
        # capture-time forward runs. Off, the group hooks are no-ops: they then run from a
        # backward-time recompute (TE's re-entrant checkpoint inside the backward capture),
        # which must neither offload nor reload.
        self._block_capture_forward_active = False
        # untyped_storage().data_ptr() of the captured callables' static inputs (the block's
        # hidden_states sample args). Transformer Engine keeps these storages alive for the
        # slot and refreshes them at replay, so an offload must never resize_(0) them.
        self.block_static_storages = set()
        # Set when the block capture is over: the captured graphs own every offload of the
        # step, and an eager caller that follows a replay (the fixed-length post-process)
        # must not bind itself to the warm-up handlers.
        self._block_graphs_captured = False
        # Cache OffloadChunkHandler objects for each virtual pipeline stage and each forward pass.
        self._cached_chunks_forward = []
        # Cache OffloadChunkHandler objects for each virtual pipeline stage and each backward pass.
        self._cached_chunks_backward = []
        # Index of the current backward chunk in the cached chunks backward.
        self._cached_chunks_index_backward = 0
        # Index of the current forward chunk in the cached chunks forward.
        self._cached_chunks_index_forward = 0

        self.do_offload = True

        # Do not offload the last X groups so that the reloading won't block the computing stream.
        self._offload_margin = 0
        # Sometimes we need to delay the offloading and launch it later.
        # The delayed offload groups are stored in a queue.
        self._delayed_offload_groups = []
        # Groups of any chunk that hold offload sources record_stream cannot protect; every
        # offload hook polls them, so a source is freed soon after its copy, not at its reload.
        self._groups_holding_sources = []
        self.reset()

        # Keep the hook context object around so each offload scope can enter/exit
        # the same autograd saved-tensor hooks without touching private torch APIs.
        self._saved_tensors_hooks = saved_tensors_hooks(
            self.on_save_for_backward, self.on_get_saved_tensor
        )

    @property
    def d2h_stream(self):
        """Get the device-to-host (GPU to CPU) transfer stream."""
        return self._d2h_stream

    @property
    def h2d_stream(self):
        """Get the host-to-device (CPU to GPU) transfer stream."""
        return self._h2d_stream

    @property
    def cpu_tensor_pool(self):
        """Get the shared CPU tensor pool."""
        return self._cpu_tensor_pool

    def push_offload_groups(self, group_hook, name, forced_released_tensors):
        """Push the offload groups to the delayed queue."""
        debug_rank(f"pushing offload groups to the delayed queue")
        # Store the group name because the delayed queue is flushed later,
        # after the original group-start site has already moved on.
        self._delayed_offload_groups.append((group_hook, name, forced_released_tensors))

    def flush_delayed_groups(self):
        """Flush the delayed groups."""
        debug_rank("flushing delayed groups")
        # Preserve the original forward commit order; reload scheduling still
        # relies on the same group order discovered during warmup.
        for group_hook, name, forced_released_tensors in self._delayed_offload_groups:
            group_hook(name, forced_released_tensors)
        self._delayed_offload_groups = []

    def track_held_offload_sources(self, group):
        """Poll ``group`` from every later offload hook until its held sources are dropped."""
        if group not in self._groups_holding_sources:
            self._groups_holding_sources.append(group)

    def release_copied_offload_sources(self):
        """Drop the held sources of groups, in any chunk, whose D2H copies have finished."""
        if is_graph_capturing() or torch.cuda.is_current_stream_capturing():
            # Events cannot be queried during capture; the group's reload releases them.
            return
        self._groups_holding_sources = [
            group for group in self._groups_holding_sources if not group.release_offload_sources()
        ]

    def reset(self, process_group: Optional[torch.distributed.ProcessGroup] = None):
        """Reset manager state for a new training iteration."""
        self._inside_context = False
        self._cur_forward_chunk = None
        self._cur_backward_chunk = None
        # Reset CPU tensor pool to reuse all CPU tensors for next iteration
        if hasattr(self, '_cpu_tensor_pool'):
            self._cpu_tensor_pool.reset()

        # Call post_warmup_callback after warmup to collect the offload information.
        if self._is_warmup and len(self._cached_chunks_forward) > 0:
            self.post_warmup_callback(process_group=process_group)
        self._cached_chunks_index_backward = 0
        self._cached_chunks_index_forward = 0

        for chunk in self._cached_chunks_forward:
            chunk.reset()
        self._delayed_offload_groups = []

    @property
    def offload_summary_bytes(self) -> Dict[str, int]:
        """Offload summary bytes per group collected after warmup."""
        return self._offload_summary_bytes

    @property
    def offload_summary_total_bytes(self) -> int:
        """Total offloaded bytes collected after warmup."""
        return self._offload_summary_total_bytes

    @property
    def offload_summary_duplicate_bytes(self) -> Dict[str, int]:
        """Redundant bytes per group inside ``offload_summary_bytes``.

        Bytes of a storage copied to CPU more than once within one group (two
        autograd aliases of the same tensor, or overlapping whole-storage views).
        They are still transferred, but free GPU memory only once, so
        ``offload_summary_bytes[name] - offload_summary_duplicate_bytes.get(name, 0)``
        is the per-group GPU saving. Only groups with duplicates are listed.
        """
        return self._offload_summary_duplicate_bytes

    def flush(self):
        """Flush all staged chunks to the backward queue in reverse order."""
        # Ensure all virtual pipeline stages have the same number of chunks
        if len(self._stages[0]) == len(self._stages[-1]):
            lens = [len(e) for e in self._stages]
            assert min(lens) == max(lens), "All stages must have same chunk count"
            # Clear the last stage and push all chunks in reverse order for backward
            self._stages[-1] = []
            for chunks in reversed(self._stages):
                for chunk in chunks:
                    self.push(chunk)
            # Clear all stages after flushing
            for i in range(self._vpp):
                self._stages[i] = []

    def disable_offload(self):
        """Disable the offload."""
        debug_rank("disable_offload")
        self.do_offload = False
        for chunk in self._cached_chunks_forward:
            chunk.do_offload = False

    def enable_offload(self):
        """Enable the offload."""
        debug_rank("enable_offload")
        self.do_offload = True
        for chunk in self._cached_chunks_forward:
            chunk.do_offload = True

    def post_warmup_callback(self, process_group: Optional[torch.distributed.ProcessGroup] = None):
        """Callback after warmup."""
        # pylint: disable=bad-builtin
        debug_rank("post_warmup_callback")
        self._is_warmup = False
        assert len(self._cached_chunks_forward) == len(
            self._cached_chunks_backward
        ), "Cached chunks forward and backward must have the same length"
        for chunk in self._cached_chunks_forward:
            chunk.is_warmup = False
            assert (
                chunk in self._cached_chunks_backward
            ), "Chunk not found in cached chunks backward"
            # Update the offload margin to the maximum number of deduplicated groups
            self._offload_margin = max(self._offload_margin, chunk.get_max_deduplicated_groups())
            debug_rank(f"offload margin {self._offload_margin}")
        # Find the last group with the same name in the cached chunks backward
        last_group_with_same_name = {}
        for chunk_idx, chunk in enumerate(reversed(self._cached_chunks_backward)):
            for group in chunk.offload_groups:
                last_group_with_same_name[group._name] = group
        # Mark the last group with the same name as not offloadable to make sure
        # the reloading won't block the main stream.
        for name, group in last_group_with_same_name.items():
            if self._offload_margin > 0:
                group.offload = False
                group.is_offload_margin = True
                self._offload_margin -= 1
                debug_rank(f"setting offload to false for group {name} at chunk index {chunk_idx}")
            else:
                break
        assert self._offload_margin == 0, "Offload margin is not 0"
        # Disable the groups to meet the delta offload bytes across PP ranks.
        keep_on_gpu_bytes = self._pp_rank * self._delta_offload_bytes_across_pp_ranks
        for chunk in self._cached_chunks_backward:
            for group in chunk.offload_groups:
                if group.offload and keep_on_gpu_bytes > 0:
                    debug_rank(f"group {group._name} offload {group.offload} \
                        keep_on_gpu_bytes {keep_on_gpu_bytes}")
                    keep_on_gpu_bytes -= group.total_offload_bytes
                    group.offload = False
        # Disable the later groups to meet the activation offload fraction.
        for chunk in self._cached_chunks_backward:
            eligible_offload_groups = [
                group
                for group in chunk.offload_groups
                if group.offload and group.total_offload_bytes > 0
            ]
            offloaded_groups_count = len(eligible_offload_groups)
            disabled_groups_count = int(
                offloaded_groups_count * (1 - self._activation_offload_fraction)
            )
            debug_rank(f"Disabled {disabled_groups_count}/{offloaded_groups_count} groups")
            # Prefer keeping earlier forward groups offloaded because releasing
            # those activations sooner gives the longest memory-pressure relief.
            for group in reversed(eligible_offload_groups):
                if disabled_groups_count > 0:
                    disabled_groups_count -= 1
                    group.offload = False
                else:
                    break
        # Warn about source bytes copied to CPU more than once within a single group.
        # Once one view takes the whole-storage path, every other copy from that
        # storage in the group is redundant. The copies are left in place -- this
        # is only a diagnostic. This summary is gathered with the offload bytes
        # below so post-warmup reporting needs only one object collective.
        local_duplicate_summary = defaultdict(lambda: [0, 0])
        for chunk in self._cached_chunks_forward:
            for group in chunk.offload_groups:
                if group.offload and group.duplicate_storage_tensor_count > 0:
                    local_duplicate_summary[group._name][0] += group.duplicate_storage_tensor_count
                    local_duplicate_summary[group._name][1] += group.duplicate_storage_bytes
        # Dump the offload information
        total_tensor_count = {}
        total_offload_bytes = {}
        # Redundant bytes inside total_offload_bytes, over the same chunks, so a
        # consumer can reduce the summary to one copy per storage.
        duplicate_offload_bytes = {}
        for chunk in self._cached_chunks_forward:
            for group in chunk.offload_groups:
                debug_rank(f"chunk {chunk} group {group} offload {group.offload}")
                if group.offload:
                    if group._name not in total_tensor_count:
                        total_tensor_count[group._name] = 0
                    total_tensor_count[group._name] += group.total_tensor_count
                    if group._name not in total_offload_bytes:
                        total_offload_bytes[group._name] = 0
                    total_offload_bytes[group._name] += group.total_offload_bytes
                    if group.duplicate_storage_bytes > 0:
                        duplicate_offload_bytes[group._name] = (
                            duplicate_offload_bytes.get(group._name, 0)
                            + group.duplicate_storage_bytes
                        )
            # Stop statistics at the first backward chunk after which 1F1B is running,
            # where the memory cost will not increase anymore.
            if chunk is self._cached_chunks_backward[0]:
                break
        debug_rank(f"total_tensor_count {total_tensor_count}")
        debug_rank(f"total_offload_bytes {total_offload_bytes}")
        debug_rank(f"duplicate_offload_bytes {duplicate_offload_bytes}")
        # Cache summary for downstream consumers (e.g., unit tests).
        self._offload_summary_bytes = dict(total_offload_bytes)
        self._offload_summary_total_bytes = int(sum(total_offload_bytes.values()))
        self._offload_summary_duplicate_bytes = dict(duplicate_offload_bytes)
        print_offload_summary_table(
            total_offload_bytes,
            {name: tuple(summary) for name, summary in local_duplicate_summary.items()},
            process_group=process_group,
        )

    def push(self, handler):
        """Add a chunk handler to the backward queue."""
        debug_rank(f"pushing handler {handler}")
        self._queue.append(handler)
        if self._is_warmup:
            self._cached_chunks_backward.append(handler)

    def pop_backward_chunk(self, name=None):
        """Get the next non-empty backward chunk containing the group with the given name."""
        self._cur_backward_chunk = None
        debug_rank(f"popping backward chunk {self._cached_chunks_index_backward}")
        debug_rank(f"cached chunks backward {self._cached_chunks_backward}")
        for idx, handler in enumerate(
            self._cached_chunks_backward[self._cached_chunks_index_backward :]
        ):
            self._cached_chunks_index_backward += 1
            if not handler.is_empty_chunk(name):
                self._cur_backward_chunk = (
                    handler  # set the first non-empty chunk as the current backward chunk
                )
                debug_rank(f"handler {handler} at index {idx} is not empty")
                break
        assert self._cur_backward_chunk is not None, "No non-empty chunk found"

    def front_backward_chunk(self, name=None):
        """Get the first non-empty backward chunk containing the group with the given name."""
        for idx, handler in enumerate(
            self._cached_chunks_backward[self._cached_chunks_index_backward :]
        ):
            if not handler.is_empty_chunk(name):
                debug_rank(f"front handler {handler} at index {idx}")
                return handler
        return None

    def init_model_chunk_offload_handler(
        self,
        pp_rank,
        vp_size,
        vp_stage,
        min_offloaded_tensor_size=1024 * 1024,
        delta_offload_bytes_across_pp_ranks=0,
        activation_offload_fraction: float = 1.0,
        max_inflight_offloads: Optional[int] = None,
        buffer_size_gib: float = 0.0,
    ):
        """
        Initialize a chunk offload handler for a model chunk (microbatch).

        Args:
            pp_rank: Pipeline parallel rank
            vp_size: Virtual pipeline size
            vp_stage: Virtual pipeline stage index (None means stage 0)
            min_offloaded_tensor_size: Minimum tensor size (in elements) to offload
            delta_offload_bytes_across_pp_ranks:
                Difference of offload bytes across PP ranks to balance the offload load.
            activation_offload_fraction: Fraction of eligible groups to offload, in range [0, 1].
            max_inflight_offloads: If set, cap pending offloads per group name before main
                wait_event; see ``fine_grained_offloading_max_inflight_offloads`` on
                ``TransformerConfig``.
            buffer_size_gib: Fixed shared pinned capacity per rank; zero disables it.
        """
        if not self._is_warmup:
            return

        vp_size = 1 if vp_size is None else vp_size
        if self._stages is None:
            self._vpp = vp_size
            self._stages = [[] for _ in range(vp_size)]

        self._delta_offload_bytes_across_pp_ranks = delta_offload_bytes_across_pp_ranks
        self._pp_rank = pp_rank
        self._activation_offload_fraction = activation_offload_fraction

        if vp_stage is None:
            cur_vpp_rank = 0
        else:
            cur_vpp_rank = vp_stage

        # Flush staged chunks when reaching the last virtual pipeline stage
        if cur_vpp_rank == self._vpp - 1:
            self.flush()

        if self._offload_buffer_size_gib is None:
            if buffer_size_gib:
                self._cpu_tensor_pool.configure_fixed_buffer(int(buffer_size_gib * 2**30))
            self._offload_buffer_size_gib = buffer_size_gib
        elif buffer_size_gib != self._offload_buffer_size_gib:
            raise ValueError(
                "All offload chunks on a rank must share the same pinned buffer budget"
            )

        # Use shared CPU storage so the budget is per rank, not per chunk.
        cur_chunk = ChunkOffloadHandler(
            min_offloaded_tensor_size,
            self._cpu_tensor_pool,
            max_inflight_offloads=max_inflight_offloads,
            activation_offload_fraction=activation_offload_fraction,
        )
        debug_rank(f"init_model_chunk_offload_handler {cur_chunk}")
        self._stages[cur_vpp_rank].append(cur_chunk)
        # For the last stage, push immediately and flush
        if cur_vpp_rank == self._vpp - 1:
            self.push(cur_chunk)
            self.flush()
        self._cur_forward_chunk = cur_chunk
        cur_chunk.vpp_rank = cur_vpp_rank
        self._cached_chunks_forward.append(cur_chunk)

    def enter_block_capture(self, keep_last_group=False):
        """Serve a whole-block (chunk-wise) TE CUDA graph capture.

        ``keep_last_group``: keep the last group of every name resident per slot (see
        ``_block_capture_keep_last_groups``; ``fine_grained_offloading_graph_keep_last_group``).

        With chunk-wise graphs the offload hooks run only inside the captured block, so
        nothing drives this manager at replay and every slot's graphs must be self-contained:
        each capture-time model-chunk forward gets its own handler cloned from the warm-up
        policy (``begin_block_capture_chunk``) with host buffers no other slot reuses (fresh
        pinned tensors, or with ``fine_grained_offloading_buffer_size_gib`` a range of the fixed
        pinned buffer reserved for the capture), a backward reloads only its own groups (no
        cross-slot prefetch), and the reload waits are recorded inside the backward graph.
        Handlers created while a stream is capturing are kept alive because the captured copies
        address their host buffers.
        """
        if self._is_warmup:
            assert self._cached_chunks_forward, (
                "Chunk-wise CUDA graphs with fine-grained activation offloading need at "
                "least one eager warm-up iteration (cuda_graph_warmup_steps >= 1) to record the "
                "offload policy before capture."
            )
            # The capture may precede the reset() that would normally close the warm-up.
            self.post_warmup_callback()
        # Sources an eager step still holds until their copies are done (record_stream does
        # not protect them) are dropped by a later offload hook, and from here on none runs:
        # the capture's hooks do not poll and a replay runs no Python. Wait for the copies and
        # drop the sources now, before the capture allocates.
        for group in self._groups_holding_sources:
            group.release_offload_sources(wait_stream=torch.cuda.current_stream())
        self._groups_holding_sources = []
        self._block_capture = True
        self._block_capture_keep_last_group = keep_last_group
        self._block_capture_forward_active = False
        self.block_static_storages = set()
        # A fresh capture starts from the warm-up marks, never from a previous capture's ends.
        self._block_capture_decoder_end = {}
        self._block_capture_forward_end = {}
        # The eager warm-up marked where the decoder's groups and the model-chunk forward's
        # groups end on each stage's template (mark_decoder_groups_end /
        # mark_forward_groups_end), so the first capture-time forward of a stage already knows
        # the range keep_last_group applies to; a capture-time forward refreshes it.
        for template in self._cached_chunks_forward:
            vpp_rank = getattr(template, 'vpp_rank', 0)
            if vpp_rank not in self._block_capture_decoder_end:
                if template._decoder_group_end is not None:
                    self._block_capture_decoder_end[vpp_rank] = template._decoder_group_end
            if vpp_rank not in self._block_capture_forward_end:
                if template._forward_group_end is not None:
                    self._block_capture_forward_end[vpp_rank] = template._forward_group_end
        # The eager warm-up filled the shared host pool, and nothing takes from it while graphs
        # own the offloads: every captured slot addresses pinned buffers of its own. Hand the
        # pool's tensors back before the capture allocates those buffers (same shapes, so the
        # host allocator serves them from the returned blocks) instead of holding both for the
        # run. An eager step after a failed or released capture refills the pool on demand; the
        # fixed pinned buffer is shared with the capture and stays (clear() leaves it alone).
        self._cpu_tensor_pool.clear(empty_cuda_cache=False)

    def exit_block_capture(self, captured=True):
        """Leave the whole-block capture mode.

        After a successful capture (``captured``) the graphs carry every offload and reload of
        the step; code that still runs eagerly after a replay (the post-process of fixed-length
        chunk graphs) gets no handler. A capture that raised leaves the eager policy in charge.
        """
        self._block_capture = False
        self._block_capture_forward_active = False
        self.block_static_storages = set()
        self._block_graphs_captured = captured
        if not captured:
            self._block_capture_live_chunks = []
            # Transformer Engine disables the offload around its warm-up pass and skips the
            # re-enabling hook when that pass raises.
            self.enable_offload()
        else:
            # Every slot keeps host buffers of its own for as long as the graphs live, so the
            # pinned total grows with the captured slots, not with the microbatches in flight.
            host_buffers = [
                host_buffer
                for handler in self._block_capture_live_chunks
                for host_buffer in handler._block_capture_host_buffers
            ]
            if host_buffers:
                pinned_bytes = sum(
                    buffer.numel() * buffer.element_size() for buffer in host_buffers
                )
                logger.info(
                    "Activation offloading: rank %d pinned %.2f GiB of host memory in %d "
                    "buffers for the offloads of %d captured block forwards.",
                    safe_get_rank(),
                    pinned_bytes / 2**30,
                    len(host_buffers),
                    len(self._block_capture_live_chunks),
                )
            elif self._cpu_tensor_pool.uses_fixed_buffer:
                # With a fixed pinned buffer the capture reserves a range of it instead.
                reserved_bytes = self._cpu_tensor_pool.get_pool_status()["fixed_buffer"][
                    "graph_reserved_bytes"
                ]
                if reserved_bytes:
                    logger.info(
                        "Activation offloading: rank %d reserved %.2f GiB of the fixed pinned "
                        "buffer for the offloads of %d captured block forwards.",
                        safe_get_rank(),
                        reserved_bytes / 2**30,
                        len(self._block_capture_live_chunks),
                    )
        self._cur_forward_chunk = None
        self._cur_backward_chunk = None

    def release_block_capture(self):
        """Forget the captured block graphs once they are deleted: eager forwards get their
        offload handlers again and the pinned host buffers of the deleted slots are released
        (a fixed pinned buffer keeps the range the capture reserved for its lifetime)."""
        self._block_graphs_captured = False
        self._block_capture_live_chunks = []

    def mark_decoder_groups_end(self):
        """Record, on the warm-up template, where the decoder chunk's groups end.

        Called when a decoder chunk's eager forward returns; the groups the post-process (MTP,
        LM head) or a backward-time recompute adds to the same template afterwards are not the
        decoder's. ``begin_block_capture_chunk`` reads it through ``enter_block_capture`` for the
        first capture-time forward of a stage, before any ``end_block_capture_chunk`` recorded
        the decoder's end from a capture-time forward.
        """
        if self._block_capture or self._block_graphs_captured:
            return
        handler = self._cur_forward_chunk
        if handler is None or not handler.is_warmup or handler._decoder_group_end is not None:
            return
        handler._decoder_group_end = handler._offloaded_group_index

    def mark_forward_groups_end(self):
        """Record, on the warm-up template, where the eager model-chunk forward's groups end.

        Called when the model chunk's eager forward returns (after the post-process on the last
        stage); the groups a backward-time recompute adds to the same template afterwards belong
        to no captured forward. The post-process callable's handler (``continue_current``) keeps
        its last groups within ``[decoder end, forward end)``.
        """
        if self._block_capture or self._block_graphs_captured:
            return
        handler = self._cur_forward_chunk
        if handler is None or not handler.is_warmup or handler._forward_group_end is not None:
            return
        handler._forward_group_end = handler._offloaded_group_index

    def register_block_static_input(self, tensor):
        """Protect a captured callable's static input storage from the offload release."""
        if not self._block_capture or tensor is None or tensor.numel() == 0:
            # An empty tensor has no storage of its own (data_ptr 0 would match every
            # released storage).
            return
        try:
            self.block_static_storages.add(tensor.untyped_storage().data_ptr())
        except (AttributeError, NotImplementedError, RuntimeError):
            # Storage-less wrappers (fake / functional tensors) are never released.
            return

    def is_block_static_storage(self, tensor):
        """Whether ``tensor`` shares the storage of a captured callable's static input."""
        if not self._block_capture or not self.block_static_storages:
            return False
        try:
            return tensor.untyped_storage().data_ptr() in self.block_static_storages
        except (AttributeError, NotImplementedError, RuntimeError):
            return False

    def begin_block_capture_chunk(self, vp_stage, continue_current=False):
        """Open the handler of one capture-time model-chunk forward (see enter_block_capture).

        ``continue_current`` is set by the post-process callable (MTP, LM head, loss): it extends
        the decoder forward of the same slot, so its handler is cloned from the same template
        and resumes at the decoder's last group, the post-process groups coming after the
        decoder's exactly like in the eager forward that recorded the template. It is a handler
        of its own, not the decoder's: Transformer Engine captures the two callables as separate
        graphs, and a graph may neither prefetch the other graph's groups nor wait on events
        recorded in the other capture.
        """
        if not self._block_capture:
            return
        # The group hooks serve this forward; a backward-time recompute (after
        # end_block_capture_chunk) gets no handler.
        self._block_capture_forward_active = True
        if not self.do_offload:
            # Transformer Engine's capture warm-up runs with offloading disabled
            # (pre_warmup_hook): serve no handler rather than a stale one.
            self._cur_forward_chunk = None
            return
        vpp_rank = 0 if vp_stage is None else vp_stage
        resume_index = 0
        if continue_current:
            resume_index = self._block_capture_decoder_end.get(vpp_rank)
            assert resume_index is not None, (
                "The post-process callable was captured before a decoder chunk of virtual "
                f"pipeline stage {vpp_rank}."
            )
        template = next(
            (c for c in self._cached_chunks_forward if getattr(c, 'vpp_rank', 0) == vpp_rank), None
        )
        assert (
            template is not None
        ), f"no warm-up offload handler recorded for virtual pipeline stage {vpp_rank}"
        handler = ChunkOffloadHandler(
            template.min_offloaded_tensor_size,
            self._cpu_tensor_pool,
            max_inflight_offloads=template._max_inflight_offloads,
        )
        handler.is_warmup = False
        handler.vpp_rank = vpp_rank
        handler._max_group_size = template._max_group_size
        for group in template.offload_groups:
            clone = OffloadTensorGroup(group._name)
            clone.offload = group.offload
            # A margin group takes no reload slot (bulk_offload), so a prefetch step is not
            # spent on a resident group.
            clone.is_offload_margin = group.is_offload_margin
            clone.use_cpu_pool = False  # no shape-keyed pool: its buffers recycle across slots
            clone.total_offload_bytes = group.total_offload_bytes
            clone.total_tensor_count = group.total_tensor_count
            handler.offload_groups.append(clone)
        handler._offloaded_group_index = resume_index
        if self._block_capture_keep_last_group:
            # The decoder keeps the last groups of its own range, the post-process those of the
            # rest of the eager forward: neither owns the backward-time recompute groups that
            # the warm-up appended after the forward returned.
            end = (
                self._block_capture_forward_end.get(vpp_rank)
                if continue_current
                else self._block_capture_decoder_end.get(vpp_rank)
            )
            self._block_capture_keep_last_groups(handler, resume_index, end)
        if torch.cuda.is_current_stream_capturing():
            self._block_capture_live_chunks.append(handler)
        self._cur_forward_chunk = handler

    @staticmethod
    def _block_capture_keep_last_groups(handler, start, end):
        """Keep the last group of every name in ``offload_groups[start:end]`` on the GPU.

        A slot's backward graph cannot be prefetched by the previous slot's backward (there is no
        cross-slot prefetch inside self-contained graphs), so the first group it consumes would be
        reloaded synchronously; the eager policy keeps the schedule's last groups resident for
        the same reason. ``end`` is None until the decoder's group range of this virtual stage is
        known (recorded after its first capture-time forward).
        """
        groups = handler.offload_groups[start:end]
        seen = set()
        for group in reversed(groups):
            if group._name not in seen:
                seen.add(group._name)
                group.offload = False
                # Resident like the eager policy's margin groups: no reload slot, so the backward's
                # LIFO prefetch steps are spent on offloaded groups only.
                group.is_offload_margin = True

    def end_block_capture_chunk(self, record_decoder_end=True):
        """Close a capture-time forward: release the pending offloaded blocks (the forward graph
        has joined the D2H stream) and, for a decoder forward, remember where its groups end."""
        if not self._block_capture:
            return
        self._block_capture_forward_active = False
        handler = self._cur_forward_chunk
        if handler is None:
            return
        handler._block_capture_release(keep=0)
        if record_decoder_end:
            self._block_capture_decoder_end[handler.vpp_rank] = handler._offloaded_group_index
        else:
            # A post-process forward ends where the model chunk's forward ends.
            self._block_capture_forward_end[handler.vpp_rank] = handler._offloaded_group_index

    def pop_forward_chunk(self, name=None):
        """Get the next forward pass chunk handler."""
        debug_rank(f"pop_forward_chunk {self._cur_forward_chunk}")
        if self._block_capture:
            # One handler per capture-time model-chunk forward (begin_block_capture_chunk);
            # none for a backward-time recompute (end_block_capture_chunk has run), whose
            # hooks would otherwise offload or reload inside the backward graph.
            return self._cur_forward_chunk if self._block_capture_forward_active else None
        if not self.do_offload:
            return self._cur_forward_chunk
        if self._block_graphs_captured:
            # Eager post-process after a chunk graph replay: its groups stay on the GPU, as
            # eager keeps the schedule's last groups resident; binding them to the warm-up
            # handlers would offload them without a prefetch (and mismatch the chunks under VPP).
            return None
        while not self._is_warmup and (
            self._cur_forward_chunk is None or self._cur_forward_chunk.finish_all_groups(name)
        ):
            if self._cached_chunks_index_forward >= len(self._cached_chunks_forward):
                self._cur_forward_chunk = None
                break
            self._cur_forward_chunk = self._cached_chunks_forward[self._cached_chunks_index_forward]
            self._cached_chunks_index_forward += 1
            debug_rank(f"new cur_forward_chunk {self._cur_forward_chunk}")
        return self._cur_forward_chunk

    def cur_forward_chunk(self):
        """Get the current forward pass chunk handler."""
        if self._block_capture and not self._block_capture_forward_active:
            # Backward-time recompute inside a whole-block capture: no handler (see
            # pop_forward_chunk), so group commits and the saved-tensor hooks are no-ops.
            return None
        return self._cur_forward_chunk

    def cur_backward_chunk(self):
        """Get the current backward pass chunk handler."""
        return self._cur_backward_chunk

    def mark_not_offload(self, tensor: torch.Tensor):
        """Mark the current forward chunk as not offloadable."""
        if tensor is not None:
            # TE marks some tensors with _TE_do_not_offload; this local flag
            # gives Megatron-owned tensors the same opt-out path.
            tensor._do_not_offload = True

    def __enter__(self):
        """Enter context manager to enable activation offloading hooks."""
        debug_rank("----__enter__")
        cur_forward_chunk = self.cur_forward_chunk()
        if cur_forward_chunk is None or not cur_forward_chunk.do_offload:
            return
        from megatron.core.extensions.transformer_engine import cpu_offload

        if cpu_offload is not None:
            cpu_offload.CPUOffloadEnabled = True
        else:
            raise RuntimeError("TE CPU offload is not available")
        self.inside_context = True
        self._saved_tensors_hooks.__enter__()

    def __exit__(self, *args: Any):
        """Exit context manager and restore original tensor saving behavior."""
        debug_rank("----__exit__")
        cur_forward_chunk = self.cur_forward_chunk()
        if cur_forward_chunk is None or not cur_forward_chunk.do_offload:
            return
        from megatron.core.extensions.transformer_engine import cpu_offload

        if cpu_offload is not None:
            cpu_offload.CPUOffloadEnabled = False
        else:
            raise RuntimeError("TE CPU offload is not available")
        self.inside_context = False
        self._saved_tensors_hooks.__exit__()

    def on_save_for_backward(self, tensor: torch.Tensor) -> Any:
        """
        Hook called when autograd saves a tensor for backward pass.
        Returns a tag to identify the tensor later.
        """
        debug_rank(f"------on_save_for_backward {tensor.shape}")
        assert self.inside_context, "Must be inside offload context"
        return self.cur_forward_chunk().tensor_push(tensor)

    def on_get_saved_tensor(self, saved_state: Any) -> torch.Tensor:
        """
        Hook called when autograd retrieves a saved tensor during backward pass.
        Returns the actual tensor (potentially reloading from CPU).
        """
        debug_rank("----on_get_saved_tensor")
        return self.cur_backward_chunk().tensor_pop(saved_state)


class ChunkOffloadHandler:
    """
    Handles activation offloading and reloading for a single pipeline chunk (microbatch).
    Manages tensor groups, coordinates asynchronous GPU-CPU transfers, and handles synchronization.
    """

    # Minimum fraction of the underlying storage bytes a non-contiguous view must
    # cover before offloading the storage instead of gathering the view: the
    # storage path trades D2H/H2D bytes on the copy engines for skipping the
    # gather kernel and its temporary GPU buffer, which only pays off when the
    # view spans most of the storage.
    BASE_OFFLOAD_MIN_COVERAGE = 0.5

    @_otel_trace_fn('activation_offload', 'megatron.activation.offload')
    def offload(self, src_tensor, pin_memory=True, use_cpu_pool=True, stream=None):
        """Offload.

        A non-contiguous view that covers most of its underlying storage is
        offloaded as the flat storage (a plain memcpy plus the view's
        (size, stride, storage_offset) metadata) instead of being gathered into a
        temporary contiguous copy. The base is resolved through
        ``untyped_storage()`` rather than ``._base`` because autograd hands the
        saved-tensor hooks a detach()-ed alias (e.g. CheckpointWithoutOutput's
        saved input), which drops the view metadata but not the storage.
        """
        debug_rank("--------offload")

        view_meta = self._get_offload_view_meta(src_tensor)
        if view_meta is not None:
            # Flat alias of the full storage; contiguous by construction.
            src_tensor = torch.empty(0, dtype=src_tensor.dtype, device=src_tensor.device).set_(
                src_tensor.untyped_storage()
            )
        elif not src_tensor.is_contiguous():
            src_tensor = src_tensor.contiguous()

        # Variable-shape MoE groups bypass the shape/dtype cache, but can share
        # the fixed byte buffer. Preserve a boolean ownership flag for reload.
        use_cpu_pool = use_cpu_pool or (pin_memory and self.cpu_tensor_pool.uses_fixed_buffer)
        if use_cpu_pool:
            cpu_backup = self.cpu_tensor_pool.allocate(
                src_tensor.shape, dtype=src_tensor.dtype, stream=stream
            )
        else:
            cpu_backup = torch.empty(
                src_tensor.shape, dtype=src_tensor.dtype, device="cpu", pin_memory=pin_memory
            )
            if PipelineOffloadManager.get_instance()._block_capture:
                # Captured D2H/H2D copies address this buffer for as long as the graphs live;
                # a freed pinned block would be handed to a later allocation.
                self._block_capture_host_buffers.append(cpu_backup)

        cpu_backup.copy_(src_tensor, non_blocking=pin_memory)
        state = (src_tensor.device, cpu_backup, use_cpu_pool, view_meta)
        return state

    @classmethod
    def _get_offload_view_meta(cls, tensor):
        """Describe a full-storage transfer, or return None for a logical tensor copy."""
        if not tensor.is_contiguous():
            storage_bytes = tensor.untyped_storage().nbytes()
            element_size = tensor.element_size()
            if (
                storage_bytes % element_size == 0
                and tensor.numel() * element_size >= cls.BASE_OFFLOAD_MIN_COVERAGE * storage_bytes
            ):
                return (tensor.size(), tensor.stride(), tensor.storage_offset())
        return None

    @staticmethod
    def _allocate_reload_buffer(state):
        """An empty GPU buffer for an offloaded ``state``, allocated on the current stream."""
        dev, cpu_backup, _, _ = state
        return torch.empty(
            cpu_backup.size(), dtype=cpu_backup.dtype, layout=cpu_backup.layout, device=dev
        )

    @_otel_trace_fn('activation_offload', 'megatron.activation.reload')
    def reload(self, state, non_blocking=None, stream=None, *, destination=None):
        """Copy an offloaded ``state`` back to the GPU on the current stream.

        ``destination`` is the buffer to copy into; when ``None`` it is allocated on the
        current stream. ``stream`` is the one the pinned source is released against.
        """
        debug_rank("------reload")
        dev, cpu_backup, use_cpu_pool, view_meta = state
        gpu_tensor = self._allocate_reload_buffer(state) if destination is None else destination
        if non_blocking is None:
            non_blocking = cpu_backup.is_pinned()
        gpu_tensor.copy_(cpu_backup, non_blocking=non_blocking)
        if use_cpu_pool:
            self.cpu_tensor_pool.free(cpu_backup, stream=stream)
        if view_meta is not None:
            size, stride, storage_offset = view_meta
            gpu_tensor = gpu_tensor.as_strided(size, stride, storage_offset)
        return gpu_tensor

    def __init__(
        self,
        min_offloaded_tensor_size,
        cpu_tensor_pool,
        max_inflight_offloads: Optional[int] = None,
        activation_offload_fraction: float = 1.0,
    ):
        self.do_offload = True

        # Group management for batching offload/reload operations
        self.offload_groups = []
        self._offloaded_group_index = 0
        # Groups to be offloaded.
        self._groups_to_offload = []
        # Groups to be reloaded.
        self._groups_to_reload = []
        # Tensor count for the current group.
        self._tensor_count_current_group = 0
        # Maximum number of groups to offload or reload.
        self._max_group_size = 0
        # Groups being reloaded.
        self._reloading_group = []
        # Counter for special torch tensor types (FakeTensor, FunctionalTensor)
        self.torch_tensor_count = 0
        self.d2h_stream = PipelineOffloadManager.get_instance().d2h_stream
        self.h2d_stream = PipelineOffloadManager.get_instance().h2d_stream
        self.min_offloaded_tensor_size = min_offloaded_tensor_size
        self.cpu_tensor_pool = cpu_tensor_pool
        self.is_warmup = True
        self._activation_offload_fraction = activation_offload_fraction
        self._warmup_groups_by_name: Dict[str, int] = defaultdict(int)
        # Max per-group-name inflight offloads not yet joined on the main stream (None = off).
        self._max_inflight_offloads = max_inflight_offloads
        # group_name -> FIFO of offload events for that name (same cap for every name).
        self._offload_pending_by_name: Dict[str, deque] = defaultdict(deque)
        # Whole-block capture bookkeeping (PipelineOffloadManager.enter_block_capture): the
        # host buffers the captured copies address and the indices of the offload_groups the
        # backward already reloaded.
        self._block_capture_host_buffers = []
        self._block_capture_consumed = set()
        # (group, forced-release tensors) whose GPU blocks wait for their D2H copies to be
        # joined by the main stream before they are released (in-graph recycling).
        self._block_capture_pending_release = []
        # Warm-up template only: group index where the decoder chunk's groups end
        # (PipelineOffloadManager.mark_decoder_groups_end), None until marked.
        self._decoder_group_end = None
        # Warm-up template only: group index where the eager model-chunk forward's groups end
        # (PipelineOffloadManager.mark_forward_groups_end), None until marked.
        self._forward_group_end = None

    def reset(self):
        """Reset the chunk offload handler."""
        self._offloaded_group_index = 0
        self._groups_to_offload = []
        self._groups_to_reload = []
        self._tensor_count_current_group = 0
        self._reloading_group = []
        # Clear the pending-event FIFO at iter boundary so we never wait on
        # an event recorded in a previous (non-captured) iteration.
        self._offload_pending_by_name.clear()

    def find_group_with_name(
        self, groups: list[OffloadTensorGroup], name: str, start_index: int = 0
    ):
        """Find the group with the given name starting from the given index."""
        return next((group for group in groups[start_index:] if group._name == name), None)

    def is_empty_chunk(self, name=None):
        """Check if this chunk has no tensors to manage."""
        debug_rank(f"------is_empty_chunk {self._max_group_size}")
        if name is not None:
            return self.find_group_with_name(self.offload_groups, name) is None
        return self._max_group_size == 0

    def finish_all_groups(self, name=None) -> bool:
        """Return whether this handler has no remaining group named ``name``."""
        debug_rank(
            f"------finish_all_groups {self} {self._max_group_size} {self._offloaded_group_index}"
        )
        assert name is not None, "Name is required"
        return (
            self.find_group_with_name(self.offload_groups, name, self._offloaded_group_index)
            is None
        )

    def find_next_group(self, name=None):
        """Find the next group with the given name."""
        assert name is not None, "Name is required"
        return self.find_group_with_name(self.offload_groups, name, self._offloaded_group_index)

    @staticmethod
    def _can_manage_tensor_for_offload(tensor):
        """Return whether the tensor can be managed by activation offload hooks."""
        torch_stray_tensor = isinstance(
            tensor,
            (
                torch._subclasses.fake_tensor.FakeTensor,
                torch._subclasses.functional_tensor.FunctionalTensor,
            ),
        )
        return (
            not isinstance(tensor, torch.nn.Parameter)
            and not torch_stray_tensor
            and tensor.device.type == "cuda"
        )

    def tensor_push(self, tensor):
        """Push tensor to the offload handler."""
        if not self._can_manage_tensor_for_offload(tensor):
            return tensor

        # Assign unique tag based on group index and position within group
        tensor_tag = (self._offloaded_group_index, self._tensor_count_current_group)
        self._tensor_count_current_group += 1
        self.offload_groups[self._offloaded_group_index - 1].push_tensor(tensor_tag, tensor)
        debug_rank(f"--------tensor_push {tensor_tag}")
        return tensor_tag

    def tensor_pop(self, tensor_tag):
        """Pop tensor from the offload handler."""
        if isinstance(tensor_tag, torch.Tensor):
            debug_rank(f"--------tensor_pop passthrough tensor {tensor_tag.shape}")
            return tensor_tag
        debug_rank(f"--------tensor_pop {tensor_tag}")
        group_id, idx = tensor_tag
        tensor = self.offload_groups[group_id - 1].pop_tensor(tensor_tag)
        # If tensor is offloaded (stored as tuple), reload it
        if isinstance(tensor, tuple):
            tensor = self.reload(tensor)
        debug_rank(f"--------tensor_pop {tensor.shape}")
        return tensor

    def tensor_need_offloading_checker(self, tensor):
        """Check if the tensor needs to be offloaded."""
        debug_rank("tensor_need_offloading_checker")
        if not self._can_manage_tensor_for_offload(tensor):
            return False
        if is_checkpoint_without_output_tensor(tensor):
            return False
        if _te_do_not_offload(tensor):
            return False
        if is_checkpoint_without_output_tensor(tensor):
            return False
        if tensor.numel() < self.min_offloaded_tensor_size:
            return False
        # Respect tensor's offload preference if specified
        if getattr(tensor, "_TE_do_not_offload", False) or getattr(
            tensor, "_do_not_offload", False
        ):
            return False
        if getattr(tensor, "_do_not_offload", False):
            return False
        # Whole-block capture: a captured callable's static input (the block's hidden_states
        # sample arg, shared by the first layer's input / residual) is kept alive by TE for the
        # slot and refreshed at replay; releasing it would leave the graph a 0-byte input, and
        # copying it out and back is useless.
        if PipelineOffloadManager.get_instance().is_block_static_storage(tensor):
            return False
        return True

    def bulk_offload_group(self, group_to_offload):
        """offload a group of tensors recorded in tensor_push()."""
        debug_rank("------bulk_offload_group")
        nvtx_msg = "activation offloading " + group_to_offload._name
        nvtx_range_push(nvtx_msg)
        block_capture = PipelineOffloadManager.get_instance()._block_capture
        sources = []
        with torch.cuda.stream(self.d2h_stream):
            if self.is_warmup:
                self._collect_offload_info(group_to_offload)
            for tensor_tag, tensor_on_device in group_to_offload._tensors.items():
                if self.tensor_need_offloading_checker(tensor_on_device):
                    state = self.offload(
                        tensor_on_device,
                        use_cpu_pool=group_to_offload.use_cpu_pool,
                        stream=self.d2h_stream,
                    )
                    if block_capture:
                        # Inside a capture a block freed with a foreign-stream use is only
                        # recycled after the capture ends. Keep the source alive instead and
                        # free it on the main stream once that stream has joined the copy
                        # (_block_capture_release), so the forward graph reuses the memory.
                        # That hold covers every source, also one record_stream cannot protect.
                        sources.append(tensor_on_device)
                    else:
                        # record_stream on the view marks the shared storage
                        # allocation, so this also covers base-storage offloads.
                        tensor_on_device.record_stream(self.d2h_stream)
                        if not _allocator_tracks_storage(tensor_on_device):
                            # record_stream was a no-op: once the last reference is dropped, the
                            # producer's stream may reuse the memory before this copy reads it.
                            group_to_offload.hold_offload_source(tensor_on_device)
                    group_to_offload.push_tensor(tensor_tag, state)
            group_to_offload.record_offload_event(self.d2h_stream)
        if block_capture:
            group_to_offload._block_capture_sources = sources
        elif group_to_offload._unrecorded_sources and not (
            is_graph_capturing() or torch.cuda.is_current_stream_capturing()
        ):
            # A hold made during capture is dropped by the reload in the backward capture; its
            # event cannot be queried from an eager hook.
            PipelineOffloadManager.get_instance().track_held_offload_sources(group_to_offload)
        nvtx_range_pop(nvtx_msg)
        # Under full-iteration CG capture, the main stream may not wait on d2h
        # events; optional max-inflight enqueues each group's offload event and
        # has main wait on older events for this group name when its pending
        # count exceeds the cap (each name is tracked separately).
        if self._max_inflight_offloads is not None:
            gname = group_to_offload._name
            self._offload_pending_by_name[gname].append(group_to_offload._offload_event)
            self._drain_offload_pending(gname)

    def _collect_offload_info(self, group):
        """Discover eligible bytes and duplicate storage even when warmup skips the copy."""
        if group._offload_info_collected:
            return
        storage_records = defaultdict(
            lambda: {
                "storage_bytes": 0,
                "transfer_count": 0,
                "full_storage_count": 0,
                "transferred_bytes": 0,
            }
        )
        for tensor in group._tensors.values():
            if not self.tensor_need_offloading_checker(tensor):
                continue
            storage = tensor.untyped_storage()
            # A strided view routed through the whole-storage path and a contiguous
            # tensor spanning its whole storage both copy every storage byte, so any
            # further copy from that storage within the group is redundant (e.g. two
            # autograd aliases of one hidden_states saved by two linears).
            full_storage = self._get_offload_view_meta(tensor) is not None or _covers_whole_storage(
                tensor
            )
            num_bytes = storage.nbytes() if full_storage else tensor.numel() * tensor.element_size()
            group.update_offload_info(num_bytes)
            record = storage_records[(tensor.device, storage.data_ptr(), storage.nbytes())]
            record["storage_bytes"] = storage.nbytes()
            record["transfer_count"] += 1
            record["full_storage_count"] += int(full_storage)
            record["transferred_bytes"] += num_bytes
        self._set_duplicate_storage_info(group, storage_records)
        group._offload_info_collected = True

    @staticmethod
    def _set_duplicate_storage_info(group, storage_records):
        """Calculate exact redundant bytes for storages copied in full by this group."""
        duplicate_tensor_count = 0
        duplicate_bytes = 0
        for record in storage_records.values():
            # Without a full-storage copy, finding overlap between arbitrary
            # strided logical views requires real storage-address analysis.
            if record["full_storage_count"] == 0:
                continue
            storage_duplicate_bytes = record["transferred_bytes"] - record["storage_bytes"]
            if storage_duplicate_bytes > 0:
                duplicate_tensor_count += record["transfer_count"] - 1
                duplicate_bytes += storage_duplicate_bytes
        group.set_duplicate_storage_info(duplicate_tensor_count, duplicate_bytes)

    def get_max_deduplicated_groups(self):
        """Get the maximum number of deduplicated groups."""
        count_modules = []
        for group in self.offload_groups:
            if group._name not in count_modules:
                count_modules.append(group._name)
        return len(count_modules)

    def bulk_reload_group(self):
        """Reload the next offloaded group: allocate the GPU buffers on the current
        (consumer) stream, copy into them on the H2D stream.

        The buffer's allocation stream decides which allocator pool it returns to when
        the backward frees it. Allocated on the H2D stream, those blocks could only be reused
        by later reloads; allocated on the consumer stream, they recirculate like any other
        activation. Stream order: the H2D stream waits for the consumer stream (a fresh block
        may still be in use there) and, outside CUDA-graph capture, for the group's offload
        event; the consumer waits for the group's reload event before its first use.
        """
        debug_rank("----bulk_reload_group")
        group_to_reload = self._groups_to_reload[-1]
        # GPU-resident or already-consumed groups still occupy a reload slot.
        # Consume only this slot: skipping ahead to the next CPU-backed group
        # would reload activations before backward reaches their neighboring
        # group, accumulating unused activations on GPU under partial offload.
        if not self._group_has_offloaded_tensor(group_to_reload):
            self._groups_to_reload.pop()
            return
        nvtx_msg = "activation reloading " + group_to_reload._name
        nvtx_range_push(nvtx_msg)
        consumer_stream = torch.cuda.current_stream()
        staged = [
            (tensor_tag, state, self._allocate_reload_buffer(state))
            for tensor_tag, state in group_to_reload._tensors.items()
            if isinstance(state, tuple)  # only tensors that were offloaded
        ]
        self.h2d_stream.wait_stream(consumer_stream)
        if not is_graph_capturing():
            # The offload event is recorded outside the graph; under capture the H2D stream is
            # already ordered behind the capturing stream (on_group_start_backward).
            group_to_reload.wait_offload_event(self.h2d_stream)
        with torch.cuda.stream(self.h2d_stream):
            for tensor_tag, state, gpu_tensor in staged:
                recovered_tensor = self.reload(
                    state, stream=self.h2d_stream, destination=gpu_tensor
                )
                debug_rank(f"----recovered_tensor {recovered_tensor.shape}")
                group_to_reload.push_tensor(tensor_tag, recovered_tensor)
            group_to_reload.record_reload_event(self.h2d_stream)
        # The copies are complete before the consumer can see the reloaded tensors. Outside
        # capture, the consumer stream waits for them before the held sources are dropped;
        # under capture the reload is ordered behind the forward's copies, as for the H2D wait.
        if is_graph_capturing():
            group_to_reload.release_offload_sources(force=True)
        else:
            group_to_reload.release_offload_sources(wait_stream=consumer_stream)
        group_to_reload._reload_graph_task_id = _capturing_graph_task_id()
        self._groups_to_reload.pop()
        # Add the group to the reloading group to wait for the reload event.
        self._reloading_group.append(group_to_reload)
        nvtx_range_pop(nvtx_msg)

    def _group_has_offloaded_tensor(self, group):
        """Return True if the group has tensors currently offloaded to CPU."""
        return any(isinstance(state, tuple) for state in group._tensors.values())

    def pre_reload_last_layer(self):
        """Pre-reload the last layer of this chunk to hide reload latency."""
        debug_rank("pre_reload_last_layer")
        debug_rank(f"len(self._groups_to_reload) {len(self._groups_to_reload)}")
        if len(self._groups_to_reload) > 0:
            # Reload the last group (last layer) early
            self.bulk_reload_group()

    def should_bulk_offload(self, group):
        """Determine if the current group should be offloaded."""
        assert group in self._groups_to_offload, f"Group {group} is not pending offload"
        debug_rank(f"should_bulk_offload {self.is_warmup} {group.offload}")
        if self.is_warmup:
            # Count every occurrence separately for each module name, including
            # empty/ineligible groups. This keeps corresponding core_attn and
            # attn_proj occurrences aligned instead of splitting their shared
            # storage dependency with a quota across all module names.
            previous_count = self._warmup_groups_by_name[group._name]
            self._warmup_groups_by_name[group._name] += 1
            selected = math.ceil(
                (previous_count + 1) * self._activation_offload_fraction
            ) > math.ceil(previous_count * self._activation_offload_fraction)
            self._collect_offload_info(group)
            return selected and group.total_offload_bytes > 0
        # Don't offload if the group is marked as not offloadable
        if not group.offload:
            return False

        if PipelineOffloadManager.get_instance()._block_capture:
            # Whole-block capture: no cross-slot lookahead, the policy decides alone.
            return True
        # Check if next backward chunk is this chunk (for last pipeline stage)
        next_backward_chunk = PipelineOffloadManager.get_instance().front_backward_chunk(
            group._name
        )
        if next_backward_chunk is not None and next_backward_chunk is self:
            # Don't offload the last group with the same name if it's about to be used immediately
            if self.find_next_group(group._name) is None:
                debug_rank(f"next group {group._name} is not found")
                return False

        return True

    def bulk_offload(self, name, forced_released_tensors):
        """Offload a group of tensors and optionally release their GPU memory."""
        debug_rank("----bulk_offload")
        # CUDA graph scoped modules can create several pending groups before a
        # commit runs, so match by name instead of assuming LIFO order.
        group_to_offload = self.find_group_with_name(self._groups_to_offload, name)
        assert group_to_offload is not None, f"Group {name} not found in {self._groups_to_offload}"
        # Fraction/PP-delta resident groups retain slots to prevent early reloads.
        # Margin groups instead provide the initial prefetch opportunities. Their
        # backward markers still trigger reloads, but their slots must not consume
        # those opportunities (e.g. attn_norm commits after core_attn).
        if not group_to_offload.is_offload_margin:
            self._groups_to_reload.append(group_to_offload)
        if self.should_bulk_offload(group_to_offload):
            self.bulk_offload_group(group_to_offload)
            if PipelineOffloadManager.get_instance()._block_capture:
                self._block_capture_pending_release.append(
                    (group_to_offload, list(forced_released_tensors))
                )
                lag = 1 if self._max_inflight_offloads is None else self._max_inflight_offloads
                self._block_capture_release(keep=lag)
            # Manually release tensors not auto-freed by torch GC
            elif len(forced_released_tensors) > 0:
                cur_stream = torch.cuda.current_stream()
                for release_tensor in forced_released_tensors:
                    if self.tensor_need_offloading_checker(release_tensor):
                        # Ensure tensor is not in use before freeing
                        release_tensor.record_stream(cur_stream)
                        release_tensor.untyped_storage().resize_(0)
        # A group commit is consumed even when policy keeps its tensors on GPU.
        self._groups_to_offload.remove(group_to_offload)

    def _block_capture_release(self, keep=0):
        """Free the GPU blocks of offloaded groups older than the ``keep`` most recent ones.

        The main (capture) stream first waits on the group's D2H event, so the dependency is part
        of the graph and the freed blocks can be handed to later allocations of the same forward
        graph. ``keep`` groups stay pending so their copies overlap the following layers.
        """
        while len(self._block_capture_pending_release) > keep:
            group, forced = self._block_capture_pending_release.pop(0)
            torch.cuda.current_stream().wait_event(group._offload_event)
            for release_tensor in forced:
                # The checker also keeps the callable's static input storage (a layer input
                # shared with TE's hidden_states sample arg) intact.
                if self.tensor_need_offloading_checker(release_tensor):
                    release_tensor.untyped_storage().resize_(0)
            group._block_capture_sources = []

    def _drain_offload_pending(self, group_name: str) -> None:
        """For ``group_name``, have the main stream wait on older D2H events
        when that name's pending count exceeds ``_max_inflight_offloads``
        (same cap for every name; 0 = wait on each commit for that name)."""
        if self._max_inflight_offloads is None:
            return
        cur = torch.cuda.current_stream()
        q = self._offload_pending_by_name[group_name]
        while len(q) > self._max_inflight_offloads:
            old_evt = q.popleft()
            cur.wait_event(old_evt)

    def on_group_commit_forward(self, name, forced_released_tensors):
        """Called at the end of a layer group's forward pass to trigger offloading."""
        if not self.do_offload:
            return
        debug_rank(f"--on_group_commit_forward {name}")
        self._release_copied_offload_sources()
        # Wait for compute to finish before starting offload
        self.d2h_stream.wait_stream(torch.cuda.current_stream())
        self.bulk_offload(name, forced_released_tensors)

    @staticmethod
    def _release_copied_offload_sources():
        """Drop the held offload sources of every chunk whose D2H copies have finished."""
        PipelineOffloadManager.get_instance().release_copied_offload_sources()

    def bulk_reload(self):
        """Reload the next group of tensors from CPU to GPU."""
        debug_rank("--bulk_reload")
        if len(self._groups_to_reload) > 0:
            # Reload the next layer group
            self.bulk_reload_group()
        elif not PipelineOffloadManager.get_instance()._block_capture:
            # Pre-load the last layer of the next backward chunk to hide latency. Not inside a
            # whole-block capture: a slot's graphs must not depend on another slot's buffers.
            next_backward_chunk = PipelineOffloadManager.get_instance().front_backward_chunk()
            # Don't pre-reload the last layer if the next backward chunk hasn't finished fprop yet.
            if (
                next_backward_chunk is not None
                and next_backward_chunk._offloaded_group_index
                == next_backward_chunk._max_group_size
            ):
                next_backward_chunk.pre_reload_last_layer()

    def _block_capture_group_for_backward(self, name):
        """Group whose tensors the running commit-backward of ``name`` is about to consume.

        Groups of one name are consumed in the reverse of their forward order (layers unwind
        backwards), so it is the latest not yet consumed group of that name among the groups this
        handler's forward visited. Groups of different names may interleave differently in
        backward than in forward, which is why the lookup is per name rather than a single cursor.
        """
        for index in range(self._offloaded_group_index - 1, -1, -1):
            if index in self._block_capture_consumed:
                continue
            if self.offload_groups[index]._name == name:
                self._block_capture_consumed.add(index)
                return self.offload_groups[index]
        return None

    def _block_capture_reload_group(self, group):
        """Reload ``group`` now (block capture: the consumer follows immediately).

        Same as ``bulk_reload_group`` but for a group that is not necessarily the most recently
        offloaded one: the backward of a layer may consume its groups in another order than the
        forward committed them.
        """
        self._groups_to_reload.remove(group)
        self._groups_to_reload.append(group)
        self.h2d_stream.wait_stream(torch.cuda.current_stream())
        self.bulk_reload_group()

    def on_group_commit_backward(self, name):
        """
        Called at the end of a layer group's backward pass.
        Ensures correct chunk is active and synchronizes reloads.
        """
        if not self.do_offload:
            return
        debug_rank("--on_group_commit_backward")
        self._release_copied_offload_sources()
        if PipelineOffloadManager.get_instance()._block_capture:
            # Whole-block capture: the autograd context names this handler and the cursor names
            # the group. Reload it now if no in-graph prefetch covered it, and record its wait
            # inside the backward graph (the reload is part of the graph).
            PipelineOffloadManager.get_instance()._cur_backward_chunk = self
            group = self._block_capture_group_for_backward(name)
            if group is not None and group in self._groups_to_reload:
                self._block_capture_reload_group(group)
            if group is not None and group in self._reloading_group:
                group.wait_reload_event(torch.cuda.current_stream())
                self._reloading_group.remove(group)
            return
        cur_backward_chunk = PipelineOffloadManager.get_instance().cur_backward_chunk()
        # Switch to this chunk if it's not already current
        if cur_backward_chunk is not self:
            PipelineOffloadManager.get_instance().pop_backward_chunk(name)
        cur_backward_chunk = PipelineOffloadManager.get_instance().cur_backward_chunk()
        assert cur_backward_chunk is self, f"Chunk mismatch {cur_backward_chunk} {self}"
        # Wait for reload to complete before using tensors. During CUDA graph capture, a
        # reload captured by an earlier callable is ordered by that graph's tail H2D join
        # and its event cannot be awaited here. Reload slots can also place a reload and
        # its consumer in the same captured backward (e.g. GPU-resident groups consuming
        # slots on the last pipeline stage); that graph has no H2D join before the consumer,
        # so the reload event must still be awaited.
        if len(self._reloading_group) > 0:
            capturing = is_graph_capturing()
            graph_task_id = _capturing_graph_task_id() if capturing else None
            for reloading_group in self._reloading_group:
                if reloading_group._name == name:
                    if not capturing or (
                        graph_task_id is not None
                        and reloading_group._reload_graph_task_id == graph_task_id
                    ):
                        reloading_group.wait_reload_event(torch.cuda.current_stream())
                    self._reloading_group.remove(reloading_group)
                    break

    def on_group_start_forward(self, name):
        """
        Called at the start of a layer group's forward pass.
        Increments group index and prepares for offloading.
        """
        if not self.do_offload:
            return
        debug_rank(f"--on_group_start_forward {name}")
        self._release_copied_offload_sources()
        self._offloaded_group_index = self._offloaded_group_index + 1
        if self.is_warmup:
            self.offload_groups.append(OffloadTensorGroup(name))
            self._max_group_size = max(self._max_group_size, self._offloaded_group_index)
            debug_rank(f"max group size {self._max_group_size}")
        else:
            for group in self.offload_groups[self._offloaded_group_index - 1 :]:
                if group._name == name:
                    break
                self._offloaded_group_index = self._offloaded_group_index + 1
        self._tensor_count_current_group = 0
        group = self.offload_groups[self._offloaded_group_index - 1]
        self._groups_to_offload.append(group)
        debug_rank(f"groups to offload {self._groups_to_offload}")
        return group

    def on_group_start_backward(self, current_group=None):
        """
        Called when backward reaches the group's forward-start marker.
        The group's internal backward has run; preload the next backward group.
        """
        if not self.do_offload:
            return
        debug_rank(f"--on_group_start_backward {self}")
        self._release_copied_offload_sources()
        self.h2d_stream.wait_stream(torch.cuda.current_stream())
        # The forward-start marker runs after this group's internal backward.
        # At backward entry, a GPU-resident final group may still have its slot
        # queued. Remove it before scheduling the next group. If an earlier
        # pre_reload_last_layer()/bulk_reload() already consumed it, the top is
        # a different group and must be left for bulk_reload() below.
        if (
            current_group is not None
            and len(self._groups_to_reload) > 0
            and self._groups_to_reload[-1] is current_group
        ):
            # A completed backward group must not retain CPU-backed tensors.
            assert not self._group_has_offloaded_tensor(current_group), (
                f"Group {current_group._name} still has offloaded tensors queued after "
                "its backward pass."
            )
            self._groups_to_reload.pop()
        self.bulk_reload()


def fine_grained_offloading_disable_offload():
    """Disable the offload."""
    debug_rank("fine_grained_offloading_disable_offload")
    PipelineOffloadManager.get_instance().disable_offload()


def fine_grained_offloading_enable_offload():
    """Enable the offload."""
    debug_rank("fine_grained_offloading_enable_offload")
    PipelineOffloadManager.get_instance().enable_offload()


class FineGrainedOffloadingGroupCommitFunction(torch.autograd.Function):
    """
    Identity operation that marks the end of a layer group for offload synchronization.
    Triggers offload during forward and synchronizes reload during backward.
    """

    @staticmethod
    def forward(ctx, tensor, cur_forward_chunk, name, forced_released_tensors, delay_offload):
        # pylint: disable=missing-function-docstring
        debug_rank("FineGrainedOffloadingGroupCommitFunction forward")

        if delay_offload and PipelineOffloadManager.get_instance().defer_group_commits:
            # Queue eligible D2H work until the caller flushes the delayed groups.
            PipelineOffloadManager.get_instance().push_offload_groups(
                cur_forward_chunk.on_group_commit_forward, name, forced_released_tensors
            )
        else:
            cur_forward_chunk.on_group_commit_forward(name, forced_released_tensors)
        ctx.cpu_offload_handler = cur_forward_chunk
        ctx.name = name
        return tensor

    @staticmethod
    def backward(ctx, *grad_output):
        # pylint: disable=missing-function-docstring
        debug_rank("FineGrainedOffloadingGroupCommitFunction backward")

        cpu_offload_handler = ctx.cpu_offload_handler
        cpu_offload_handler.on_group_commit_backward(ctx.name)
        return grad_output + (None, None, None, None)


def fine_grained_offloading_group_offload(
    tensor, name, forced_released_tensors=None, delay_offload=False
):
    """
    Specify the tensors to be released after offloading.
    forced_released_tensors is a list of tensors to be released after offloading.
    The tensors will be untyped_storage().resize_(0) after offloading.
    Note: specify the tensors only when they are not automatically released by torch gc.
    """
    # Be permissive: callers may pass a tuple/list of outputs (e.g., (q, k, v)).
    # We only need to insert a single identity op into the autograd graph; applying
    # it to the first tensor output is sufficient and keeps callers' code minimal.
    if forced_released_tensors is None:
        forced_released_tensors = []
    if isinstance(tensor, tuple):
        if len(tensor) == 0:
            return tensor
        offloaded0 = fine_grained_offloading_group_offload(
            tensor[0],
            name=name,
            forced_released_tensors=forced_released_tensors,
            delay_offload=delay_offload,
        )
        return (offloaded0,) + tensor[1:]
    if isinstance(tensor, list):
        if len(tensor) == 0:
            return tensor
        offloaded0 = fine_grained_offloading_group_offload(
            tensor[0],
            name=name,
            forced_released_tensors=forced_released_tensors,
            delay_offload=delay_offload,
        )
        return [offloaded0] + tensor[1:]

    cur_forward_chunk = PipelineOffloadManager.get_instance().cur_forward_chunk()
    if cur_forward_chunk is None:
        return tensor
    if not torch.is_grad_enabled():
        # The no-grad forward of an activation checkpoint saves nothing, so nothing is copied
        # out: the group's inputs still belong to the checkpoint, which recomputes from them in
        # the backward pass. Read here, at the call site: autograd runs every Function.forward
        # (and with it on_group_commit_forward) with grad mode off.
        forced_released_tensors = []
    return FineGrainedOffloadingGroupCommitFunction.apply(
        tensor, cur_forward_chunk, name, forced_released_tensors, delay_offload
    )


def fine_grained_offloading_group_flush_delayed_groups():
    """Flush the delayed groups."""
    debug_rank("fine_grained_offloading_group_flush_delayed_groups")
    PipelineOffloadManager.get_instance().flush_delayed_groups()


class FineGrainedOffloadingGroupStartFunction(torch.autograd.Function):
    """
    Identity operation that marks the start of a layer group for offload/reload.
    Prepares for offload during forward and triggers reload during backward.
    """

    @staticmethod
    def forward(ctx, tensor, cpu_offload_handler, name):
        # pylint: disable=missing-function-docstring
        ctx.cpu_offload_handler = cpu_offload_handler
        debug_rank("FineGrainedOffloadingGroupStartFunction forward")

        ctx.offload_group = cpu_offload_handler.on_group_start_forward(name)
        # return the identical tensor
        return tensor

    @staticmethod
    def backward(ctx, grad_output):
        # pylint: disable=missing-function-docstring
        debug_rank("FineGrainedOffloadingGroupStartFunction backward")
        cpu_offload_handler = ctx.cpu_offload_handler
        cpu_offload_handler.on_group_start_backward(ctx.offload_group)
        return grad_output, None, None, None


def fine_grained_offloading_group_start(tensor, name=None):
    """Mark the start of a layer group and prepare for offload/reload."""
    cur_forward_chunk = PipelineOffloadManager.get_instance().pop_forward_chunk(name=name)
    if cur_forward_chunk is None:
        return tensor
    return FineGrainedOffloadingGroupStartFunction.apply(tensor, cur_forward_chunk, name)


class FineGrainedOffloadingBlockBackwardStartFunction(torch.autograd.Function):
    """Identity op at a whole-block callable's output: fork the H2D stream when its backward
    graph starts, so the tail join in ``backward_record`` never depends on uncaptured work.
    A backward may reload nothing: a resident slot (every group kept on the GPU by the policy),
    or a fully recomputed block, whose forward ran under TE's checkpoint without saving group
    tensors and whose backward-time recompute runs the group hooks as no-ops (the manager
    serves no handler once ``end_block_capture_chunk`` closed the capture-time forward)."""

    @staticmethod
    def forward(ctx, tensor) -> torch.Tensor:
        # pylint: disable=missing-function-docstring
        return tensor

    @staticmethod
    def backward(ctx, grad_output):
        # pylint: disable=missing-function-docstring
        if torch.cuda.is_current_stream_capturing():
            PipelineOffloadManager.get_instance().h2d_stream.wait_stream(
                torch.cuda.current_stream()
            )
        return (grad_output,)


class FineGrainedActivationOffloadingInterface:
    """Interface for fine-grained activation offloading."""

    def __init__(self, offload: bool, tensor: torch.Tensor, name: str):
        self.offload = offload
        self.tensor = tensor
        self.name = name

    def __enter__(self):
        """Enter context manager to enable activation offloading hooks."""
        if self.offload:
            self.tensor = fine_grained_offloading_group_start(self.tensor, self.name)
            PipelineOffloadManager.get_instance().__enter__()
        return self.tensor

    def __exit__(self, *args: Any):
        """Exit context manager to disable activation offloading hooks."""
        if self.offload:
            PipelineOffloadManager.get_instance().__exit__()

    @staticmethod
    def init_chunk_handler(
        pp_rank,
        vp_size,
        vp_stage,
        min_offloaded_tensor_size,
        delta_offload_bytes_across_pp_ranks,
        activation_offload_fraction,
        max_inflight_offloads: Optional[int] = None,
        buffer_size_gib: float = 0.0,
    ):
        """Initialize the chunk handler, called at the start of a microbatch forward pass."""
        PipelineOffloadManager.get_instance().init_model_chunk_offload_handler(
            pp_rank,
            vp_size,
            vp_stage,
            min_offloaded_tensor_size,
            delta_offload_bytes_across_pp_ranks,
            activation_offload_fraction,
            max_inflight_offloads=max_inflight_offloads,
            buffer_size_gib=buffer_size_gib,
        )

    @staticmethod
    def get_context(flag):
        """Get the fine-grained offload context"""
        return PipelineOffloadManager.get_instance() if flag else nullcontext()

    def group_offload(self, tensor, forced_released_tensors=None, delay_offload=False):
        """Group offload the tensors."""
        if self.offload:
            return fine_grained_offloading_group_offload(
                tensor, self.name, forced_released_tensors, delay_offload
            )
        return tensor

    @staticmethod
    def mark_not_offload(tensor: torch.Tensor):
        """Mark the tensor as not offloadable."""
        PipelineOffloadManager.get_instance().mark_not_offload(tensor)

    @staticmethod
    def reset(process_group: Optional[torch.distributed.ProcessGroup] = None):
        """Reset the chunk handler."""
        PipelineOffloadManager.get_instance().reset(process_group=process_group)

    @staticmethod
    def reset_instance():
        """Reset the singleton instance."""
        PipelineOffloadManager.reset_instance()

    @staticmethod
    def flush_delayed_groups():
        """Flush the delayed groups."""
        PipelineOffloadManager.get_instance().flush_delayed_groups()

    @staticmethod
    def disable_offload():
        """Disable the offload."""
        PipelineOffloadManager.get_instance().disable_offload()

    @staticmethod
    def enable_offload():
        """Enable the offload."""
        PipelineOffloadManager.get_instance().enable_offload()

    @staticmethod
    def enter_block_capture(keep_last_group=False):
        """Enter the whole-block (chunk-wise) TE CUDA graph capture mode."""
        PipelineOffloadManager.get_instance().enter_block_capture(keep_last_group=keep_last_group)

    @staticmethod
    def exit_block_capture(captured=True):
        """Leave the whole-block TE CUDA graph capture mode."""
        PipelineOffloadManager.get_instance().exit_block_capture(captured=captured)

    @staticmethod
    def release_block_capture():
        """Forget the captured block graphs after they were deleted."""
        PipelineOffloadManager.get_instance().release_block_capture()

    @staticmethod
    def block_capture_forward_start():
        """Fork the D2H stream into a whole-block capture at the forward's start, so the join in
        ``forward_record`` is valid even when no group offloads anything (a fork is free)."""
        if torch.cuda.is_current_stream_capturing():
            PipelineOffloadManager.get_instance().d2h_stream.wait_stream(
                torch.cuda.current_stream()
            )

    @staticmethod
    def block_capture_backward_start(output):
        """Attach the H2D-stream fork to the whole-block callable's primary output."""
        if isinstance(output, tuple):
            return (FineGrainedOffloadingBlockBackwardStartFunction.apply(output[0]), *output[1:])
        if isinstance(output, list):
            return [FineGrainedOffloadingBlockBackwardStartFunction.apply(output[0]), *output[1:]]
        return FineGrainedOffloadingBlockBackwardStartFunction.apply(output)

    @staticmethod
    def begin_block_capture_chunk(vp_stage, continue_current=False):
        """Open the offload handler of one capture-time model-chunk forward."""
        PipelineOffloadManager.get_instance().begin_block_capture_chunk(
            vp_stage, continue_current=continue_current
        )

    @staticmethod
    def end_block_capture_chunk(record_decoder_end=True):
        """Close a capture-time forward: release pending blocks; a decoder records its group end."""
        PipelineOffloadManager.get_instance().end_block_capture_chunk(record_decoder_end)

    @staticmethod
    def register_block_static_input(tensor):
        """Keep a captured callable's static input storage out of the offload release."""
        PipelineOffloadManager.get_instance().register_block_static_input(tensor)

    @staticmethod
    def mark_decoder_groups_end():
        """Mark, on the warm-up template, where the decoder chunk's groups end (eager only)."""
        PipelineOffloadManager.get_instance().mark_decoder_groups_end()

    @staticmethod
    def mark_forward_groups_end():
        """Mark, on the warm-up template, where the model-chunk forward's groups end (eager
        only)."""
        PipelineOffloadManager.get_instance().mark_forward_groups_end()
