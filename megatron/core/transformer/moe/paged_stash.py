# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import logging
from collections import deque
from contextlib import nullcontext
from typing import Any, NamedTuple

import torch

from megatron.core._rank_utils import log_single_rank
from megatron.core.extensions.transformer_engine import is_grouped_tensor_marked
from megatron.core.full_cuda_graph import FullCudaGraphWrapper
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.tensor_parallel.random import is_checkpoint_without_output_tensor
from megatron.core.transformer.moe.ops.paged_stash import (
    GLOBAL_BLOCK_SIZE,
    GLOBAL_MAX_BLOCKS,
    paged_stash_copy_kernel,
    paged_stash_pop_kernel,
)
from megatron.core.transformer.moe.token_dispatcher import nccl_ep_release_context
from megatron.core.utils import get_attr_wrapped_model

logger = logging.getLogger(__name__)

# One retry only, and it is enough: prepare_for_rerun clears the capacity factor (dropless, so no
# receive budget to exceed) and disables paged stashing, so the retry cannot fail either way.
_MAX_RERUN_ATTEMPTS = 2

# Dtypes the paged-stash Triton copy kernels address natively. Anything else is
# moved as uint8 bytes; see _stash_buffer_dtype().
_STASH_NATIVE_DTYPES = (
    torch.float64,
    torch.float32,
    torch.float16,
    torch.bfloat16,
    torch.int64,
    torch.int32,
    torch.int16,
    torch.int8,
    torch.uint8,
    torch.bool,
)

SCALE_INV_BLOCK_SIZE = 32


def _stash_buffer_dtype(dtype: torch.dtype) -> torch.dtype:
    """Dtype of the stash buffer that holds tensors of ``dtype``.

    Dtypes the Triton copy kernels address natively are stashed as-is. Anything else (FP8,
    FP4, ...) is byte-copied as uint8, which only preserves the shape for 1-byte dtypes.
    """
    if dtype in _STASH_NATIVE_DTYPES:
        return dtype
    if dtype.itemsize != 1:
        raise ValueError(
            f"Paged stash cannot byte-copy {dtype} (itemsize {dtype.itemsize}); "
            "add it to _STASH_NATIVE_DTYPES if Triton supports it."
        )
    return torch.uint8


class PagedStashBuffer:
    """
    A paged stash buffer with page-level memory management.
    Supports both CUDA and optional pinned host buffer for overflow fallback.

    Buffers are organized as [num_pages, page_size, hidden_size].
    Uses per-buffer free lists (circular buffer) tracked as two-element state: [0]=CUDA, [1]=host.
    """

    def __init__(
        self,
        num_tokens,
        hidden_size,
        page_size,
        device,
        overflow,
        host_spill,
        dtype,
        num_tokens_host=0,
    ):
        """
        Args:
            num_tokens: Maximum number of tokens the CUDA buffer can hold
            hidden_size: Hidden dimension size
            page_size: Number of tokens per page
            device: Device for the buffer
            overflow: Overflow flag tensor (shared across all buffers)
            host_spill: Global flag set to 1 if any stash used pinned host (shared)
            dtype: Data type
            num_tokens_host: If > 0, allocate pinned host buffer with this many tokens for
                spillover.
        """
        self.hidden_size = hidden_size
        self.page_size = page_size
        self.device = device
        self.dtype = dtype
        self.overflow = overflow  # GPU flag (shared)
        self.host_spill = host_spill

        # CUDA buffer
        self.num_cuda_pages = (num_tokens + page_size - 1) // page_size
        self.total_cuda_tokens = self.num_cuda_pages * page_size
        self.cuda_buffer = torch.empty(
            (self.total_cuda_tokens, hidden_size), dtype=dtype, device=device
        )

        # Host buffer (pinned), optional
        self.num_host_pages = (
            (num_tokens_host + page_size - 1) // page_size if num_tokens_host > 0 else 0
        )
        self.total_host_tokens = self.num_host_pages * page_size if self.num_host_pages > 0 else 0
        if self.num_host_pages > 0:
            self.host_buffer = torch.empty(
                (self.total_host_tokens, hidden_size), dtype=dtype, device='cpu', pin_memory=True
            )
        else:
            self.host_buffer = None

        # Free list state: shape (2,) index 0 = CUDA, 1 = host (all in device memory for kernel)
        self.free_list_head = torch.zeros(2, dtype=torch.int64, device=device)
        self.free_list_tail = torch.tensor(
            [self.num_cuda_pages, self.num_host_pages], dtype=torch.int64, device=device
        )
        self.free_list_capacity = torch.tensor(
            [self.num_cuda_pages, self.num_host_pages], dtype=torch.int64, device=device
        )

        # Free list arrays (device memory): page IDs for each buffer
        self.free_list_cuda = torch.arange(self.num_cuda_pages, dtype=torch.int64, device=device)
        if self.num_host_pages > 0:
            self.free_list_host = torch.arange(
                self.num_host_pages, dtype=torch.int64, device=device
            )
        else:
            self.free_list_host = torch.empty(0, dtype=torch.int64, device=device)

        # Pre-allocated reset values (CUDA graph safe: no allocation in reset())
        self._reset_tail = torch.tensor(
            [self.num_cuda_pages, self.num_host_pages], dtype=torch.int64, device=device
        )
        self._reset_free_list_cuda = torch.arange(
            self.num_cuda_pages, dtype=torch.int64, device=device
        )
        if self.num_host_pages > 0:
            self._reset_free_list_host = torch.arange(
                self.num_host_pages, dtype=torch.int64, device=device
            )
        else:
            self._reset_free_list_host = None

    def reset(self):
        """Reset both CUDA and host free lists (CUDA graph safe: no new allocations)."""
        self.free_list_cuda.copy_(self._reset_free_list_cuda)
        self.free_list_head.zero_()
        self.free_list_tail.copy_(self._reset_tail)
        if self._reset_free_list_host is not None:
            self.free_list_host.copy_(self._reset_free_list_host)

    def __repr__(self):
        return (
            f"PagedStashBuffer(num_cuda_pages={self.num_cuda_pages}, "
            f"num_host_pages={self.num_host_pages}, "
            f"page_size={self.page_size}, hidden_size={self.hidden_size}, "
            f"device={self.device}, dtype={self.dtype})"
        )


class PagedTensor:
    """
    A paged tensor that stores data in pages within a paged stash buffer.
    """

    def __init__(
        self,
        tensor,
        num_tokens_tensor=None,
        avg_num_tokens: int = None,
        vp_stage=None,
        original_shape=None,
        schedule_layer_no=None,
        is_columnwise_scale_inv=None,
        max_num_tokens=None,
        hidden_size=None,
        page_size=64,
        offload_tokens: int = 0,
        pinned_offload_buffer=None,
    ):
        """
        Args:
            tensor: The tensor to store
            num_tokens_tensor: Scalar tensor containing actual number of tokens
            vp_stage: Virtual pipeline stage
            layer_name: Name of the layer
            max_num_tokens: Maximum number of tokens
            hidden_size: Hidden size
            page_size: Number of tokens per page
            offload_tokens: Number of tokens offloaded to pinned buffer.
            pinned_offload_buffer: Pinned CPU buffer used for offloaded tokens.
        """
        self._tensor = tensor
        self._original_tensor = None
        assert (
            num_tokens_tensor is not None
            and isinstance(num_tokens_tensor, torch.Tensor)
            and num_tokens_tensor.numel() == 1
        )
        self.num_tokens_tensor = num_tokens_tensor
        self.avg_num_tokens = avg_num_tokens
        self.vp_stage = vp_stage
        self.schedule_layer_no = schedule_layer_no
        self.is_columnwise_scale_inv = is_columnwise_scale_inv
        self.max_num_tokens = max_num_tokens
        self.hidden_size = hidden_size
        self.page_size = page_size
        self.offload_tokens = offload_tokens
        self._pinned_offload_buffer = pinned_offload_buffer
        self._recording_rows: int | None = None
        self._recording_restore_event: torch.cuda.Event | None = None

        # Original tensor information
        self.original_shape = list(tensor.shape) if original_shape is None else original_shape
        self.element_size = tensor.element_size()
        self.dtype = tensor.dtype
        self.device = tensor.device

        # Calculate number of pages needed
        self.max_num_pages = (self.max_num_tokens + page_size - 1) // page_size  # Ceiling division

        # Page record / spill flag: allocated here; zeroed in offload_to_stash (pack stream).
        self.page_record = torch.empty(self.max_num_pages, dtype=torch.int64, device=self.device)
        self.spilled_to_host = torch.empty(1, dtype=torch.int64, device=self.device)

    @property
    def schedule_layer(self):
        """Get the schedule layer."""
        return self.schedule_layer_no

    def stash_for_recording(self, valid_rows: int, offload_stream: torch.cuda.Stream | None):
        """Keep only the valid suffix on GPU while recording the eager schedule."""
        self._recording_rows = valid_rows
        prefix_rows = min(valid_rows, self.offload_tokens)
        prefix_elements = prefix_rows * self.hidden_size
        valid_elements = valid_rows * self.hidden_size
        source = self._tensor
        suffix = torch.empty(valid_elements - prefix_elements, dtype=self.dtype, device=self.device)
        if prefix_rows:
            assert self._pinned_offload_buffer is not None and offload_stream is not None
            offload_stream.wait_stream(torch.cuda.current_stream())
            source.record_stream(offload_stream)
            suffix.record_stream(offload_stream)
            # Keep both pieces ordered on the same stream, even when backward runs
            # on another compute stream or the pinned reservation is later reused.
            with torch.cuda.stream(offload_stream):
                prefix = source[:prefix_elements].view(prefix_rows, self.hidden_size)
                self._pinned_offload_buffer[:prefix_rows].copy_(prefix, non_blocking=True)
                suffix.copy_(source[prefix_elements:valid_elements])
        else:
            suffix.copy_(source[:valid_elements])
        suffix.grouped_tensor_scale_inv = self.is_columnwise_scale_inv
        self._tensor = suffix

    def restore_from_recording(self, offload_stream: torch.cuda.Stream | None):
        """Reassemble the valid recording rows and restore zero padding once."""
        valid_rows = self._recording_rows
        assert valid_rows is not None
        prefix_rows = min(valid_rows, self.offload_tokens)
        valid_elements = valid_rows * self.hidden_size
        total_elements = torch.Size(self.original_shape).numel()
        suffix = self._tensor
        # Padding kernels do not support every single-byte activation dtype.
        if suffix.element_size() == 1:
            suffix = suffix.view(torch.uint8)
        if prefix_rows:
            assert self._pinned_offload_buffer is not None and offload_stream is not None
            restored = torch.empty(total_elements, dtype=suffix.dtype, device=self.device)
            offload_stream.wait_stream(torch.cuda.current_stream())
            restored.record_stream(offload_stream)
            prefix_elements = prefix_rows * self.hidden_size
            with torch.cuda.stream(offload_stream):
                # Use the original dtype for the pinned-to-device prefix copy.
                prefix = (
                    restored[:prefix_elements].view(self.dtype).view(prefix_rows, self.hidden_size)
                )
                prefix.copy_(self._pinned_offload_buffer[:prefix_rows], non_blocking=True)
                # stash_for_recording registered suffix storage on this stream.
                restored[prefix_elements:valid_elements].copy_(suffix)
                restored[valid_elements:].zero_()
            self._recording_restore_event = offload_stream.record_event()
        else:
            restored = torch.nn.functional.pad(suffix, (0, total_elements - valid_elements))
        self._tensor = restored.view(self.dtype)
        self._recording_rows = None

    def offload_to_stash(
        self,
        paged_stash_buffer: PagedStashBuffer,
        block_size: int = GLOBAL_BLOCK_SIZE,
        max_blocks: int = GLOBAL_MAX_BLOCKS,
        *,
        offload_stream: torch.cuda.Stream | None = None,
    ):
        """Offload the paged tensor to paged stash buffer and optionally pinned CPU memory.

        ``block_size`` is the number of elements each program copies per inner-loop iteration
        (a power of two) and ``max_blocks`` the maximum number of programs per launch.
        """
        # Zero uninitialized metadata before copy kernel (enqueued on current stream;
        # stash_paged_tensors runs offload on the pack stream).
        self.page_record.zero_()
        self.spilled_to_host.zero_()
        pack_stream = torch.cuda.current_stream()
        # The source stays referenced until the compute stream joins this batch's copies
        # (see PagedStashManager._release_oldest_stash). Recording it on the copy streams
        # would instead hold its memory until they drain everything queued when it is freed.
        if not self._tensor.is_contiguous():
            # The non-contiguous original is dropped here while the pack stream still reads it.
            self._tensor.record_stream(pack_stream)
            self._tensor = self._tensor.contiguous()
            if self.offload_tokens > 0 and offload_stream is not None:
                offload_stream.wait_stream(pack_stream)
        if self.num_tokens_tensor.dim() == 0:
            self.num_tokens_tensor = self.num_tokens_tensor.reshape(1)
        if self.is_columnwise_scale_inv:
            num_tokens_tensor = self.num_tokens_tensor // SCALE_INV_BLOCK_SIZE
            max_num_tokens = self.max_num_tokens // SCALE_INV_BLOCK_SIZE
        else:
            num_tokens_tensor = self.num_tokens_tensor
            max_num_tokens = self.max_num_tokens

        if self.offload_tokens > 0:
            assert self._pinned_offload_buffer is not None and offload_stream is not None
            view_2d = self._tensor.view(max_num_tokens, self.hidden_size)
            gpu_slice = view_2d[: self.offload_tokens]
            with torch.cuda.stream(offload_stream):
                self._pinned_offload_buffer.copy_(gpu_slice, non_blocking=True)
            stash_tokens_tensor = torch.clamp(num_tokens_tensor - self.offload_tokens, min=0)
            tensor_to_copy = view_2d[self.offload_tokens :]
        else:
            stash_tokens_tensor = num_tokens_tensor
            tensor_to_copy = self._tensor
        num_blocks = min(max_num_tokens, max_blocks)
        grid = (num_blocks,)

        new_free_list_head = torch.empty(2, dtype=torch.int64, device=self.device)
        has_host = 1 if paged_stash_buffer.host_buffer is not None else 0
        host_dst = (
            paged_stash_buffer.host_buffer
            if paged_stash_buffer.host_buffer is not None
            else paged_stash_buffer.cuda_buffer
        )

        paged_stash_copy_kernel[grid](
            tensor_to_copy.view(paged_stash_buffer.cuda_buffer.dtype),
            paged_stash_buffer.cuda_buffer,
            host_dst,
            stash_tokens_tensor,
            paged_stash_buffer.free_list_cuda,
            paged_stash_buffer.free_list_host,
            paged_stash_buffer.free_list_head,
            paged_stash_buffer.free_list_tail,
            paged_stash_buffer.free_list_capacity,
            self.page_record,
            paged_stash_buffer.overflow,
            paged_stash_buffer.host_spill,
            self.spilled_to_host,
            new_free_list_head,
            PAGE_SIZE=self.page_size,
            HIDDEN_SIZE=self.hidden_size,
            BLOCK_SIZE=block_size,
            HAS_HOST_BUFFER=has_host,
        )
        paged_stash_buffer.free_list_head.copy_(new_free_list_head)
        self._original_tensor = self._tensor
        self._tensor = None

    def reload_from_stash(
        self,
        paged_stash_buffer: PagedStashBuffer,
        block_size: int = GLOBAL_BLOCK_SIZE,
        max_blocks: int = GLOBAL_MAX_BLOCKS,
        *,
        offload_stream: torch.cuda.Stream | None = None,
    ):
        """Reload the paged tensor from paged stash buffer and optionally pinned CPU memory.

        ``block_size`` / ``max_blocks``: kernel launch configuration, as in offload_to_stash.

        ``_tensor`` must already be allocated on the main (default) stream by the caller;
        this method only enqueues unpack/offload-stream work that fills it from stash/pinned.
        """
        assert self._tensor is not None, "reload_from_stash expects _tensor pre-allocated on main"
        assert tuple(self._tensor.shape) == tuple(self.original_shape), (
            f"_tensor shape {tuple(self._tensor.shape)} != "
            f"original_shape {tuple(self.original_shape)}"
        )
        assert self._tensor.dtype == self.dtype and self._tensor.device == self.device

        if self.is_columnwise_scale_inv:
            num_tokens_tensor = self.num_tokens_tensor // SCALE_INV_BLOCK_SIZE
            max_num_tokens = self.max_num_tokens // SCALE_INV_BLOCK_SIZE
        else:
            num_tokens_tensor = self.num_tokens_tensor
            max_num_tokens = self.max_num_tokens

        if self.offload_tokens > 0:
            assert self._pinned_offload_buffer is not None and offload_stream is not None
            view_2d = self._tensor.view(max_num_tokens, self.hidden_size)
            gpu_slice = view_2d[: self.offload_tokens]
            with torch.cuda.stream(offload_stream):
                gpu_slice.copy_(self._pinned_offload_buffer, non_blocking=True)
            stash_tokens_tensor = torch.clamp(num_tokens_tensor - self.offload_tokens, min=0)
            dst_tensor = view_2d[self.offload_tokens :]
        else:
            stash_tokens_tensor = num_tokens_tensor
            dst_tensor = self._tensor
        num_blocks = min(max_num_tokens, max_blocks)
        grid = (num_blocks,)

        new_free_list_tail = torch.empty(2, dtype=torch.int64, device=self.device)
        host_src = (
            paged_stash_buffer.host_buffer
            if paged_stash_buffer.host_buffer is not None
            else paged_stash_buffer.cuda_buffer
        )
        paged_stash_pop_kernel[grid](
            paged_stash_buffer.cuda_buffer,
            host_src,
            dst_tensor.view(paged_stash_buffer.cuda_buffer.dtype),
            stash_tokens_tensor,
            self.page_record,
            self.spilled_to_host,
            paged_stash_buffer.overflow,
            paged_stash_buffer.free_list_cuda,
            paged_stash_buffer.free_list_host,
            paged_stash_buffer.free_list_tail,
            paged_stash_buffer.free_list_capacity,
            new_free_list_tail,
            PAGE_SIZE=self.page_size,
            HIDDEN_SIZE=self.hidden_size,
            BLOCK_SIZE=block_size,
        )

        paged_stash_buffer.free_list_tail.copy_(new_free_list_tail)


class PipelinePreScheduleFunction(torch.autograd.Function):
    """
    This function is used to update the pp schedule.
    """

    @staticmethod
    def forward(ctx, tensor, stash_manager):  # after forward
        # pylint: disable=missing-function-docstring
        ctx.stash_manager = stash_manager
        # Apply the stash limit at the next forward group, before its expert work.
        stash_manager.wait_for_stash_to_complete()
        return tensor

    @staticmethod
    def backward(ctx, *grad_output):  # before backward
        # pylint: disable=missing-function-docstring
        stash_manager = ctx.stash_manager
        if stash_manager.status == 'captured':
            next_index = stash_manager.current_schedule_index
            if next_index == len(stash_manager._pp_schedule):
                stash_manager.assert_copy_schedule_drained()
            else:
                stash_manager.prefetch_reloads(next_index)

        return grad_output + (None,)


class PipelinePostScheduleFunction(torch.autograd.Function):
    """
    This function is used to update the pp schedule.
    """

    @staticmethod
    def forward(ctx, tensor, stash_manager):  # after forward
        # pylint: disable=missing-function-docstring
        ctx.stash_manager = stash_manager
        ctx.vp_stage = stash_manager.current_vp_stage
        if ctx.vp_stage is None:
            ctx.vp_stage = 0
        ctx.layer_no, ctx.microbatch_no = stash_manager.update_pp_schedule(ctx.vp_stage + 1)

        if stash_manager.status == 'captured':
            ctx.schedule_layer = stash_manager.get_schedule_layer(
                ctx.vp_stage + 1, ctx.layer_no, ctx.microbatch_no
            )
            next_index = stash_manager.current_schedule_index + 1
            ctx.kept_on_gpu = (
                next_index < len(stash_manager._pp_schedule)
                and stash_manager._pp_schedule[next_index] == -ctx.schedule_layer
            )
            restore_before_stash = not ctx.kept_on_gpu and not stash_manager.stash_first
            restore_current = False
            if restore_before_stash:
                restore_current = stash_manager.prefetch_reloads(
                    next_index, pending_stash=ctx.schedule_layer
                )
            if ctx.kept_on_gpu:
                stash_manager.remove_paged_tensor_from_stash()
            else:
                stash_manager.stash_paged_tensors(ctx.schedule_layer)
            if restore_current:
                stash_manager.reload_paged_tensors(ctx.schedule_layer)
            elif not restore_before_stash:
                stash_manager.prefetch_reloads(next_index)

        ctx.stash_manager.current_schedule_index += 1
        # return the identical tensor
        return tensor

    @staticmethod
    def backward(ctx, *grad_output):  # before backward
        # pylint: disable=missing-function-docstring
        if ctx.vp_stage is not None:
            ctx.stash_manager.update_pp_schedule(
                -(ctx.vp_stage + 1), -ctx.layer_no, -ctx.microbatch_no
            )
        ctx.stash_manager.current_schedule_index += 1
        stash_manager = ctx.stash_manager
        if stash_manager.status == 'captured':
            if not ctx.kept_on_gpu:
                if stash_manager.restore_lookahead == 0:
                    stash_manager.reload_paged_tensors(ctx.schedule_layer)
                stash_manager.wait_for_reload_to_complete(ctx.schedule_layer)
            stash_manager.wait_for_stash_to_complete()

        return grad_output + (None,)


class _StashBatch(NamedTuple):
    sequence: int
    events: tuple[torch.cuda.Event, ...]
    tensors: list[PagedTensor]


class _ReloadBatch(NamedTuple):
    stash_sequence: int
    events: tuple[torch.cuda.Event, ...]


class PagedStashManager:
    """
    Singleton manager for coordinating paged stashing across pipeline stages.
    Manages chunk handlers, synchronizes GPU-GPU transfers,
    and handles virtual pipeline parallelism
    """

    STASH_MGR = None

    @classmethod
    def get_instance(cls):
        """Get the singleton instance of PagedStashManager."""
        if cls.STASH_MGR is None:
            cls.STASH_MGR = PagedStashManager()
        return cls.STASH_MGR

    def __init__(self):
        """Initialize the manager with queues and dedicated CUDA streams."""
        # allocate streams and events for synchronization
        self.enabled = False
        # Stash and restore share a stream to serialize page allocator access.
        self._pack_stream = torch.cuda.Stream()
        self._offload_stream = None
        self.paged_tensors_to_stash = []
        self.paged_tensors_stash_in_progress: deque[_StashBatch] = deque()
        self.paged_tensors_to_reload = {}
        self._stash_sequence = 0
        self._pending_reloads: dict[int, _ReloadBatch | None] = {}
        self.stash_first = True
        self.max_inflight_stashes = 0
        self.restore_lookahead = 1

        self.iteration = 0
        self._current_layer_name = None
        self.vp_size = None
        self.current_vp_stage = None
        self.status = 'begin'  # begin, capture, captured
        # If element is +ve, it denotes forward pass of vp stage,
        # if -ve, it denotes backward pass of vp stage
        self._pp_schedule = None
        self._groups_with_backward: set[int] = set()
        self.current_layer = None
        self.current_microbatch = None
        self.current_schedule_index = None

        # Track max tokens needed across all vp_stages grouped by dtype and hidden_size
        self.max_tokens_across_vp_stages = None
        self.temp_tokens_across_vp_stages = None
        # Track max tokens computed from avg_num_tokens (heuristic) across all vp_stages
        self.max_avg_tokens_across_vp_stages = None
        self.temp_avg_tokens_across_vp_stages = None

        self.num_tokens_tensor = None
        self.max_num_tokens = None
        # Optional hint: expected/average number of tokens (e.g., pre-padding estimate)
        self.avg_num_tokens = None
        self.paged_stash_offload_factor = 0.0
        self.stash_buffers = None
        self.overflow = None
        self.host_spill = None
        self.device = None
        self._pinned_offload_buffer_pool = {}
        self._recorded_offload_avg_tokens: dict[int, int | None] = {}

        # Page size for paged memory (default; overwritten from config in paged_stash_reset)
        self.page_size = 64
        # Copy/pop kernel launch sizes (defaults; selected for the current device in
        # paged_stash_reset)
        self.copy_block_size = GLOBAL_BLOCK_SIZE
        self.copy_max_blocks = GLOBAL_MAX_BLOCKS

    @property
    def pack_stream(self):
        """Get the pack stream."""
        return self._pack_stream

    @property
    def offload_stream(self):
        """Get the offload stream."""
        return self._offload_stream

    def set_current_layer_name(self, name):
        """Set the current layer name."""
        self._current_layer_name = name

    def get_schedule_layer(self, vp_stage, layer_no, microbatch_no):
        """Get the schedule layer."""
        assert layer_no < 1000 and microbatch_no < 1000, "Schedule encoding overflow"
        return vp_stage * 1000000 + layer_no * 1000 + microbatch_no

    def add_paged_tensor_to_stash(self, paged_tensor):
        """Add a paged tensor to the stash list."""
        if self.status == 'captured':
            self.paged_tensors_to_stash.append(paged_tensor)
        else:
            pass

    def _recycle_pinned_offload_buffer(self, paged_tensor: PagedTensor):
        buffer = paged_tensor._pinned_offload_buffer
        if buffer is not None:
            key = (paged_tensor.offload_tokens, paged_tensor.hidden_size, paged_tensor.dtype)
            self._pinned_offload_buffer_pool.setdefault(key, []).append(buffer)
            paged_tensor._pinned_offload_buffer = None

    def remove_paged_tensor_from_stash(self):
        """Remove all paged tensors from the stash list."""
        if self.status == 'captured':
            for paged_tensor in self.paged_tensors_to_stash:
                self._recycle_pinned_offload_buffer(paged_tensor)
            self.paged_tensors_to_stash.clear()

    def _copy_streams(self):
        yield self.pack_stream
        if self.offload_stream is not None:
            yield self.offload_stream

    def _wait_for_compute(self):
        compute_stream = torch.cuda.current_stream()
        for stream in self._copy_streams():
            stream.wait_stream(compute_stream)

    def _record_batch_events(self):
        """Record completion without serializing the two copy streams."""
        events = []
        for stream in self._copy_streams():
            event = torch.cuda.Event()
            event.record(stream)
            events.append(event)
        return tuple(events)

    def _wait_for_batch_events(self, events):
        current_stream = torch.cuda.current_stream()
        for event in events:
            current_stream.wait_event(event)

    def stash_paged_tensors(self, pp_schedule_layer):
        """Submit a stash batch and retain its GPU sources until joined by compute."""
        assert self.status == 'captured'
        assert pp_schedule_layer not in self.paged_tensors_to_reload
        assert pp_schedule_layer not in self._pending_reloads
        tensors = self.paged_tensors_to_stash
        self.paged_tensors_to_stash = []
        if pp_schedule_layer not in self._groups_with_backward:
            # A checkpoint's initial no-grad forward has no backward to consume a reload.
            assert not tensors, "Saved tensors for a group with no matching backward"
            return
        self.paged_tensors_to_reload[pp_schedule_layer] = tensors
        if not tensors:
            return

        self._wait_for_compute()

        with torch.cuda.stream(self.pack_stream):
            for paged_tensor in tensors:
                stash_buffer = self.stash_buffers[paged_tensor.dtype][paged_tensor.hidden_size]
                paged_tensor.offload_to_stash(
                    stash_buffer,
                    block_size=self.copy_block_size,
                    max_blocks=self.copy_max_blocks,
                    offload_stream=self.offload_stream,
                )

        self._stash_sequence += 1
        self.paged_tensors_stash_in_progress.append(
            _StashBatch(self._stash_sequence, self._record_batch_events(), tensors)
        )

    def _release_oldest_stash(self, wait):
        batch = self.paged_tensors_stash_in_progress.popleft()
        if wait:
            self._wait_for_batch_events(batch.events)
        compute_stream = torch.cuda.current_stream()
        for paged_tensor in batch.tensors:
            # The compute stream has joined this batch's copies. A source allocated on
            # another stream, such as a communication stream, must not be reused there
            # before this point; for a source allocated on this stream this is a no-op.
            paged_tensor._original_tensor.record_stream(compute_stream)
            paged_tensor._original_tensor = None

    def wait_for_stash_to_complete(self):
        """At group entry, join the oldest stashes until the in-flight limit is met."""
        while len(self.paged_tensors_stash_in_progress) > self.max_inflight_stashes:
            self._release_oldest_stash(wait=True)

    def prefetch_reloads(self, next_index, *, pending_stash: int | None = None) -> bool:
        """Restore available batches and report whether the pending stash is in range."""
        end = min(next_index + self.restore_lookahead, len(self._pp_schedule))
        restore_pending = False
        for index in range(next_index, end):
            entry = self._pp_schedule[index]
            if entry >= 0:
                continue
            if -entry == pending_stash:
                restore_pending = True
            elif -entry in self.paged_tensors_to_reload:
                self.reload_paged_tensors(-entry)
        return restore_pending

    def reload_paged_tensors(self, pp_schedule_layer):
        """Submit one restore batch and retain its completion events."""
        assert self.status == 'captured'
        assert pp_schedule_layer not in self._pending_reloads, "Duplicate paged stash restore"
        reload_batch = self.paged_tensors_to_reload.pop(pp_schedule_layer)
        if not reload_batch:
            # The matching backward still consumes a record, but there is no event to join.
            self._pending_reloads[pp_schedule_layer] = None
            return

        # Allocate destinations on the compute stream and order both copies after allocation.
        for paged_tensor in reload_batch:
            paged_tensor._tensor = torch.empty(
                paged_tensor.original_shape, dtype=paged_tensor.dtype, device=paged_tensor.device
            )

        self._wait_for_compute()
        with torch.cuda.stream(self.pack_stream):
            for paged_tensor in reload_batch:
                stash_buffer = self.stash_buffers[paged_tensor.dtype][paged_tensor.hidden_size]
                paged_tensor.reload_from_stash(
                    stash_buffer,
                    block_size=self.copy_block_size,
                    max_blocks=self.copy_max_blocks,
                    offload_stream=self.offload_stream,
                )
                # Later reuse is ordered after this reload on the same offload stream.
                self._recycle_pinned_offload_buffer(paged_tensor)

        self._pending_reloads[pp_schedule_layer] = _ReloadBatch(
            self._stash_sequence, self._record_batch_events()
        )

    def wait_for_reload_to_complete(self, pp_schedule_layer):
        """Join the matching reload before autograd reads the restored tensors."""
        batch = self._pending_reloads.pop(pp_schedule_layer)
        if batch is None:
            return
        self._wait_for_batch_events(batch.events)

        # Both copy streams are FIFO. The reload events also cover every stash
        # submitted before this reload, including the restored batch's stash.
        while (
            self.paged_tensors_stash_in_progress
            and self.paged_tensors_stash_in_progress[0].sequence <= batch.stash_sequence
        ):
            self._release_oldest_stash(wait=False)

    def assert_copy_schedule_drained(self):
        """Check that the schedule consumed every submitted copy batch."""
        assert not self.paged_tensors_to_stash, "Unsubmitted stash"
        assert not self.paged_tensors_stash_in_progress, "Unjoined stash"
        assert not self.paged_tensors_to_reload, "Unrestored stash"
        assert not self._pending_reloads, "Unjoined reload"

    def allocate_stash_buffers(
        self,
        moe_paged_stash_buffer_size_factor_cuda: float = 1.10,
        moe_paged_stash_buffer_size_factor_cpu: float = 0.0,
    ):
        """Allocate stash buffers organized by [dtype][hidden_size]."""
        self.stash_buffers = {}
        if self.overflow is None:
            self.overflow = torch.zeros(1, dtype=torch.int64, device=self.device)
        else:
            self.overflow.zero_()
        if self.host_spill is None:
            self.host_spill = torch.zeros(1, dtype=torch.int64, device=self.device)
        else:
            self.host_spill.zero_()

        cuda_factor = moe_paged_stash_buffer_size_factor_cuda
        cpu_factor = moe_paged_stash_buffer_size_factor_cpu

        # Both factors use the same sign convention:
        # - positive: size based on avg_num_tokens-derived maxima
        # - negative: size based on actual num_tokens-derived maxima (legacy behavior)
        # Scale is always abs(factor). For CPU, 0 means no host buffer.
        if cuda_factor >= 0:
            max_tokens_dict = self.max_avg_tokens_across_vp_stages
            cuda_scale = cuda_factor
        else:
            max_tokens_dict = self.max_tokens_across_vp_stages
            cuda_scale = -cuda_factor

        # Fallback safety: if avg-based dict is not available/populated yet, use actual-max dict.
        if not max_tokens_dict:
            max_tokens_dict = self.max_tokens_across_vp_stages

        if cpu_factor > 0:
            host_tokens_dict = (
                self.max_avg_tokens_across_vp_stages or self.max_tokens_across_vp_stages
            )
            cpu_scale = cpu_factor
        elif cpu_factor < 0:
            host_tokens_dict = self.max_tokens_across_vp_stages
            cpu_scale = -cpu_factor
        else:
            host_tokens_dict = None
            cpu_scale = 0.0

        if max_tokens_dict is None:
            log_single_rank(
                logger,
                logging.INFO,
                "Paged stash: max_tokens_dict is None, skipping stash buffer allocation",
            )
            return
        for dtype, hidden_size in max_tokens_dict:
            if dtype not in self.stash_buffers:
                self.stash_buffers[dtype] = {}
            assert hidden_size not in self.stash_buffers[dtype]
            num_tokens = int(max_tokens_dict[dtype, hidden_size] * cuda_scale)
            num_tokens_host = (
                int(host_tokens_dict[dtype, hidden_size] * cpu_scale)
                if host_tokens_dict is not None and (dtype, hidden_size) in host_tokens_dict
                else 0
            )
            self.stash_buffers[dtype][hidden_size] = PagedStashBuffer(
                num_tokens,
                hidden_size,
                self.page_size,
                self.device,
                self.overflow,
                self.host_spill,
                _stash_buffer_dtype(dtype),
                num_tokens_host=num_tokens_host,
            )
            sb = self.stash_buffers[dtype][hidden_size]
            msg = f'allocate_stash_buffers cuda: {sb.cuda_buffer.shape}'
            if sb.host_buffer is not None:
                msg += f' host: {sb.host_buffer.shape}'
            msg += f' dtype={sb.dtype} ({dtype})'
            log_single_rank(logger, logging.INFO, msg)

    def release_stash_buffers(self):
        """Drop large stash CUDA/host page buffers after full-iteration CUDA graph teardown
        (fallback).

        Shared ``overflow`` / ``host_spill`` scalars are retained (small). Reallocation of page
        buffers happens on the next ``paged_stash_reset`` while status remains ``captured``.
        """
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.stash_buffers = None
        log_single_rank(
            logger,
            logging.INFO,
            (
                "Paged stash: released stash page buffers after fallback "
                "(reallocated on next stash reset)."
            ),
        )

    def update_pp_schedule(self, vp_stage, layer_no=None, microbatch_no=None):
        """Update the pp schedule."""
        if self._pp_schedule is None:
            self._pp_schedule = []

        assert self.vp_size is not None
        if layer_no is None:
            # forward pass
            vp_stage_index = vp_stage - 1
            layer_no = self.current_layer[vp_stage_index]
            self.current_layer[vp_stage_index] += 1
            microbatch_no = self.current_microbatch[vp_stage_index]

        if self.status == 'capture':
            self._pp_schedule.append(self.get_schedule_layer(vp_stage, layer_no, microbatch_no))

        expected = self.get_schedule_layer(vp_stage, layer_no, microbatch_no)
        actual = self._pp_schedule[self.current_schedule_index]
        assert actual == expected, f"schedule {actual} != {expected}"

        return layer_no, microbatch_no

    def update_model_chunk(self, vp_stage_index):
        """Update layer=1, increment microbatch of new vp vp_stage."""
        if self.current_layer is None:
            # current layer and microbatch for each vp stage for forward pass
            self.current_layer = [1 for _ in range(self.vp_size)]
            self.current_microbatch = [0 for _ in range(self.vp_size)]
        self.current_layer[vp_stage_index] = 1
        self.current_microbatch[vp_stage_index] += 1

    def on_save_for_backward(self, tensor: torch.Tensor) -> Any:
        """
        Hook called when autograd saves a tensor for backward pass.
        Returns a tag to identify the tensor later.
        """
        # CheckpointWithoutOutput intentionally releases the storage of its output after the
        # following module has saved it, then restores that same StorageImpl during backward
        # recomputation. Paged stashing must not take ownership of such a tensor in between.
        # This check is storage-level because TE GroupedLinear saves reshape/split views of
        # activation inputs, and Python tensor attributes do not survive those view operations.
        if is_checkpoint_without_output_tensor(tensor):
            return tensor

        # Handle 0-dim tensors (torch.Size([])) - they have no size(0)
        if self.max_num_tokens is None or tensor.dim() == 0 or not is_grouped_tensor_marked(tensor):
            return tensor

        assert isinstance(tensor, torch.Tensor), f"tensor is not a torch.Tensor {type(tensor)}"

        original_shape = tensor.shape
        columnwise_scale_inv = tensor.grouped_tensor_scale_inv
        tensor = tensor.flatten()
        dtype = tensor.dtype
        hidden_size = tensor.numel() // (
            self.max_num_tokens
            if not columnwise_scale_inv
            else self.max_num_tokens // SCALE_INV_BLOCK_SIZE
        )

        if self.max_tokens_across_vp_stages is None:
            self.max_tokens_across_vp_stages = {}
            self.temp_tokens_across_vp_stages = {}
            self.max_avg_tokens_across_vp_stages = {}
            self.temp_avg_tokens_across_vp_stages = {}

        avg_num_tokens = int(self.avg_num_tokens) if self.avg_num_tokens is not None else None
        effective_max = (
            self.max_num_tokens // SCALE_INV_BLOCK_SIZE
            if columnwise_scale_inv
            else self.max_num_tokens
        )
        offload_tokens = 0
        if self.paged_stash_offload_factor > 0:
            offload_avg = self._recorded_offload_avg_tokens[self.current_schedule_index]
            if offload_avg is not None:
                if columnwise_scale_inv:
                    offload_avg //= SCALE_INV_BLOCK_SIZE
                offload_tokens = min(
                    effective_max, int(self.paged_stash_offload_factor * offload_avg)
                )
        recording_rows = None
        if self.status == 'capture':
            num_tokens = self.num_tokens_tensor.item()
            recording_rows = (
                num_tokens // SCALE_INV_BLOCK_SIZE if columnwise_scale_inv else num_tokens
            )

            if (dtype, hidden_size) not in self.temp_tokens_across_vp_stages:
                self.temp_tokens_across_vp_stages[dtype, hidden_size] = 0
                self.max_tokens_across_vp_stages[dtype, hidden_size] = 0
                self.temp_avg_tokens_across_vp_stages[dtype, hidden_size] = 0
                self.max_avg_tokens_across_vp_stages[dtype, hidden_size] = 0

            self.temp_tokens_across_vp_stages[dtype, hidden_size] += recording_rows
            self.max_tokens_across_vp_stages[dtype, hidden_size] = max(
                self.max_tokens_across_vp_stages[dtype, hidden_size],
                self.temp_tokens_across_vp_stages[dtype, hidden_size],
            )

            # Track avg tokens across vp stages (if provided) using the same accumulation model.
            # Stash buffer sizing uses the full avg_num_tokens regardless of offload factor.
            if avg_num_tokens is not None:
                self.temp_avg_tokens_across_vp_stages[dtype, hidden_size] += (
                    avg_num_tokens
                    if not columnwise_scale_inv
                    else avg_num_tokens // SCALE_INV_BLOCK_SIZE
                )
                self.max_avg_tokens_across_vp_stages[dtype, hidden_size] = max(
                    self.max_avg_tokens_across_vp_stages[dtype, hidden_size],
                    self.temp_avg_tokens_across_vp_stages[dtype, hidden_size],
                )

        if recording_rows is None:
            tensor.grouped_tensor_scale_inv = columnwise_scale_inv
        pinned_offload_buffer = None
        if offload_tokens > 0:
            if self._offload_stream is None:
                self._offload_stream = torch.cuda.Stream()
            key = (offload_tokens, hidden_size, dtype)
            pool = self._pinned_offload_buffer_pool.setdefault(key, [])
            if pool:
                pinned_offload_buffer = pool.pop()
            else:
                assert self.status == 'capture', (
                    f"Pinned buffer pool empty for key {key}; "
                    "expected pre-allocation during capture."
                )
                pinned_offload_buffer = torch.empty(
                    (offload_tokens, hidden_size), dtype=dtype, device='cpu', pin_memory=True
                )

        paged_tensor = PagedTensor(
            tensor,
            num_tokens_tensor=self.num_tokens_tensor,
            avg_num_tokens=avg_num_tokens,
            vp_stage=self.current_vp_stage,
            original_shape=original_shape,
            schedule_layer_no=(
                self._pp_schedule[self.current_schedule_index]
                if self._pp_schedule is not None
                and self.current_schedule_index < len(self._pp_schedule)
                else None
            ),
            is_columnwise_scale_inv=columnwise_scale_inv,
            max_num_tokens=self.max_num_tokens,
            hidden_size=hidden_size,
            page_size=self.page_size,
            offload_tokens=offload_tokens,
            pinned_offload_buffer=pinned_offload_buffer,
        )

        if recording_rows is not None:
            paged_tensor.stash_for_recording(recording_rows, self.offload_stream)
        elif self.status == 'captured':
            self.add_paged_tensor_to_stash(paged_tensor)
        return paged_tensor

    def on_get_saved_tensor(self, saved_state: Any) -> torch.Tensor:
        """
        Hook called when autograd retrieves a saved tensor during backward pass.
        Returns the actual tensor (potentially reloading from CPU).
        """
        if isinstance(saved_state, (PagedTensor)):
            recording_rows = saved_state._recording_rows
            if recording_rows is not None:
                saved_state.restore_from_recording(self.offload_stream)
                # A later stash can reuse this buffer immediately. Its D2H copy
                # will run after the H2D copy ordered on the same stream.
                self._recycle_pinned_offload_buffer(saved_state)
                key = (saved_state.dtype, saved_state.hidden_size)
                self.temp_tokens_across_vp_stages[key] -= recording_rows
                if saved_state.avg_num_tokens is not None:
                    self.temp_avg_tokens_across_vp_stages[key] -= (
                        saved_state.avg_num_tokens // SCALE_INV_BLOCK_SIZE
                        if saved_state.is_columnwise_scale_inv
                        else saved_state.avg_num_tokens
                    )

            if saved_state._recording_restore_event is not None:
                # Repeated unpacks can use the restored tensor without another host copy.
                stream = torch.cuda.current_stream()
                stream.wait_event(saved_state._recording_restore_event)
                saved_state._tensor.record_stream(stream)

            assert (
                saved_state._tensor is not None
            ), f"saved_state._tensor is None {saved_state._tensor}"

            return saved_state._tensor.view(saved_state.original_shape)

        return saved_state


class PagedStashContext:
    """Wrapper context manager that adds custom enter/exit behavior around saved_tensors_hooks."""

    def __init__(self, stash_manager):
        self.stash_manager = stash_manager
        self.saved_tensors_context = torch.autograd.graph.saved_tensors_hooks(
            stash_manager.on_save_for_backward, stash_manager.on_get_saved_tensor
        )

    def __enter__(self):
        result = self.saved_tensors_context.__enter__()

        # Add more custom logic after entering if needed
        return result

    def __exit__(self, *args: Any):
        # Call the underlying context manager's __exit__
        result = self.saved_tensors_context.__exit__(*args)
        return result


def paged_stash_group_start(tensor):
    """Mark the start of a layer group and prepare for stash/reload."""
    stash_manager = PagedStashManager.get_instance()
    if not stash_manager.enabled:
        return tensor
    return PipelinePreScheduleFunction.apply(tensor, stash_manager)


def get_paged_stash_context(
    name=None,
    max_num_tokens=None,
    num_tokens_tensor=None,
    avg_num_tokens=None,
    paged_stash_offload_factor=None,
):
    """Get the paged stash context"""
    stash_manager = PagedStashManager.get_instance()
    if not stash_manager.enabled:
        return nullcontext()
    stash_manager.max_num_tokens = max_num_tokens
    stash_manager.avg_num_tokens = avg_num_tokens
    stash_manager.paged_stash_offload_factor = (
        paged_stash_offload_factor if paged_stash_offload_factor is not None else 0.0
    )
    if stash_manager.status == 'capture' and stash_manager.paged_stash_offload_factor > 0:
        # Keep the original estimate for pinned prefixes if NCCL EP grows the receive shape.
        stash_manager._recorded_offload_avg_tokens[stash_manager.current_schedule_index] = (
            int(avg_num_tokens) if avg_num_tokens is not None else None
        )
    assert num_tokens_tensor is not None and isinstance(num_tokens_tensor, torch.Tensor)
    # One clone per context; PagedTensor reuses this tensor (no per-instance clone).
    stash_manager.num_tokens_tensor = num_tokens_tensor.clone()
    stash_manager.set_current_layer_name(name) if name is not None else None
    pack_unpack_context = PagedStashContext(stash_manager)
    return pack_unpack_context


def paged_stash_group_commit(tensor, name=None):
    """Mark the end of a layer group and prepare for stash/reload."""
    stash_manager = PagedStashManager.get_instance()
    stash_manager.device = tensor.device
    if not stash_manager.enabled:
        return tensor
    return PipelinePostScheduleFunction.apply(tensor, stash_manager)


def paged_stash_init_chunk_handler(vp_size, vp_stage):
    """Initialize the chunk handler, called at the start of a microbatch forward pass."""
    stash_manager = PagedStashManager.get_instance()
    stash_manager.vp_size = vp_size if vp_size is not None else 1
    stash_manager.current_vp_stage = vp_stage if vp_stage is not None else 0
    stash_manager.update_model_chunk(stash_manager.current_vp_stage)


def paged_stash_reset(enabled=True, config=None):
    """Reset the chunk handler, called at the start of a training iteration.

    config: optional TransformerConfig; if provided, moe_paged_stash_buffer_size_factor_cuda/cpu
    and the paged stash page size and copy scheduling options are read from it.
    Otherwise defaults to 1.10 (CUDA), 0.0 (CPU), stash first, and no outstanding stashes
    after each group boundary, with restore lookahead of one scheduled group.
    Copy launch sizes are fixed for the current device: 4096/8192 on Rubin (SM107),
    1024/2048 elsewhere.
    """
    stash_manager = PagedStashManager.get_instance()
    stash_manager.enabled = enabled
    stash_manager.iteration += 1
    if config is not None:
        stash_manager.page_size = config.moe_paged_stash_page_size
    stash_manager.stash_first = getattr(config, 'moe_paged_stash_stash_first', True)
    stash_manager.max_inflight_stashes = getattr(config, 'moe_paged_stash_max_inflight_stashes', 0)
    stash_manager.restore_lookahead = getattr(config, 'moe_paged_stash_restore_lookahead', 1)
    # current layer and microbatch for each vp stage for forward pass
    stash_manager.current_schedule_index = 0

    if not enabled:
        return

    is_rubin = torch.cuda.get_device_capability() == (10, 7)
    stash_manager.copy_block_size = 4096 if is_rubin else GLOBAL_BLOCK_SIZE
    stash_manager.copy_max_blocks = 8192 if is_rubin else GLOBAL_MAX_BLOCKS

    if stash_manager.status == 'begin':
        stash_manager.status = 'capture'
    elif stash_manager.status == 'capture':
        # The first eager iteration records the stash sizes while using transient activations.
        # Release its unused allocator cache before allocating the persistent stash, so both
        # footprints do not inflate the warmup reservation. Never flush during graph capture.
        if not torch.cuda.is_current_stream_capturing():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        stash_manager._groups_with_backward = {
            -entry for entry in (stash_manager._pp_schedule or ()) if entry < 0
        }
        stash_manager.status = 'captured'
        cuda_factor = config.moe_paged_stash_buffer_size_factor_cuda if config is not None else 1.10
        cpu_factor = config.moe_paged_stash_buffer_size_factor_cpu if config is not None else 0.0
        stash_manager.allocate_stash_buffers(
            moe_paged_stash_buffer_size_factor_cuda=cuda_factor,
            moe_paged_stash_buffer_size_factor_cpu=cpu_factor,
        )
    elif stash_manager.status == 'captured':
        # Buffers may have been released after a PagedStashRunner fallback; reallocate using
        # the same capture-derived maxima and current config factors.
        if stash_manager.stash_buffers is None:
            cuda_factor = (
                config.moe_paged_stash_buffer_size_factor_cuda if config is not None else 1.10
            )
            cpu_factor = (
                config.moe_paged_stash_buffer_size_factor_cpu if config is not None else 0.0
            )
            stash_manager.allocate_stash_buffers(
                moe_paged_stash_buffer_size_factor_cuda=cuda_factor,
                moe_paged_stash_buffer_size_factor_cpu=cpu_factor,
            )

    if stash_manager.status == 'captured':
        assert (
            stash_manager.stash_buffers is not None
        ), "Paged stash: captured state but stash_buffers is None after reset/allocation."
        for dtype in stash_manager.stash_buffers.keys():
            for hidden_size in stash_manager.stash_buffers[dtype].keys():
                stash_manager.stash_buffers[dtype][hidden_size].reset()
        stash_manager.overflow.zero_()
        stash_manager.host_spill.zero_()
        stash_manager.current_layer = [1 for _ in range(stash_manager.vp_size)]
        stash_manager.current_microbatch = [0 for _ in range(stash_manager.vp_size)]
        stash_manager.assert_copy_schedule_drained()
        stash_manager._stash_sequence = 0


def check_paged_stash_overflow():
    """Check if paged stash overflow"""
    stash_manager = PagedStashManager.get_instance()
    if not stash_manager.enabled or stash_manager.overflow is None:
        return torch.zeros(1, dtype=torch.bool, device='cuda')
    overflow = stash_manager.overflow.ne(0)
    return overflow


def check_paged_stash_host_spill():
    """True if any activation was stashed to pinned host (successful spill, not overflow path)."""
    stash_manager = PagedStashManager.get_instance()
    if not stash_manager.enabled or stash_manager.host_spill is None:
        return torch.zeros(1, dtype=torch.bool, device='cuda')
    return stash_manager.host_spill.ne(0)


class PagedStashRunner:
    """Runner for paged stash"""

    def __init__(self, config, copy_main_params, model, optimizer, forward_backward_func):
        self.stash_manager = PagedStashManager.get_instance()
        self.config = config
        self.copy_main_params = copy_main_params
        self.model = model
        self.optimizer = optimizer
        self.forward_backward_func = forward_backward_func
        self.moe_layers = []
        # Peak per-rank receive capacity the last over-budget step needed, and the
        # moe_expert_rank_capacity_factor that would have covered it, if the backend reports
        # them (NCCL EP only). Both set by check_moe_overflow.
        self._required_recv_capacity = None
        self._required_capacity_factor = None
        # Config objects that must stay in sync for moe_paged_stash: the training loop config
        # (schedules / paged_stash_reset), each model chunk's root config (model forward), and
        # every MoE layer config (expert forward). Some models may use a distinct config for
        # each layer.
        seen_cfg_ids = set()
        self._configs_to_sync_moe_paged_stash = []

        def _track_cfg(c):
            if c is None or not hasattr(c, 'moe_paged_stash'):
                return
            cid = id(c)
            if cid not in seen_cfg_ids:
                seen_cfg_ids.add(cid)
                self._configs_to_sync_moe_paged_stash.append(c)

        _track_cfg(config)

        # Local import avoids circular import: schedules -> paged_stash -> multi_token_prediction
        # -> megatron.core (still loading).
        from megatron.core.transformer.multi_token_prediction import MultiTokenPredictionLayer

        for model_chunk in self.model:
            model_with_decoder = get_attr_wrapped_model(
                model_chunk, "decoder", allow_none=False, return_model_obj=True
            )
            _track_cfg(model_with_decoder.config)

            # Track MoE configs independently from the existing structural discovery below.
            # This keeps overflow and retry behavior unchanged for models whose modules share
            # the root config while allowing distinct module configs to stay synchronized.
            for module in model_with_decoder.modules():
                token_dispatcher = getattr(module, 'token_dispatcher', None)
                if token_dispatcher is None or not hasattr(token_dispatcher, 'check_over_budget'):
                    continue
                _track_cfg(getattr(module, 'config', None))

            for layer in model_with_decoder.decoder.layers:
                transformer_layer = (
                    layer.mtp_model_layer if isinstance(layer, MultiTokenPredictionLayer) else layer
                )
                mlp = getattr(transformer_layer, "mlp", None)
                if (
                    mlp is not None
                    and hasattr(mlp, 'token_dispatcher')
                    and hasattr(mlp.token_dispatcher, 'check_over_budget')
                ):
                    self.moe_layers.append(mlp)
            if model_with_decoder.mtp_process:
                for layer in model_with_decoder.mtp.layers:
                    transformer_layer = (
                        layer.mtp_model_layer
                        if isinstance(layer, MultiTokenPredictionLayer)
                        else layer
                    )
                    mlp = getattr(transformer_layer, "mlp", None)
                    if (
                        mlp is not None
                        and hasattr(mlp, 'token_dispatcher')
                        and hasattr(mlp.token_dispatcher, 'check_over_budget')
                    ):
                        self.moe_layers.append(mlp)

    def _set_moe_paged_stash_all(self, value: bool) -> None:
        """Set moe_paged_stash on every tracked training, model, and MoE config."""
        for c in self._configs_to_sync_moe_paged_stash:
            c.moe_paged_stash = value

    def _reset_qb_histograms(self) -> None:
        """Discard histogram observations from a failed full-iteration attempt."""
        for mlp in self.moe_layers:
            router = getattr(mlp, 'router', None)
            qb_histogram = getattr(router, 'qb_histogram', None)
            if qb_histogram is not None:
                qb_histogram.zero_()

    def data_read(self, data_iterator, model, training, num_microbatches):
        """Read all microbatch inputs from Dataloader and copy to static buffers."""
        data_iterator_saved = []
        if not isinstance(model, list) or len(model) == 1:
            assert not isinstance(data_iterator, list) or len(data_iterator) == 1
            iterator0 = data_iterator if not isinstance(data_iterator, list) else data_iterator[0]
            data_list = []
            if iterator0 is not None:
                for b in range(num_microbatches):
                    data_list.append(next(iterator0))
                data_iterator_saved.append(iter(data_list))
                data_list = [iter(data_list)]
            else:
                data_iterator_saved.append(None)
                data_list.append(None)
        else:
            assert isinstance(data_iterator, list) and len(data_iterator) == len(model)
            data_list = []
            for i in range(len(model)):
                if data_iterator[i] is not None:
                    data_list_i = []
                    for b in range(num_microbatches):
                        data_list_i.append(next(data_iterator[i]))
                    data_iterator_saved.append(iter(data_list_i))
                    data_list.append(iter(data_list_i))
                else:
                    data_iterator_saved.append(None)
                    data_list.append(None)
        return data_iterator_saved, data_list

    def check_moe_overflow(self):
        """(stash_overflow_rank_sum, overbudget_rank_sum, host_spill_rank_sum); one all_reduce."""
        stash_overflow = check_paged_stash_overflow().view(-1)[0]
        host_spill = check_paged_stash_host_spill().view(-1)[0]
        overbudget = torch.zeros(1, dtype=torch.bool, device=stash_overflow.device).view(-1)[0]
        for mlp in self.moe_layers:
            ob = mlp.token_dispatcher.check_over_budget()
            if ob is not None:
                overbudget |= ob.view(-1)[0]

        flags = torch.stack(
            [
                stash_overflow.to(torch.int32),
                overbudget.to(torch.int32),
                host_spill.to(torch.int32),
            ],
            dim=0,
        )
        torch.distributed.all_reduce(flags, op=torch.distributed.ReduceOp.SUM)
        stash_overflow_ranks, overbudget_ranks, host_spill_ranks = (
            flags[0].item(),
            flags[1].item(),
            flags[2].item(),
        )

        # Second all_reduce only on the failure path, which has already synced: the happy path
        # keeps its single collective. Backends that do not report a required capacity (HybridEP)
        # leave this None.
        self._required_recv_capacity = None
        self._required_capacity_factor = None
        if overbudget_ranks > 0:
            per_layer = [mlp.token_dispatcher.check_required_capacity() for mlp in self.moe_layers]
            per_layer = [r for r in per_layer if r is not None]
            if per_layer:
                required = torch.cat(per_layer).max().reshape(1)
                torch.distributed.all_reduce(required, op=torch.distributed.ReduceOp.MAX)
                self._required_recv_capacity = int(required.item())
                comm_manager = self.moe_layers[0].token_dispatcher._comm_manager
                denominator = getattr(comm_manager, '_max_tokens_per_rank', 0) * getattr(
                    comm_manager, 'router_topk', 0
                )
                # Track the updated cap factor to log for user
                if denominator:
                    self._required_capacity_factor = self._required_recv_capacity / denominator

        return stash_overflow_ranks, overbudget_ranks, host_spill_ranks

    def prepare_for_rerun(self, is_training=True):
        """Prepare for rerun: go dropless, disable paged stashing, and reset grads/graph.

        One path for both overflow kinds. Clearing the capacity factor sends HybridEP dropless
        and ncclEP into eager mode, neither of which can overflow a receive budget, and paged
        stashing is off, so the retry cannot fail the same way twice.
        """
        log_single_rank(
            logger,
            logging.INFO,
            "Paged stash: rerunning forward-backward without "
            "moe_expert_rank_capacity_factor padding and with moe_paged_stash disabled.",
        )
        # check for token dispatcher overflow
        for mlp in self.moe_layers:
            if hasattr(mlp, 'token_dispatcher') and hasattr(
                mlp.token_dispatcher._comm_manager, 'moe_expert_rank_capacity_factor'
            ):
                mlp.token_dispatcher._comm_manager.moe_expert_rank_capacity_factor = None
                mlp.token_dispatcher.reset_over_budget()
                mlp.token_dispatcher.invalidate_ep_bootstrap()
        # Record the peak the dropped step needed while it is still valid
        if self._required_recv_capacity is not None:
            for mlp in self.moe_layers:
                mlp.token_dispatcher.grow_ep_recv_capacity(self._required_recv_capacity)
            log_single_rank(
                logger,
                logging.INFO,
                f"NCCL EP: grew the receive capacity to {self._required_recv_capacity} tokens "
                "per rank after the token drop; set moe_expert_rank_capacity_factor accordingly "
                "to avoid the rerun cost.",
            )
        if self.stash_manager.overflow is not None:
            self.stash_manager.overflow.zero_()
        if self.stash_manager.host_spill is not None:
            self.stash_manager.host_spill.zero_()
        self._set_moe_paged_stash_all(False)

        # The dropless retry replays every microbatch. Preserve CUDA addresses while
        # discarding the failed attempt so each token contributes exactly once.
        if is_training:
            self._reset_qb_histograms()

        # Set grad to zero.
        for model_chunk in self.model:
            model_chunk.zero_grad_buffer()
        if self.optimizer is not None:
            self.optimizer.zero_grad()

        # _handle_mxfp8_param_buffer_copy
        if self.copy_main_params:

            def _try_copy_main_params(opt):
                if (
                    isinstance(opt, DistributedOptimizer)
                    and hasattr(opt, 'shard_fp32_from_float16_groups')
                    and opt.ddp_config.reuse_grad_buf_for_mxfp8_param_ag
                    and opt.ddp_config.overlap_param_gather
                ):
                    opt._copy_main_params_to_param_buffer()

            # Handle both ChainedOptimizer and direct DistributedOptimizer cases
            # Note: FSDP's DistributedOptimizer doesn't have shard_fp32_from_float16_groups,
            # so we check for this attribute before calling _copy_main_params_to_param_buffer
            if self.optimizer is not None:
                if hasattr(self.optimizer, 'chained_optimizers'):
                    for optim_instance in self.optimizer.chained_optimizers:
                        _try_copy_main_params(optim_instance)
                else:
                    _try_copy_main_params(self.optimizer)

        # Delete the CUDA graph before releasing stash tensors the captured graph may reference.
        if isinstance(self.forward_backward_func, FullCudaGraphWrapper):
            self.forward_backward_func.reset_cuda_graph(
                stage='training' if is_training else 'validation'
            )

        nccl_ep_release_context()

        # Only drop page buffers on training fallback. Validation uses forward_only=True, so
        # paged_stash_reset disables the stash manager and eval forward never reads/writes the
        # large page buffers—freeing them here saves almost nothing. If we released on eval,
        # the next training step would realloc new buffer addresses while the training
        # FullCudaGraphWrapper could still replay a graph recorded against the old pointers.
        # Training fallback resets the training graph before this path, so release + realloc
        # remains consistent with capture.
        if is_training:
            self.stash_manager.release_stash_buffers()

    def __call__(self, *args, **kwargs):
        """Training-step wrapper with fallback when static-buffer paths overflow.

        The first attempt runs forward/backward with a static HybridEP receive budget
        (moe_expert_rank_capacity_factor) and paged stashing enabled. If either the
        HybridEP permute buffer is over budget (tokens dropped) or the paged stash
        buffer overflows, this wrapper retries once in synced dropless mode: no static
        limit on HybridEP (capacity factor cleared, dynamic permuted size via CPU sync)
        and no paged stash (moe_paged_stash disabled).

        At most two attempts. Each attempt prefetches microbatches, runs the schedule,
        then all-reduces stash overflow, HybridEP over-budget, and host spill across ranks.
        On success, restore capacity factor and moe_paged_stash for the next step.
        On overflow, prepare_for_rerun resets grads and the CUDA graph before retry.
        """
        assert len(args) == 0, 'forward_backward_func does not accept positional args'
        assert all(
            [
                kwarg in kwargs
                for kwarg in [
                    'model',
                    'data_iterator',
                    'num_microbatches',
                    'seq_length',
                    'forward_only',
                ]
            ]
        )
        model = kwargs['model']
        num_microbatches = kwargs['num_microbatches']

        training = not kwargs['forward_only']
        data_iterator = kwargs['data_iterator']
        saved_moe_paged_stash_values = [
            (config, config.moe_paged_stash) for config in self._configs_to_sync_moe_paged_stash
        ]
        num_tries = 0
        while True:
            num_tries += 1
            data_iterator, data_list = self.data_read(
                data_iterator, model, training, num_microbatches
            )

            kwargs['data_iterator'] = data_list
            result = self.forward_backward_func(*args, **kwargs)

            stash_overflow_ranks, overbudget_ranks, host_spill_ranks = self.check_moe_overflow()
            if stash_overflow_ranks == 0 and overbudget_ranks == 0:
                if host_spill_ranks > 0:
                    log_single_rank(
                        logger,
                        logging.INFO,
                        "Paged stash: spilled activations to pinned host "
                        f"on {host_spill_ranks} rank(s) (CUDA stash full). "
                        "Consider increasing moe_paged_stash_buffer_size_factor_cuda for "
                        "potentially better performance.",
                    )
                # Restore moe_expert_rank_capacity_factor on every HybridEP MoE layer so the
                # next step uses the static dispatch budget again (cleared by prepare_for_rerun
                # on a failed retry).
                for mlp in self.moe_layers:
                    if hasattr(mlp, 'token_dispatcher') and hasattr(
                        mlp.token_dispatcher._comm_manager, 'moe_expert_rank_capacity_factor'
                    ):
                        mlp.token_dispatcher._comm_manager.moe_expert_rank_capacity_factor = (
                            mlp.token_dispatcher.config.moe_expert_rank_capacity_factor
                        )
                # Only after an actual rerun: rebootstrap NCCL EP
                if num_tries > 1:
                    for mlp in self.moe_layers:
                        mlp.token_dispatcher.invalidate_ep_bootstrap()
                    nccl_ep_release_context()
                for config, value in saved_moe_paged_stash_values:
                    config.moe_paged_stash = value
                break

            # Overflow or over-budget: prepare_for_rerun clears capacity factor and paged stash.
            if overbudget_ranks > 0:
                needed = (
                    f" Peak receive capacity needed was {self._required_recv_capacity} tokens "
                    "per rank."
                    if self._required_recv_capacity is not None
                    else ""
                )
                factor = (
                    f" Set moe_expert_rank_capacity_factor >= "
                    f"{self._required_capacity_factor:.2f} to avoid the rerun; it is not "
                    "carried across a restart."
                    if self._required_capacity_factor is not None
                    else " Consider increasing moe_expert_rank_capacity_factor."
                )
                log_single_rank(
                    logger,
                    logging.INFO,
                    "Paged stash: token drop during MoE token dispatch (over budget) "
                    f"on {overbudget_ranks} rank(s).{needed}{factor}",
                )
            if stash_overflow_ranks > 0:
                log_single_rank(
                    logger,
                    logging.INFO,
                    "Paged stash: stashing buffer overflow "
                    f"on {stash_overflow_ranks} rank(s). "
                    "Consider increasing moe_paged_stash_buffer_size_factor_cuda or "
                    "moe_paged_stash_buffer_size_factor_cpu.",
                )
            # Give up before rebuilding anything: the retry has already run, so another
            # prepare_for_rerun would tear down and regrow the EP context on the way out.
            assert (
                num_tries < _MAX_RERUN_ATTEMPTS
            ), f"PagedStashRunner: num_tries {num_tries} exceeded max attempts!!!"
            self.prepare_for_rerun(is_training=training)
        return result
