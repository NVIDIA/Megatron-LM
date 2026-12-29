# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import logging
import math
from contextlib import contextmanager, nullcontext
from typing import Any

import torch

from megatron.core._rank_utils import log_single_rank
from megatron.core.extensions.transformer_engine import is_grouped_tensor_marked
from megatron.core.full_cuda_graph import FullCudaGraphWrapper
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.tensor_parallel.random import is_checkpoint_without_output_tensor
from megatron.core.transformer.cuda_graph_config import is_whole_moe_cuda_graph_scope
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

# Capacity overflow recovery: the factor to continue with is the reported need plus this
# headroom, or, when the backend only signals the overflow, the current factor times the step.
_RECOVERY_HEADROOM = 1.10
_RECOVERY_BLIND_STEP = 1.25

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

    def offload_to_stash(
        self,
        paged_stash_buffer: PagedStashBuffer,
        block_size: int = GLOBAL_BLOCK_SIZE,
        max_blocks: int = GLOBAL_MAX_BLOCKS,
    ):
        """Offload the paged tensor to paged stash buffer (CUDA or host if CUDA full).

        ``block_size`` is the number of elements each program copies per inner-loop iteration
        (a power of two) and ``max_blocks`` the maximum number of programs per launch.
        """
        # Zero uninitialized metadata before copy kernel (enqueued on current stream;
        # stash_paged_tensors runs offload on the pack stream).
        self.page_record.zero_()
        self.spilled_to_host.zero_()
        self._tensor = self._tensor.contiguous()
        if self.num_tokens_tensor.dim() == 0:
            self.num_tokens_tensor = self.num_tokens_tensor.reshape(1)
        if self.is_columnwise_scale_inv:
            num_tokens_tensor = self.num_tokens_tensor // SCALE_INV_BLOCK_SIZE
            max_num_tokens = self.max_num_tokens // SCALE_INV_BLOCK_SIZE
        else:
            num_tokens_tensor = self.num_tokens_tensor
            max_num_tokens = self.max_num_tokens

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
            num_tokens_tensor,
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
        zero_padded_tokens: bool = False,
    ):
        """Reload the paged tensor from paged stash buffer (CUDA or host from spilled_to_host).

        ``block_size`` / ``max_blocks``: kernel launch configuration, as in offload_to_stash.

        ``_tensor`` must already be allocated on the main (default) stream by the caller;
        this method only enqueues unpack-stream kernels that fill it from the stash.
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
            self._tensor.view(paged_stash_buffer.cuda_buffer.dtype),
            num_tokens_tensor,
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
            # Compile-time constants: only the zero-fill reads the row count, so every other
            # caller keeps one kernel specialization whatever its token budget.
            MAX_NUM_TOKENS=max_num_tokens if zero_padded_tokens else 0,
            ZERO_PADDED_TOKENS=zero_padded_tokens,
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
        # Wait for stash to complete before starting the next layer
        stash_manager.wait_for_stash_to_complete()
        return tensor

    @staticmethod
    def backward(ctx, *grad_output):  # before backward
        # pylint: disable=missing-function-docstring
        # Initiate reload for next layer
        if (
            ctx.stash_manager.status == 'captured'
            and not ctx.stash_manager.runtime_schedule
            and ctx.stash_manager.current_schedule_index < len(ctx.stash_manager._pp_schedule)
        ):
            next_schedule_layer = ctx.stash_manager._pp_schedule[
                ctx.stash_manager.current_schedule_index
            ]
            if next_schedule_layer < 0:
                ctx.stash_manager.reload_paged_tensors(-next_schedule_layer)
                ctx.stash_manager.finish_te_graph_capture_group_io()

        return grad_output + (None, None)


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
        ctx.runtime_stash = False

        # Initiate stash for current layer and reload for next layer
        current_schedule_layer = stash_manager.get_schedule_layer(
            ctx.vp_stage + 1, ctx.layer_no, ctx.microbatch_no
        )
        if stash_manager.runtime_schedule and torch._C._current_graph_task_id() != -1:
            # Runtime-keyed mode, forward inside a backward pass: an activation checkpoint's
            # recompute. Whether this layer is worth a stash depends on what follows it, which
            # only the next commit or this layer's own backward tells (see the manager).
            stash_manager.defer_recompute_commit(ctx, current_schedule_layer)
        elif stash_manager.status == 'captured':
            if stash_manager.runtime_schedule:
                # Runtime-keyed mode (chunk CUDA graphs): every layer stashes its own
                # activations and reloads them right before its own backward, so the captured
                # graphs do not depend on the recorded pipeline order, at any pipeline size.
                ctx.runtime_stash = True
                ctx.stash_manager.stash_paged_tensors(current_schedule_layer)
            else:
                next_schedule_layer = ctx.stash_manager._pp_schedule[
                    ctx.stash_manager.current_schedule_index + 1
                ]
                if current_schedule_layer != -next_schedule_layer:
                    # Start stash for current layer
                    ctx.stash_manager.stash_paged_tensors(current_schedule_layer)
                    if next_schedule_layer < 0:
                        # reload for next backward layer
                        ctx.stash_manager.reload_paged_tensors(-next_schedule_layer, no_wait=True)
                else:
                    ctx.stash_manager.remove_paged_tensor_from_stash()

        ctx.stash_manager.finish_te_graph_capture_group_io()
        ctx.stash_manager.current_schedule_index += 1
        # return the identical tensor
        return tensor

    @staticmethod
    def backward(ctx, *grad_output):  # before backward
        # pylint: disable=missing-function-docstring
        if ctx.vp_stage is not None:
            if ctx.runtime_stash:
                # Runtime-keyed mode: reload this layer's own activations now.
                ctx.stash_manager.reload_paged_tensors(
                    ctx.stash_manager.get_schedule_layer(
                        ctx.vp_stage + 1, ctx.layer_no, ctx.microbatch_no
                    )
                )
            else:
                # A recompute commit whose own backward comes first keeps its activations.
                ctx.stash_manager.keep_recompute_commit_in_place(ctx)
            ctx.stash_manager.update_pp_schedule(
                -(ctx.vp_stage + 1), -ctx.layer_no, -ctx.microbatch_no
            )
        ctx.stash_manager.current_schedule_index += 1
        current_stream = torch.cuda.current_stream()

        ctx.stash_manager.wait_for_stash_to_complete()
        if ctx.stash_manager._unpack_stream_status == 'reloading':
            current_stream.wait_stream(ctx.stash_manager.unpack_stream)
            ctx.stash_manager._unpack_stream_status = 'idle'

        return grad_output + (None, None)


class PagedStashManager:
    """
    Singleton manager for coordinating paged stashing across pipeline stages.
    Manages chunk handlers, synchronizes GPU-GPU transfers,
    and handles virtual pipeline parallelism
    """

    STASH_MGR = None
    # Defaults for instances that did not run __init__ (stand-ins in unit tests).
    runtime_schedule = False
    _warned_nothing_to_stash = False
    _deferred_recompute_commit = None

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
        self._pack_stream = torch.cuda.Stream()
        # Currently paged stashing is not stream-safe, so use the same stream for packing
        # and unpacking
        self._unpack_stream = self._pack_stream
        self._pack_stream_status = 'idle'  # idle, stashing
        self._unpack_stream_status = 'idle'  # idle, reloading
        self.paged_tensors_to_stash = []
        self.paged_tensors_stash_in_progress = []
        self.paged_tensors_to_reload = {}

        self.iteration = 0
        self._current_layer_name = None
        self.vp_size = None
        self.current_vp_stage = None
        self.status = 'begin'  # begin, capture, captured
        # If element is +ve, it denotes forward pass of vp stage,
        # if -ve, it denotes backward pass of vp stage
        self._pp_schedule = None
        self.current_layer = None
        self.current_microbatch = None
        self.current_schedule_index = None
        self._te_graph_capture = False
        # Runtime-keyed mode: stash/reload keys come from the live (vp, layer, microbatch)
        # counters instead of the recorded pipeline order (chunk CUDA graphs).
        self.runtime_schedule = False
        self._warned_nothing_to_stash = False
        # Runtime-keyed mode, backward-time recompute: the commit whose stash is undecided,
        # as (autograd ctx, schedule layer, its paged tensors), and during schedule discovery
        # the paged tensors that the commit in progress has saved so far.
        self._deferred_recompute_commit = None
        self._recompute_commit_tensors = []

        # Track max tokens needed across all vp_stages grouped by dtype and hidden_size
        self.max_tokens_across_vp_stages = None
        self.temp_tokens_across_vp_stages = None
        # Track max tokens computed from avg_num_tokens (heuristic) across all vp_stages
        self.max_avg_tokens_across_vp_stages = None
        self.temp_avg_tokens_across_vp_stages = None
        # The number of in-flight microbatches that the maxima above stand for, once a chunk
        # capture raised them above the discovery iteration's own (reserve_for_capture_order).
        self._sized_for_in_flight_peak = None

        self.num_tokens_tensor = None
        self.max_num_tokens = None
        # Optional hint: expected/average number of tokens (e.g., pre-padding estimate)
        self.avg_num_tokens = None
        self.stash_buffers = None
        self.overflow = None
        self.host_spill = None
        self.device = None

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
    def unpack_stream(self):
        """Get the unpack stream."""
        return self._unpack_stream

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

    def remove_paged_tensor_from_stash(self):
        """Remove all paged tensors from the stash list."""
        if self.status == 'captured':
            self.paged_tensors_to_stash.clear()
        else:
            pass

    def defer_recompute_commit(self, ctx, pp_schedule_layer):
        """Runtime-keyed mode: a MoE layer committed inside a backward-time recompute.

        The recorded-order schedule stashes a layer unless its own backward is the next entry.
        A recompute forward runs its segment's layers one after the other and the backward then
        walks them in reverse, so only the last layer of a segment is consumed at once; with
        one layer per segment that is every layer. The runtime-keyed mode cannot look ahead, so
        it holds the commit back: the next commit of the same recompute shows that this one is
        not the last and stashes it (``_settle_recompute_commit``), its own backward shows that
        it is and leaves its activations in place (``keep_recompute_commit_in_place``).
        During schedule discovery the same decision selects the tensors that size the buffers.
        """
        self._settle_recompute_commit(stash=True)
        if self.status == 'captured':
            tensors, self.paged_tensors_to_stash = self.paged_tensors_to_stash, []
        else:
            tensors, self._recompute_commit_tensors = self._recompute_commit_tensors, []
        self._deferred_recompute_commit = (ctx, pp_schedule_layer, tensors)

    def keep_recompute_commit_in_place(self, ctx):
        """The backward of ``ctx`` runs: if its stash was still undecided, it is not needed."""
        deferred = self._deferred_recompute_commit
        if deferred is not None and deferred[0] is ctx:
            self._settle_recompute_commit(stash=False)

    def _settle_recompute_commit(self, stash):
        """Decide the held-back recompute commit, if any."""
        deferred = self._deferred_recompute_commit
        if deferred is None:
            return
        self._deferred_recompute_commit = None
        ctx, pp_schedule_layer, tensors = deferred
        if not stash:
            return
        if self.status == 'captured':
            # The queue already holds the saves of the commit that revealed the decision.
            held, self.paged_tensors_to_stash = self.paged_tensors_to_stash, tensors
            ctx.runtime_stash = True
            self.stash_paged_tensors(pp_schedule_layer)
            self.paged_tensors_to_stash = held
        elif self.status == 'capture':
            for paged_tensor in tensors:
                self._count_stash_tokens(*paged_tensor.stash_size_record)
                paged_tensor.stash_size_record = None

    def _count_stash_tokens(self, key, actual_num_tokens, avg_num_tokens):
        """Schedule discovery: add one saved tensor to the live totals that size the buffers.

        ``key`` is ``(dtype, hidden_size)``; ``avg_num_tokens`` is None without the hint.
        """
        if key not in self.temp_tokens_across_vp_stages:
            self.temp_tokens_across_vp_stages[key] = 0
            self.max_tokens_across_vp_stages[key] = 0
            self.temp_avg_tokens_across_vp_stages[key] = 0
            self.max_avg_tokens_across_vp_stages[key] = 0

        self.temp_tokens_across_vp_stages[key] += actual_num_tokens
        self.max_tokens_across_vp_stages[key] = max(
            self.max_tokens_across_vp_stages[key], self.temp_tokens_across_vp_stages[key]
        )

        # Track avg tokens across vp stages (if provided) using the same accumulation model.
        if avg_num_tokens is not None:
            self.temp_avg_tokens_across_vp_stages[key] += avg_num_tokens
            self.max_avg_tokens_across_vp_stages[key] = max(
                self.max_avg_tokens_across_vp_stages[key],
                self.temp_avg_tokens_across_vp_stages[key],
            )

    def stash_paged_tensors(self, pp_schedule_layer):
        """Stash the paged tensors."""
        current_stream = torch.cuda.current_stream()
        self.pack_stream.wait_stream(current_stream)

        with torch.cuda.stream(self.pack_stream):
            if self.status == 'captured':
                self._pack_stream_status = 'stashing'
                if pp_schedule_layer not in self.paged_tensors_to_reload:
                    self.paged_tensors_to_reload[pp_schedule_layer] = []
                assert len(self.paged_tensors_to_reload[pp_schedule_layer]) == 0, (
                    f"paged_tensors_to_reload {pp_schedule_layer} is not empty "
                    f"{self.paged_tensors_to_reload[pp_schedule_layer]}"
                )
                while len(self.paged_tensors_to_stash) > 0:
                    paged_tensor = self.paged_tensors_to_stash.pop(0)
                    stash_buffer = self.stash_buffers[paged_tensor.dtype][paged_tensor.hidden_size]
                    paged_tensor.offload_to_stash(
                        stash_buffer,
                        block_size=self.copy_block_size,
                        max_blocks=self.copy_max_blocks,
                    )
                    self.paged_tensors_to_reload[pp_schedule_layer].append(paged_tensor)
                    self.paged_tensors_stash_in_progress.append(paged_tensor)
            else:
                pass
        assert (
            len(self.paged_tensors_to_stash) == 0
        ), f"paged_tensors_to_stash is not empty {self.paged_tensors_to_stash}"

    def wait_for_stash_to_complete(self):
        """Wait for stash to complete."""
        current_stream = torch.cuda.current_stream()
        if self._pack_stream_status == 'stashing':
            current_stream.wait_stream(self.pack_stream)
            self._pack_stream_status = 'idle'

            # Deallocate original tensor after stash is complete
            while len(self.paged_tensors_stash_in_progress) > 0:
                paged_tensor = self.paged_tensors_stash_in_progress.pop(0)
                paged_tensor._original_tensor = None

    def reload_paged_tensors(self, pp_schedule_layer, no_wait=False):
        """Reload the paged tensors."""
        current_stream = torch.cuda.current_stream()
        # Avoid waiting for main stream if reload is immediately after stash
        # since stash is already waiting for main stream
        if not no_wait or self.unpack_stream != self.pack_stream:
            self.unpack_stream.wait_stream(current_stream)

        reload_batch = []
        if self.status == 'captured':
            while len(self.paged_tensors_to_reload[pp_schedule_layer]) > 0:
                reload_batch.append(self.paged_tensors_to_reload[pp_schedule_layer].pop(0))

        # Allocate reload buffers on the current (main) stream; unpack waits below before fill.
        for paged_tensor in reload_batch:
            paged_tensor._tensor = torch.empty(
                paged_tensor.original_shape, dtype=paged_tensor.dtype, device=paged_tensor.device
            )

        if reload_batch:
            self.unpack_stream.wait_stream(current_stream)

        with torch.cuda.stream(self.unpack_stream):
            if self.status == 'captured':
                self._unpack_stream_status = 'reloading'
                for paged_tensor in reload_batch:
                    stash_buffer = self.stash_buffers[paged_tensor.dtype][paged_tensor.hidden_size]
                    paged_tensor.reload_from_stash(
                        stash_buffer,
                        block_size=self.copy_block_size,
                        max_blocks=self.copy_max_blocks,
                        zero_padded_tokens=self.runtime_schedule,
                    )
            else:
                pass
            assert len(self.paged_tensors_to_reload[pp_schedule_layer]) == 0, (
                f"paged_tensors_to_reload {pp_schedule_layer} is not empty "
                f"{self.paged_tensors_to_reload[pp_schedule_layer]}"
            )

    def allocate_stash_buffers(
        self,
        moe_paged_stash_buffer_size_factor_cuda: float = 1.10,
        moe_paged_stash_buffer_size_factor_cpu: float = 0.0,
    ):
        """Allocate stash buffers organized by [dtype][hidden_size]."""
        self.stash_buffers = {}
        flag_device = self.device if self.device is not None else torch.cuda.current_device()
        if self.overflow is None:
            self.overflow = torch.zeros(1, dtype=torch.int64, device=flag_device)
        else:
            self.overflow.zero_()
        if self.host_spill is None:
            self.host_spill = torch.zeros(1, dtype=torch.int64, device=flag_device)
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

    def restart_capture(self):
        """Forget the recorded schedule and sizes, so the next eager steps record them again.

        Used when the static token budget changes after capture (capacity overflow recovery):
        the recorded sizes belong to the old budget. The next ``paged_stash_reset`` calls take
        the manager through ``capture`` to ``captured`` as at the start of training.
        """
        self.release_stash_buffers()
        self.status = 'begin'
        self._pp_schedule = None
        # The layer and micro-batch counters are advanced by the step that just failed; the
        # recorded schedule must start from the first layer again.
        self.current_layer = None
        self.current_microbatch = None
        self.current_schedule_index = 0
        self.max_tokens_across_vp_stages = None
        self.temp_tokens_across_vp_stages = None
        self.max_avg_tokens_across_vp_stages = None
        self.temp_avg_tokens_across_vp_stages = None
        self._sized_for_in_flight_peak = None

    def prepare_stash_buffers(self, config=None):
        """Allocate and reset buffers for an already-recorded paged-stash schedule.

        This intentionally leaves the iteration and pipeline schedule coordinates unchanged so
        TE graph capture can recover buffers released by a warmup fallback without pretending to
        start another training iteration.
        """
        assert (
            self.status == 'captured'
        ), "Paged stash buffers can only be prepared after the schedule has been captured."
        if self.stash_buffers is None:
            cuda_factor = (
                config.moe_paged_stash_buffer_size_factor_cuda if config is not None else 1.10
            )
            cpu_factor = (
                config.moe_paged_stash_buffer_size_factor_cpu if config is not None else 0.0
            )
            self.allocate_stash_buffers(
                moe_paged_stash_buffer_size_factor_cuda=cuda_factor,
                moe_paged_stash_buffer_size_factor_cpu=cpu_factor,
            )

        assert (
            self.stash_buffers is not None
        ), "Paged stash: captured state but stash_buffers is None after allocation."
        if (
            self.runtime_schedule
            and not self.stash_buffers
            # {}: this rank saved MoE activations, but none in a commit that is stashed. None: it
            # has no paged MoE layer at all (e.g. a dense pipeline stage), which needs no remark.
            and self.max_tokens_across_vp_stages is not None
            and not self._warned_nothing_to_stash
        ):
            self._warned_nothing_to_stash = True
            log_single_rank(
                logger,
                logging.WARNING,
                "Paged stash: moe_paged_stash has no effect on this rank. Every MoE layer of its "
                "pipeline stage is recomputed in the backward as the last MoE layer of its "
                "recompute segment (full recompute with one MoE layer per segment, or selective "
                "recompute of 'moe'), so its activations are consumed at once: nothing is "
                "stashed and no page buffers are allocated here. Other pipeline stages may "
                "still stash.",
            )
        for dtype_buffers in self.stash_buffers.values():
            for stash_buffer in dtype_buffers.values():
                stash_buffer.reset()
        self.overflow.zero_()
        self.host_spill.zero_()
        assert (
            len(self.paged_tensors_to_stash) == 0
        ), f"paged_tensors_to_stash is not empty {self.paged_tensors_to_stash}"
        assert len(self.paged_tensors_stash_in_progress) == 0, (
            f"paged_tensors_stash_in_progress is not empty "
            f"{self.paged_tensors_stash_in_progress}"
        )

    def discovered_microbatches(self):
        """``(microbatches the discovery iteration ran, VP stages with paged layers)``.

        Read from the forward entries of the recorded schedule. A forward that an activation
        recompute runs inside a backward is recorded under the number of the latest forward
        microbatch, so it adds no microbatch of its own.
        """
        microbatches = {}
        for schedule_layer in self._pp_schedule or ():
            if schedule_layer > 0:
                microbatches.setdefault(schedule_layer // 1_000_000, set()).add(
                    schedule_layer % 1_000
                )
        count = max((len(numbers) for numbers in microbatches.values()), default=0)
        return count, set(microbatches)

    @staticmethod
    def _in_flight_peak(order, paged_vp_stages):
        """The most microbatches a chunk-level pipeline order keeps in flight on the VP stages
        with paged layers. ``order`` names model chunks from 1: ``c`` is a forward of chunk
        ``c``, ``-c`` its backward (``convert_te_cuda_graph_schedule_table_to_order``)."""
        in_flight = peak = 0
        for chunk_id in order:
            if abs(chunk_id) in paged_vp_stages:
                in_flight += 1 if chunk_id > 0 else -1
                peak = max(peak, in_flight)
        return peak

    def reserve_for_capture_order(self, order, discovery_order, config=None):
        """Size the page buffers for the pipeline order the chunk graphs are captured for.

        The buffers are sized from the first eager iteration: the peak of its concurrently
        stashed tokens, times the configured factor. With dynamic microbatches that iteration
        may have run fewer microbatches than the pipeline keeps in flight in a later step
        (fewer packs than this stage holds), while the graphs are captured for every step up
        to their slot count. A longer step would then overflow the buffers, which ends a run
        that replays graphs (there is no eager retry).

        ``order`` is the capture's chunk-level pipeline order and ``discovery_order`` the order
        of the same schedule for the microbatches the discovery iteration ran
        (``discovered_microbatches``). When the capture order keeps more microbatches in
        flight, the recorded maxima are raised by that ratio and the buffers are allocated
        again. Layers that are recomputed in the backward are stashed inside one backward only,
        so for them the ratio is an upper bound.
        """
        if (
            self.status != 'captured'
            or order is None
            or discovery_order is None
            or self.max_tokens_across_vp_stages is None
        ):
            return
        _, paged_vp_stages = self.discovered_microbatches()
        discovered_peak = self._in_flight_peak(discovery_order, paged_vp_stages)
        capture_peak = self._in_flight_peak(order, paged_vp_stages)
        sized_for = self._sized_for_in_flight_peak or discovered_peak
        if sized_for <= 0 or capture_peak <= sized_for:
            return
        for maxima in (self.max_tokens_across_vp_stages, self.max_avg_tokens_across_vp_stages):
            for key, tokens in maxima.items():
                maxima[key] = math.ceil(tokens * capture_peak / sized_for)
        self._sized_for_in_flight_peak = capture_peak
        log_single_rank(
            logger,
            logging.WARNING,
            "Paged stash: the chunk CUDA graphs are captured for a pipeline order that keeps "
            f"{capture_peak} microbatches with paged MoE activations in flight, and the page "
            f"buffers were sized for {sized_for} (the first iteration ran fewer microbatches "
            "than the pipeline holds in flight). Sizing them for the capture order "
            f"({capture_peak / sized_for:.2f}x).",
        )
        if self.stash_buffers is not None:
            torch.cuda.synchronize()
            self.stash_buffers = None
            if not torch.cuda.is_current_stream_capturing():
                # Hand the blocks of the old buffers back before the larger ones are
                # allocated (as paged_stash_reset does before it allocates the stash).
                torch.cuda.empty_cache()
        self.prepare_stash_buffers(config)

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

        if not self.runtime_schedule:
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

    def _get_pp_layer_templates(self):
        """Return per-VP paged-layer templates from the recorded runtime schedule."""
        if not self._pp_schedule:
            raise RuntimeError("Paged stash has no recorded pipeline schedule.")

        events = {}
        for schedule_layer in self._pp_schedule:
            encoded_layer = abs(schedule_layer)
            vp_stage = encoded_layer // 1_000_000
            layer_and_microbatch = encoded_layer % 1_000_000
            layer_no = layer_and_microbatch // 1_000
            microbatch_no = layer_and_microbatch % 1_000
            direction = 1 if schedule_layer > 0 else -1
            events.setdefault((direction, vp_stage, microbatch_no), []).append(layer_no)

        layer_templates = {}
        microbatch_starts = {}
        for vp_stage in range(1, self.vp_size + 1):
            forward_microbatches = sorted(
                microbatch_no
                for direction, event_vp_stage, microbatch_no in events
                if direction == 1 and event_vp_stage == vp_stage
            )
            if not forward_microbatches:
                continue
            if forward_microbatches != list(
                range(forward_microbatches[0], forward_microbatches[-1] + 1)
            ):
                raise RuntimeError(
                    "Paged-stash warmup recorded non-contiguous microbatch IDs for VP stage "
                    f"{vp_stage}: {forward_microbatches}."
                )

            template = events[(1, vp_stage, forward_microbatches[0])]
            for microbatch_no in forward_microbatches:
                forward_layers = events[(1, vp_stage, microbatch_no)]
                backward_layers = events.get((-1, vp_stage, microbatch_no))
                if forward_layers != template:
                    raise RuntimeError(
                        "Paged-stash layer order changed across warmup microbatches for VP stage "
                        f"{vp_stage}: {forward_layers} != {template}."
                    )
                if backward_layers != list(reversed(template)):
                    raise RuntimeError(
                        "Paged-stash backward layer order does not reverse the forward order for "
                        f"VP stage {vp_stage}, microbatch {microbatch_no}: "
                        f"{backward_layers} != {list(reversed(template))}."
                    )

            layer_templates[vp_stage] = tuple(template)
            microbatch_starts[vp_stage] = forward_microbatches[0]

        if not layer_templates:
            raise RuntimeError("Paged-stash warmup did not record any paged layers.")
        return layer_templates, microbatch_starts

    def _build_te_graph_capture_schedule(self, order):
        """Expand TE's chunk-level order into capture-only paged-layer entries."""
        if order is None:
            raise RuntimeError("Paged stash requires TE's pipeline order for graph capture.")

        layer_templates, microbatch_starts = self._get_pp_layer_templates()
        next_forward_microbatch = dict(microbatch_starts)
        next_backward_microbatch = dict(microbatch_starts)
        schedule = []
        for chunk_id in order:
            if not isinstance(chunk_id, int):
                raise RuntimeError(
                    "Paged stash requires a chunk-level integer PP order; layer-wise overlap "
                    f"entry {chunk_id!r} is not supported."
                )
            vp_stage = abs(chunk_id)
            if not 1 <= vp_stage <= self.vp_size:
                raise RuntimeError(
                    "Paged stash received an invalid VP stage in TE's graph capture order: "
                    f"chunk ID {chunk_id}, expected magnitude in [1, {self.vp_size}]."
                )
            template = layer_templates.get(vp_stage)
            if template is None:
                continue
            if chunk_id > 0:
                microbatch_no = next_forward_microbatch[vp_stage]
                next_forward_microbatch[vp_stage] += 1
                for layer_no in template:
                    schedule.append(self.get_schedule_layer(vp_stage, layer_no, microbatch_no))
            else:
                microbatch_no = next_backward_microbatch[vp_stage]
                next_backward_microbatch[vp_stage] += 1
                for layer_no in reversed(template):
                    schedule.append(-self.get_schedule_layer(vp_stage, layer_no, microbatch_no))

        if not schedule:
            raise RuntimeError("The pipeline order did not contain any paged-stash VP stage.")
        for vp_stage in layer_templates:
            if next_forward_microbatch[vp_stage] != next_backward_microbatch[vp_stage]:
                raise RuntimeError(
                    "Paged-stash pipeline order has unbalanced forward/backward passes for VP "
                    f"stage {vp_stage}: next forward microbatch "
                    f"{next_forward_microbatch[vp_stage]}, next backward microbatch "
                    f"{next_backward_microbatch[vp_stage]}."
                )
        return schedule

    def start_te_graph_capture(self, order, config=None):
        """Temporarily install TE's final capture order as the paged-stash schedule."""
        if self.status != 'captured':
            raise RuntimeError(
                "Paged stash must finish its schedule and buffer warmup before TE graph capture."
            )
        if self._te_graph_capture:
            raise RuntimeError("Paged-stash TE graph capture is already active.")
        capture_schedule = self._build_te_graph_capture_schedule(order)
        self.prepare_stash_buffers(config)
        runtime_state = (
            self.enabled,
            self._pp_schedule,
            self.current_schedule_index,
            self.current_layer,
            self.current_microbatch,
            self.current_vp_stage,
        )
        self._pp_schedule = capture_schedule
        # Forward-only evaluation disables the singleton manager and can run immediately before
        # capture. Capture readiness is tracked by ``status``; temporarily re-enable the manager
        # so the directly-invoked TE callables still execute their stash hooks.
        self.enabled = True
        self._te_graph_capture = True
        self.current_schedule_index = 0
        # Install capture-private schedule coordinates. The list cursors must not alias the
        # saved runtime lists; the VP stage stays unset until decoded from the capture schedule.
        self.current_layer = None
        self.current_microbatch = None
        self.current_vp_stage = None
        return runtime_state

    def finish_te_graph_capture(self, runtime_state):
        """Leave TE capture mode and restore the current global-batch schedule."""
        if not self._te_graph_capture:
            return
        self._te_graph_capture = False
        (
            self.enabled,
            self._pp_schedule,
            self.current_schedule_index,
            self.current_layer,
            self.current_microbatch,
            self.current_vp_stage,
        ) = runtime_state

    def finish_te_graph_capture_group_io(self):
        """Join auxiliary stash streams before a TE per-layer graph capture ends."""
        if not self._te_graph_capture:
            return

        self.wait_for_stash_to_complete()
        if self._unpack_stream_status == 'reloading':
            torch.cuda.current_stream().wait_stream(self.unpack_stream)
            self._unpack_stream_status = 'idle'

    def prepare_te_graph_capture_forward(self):
        """Align CPU schedule state before each TE capture-time MoE forward.

        ``make_graphed_callables`` captures layers directly without calling the model-level
        paged-stash chunk handlers. Reuse the already-recorded pipeline schedule as the
        source of truth for each capture-time forward.
        """
        if not self._te_graph_capture:
            return
        if self.current_schedule_index == len(self._pp_schedule):
            self.current_schedule_index = 0
        if not 0 <= self.current_schedule_index < len(self._pp_schedule):
            raise RuntimeError(
                "Paged-stash TE graph capture schedule index is out of range: "
                f"{self.current_schedule_index} of {len(self._pp_schedule)}."
            )

        schedule_layer = self._pp_schedule[self.current_schedule_index]
        if schedule_layer <= 0:
            raise RuntimeError(
                "Paged-stash TE graph capture expected a forward schedule entry, "
                f"but found {schedule_layer} at index {self.current_schedule_index}."
            )

        vp_stage = schedule_layer // 1_000_000
        layer_and_microbatch = schedule_layer % 1_000_000
        layer_no = layer_and_microbatch // 1_000
        microbatch_no = layer_and_microbatch % 1_000
        if not 1 <= vp_stage <= self.vp_size:
            raise RuntimeError(f"Paged-stash TE graph capture decoded invalid VP stage {vp_stage}.")

        if self.current_layer is None or len(self.current_layer) != self.vp_size:
            self.current_layer = [1 for _ in range(self.vp_size)]
            self.current_microbatch = [0 for _ in range(self.vp_size)]
        self.current_vp_stage = vp_stage - 1
        self.current_layer[self.current_vp_stage] = layer_no
        self.current_microbatch[self.current_vp_stage] = microbatch_no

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

        avg_num_tokens = None
        stash_size_record = None
        if self.status == 'capture':

            self.num_tokens = self.num_tokens_tensor.item()
            actual_num_tokens = (
                self.num_tokens // SCALE_INV_BLOCK_SIZE if columnwise_scale_inv else self.num_tokens
            )

            avg_num_tokens = int(self.avg_num_tokens) if self.avg_num_tokens is not None else None

            stash_size_record = (
                (dtype, hidden_size),
                actual_num_tokens,
                (
                    None
                    if avg_num_tokens is None
                    else (
                        avg_num_tokens
                        if not columnwise_scale_inv
                        else avg_num_tokens // SCALE_INV_BLOCK_SIZE
                    )
                ),
            )
            if not (self.runtime_schedule and torch._C._current_graph_task_id() != -1):
                self._count_stash_tokens(*stash_size_record)
                stash_size_record = None
            # else: a backward-time recompute in the runtime-keyed mode. Its tensors count
            # only if the commit turns out to be stashed (defer_recompute_commit).

            # Since capture stage does not use CUDA graph, we can truncate
            # the saved tensor to actual num_tokens
            new_size = (actual_num_tokens * hidden_size,)

            tensor_truncated = torch.empty(new_size, dtype=dtype, device=tensor.device)
            tensor_truncated.copy_(tensor[: actual_num_tokens * hidden_size])
            tensor = tensor_truncated

        tensor.grouped_tensor_scale_inv = columnwise_scale_inv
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
        )

        # Not None: schedule discovery has not counted this tensor towards the buffer sizes.
        paged_tensor.stash_size_record = stash_size_record
        if stash_size_record is not None:
            self._recompute_commit_tensors.append(paged_tensor)

        if self.status == 'captured':
            self.add_paged_tensor_to_stash(paged_tensor)
        return paged_tensor

    def on_get_saved_tensor(self, saved_state: Any) -> torch.Tensor:
        """
        Hook called when autograd retrieves a saved tensor during backward pass.
        Returns the actual tensor (potentially reloading from CPU).
        """
        if isinstance(saved_state, (PagedTensor)):
            columnwise_scale_inv = saved_state.is_columnwise_scale_inv
            if self.status == 'capture':
                num_tokens = saved_state.num_tokens_tensor.item()
                key = (saved_state.dtype, saved_state.hidden_size)
                # A recompute tensor that was never counted (its commit was not stashed).
                counted = getattr(saved_state, "stash_size_record", None) is None
                if counted and key in self.temp_tokens_across_vp_stages:
                    self.temp_tokens_across_vp_stages[key] -= (
                        num_tokens
                        if not columnwise_scale_inv
                        else num_tokens // SCALE_INV_BLOCK_SIZE
                    )
                if (
                    counted
                    and saved_state.avg_num_tokens is not None
                    and key in self.temp_avg_tokens_across_vp_stages
                ):
                    self.temp_avg_tokens_across_vp_stages[key] -= (
                        int(saved_state.avg_num_tokens)
                        if not columnwise_scale_inv
                        else int(saved_state.avg_num_tokens) // SCALE_INV_BLOCK_SIZE
                    )

                # Handle 1-byte tensors (torch.uint8)
                dtype = saved_state._tensor.dtype
                if saved_state._tensor.element_size() == 1:
                    saved_state._tensor = saved_state._tensor.view(torch.uint8)

                # Pad the tensor to the max number of tokens
                # check if the tensor is 1D
                assert (
                    saved_state._tensor.ndim == 1
                ), f"saved_state._tensor.ndim is not 1 {saved_state._tensor.ndim}"
                npad = (self.max_num_tokens - num_tokens) * saved_state.hidden_size
                if columnwise_scale_inv:
                    npad = npad // SCALE_INV_BLOCK_SIZE
                pad = (0, npad)
                saved_state._tensor = torch.nn.functional.pad(saved_state._tensor, pad).view(dtype)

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
    stash_manager.prepare_te_graph_capture_forward()
    return PipelinePreScheduleFunction.apply(tensor, stash_manager)


def get_paged_stash_context(
    name=None,
    max_num_tokens=None,
    num_tokens_tensor=None,
    avg_num_tokens=None,
    clone_num_tokens=True,
):
    """Get the paged stash context, snapshotting token counts by default.
    We would want to not clone num_tokens_tensor for megamoe backend which
    creates the context before dispatch populates the num_tokens_tensor
    """
    stash_manager = PagedStashManager.get_instance()
    if not stash_manager.enabled:
        return nullcontext()
    stash_manager.max_num_tokens = max_num_tokens
    stash_manager.avg_num_tokens = avg_num_tokens
    assert num_tokens_tensor is not None and isinstance(num_tokens_tensor, torch.Tensor)
    stash_manager.num_tokens_tensor = (
        num_tokens_tensor.clone() if clone_num_tokens else num_tokens_tensor
    )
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


def paged_stash_init_capture_chunk_handler(vp_size, vp_stage):
    """``paged_stash_init_chunk_handler`` for one capture-time forward of a chunk CUDA graph.

    Transformer Engine runs every slot of a stage once per pass (its eager passes, then the
    recorded one), so a capture runs more forwards than a step has microbatches, and nothing
    restarts the microbatch counter in between. A runtime key only has to be unique among the
    stashes in flight (``stash_paged_tensors`` asserts that its key holds none), so the
    microbatch field wraps within the three digits a key gives it.
    """
    paged_stash_init_chunk_handler(vp_size, vp_stage)
    stash_manager = PagedStashManager.get_instance()
    vp_stage_index = stash_manager.current_vp_stage
    stash_manager.current_microbatch[vp_stage_index] = (
        stash_manager.current_microbatch[vp_stage_index] - 1
    ) % 999 + 1


@contextmanager
def paged_stash_te_graph_capture(enabled, order=None, config=None):
    """Scope TE capture over a stash schedule built from TE's final capture order."""
    if not enabled:
        yield
        return

    stash_manager = PagedStashManager.get_instance()
    runtime_state = stash_manager.start_te_graph_capture(order, config=config)
    try:
        yield
    finally:
        stash_manager.finish_te_graph_capture(runtime_state)


def paged_stash_wait_for_stash_to_complete():
    """Join the stash's pack stream at a whole-block CUDA graph boundary."""
    stash_manager = PagedStashManager.get_instance()
    if stash_manager.enabled:
        stash_manager.wait_for_stash_to_complete()


def configure_runtime_schedule(stash_manager, enabled, config):
    """Select recorded-order or runtime-keyed scheduling for this iteration.

    Chunk-wise TE CUDA graphs capture whole decoder blocks, so a captured backward holds each
    layer's reload (and, with full recompute, its recompute forward) itself. The stash keys are
    then the live (vp, layer, microbatch) coordinates and no cross-layer prefetch is derived from
    the recorded pipeline order: a layer that saves its activations in the forward stashes them
    there and reloads them before its own backward, so PP=1 and the last pipeline stage take the
    same path as any other stage; a layer that is recomputed in the backward follows
    ``PagedStashManager.defer_recompute_commit``. Sets ``runtime_schedule`` on ``stash_manager``.
    """
    stash_manager.runtime_schedule = bool(
        enabled
        and config is not None
        and getattr(config, 'cuda_graph_impl', 'none') == 'chunk_wise'
        and getattr(config, 'moe_paged_stash', False)
    )


def paged_stash_prepare_for_cuda_graph_capture(config):
    """Make sure the page buffers exist before a chunk CUDA graph records their addresses.

    A pre-capture overflow retry releases the page buffers, and TE capture starts before the
    next pipeline schedule (and therefore before its ``paged_stash_reset``) would re-create them.
    """
    stash_manager = PagedStashManager.get_instance()
    if stash_manager.status != 'captured':
        # No training schedule drove the manager at all, or its discovery is incomplete.
        assert not stash_manager.enabled, (
            "Paged stash must finish schedule and capacity discovery before chunk CUDA graph "
            "capture (cuda_graph_warmup_steps >= 2)."
        )
        return
    # Forward-only evaluation disables the singleton manager and can run immediately before
    # the capture, which precedes the paged_stash_reset of its training iteration. Capture
    # readiness is tracked by ``status``; re-enable the manager so the captured blocks execute
    # their stash hooks (that iteration's reset sets ``enabled`` for its own pass anyway).
    stash_manager.enabled = True
    configure_runtime_schedule(stash_manager, True, config)
    stash_manager._deferred_recompute_commit = None
    stash_manager._recompute_commit_tensors = []
    # Restart the runtime coordinates as well: every evaluation forward advances the microbatch
    # counter, a disabled reset returns before it restarts them, and a stash key holds three
    # digits per field. The first capture-time forward opens them again (update_model_chunk).
    stash_manager.current_layer = None
    stash_manager.current_microbatch = None
    if stash_manager.stash_buffers is None:
        stash_manager.prepare_stash_buffers(config)
    assert stash_manager.stash_buffers is not None


def paged_stash_reserve_for_capture_order(order, discovery_order, config):
    """Size the page buffers for the chunk-level pipeline order of a chunk CUDA graph capture
    (``PagedStashManager.reserve_for_capture_order``); after
    ``paged_stash_prepare_for_cuda_graph_capture``, before the capture starts."""
    PagedStashManager.get_instance().reserve_for_capture_order(order, discovery_order, config)


def paged_stash_reset(enabled=True, config=None):
    """Reset the chunk handler, called at the start of a training iteration.

    config: optional TransformerConfig; if provided, moe_paged_stash_buffer_size_factor_cuda/cpu
    and moe_paged_stash_page_size are read from it. Otherwise defaults to 1.10 (CUDA), 0.0 (CPU).
    Copy launch sizes are fixed for the current device: 4096/8192 on Rubin (SM107),
    1024/2048 elsewhere.
    """
    stash_manager = PagedStashManager.get_instance()
    stash_manager.enabled = enabled
    configure_runtime_schedule(stash_manager, enabled, config)
    # A recompute commit is decided within its own backward; nothing carries over a schedule.
    stash_manager._deferred_recompute_commit = None
    stash_manager._recompute_commit_tensors = []
    stash_manager.iteration += 1
    if config is not None:
        stash_manager.page_size = config.moe_paged_stash_page_size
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
        stash_manager.status = 'captured'

    if stash_manager.status == 'captured':
        stash_manager.prepare_stash_buffers(config)
        stash_manager.current_layer = [1 for _ in range(stash_manager.vp_size)]
        stash_manager.current_microbatch = [0 for _ in range(stash_manager.vp_size)]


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
        self._te_graph_capture_finished = False
        self._te_graph_runtime_num_microbatches: int | None = None
        # Capacity overflow recovery (moe_capacity_overflow_recovery). The training loop hands
        # over how to tear the TE graphs down and how to capture them again; see
        # set_te_graph_recapture. _steps_until_recapture counts the eager steps left before the
        # capture; None when no capture is pending.
        self._te_graph_reset = None
        self._te_graph_capture = None
        self._overflow_recoveries = 0
        self._steps_until_recapture: int | None = None
        self.moe_layers = []
        self.megakernel_moe_layers = []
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
                megakernel = getattr(module, 'megakernel_experts', None)
                if callable(getattr(megakernel, 'invalidate_ep_bootstrap', None)):
                    if module not in self.megakernel_moe_layers:
                        self.megakernel_moe_layers.append(module)
                    _track_cfg(getattr(module, 'config', None))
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

    def mark_te_graph_captured(self, num_microbatches: int) -> None:
        """Record rank-consistent TE capture completion and its runtime schedule size."""
        self._te_graph_capture_finished = True
        self._te_graph_runtime_num_microbatches = num_microbatches
        # The capture ran the MoE layers on sample inputs, and their dispatch can exceed the
        # budget (identical sample tokens all pick the same experts). That is not an overflow of
        # a training step: left in place, it would end the job at the first graphed step.
        self._clear_overflow_accounting()

    def _clear_overflow_accounting(self) -> None:
        """Clear the over-budget and paged-stash overflow state accumulated so far."""
        for mlp in self.moe_layers:
            mlp.token_dispatcher.reset_over_budget()
        if self.stash_manager.overflow is not None:
            self.stash_manager.overflow.zero_()
        if self.stash_manager.host_spill is not None:
            self.stash_manager.host_spill.zero_()

    def set_te_graph_recapture(self, reset, capture) -> None:
        """Give the runner the two callables capacity overflow recovery needs.

        ``reset()`` deletes the captured TE graphs so the layers run eagerly; ``capture()``
        captures them again exactly as the training loop does at the warmup boundary.
        """
        self._te_graph_reset = reset
        self._te_graph_capture = capture

    def _te_whole_moe_graph_replay(self, training: bool) -> bool:
        """Whether this step replays captured TE whole-MoE graphs."""
        return (
            training
            and self.config.cuda_graph_impl in ("transformer_engine", "chunk_wise")
            and is_whole_moe_cuda_graph_scope(self.config.cuda_graph_modules)
            and self._te_graph_capture_finished
        )

    def _can_recover_from_overflow(self) -> bool:
        """Whether an overflow of captured TE graphs is recovered from instead of raised.

        Every input is the same on all ranks (config, wiring, a counter advanced only on reduced
        overflow counts), so all ranks take the same branch.
        """
        if not self.config.moe_capacity_overflow_recovery or self._te_graph_reset is None:
            return False
        limit = self.config.moe_capacity_overflow_max_recoveries  # 0: no limit
        return limit == 0 or self._overflow_recoveries < limit

    def _begin_overflow_recovery(self, overbudget_ranks: int) -> None:
        """Tear the captured TE graphs down so the overflowed step can be rerun eagerly."""
        self._overflow_recoveries += 1
        # check_moe_overflow clears these on the rerun; keep what the overflowed step reported.
        self._recovery_over_budget = overbudget_ranks > 0
        self._recovery_required_factor = self._required_capacity_factor
        self._te_graph_reset()
        self._te_graph_capture_finished = False
        self._steps_until_recapture = None
        limit = self.config.moe_capacity_overflow_max_recoveries
        log_single_rank(
            logger,
            logging.WARNING,
            "Paged stash: overflow after TE CUDA graph capture; deleted the graphs to rerun the "
            f"step without the static budget (recovery {self._overflow_recoveries}"
            + (f" of {limit})." if limit else ")."),
        )

    def _note_overflow_before_recapture(self, overbudget_ranks: int) -> None:
        """Keep what an overflow reported during the eager steps that precede the next capture."""
        self._recovery_over_budget = overbudget_ranks > 0
        self._recovery_required_factor = self._required_capacity_factor

    def _grown_capacity_factor(self) -> float:
        """The capacity factor to continue with after an over-budget step."""
        current = float(self.config.moe_expert_rank_capacity_factor)
        if self._recovery_required_factor is not None:
            target = self._recovery_required_factor * _RECOVERY_HEADROOM
        else:
            # The backend only signalled the overflow, so the need is unknown: take a step.
            target = current * _RECOVERY_BLIND_STEP
        # Two decimals, rounded up; the inner round keeps 2.2000000000000002 from becoming 2.21.
        target = max(current, math.ceil(round(target * 100, 6)) / 100)
        max_factor = self.config.moe_expert_rank_capacity_max_factor
        if max_factor is not None:
            target = min(target, float(max_factor))
        return target

    def _set_capacity_factor(self, factor: float) -> None:
        """Set ``moe_expert_rank_capacity_factor`` on every config and dispatcher that reads it."""
        for c in self._configs_to_sync_moe_paged_stash:
            if getattr(c, 'moe_expert_rank_capacity_factor', None) is not None:
                c.moe_expert_rank_capacity_factor = factor
        for mlp in self.moe_layers:
            dispatcher = mlp.token_dispatcher
            dispatcher.config.moe_expert_rank_capacity_factor = factor
            if hasattr(dispatcher._comm_manager, 'moe_expert_rank_capacity_factor'):
                dispatcher._comm_manager.moe_expert_rank_capacity_factor = factor

    def _regrow_before_recapture(self) -> None:
        """An eager step before the next capture overflowed again: raise the factor now.

        Capturing at a budget that has just overflowed would be thrown away at the next step.
        If the factor can still rise, it is raised and the eager steps start over, without using
        up a recovery (no graphs were deleted). At the ceiling nothing changes: the capture goes
        ahead, and a later overflow counts as a recovery.
        """
        current = float(self.config.moe_expert_rank_capacity_factor)
        factor = self._grown_capacity_factor() if self._recovery_over_budget else current
        if factor <= current:
            return
        self._set_capacity_factor(factor)
        if self.config.moe_paged_stash:
            self.stash_manager.restart_capture()
        self._steps_until_recapture = self.config.cuda_graph_warmup_steps
        log_single_rank(
            logger,
            logging.WARNING,
            "Paged stash: overflow again before the TE CUDA graphs were captured; "
            f"moe_expert_rank_capacity_factor {current:g} -> {factor:g}. The graphs are captured "
            f"after {self._steps_until_recapture} more eager step(s).",
        )

    def _finish_overflow_recovery(self) -> None:
        """After the rerun: raise the capacity factor and schedule the next graph capture."""
        current = float(self.config.moe_expert_rank_capacity_factor)
        factor = self._grown_capacity_factor() if self._recovery_over_budget else current
        if factor != current:
            self._set_capacity_factor(factor)
        # The stash sizes on record belong to the old budget (or were too small): record again.
        if self.config.moe_paged_stash:
            self.stash_manager.restart_capture()
        self._steps_until_recapture = self.config.cuda_graph_warmup_steps
        need = (
            f"the step needed {self._recovery_required_factor:.2f}"
            if self._recovery_required_factor is not None
            else "the need was not reported"
        )
        change = (
            f"moe_expert_rank_capacity_factor {current:g} -> {factor:g} ({need})"
            if factor != current
            else f"moe_expert_rank_capacity_factor stays {current:g}"
        )
        log_single_rank(
            logger,
            logging.WARNING,
            f"Paged stash: recovered from the overflow; {change}. TE CUDA graphs are captured "
            f"again after {self._steps_until_recapture} eager step(s).",
        )

    def _recapture_te_graphs_if_due(self, training: bool, num_microbatches: int) -> None:
        """Capture the TE graphs again once the eager steps after a recovery have run."""
        if not training or self._steps_until_recapture is None:
            return
        if self._steps_until_recapture > 0:
            self._steps_until_recapture -= 1
            return
        self._steps_until_recapture = None
        self._te_graph_capture()
        self.mark_te_graph_captured(num_microbatches)

    def _reset_qb_histograms(self) -> None:
        """Discard QB observations from a failed full-iteration attempt."""
        for mlp in self.moe_layers + self.megakernel_moe_layers:
            router = getattr(mlp, 'router', None)
            qb_histogram = getattr(router, 'qb_histogram', None)
            if qb_histogram is not None:
                qb_histogram.zero_()
            if getattr(router, 'qb_beta_accum', None) is not None:
                router.qb_beta_accum.zero_()
                router.qb_beta_count.zero_()
            qb_logit_span = getattr(router, "qb_logit_span", None)
            if qb_logit_span is not None:
                qb_logit_span.zero_()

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
        # keeps its single collective. A backend that does not report what it needed leaves 0.
        self._required_recv_capacity = None
        self._required_capacity_factor = None
        if overbudget_ranks > 0:
            # overbudget_ranks is the reduced count, so every rank is here and every rank must
            # join the reduction below, also one without a reporting MoE layer (a dense pipeline
            # stage sends zeros). [0] = rows needed, [1] = rows per rank at factor 1.
            needed = torch.zeros(2, dtype=torch.int64, device=flags.device)
            for mlp in self.moe_layers:
                required = mlp.token_dispatcher.check_required_capacity()
                if required is None:
                    continue
                comm_manager = mlp.token_dispatcher._comm_manager
                needed[0] = torch.maximum(needed[0], required.view(-1)[0])
                needed[1] = max(
                    int(needed[1]),
                    getattr(comm_manager, '_max_tokens_per_rank', 0)
                    * getattr(comm_manager, 'router_topk', 0),
                )
            torch.distributed.all_reduce(needed, op=torch.distributed.ReduceOp.MAX)
            required_rows, rows_at_factor_one = (int(v) for v in needed.tolist())
            if required_rows > 0:
                self._required_recv_capacity = required_rows
                # Track the updated cap factor to log for user
                if rows_at_factor_one > 0:
                    self._required_capacity_factor = required_rows / rows_at_factor_one

        return stash_overflow_ranks, overbudget_ranks, host_spill_ranks

    def _raise_if_te_whole_moe_graph_overflow(
        self, stash_overflow_ranks: int, overbudget_ranks: int, training: bool
    ) -> None:
        """Fail fast when a captured TE whole-MoE graph exceeds its static buffers.

        With moe_capacity_overflow_recovery the overflow is recovered from instead, until the
        allowed number of recoveries is used up.
        """
        if not self._te_whole_moe_graph_replay(training) or (
            stash_overflow_ranks == 0 and overbudget_ranks == 0
        ):
            return
        if self._can_recover_from_overflow():
            return

        raise RuntimeError(
            "Transformer Engine whole-MoE CUDA graph overflowed its static sync-free buffers: "
            f"paged stash overflow on {stash_overflow_ranks} rank(s), "
            f"expert-rank token budget overflow on {overbudget_ranks} rank(s). "
            "Dynamic fallback is not supported for an already captured TE whole-MoE graph. "
            "Increase --moe-expert-rank-capacity-factor and/or "
            "--moe-paged-stash-buffer-size-factor-cuda, then restart the job."
            + (
                f" (moe_capacity_overflow_recovery already handled {self._overflow_recoveries} "
                "overflow(s), which is moe_capacity_overflow_max_recoveries.)"
                if self.config.moe_capacity_overflow_recovery and self._te_graph_reset is not None
                else ""
            )
        )

    def _validate_te_whole_moe_graph_runtime(self, training: bool, num_microbatches: int) -> None:
        """Require the runtime microbatch count to remain fixed after TE graph capture."""
        te_whole_moe_paged_stash_replay = (
            training
            and self.config.cuda_graph_impl == "transformer_engine"
            and is_whole_moe_cuda_graph_scope(self.config.cuda_graph_modules)
            and self.config.moe_paged_stash
            and self._te_graph_capture_finished
        )
        if not te_whole_moe_paged_stash_replay:
            return

        if num_microbatches != self._te_graph_runtime_num_microbatches:
            raise RuntimeError(
                "Transformer Engine whole-MoE CUDA graphs with paged stash require a fixed "
                "runtime microbatch count after capture: expected "
                f"{self._te_graph_runtime_num_microbatches}, got {num_microbatches}."
            )

    def _restore_full_iteration_paged_stash_replay_state(self, training: bool) -> None:
        """Restore stash enablement when full-iteration replay skips the Python schedule."""

        if not isinstance(self.forward_backward_func, FullCudaGraphWrapper):
            return
        stage = "training" if training else "validation"
        if FullCudaGraphWrapper.cuda_graph[stage] is not None:
            self.stash_manager.enabled = training and self.config.moe_paged_stash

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
            # HybridEP reports a required capacity too, but has no receive budget to grow.
            grew = [
                mlp.token_dispatcher.grow_ep_recv_capacity(self._required_recv_capacity)
                for mlp in self.moe_layers
            ]
            if any(grew):
                log_single_rank(
                    logger,
                    logging.INFO,
                    f"NCCL EP: grew the receive capacity to {self._required_recv_capacity} "
                    "tokens per rank after the token drop; set moe_expert_rank_capacity_factor "
                    "accordingly to avoid the rerun cost.",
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

        for mlp in self.megakernel_moe_layers:
            mlp.megakernel_experts.invalidate_ep_bootstrap()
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
        self._restore_full_iteration_paged_stash_replay_state(training)
        self._recapture_te_graphs_if_due(training, num_microbatches)
        self._validate_te_whole_moe_graph_runtime(training, num_microbatches)
        recovering = False
        overflowed_before_recapture = False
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
            self._raise_if_te_whole_moe_graph_overflow(
                stash_overflow_ranks, overbudget_ranks, training
            )
            # if no overflow, set the expert_rank_capacity_factor to the original value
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
                    for mlp in self.megakernel_moe_layers:
                        mlp.megakernel_experts.invalidate_ep_bootstrap()
                    nccl_ep_release_context()
                for config, value in saved_moe_paged_stash_values:
                    config.moe_paged_stash = value
                if recovering:
                    self._finish_overflow_recovery()
                elif overflowed_before_recapture:
                    self._regrow_before_recapture()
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
            if self._te_whole_moe_graph_replay(training):
                # Reached only with moe_capacity_overflow_recovery: without it the check above
                # raised. The graphs go first, then the usual rerun without the static budget.
                recovering = True
                self._begin_overflow_recovery(overbudget_ranks)
            elif training and self._steps_until_recapture is not None:
                overflowed_before_recapture = True
                self._note_overflow_before_recapture(overbudget_ranks)
            self.prepare_for_rerun(is_training=training)
        return result
