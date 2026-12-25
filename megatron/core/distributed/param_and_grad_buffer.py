# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

import fnmatch
import functools
import logging
import math
from contextlib import nullcontext
from enum import Enum
from functools import partial
from typing import Dict, List, Optional, Tuple

import torch
from torch.distributed import _coalescing_manager

import megatron.core.allocator.vmm_symm_allocator as vmm_symm_allocator
import megatron.core.nccl_allocator as nccl_allocator
from megatron.core import parallel_state
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.rerun_state_machine import get_rerun_state_machine
from megatron.core.utils import log_single_rank

from .._rank_utils import warn_single_rank
from ..optimizer.param_layout import pad_bucket_end, pad_param_start
from ..quantization.param_gather_formats import (
    ParamGatherFormat,
    check_param_formats,
    infer_param_format,
)
from ..utils import is_torch_min_version
from .distributed_data_parallel_config import DistributedDataParallelConfig
from .param_gather import (
    _compact_param_gather_uses_grad_buffer,
    _copy_back_layerwise_gather,
    start_layerwise_param_gather,
)
from .reduce_scatter_with_fp32_accumulation import reduce_scatter_with_fp32_accumulation

logger = logging.getLogger(__name__)

try:
    if is_torch_min_version("1.13.0"):
        dist_all_gather_func = torch.distributed.all_gather_into_tensor
        dist_reduce_scatter_func = torch.distributed.reduce_scatter_tensor
    else:
        dist_all_gather_func = torch.distributed._all_gather_base
        dist_reduce_scatter_func = torch.distributed._reduce_scatter_base
except:
    dist_all_gather_func = torch.distributed._all_gather_base
    dist_reduce_scatter_func = torch.distributed._reduce_scatter_base


class BufferType(Enum):
    """
    Enumeration for buffer type.
    """

    PARAM = 1
    GRAD = 2


def shard_buffer(buffer: torch.Tensor, data_parallel_world_size: int):
    """
    Shard buffer into data_parallel_world_size chunks of equal size.
    """
    assert buffer.numel() % data_parallel_world_size == 0
    shard_size = buffer.numel() // data_parallel_world_size
    sharded_buffer = [
        buffer[(r * shard_size) : ((r + 1) * shard_size)] for r in range(data_parallel_world_size)
    ]
    return sharded_buffer


def _shard_range(numel: int, shard_rank: int, num_shards: int) -> Tuple[int, int]:
    """Element range [start, end) of the ``shard_rank``-th of ``num_shards`` equal shards of a
    bucket buffer with ``numel`` elements. The only place that computes a bucket shard: the
    reduce-scatter, the all-gather, the distributed optimizer and the sharded embedding-grad
    all-reduce all get their shard from here."""
    assert numel % num_shards == 0, f"Each bucket's buffer size should be divisible by {num_shards}"
    shard_size = numel // num_shards
    return (shard_rank * shard_size, (shard_rank + 1) * shard_size)


class _ParamAndGradBucket:
    """
    Bucket to keep track of a subset of the model's parameters and gradients.

    Args:
        params: List of parameters whose gradients are collated in this bucket.
        param_data: View in _ParamAndGradBuffer.param_data that this bucket is responsible for.
        grad_data: View in _ParamAndGradBuffer.grad_data that this bucket is responsible for.
        offset: Offset of this bucket's view in the larger _ParamAndGradBuffer.
        numel_unpadded: Number of unpadded elements in bucket.
        gradient_scaling_factor: This factor is utilized to scale gradients prior to their
            communication. Its application is twofold: it facilitates the averaging of gradients
            and the scaling of gradients in the context of the Mixture of Experts (MoE) model.
        bucket_id: Index of bucket in buffer.
        param_index_map: Mapping from param to (start, end, bucket_id) in the global buffer.
            Used to derive bucket-local offsets for param_to_index.
        params_with_extra_main_grads: List of parameters in this bucket that require a
            separate higher-precision main_grad tensor for local gradient accumulation.
        param_formats: How each parameter is stored in param_data.
        packed_param_index_map: Mapping from param to (start, end, bucket_id) in the global
            param_data. Equal to param_index_map unless a format packs its parameters.
        packed_offset: Offset of this bucket's view in the global param_data.
    """

    def __init__(
        self,
        params: List[torch.nn.Parameter],
        param_data: Optional[torch.Tensor],
        grad_data: torch.Tensor,
        offset: int,
        numel_unpadded: int,
        gradient_scaling_factor: float,
        bucket_id: int,
        param_index_map: Dict[torch.nn.Parameter, tuple],
        params_with_extra_main_grads: List[torch.nn.Parameter],
        param_formats: Dict[torch.nn.Parameter, ParamGatherFormat],
        packed_param_index_map: Dict[torch.nn.Parameter, tuple],
        packed_offset: int,
    ):
        self.params_list = params
        self.params = set(params)
        # Make sure there are no duplicate params.
        assert len(self.params_list) == len(self.params)
        self.param_data = param_data
        self.grad_data = grad_data
        # The distributed optimizer needs to keep track of this bucket's offset
        # within the full grad_buffer.
        self.offset = offset
        self.numel_unpadded = numel_unpadded
        self.gradient_scaling_factor = gradient_scaling_factor
        self.bucket_id = bucket_id
        # Derive bucket-local param offsets from the global param_index_map.
        self.param_to_index = {}
        for param in params:
            global_start, global_end, _ = param_index_map[param]
            self.param_to_index[param] = (global_start - offset, global_end - offset)
        self.params_with_extra_main_grads = params_with_extra_main_grads
        self.param_formats = {param: param_formats[param] for param in params}
        # Bucket-local offsets of each param's slot in param_data.
        self.packed_param_to_index = {}
        for param in params:
            global_start, global_end, _ = packed_param_index_map[param]
            self.packed_param_to_index[param] = (
                global_start - packed_offset,
                global_end - packed_offset,
            )

        # Layer-wise optimizer attributes for async param gather.
        self.layerwise_params_list = None
        self.layerwise_param_flat_sizes = None
        self.layerwise_gather_list = None
        # Buffers are split by storage dtype, so a bucket holds either quantized params (plain
        # MXFP8 / blockwise FP8), which the variable-size LayerWise gather moves as BF16, or
        # plain ones.
        self.layerwise_gather_quantized = bool(params) and self.param_formats[params[0]].quantized

    def param_data_view(self, param: torch.nn.Parameter) -> torch.Tensor:
        """The 1-D slot of ``param`` in this bucket's param_data."""
        start, end = self.packed_param_to_index[param]
        return self.param_data[start:end]

    def get_shard_range(
        self, shard_rank: int, num_shards: int, buffer_type: BufferType = BufferType.GRAD
    ) -> Tuple[int, int]:
        """Bucket-local element range [start, end) of the ``shard_rank``-th of ``num_shards``
        equal shards of this bucket's grad_data (or param_data).

        This is the shard that the distributed optimizer of that rank owns, and the local view
        that its reduce-scatter and all-gather use (see ``_shard_range``).
        """
        data = self.grad_data if buffer_type == BufferType.GRAD else self.param_data
        return _shard_range(data.numel(), shard_rank, num_shards)

    @torch.no_grad()
    def _stage_layerwise_mxfp8_params(self, local_data_view: torch.Tensor, local_rank: int) -> None:
        """Stage owner-rank LayerWise MXFP8 masters into the BF16 all-gather input.

        LayerWise layouts keep each parameter wholly inside one data-parallel shard.
        Unlike regular BF16 parameters, MXFP8 parameters retain TE-owned storage, so
        updating ``param.data`` does not update this bucket's parameter buffer.
        """
        if not self.params_list or not getattr(
            self.params_list[0], 'is_managed_by_layer_wise_optimizer', False
        ):
            return

        local_shard_start = local_rank * local_data_view.numel()
        local_shard_end = local_shard_start + local_data_view.numel()
        for param in self.params_list:
            if not self.param_formats[param].gathers_high_precision_copy:
                continue

            param_start, param_end = self.param_to_index[param]
            if param_end <= local_shard_start or local_shard_end <= param_start:
                continue
            if not (local_shard_start <= param_start and param_end <= local_shard_end):
                raise RuntimeError(
                    "LayerWise MXFP8 parameter must be entirely inside its owner's DDP shard."
                )

            main_param = getattr(param, 'main_param', None)
            if main_param is None:
                raise RuntimeError(
                    "The owner of a LayerWise MXFP8 parameter must have its FP32 main parameter."
                )

            param_slot = local_data_view[
                param_start - local_shard_start : param_end - local_shard_start
            ]
            if param_slot.numel() != main_param.numel():
                raise RuntimeError(
                    "LayerWise MXFP8 master and DDP parameter slot must have equal size: "
                    f"master={main_param.numel()}, slot={param_slot.numel()}."
                )
            param_slot.copy_(main_param.detach().reshape(-1))

    def set_layerwise_params_list(self, layerwise_params_list: List[List[torch.nn.Parameter]]):
        """Set per-rank parameter lists for layer-wise async all-gather.

        Args:
            layerwise_params_list: List of param lists, one per rank in the DP group.
                Each inner list contains the parameters owned by that rank's
                layer-wise optimizer that also belong to this bucket.
        """
        self.layerwise_params_list = layerwise_params_list
        self.layerwise_param_flat_sizes = [
            sum([p.numel() for p in param_list]) for param_list in layerwise_params_list
        ]


class _LayerwiseAllGatherHandle:
    """Handle wrapping multiple async all-gather work objects.

    NCCL guarantees in-order completion on the same communicator, so waiting
    on only the last handle is sufficient.
    """

    def __init__(self, handles):
        self.handles = handles

    def wait(self):
        """Wait on the last handle and clear all handles."""
        if self.handles:
            self.handles[-1].wait()
        self.handles = None


class _ParamAndGradBucketGroup:
    """
    Put multiple buckets into a group so that their communications can be aggregated together.
    Provides functionality to register when params in the bucket group have grads ready to be
    synced; an asynchronous communication call is automatically launched when _all_ params in
    the bucket group have grads ready.

    Args:
        buckets: A list of buckets.
        ddp_config: DistributedDataParallel config object.
        collective_group: intra_distributed_optimizer_instance_group if using distributed
            optimizer, data_parallel_group if not.
        collective_group_size: World size using the intra data-parallel group.
        num_optimizer_shards: Shards in the buffer layout; None for replicated buffers.
    """

    def __init__(
        self,
        buckets: List[_ParamAndGradBucket],
        ddp_config: DistributedDataParallelConfig,
        collective_group: torch.distributed.ProcessGroup,
        collective_group_size: int,
        *,
        num_optimizer_shards: Optional[int],
    ) -> None:
        self.buckets = buckets
        self.ddp_config = ddp_config
        self.num_optimizer_shards = num_optimizer_shards

        # LayerWise parameter sync can use this collective group without the distributed
        # optimizer: asynchronously when overlap is enabled, or synchronously when MXFP8 reuses
        # grad_data as its BF16 all-gather transport.
        if self.param_sync_via_bucket_group:
            self.intra_distributed_optimizer_instance_group = collective_group
            self.intra_distributed_optimizer_instance_size = collective_group_size
            self.intra_distributed_optimizer_instance_rank = collective_group.rank()
        if self.num_optimizer_shards is None:
            self.data_parallel_group = collective_group

        # State for bookkeeping: params is the set of parameters this bucket group is
        # responsible for, param_to_bucket maps params to the corresponding bucket.
        self.param_to_bucket = {}
        self.params = set()
        for bucket in self.buckets:
            for param in bucket.params_list:
                self.param_to_bucket[param] = bucket
                self.params.add(param)

        self.next_param_gather_bucket_group = None
        # Set in DistributedDataParallel.__init__ when reduce_scatter_with_fp32_accumulation is on:
        # points to the bucket group whose grad-reduce was dispatched immediately before mine in
        # the backward pass. start_grad_sync drains this predecessor before dispatching its own
        # collective, so the predecessor's intermediate all-to-all buffer is freed before the new
        # one is allocated.
        self.previous_grad_reduce_bucket_group = None

        if self.ddp_config.num_distributed_optimizer_instances > 1:
            self.inter_distributed_optimizer_instance_group = None
            self.communication_stream = None
            assert (
                not self.ddp_config.reduce_scatter_with_fp32_accumulation
            ), "RS w/ FP32 accumulation not supported with num_distributed_optimizer_instances > 1"

        reduction_collective = (
            "reduce-scatter" if self.num_optimizer_shards is not None else "all-reduce"
        )
        log_single_rank(
            logger,
            logging.INFO,
            f"Using {reduction_collective} for gradient reductions because "
            f"{self.num_optimizer_shards=}",
        )

        global dist_reduce_scatter_func
        if self.ddp_config.reduce_scatter_with_fp32_accumulation:
            dist_reduce_scatter_func = reduce_scatter_with_fp32_accumulation
            log_single_rank(
                logger,
                logging.INFO,
                "Using reduce_scatter_with_fp32_accumulation as reduce-scatter implementation",
            )

        # per_param_grad_ready_counts is a dict mapping parameters to number of times
        # `register_grad_ready` is called for that parameter *when
        # self.is_last_microbatch is True*. Should be 1 for most params but could be greater
        # than 1 if control flow passes through the same parameter multiple times. We lazily
        # populate this in the first batch, hence the .is_first_batch attribute.
        # When overlap_grad_reduce is True, communication (all-reduce or reduce-scatter)
        # is issued when per_param_grad_ready_counts equals golden_per_param_grad_ready_counts.
        # In other words, communication is dispatched as soon as all gradients in this bucket
        # are *ready*, as marked by the backward hook.
        # The set of keys in per_param_grad_ready_counts should be equal to `params`.
        self.golden_per_param_grad_ready_counts = {}
        self.per_param_grad_ready_counts = {}
        self.is_last_microbatch = True
        self.is_first_batch = True

        # Other metadata to keep track of collectives.
        self.param_gather_handle = None
        self.param_gather_dispatched = False
        self.grad_reduce_handle = None
        # Per-iteration flag: True once finish_grad_sync has run this step. Lets a successor
        # bucket group early-drain its predecessor without the end-of-step finalize loop
        # double-waiting. Reset by `reset()`.
        self.grad_reduce_finished = False

        # Each time a local shard is created from bucket.param_data or bucket.grad_data, it
        # introduces some CPU overheads. We use these two lists to cache the created local
        # shards to avoid unnecessary CPU operations. This does not increase GPU memory usage
        # because it only saves a slice view, which shares the same memory with bucket.param_data
        # or bucket.grad_data.
        self.cached_param_buffer_shard_list = [None] * len(self.buckets)
        self.cached_grad_buffer_shard_list = [None] * len(self.buckets)
        # Built on the first _post_param_sync, which runs on the forward pre-hook's critical
        # path with overlap_param_gather, so later calls skip the per-parameter lookups.
        self.cached_params_and_views_by_format = None
        self.cached_buckets_to_zero_after_unpack = None

    def _local_shard_view(self, idx: int, buffer_type: BufferType) -> torch.Tensor:
        """This rank's shard of bucket ``idx``'s param_data or grad_data (cached view), as given
        by ``_shard_range`` (the same range as ``_ParamAndGradBucket.get_shard_range``)."""
        if buffer_type == BufferType.GRAD:
            cache, data = self.cached_grad_buffer_shard_list, self.buckets[idx].grad_data
        else:
            cache, data = self.cached_param_buffer_shard_list, self.buckets[idx].param_data
        if cache[idx] is None:
            start, end = _shard_range(
                data.numel(),
                self.intra_distributed_optimizer_instance_rank,
                self.intra_distributed_optimizer_instance_size,
            )
            cache[idx] = data[start:end]
        return cache[idx]

    @property
    def param_sync_via_bucket_group(self) -> bool:
        """Whether this group gathers updated parameters through DDP.

        Sharded layouts always gather here. Compact LayerWise gathers through DDP when
        it borrows gradient storage and through its optimizer when it uses temporary tensors.
        Ordinary replicated DDP buffers do not require parameter synchronization.
        """
        if self.num_optimizer_shards is not None:
            return True

        return _compact_param_gather_uses_grad_buffer(self.ddp_config)

    def reset(self):
        """
        Reset metadata in bucket group in preparation for the next iteration of training.
        """
        if self.is_first_batch and len(self.per_param_grad_ready_counts) > 0:
            # Record golden per_param_grad_ready_counts.
            assert len(self.per_param_grad_ready_counts) == len(self.params)
            self.golden_per_param_grad_ready_counts = self.per_param_grad_ready_counts
            self.is_first_batch = False
        self.per_param_grad_ready_counts = {}
        self.is_last_microbatch = True
        self.grad_reduce_finished = False

    def _post_param_sync(self):
        """Run post-processing after param all-gather completes."""
        if self.num_optimizer_shards is None:
            # Compact LayerWise buffers have no param buffer: the variable-size gather landed in
            # grad_data, which is zeroed after the copy-back so that the next backward does not
            # accumulate into the gather payload.
            for bucket in self.buckets:
                if bucket.layerwise_gather_list is None:
                    continue
                _copy_back_layerwise_gather(
                    bucket.layerwise_params_list,
                    bucket.layerwise_gather_list,
                    self.intra_distributed_optimizer_instance_rank,
                    bucket.layerwise_gather_quantized,
                )
                bucket.layerwise_gather_list = None
                bucket.grad_data.zero_()
            return

        if self.cached_params_and_views_by_format is None:
            self._cache_params_and_views_by_format()

        # Unpack the parameters of each format together, across this group's buckets.
        for param_format, params, views in self.cached_params_and_views_by_format:
            param_format.unpack(params, views)

        for bucket in self.cached_buckets_to_zero_after_unpack:
            # The gathered copies are not needed after unpack. Zero this bucket's
            # param_data, which shares memory with grad_data, for gradient accumulation.
            # We cannot zero out the entire grad buffer because one grad buffer may
            # correspond to multiple param buffers. If we zero out the entire grad buffer,
            # it would clear the data of those param buffers that have not yet completed AG.
            bucket.param_data.zero_()

    def _cache_params_and_views_by_format(self):
        """Group this bucket group's parameters and param_data views by format.

        The views stay valid for the whole run: param_data is never reassigned, and offloading
        resizes its storage in place.
        """
        params_and_views_by_format = {}
        for bucket in self.buckets:
            for param in bucket.params_list:
                params, views = params_and_views_by_format.setdefault(
                    bucket.param_formats[param], ([], [])
                )
                params.append(param)
                views.append(bucket.param_data_view(param))
        self.cached_params_and_views_by_format = [
            (param_format, params, views)
            for param_format, (params, views) in params_and_views_by_format.items()
        ]
        self.cached_buckets_to_zero_after_unpack = [
            bucket
            for bucket in self.buckets
            if bucket.params_list
            and all(
                bucket.param_formats[param].gathers_high_precision_copy
                for param in bucket.params_list
            )
        ]

    def check_grads(self, check_for_nan_or_inf, check_for_large):
        """
        Make sure norm of grads in bucket are not NaN prior to data-parallel
        all-reduce / reduce-scatter.
        """
        rerun_state_machine = get_rerun_state_machine()
        for i in range(len(self.buckets)):
            grad_norm = self.buckets[i].grad_data.norm(p=2)
            # check for NaN, Inf and unexpectedly large grads
            if check_for_nan_or_inf:
                rerun_state_machine.validate_result(
                    result=grad_norm,
                    rejection_func=torch.isnan,
                    message=f"found NaN in local grad norm for bucket #{i} "
                    f"in backward pass before data-parallel communication collective",
                    tolerance=0.001,  # 0.1% tolerance to account for non-deterministic FA backward
                    fatal=True,
                )
                rerun_state_machine.validate_result(
                    result=grad_norm,
                    rejection_func=torch.isinf,
                    message=f"found Inf in local grad norm for bucket #{i} "
                    f"in backward pass before data-parallel communication collective",
                    tolerance=0.001,  # 0.1% tolerance to account for non-deterministic FA backward
                    fatal=True,
                )
            if check_for_large:
                rerun_state_machine.validate_result(
                    result=grad_norm,
                    rejection_func=partial(
                        rerun_state_machine.is_unexpectedly_large, threshold=10, context="grads"
                    ),
                    message=f"found unexpected large grads in bucket #{i} "
                    f"in backward pass before data-parallel communication collective",
                    tolerance=0.001,  # 0.1% tolerance to account for non-deterministic FA backward
                    fatal=False,
                )

    def start_param_sync(self, force_sync: bool = False):
        """
        Initiates all necessary param all-gathers for this bucket.

        When ddp_config.overlap_param_gather is set to True, dispatches an asynchronous
        communication call (unless force_sync is True). When ddp_config.overlap_param_gather
        is set to False, makes synchronous call.

        Args:
            force_sync (bool, optional): force synchronous collective regardless of
                other settings if true.
        """
        assert self.param_sync_via_bucket_group

        if force_sync:
            if self.param_gather_handle is not None:
                self.param_gather_handle.wait()
                self.param_gather_handle = None
                # A pending gather normally lands in finish_param_sync (forward pre-hook),
                # which force_sync bypasses.
                self._post_param_sync()
                return
        else:
            assert self.param_gather_handle is None

        async_op = self.ddp_config.overlap_param_gather and not force_sync

        if self.num_optimizer_shards is None:
            # Compact LayerWise buffers: every owner all-gathers its whole params.
            #
            # Each rank may own a different number of params per bucket, so
            # layerwise_param_flat_sizes can vary across ranks.  PyTorch's NCCL
            # backend handles uneven tensor sizes in torch.distributed.all_gather
            # (falling back to grouped send/recv internally when sizes differ),
            # so no manual padding is needed.
            dp_size = self.intra_distributed_optimizer_instance_size
            if dp_size == 1:
                # Single-rank group (e.g., expt_dp_size == 1): no all-gather needed.
                self.param_gather_dispatched = True
                return
            group = self.intra_distributed_optimizer_instance_group
            layerwise_work_handles = []
            for bucket in self.buckets:
                bucket.layerwise_gather_list, work = start_layerwise_param_gather(
                    bucket.layerwise_params_list,
                    bucket.layerwise_param_flat_sizes,
                    group,
                    bucket.layerwise_gather_quantized,
                    grad_buffer=bucket.grad_data,
                    async_op=async_op,
                )
                if async_op and work is not None:
                    layerwise_work_handles.append(work)

            if async_op:
                self.param_gather_handle = _LayerwiseAllGatherHandle(layerwise_work_handles)
            else:
                # Synchronous: unflatten and copy gathered params immediately.
                self._post_param_sync()
                self.param_gather_handle = None
        else:
            # Standard distributed optimizer path: use _coalescing_manager.
            # all_gather_into_tensor writes directly into a contiguous output buffer and
            # does not need a copy-back step, so coalescing works correctly.
            with _coalescing_manager(
                self.intra_distributed_optimizer_instance_group, async_ops=async_op
            ) as cm:
                for idx, bucket in enumerate(self.buckets):
                    local_data_view = self._local_shard_view(idx, BufferType.PARAM)
                    if self.ddp_config.reuse_grad_buf_for_mxfp8_param_ag:
                        bucket._stage_layerwise_mxfp8_params(
                            local_data_view, self.intra_distributed_optimizer_instance_rank
                        )
                    dist_all_gather_func(
                        bucket.param_data,
                        local_data_view,
                        group=self.intra_distributed_optimizer_instance_group,
                        async_op=async_op,
                    )
            if async_op:
                self.param_gather_handle = cm
            else:
                # When using `_coalescing_manager`, even if a synchronous op
                # (async_op=False) is used, `cm` is not None. Manually set to None for
                # consistency with prior code.
                self.param_gather_handle = None
        if force_sync and self.ddp_config.overlap_param_gather:
            self._post_param_sync()
        self.param_gather_dispatched = True

    def finish_param_sync(self, skip_next_bucket_dispatch: bool = False):
        """
        Finishes param sync communication operation for this bucket. Dispatches
        next bucket's param sync if available, unless skip_next_bucket_dispatch
        is True.

        When ddp_config.overlap_param_gather is set to True, waits for asynchronous
        communication call to complete (and dispatches one if one is not already
        outstanding). Throws assertion error if ddp_config.overlap_param_gather is set to
        False.

        Args:
            skip_next_bucket_dispatch (bool, optional): if true, dispatch next
                bucket's communication if available.
        """
        assert self.ddp_config.overlap_param_gather

        # If current bucket's param AG has not been dispatched, dispatch it now (e.g., first
        # AG bucket in first model chunk if ddp_config.align_param_gather is False).
        if not self.param_gather_dispatched:
            self.start_param_sync()

        if self.param_gather_handle is not None:
            self.param_gather_handle.wait()
            self.param_gather_handle = None
            # Dispatch next bucket's asynchronous param AG only if it has not been dispatched yet.
            if self.next_param_gather_bucket_group is not None and not skip_next_bucket_dispatch:
                if self.next_param_gather_bucket_group.param_gather_dispatched:
                    # Registration order versus forward order is a property of the model,
                    # so every rank hits this together and one report is enough.
                    warn_single_rank(
                        "The next bucket's parameter all-gather operation has already been "
                        "dispatched. This may be caused by a mismatch between the order of "
                        "parameter registration and forward pass execution, which will "
                        "hurt the communication-computation overlap performance."
                    )
                else:
                    self.next_param_gather_bucket_group.start_param_sync()

            self._post_param_sync()

    def start_grad_sync(self, force_all_reduce: Optional[bool] = False):
        """
        Initiates grad sync (all-reduce or reduce-scatter) communication operations
        for all buckets in the bucket group.

        When ddp_config.overlap_grad_reduce is set to True, dispatches an asynchronous
        communication call. When ddp_config.overlap_grad_reduce is set to False, makes
        synchronous call.
        """
        if self.is_first_batch and self.grad_reduce_handle is not None:
            # Make this start_grad_sync call a no-op if in first batch and collective has
            # already been dispatched.
            return

        # Drain the predecessor bucket group's reduce-scatter before allocating ours. Only
        # linked under reduce_scatter_with_fp32_accumulation, which holds an intermediate
        # all-to-all output tensor pinned until .wait() runs. We only drain when the
        # predecessor has actually been dispatched this iteration (grad_reduce_handle set):
        # backward param ordering does not always match bucket linkage order (e.g. NVFP4
        # bucket layouts), so the predecessor may not have fired yet when we arrive here.
        # In that case the predecessor will dispatch and drain on its own once its params
        # become ready. The end-of-step finalize loop still catches any bucket that
        # neither a successor nor itself drained.
        if (
            self.previous_grad_reduce_bucket_group is not None
            and self.previous_grad_reduce_bucket_group.grad_reduce_handle is not None
        ):
            self.previous_grad_reduce_bucket_group.finish_grad_sync(
                force_all_reduce=force_all_reduce
            )

        assert (
            self.grad_reduce_handle is None
        ), "Should not have multiple communication calls outstanding at once"

        # Local CUDA graph replay is asynchronous with respect to the outer
        # autograd hooks. Wait before reading, scaling, or reducing gradients
        # accumulated by a replay into this bucket.
        current_stream = torch.cuda.current_stream()
        waited_event_ids = set()
        for bucket in self.buckets:
            for param in bucket.params_list:
                event = getattr(param, "_cudagraph_wgrad_ready_event", None)
                if event is not None and id(event) not in waited_event_ids:
                    current_stream.wait_event(event)
                    waited_event_ids.add(id(event))

        # Copy accumulated .main_grad into communication buffer before collective if
        # .main_grad is not in .grad_data already (e.g., because we want to do local
        # gradient accumulation in a higher precision).
        for bucket in self.buckets:
            for param in bucket.params_with_extra_main_grads:
                if getattr(param, 'main_grad_copy_in_grad_buffer', None) is not None:
                    param.main_grad_copy_in_grad_buffer.copy_(param.main_grad)

        if self.ddp_config.check_for_nan_in_grad or self.ddp_config.check_for_large_grads:
            self.check_grads(
                check_for_nan_or_inf=self.ddp_config.check_for_nan_in_grad,
                check_for_large=self.ddp_config.check_for_large_grads,
            )

        # gradient_scaling_factor already takes into account whether we are computing
        # an average or sum in the data-parallel collective.
        # This mutates gradient communication state and must not be tracked by autograd.
        with torch.no_grad():
            for bucket in self.buckets:
                if bucket.gradient_scaling_factor != 1.0:
                    bucket.grad_data *= bucket.gradient_scaling_factor

        # Decide reduce_op.
        reduce_op = torch.distributed.ReduceOp.SUM
        if self.ddp_config.average_in_collective:
            reduce_op = torch.distributed.ReduceOp.AVG

        # We use the following stream synchronization for the gradient reduction
        # within and across DistOpt instances.

        # Compute Stream: -------------Gradient compute-------------------
        # Comm. Stream:   ------(wait for NCCL)-----(wait for NCCL)-------
        # NCCL Stream:          -------RS------     -------AR------

        # Use async communications only when overlap_grad_reduce is True.
        async_op = (
            self.ddp_config.overlap_grad_reduce
            and self.ddp_config.num_distributed_optimizer_instances == 1
        )
        if (
            self.ddp_config.num_distributed_optimizer_instances > 1
            and self.ddp_config.overlap_grad_reduce
        ):
            # Assign a communication stream if we have multiple DistOpt instances and we
            # need to overlap communication.
            stream_context = torch.cuda.stream(self.communication_stream)

            # The RS/AR communication stream needs to wait for the current stream
            # to complete its gradient computation before launching the next
            # gradient reduction collective.
            self.communication_stream.wait_stream(torch.cuda.current_stream())
        else:
            stream_context = nullcontext()

        if self.num_optimizer_shards is not None:
            communication_group = self.intra_distributed_optimizer_instance_group
        else:
            communication_group = self.data_parallel_group

        # Coalesce communication kernels across buckets in the bucket group.
        grad_reduce_handle = None
        with stream_context, _coalescing_manager(communication_group, async_ops=async_op) as cm:
            for idx, bucket in enumerate(self.buckets):
                if self.num_optimizer_shards is not None and not force_all_reduce:
                    local_data_view = self._local_shard_view(idx, BufferType.GRAD)
                    grad_reduce_handle = dist_reduce_scatter_func(
                        local_data_view,
                        bucket.grad_data,
                        op=reduce_op,
                        group=communication_group,
                        async_op=async_op,
                    )
                else:
                    if torch.distributed.get_rank() == 0 and force_all_reduce:
                        logger.info(
                            f"Performing reduction using all_reduce because {force_all_reduce=}"
                        )
                    torch.distributed.all_reduce(
                        bucket.grad_data, op=reduce_op, group=communication_group, async_op=async_op
                    )

        # With multiple DistOpt instances, we need to all-reduce across instances.
        if (
            self.num_optimizer_shards is not None
            and self.ddp_config.num_distributed_optimizer_instances > 1
        ):
            assert self.inter_distributed_optimizer_instance_group is not None
            # Create a new coalescing manager for the inter-instance all-reduce.
            with (
                stream_context,
                _coalescing_manager(
                    self.inter_distributed_optimizer_instance_group, async_ops=async_op
                ) as cm,
            ):
                for idx, bucket in enumerate(self.buckets):
                    local_data_view = self._local_shard_view(idx, BufferType.GRAD)

                    torch.distributed.all_reduce(
                        local_data_view,
                        op=reduce_op,
                        group=self.inter_distributed_optimizer_instance_group,
                        async_op=async_op,
                    )

        if async_op:
            # fp32-accum RS needs the distributed optimizer; else fall through (all-reduce -> cm).
            if (
                self.ddp_config.reduce_scatter_with_fp32_accumulation
                and self.num_optimizer_shards is not None
                and not force_all_reduce
            ):
                assert (
                    len(self.buckets) == 1
                ), "Only 1 bucket supported with reduce_scatter_with_fp32_accumulation=True"
                # torch.distributed._coalescing_manager does not correctly handle calling our custom
                # collective handle's .wait() method, so we take matters into our own hands here.
                assert grad_reduce_handle is not None
                self.grad_reduce_handle = grad_reduce_handle
            else:
                self.grad_reduce_handle = cm
        else:
            # When using `_coalescing_manager`, even if a synchronous op (async_op=False) is used,
            # `cm` is not None, which is different from when `_coalescing_manager` is not used in
            # which case the torch.distributed._reduce_scatter_base() will return None. In order to
            # maintain consistency with prior code, we need to manually set communication handle to
            # None.
            self.grad_reduce_handle = None

    def finish_grad_sync(self, force_all_reduce: Optional[bool] = False):
        """
        Finishes grad sync (all-reduce or reduce-scatter) communication operations
        for all buckets in the bucket group.

        When ddp_config.overlap_grad_reduce is set to True, waits for asynchronous
        communication call to complete. When ddp_config.overlap_grad_reduce is set to False,
        makes synchronous call.

        When ddp_config.overlap_grad_reduce is set to True, this method is idempotent
        within an iteration: a second call is a no-op. This lets a successor bucket
        group early-drain its predecessor at dispatch time (see
        `previous_grad_reduce_bucket_group`) while still allowing the end-of-step
        finalize loop to call this on every bucket without double-waiting. The
        non-overlap path preserves its original per-call dispatch+wait behaviour
        because it has no predecessor draining.
        """
        self.param_gather_dispatched = False
        # If overlap_grad_reduce is False, start (and finish) synchronous communication call here.
        if not self.ddp_config.overlap_grad_reduce:
            self.start_grad_sync(force_all_reduce=force_all_reduce)
            self._copy_back_extra_main_grads()
            return
        if self.grad_reduce_finished:
            return
        # If first batch, start asynchronous communication here. register_grad_ready() launches
        # asynchronous communication only once self.golden_per_param_grad_ready_counts is
        # populated at the end of this first batch.
        if self.is_first_batch:
            self.start_grad_sync(force_all_reduce=force_all_reduce)
        # When using multiple DistOpt instances, we don't need to sync here as we launch
        # communications on a separate communication stream.
        if self.ddp_config.num_distributed_optimizer_instances > 1:
            torch.cuda.current_stream().wait_stream(self.communication_stream)
            self._copy_back_extra_main_grads()
            self.grad_reduce_finished = True
            return
        assert self.grad_reduce_handle is not None, (
            f"Communication call has not been issued for this bucket "
            f"({len(self.per_param_grad_ready_counts)}/{len(self.params)} "
            "params have grad available)"
        )
        self.grad_reduce_handle.wait()
        self.grad_reduce_handle = None
        self._copy_back_extra_main_grads()
        self.grad_reduce_finished = True

    def free_overlap_buffers(self):
        """Free GPU buffers used by overlap param gather.

        Waits on any pending param all-gather handle, then releases the
        per-bucket temporary buffers so that the CUDA memory allocator can
        reclaim them.  Called before async checkpoint saves to avoid OOM in
        the persistent checkpoint worker process.
        """
        if self.param_gather_handle is not None:
            self.param_gather_handle.wait()
            self.param_gather_handle = None
            # Publish the completed gather before dropping its receive views: the next forward
            # pre-hook sees no pending handle and would skip publication, leaving stale params
            # (and, for a LayerWise gather, the payload in grad_data).
            self._post_param_sync()
        for bucket in self.buckets:
            bucket.layerwise_gather_list = None

    def _copy_back_extra_main_grads(self):
        """
        Copy reduced gradients from the communication buffer back to .main_grad for
        params that have a separate higher-precision .main_grad tensor.

        This is needed because the optimizer reads from .main_grad to get the reduced
        gradients, but for params with extra main_grads, .main_grad points to the local
        FP32 accumulation tensor rather than the communication buffer where the reduced
        gradients are stored.
        """
        for bucket in self.buckets:
            for param in bucket.params_with_extra_main_grads:
                if getattr(param, 'main_grad_copy_in_grad_buffer', None) is not None:
                    param.main_grad.copy_(param.main_grad_copy_in_grad_buffer)

    def register_grad_ready(
        self, param: torch.nn.Parameter, force_all_reduce: Optional[bool] = False
    ):
        """
        Registers grads for the passed-in param to be "ready" for grad sync.

        When the number of microbatches is greater than 1, we only want to register
        grads as ready when processing the last microbatch and ddp_config.overlap_grad_reduce
        is True.
        """
        assert (
            self.ddp_config.overlap_grad_reduce
        ), "register_grad_ready() should only be called when overlap_grad_reduce is True"
        if self.is_last_microbatch:
            assert param in self.param_to_bucket, "Param is not in the bucket group"
            if param not in self.per_param_grad_ready_counts:
                self.per_param_grad_ready_counts[param] = 0
            self.per_param_grad_ready_counts[param] += 1
            # If all params in bucket group have grads available, issue communication call.
            if not self.is_first_batch:
                if self.per_param_grad_ready_counts == self.golden_per_param_grad_ready_counts:
                    assert len(self.per_param_grad_ready_counts) == len(self.params)
                    self.start_grad_sync(force_all_reduce=force_all_reduce)


def group_params_for_buffers(
    params: List[torch.nn.Parameter], grad_reduce_in_fp32: bool
) -> Dict['BufferKey', Tuple[List[torch.nn.Parameter], List[int]]]:
    """Group parameters by buffer identity for buffer allocation.

    Each distinct buffer is identified by a BufferKey with these dimensions:
    - param_dtype: the storage dtype of the parameter in param_data, from its format
      (torch.uint8 for quantized parameters, else param.dtype).
    - grad_dtype: gradient reduction dtype (torch.float if grad_reduce_in_fp32, else param.dtype).
    - is_expert_parallel: whether the parameter uses the expert topology (param.allreduce == False),
      which requires a separate buffer for the expert data-parallel group. This is true for experts
      when expert-parallelism > 1, expert-tensor-parallelism != tensor-parallelism, or expert-GTP
      != GTP.
    - is_managed_by_layer_wise_optimizer: whether LayerWiseDistributedOptimizer owns the param.
    - is_nvfp4: whether the parameter's format packs it into fewer param_data elements (NVFP4),
      which keeps those params apart from other uint8 (e.g. MXFP8) params.

    The param_indices track each parameter's position among same-dtype params (using
    the "fake" high-precision dtype for FP8/NVFP4 params), needed for loading non-native-fp8
    checkpoints in native-fp8 mode.

    Args:
        params: List of parameters to group.
        grad_reduce_in_fp32: Whether gradients are reduced in FP32.

    Returns:
        Dict mapping BufferKey to (params_list, param_indices).
    """
    from ..optimizer.param_layout import BufferKey

    key_to_params = {}
    dtype_to_offsets = {}
    key_to_indices = {}

    for param in params:
        assert param.requires_grad

        param_format = infer_param_format(param)
        param_dtype = param_format.param_storage_dtype(param)
        grad_dtype = torch.float if grad_reduce_in_fp32 else param.dtype
        is_expert_parallel = not getattr(param, 'allreduce', True)
        is_managed_by_layer_wise_optimizer = getattr(
            param, 'is_managed_by_layer_wise_optimizer', False
        )

        key = BufferKey(
            param_dtype,
            grad_dtype,
            is_expert_parallel,
            is_managed_by_layer_wise_optimizer,
            is_nvfp4=param_format.packed,
        )
        param_list = key_to_params.get(key, [])
        param_list.append(param)
        key_to_params[key] = param_list

        # Use param.dtype (not param_dtype) so FP8/NVFP4 params share offsets with their
        # logical high-precision dtype, needed for checkpoint compatibility.
        offset_key = BufferKey(
            param.dtype, grad_dtype, is_expert_parallel, is_managed_by_layer_wise_optimizer
        )
        offset = dtype_to_offsets.get(offset_key, 0)
        dtype_to_offsets[offset_key] = offset + 1
        indices = key_to_indices.get(key, [])
        indices.append(offset)
        key_to_indices[key] = indices

    result = {}
    for key, param_list in key_to_params.items():
        result[key] = (param_list, key_to_indices[key])
    return result


def _compute_default_per_buffer_param_layout(
    params: List[torch.nn.Parameter], bucket_size: Optional[int]
) -> 'PerBufferParamLayout':
    """Compute parameter layout for the non-distributed-optimizer case.

    Each parameter starts on a 64-element boundary, as in the distributed optimizer's
    layout, so every `param.main_grad` view is 16-byte aligned: kernels that write
    gradients into it, such as Transformer Engine's grouped GEMM, require that. Buckets
    are not padded. Parameters are iterated in reverse order (backprop order) and grouped
    into buckets of approximately `bucket_size` elements.

    Args:
        params: List of parameters to lay out.
        bucket_size: Approximate number of elements per bucket, or None for a single bucket.

    Returns:
        PerBufferParamLayout with the computed mapping.
    """
    from ..optimizer.param_layout import PerBufferParamLayout

    param_index_map = {}
    bucket_indices = []
    per_bucket_numel_unpadded = []

    param_start_index = 0
    bucket_start_index = 0
    bucket_params = set()
    bucket_id = 0

    for param in params[::-1]:
        param_start_index = pad_param_start(param_start_index)
        this_numel = param.data.nelement()
        param_end_index = param_start_index + this_numel
        param_index_map[param] = (param_start_index, param_end_index, bucket_id)
        bucket_params.add(param)

        if bucket_size is not None and (param_end_index - bucket_start_index) >= bucket_size:
            per_bucket_numel_unpadded.append(param_end_index - bucket_start_index)
            bucket_indices.append((bucket_start_index, param_end_index))
            bucket_start_index = param_end_index
            bucket_params = set()
            bucket_id += 1
        param_start_index = param_end_index

    if len(bucket_params) > 0:
        per_bucket_numel_unpadded.append(param_end_index - bucket_start_index)
        bucket_indices.append((bucket_start_index, param_end_index))

    return PerBufferParamLayout(
        param_index_map=param_index_map,
        bucket_indices=bucket_indices,
        per_bucket_numel_unpadded=per_bucket_numel_unpadded,
    )


class _ParamAndGradBuffer:
    """
    Groups parameters and gradients into a contiguous buffer, and then breaks the buffer into
    buckets with roughly `bucket_size` parameters each.

    Args:
        ddp_config: DistributedDataParallel config object.
        param_dtype: Type of param tensor.
        grad_dtype: Type of grad tensor.
        params: List of parameters whose parameters and gradients are collated in the underlying
            tensor.
        data_parallel_group: Data-parallel process group.
        bucket_size: The rough size of each bucket in terms of number of parameters.
        param_to_name: Mapping from `torch.nn.Parameter` to name (for logging purposes).
        gradient_scaling_factor: This factor is utilized to scale gradients prior to their
            communication. Its application is twofold: it facilitates the averaging of gradients
            and the scaling of gradients in the context of the Mixture of Experts (MoE) model.
        param_indices: The index of each param among the params with same dtype, if a param is fp8,
            use its "fake" high precision dtype to determine which params have same dtype with it.
            These indices are needed when loading a non-native-fp8 checkpoint in native-fp8 mode.
    """

    def __init__(
        self,
        ddp_config: DistributedDataParallelConfig,
        param_dtype: torch.dtype,
        grad_dtype: torch.dtype,
        params_with_names: List[Tuple[torch.nn.Parameter, str]],
        data_parallel_group: torch.distributed.ProcessGroup,
        bucket_size: int,
        param_to_name: Dict[torch.nn.Parameter, str],
        gradient_scaling_factor: float,
        param_indices: List[int],
        nccl_ub: bool,
        pg_collection: Optional[ProcessGroupCollection] = None,
        param_layout: Optional['PerBufferParamLayout'] = None,
    ):

        if pg_collection is None:
            self.dp_cp_group = parallel_state.get_data_parallel_group(with_context_parallel=True)
            self.tp_group = parallel_state.get_tensor_model_parallel_group()
        else:
            assert hasattr(pg_collection, 'tp') and hasattr(pg_collection, 'dp_cp')
            self.dp_cp_group = pg_collection.dp_cp
            self.tp_group = pg_collection.tp

        # Pick the single rank per module that logs this buffer's layout. Every GTP-remat
        # peer holds a replica of the buffer, so requiring tp and dp_cp rank 0 alone still
        # leaves one emitter per weight shard. Both GTP axes are absent when GTP-remat is
        # inactive, and a MIMO vision encoder owns neither.
        log_dedup_groups = [
            self.tp_group,
            self.dp_cp_group,
            getattr(pg_collection, 'gtp_remat', None),
            getattr(pg_collection, 'expt_gtp_remat', None),
        ]
        self.is_buffer_log_rank = all(
            group.rank() == 0 for group in log_dedup_groups if group is not None
        )

        self.ddp_config = ddp_config
        self.params = [param for (param, _) in params_with_names]
        self.param_indices = param_indices

        # Check that params are unique.
        unique_params = set()
        for param, _ in params_with_names:
            assert param not in unique_params
            unique_params.add(param)
        del unique_params

        # Store attributes that will be needed later.
        self.param_dtype = param_dtype
        self.grad_dtype = grad_dtype
        self.data_parallel_group = data_parallel_group
        self.data_parallel_world_size = self.data_parallel_group.size()
        self.gradient_scaling_factor = gradient_scaling_factor
        self.nccl_ub = nccl_ub

        # Data structures to store underlying buckets and relevant indexing data.
        self.buckets = []
        self.param_to_bucket = {}  # Param -> bucket mapping.
        # Param -> {process-group ranks: (lo, hi) or None}; caches get_grad_shard_range_union.
        self.grad_shard_range_unions = {}

        # Use the provided layout if given, otherwise compute the default (no-padding) layout.
        if param_layout is None:
            param_layout = _compute_default_per_buffer_param_layout(self.params, bucket_size)
        self.param_index_map = param_layout.param_index_map
        self.bucket_indices = param_layout.bucket_indices
        self.num_optimizer_shards = param_layout.num_optimizer_shards
        per_bucket_numel_unpadded = param_layout.per_bucket_numel_unpadded

        # How each parameter is stored in param_data.
        self.param_formats = {param: infer_param_format(param, ddp_config) for param in self.params}
        check_param_formats(
            params_with_names, [self.param_formats[param] for param in self.params], ddp_config
        )

        # A format may store a parameter in fewer param_data elements than its gradient takes in
        # grad_data. NVFP4, for example, packs two FP4 values into a single uint8 byte for
        # storage/communication, but gradients are computed and reduced in BF16 at full element
        # count:
        #
        #   Logical view:  [v0, v1, v2, v3, ...]   numel = N
        #
        #   Param buffer  (uint8):      [byte0, byte1, ...]      numel = N // 2
        #                                 ^^^^^ packs v0+v1
        #
        #   Grad buffer:  [g0, g1, g2, g3, ...]   numel = N
        #
        # Such buffers keep two index maps:
        #   - param_index_map:        offsets using full numel (from pre-computed layout).
        #   - packed_param_index_map: offsets into param_data, derived from param_index_map by
        #                             iterating through the already-computed layout with each
        #                             format's param_data size.
        # Without packed params, the packed_* names point at the primary layout.
        self.has_packed_params = any(
            param_format.packed for param_format in self.param_formats.values()
        )
        if self.has_packed_params:
            self._compute_packed_layout(params_with_names)
        else:
            self.packed_param_index_map = self.param_index_map
            self.packed_bucket_indices = self.bucket_indices

        # Next, create underlying storage for buffer (with numel elements that includes
        # padding as necessary).
        self.numel = self.bucket_indices[-1][1]
        self.numel_unpadded = sum(per_bucket_numel_unpadded)
        self.packed_numel = self.packed_bucket_indices[-1][1]
        if not self.has_packed_params:
            self.packed_numel_unpadded = self.numel_unpadded
        # packed_numel_unpadded is otherwise set by _compute_packed_layout.

        assert self.numel_unpadded <= self.numel
        assert self.packed_numel_unpadded <= self.packed_numel
        if self.num_optimizer_shards is not None:
            assert self.numel % self.data_parallel_world_size == 0
            assert self.packed_numel % self.data_parallel_world_size == 0
        else:
            assert self.numel == self.numel_unpadded

        self.param_data = None
        self.grad_data = None
        self.extra_main_grads = []
        self.nccl_mem_pool: Optional["torch.cuda.MemPool"] = None
        self.param_nccl_mem_pool: Optional["torch.cuda.MemPool"] = None
        self.nccl_grad_pool_is_separate: bool = self.nccl_ub and self.ddp_config.grad_buffer_offload
        shares_grad_memory = any(
            param_format.shares_grad_memory for param_format in self.param_formats.values()
        )
        uses_shared_param_grad_buffer = self.num_optimizer_shards is not None and shares_grad_memory
        if self.has_packed_params and any(
            param_format.gathers_high_precision_copy for param_format in self.param_formats.values()
        ):
            raise ValueError(
                "A buffer cannot hold both MXFP8 and NVFP4 params with "
                "reuse_grad_buf_for_mxfp8_param_ag."
            )
        if self.ddp_config.grad_buffer_offload and uses_shared_param_grad_buffer:
            raise ValueError(
                "Gradient-buffer offload is incompatible with MXFP8 parameters because "
                "parameter and gradient data share storage."
            )

        if self.nccl_ub:
            # If nccl_ub is True, use nccl_allocator to allocate memory for param_data/grad_data.
            nccl_allocator.init()
            self.nccl_mem_pool = nccl_allocator.create_nccl_mem_pool(
                symmetric=not self.ddp_config.disable_symmetric_registration
            )
            mem_alloc_context = functools.partial(
                nccl_allocator.nccl_mem,
                self.nccl_mem_pool,
                group=self.data_parallel_group,
                symmetric=not self.ddp_config.disable_symmetric_registration,
            )
            # Since nccl communicator group is created lazily, we need to perform a warmup call to
            # initialize NCCL comm buffers for this dp_group before doing buffer registration.
            torch.distributed.barrier()
            tmp_warmup_tensor = torch.zeros([1], device="cuda")
            torch.distributed.all_reduce(tmp_warmup_tensor, group=self.data_parallel_group)
            torch.distributed.barrier()
        elif self.num_optimizer_shards is not None and any(
            getattr(p, "needs_nccl_mem", False) for p in self.params
        ):
            # Params opted into symmetric-pool backing of param_data; they register the pool on
            # their own groups (register_ub_pool below), so this branch only allocates.
            self.param_nccl_mem_pool = vmm_symm_allocator.create_symm_mem_pool()
            mem_alloc_context = functools.partial(torch.cuda.use_mem_pool, self.param_nccl_mem_pool)
        else:
            # If nccl_ub is False, the allocation context is nullcontext.
            mem_alloc_context = nullcontext

        if uses_shared_param_grad_buffer:
            # MXFP8 parameter all-gather and gradient reduce-scatter share this storage.
            # Offload-capable layouts reject this case above.
            with mem_alloc_context():
                self.shared_buffer = torch.zeros(
                    self.numel,
                    dtype=self.grad_dtype,
                    device=torch.cuda.current_device(),
                    requires_grad=False,
                )
                # For FP32 weight grads, only half of the buffer is used to store params in bf16.
                if self.grad_dtype == torch.float32:
                    self.param_data = self.shared_buffer[: math.ceil(self.numel / 2)].view(
                        torch.bfloat16
                    )
                else:
                    self.param_data = self.shared_buffer
                self.grad_data = self.shared_buffer
        else:

            def allocate_param_buffer() -> None:
                self.param_data = torch.zeros(
                    self.packed_numel,
                    dtype=self.param_dtype,
                    device=torch.cuda.current_device(),
                    requires_grad=False,
                )

            def allocate_grad_buffer() -> None:
                self.grad_data = torch.zeros(
                    self.numel,
                    dtype=self.grad_dtype,
                    device=torch.cuda.current_device(),
                    requires_grad=False,
                )

            # Offload-capable NCCL UBR keeps parameter storage in a persistent pool and
            # gradient storage in a replaceable pool. Other layouts retain their existing
            # single allocation/registration context.
            if self.nccl_grad_pool_is_separate:
                # nccl_mem suppresses registration RuntimeError. That fallback is unsafe for
                # a replaceable pool: the first offload would try to deregister a pool that was
                # never registered. Register this new lifecycle explicitly and fail construction
                # before creating the persistent parameter pool if registration does not succeed.
                with torch.cuda.use_mem_pool(self.nccl_mem_pool):
                    allocate_grad_buffer()
                self._register_nccl_mem_pool(self.nccl_mem_pool)
                if self.num_optimizer_shards is not None:
                    try:
                        # Create the persistent parameter pool only after the replaceable gradient
                        # pool has registered successfully, so either failure can be rolled back.
                        self.param_nccl_mem_pool = nccl_allocator.create_nccl_mem_pool(
                            symmetric=not self.ddp_config.disable_symmetric_registration
                        )
                        with torch.cuda.use_mem_pool(self.param_nccl_mem_pool):
                            allocate_param_buffer()
                        self._register_nccl_mem_pool(self.param_nccl_mem_pool)
                    except RuntimeError:
                        # The gradient pool was registered first. Roll it back before its storage
                        # can be released while PyTorch still associates the pool with this group.
                        self._deregister_nccl_mem_pool_after_error(self.nccl_mem_pool)
                        raise
            else:
                with mem_alloc_context():
                    if self.num_optimizer_shards is not None:
                        allocate_param_buffer()
                    if self.nccl_ub:
                        allocate_grad_buffer()
                # Without nccl_ub the pool (if any) backs only param_data; grads stay plain.
                if not self.nccl_ub:
                    allocate_grad_buffer()

        self.grad_data_size = 0
        self.param_data_size = 0
        self.param_data_cpu = None

        # Finally, map param.data and param.main_grad fields to buffers.
        def _create_bucket(bucket_id, bucket_params, bucket_params_with_extra_main_grads):
            """
            Look up precomputed bucket indices and create a new bucket.

            Args:
                bucket_id: ID of the bucket to create.
                bucket_params: List of parameters in this bucket.
                bucket_params_with_extra_main_grads: List of parameters with
                    extra FP32 main_grads.

            Returns:
                A new _ParamAndGradBucket instance.
            """
            bucket_start_index, bucket_end_index = self.bucket_indices[bucket_id]
            packed_start_index, packed_end_index = self.packed_bucket_indices[bucket_id]
            return self._new_bucket(
                bucket_params=bucket_params,
                start_index=bucket_start_index,
                end_index=bucket_end_index,
                numel_unpadded=per_bucket_numel_unpadded[bucket_id],
                bucket_id=bucket_id,
                packed_start_index=packed_start_index,
                packed_end_index=packed_end_index,
                bucket_params_with_extra_main_grads=bucket_params_with_extra_main_grads,
            )

        bucket_params = []
        bucket_params_with_extra_main_grads = []
        cur_bucket_id = 0
        for param, param_name in params_with_names[::-1]:
            # Get parameter indices computed in previous loop.
            param_start_index, param_end_index, bucket_id = self.param_index_map[param]
            param_format = self.param_formats[param]
            # Back the parameter with its slot in param_data. Skip parameters whose param_data
            # holds a high-precision copy: the all-gather writes that copy into grad_data, and
            # _post_param_sync quantizes it into the parameter's own storage.
            if self.param_data is not None and not param_format.gathers_high_precision_copy:
                packed_start_index, _, _ = self.packed_param_index_map[param]
                param_format.attach(
                    param,
                    self._get(
                        param_format.param_storage_shape(param),
                        packed_start_index,
                        buffer_type=BufferType.PARAM,
                    ),
                )
                # Hook to register the symmetric pool backing this param's data.
                if getattr(param, "needs_nccl_mem", False):
                    param.register_ub_pool(self.param_nccl_mem_pool or self.nccl_mem_pool)

            # Grad buffer always uses full-numel offsets from param_index_map.
            param.main_grad = self._get(
                param.data.shape, param_start_index, buffer_type=BufferType.GRAD
            )
            # Create FP32 copy of .main_grads if necessary.
            promote_main_grads_to_higher_precision = False
            for param_name_pattern in ddp_config.param_name_patterns_for_fp32_local_accumulation:
                if fnmatch.fnmatch(param_name, param_name_pattern) or param_name_pattern == 'all':
                    if self.is_buffer_log_rank:
                        logger.info(
                            f"Matched {param_name} with '{param_name_pattern}'; promoting "
                            f"main_grad.type from {param.main_grad.dtype} to torch.float32!"
                        )
                    promote_main_grads_to_higher_precision = True
                    break
            if promote_main_grads_to_higher_precision:
                param.main_grad_copy_in_grad_buffer = (
                    param.main_grad
                )  # Slice into .grad_data buffer.
                param.main_grad = torch.empty_like(param.main_grad, dtype=torch.float32)
                self.extra_main_grads.append(param.main_grad)

            if bucket_id != cur_bucket_id:
                self.buckets.append(
                    _create_bucket(
                        cur_bucket_id, bucket_params, bucket_params_with_extra_main_grads
                    )
                )
                bucket_params = []
                bucket_params_with_extra_main_grads = []
                assert cur_bucket_id + 1 == len(self.buckets)
                assert bucket_id == cur_bucket_id + 1
                cur_bucket_id = bucket_id

            bucket_params.append(param)
            if promote_main_grads_to_higher_precision:
                bucket_params_with_extra_main_grads.append(param)

        # Add remaining params to a new bucket.
        if len(bucket_params) > 0:
            self.buckets.append(
                _create_bucket(cur_bucket_id, bucket_params, bucket_params_with_extra_main_grads)
            )
        # Log buckets for all PP stages.
        if logger.isEnabledFor(logging.INFO) and self.is_buffer_log_rank:
            log_strs = []
            log_strs.append(
                f"Number of buckets for gradient all-reduce / reduce-scatter: {len(self.buckets)}"
            )
            for index, bucket in enumerate(self.buckets):
                numel = 0
                for param in bucket.params_list:
                    numel += param.data.nelement()
                log_strs.append(
                    f"Params for bucket {index + 1} ({numel} elements, "
                    f"{bucket.grad_data.nelement()} padded size, "
                    f"{len(bucket.params_with_extra_main_grads)} param(s) with extra main_grads):"
                )
                for param in bucket.params_list:
                    log_strs.append(f"\t{param_to_name[param]} ({param.main_grad.dtype=})")
            logger.info("\n".join(log_strs))

    def _compute_packed_layout(self, params_with_names):
        """Derive the param_data index map and bucket indices from the primary layout.

        The primary layout (self.param_index_map, self.bucket_indices) uses full numel
        for all params. A packed format stores its parameter in fewer elements, e.g., NVFP4
        packs two FP4 values into one byte, so param_data needs a separate index map where
        each param occupies the numel of its slot in param_data.

        The same padding rules used by the primary layout are applied here:
        - 64-element alignment at the start of each param.
        - Bucket-end padding for DP-divisibility (when using distributed optimizer).

        Sets:
            self.packed_param_index_map: param -> (start, end, bucket_id)
            self.packed_bucket_indices: list of (start, end) per bucket
            self.packed_numel_unpadded: total unpadded elements across all buckets
        """

        def _pad_start_of_param(param_start_index: int) -> int:
            if self.num_optimizer_shards is not None:
                return pad_param_start(param_start_index)
            return param_start_index

        def _pad_end_of_bucket(bucket_end_index: int) -> int:
            if self.num_optimizer_shards is not None:
                return pad_bucket_end(
                    bucket_end_index,
                    self.data_parallel_world_size,
                    self.ddp_config.pad_buckets_for_high_nccl_busbw,
                )
            return bucket_end_index

        self.packed_param_index_map = {}
        self.packed_bucket_indices = []
        packed_per_bucket_numel_unpadded = []

        packed_param_start = 0
        packed_bucket_start = 0
        cur_bucket_id = 0

        for param, _ in params_with_names[::-1]:
            _, _, bucket_id = self.param_index_map[param]

            packed_param_start = _pad_start_of_param(packed_param_start)

            # Finalize previous bucket if we've moved to a new one.
            if bucket_id != cur_bucket_id:
                # Record unpadded numel, then pad the bucket end.
                packed_per_bucket_numel_unpadded.append(packed_param_start - packed_bucket_start)
                packed_bucket_end = _pad_end_of_bucket(packed_param_start)
                self.packed_bucket_indices.append((packed_bucket_start, packed_bucket_end))
                packed_bucket_start = packed_bucket_end
                packed_param_start = packed_bucket_start
                cur_bucket_id = bucket_id

            # E.g., NVFP4 tensors use half the numel in param_data.
            packed_numel = self.param_formats[param].param_storage_numel(param)

            packed_param_end = packed_param_start + packed_numel
            self.packed_param_index_map[param] = (packed_param_start, packed_param_end, bucket_id)
            packed_param_start = packed_param_end

        # Finalize last bucket.
        if packed_param_start > packed_bucket_start:
            packed_per_bucket_numel_unpadded.append(packed_param_start - packed_bucket_start)
            packed_bucket_end = _pad_end_of_bucket(packed_param_start)
            self.packed_bucket_indices.append((packed_bucket_start, packed_bucket_end))

        assert len(self.packed_bucket_indices) == len(self.bucket_indices), (
            f"Packed bucket count ({len(self.packed_bucket_indices)}) != "
            f"primary bucket count ({len(self.bucket_indices)})"
        )
        self.packed_numel_unpadded = sum(packed_per_bucket_numel_unpadded)

    def scale_gradients(self, scaling_factor: torch.Tensor) -> None:
        """Scale the gradient data by `scaling_factor`."""
        buffer_scale = scaling_factor
        if buffer_scale.is_cuda and buffer_scale.ndim == 0:
            # A scalar tensor does not promote the buffer's dtype. Keep the factor's
            # precision during multiplication; only the stored gradient is rounded.
            buffer_scale = buffer_scale.reshape(1)
        self.grad_data *= buffer_scale
        for grad in self.extra_main_grads:
            grad *= scaling_factor

    def get_grad_shard_range(self, param: torch.nn.Parameter) -> Optional[Tuple[int, int]]:
        """Element range of ``param``'s flattened grad inside this rank's distributed-optimizer
        shard of its bucket ((0, 0) if no element is), or None if the buffer is not
        reduce-scattered into optimizer shards (``num_optimizer_shards`` is None) or does not
        hold ``param``."""
        if self.num_optimizer_shards is None or param not in self.param_to_bucket:
            return None
        bucket = self.param_to_bucket[param]
        start, end = bucket.param_to_index[param]
        shard_start, shard_end = bucket.get_shard_range(
            self.data_parallel_group.rank(), self.data_parallel_world_size
        )
        lo = max(start, shard_start)
        hi = min(end, shard_end)
        if hi <= lo:
            return (0, 0)
        return (lo - start, hi - start)

    def get_grad_shard_range_union(
        self, param: torch.nn.Parameter, grad: torch.Tensor, group: torch.distributed.ProcessGroup
    ) -> Optional[Tuple[int, int]]:
        """Union of the ranks' ``get_grad_shard_range(param)`` over ``group``.

        ``group`` holds ranks with a copy of ``param`` in their own buffers, e.g. the embedding
        group (same DP rank, different PP stages), and all of them call this together. Returns the
        smallest element range of the flattened ``grad`` covering every rank's distributed-optimizer
        shard ((0, 0) if no rank's shard overlaps ``param``), or None if any rank cannot tell (then
        the whole grad has to be used).

        The ranges depend only on the buffer layout. They are exchanged once with an all-gather
        over ``group`` and cached; a first call inside a CUDA graph capture returns None and does
        not cache.
        """
        group_ranks = tuple(torch.distributed.get_process_group_ranks(group))
        cached = self.grad_shard_range_unions.setdefault(param, {})
        if group_ranks in cached:
            return cached[group_ranks]
        if torch.cuda.is_current_stream_capturing():
            return None

        local = self.get_grad_shard_range(param) if grad.is_contiguous() else None
        if local is not None and local[1] > local[0]:
            assert grad.numel() >= local[1]
        local_tensor = torch.tensor(
            [local[0], local[1], 1] if local is not None else [0, 0, 0],
            dtype=torch.int64,
            device=grad.device,
        )
        gathered = [torch.empty_like(local_tensor) for _ in range(group.size())]
        torch.distributed.all_gather(gathered, local_tensor, group=group)
        ranges = [tuple(t.tolist()) for t in gathered]

        result = None
        if all(valid == 1 for _, _, valid in ranges):
            nonempty = [(lo, hi) for lo, hi, _ in ranges if hi > lo]
            if nonempty:
                result = (min(lo for lo, _ in nonempty), max(hi for _, hi in nonempty))
            else:
                result = (0, 0)
        cached[group_ranks] = result
        return result

    def _get(self, shape: torch.Size, start_index: int, buffer_type: BufferType) -> torch.Tensor:
        """
        Return a tensor with the input `shape` as a view into the 1-D data starting at
        `start_index`.
        """
        end_index = start_index + shape.numel()
        if buffer_type == BufferType.PARAM:
            assert end_index <= self.packed_numel, "Requested tensor is out of param buffer range"
            assert self.param_data is not None
            buffer_tensor = self.param_data[start_index:end_index]
        elif buffer_type == BufferType.GRAD:
            assert end_index <= self.numel, "Requested tensor is out of grad buffer range"
            buffer_tensor = self.grad_data[start_index:end_index]
        else:
            raise Exception("Illegal buffer type provided to GradBuffer._get() function")
        buffer_tensor = buffer_tensor.view(shape)
        return buffer_tensor

    def _new_bucket(
        self,
        bucket_params: List[torch.nn.Parameter],
        start_index: int,
        end_index: int,
        numel_unpadded: int,
        bucket_id: int,
        bucket_params_with_extra_main_grads: List[torch.Tensor],
        packed_start_index: int,
        packed_end_index: int,
    ) -> _ParamAndGradBucket:
        """
        Helper function that creates a new bucket. Also updates param->bucket mapping.

        packed_start_index and packed_end_index are provided separately because
        a buffer with packed params uses packed numel in param_data while the grad buffer
        uses full numel.
        """

        # Assert that indices are correctly padded (if needed), and that bucket
        # position is same as originally computed.

        if self.num_optimizer_shards is not None:
            assert start_index % self.data_parallel_world_size == 0
            assert end_index % self.data_parallel_world_size == 0
        assert (start_index, end_index) == self.bucket_indices[bucket_id]
        assert (packed_start_index, packed_end_index) == self.packed_bucket_indices[bucket_id]

        # Get appropriate view into global _ParamAndGradBuffer.
        # With packed params, param_data uses packed offsets; otherwise same as start/end.
        bucketed_param_data = None
        if self.param_data is not None:
            bucketed_param_data = self._get(
                torch.Size([packed_end_index - packed_start_index]),
                packed_start_index,
                buffer_type=BufferType.PARAM,
            )
        # Grad buffer always uses full-numel offsets.
        bucketed_grad_data = self._get(
            torch.Size([end_index - start_index]), start_index, buffer_type=BufferType.GRAD
        )
        bucket = _ParamAndGradBucket(
            params=bucket_params,
            param_data=bucketed_param_data,
            grad_data=bucketed_grad_data,
            offset=start_index,
            numel_unpadded=numel_unpadded,
            gradient_scaling_factor=self.gradient_scaling_factor,
            bucket_id=bucket_id,
            param_index_map=self.param_index_map,
            params_with_extra_main_grads=bucket_params_with_extra_main_grads,
            param_formats=self.param_formats,
            packed_param_index_map=self.packed_param_index_map,
            packed_offset=packed_start_index,
        )
        for bucket_param in bucket_params:
            assert bucket_param not in self.param_to_bucket
            self.param_to_bucket[bucket_param] = bucket

        return bucket

    def reset(self):
        """
        Zero out the underlying grad_buffer.
        """
        self.grad_data.zero_()
        for grad in self.extra_main_grads:
            grad.zero_()

    def get_nccl_mem_pools(self) -> set["torch.cuda.MemPool"]:
        """Return this buffer's distinct live NCCL memory pools."""
        return {pool for pool in (self.param_nccl_mem_pool, self.nccl_mem_pool) if pool is not None}

    def _deregister_nccl_mem_pool_after_error(self, pool: "torch.cuda.MemPool") -> None:
        """Best-effort rollback without replacing the error that triggered cleanup."""
        try:
            nccl_allocator.deregister_mem_pool(pool, self.data_parallel_group)
        except RuntimeError:
            pass

    def _register_nccl_mem_pool(self, pool: "torch.cuda.MemPool") -> None:
        """Register a pool and roll back partial ProcessGroupNCCL bookkeeping on failure."""
        try:
            nccl_allocator.register_mem_pool(
                pool,
                self.data_parallel_group,
                symmetric=not self.ddp_config.disable_symmetric_registration,
            )
        except RuntimeError as error:
            # ProcessGroupNCCL records the pool before registering its existing segments. If a
            # segment fails, removing that record must precede releasing the pool allocation.
            self._deregister_nccl_mem_pool_after_error(pool)
            error.add_note("Failed to register NCCL memory pool.")
            raise

    def deregister_nccl_mem_pools(self) -> None:
        """Deregister every live NCCL memory pool owned by this buffer."""
        if not self.nccl_ub:
            # Only nccl_ub buffers register their pools on the DP group; pools handed to
            # params via register_ub_pool are deregistered by whoever registered them.
            return
        for pool in self.get_nccl_mem_pools():
            nccl_allocator.deregister_mem_pool(pool, self.data_parallel_group)

    def deregister_grad_pool_for_offload(self) -> None:
        """Deregister replaceable gradient storage before releasing it."""
        if self.nccl_mem_pool is None:
            return
        if not self.nccl_grad_pool_is_separate:
            raise RuntimeError(
                "Gradient-buffer offload requires a separate NCCL gradient pool; construct "
                "DistributedDataParallel with grad_buffer_offload=True."
            )
        nccl_allocator.deregister_mem_pool(self.nccl_mem_pool, self.data_parallel_group)

    def release_offloaded_grad_pool(self) -> None:
        """Drop the pool owner after its gradient storage has been released."""
        if not self.nccl_grad_pool_is_separate:
            return
        assert self.grad_data.storage().size() == 0
        self.nccl_mem_pool = None

    def reload_grad_buffer_into_nccl_pool(self) -> None:
        """Recreate, populate, and register offloaded gradient storage."""
        assert self.nccl_grad_pool_is_separate
        assert self.nccl_mem_pool is None
        pool = nccl_allocator.create_nccl_mem_pool(
            symmetric=not self.ddp_config.disable_symmetric_registration
        )
        try:
            # nccl_mem suppresses registration RuntimeError, which could leave live replacement
            # storage unregistered. Allocate in the pool first, then register explicitly.
            with torch.cuda.use_mem_pool(pool):
                self.reload_from_cpu(move_params=False, move_grads=True)
            self._register_nccl_mem_pool(pool)
        except RuntimeError as error:
            # Leave the buffer offloaded so a caller can retry or shut down cleanly.
            try:
                self.offload_to_cpu(move_params=False, move_grads=True)
            except RuntimeError:
                pass
            error.add_note("Failed to reload gradient buffer into NCCL memory pool.")
            raise
        self.nccl_mem_pool = pool

    def offload_to_cpu(self, move_params: bool = True, move_grads: bool = True) -> None:
        """
        Offload the buffers to CPU.
        """
        if move_grads and self.grad_data is not None and self.grad_data.storage().size() > 0:
            self.grad_data_size = self.grad_data.storage().size()
            self.grad_data.storage().resize_(0)
        if move_params and self.param_data is not None and self.param_data.storage().size() > 0:
            self.param_data_size = self.param_data.storage().size()
            if self.param_data_cpu is not None:
                self.param_data_cpu.copy_(self.param_data, non_blocking=True)
            else:
                self.param_data_cpu = self.param_data.cpu().pin_memory()
            self.param_data.storage().resize_(0)

    def reload_from_cpu(self, move_params: bool = True, move_grads: bool = True):
        """
        Reload the buffers from CPU.
        """
        if (
            move_params
            and self.param_data is not None
            and self.param_data_cpu is not None
            and self.param_data.storage().size() == 0
        ):
            self.param_data.storage().resize_(self.param_data_size)
            self.param_data.copy_(self.param_data_cpu, non_blocking=True)
        if move_grads and self.grad_data is not None and self.grad_data_size > 0:
            self.grad_data.storage().resize_(self.grad_data_size)
            self.grad_data.zero_()
            self.grad_data_size = 0


def _fp8_buckets_in_layer_order(fp8_buffers):
    """Return (bucket, buffer) pairs of the fp8 (uint8) buffers in one bucket sequence.

    With several fp8 buffers (NVFP4 experts and MXFP8 non-expert linears on the same
    data-parallel group), the buckets are merged in the model's parameter order, like the buckets
    of a single buffer: each buffer's buckets run from its last params to its first, so sorting
    by the highest param index of each bucket, descending, interleaves the buffers layer by
    layer and keeps the forward param all-gather prefetch on the next layer that needs it. The
    param indices of both buffers count params of the same (high-precision) dtype, so they are
    comparable.
    """
    fp8_buckets = [(bucket, buffer) for buffer in fp8_buffers for bucket in buffer.buckets]
    if len(fp8_buffers) < 2 or len({buffer.params[0].dtype for buffer in fp8_buffers}) != 1:
        return fp8_buckets
    param_index = {}
    for buffer in fp8_buffers:
        if len(buffer.param_indices) != len(buffer.params):
            return fp8_buckets
        param_index.update(zip(buffer.params, buffer.param_indices))
    return sorted(
        fp8_buckets,
        key=lambda item: max(param_index[param] for param in item[0].params),
        reverse=True,
    )


def partition_buckets(
    buffers: List[_ParamAndGradBuffer],
    force_single_bucket_group: bool = False,
    reduce_scatter_with_fp32_accumulation: bool = False,
) -> List[_ParamAndGradBucketGroup]:
    """
    Automatically regroup the buckets of input buffers and return a list of bucket groups.

    In some scenarios, we need to put buckets from different buffers into a group so that their
    communication can be aggregated.

    For example, when there are both fp8 weights and bf16 biases in the model and virtual
    pipeline parallelism is enabled, each model chunk will have an fp8 bucket and a bf16 bucket,
    which doubles the number of communication kernels, and because of the use of
    CUDA_DEVICE_MAX_CONNECTIONS=1, having multiple back-to-back communications will prevent the
    overlap of communication kernels with computation kernels.

    A bucket group runs one set of collectives with one DDP config, so the buffers are first
    partitioned by optimizer ownership (LayerWise-managed or not), layout and DDP config. Buckets of
    different partitions never share a group. Partitions with an fp8 buffer come first, as the
    fp8 buckets lead the grouping below; the others keep their buffer order.

    The grouping strategy within each partition is:
    1. If force_single_bucket_group is True, put all buckets of the partition into a single
       bucket group.
    2. If force_single_bucket_group is False, when there is no fp8 buffer in the partition,
       let each bucket group have only one bucket.
    3. If force_single_bucket_group is False, when using fp8 params, merge all non-fp8 buckets
       into the last fp8 bucket group.
       - Since the non-fp8 parameters (typically the biases of various layers) are relatively
         small, they are likely to be grouped into a single non-fp8 bucket.
       - The fp8 buckets start from the end of the model, i.e., the first bucket corresponds to
         the end of the model, while the last bucket corresponds to the beginning.
       - If we combine the non-fp8 bucket with the first fp8 bucket, we cannot initiate the
         reduce-scatter to synchronize gradients after the backward pass at the end of the model
         has completed. This is because we need to wait for the non-fp8 params from the beginning
         layers to obtain their gradients.
       - Combining the non-fp8 bucket with the last fp8 bucket can help avoid this issue.
       - reduce_scatter_with_fp32_accumulation needs one bucket per group, so with it the
         non-fp8 buckets keep groups of their own.

    Args:
        buffers (list): list of input buffers.
        force_single_bucket_group (bool, optional): force all buckets of a partition into a
            single bucket group.
        reduce_scatter_with_fp32_accumulation (bool, optional): keep buckets separate when the
            FP32-accumulating reduce-scatter implementation requires singleton groups.
    """
    partitions: List[List[_ParamAndGradBuffer]] = []
    for buffer in buffers:
        assert buffer.params
        is_layer_wise = getattr(buffer.params[0], 'is_managed_by_layer_wise_optimizer', False)
        assert all(
            getattr(param, 'is_managed_by_layer_wise_optimizer', False) == is_layer_wise
            for param in buffer.params
        )
        partition = next(
            (
                partition
                for partition in partitions
                if getattr(partition[0].params[0], 'is_managed_by_layer_wise_optimizer', False)
                == is_layer_wise
                and partition[0].ddp_config == buffer.ddp_config
                and partition[0].num_optimizer_shards == buffer.num_optimizer_shards
            ),
            None,
        )
        if partition is None:
            partitions.append([buffer])
        else:
            partition.append(buffer)
    partitions.sort(
        key=lambda partition: not any(buffer.param_dtype == torch.uint8 for buffer in partition)
    )
    return [
        bucket_group
        for partition in partitions
        for bucket_group in _group_buckets(
            partition, force_single_bucket_group, reduce_scatter_with_fp32_accumulation
        )
    ]


def _group_buckets(
    buffers: List[_ParamAndGradBuffer],
    force_single_bucket_group: bool,
    reduce_scatter_with_fp32_accumulation: bool,
) -> List[_ParamAndGradBucketGroup]:
    """Group buckets whose buffers share optimizer ownership, layout and DDP config."""
    ddp_config = buffers[0].ddp_config
    data_parallel_group = buffers[0].data_parallel_group
    data_parallel_world_size = buffers[0].data_parallel_world_size
    for buffer in buffers:
        assert data_parallel_group == buffer.data_parallel_group
        assert data_parallel_world_size == buffer.data_parallel_world_size
        assert buffers[0].num_optimizer_shards == buffer.num_optimizer_shards

    def new_group(buckets):
        return _ParamAndGradBucketGroup(
            buckets,
            ddp_config,
            data_parallel_group,
            data_parallel_world_size,
            num_optimizer_shards=buffers[0].num_optimizer_shards,
        )

    # Case 1: Put all buckets into a single bucket group if force_single_bucket_group is True.
    if force_single_bucket_group:
        return [new_group([bucket for buffer in buffers for bucket in buffer.buckets])]

    # Cases 2 and 3 below branch on whether an fp8 (uint8) buffer is present. An FP4 model with
    # MXFP8 non-expert params has two uint8 buffers (NVFP4 and MXFP8) when the experts share the
    # dense data-parallel group; their buckets are treated as one sequence of fp8 buckets.
    fp8_buffers = [buffer for buffer in buffers if buffer.param_dtype == torch.uint8]

    # Case 2: When there is no fp8 buffer, let each bucket group have only one bucket.
    if not fp8_buffers:
        return [new_group([bucket]) for buffer in buffers for bucket in buffer.buckets]

    # Case 3: When using fp8 params, merge all non-fp8 buckets into the last fp8 bucket group.
    fp8_buckets = [bucket for bucket, _ in _fp8_buckets_in_layer_order(fp8_buffers)]
    non_fp8_buckets = [
        bucket
        for buffer in buffers
        if buffer.param_dtype != torch.uint8
        for bucket in buffer.buckets
    ]
    bucket_groups = [new_group([bucket]) for bucket in fp8_buckets[:-1]]
    if reduce_scatter_with_fp32_accumulation:
        # reduce_scatter_with_fp32_accumulation requires exactly one bucket per group (see the
        # assert in _ParamAndGradBucketGroup.reduce_scatter), so the non-fp8 buckets get their
        # own groups after the last fp8 bucket.
        bucket_groups.append(new_group([fp8_buckets[-1]]))
        bucket_groups.extend(new_group([bucket]) for bucket in non_fp8_buckets)
    else:
        bucket_groups.append(new_group([fp8_buckets[-1]] + non_fp8_buckets))
    return bucket_groups
