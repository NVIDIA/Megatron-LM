# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import dataclasses
import fnmatch
import functools
import logging
import math
from contextlib import nullcontext
from enum import Enum
from functools import partial
from typing import Dict, List, Optional, Tuple

import torch
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors
from torch.distributed import _coalescing_manager

import megatron.core.allocator.vmm_symm_allocator as vmm_symm_allocator
import megatron.core.nccl_allocator as nccl_allocator
from megatron.core import parallel_state
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.rerun_state_machine import get_rerun_state_machine
from megatron.core.utils import log_on_each_pipeline_stage, log_single_rank

from .._rank_utils import warn_single_rank
from ..fp4_utils import (
    get_nvfp4_rowwise_packed_shape,
    is_grouped_nvfp4tensor,
    is_nvfp4tensor,
    modify_grouped_nvfp4_rowwise_storage,
    modify_nvfp4_rowwise_storage,
)
from ..fp8_utils import (
    _stage_param_to_bf16,
    copy_back_gathered_bf16_into_fp8_param,
    copy_tensors_to_quantized_params,
    is_float8tensor,
    is_grouped_mxfp8tensor,
    is_grouped_tensor,
    is_grouped_tensor_with_quantized_storage,
    is_layerwise_fp8_param,
    is_mxfp8tensor,
    modify_grouped_tensor_rowwise_storage,
    modify_underlying_storage,
    post_all_gather_processing,
)
from ..optimizer.param_layout import (
    BufferKey,
    PerBufferParamLayout,
    pad_bucket_end,
    pad_param_start,
)
from ..utils import is_torch_min_version
from .distributed_data_parallel_config import DistributedDataParallelConfig
from .reduce_scatter_with_fp32_accumulation import reduce_scatter_with_fp32_accumulation

logger = logging.getLogger(__name__)

try:
    from torch_memory_saver import torch_memory_saver

    HAVE_TORCH_MEMORY_SAVER = True
except ImportError:
    HAVE_TORCH_MEMORY_SAVER = False
_LOGGED_MISSING_TMS_FLAGS: set[str] = set()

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


def _param_uses_quantized_storage(param: torch.nn.Parameter) -> bool:
    """Return whether the parameter owns TE quantized storage instead of plain tensor storage."""
    # In TE2, is_float8tensor() checks QuantizedTensor, so it includes plain MXFP8Tensor.
    # Grouped quantized params are GroupedTensor wrappers, so check their backing storage.
    return (
        is_float8tensor(param)
        or is_nvfp4tensor(param)
        or is_grouped_tensor_with_quantized_storage(param)
    )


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

        # Layer-wise optimizer attributes for bucket-based parameter gather.
        self.layerwise_params_list = None
        self.layerwise_param_flat_sizes = None
        self.layerwise_gather_list = None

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
            if not (is_mxfp8tensor(param) or is_grouped_mxfp8tensor(param)):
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
        """Set per-rank parameter lists for layer-wise bucket all-gather.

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


@torch.no_grad()
def _layerwise_copy_back_gathered_params(bucket, local_rank: int, fp8_staged: bool = False) -> None:
    """Copy each rank's gathered params from the bucket gather slots into model params (non-DistOpt
    LayerWise overlap path). ``fp8_staged`` MUST match ``start_param_sync``'s staging decision.

    * bf16 (``fp8_staged=False``): unflatten against the params, ``copy_`` into non-owned
      ``model_p.data`` (owned already hold the staged value).
    * fp8 (``fp8_staged=True``): the all-gather rode bf16; requantize ALL ranks (owned included)
      via ``copy_back_gathered_bf16_into_fp8_param`` so every owner holds ``Q(bf16(master))``.

    no_grad: in-place copy_ on a leaf param trips autograd's in-place guard.
    """
    for idx, params in enumerate(bucket.layerwise_params_list):
        if len(params) == 0:
            continue
        if fp8_staged:
            templates = [torch.empty(p.shape, device="meta", dtype=torch.bfloat16) for p in params]
            updated_params = _unflatten_dense_tensors(bucket.layerwise_gather_list[idx], templates)
            for updated_p, model_p in zip(updated_params, params):
                copy_back_gathered_bf16_into_fp8_param(model_p, updated_p)
            continue
        # bf16 transport: owned params already hold the staged bf16 value in their data, so only
        # non-owned ranks need the copy.
        if idx == local_rank:
            continue
        updated_params = _unflatten_dense_tensors(bucket.layerwise_gather_list[idx], params)
        for updated_p, model_p in zip(updated_params, params):
            model_p.data.copy_(updated_p)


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
    """

    def __init__(
        self,
        buckets: List[_ParamAndGradBucket],
        ddp_config: DistributedDataParallelConfig,
        collective_group: torch.distributed.ProcessGroup,
        collective_group_size: int,
    ):
        self.buckets = buckets
        self.ddp_config = ddp_config

        # LayerWise parameter sync can use this collective group without the distributed
        # optimizer: asynchronously when overlap is enabled, or synchronously when MXFP8 reuses
        # grad_data as its BF16 all-gather transport.
        if self.ddp_config.param_sync_via_bucket_group:
            self.intra_distributed_optimizer_instance_group = collective_group
            self.intra_distributed_optimizer_instance_size = collective_group_size
            self.intra_distributed_optimizer_instance_rank = collective_group.rank()
        if not self.ddp_config.use_distributed_optimizer:
            self.data_parallel_group = collective_group

        # State for bookkeeping: params is the set of parameters this bucket group is
        # responsible for, param_to_bucket maps params to the corresponding bucket.
        self.param_to_bucket = {}
        self.params = set()
        for bucket in self.buckets:
            for param in bucket.params_list:
                self.param_to_bucket[param] = bucket
                self.params.add(param)

        # PP copies of a recurrent block can have different optimizer shard layouts.
        # Keep its full DP-reduced gradient for the subsequent cross-pipeline SUM.
        self.has_pipeline_shared_mtp = any(
            getattr(p, "pipeline_shared_mtp", False) for p in self.params
        )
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
            "reduce-scatter" if self.ddp_config.use_distributed_optimizer else "all-reduce"
        )
        log_single_rank(
            logger,
            logging.INFO,
            f"Using {reduction_collective} for gradient reductions because "
            f"{self.ddp_config.use_distributed_optimizer=}",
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
        # Set by LayerWiseDistributedOptimizer.start_param_sync_for_bucket_group_subset after the
        # forced pre-forward gather that precedes the fp32 master offload: DDP.start_param_sync
        # then leaves this bucket alone (the aligned VPP schedule revisits it) until the next
        # dispatch-state reset or dispatch, because a re-gather would stage CPU-resident masters.
        self.param_gather_pinned_before_master_offload = False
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
        # Track grad mode used to create cached param views. Rebuild if mode changes to avoid
        # mixing no_grad-created views with in-place updates in grad-enabled mode.
        self._cached_param_buffer_shards_grad_enabled = None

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

    def _finalize_layerwise_param_sync(self):
        """Copy gathered LayerWise (non-DistOpt) params back and release the reused grad buffer.

        Every path that completes a LayerWise param all-gather must run this before
        ``_post_param_sync``: the gathered (possibly bf16-staged fp8) whole params sit in
        ``bucket.layerwise_gather_list`` (views into ``grad_data``) until they are unflattened
        into ``param.data``, and ``grad_data`` must be re-zeroed afterwards so the next
        backward's accumulation into ``main_grad`` does not start from the gather payload.
        """
        if self.ddp_config.use_distributed_optimizer:
            return
        for bucket in self.buckets:
            if bucket.layerwise_gather_list is None:
                continue
            # Unflatten and copy gathered params for each rank (FP8-aware: see helper).
            _layerwise_copy_back_gathered_params(
                bucket,
                self.intra_distributed_optimizer_instance_rank,
                fp8_staged=getattr(bucket, 'layerwise_fp8_staged', False),
            )
            bucket.layerwise_gather_list = None
            # Zero out grad_data since it was reused as the all-gather
            # receive buffer. Without this, accumulation into main_grad
            # (a view into grad_data) would start from the result of the
            # latest parameter all-gather instead of zero.
            bucket.grad_data.zero_()

    def _post_param_sync(self):
        """Run post-processing after param all-gather completes."""
        # Inference packing may redirect plain parameters into serving buffers.
        # Copy only after all-gather: each optimizer rank updates just a shard.
        for bucket in self.buckets:
            if bucket.param_data is None:
                continue
            for param in bucket.params:
                if _param_uses_quantized_storage(param) or is_grouped_tensor(param):
                    continue
                start, end = bucket.param_to_index[param]
                gathered_param = bucket.param_data[start:end].view_as(param)
                if param.data_ptr() != gathered_param.data_ptr():
                    param.data.copy_(gathered_param)

        if self.ddp_config.reuse_grad_buf_for_mxfp8_param_ag:
            for bucket in self.buckets:
                # Non-DistOpt LayerWise bucket has no param buffer (param_data is None); its weights
                # were already requantized in finish_param_sync's non-DistOpt branch. The
                # param-buffer copy/zero below only applies to buckets that own a param buffer.
                if bucket.param_data is None:
                    continue
                has_non_quantized_weight = False
                quantized_params = []
                param_slices = []
                flat_param_data = bucket.param_data.view(-1)
                for param in bucket.params:
                    # Non-quantized weights are already mapped to param.data. Skip
                    # mixed buckets because zeroing bucket.param_data would also
                    # clear those model weights.
                    if not _param_uses_quantized_storage(param):
                        has_non_quantized_weight = True
                        break
                    param_start, param_end = bucket.param_to_index[param]
                    quantized_params.append(param)
                    param_slices.append(flat_param_data[param_start:param_end])
                # Cast the bucket in one call: these casts are small, so the per-param cost of
                # issuing them is worth avoiding.
                copy_tensors_to_quantized_params(quantized_params, param_slices)
                if has_non_quantized_weight:
                    continue
                # All-gathered params are not needed after being copied to param.data.
                # Zero out the param buffer (shared with grad buffer) for gradient accumulation.
                # We cannot zero out the entire grad buffer because one grad buffer may
                # correspond to multiple param buffers. If we zero out the entire grad buffer,
                # it would clear the data of those param buffers that have not yet completed AG.
                bucket.param_data.zero_()
            return

        quantized_params = []
        for bucket in self.buckets:
            for param in bucket.params:
                if _param_uses_quantized_storage(param):
                    quantized_params.append(param)
        if len(quantized_params) > 0:
            post_all_gather_processing(quantized_params)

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

    def start_param_sync(self, force_sync: bool = False, *, host_masters_ready: bool = False):
        """
        Initiates all necessary param all-gathers for this bucket.

        When ddp_config.overlap_param_gather is set to True, dispatches an asynchronous
        communication call (unless force_sync is True). When ddp_config.overlap_param_gather
        is set to False, makes synchronous call.

        Args:
            force_sync (bool, optional): force synchronous collective regardless of
                other settings if true.
        """
        assert self.ddp_config.param_sync_via_bucket_group

        if force_sync:
            if self.param_gather_handle is not None:
                self.param_gather_handle.wait()
                self.param_gather_handle = None
                # A pending LayerWise gather normally lands in finish_param_sync (forward
                # pre-hook), which force_sync bypasses -- finalize it here or every rank
                # keeps stale ``param.data`` and the gather payload pollutes ``grad_data``.
                self._finalize_layerwise_param_sync()
                self._post_param_sync()
                return
        else:
            assert self.param_gather_handle is None

        async_op = self.ddp_config.overlap_param_gather and not force_sync

        if not self.ddp_config.use_distributed_optimizer:
            # Legacy layer-wise optimizer path: use all_gather for variable-size
            # param gather.  Once all layerwise call sites set
            # ddp_config.use_distributed_optimizer=True, this branch can be removed.
            #
            # Each rank may own a different number of params per bucket, so
            # layerwise_param_flat_sizes can vary across ranks.  PyTorch's NCCL
            # backend handles uneven tensor sizes in torch.distributed.all_gather
            # (falling back to grouped send/recv internally when sizes differ),
            # so no manual padding is needed.
            dp_size = self.intra_distributed_optimizer_instance_size
            if dp_size == 1:
                # Single-rank group (e.g., expt_dp_size == 1): no all-gather needed.
                if force_sync and self.ddp_config.overlap_param_gather:
                    self._post_param_sync()
                self.param_gather_pinned_before_master_offload = False
                self.param_gather_dispatched = True
                return
            local_rank = self.intra_distributed_optimizer_instance_rank
            group = self.intra_distributed_optimizer_instance_group
            layerwise_work_handles = []
            # Decouple fp8 param-gather: model params are Float8/MXFP8 but the all-gather rides bf16
            # — stage owned to bf16, gather, requantize on copy-back. Plain bf16 collapses to the
            # original path.
            decouple = not getattr(self.ddp_config, 'use_layer_wise_param_layout', True)
            for bucket in self.buckets:
                # A decoupled LayerWise (Muon) bucket can MIX fp8 and bf16 params:
                # merge_layerwise_fp8_grads keys fp8 Muon grads by their bf16 logical dtype so they
                # share ONE buffer (hence bucket) with their bf16 siblings (e.g. an MoE router /
                # DSA indexer / mHC weight that is not fp8-quantized). The bf16-staged path handles
                # both dtypes, so a bucket holding ANY fp8 param must take it -- scanning only
                # params_list[0] mis-routes a bf16-first mixed bucket into the raw
                # _flatten_dense_tensors() path, which crashes on the MXFP8 .view(-1).
                bucket_is_fp8 = bool(
                    decouple
                    and bucket.params_list
                    and any(is_layerwise_fp8_param(p) for p in bucket.params_list)
                )
                # TODO(perf, blockwise-only): blockwise could gather the owner's fp8 rowwise data
                # (~2x less comm) + its small scale_inv and rebuild columnwise via transpose
                # (Adam/DistOpt-style), instead of bf16. mxfp8 must stay on bf16: its row/col block
                # scales cannot be derived from one another.
                #
                # Persist the staging decision so the copy-back (sync here, overlap in
                # finish_param_sync) uses the same signal, keeping transport and copy-back in sync.
                bucket.layerwise_fp8_staged = bucket_is_fp8
                # Transport dtype: bf16 for decouple fp8 param-gather; else the param's own dtype.
                param_dtype = torch.bfloat16 if bucket_is_fp8 else bucket.params_list[0].dtype

                if max(bucket.layerwise_param_flat_sizes) == 0:
                    bucket.layerwise_gather_list = None
                    continue

                local_size = bucket.layerwise_param_flat_sizes[local_rank]
                total_gather_size = sum(bucket.layerwise_param_flat_sizes)
                if (
                    getattr(self.ddp_config, "gtp_shard_replicated_optimizer", False)
                    and len(bucket.layerwise_param_flat_sizes) != dp_size
                ):
                    raise RuntimeError("LayerWise owner count does not match the gather group")

                # Reuse grad_data as the all_gather receive buffer; it is idle
                # during forward and grad_dtype.element_size >= param_dtype.
                reuse_buf = bucket.grad_data.view(param_dtype)
                assert reuse_buf.numel() >= total_gather_size

                # Partition reuse_buf into contiguous per-rank receive slices.
                gather_list = []
                offset = 0
                for i in range(dp_size):
                    size = bucket.layerwise_param_flat_sizes[i]
                    gather_list.append(reuse_buf[offset : offset + size])
                    offset += size
                local_slot_view = gather_list[local_rank]

                # Flatten local params and copy into the local rank's slot.
                # Detach from autograd since start_param_sync may be called
                # during the forward pass where autograd is active.
                if local_size > 0:
                    if bucket_is_fp8:
                        # Stage fp32 master->bf16 (high-precision source), not lossy
                        # dequant(fp8), directly into the receive arena. Copying one
                        # parameter at a time avoids retaining both every staged tensor
                        # and a second flattened local-owner tensor at peak memory.
                        local_offset = 0
                        for param in bucket.layerwise_params_list[local_rank]:
                            param_end = local_offset + param.numel()
                            destination = local_slot_view[local_offset:param_end]
                            main_param = getattr(param, "main_param", None)
                            if host_masters_ready and main_param is not None and main_param.is_cpu:
                                if not main_param.is_pinned() or async_op:
                                    raise RuntimeError(
                                        "Host master gathering requires "
                                        "synchronous pinned CPU input."
                                    )
                                # The update window waited for D2H. Keep the identical GPU
                                # FP32-to-BF16 cast, staging at most one owner tensor.
                                device_master = main_param.detach().to(
                                    destination.device, non_blocking=True
                                )
                                destination.copy_(device_master.view(-1))
                                del device_master
                            elif main_param is not None and main_param.device == destination.device:
                                # Let copy_ cast fp32 directly into the bf16 arena instead
                                # of allocating an equally large intermediate tensor.
                                destination.copy_(main_param.detach().view(-1))
                            else:
                                # A master off the arena's device was rebound to CPU by chunked
                                # optimizer-state offload: _stage_param_to_bf16 rejects it. It
                                # also stages params that have no master.
                                destination.copy_(_stage_param_to_bf16(param).view(-1))
                            local_offset = param_end
                        assert local_offset == local_size
                    else:
                        # MXFP8 params can't be flattened (view(-1) unsupported); gather the
                        # fp32 master (param.main_param -> bf16), which the receive-side copy_
                        # re-quantizes. Non-mxfp8 params flatten as-is.
                        src_params = []
                        for p in bucket.layerwise_params_list[local_rank]:
                            if is_mxfp8tensor(p):
                                main_param = getattr(p, "main_param", None)
                                assert main_param is not None, (
                                    "LayerWise mxfp8 param sync needs param.main_param (fp32 "
                                    "master) to stage the all-gather source; got None."
                                )
                                src_params.append(main_param.to(param_dtype))
                            else:
                                src_params.append(p)
                        flat_local_params = _flatten_dense_tensors(src_params).detach()
                        local_slot_view.copy_(flat_local_params)
                bucket.layerwise_gather_list = gather_list

                if len(set(bucket.layerwise_param_flat_sizes)) == 1:
                    # ProcessGroupNCCL's list-based equal-size fast path first
                    # flattens the output list into a new tensor. Use the tensor API
                    # so NCCL writes directly into the existing contiguous grad arena.
                    # This is the same supported in-place layout as the standard
                    # distributed-optimizer path: the input is its rank-local slice
                    # of the output tensor.
                    work = dist_all_gather_func(
                        reuse_buf[:total_gather_size],
                        local_slot_view,
                        group=group,
                        async_op=async_op,
                    )
                else:
                    # The list API preserves uneven owner sizes. ProcessGroupNCCL
                    # implements this case as grouped point-to-point operations into
                    # the supplied views rather than allocating an equal-size flat
                    # output tensor.
                    work = torch.distributed.all_gather(
                        gather_list, local_slot_view, group=group, async_op=async_op
                    )
                if async_op and work is not None:
                    layerwise_work_handles.append(work)

            if async_op:
                self.param_gather_handle = _LayerwiseAllGatherHandle(layerwise_work_handles)
            else:
                # Synchronous: unflatten and copy gathered params immediately.
                self._finalize_layerwise_param_sync()
                self.param_gather_handle = None

        else:
            # Standard distributed optimizer path: use _coalescing_manager.
            # all_gather_into_tensor writes directly into a contiguous output buffer and
            # does not need a copy-back step, so coalescing works correctly.
            with _coalescing_manager(
                self.intra_distributed_optimizer_instance_group, async_ops=async_op
            ) as cm:
                for idx, bucket in enumerate(self.buckets):
                    if self.cached_param_buffer_shard_list[idx] is None:
                        self.cached_param_buffer_shard_list[idx] = shard_buffer(
                            bucket.param_data, self.intra_distributed_optimizer_instance_size
                        )
                    local_data_view = self.cached_param_buffer_shard_list[idx][
                        self.intra_distributed_optimizer_instance_rank
                    ]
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
        self.param_gather_pinned_before_master_offload = False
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
                next_group = self.next_param_gather_bucket_group
                if next_group.param_gather_dispatched:
                    # A completed synchronous dispatch (force_sync, e.g. the LayerWise
                    # pre-forward sync under chunked optimizer-state offload) leaves nothing to
                    # overlap; only an in-flight async gather indicates an ordering mismatch.
                    # Registration order versus forward order is a property of the model,
                    # so every rank hits this together and one report is enough.
                    if next_group.param_gather_handle is not None:
                        warn_single_rank(
                            "The next bucket's parameter all-gather operation has already been "
                            "dispatched. This may be caused by a mismatch between the order of "
                            "parameter registration and forward pass execution, which will "
                            "hurt the communication-computation overlap performance."
                        )
                else:
                    next_group.start_param_sync()

            self._finalize_layerwise_param_sync()
            self._post_param_sync()

    def start_grad_sync(self, force_all_reduce: Optional[bool] = False):
        """
        Initiates grad sync (all-reduce or reduce-scatter) communication operations
        for all buckets in the bucket group.

        When ddp_config.overlap_grad_reduce is set to True, dispatches an asynchronous
        communication call. When ddp_config.overlap_grad_reduce is set to False, makes
        synchronous call.
        """
        force_all_reduce = force_all_reduce or self.has_pipeline_shared_mtp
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

        if self.ddp_config.use_distributed_optimizer:
            communication_group = self.intra_distributed_optimizer_instance_group
        else:
            communication_group = self.data_parallel_group

        # Coalesce communication kernels across buckets in the bucket group.
        grad_reduce_handle = None
        with stream_context, _coalescing_manager(communication_group, async_ops=async_op) as cm:
            for idx, bucket in enumerate(self.buckets):
                if self.ddp_config.use_distributed_optimizer and not force_all_reduce:
                    if self.cached_grad_buffer_shard_list[idx] is None:
                        self.cached_grad_buffer_shard_list[idx] = shard_buffer(
                            bucket.grad_data, self.intra_distributed_optimizer_instance_size
                        )
                    local_data_view = self.cached_grad_buffer_shard_list[idx][
                        self.intra_distributed_optimizer_instance_rank
                    ]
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
            self.ddp_config.use_distributed_optimizer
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
                    if self.cached_grad_buffer_shard_list[idx] is None:
                        self.cached_grad_buffer_shard_list[idx] = shard_buffer(
                            bucket.grad_data, self.intra_distributed_optimizer_instance_size
                        )
                    local_data_view = self.cached_grad_buffer_shard_list[idx][
                        self.intra_distributed_optimizer_instance_rank
                    ]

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
                and self.ddp_config.use_distributed_optimizer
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
        self.param_gather_pinned_before_master_offload = False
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
            # Finalize a pending LayerWise gather before dropping its receive views:
            # discarding layerwise_gather_list here would leave stale ``param.data``
            # (checkpointed weights) and gather payload in ``grad_data``.
            self._finalize_layerwise_param_sync()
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
                # More grad-ready calls than in the first batch (e.g. a weight used more often
                # than then, ready once per use): the sync below either never starts, or
                # started at the golden count and this use's gradient missed it. Fail here
                # instead of at finish_grad_sync, or not at all.
                if self.per_param_grad_ready_counts[
                    param
                ] > self.golden_per_param_grad_ready_counts.get(param, 0):
                    raise RuntimeError(
                        f"A parameter of shape {tuple(param.shape)} became grad-ready "
                        f"{self.per_param_grad_ready_counts[param]} times in this batch's last "
                        f"microbatch, more than the "
                        f"{self.golden_per_param_grad_ready_counts.get(param, 0)} times of the "
                        "first batch (overlap_grad_reduce needs the same count every batch)"
                    )
                if self.per_param_grad_ready_counts == self.golden_per_param_grad_ready_counts:
                    assert len(self.per_param_grad_ready_counts) == len(self.params)
                    self.start_grad_sync(force_all_reduce=force_all_reduce)


def group_params_for_buffers(
    params: List[torch.nn.Parameter],
    grad_reduce_in_fp32: bool,
    merge_layerwise_fp8_grads: bool = False,
    gtp_shard_replicated_optimizer: bool = False,
) -> Dict['BufferKey', Tuple[List[torch.nn.Parameter], List[int]]]:
    """Group parameters by buffer identity for buffer allocation.

    Each distinct buffer is identified by a BufferKey with these dimensions:
    - param_dtype: storage dtype (torch.uint8 for FP8/NVFP4 parameters, else param.dtype).
    - grad_dtype: gradient reduction dtype (torch.float if grad_reduce_in_fp32, else param.dtype).
    - is_expert_parallel: whether the parameter uses the expert topology (param.allreduce == False),
      which requires a separate buffer for the expert data-parallel group. This is true for experts
      when expert-parallelism > 1, expert-tensor-parallelism != tensor-parallelism, or expert-GTP
      != GTP.

    The param_indices track each parameter's position among same-dtype params (using
    the "fake" high-precision dtype for FP8/NVFP4 params), needed for loading non-native-fp8
    checkpoints in native-fp8 mode.

    Args:
        params: List of parameters to group.
        grad_reduce_in_fp32: Whether gradients are reduced in FP32.
        merge_layerwise_fp8_grads: Decouple layout only — merge LayerWise (Muon) fp8 grads with
            their bf16 siblings into one fp32 all_reduce buffer (see below).
        gtp_shard_replicated_optimizer: Place replicated dense parameters in their own
            buffer for reduction and optimizer ownership over DP x CP x GTP.

    Returns:
        Dict mapping BufferKey to (params_list, param_indices).
    """
    from ..optimizer.param_layout import BufferKey

    key_to_params = {}
    dtype_to_offsets = {}
    key_to_indices = {}

    for param in params:
        assert param.requires_grad

        param_dtype = param.dtype
        if _param_uses_quantized_storage(param):
            param_dtype = torch.uint8
        grad_dtype = torch.float if grad_reduce_in_fp32 else param.dtype
        is_expert_parallel = not getattr(param, 'allreduce', True)
        is_managed_by_layer_wise_optimizer = getattr(
            param, 'is_managed_by_layer_wise_optimizer', False
        )

        # Decouple layout only: key fp8 Muon grads by their bf16 logical dtype so fp8 + bf16 grads
        # share ONE fp32 all_reduce buffer; a split uint8/bf16 reduction diverges ~1 ULP from OFF.
        if (
            merge_layerwise_fp8_grads
            and is_layerwise_fp8_param(param)
            and is_managed_by_layer_wise_optimizer
        ):
            param_dtype = param.dtype

        full_replica = (
            gtp_shard_replicated_optimizer
            and not is_expert_parallel
            and not getattr(param, 'is_gtp_weight_remat', False)
        )
        key = BufferKey(
            param_dtype,
            grad_dtype,
            is_expert_parallel,
            is_managed_by_layer_wise_optimizer,
            gtp_replicated_optimizer_sharded=full_replica,
        )
        param_list = key_to_params.get(key, [])
        param_list.append(param)
        key_to_params[key] = param_list

        # Use param.dtype (not param_dtype) so FP8/NVFP4 params share offsets with their
        # logical high-precision dtype, needed for checkpoint compatibility.
        offset_key = BufferKey(
            param.dtype,
            grad_dtype,
            is_expert_parallel,
            is_managed_by_layer_wise_optimizer,
            gtp_replicated_optimizer_sharded=full_replica,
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

    No padding is applied. Parameters are iterated in reverse order (backprop order)
    and grouped into buckets of approximately `bucket_size` elements.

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

        self._is_layer_wise_buffer = bool(
            self.params and getattr(self.params[0], "is_managed_by_layer_wise_optimizer", False)
        )
        # Bake the per-buffer DistOpt decision into this buffer's ddp_config (single source of
        # truth; bucket groups inherit it): a LayerWise (Muon) buffer on the compact decoupled
        # layout disables DistributedOptimizer, while sibling buffers keep the model-level setting.
        if self._is_layer_wise_buffer and not getattr(
            self.ddp_config, "use_layer_wise_param_layout", True
        ):
            self.ddp_config = dataclasses.replace(self.ddp_config, use_distributed_optimizer=False)

        disable_grad_buffers_cpu_backup = self.ddp_config.disable_grad_buffers_cpu_backup
        disable_param_buffers_cpu_backup = (
            self.ddp_config.disable_param_buffers_cpu_backup
            and self.ddp_config.use_distributed_optimizer
        )

        # Data structures to store underlying buckets and relevant indexing data.
        self.buckets = []
        self.param_to_bucket = {}  # Param -> bucket mapping.

        # Use the provided layout if given, otherwise compute the default (no-padding) layout.
        if param_layout is None:
            param_layout = _compute_default_per_buffer_param_layout(self.params, bucket_size)
        self.param_index_map = param_layout.param_index_map
        self.bucket_indices = param_layout.bucket_indices
        self.num_optimizer_shards = param_layout.num_optimizer_shards
        per_bucket_numel_unpadded = param_layout.per_bucket_numel_unpadded

        # Check if this buffer contains NVFP4 params.
        #
        # NVFP4 uses a dual-buffer layout: the param buffer stores packed bytes (half the
        # logical numel) while the grad buffer uses the full numel. This is because NVFP4
        # packs two FP4 values into a single uint8 byte for storage/communication, but
        # gradients are computed and reduced in BF16 at full element count.
        #
        #   Logical view:  [v0, v1, v2, v3, ...]   numel = N
        #
        #   Param buffer  (uint8):      [byte0, byte1, ...]      numel = N // 2
        #                                 ^^^^^ packs v0+v1
        #
        #   Grad buffer:  [g0, g1, g2, g3, ...]   numel = N
        #
        # We therefore maintain two index maps:
        #   - param_index_map:              offsets using full numel (from pre-computed layout).
        #   - nvfp4_packed_param_index_map: offsets into the packed param buffer (numel // 2).
        #
        # The packed index map is derived from param_index_map by iterating through
        # the already-computed layout and halving numel for NVFP4 tensors.
        #
        self.has_nvfp4_params = any(
            is_nvfp4tensor(p) or is_grouped_nvfp4tensor(p) for p in self.params
        )
        self.nvfp4_packed_param_index_map = None
        self.nvfp4_packed_bucket_indices = None
        if self.has_nvfp4_params:
            self._compute_nvfp4_packed_layout(params_with_names)

        # Next, create underlying storage for buffer (with numel elements that includes
        # padding as necessary).
        self.numel = self.bucket_indices[-1][1]
        self.numel_unpadded = sum(per_bucket_numel_unpadded)
        if self.has_nvfp4_params:
            self.nvfp4_packed_numel = self.nvfp4_packed_bucket_indices[-1][1]
            # nvfp4_packed_numel_unpadded is already set by _compute_nvfp4_packed_layout.

        assert self.numel_unpadded <= self.numel

        # Diagnostic: log persistent buffer size vs. unpadded payload so the cost of any
        # optimizer-driven padding (e.g. the LayerWise shard-aligned ``dp_size * max(shard_load)``
        # layout) is visible per buffer. Emit at INFO only when it is interesting — a
        # LayerWise-managed buffer or one that actually carries padding — and DEBUG otherwise, so
        # ordinary (zero-padding) buffers do not spam non-experimental runs.
        _padding = self.numel - self.numel_unpadded
        _pad_frac = _padding / max(self.numel_unpadded, 1)
        log_on_each_pipeline_stage(
            logger,
            logging.INFO if (self._is_layer_wise_buffer or _padding > 0) else logging.DEBUG,
            f"ParamAndGradBuffer layout: param_dtype={self.param_dtype} "
            f"grad_dtype={self.grad_dtype} dp_world_size={self.data_parallel_world_size} "
            f"layerwise={self._is_layer_wise_buffer} "
            f"distopt={self.ddp_config.use_distributed_optimizer} "
            f"numel={self.numel} numel_unpadded={self.numel_unpadded} "
            f"padding={_padding} ({_pad_frac:.1%})",
            tp_group=self.tp_group,
            dp_cp_group=self.dp_cp_group,
        )

        if self.has_nvfp4_params:
            assert self.nvfp4_packed_numel_unpadded <= self.nvfp4_packed_numel
        if self.ddp_config.use_distributed_optimizer:
            assert self.numel % self.data_parallel_world_size == 0
            if self.has_nvfp4_params:
                assert self.nvfp4_packed_numel % self.data_parallel_world_size == 0
        else:
            assert self.numel == self.numel_unpadded

        self.param_data = None
        self.grad_data = None
        self.extra_main_grads = []
        self.nccl_mem_pool: Optional["torch.cuda.MemPool"] = None
        self.param_nccl_mem_pool: Optional["torch.cuda.MemPool"] = None
        self.nccl_grad_pool_is_separate: bool = self.nccl_ub and self.ddp_config.grad_buffer_offload
        uses_shared_param_grad_buffer = self.ddp_config.use_distributed_optimizer and any(
            is_mxfp8tensor(p) or is_grouped_mxfp8tensor(p) for p in self.params
        )
        if self.ddp_config.grad_buffer_offload and uses_shared_param_grad_buffer:
            raise ValueError(
                "Gradient-buffer offload is incompatible with MXFP8 parameters because "
                "parameter and gradient data share storage."
            )
        if (
            HAVE_TORCH_MEMORY_SAVER
            and uses_shared_param_grad_buffer
            and disable_grad_buffers_cpu_backup != disable_param_buffers_cpu_backup
        ):
            raise ValueError(
                "disable_grad_buffers_cpu_backup and disable_param_buffers_cpu_backup must "
                "match when the param and grad "
                "buffers share the same allocation."
            )

        if self.nccl_ub:
            # If nccl_ub is True, use nccl_allocator to allocate memory for param_data/grad_data.
            assert not (
                HAVE_TORCH_MEMORY_SAVER and disable_grad_buffers_cpu_backup
            ), "disable_grad_buffers_cpu_backup is not supported with nccl_ub=True"
            assert not (
                HAVE_TORCH_MEMORY_SAVER and disable_param_buffers_cpu_backup
            ), "disable_param_buffers_cpu_backup is not supported with nccl_ub=True"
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
        elif self.ddp_config.use_distributed_optimizer and any(
            getattr(p, "needs_nccl_mem", False) for p in self.params
        ):
            # Params opted into symmetric-pool backing of param_data; they register the pool on
            # their own groups (register_ub_pool below), so this branch only allocates.
            self.param_nccl_mem_pool = vmm_symm_allocator.create_symm_mem_pool()
            mem_alloc_context = functools.partial(torch.cuda.use_mem_pool, self.param_nccl_mem_pool)
        else:
            # If nccl_ub is False, the allocation context is nullcontext.
            mem_alloc_context = nullcontext

        def _make_no_backup_context(tag, disable, flag_name):
            if disable:
                if not HAVE_TORCH_MEMORY_SAVER:
                    if flag_name not in _LOGGED_MISSING_TMS_FLAGS:
                        log_single_rank(
                            logger,
                            logging.WARNING,
                            f"{flag_name}=True ignored because "
                            "torch_memory_saver is not installed.",
                        )
                        _LOGGED_MISSING_TMS_FLAGS.add(flag_name)
                    return nullcontext

                return partial(torch_memory_saver.region, tag=tag, enable_cpu_backup=False)

            return nullcontext

        grad_mem_alloc_context = _make_no_backup_context(
            "grad_buffer", disable_grad_buffers_cpu_backup, "disable_grad_buffers_cpu_backup"
        )
        param_mem_alloc_context = _make_no_backup_context(
            "param_buffer", disable_param_buffers_cpu_backup, "disable_param_buffers_cpu_backup"
        )
        shared_mem_alloc_context = _make_no_backup_context(
            "shared_param_grad_buffer",
            disable_grad_buffers_cpu_backup,
            "disable_grad_buffers_cpu_backup/disable_param_buffers_cpu_backup",
        )

        if uses_shared_param_grad_buffer:
            # MXFP8 parameter all-gather and gradient reduce-scatter share this storage.
            # Offload-capable layouts reject this case above.
            with mem_alloc_context():
                with shared_mem_alloc_context():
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
                numel = self.nvfp4_packed_numel if self.has_nvfp4_params else self.numel
                with param_mem_alloc_context():
                    self.param_data = torch.zeros(
                        numel,
                        dtype=self.param_dtype,
                        device=torch.cuda.current_device(),
                        requires_grad=False,
                    )

            def allocate_grad_buffer() -> None:
                with grad_mem_alloc_context():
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
                if self.ddp_config.use_distributed_optimizer:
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
                    if self.ddp_config.use_distributed_optimizer:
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
            if self.has_nvfp4_params:
                nvfp4_packed_start_index, nvfp4_packed_end_index = self.nvfp4_packed_bucket_indices[
                    bucket_id
                ]
            else:
                nvfp4_packed_start_index, nvfp4_packed_end_index = None, None
            return self._new_bucket(
                bucket_params=bucket_params,
                start_index=bucket_start_index,
                end_index=bucket_end_index,
                numel_unpadded=per_bucket_numel_unpadded[bucket_id],
                bucket_id=bucket_id,
                nvfp4_packed_start_index=nvfp4_packed_start_index,
                nvfp4_packed_end_index=nvfp4_packed_end_index,
                bucket_params_with_extra_main_grads=bucket_params_with_extra_main_grads,
            )

        bucket_params = []
        bucket_params_with_extra_main_grads = []
        cur_bucket_id = 0
        for param, param_name in params_with_names[::-1]:
            # Get parameter indices computed in previous loop.
            param_start_index, param_end_index, bucket_id = self.param_index_map[param]
            nvfp4_packed_param_start_index = None
            if self.has_nvfp4_params:
                nvfp4_packed_param_start_index, _, _ = self.nvfp4_packed_param_index_map[param]
            # This branch remaps the parameter storage into persistent DDP param_data buffer.
            #
            # Enter when:
            # - `reuse_grad_buf_for_mxfp8_param_ag` is off: param AG has a persistent
            #   param_data buffer instead of sharing storage with grad_data,
            #   so every parameter must be backed by param_data.
            # - param is not quantized: BF16/FP16/plain params still need persistent
            #   param_data even when quantized params use grad_data as temporary AG storage.
            #
            # Skip only when both are true: AG reuses grad_data and the param is quantized.
            # In that case AG writes into grad_data, then _post_param_sync copies the
            # gathered values back into TE quantized storage.
            #
            # Remap cases below:
            #   non-grouped TE NVFP4 tensor   -> remap packed rowwise bytes
            #   non-grouped TE quantized      -> remap TE quantized storage
            #   regular torch.Tensor param    -> replace param.data with param_data view
            #   TE GroupedTensor + NVFP4      -> remap packed rowwise bytes
            #   TE GroupedTensor + MXFP8      -> unsupported here; require grad-buffer AG reuse
            #   TE GroupedTensor + BF16/FP16  -> remap grouped rowwise_data
            if (
                not self.ddp_config.reuse_grad_buf_for_mxfp8_param_ag
                or not _param_uses_quantized_storage(param)
            ):
                if self.param_data is not None:
                    if not is_grouped_tensor(param):
                        # Plain NVFP4: remap packed rowwise bytes only.
                        if is_nvfp4tensor(param):
                            packed_shape = get_nvfp4_rowwise_packed_shape(param.data.shape)
                            rowwise_bytes_view = self._get(
                                packed_shape,
                                nvfp4_packed_param_start_index,
                                buffer_type=BufferType.PARAM,
                            )
                            modify_nvfp4_rowwise_storage(param, rowwise_bytes_view)
                        # In TE2, is_float8tensor() checks QuantizedTensor, including MXFP8.
                        # NVFP4 is handled by the branch above.
                        elif is_float8tensor(param):
                            # NVFP4 packs two FP4 values per byte, so param_data uses
                            # packed-byte offsets instead of logical element offsets.
                            new_param_data = self._get(
                                param.data.shape,
                                (
                                    nvfp4_packed_param_start_index
                                    if self.has_nvfp4_params
                                    else param_start_index
                                ),
                                buffer_type=BufferType.PARAM,
                            )
                            modify_underlying_storage(param, new_param_data)
                        # Plain torch param: replace param.data with DDP buffer view.
                        else:
                            # NVFP4 packs two FP4 values per byte, so param_data uses
                            # packed-byte offsets instead of logical element offsets.
                            new_param_data = self._get(
                                param.data.shape,
                                (
                                    nvfp4_packed_param_start_index
                                    if self.has_nvfp4_params
                                    else param_start_index
                                ),
                                buffer_type=BufferType.PARAM,
                            )
                            old_param_data = param.data
                            param.data = new_param_data
                            assert old_param_data._base is None
                            # Copy tensor values (from initialization or checkpoint).
                            param.data.detach().copy_(old_param_data)
                            del old_param_data
                    else:
                        # GroupedTensor: preserve wrapper/metadata; remap backing storage only.
                        # Grouped NVFP4: only rowwise bytes live in DDP param_data.
                        if is_grouped_nvfp4tensor(param):
                            packed_shape = get_nvfp4_rowwise_packed_shape(param.data.shape)
                            rowwise_bytes_view = self._get(
                                packed_shape,
                                nvfp4_packed_param_start_index,
                                buffer_type=BufferType.PARAM,
                            )
                            modify_grouped_nvfp4_rowwise_storage(param, rowwise_bytes_view)
                            rowwise_data = getattr(param, "rowwise_data", None)
                            if (
                                rowwise_data is None
                                or rowwise_data.data_ptr() != rowwise_bytes_view.view(-1).data_ptr()
                            ):
                                raise RuntimeError(
                                    "Failed to remap grouped NVFP4 rowwise storage into DDP "
                                    "param_data."
                                )
                        # Grouped MXFP8: do not remap grouped quantized storage into param_data.
                        # Use grad-buffer AG reuse and copy gathered values back after AG.
                        elif is_grouped_mxfp8tensor(param):
                            raise RuntimeError(
                                "Single grouped MXFP8 params require "
                                "--reuse-grad-buf-for-mxfp8-param-ag."
                            )
                        elif is_grouped_tensor_with_quantized_storage(param):
                            raise RuntimeError(
                                "Unsupported single grouped quantized parameter recipe."
                            )
                        # Grouped BF16/FP16: remap full rowwise_data.
                        else:
                            # NVFP4 packs two FP4 values per byte, so param_data uses
                            # packed-byte offsets instead of logical element offsets.
                            new_param_data = self._get(
                                param.data.shape,
                                (
                                    nvfp4_packed_param_start_index
                                    if self.has_nvfp4_params
                                    else param_start_index
                                ),
                                buffer_type=BufferType.PARAM,
                            )
                            modify_grouped_tensor_rowwise_storage(param, new_param_data)
                            rowwise_data = getattr(param, "rowwise_data", None)
                            if (
                                rowwise_data is None
                                or rowwise_data.data_ptr() != new_param_data.view(-1).data_ptr()
                            ):
                                raise RuntimeError(
                                    "Failed to remap high-precision TE GroupedTensor parameter "
                                    "storage into DDP param_data."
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

    def _compute_nvfp4_packed_layout(self, params_with_names):
        """Derive packed NVFP4 index map and bucket indices from the primary layout.

        The primary layout (self.param_index_map, self.bucket_indices) uses full numel
        for all params. NVFP4 tensors pack two FP4 values into one byte, so the param
        buffer needs a separate "packed" index map where NVFP4 params occupy half the
        space. Non-NVFP4 params keep their full numel in the packed space.

        The same padding rules used by the primary layout are applied here:
        - 64-element alignment at the start of each param.
        - Bucket-end padding for DP-divisibility (when using distributed optimizer).

        Sets:
            self.nvfp4_packed_param_index_map: param -> (start, end, bucket_id)
            self.nvfp4_packed_bucket_indices: list of (start, end) per bucket
            self.nvfp4_packed_numel_unpadded: total unpadded elements across all buckets
        """

        def _pad_start_of_param(param_start_index: int) -> int:
            if self.ddp_config.use_distributed_optimizer:
                return pad_param_start(param_start_index)
            return param_start_index

        def _pad_end_of_bucket(bucket_end_index: int) -> int:
            if self.ddp_config.use_distributed_optimizer:
                return pad_bucket_end(
                    bucket_end_index,
                    self.data_parallel_world_size,
                    self.ddp_config.pad_buckets_for_high_nccl_busbw,
                )
            return bucket_end_index

        self.nvfp4_packed_param_index_map = {}
        self.nvfp4_packed_bucket_indices = []
        nvfp4_packed_per_bucket_numel_unpadded = []

        packed_param_start = 0
        packed_bucket_start = 0
        cur_bucket_id = 0

        for param, _ in params_with_names[::-1]:
            _, _, bucket_id = self.param_index_map[param]
            param_numel = param.data.nelement()

            packed_param_start = _pad_start_of_param(packed_param_start)

            # Finalize previous bucket if we've moved to a new one.
            if bucket_id != cur_bucket_id:
                # Record unpadded numel, then pad the bucket end.
                nvfp4_packed_per_bucket_numel_unpadded.append(
                    packed_param_start - packed_bucket_start
                )
                packed_bucket_end = _pad_end_of_bucket(packed_param_start)
                self.nvfp4_packed_bucket_indices.append((packed_bucket_start, packed_bucket_end))
                packed_bucket_start = packed_bucket_end
                packed_param_start = packed_bucket_start
                cur_bucket_id = bucket_id

            # NVFP4 tensors use half the numel in the packed param buffer.
            if is_nvfp4tensor(param) or is_grouped_nvfp4tensor(param):
                assert (
                    param_numel % 2 == 0
                ), f"NVFP4 requires even numel for packing, got {param_numel}"
                packed_numel = param_numel // 2
            else:
                packed_numel = param_numel

            packed_param_end = packed_param_start + packed_numel
            self.nvfp4_packed_param_index_map[param] = (
                packed_param_start,
                packed_param_end,
                bucket_id,
            )
            packed_param_start = packed_param_end

        # Finalize last bucket.
        if packed_param_start > packed_bucket_start:
            nvfp4_packed_per_bucket_numel_unpadded.append(packed_param_start - packed_bucket_start)
            packed_bucket_end = _pad_end_of_bucket(packed_param_start)
            self.nvfp4_packed_bucket_indices.append((packed_bucket_start, packed_bucket_end))

        assert len(self.nvfp4_packed_bucket_indices) == len(self.bucket_indices), (
            f"Packed bucket count ({len(self.nvfp4_packed_bucket_indices)}) != "
            f"primary bucket count ({len(self.bucket_indices)})"
        )
        self.nvfp4_packed_numel_unpadded = sum(nvfp4_packed_per_bucket_numel_unpadded)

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

    def _get(self, shape: torch.Size, start_index: int, buffer_type: BufferType) -> torch.Tensor:
        """
        Return a tensor with the input `shape` as a view into the 1-D data starting at
        `start_index`.
        """
        end_index = start_index + shape.numel()
        if buffer_type == BufferType.PARAM:
            numel = self.nvfp4_packed_numel if self.has_nvfp4_params else self.numel
            assert end_index <= numel, "Requested tensor is out of param buffer range"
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
        nvfp4_packed_start_index: int = None,
        nvfp4_packed_end_index: int = None,
    ) -> _ParamAndGradBucket:
        """
        Helper function that creates a new bucket. Also updates param->bucket mapping.

        For NVFP4 buffers, nvfp4_packed_start_index and nvfp4_packed_end_index
        are provided separately because the param buffer uses packed numel while
        the grad buffer uses full numel.
        """

        # Assert that indices are correctly padded (if needed), and that bucket
        # position is same as originally computed.

        if self.ddp_config.use_distributed_optimizer:
            assert start_index % self.data_parallel_world_size == 0
            assert end_index % self.data_parallel_world_size == 0
        assert (start_index, end_index) == self.bucket_indices[bucket_id]
        if nvfp4_packed_start_index is not None:
            assert (
                nvfp4_packed_start_index,
                nvfp4_packed_end_index,
            ) == self.nvfp4_packed_bucket_indices[bucket_id]

        # Get appropriate view into global _ParamAndGradBuffer.
        # For NVFP4, param buffer uses packed offsets; otherwise same as start/end.
        bucketed_param_data = None
        if self.param_data is not None:
            if nvfp4_packed_start_index is not None:
                assert nvfp4_packed_end_index is not None
                bucketed_param_data = self._get(
                    torch.Size([nvfp4_packed_end_index - nvfp4_packed_start_index]),
                    nvfp4_packed_start_index,
                    buffer_type=BufferType.PARAM,
                )
            else:
                bucketed_param_data = self._get(
                    torch.Size([end_index - start_index]), start_index, buffer_type=BufferType.PARAM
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

    Before applying a grouping strategy that could merge buckets, buffers are partitioned by
    optimizer ownership so a bucket group never mixes LayerWise-managed and
    DistributedOptimizer-managed parameters.

    The grouping strategy within each optimizer ownership partition is:
    1. If force_single_bucket_group is True, put all buckets across all buffers into a single
       bucket group.
    2. If force_single_bucket_group is False, when there is no fp8 buffer in the input buffers,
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
       - A bucket group runs one collective type, so only buckets agreeing on the effective
         per-buffer ``use_distributed_optimizer`` are merged; non-fp8 buckets with a different
         value (the decouple-LayerWise path) go to their own group(s). When all buckets agree,
         this collapses to the original behavior.

    Args:
        buffers (list): list of input buffers.
        force_single_bucket_group (bool, optional): force all buckets with the same optimizer
            ownership into a single bucket group.
        reduce_scatter_with_fp32_accumulation (bool, optional): keep buckets separate when the
            FP32-accumulating reduce-scatter implementation requires singleton groups.
    """

    if len(buffers) == 0:
        return []

    # LayerWiseDistributedOptimizer and DistributedOptimizer classify a whole bucket group from
    # its first bucket when synchronizing their subsets. Partition only when the policy below may
    # merge owners (or when multiple owners each have an FP8 buffer); singleton paths retain their
    # existing global bucket order for overlap linkage.
    buffers_by_optimizer_owner = {}
    num_fp8_buffers = 0
    for buffer in buffers:
        assert buffer.params
        is_layerwise_owned = getattr(buffer.params[0], 'is_managed_by_layer_wise_optimizer', False)
        assert all(
            getattr(param, 'is_managed_by_layer_wise_optimizer', False) == is_layerwise_owned
            for param in buffer.params
        )
        # Even a forced single bucket group must use one collective communicator.
        owner = (is_layerwise_owned, id(getattr(buffer, "data_parallel_group", None)))
        buffers_by_optimizer_owner.setdefault(owner, []).append(buffer)
        num_fp8_buffers += int(buffer.param_dtype == torch.uint8)

    should_partition_by_owner = len(buffers_by_optimizer_owner) > 1 and (
        force_single_bucket_group
        or num_fp8_buffers > 1
        or (num_fp8_buffers == 1 and not reduce_scatter_with_fp32_accumulation)
    )
    if should_partition_by_owner:
        owner_buffer_partitions = list(buffers_by_optimizer_owner.values())
        owner_buffer_partitions.sort(
            key=lambda owner_buffers: not any(
                buffer.param_dtype == torch.uint8 for buffer in owner_buffers
            )
        )
        return [
            bucket_group
            for owner_buffers in owner_buffer_partitions
            for bucket_group in partition_buckets(
                owner_buffers,
                force_single_bucket_group=force_single_bucket_group,
                reduce_scatter_with_fp32_accumulation=reduce_scatter_with_fp32_accumulation,
            )
        ]

    # At most one fp8 (uint8) buffer is allowed; Cases 2 and 3 below branch on
    # whether one is present. Non-uint8 dtypes can legitimately appear in
    # multiple buffers, so the uniqueness check is restricted to uint8.
    fp8_buffer = None
    for buffer in buffers:
        if buffer.param_dtype == torch.uint8:
            assert fp8_buffer is None
            fp8_buffer = buffer

    # A bucket group performs a single collective type (reduce-scatter for DistOpt buffers,
    # all-reduce otherwise), so buckets merged into one group must agree on the effective
    # per-buffer ``use_distributed_optimizer``. The decoupled LayerWise layout
    # (``use_layer_wise_param_layout=False``) gives LayerWise (Muon) buffers
    # ``use_distributed_optimizer=False`` while sibling buffers keep True; the no-fp8 branch below
    # keeps every bucket in its own group so they never mix, but the merging branches must assert
    # consistency.
    _ddp_config = buffers[0].ddp_config

    # Authoritative per-buffer ``use_distributed_optimizer`` (False for decoupled LayerWise buffers,
    # True for DistOpt siblings) so a bucket group's collective type matches its buffer's layout.
    _param_to_buffer_distopt = {}
    for buffer in buffers:
        for param in buffer.params:
            _param_to_buffer_distopt[param] = buffer.ddp_config.use_distributed_optimizer

    def _bucket_distopt(bucket):
        """This bucket's effective ``use_distributed_optimizer``."""
        if bucket.params_list:
            distopt = _param_to_buffer_distopt.get(bucket.params_list[0], None)
            if distopt is not None:
                return distopt
        return _ddp_config.use_distributed_optimizer

    def _merged_use_distributed_optimizer(merge_buckets):
        values = {_bucket_distopt(bucket) for bucket in merge_buckets}
        assert len(values) == 1, (
            "Cannot merge buckets with differing effective use_distributed_optimizer into one "
            "bucket group. This happens when the decoupled LayerWise layout "
            "(use_layer_wise_param_layout=False) mixes LayerWise (all-reduce) and non-LayerWise "
            "(reduce-scatter) buffers under a merging bucketing strategy (e.g. the fp8 merge "
            "path). Disable bucket merging for the decoupled LayerWise path."
        )
        return values.pop()

    # Case 1: Put all buckets into a single bucket group if force_single_bucket_group is True
    # (e.g. disable_bucketing / non-first VPP chunks). A bucket group performs a single
    # collective type, so when the decoupled LayerWise layout (use_layer_wise_param_layout=False)
    # mixes LayerWise (all-reduce, non-DistOpt) and non-LayerWise (reduce-scatter, DistOpt)
    # buffers in one chunk, we cannot
    # merge them into a single group. Split by the effective per-bucket use_distributed_optimizer
    # instead, preserving order. When all buckets agree (the non-decoupled case) this collapses
    # to exactly one group, identical to the previous behavior.
    if force_single_bucket_group:
        data_parallel_group = buffers[0].data_parallel_group
        data_parallel_world_size = buffers[0].data_parallel_world_size
        ordered_distopt_values = []
        buckets_by_distopt = {}
        # buffer.ddp_config already carries the per-buffer use_distributed_optimizer.
        ddp_config_by_distopt = {}
        for buffer in buffers:
            assert data_parallel_group == buffer.data_parallel_group
            assert data_parallel_world_size == buffer.data_parallel_world_size
            distopt = buffer.ddp_config.use_distributed_optimizer
            ddp_config_by_distopt.setdefault(distopt, buffer.ddp_config)
            for bucket in buffer.buckets:
                if distopt not in buckets_by_distopt:
                    buckets_by_distopt[distopt] = []
                    ordered_distopt_values.append(distopt)
                buckets_by_distopt[distopt].append(bucket)

        return [
            _ParamAndGradBucketGroup(
                buckets_by_distopt[distopt],
                ddp_config_by_distopt[distopt],
                data_parallel_group,
                data_parallel_world_size,
            )
            for distopt in ordered_distopt_values
        ]

    if fp8_buffer is None:
        # Case 2: When there is no fp8 buffer in the input buffers, let each bucket group have
        #         only one bucket.
        bucket_groups = []
        for buffer in buffers:
            for bucket in buffer.buckets:
                bucket_groups.append(
                    _ParamAndGradBucketGroup(
                        [bucket],
                        buffer.ddp_config,
                        buffer.data_parallel_group,
                        buffer.data_parallel_world_size,
                    )
                )
        return bucket_groups
    else:
        # Case 3: merge non-fp8 buckets into the last fp8 group to aggregate comm. A bucket group
        #         runs one collective type, so only non-fp8 buckets whose effective
        #         use_distributed_optimizer matches the fp8 group's are merged in; buckets with a
        #         different value (the decouple-LayerWise sibling buffers) get their own group(s).
        #         buffer.ddp_config carries the per-buffer use_distributed_optimizer.
        fp8_distopt = fp8_buffer.ddp_config.use_distributed_optimizer
        matching_non_fp8_buckets = []  # merged into the fp8 group (same distopt)
        # distopt value -> (list of buckets, representative ddp_config) for their own group(s)
        differing_non_fp8_by_distopt = {}
        ordered_differing_distopt_values = []
        for buffer in buffers:
            if buffer.param_dtype != torch.uint8:
                distopt = buffer.ddp_config.use_distributed_optimizer
                for bucket in buffer.buckets:
                    if distopt == fp8_distopt:
                        matching_non_fp8_buckets.append(bucket)
                    elif distopt in differing_non_fp8_by_distopt:
                        differing_non_fp8_by_distopt[distopt][0].append(bucket)
                    else:
                        differing_non_fp8_by_distopt[distopt] = ([bucket], buffer.ddp_config)
                        ordered_differing_distopt_values.append(distopt)

        bucket_groups = []
        for bucket in fp8_buffer.buckets:
            if len(bucket_groups) == len(fp8_buffer.buckets) - 1:
                # reduce_scatter_with_fp32_accumulation requires exactly one bucket per group
                # (see the assert in _ParamAndGradBucketGroup.reduce_scatter). Without it the
                # non-fp8 buckets would merge into the last fp8 group, violating that constraint,
                # so split every bucket into its own group instead.
                if reduce_scatter_with_fp32_accumulation:
                    bucket_groups.append(
                        _ParamAndGradBucketGroup(
                            [bucket],
                            fp8_buffer.ddp_config,
                            fp8_buffer.data_parallel_group,
                            fp8_buffer.data_parallel_world_size,
                        )
                    )
                    # Matching non-fp8 buckets share the fp8 distopt -> fp8_buffer.ddp_config.
                    for non_fp8_bucket in matching_non_fp8_buckets:
                        bucket_groups.append(
                            _ParamAndGradBucketGroup(
                                [non_fp8_bucket],
                                fp8_buffer.ddp_config,
                                fp8_buffer.data_parallel_group,
                                fp8_buffer.data_parallel_world_size,
                            )
                        )
                    for distopt in ordered_differing_distopt_values:
                        differing_buckets, differing_ddp_config = differing_non_fp8_by_distopt[
                            distopt
                        ]
                        for non_fp8_bucket in differing_buckets:
                            bucket_groups.append(
                                _ParamAndGradBucketGroup(
                                    [non_fp8_bucket],
                                    differing_ddp_config,
                                    fp8_buffer.data_parallel_group,
                                    fp8_buffer.data_parallel_world_size,
                                )
                            )
                    continue  # Skip the default bucket group creation below
                else:
                    # Merge only the non-fp8 buckets whose use_distributed_optimizer matches.
                    group_buckets = [bucket] + matching_non_fp8_buckets
            else:
                # The first N-1 bucket groups.
                group_buckets = [bucket]
            # Merged buckets must share the fp8 group's effective use_distributed_optimizer.
            assert _merged_use_distributed_optimizer(group_buckets) == fp8_distopt
            bucket_groups.append(
                _ParamAndGradBucketGroup(
                    group_buckets,
                    fp8_buffer.ddp_config,
                    fp8_buffer.data_parallel_group,
                    fp8_buffer.data_parallel_world_size,
                )
            )

        # Route the differing non-fp8 buckets (decouple-LayerWise path) into their own group(s),
        # one per distinct use_distributed_optimizer. Empty when all buckets share the fp8 group's
        # value. The reduce_scatter path already emitted them above, so don't re-emit there.
        if not reduce_scatter_with_fp32_accumulation:
            for distopt in ordered_differing_distopt_values:
                differing_buckets, differing_ddp_config = differing_non_fp8_by_distopt[distopt]
                bucket_groups.append(
                    _ParamAndGradBucketGroup(
                        differing_buckets,
                        differing_ddp_config,
                        fp8_buffer.data_parallel_group,
                        fp8_buffer.data_parallel_world_size,
                    )
                )
        return bucket_groups
