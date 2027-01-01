# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

import importlib.util
import logging
import math
import weakref
from contextlib import contextmanager
from typing import Optional

import torch

from ..config_logger import has_config_logger_enabled, log_config_to_disk
from ..num_microbatches_calculator import get_num_microbatches
from ..optimizer.param_layout import FullParamLayout
from ..process_groups_config import ProcessGroupCollection
from ..transformer.cuda_graphs import is_graph_capturing
from ..transformer.transformer_config import TransformerConfig
from ..utils import (
    PARAM_READY_CALLBACK_ATTR,
    get_te_version,
    is_te_min_version,
    is_torch_min_version,
    log_single_rank,
)

try:
    from nemo.lens.helpers import trace_fn as _otel_trace_fn
except ImportError:
    from megatron.core.telemetry.fallbacks import trace_fn as _otel_trace_fn

from .data_parallel_base import _BaseDataParallel
from .distributed_data_parallel_config import DistributedDataParallelConfig
from .param_and_grad_buffer import _ParamAndGradBuffer, group_params_for_buffers, partition_buckets

logger = logging.getLogger(__name__)

_UNSET = object()

# The first Transformer Engine version whose Linear, GroupedLinear, grouped GEMM and fused
# grouped-MLP weight-gradient paths were verified to overwrite main_grad under
# `overwrite_main_grad`, writing zeros for an expert group without tokens (main e50b4f74).
SKIP_GRAD_ZERO_MIN_TE_VERSION = "3.1.0.dev0"


class _BucketParamReadyCallback:
    """Publishes one bucket group's parameters on demand.

    DDP's side of ``megatron.core.utils.ensure_params_ready``: one instance is stored on every
    parameter of the group under ``PARAM_READY_CALLBACK_ATTR``, and calling it makes those
    parameters readable. For consumers reading ``param.data`` ahead of the owning module's
    pre-hook.

    Publishing may START an undispatched gather, not just wait on one. Holds DDP and the bucket
    group weakly; the callback outlives this DDP on re-wrap. No-ops under CUDA-graph capture, so
    a consumer that captures its reads must replay this itself.
    """

    def __init__(self, ddp: 'DistributedDataParallel', bucket_group) -> None:
        self._ddp = weakref.ref(ddp)
        self._bucket_group = weakref.ref(bucket_group)

    def __call__(self) -> None:
        bucket_group = self._bucket_group()
        if bucket_group is None:
            return

        # HOT PATH: already published. True for every microbatch after the first one of an
        # iteration, so it precedes the DDP deref and the graph-capture query.
        if bucket_group.param_gather_dispatched and bucket_group.param_gather_handle is None:
            return

        ddp = self._ddp()
        if ddp is None:
            # Weakref is dead: the DDP object was garbage-collected while this callback lived on
            # (it is stored on the parameters, which outlive the wrapper). Its buffers are gone.
            return

        if is_graph_capturing():
            # A captured collective re-runs on EVERY replay: once per microbatch, not once per
            # iteration. Consumers that capture their reads must publish before launching.
            return

        # No pre-hooks installed means the caller removed them and now drives param sync itself
        # (``disable_forward_pre_hook(param_sync=False)``), so the schedule is not ours to touch.
        ddp_owns_schedule = bool(ddp.remove_forward_pre_hook_handles)

        if bucket_group.param_gather_handle is not None:
            # A gather is in flight over the very buffer we are about to read, so it must be
            # waited on. finish_param_sync() does two things: wait for THIS bucket, then start
            # the NEXT bucket's gather. The wait is mandatory; starting the next bucket is a
            # scheduling decision, so only let it happen while DDP still owns the schedule.
            if ddp_owns_schedule:
                ddp._finish_param_sync_for_bucket_group(bucket_group)
            else:
                bucket_group.finish_param_sync(skip_next_bucket_dispatch=True)
        elif ddp_owns_schedule:
            # No handle and not published (the hot path returned above) => never dispatched, so
            # publishing STARTS a gather. Only safe while DDP owns the schedule.
            assert not bucket_group.param_gather_dispatched
            ddp._finish_param_sync_for_bucket_group(bucket_group)


class DistributedDataParallel(_BaseDataParallel):
    """
    DDP wrapper which stores grads in contiguous buffers. Also has option of overlapping
    communication with backprop computation by breaking up full model's gradients into smaller
    buckets and running all-reduce / reduce-scatter on each bucket asynchronously. This class
    also provides the option to do the gradient accumulation in a type other than the param type
    (e.g., fp32 for a bf16 model).

    Args:
        config: Transformer config object.
        ddp_config: DistributedDataParallel config object.
        module: Underlying model.
        disable_bucketing: If true, force assign all parameters to a single bucket. If false,
            use standard bucketing policy: assign parameters to smaller buckets and all-reduce
            per bucket _if_ overlap_grad_reduce is True and pp_rank is 0.
        pg_collection: Optional unified process group for distributed training.
        full_param_layout: Optional FullParamLayout providing pre-computed layouts for all
            dtype groups. When provided, each buffer uses the corresponding PerBufferParamLayout
            instead of computing a default one.

    """

    @staticmethod
    def _validate_config(
        config: TransformerConfig, ddp_config: DistributedDataParallelConfig
    ) -> None:
        """Validate resolved buffer policy and model settings before wrapper setup."""
        if not is_torch_min_version("2.6.0"):
            raise RuntimeError(
                "DistributedDataParallel requires PyTorch >= 2.6.0 to schedule gradient "
                "accumulator hooks on the correct device when fused weight-gradient "
                "accumulation returns None."
            )

        if ddp_config.reuse_grad_buf_for_mxfp8_param_ag:
            # With fp4_param_gather, the MXFP8 params are linears that the quant_recipe gives
            # MXFP8 params in an FP4 model.
            assert (
                ddp_config.fp8_param_gather or ddp_config.fp4_param_gather
            ), "Reuse grad buffer only when keeping params in MXFP8."
            if ddp_config.grad_buffer_offload:
                raise ValueError(
                    "Gradient-buffer offload is incompatible with "
                    "reuse_grad_buf_for_mxfp8_param_ag because parameters share gradient storage."
                )

        if config.moe_virtual_expert_load_balance and config.fp8:
            if not ddp_config.fp8_param_gather:
                raise ValueError(
                    "MoonEP with MXFP8 requires fp8_param_gather=True (--fp8-param-gather)."
                )
            if not ddp_config.reuse_grad_buf_for_mxfp8_param_ag:
                raise ValueError(
                    "MoonEP with MXFP8 requires reuse_grad_buf_for_mxfp8_param_ag=True, which "
                    "the training CLI sets for --fp8-recipe mxfp8 with --fp8-param-gather."
                )

    def __init__(
        self,
        config: TransformerConfig,
        ddp_config: DistributedDataParallelConfig,
        module: torch.nn.Module,
        disable_bucketing: bool = False,
        pg_collection: Optional[ProcessGroupCollection] = None,
        full_param_layout: Optional[FullParamLayout] = None,
    ):
        ddp_config.finalize()
        self._validate_config(config, ddp_config)
        super().__init__(config=config, module=module)
        if has_config_logger_enabled(config):
            log_config_to_disk(config, locals(), prefix=type(self).__name__)

        # If bucket_size is not provided as an input, use sane default.
        # If using very large dp_sizes, make buckets larger to ensure that chunks used in NCCL
        # ring-reduce implementations are large enough to remain bandwidth-bound rather than
        # latency-bound.
        # Setup process groups, handling both None and provided pg_collection values.
        process_group_dict = ProcessGroupCollection.setup_process_groups_for_ddp(
            pg_collection, config, ddp_config
        )

        # If bucket_size is not provided as an input, use sane default based on dp_group size.
        dp_group = process_group_dict['dp_group']
        if ddp_config.bucket_size is None:
            ddp_config.bucket_size = max(40000000, 1000000 * dp_group.size())
            ddp_config._bucket_size_resolved = True
        # Set bucket_size to infinity if overlap_grad_reduce is False.
        if not ddp_config.overlap_grad_reduce:
            ddp_config.bucket_size = None

        self.ddp_config = ddp_config
        log_single_rank(
            logger,
            logging.INFO,
            f'Setting up DistributedDataParallel with config {self.ddp_config}',
        )

        # Assign all required process groups
        self.dp_group = process_group_dict['dp_group']
        self.dp_cp_group = process_group_dict['dp_cp_group']
        self.intra_dp_cp_group = process_group_dict['intra_dp_cp_group']
        self.expt_dp_group = process_group_dict['expt_dp_group']
        self.intra_expt_dp_group = process_group_dict['intra_expt_dp_group']
        self.tp_group = process_group_dict['tp_group']
        self.pp_group = process_group_dict['pp_group']
        self.ep_group = process_group_dict['ep_group']

        # GTP weight-shard axes, None when GTP-remat is inactive. The buffers use these to
        # elect one rank per module for layout logging; every peer on these axes holds a
        # replica of the same buffer and would otherwise repeat the whole dump.
        self.gtp_remat_group = process_group_dict.get('gtp_remat_group')
        self.expt_gtp_remat_group = process_group_dict.get('expt_gtp_remat_group')

        # Set inter_dist_opt_group if multiple optimizer instances
        if self.ddp_config.num_distributed_optimizer_instances > 1:
            self.inter_dist_opt_group = process_group_dict['inter_dist_opt_group']

        # Turn off bucketing if we are on a pipeline stage that is not the first (since
        # data-parallel communication on these stages is not on the critical path), or if
        # disable_bucketing is True (e.g., we might not want to break up model parameters
        # into buckets for model chunks after the first in the interleaved schedule).
        self.bucket_size = self.ddp_config.bucket_size
        self.force_all_reduce = False
        if isinstance(self.pp_group, list):
            pp_rank = self.pp_group[0].rank()
        else:
            pp_rank = self.pp_group.rank()
        if disable_bucketing or pp_rank > 0:
            self.bucket_size = None

        self.param_to_bucket_group = {}

        # Collect all trainable parameters.
        param_to_name = {}
        self.params_with_grad = []
        all_params = []
        for name, param in self.module.named_parameters():
            if not param.requires_grad:
                continue

            # Track params with grad to enable direct setting
            # of param.grad_added_to_main_grad
            self.params_with_grad.append(param)

            param.grad_added_to_main_grad = False
            param_to_name[param] = name
            all_params.append(param)

        # Group parameters by (param_dtype, grad_dtype, is_expert_parallel).
        buffer_groups = group_params_for_buffers(all_params, self.ddp_config.grad_reduce_in_fp32)

        # Auto-compute layouts when using distributed optimizer but no layout was provided.
        # This maintains backward compatibility for callers that create DDP directly
        # without pre-computing layouts (e.g., tests, external code).
        if full_param_layout is None and self.ddp_config.use_distributed_optimizer:
            log_single_rank(
                logger,
                logging.WARNING,
                "DistributedDataParallel: full_param_layout not provided with "
                "use_distributed_optimizer=True. Auto-computing layout inside DDP. "
                "Callers should pre-compute layouts via "
                "DistributedOptimizer.compute_full_param_layout() and pass them in.",
            )
            from ..optimizer.distrib_optimizer import DistributedOptimizer

            full_param_layout = DistributedOptimizer.compute_full_param_layout(
                all_params,
                self.bucket_size,
                self.intra_dp_cp_group.size(),
                self.ddp_config,
                expert_data_parallel_world_size=self.intra_expt_dp_group.size(),
            )

        # When a full_param_layout is provided, verify that the grouping is consistent
        # with the layout (same buffer keys, same params per key, same param_indices).
        if full_param_layout is not None:
            assert set(buffer_groups.keys()) == set(full_param_layout.layouts.keys()), (
                f"Buffer keys from param grouping {set(buffer_groups.keys())} do not match "
                f"full_param_layout keys {set(full_param_layout.layouts.keys())}"
            )
            for buffer_key, (params, param_indices) in buffer_groups.items():
                layout = full_param_layout.layouts[buffer_key]
                assert set(params) == set(
                    layout.param_index_map.keys()
                ), f"Params for {buffer_key} do not match between grouping and layout"
                assert (
                    param_indices == layout.param_indices
                ), f"param_indices for {buffer_key} do not match between grouping and layout"

        self.full_param_layout = full_param_layout

        # GTP_remat needs average_in_collective=False: the per-bucket collective runs over the
        # replicate group, so NCCL AVG would miss the 1/gtp_remat factor. arguments.py
        # guards the training path; this assert covers direct megatron-core users.
        gtp_active = ProcessGroupCollection.is_gtp_remat_active(process_group_dict)
        assert not (gtp_active and self.ddp_config.average_in_collective), (
            "GTP requires average_in_collective=False (the default); averaged collectives reduce "
            "over the GTP-excluded group and would miss the 1/gtp_remat gradient scaling factor."
        )

        # Compute gradient scaling factors.
        if config.calculate_per_token_loss:
            assert (
                not self.ddp_config.average_in_collective
            ), "Cannot average in collective when calculating per-token loss!"
            gradient_scaling_factor = 1.0
            expert_gradient_scaling_factor = 1.0
        else:
            expert_gtp_correction = (
                config.expert_gtp_weight_remat_size / config.gtp_weight_remat_size
            )

            # The goal is to scale reduced gradients by 1/dp_size.
            # This can be achieved in two ways:
            #
            # Case 1: average_in_collective=True
            # - Non-expert parameters:
            #   1. No pre-scaling (gradient_scaling_factor=1.0)
            #   2. Do average reduction over dp group (equals to sum then divide by dp_size)
            #   3. Final result is scaled by 1/dp_size as desired
            #
            # - Expert parameters:
            #   1. Scale by edp_size/dp_size before reduction
            #   2. Do average reduction over edp group (equals to sum then divide by edp_size)
            #   3. Resulted scaling: (edp_size/dp_size) * (1/edp_size) = 1/dp_size as desired
            #   (edp_size = expert data parallel world size)
            #
            # Case 2: average_in_collective=False
            # - Both expert and non-expert parameters:
            #   1. Scale gradients by 1/dp_size before reduction
            #   2. Do sum reduction across data parallel ranks
            #   3. Final result is scaled by 1/dp_size as desired
            #
            #   GTP_remat correction (expert params only): dp_cp_group.size() is shrunk by
            #   gtp_weight_remat_size. Dense params recover that via the later gtp_remat-AVG;
            #   expert params instead go through the EGTP-remat-AVG (gtp_remat peers hold
            #   different experts, so can't share that AVG), recovering only
            #   expert_gtp_weight_remat_size of it -- the egtp/gtp ratio below makes up the rest.
            if self.ddp_config.average_in_collective:
                gradient_scaling_factor = 1.0
                expert_gradient_scaling_factor = self.expt_dp_group.size() / self.dp_cp_group.size()
            else:
                data_parallel_world_size = self.dp_cp_group.size()

                gradient_scaling_factor = 1.0 / data_parallel_world_size
                expert_gradient_scaling_factor = (
                    1.0 / data_parallel_world_size
                ) * expert_gtp_correction

        # Allocate buffers for each group.
        self.buffers = []
        self.expert_parallel_buffers = []
        pg_collection = ProcessGroupCollection(
            tp=self.tp_group,
            dp_cp=self.dp_cp_group,
            gtp_remat=self.gtp_remat_group,
            expt_gtp_remat=self.expt_gtp_remat_group,
        )
        for buffer_key, (params, param_indices) in buffer_groups.items():
            if buffer_key.is_expert_parallel:
                data_parallel_group = self.intra_expt_dp_group
                scaling_factor = expert_gradient_scaling_factor
            else:
                data_parallel_group = self.intra_dp_cp_group
                scaling_factor = gradient_scaling_factor

            if not config.calculate_per_token_loss:
                target_gradient_scaling_factor = 1.0 / self.dp_cp_group.size()
                if self.ddp_config.average_in_collective:
                    if self.ddp_config.num_distributed_optimizer_instances == 1:
                        # Collective is averaging gradients in collective with data_parallel_group.
                        assert math.isclose(
                            scaling_factor / data_parallel_group.size(),
                            target_gradient_scaling_factor,
                            rel_tol=1e-9,
                        )
                    else:
                        # For non-expert parameters, gradient_scaling_factor is 1.
                        # For expert parameters, gradient_scaling_factor is edp_size/dp_size.
                        assert math.isclose(scaling_factor, 1, rel_tol=1e-9) or math.isclose(
                            scaling_factor,
                            self.expt_dp_group.size() / self.dp_cp_group.size(),
                            rel_tol=1e-9,
                        )
                else:
                    # Expert params carry the extra egtp/gtp correction folded into
                    # expert_gradient_scaling_factor above (1.0 when GTP_remat is inactive,
                    # matching non-expert params).
                    if buffer_key.is_expert_parallel:
                        target_gradient_scaling_factor *= expert_gtp_correction
                    assert math.isclose(
                        scaling_factor, target_gradient_scaling_factor, rel_tol=1e-9
                    )

            param_layout = (
                full_param_layout.layouts.get(buffer_key) if full_param_layout is not None else None
            )
            params_with_names = [(p, param_to_name[p]) for p in params]
            buffer = _ParamAndGradBuffer(
                self.ddp_config,
                buffer_key.param_dtype,
                buffer_key.grad_dtype,
                params_with_names,
                data_parallel_group,
                self.bucket_size,
                param_to_name,
                scaling_factor,
                param_indices,
                self.ddp_config.nccl_ub,
                pg_collection,
                param_layout=param_layout,
            )
            if buffer_key.is_expert_parallel:
                self.expert_parallel_buffers.append(buffer)
            else:
                self.buffers.append(buffer)

        # In some scenarios, we want to put buckets from different buffers into a group so that
        # their communication can be aggregated. For example, when there are both fp8 buffers
        # and bf16 buffers in the model and vpp is enabled, each model chunk will have an fp8
        # bucket and a bf16 bucket, which doubles the number of communication kernels, and
        # because of the use of CUDA_DEVICE_MAX_CONNECTIONS=1, having multiple back-to-back
        # communications will prevent the overlap of the communication kernels with computation
        # kernels.
        # If bucketing is explicitly disabled, then put all buckets in a buffer into a single
        # bucket group.
        self.bucket_groups = partition_buckets(
            self.buffers,
            force_single_bucket_group=disable_bucketing,
            reduce_scatter_with_fp32_accumulation=(
                self.ddp_config.reduce_scatter_with_fp32_accumulation
            ),
        )
        self.expert_parallel_bucket_groups = partition_buckets(
            self.expert_parallel_buffers,
            force_single_bucket_group=disable_bucketing,
            reduce_scatter_with_fp32_accumulation=(
                self.ddp_config.reduce_scatter_with_fp32_accumulation
            ),
        )

        if self.ddp_config.num_distributed_optimizer_instances > 1:
            assert (
                self.ddp_config.use_distributed_optimizer
            ), 'Partial DistOpt cannot be used without DistOpt'
            for bucket_groups in [self.bucket_groups, self.expert_parallel_bucket_groups]:
                communication_stream = torch.cuda.Stream(device=torch.cuda.current_device())
                for bucket_group in bucket_groups:
                    bucket_group.inter_distributed_optimizer_instance_group = (
                        self.inter_dist_opt_group
                    )
                    bucket_group.communication_stream = communication_stream

        # Set `next_param_gather_bucket_group` for different bucket groups by iterating through
        # buckets in reverse order (since all-gathers happen in reverse order of buckets).
        # Note: overlap_param_gather covers both the distributed optimizer and the
        # layer-wise optimizer cases; the latter sets overlap_param_gather=True
        # without use_distributed_optimizer.
        if self.ddp_config.overlap_param_gather:
            for bucket_groups in [self.bucket_groups, self.expert_parallel_bucket_groups]:
                num_bucket_groups = len(bucket_groups)
                for i in range(1, num_bucket_groups):
                    bucket_groups[num_bucket_groups - i].next_param_gather_bucket_group = (
                        bucket_groups[num_bucket_groups - i - 1]
                    )

        # Set `previous_grad_reduce_bucket_group` so each bucket group can drain its predecessor's
        # reduce-scatter at dispatch time. Only needed for reduce_scatter_with_fp32_accumulation,
        # which holds an intermediate all-to-all output tensor pinned until .wait() runs; without
        # this draining, all such tensors stay live until end-of-step. The fp32-accum path asserts
        # num_distributed_optimizer_instances == 1 elsewhere, so we only link in that case.
        # Grad-reduce dispatches happen in forward order of bucket_groups during backward (buckets
        # closer to the output finish their gradients first), so bucket_groups[i]'s immediate
        # predecessor in dispatch order is bucket_groups[i-1].
        if (
            self.ddp_config.overlap_grad_reduce
            and self.ddp_config.reduce_scatter_with_fp32_accumulation
            and self.ddp_config.num_distributed_optimizer_instances == 1
        ):
            for bucket_groups in [self.bucket_groups, self.expert_parallel_bucket_groups]:
                for i in range(1, len(bucket_groups)):
                    bucket_groups[i].previous_grad_reduce_bucket_group = bucket_groups[i - 1]

        # Create map from param to bucket group, used in pre_hook.
        for bucket_groups in [self.bucket_groups, self.expert_parallel_bucket_groups]:
            for bucket_group in bucket_groups:
                # One readiness callback per bucket group, stamped on all its params, so a
                # consumer reading param.data outside the owning module's pre-hook can publish it
                # first. Backend-agnostic: DDP never learns which consumers use it.
                ready_callback = (
                    _BucketParamReadyCallback(self, bucket_group)
                    if self.ddp_config.overlap_param_gather
                    else None
                )
                for bucket in bucket_group.buckets:
                    for param in bucket.params_list:
                        self.param_to_bucket_group[param] = bucket_group
                        if ready_callback is not None:
                            setattr(param, PARAM_READY_CALLBACK_ATTR, ready_callback)
                        elif hasattr(param, PARAM_READY_CALLBACK_ATTR):
                            # Re-wrapping a model chunk: a previous DDP may have left a marker
                            # pointing at ITS bucket group. This DDP owns the parameter now and
                            # publishes nothing, so the stale callback must go.
                            delattr(param, PARAM_READY_CALLBACK_ATTR)

        # Param all-gather dispatch order for param_gather_in_forward_order: sort the bucket
        # groups by the registration index of their first parameter. Megatron registers the
        # parameters in forward order (the buckets are laid out from the end of the model), so
        # this is forward order also when several buffers (for example BF16 and FP32 parameters,
        # or dense and expert-parallel parameters) interleave across the layers.
        self._forward_order_bucket_groups = None
        if self.ddp_config.param_gather_in_forward_order:
            param_index = {param: i for i, param in enumerate(self.module.parameters())}

            def first_param_index(bucket_group):
                return min(
                    (
                        param_index.get(param, len(param_index))
                        for bucket in bucket_group.buckets
                        for param in bucket.params_list
                    ),
                    default=len(param_index),
                )

            # sorted() is stable, so groups with the same key keep their bucket order.
            self._forward_order_bucket_groups = sorted(
                self.bucket_groups + self.expert_parallel_bucket_groups, key=first_param_index
            )
            # The same list drives the prefetch chain, so a finished all-gather starts the next
            # group in dispatch order (also across buffers, for example an embedding in its own
            # buffer under the layer-wise optimizer).
            if self.ddp_config.overlap_param_gather:
                order = self._forward_order_bucket_groups
                for bucket_group in order:
                    bucket_group.next_param_gather_bucket_group = None
                for current, following in zip(order, order[1:]):
                    current.next_param_gather_bucket_group = following
        self._check_param_gather_order_agrees()

        # Delete references to weight_tensor if they exist since we don't want two parameter copies
        # if we re-mapped parameters (which happens when we use the distributed optimizer).
        # This is a temporary workaround around a TE bug that is fixed with
        # https://github.com/NVIDIA/TransformerEngine/pull/719.
        if self.ddp_config.use_distributed_optimizer:

            @torch.no_grad()
            def unmap_weight_tensor(m):
                if hasattr(m, 'weight_tensor'):
                    m.weight_tensor = None

            self.module.apply(unmap_weight_tensor)

        # Register backward hook.
        # Accumulation function for the gradients need to be stored so they
        # don't go out of scope.
        self.grad_accs = []
        for param in self.module.parameters():
            if param.requires_grad:
                # When delay_wgrad_compute is True and the param is marked with
                # skip_backward_post_hook, register the backward post hook for its module
                # instead of the param so that the wgrad accumulation and reduce will be performed
                # in backward_dw() method of the module instead of the hook of backward() method.
                # Otherwise, register the backward post hook for the param.
                if self.ddp_config.delay_wgrad_compute and getattr(
                    param, 'skip_backward_post_hook', False
                ):
                    for module in self.module.modules():
                        if hasattr(module, "register_wgrad_accumulation_and_reduce_hooks"):
                            for param_value in module.parameters():
                                if param is param_value:
                                    module.register_wgrad_accumulation_and_reduce_hooks(
                                        self._make_backward_post_hook(param)
                                    )
                                    break
                else:
                    # Expand so we get access to grad_fn.
                    param_tmp = param.expand_as(param)
                    # Get the gradient accumulator function.
                    grad_acc = param_tmp.grad_fn.next_functions[0][0]
                    if getattr(param, 'is_gtp_weight_remat', False) and hasattr(
                        param, 'register_grad_accum_hook'
                    ):
                        # GTP_remat computes wgrad via an async reduce-scatter, so autograd's
                        # AccumulateGrad receives None; grad-ready is driven manually from
                        # _handle_megatron_grad_accum (the hook passed here). RETAINING the node
                        # keeps it on the capture stream for full-iteration CUDA-graph capture.
                        # No autograd hook or grad_accs entry: either would fire on a stale grad.
                        param.register_grad_accum_hook(
                            grad_acc, self._make_backward_post_hook(param)
                        )
                    else:
                        grad_acc.register_hook(self._make_backward_post_hook(param))
                        self.grad_accs.append(grad_acc)

        # Note: overlap_param_gather covers both the distributed optimizer and the
        # layer-wise optimizer cases; the latter sets overlap_param_gather=True
        # without use_distributed_optimizer.
        self.use_forward_hook = self.ddp_config.overlap_param_gather
        self.remove_forward_pre_hook_handles = {}
        if self.use_forward_hook:
            self.enable_forward_pre_hook()
        self.overlap_param_gather_with_optimizer_step = False

        # skip_grad_zero_single_microbatch: while `_overwrite_main_grad` is engaged, the grad
        # buffers are not zero-filled, so the first write of an iteration into a main_grad must
        # overwrite it. `_main_grad_written` holds the parameters written in this iteration.
        self._overwrite_main_grad = False
        self._main_grad_written = set()
        self._overwrite_main_grad_saved_attrs = {}
        self._overwrite_main_grad_config_reason = _UNSET
        self._overwrite_main_grad_logged_reason = None

    def _check_param_gather_order_agrees(self):
        """Check that all ranks of each data-parallel group use the same param gather order.

        A rank that dispatches the bucket groups in a different order than its peers pairs
        all-gathers of different bucket groups. When the buckets have the same size, the
        collectives succeed and silently mix the parameters, so check the option once here.
        """
        if not torch.distributed.is_initialized():
            return
        flag = int(self.ddp_config.param_gather_in_forward_order)
        groups = [self.intra_dp_cp_group]
        if self.expert_parallel_bucket_groups:
            groups.append(self.intra_expt_dp_group)
        for group in groups:
            if group is None or group.size() == 1:
                continue
            # MAX of (flag, -flag) gives the largest and the negated smallest value.
            values = torch.tensor(
                [flag, -flag], dtype=torch.int32, device=torch.cuda.current_device()
            )
            torch.distributed.all_reduce(values, op=torch.distributed.ReduceOp.MAX, group=group)
            assert values[0].item() == -values[1].item(), (
                "param_gather_in_forward_order must have the same value on all ranks of a "
                "data-parallel group."
            )

    def param_gather_bucket_groups(self, force_sync: bool = False) -> list:
        """Return the bucket groups in the order their param all-gathers are dispatched.

        Forward order with param_gather_in_forward_order (unless force_sync), else bucket
        order (dense groups, then expert-parallel groups). Every rank of a data-parallel group
        uses the same order.
        """
        if self._forward_order_bucket_groups is not None and not force_sync:
            return list(self._forward_order_bucket_groups)
        return self.bucket_groups + self.expert_parallel_bucket_groups

    def enable_forward_pre_hook(self):
        """
        Enable forward pre-hooks needed for param all-gather overlap with forward compute.
        """
        assert self.use_forward_hook
        assert len(self.remove_forward_pre_hook_handles) == 0
        # Register forward pre-hook for all sub-modules.
        for module in self.module.modules():
            self.remove_forward_pre_hook_handles[module] = module.register_forward_pre_hook(
                self._make_forward_pre_hook()
            )

    def disable_forward_pre_hook(self, param_sync: bool = True):
        """
        Disable forward pre-hooks needed for param all-gather overlap with forward compute.
        Skip synchronous param all-gather if `param_sync` is False.
        """
        assert self.use_forward_hook
        # De-register forward pre-hook for all sub-modules.
        for module in self.module.modules():
            assert self.remove_forward_pre_hook_handles[module] is not None
            self.remove_forward_pre_hook_handles[module].remove()
            del self.remove_forward_pre_hook_handles[module]
        assert len(self.remove_forward_pre_hook_handles) == 0

        # Force synchronize parameters.
        if param_sync:
            # Hook-disable paths (eval/checkpointing/shutdown) synchronize params as an
            # explicit state update, not as differentiable forward compute.
            with torch.no_grad():
                self.start_param_sync(force_sync=True)

    def _make_forward_pre_hook(self):
        """
        Create a forward pre-hook to wait on all-gather handles when necessary (i.e.,
        when a module uses a parameter in a bucket with a still incomplete all-gather).
        """

        def hook(module, *unused):
            assert (
                self.use_forward_hook
            ), "Should use pre-hook only when overlap_param_gather is True"

            if is_graph_capturing():
                return

            # Make sure all parameters in this module have been all-gathered as necessary.
            for param in module.parameters(recurse=False):
                # Skip parameters without an associated buffer (such parameters have a
                # .requires_grad field equal to False).
                if param not in self.param_to_bucket_group:
                    continue
                assert param.requires_grad
                self._finish_param_sync_for_bucket_group(self.param_to_bucket_group[param])

        return hook

    def _finish_param_sync_for_bucket_group(self, bucket_group):
        """Drain one bucket group's param all-gather and run its post-all-gather processing."""
        # If aligning param all-gather across pipeline stages, all-gather is dispatched
        # by start_param_sync calls in core/pipeline_parallelism/schedules.py.
        # If overlapping param all-gather with optimizer step, then all-gather has
        # already been dispatched in optimizer step.
        skip_next_bucket_dispatch = (
            self.ddp_config.align_param_gather or self.overlap_param_gather_with_optimizer_step
        )
        bucket_group.finish_param_sync(skip_next_bucket_dispatch=skip_next_bucket_dispatch)

    def _make_backward_post_hook(self, param: torch.nn.Parameter):
        """
        Creates a backward post-hook to dispatch an all-reduce / reduce-scatter when
        ready (i.e., when all grads in a bucket have been computed in all microbatches
        in a batch).
        """

        def hook(*unused):
            if is_graph_capturing():
                return

            if param in self.param_to_bucket_group:
                assert param.requires_grad
                cudagraph_wgrad_ready_event = getattr(param, '_cudagraph_wgrad_ready_event', None)
                if self.ddp_config.overlap_grad_reduce and cudagraph_wgrad_ready_event is None:
                    # GTP_remat drives grad readiness after its wgrad finalize step. For
                    # other fused-wgrad parameters, main_grad already holds the gradient
                    # even when autograd receives no param.grad.
                    if not getattr(param, 'is_gtp_weight_remat', False):
                        assert param.grad is not None or param.grad_added_to_main_grad, (
                            'param.grad must not be None when overlap_grad_reduce is True '
                            'unless the gradient has already been accumulated into main_grad '
                            '(i.e. param.grad_added_to_main_grad is True).'
                        )
                if (
                    self._overwrite_main_grad
                    and not self.param_to_bucket_group[param].is_last_microbatch
                ):
                    # A backward pass inside no_sync() means several micro-batches in this
                    # iteration, which the fused overwriting weight-gradient GEMMs cannot handle.
                    raise RuntimeError(
                        "skip_grad_zero_single_microbatch: a backward pass ran inside no_sync(), "
                        "i.e. with more than one micro-batch in this iteration, while the grad "
                        "buffer is not zero-filled and fused weight gradients overwrite main_grad."
                    )
                if (
                    self._overwrite_main_grad
                    and param in self._main_grad_written
                    and param.grad_added_to_main_grad
                ):
                    # A fused weight-gradient GEMM wrote main_grad, and a second backward pass
                    # of this iteration reached the parameter again. Transformer Engine's GEMM
                    # overwrites main_grad on every write, so the earlier gradient may be lost.
                    raise RuntimeError(
                        "skip_grad_zero_single_microbatch: a fused weight gradient of a parameter "
                        f"of shape {tuple(param.shape)} was produced by a second backward pass in "
                        "this iteration; fused weight gradients overwrite main_grad, so they must "
                        "be produced once per iteration."
                    )
                if param.grad is not None and (
                    not param.grad_added_to_main_grad or getattr(param, 'zero_out_wgrad', False)
                ):
                    if self._overwrite_main_grad and param not in self._main_grad_written:
                        # The grad buffer was not zero-filled: the first write overwrites.
                        param.main_grad.copy_(param.grad.data)
                    else:
                        param.main_grad.add_(param.grad.data)
                if self._overwrite_main_grad and (
                    param.grad is not None or param.grad_added_to_main_grad
                ):
                    self._main_grad_written.add(param)
                param.grad = None

                if self.ddp_config.overlap_grad_reduce:
                    self.param_to_bucket_group[param].register_grad_ready(
                        param, self.force_all_reduce
                    )

        return hook

    @contextmanager
    def no_sync(self):
        """
        Context manager that turns off gradient synchronization.
        """
        for bucket_group in self.bucket_groups + self.expert_parallel_bucket_groups:
            bucket_group.is_last_microbatch = False
        try:
            yield
        finally:
            for bucket_group in self.bucket_groups + self.expert_parallel_bucket_groups:
                bucket_group.is_last_microbatch = True

    def _start_bucket_group_param_sync(
        self, bucket_group: '_ParamAndGradBucketGroup', force_sync: bool
    ) -> None:
        """Dispatch one bucket group's param all-gather + run the FP8 / MXFP8 / FP4
        post-all-gather work the synchronous path needs.

        Factored out of :meth:`start_param_sync` so callers that own a subset
        of bucket groups (e.g. a chained ``LayerWiseDistributedOptimizer`` +
        ``DistributedOptimizer`` pair) can sync only their own buckets without
        losing the post-processing that follows the collective.

        Bucket groups that do not dispatch parameter sync through DDP are skipped:
        their parameters are published by the owning optimizer (the compact LayerWise layout
        without overlap or grad-buffer reuse gathers in ``allgather_params()``).
        """
        if not bucket_group.param_sync_via_bucket_group:
            return
        bucket_group.start_param_sync(force_sync=force_sync)

        if self.ddp_config.overlap_param_gather:
            return

        bucket_group._post_param_sync()

    def start_param_sync(self, *unused, force_sync: bool = False, force_dispatch: bool = False):
        """
        Initiates param sync (all-gather) communication operations for all model parameters.

        By default, when overlap_param_gather is set to True, dispatches asynchronous communication
        calls; when overlap_param_gather is set to False, calls synchronous communication
        ops. Can override this default behavior using flags below.

        Args:
            force_sync (bool, optional): force synchronous collective regardless of
                other settings.
            force_dispatch (bool, optional): force dispatch regardless of other settings.
        """
        if not force_sync:
            # If overlapping param AG with optimizer step, AG should not be dispatched again
            # in forward_backward_step.
            if self.overlap_param_gather_with_optimizer_step and not force_dispatch:
                return

        for bucket_group in self.param_gather_bucket_groups(force_sync=force_sync):
            self._start_bucket_group_param_sync(bucket_group, force_sync=force_sync)

    def reset_param_sync_dispatch_state(self):
        """Mark DDP param all-gathers as not dispatched for the next forward pre-hook."""
        for bucket_group in self.bucket_groups + self.expert_parallel_bucket_groups:
            # A non-None handle means the previous all-gather is still in flight. Resetting only
            # the dispatch flag would create the invalid state
            # `param_gather_dispatched=False, param_gather_handle!=None` and could dispatch a
            # second all-gather into the same parameter buffer.
            assert bucket_group.param_gather_handle is None, (
                "Cannot reset parameter all-gather dispatch state while an asynchronous "
                "parameter all-gather is still in flight."
            )
            bucket_group.param_gather_dispatched = False

    @_otel_trace_fn('communication', 'megatron.grad_sync.start')
    def start_grad_sync(self, *unused):
        """
        Initiates grad sync (all-reduce or reduce-scatter) communication operations
        for all model gradients.

        When overlap_grad_reduce is set to True, dispatches asynchronous communication
        calls. When overlap_grad_reduce is set to False, calls synchronous
        communication ops.
        """
        for bucket_group in self.bucket_groups + self.expert_parallel_bucket_groups:
            bucket_group.start_grad_sync()

    @_otel_trace_fn('communication', 'megatron.grad_sync.finish')
    def finish_grad_sync(self, force_all_reduce: Optional[bool] = False):
        """
        Finishes grad sync (all-reduce or reduce-scatter) communication operations
        for all model gradients.

        When overlap_grad_reduce is set to True, waits for asynchronous communication
        calls to complete. When overlap_grad_reduce is set to False, calls synchronous
        communication ops.
        """
        if self._overwrite_main_grad and len(self._main_grad_written) != len(self.params_with_grad):
            # Without the zero fill, a main_grad nobody wrote still holds an old gradient.
            names = {param: name for name, param in self.module.named_parameters()}
            missing = [
                names.get(param, "?")
                for param in self.params_with_grad
                if param not in self._main_grad_written
            ]
            raise RuntimeError(
                "skip_grad_zero_single_microbatch: no gradient was written into the main_grad "
                f"of {len(missing)} parameter(s) in this iteration, e.g. {missing[:4]}; their "
                "main_grads hold stale values because the grad buffer is no longer zero-filled."
            )
        for bucket_group in self.bucket_groups + self.expert_parallel_bucket_groups:
            bucket_group.finish_grad_sync(force_all_reduce=force_all_reduce)

    def free_overlap_buffers(self):
        """Free overlap param-gather GPU buffers across all bucket groups."""
        for bucket_group in self.bucket_groups + self.expert_parallel_bucket_groups:
            bucket_group.free_overlap_buffers()

    def scale_gradients(self, scaling_factor: torch.Tensor):
        """Scale all gradients inside the buffers by `scaling_factor`."""
        for buffer in self.buffers + self.expert_parallel_buffers:
            buffer.scale_gradients(scaling_factor)

    def zero_grad_buffer(self):
        """
        Zeros out all grad buffers. Needs to be called at the beginning of each
        training iteration.
        """
        if getattr(self.config, 'cuda_graph_impl', 'none') != 'transformer_engine':
            # Don't reset grad_added_to_main_grad when CUDA Graph is used.
            # Because in CUDA Graph it no longer has the opportunity to set it back
            # to True, and there will be a double-GA.
            for param in self.params_with_grad:
                param.grad_added_to_main_grad = False
        if not self._update_overwrite_main_grad():
            for buffer in self.buffers + self.expert_parallel_buffers:
                buffer.reset()
        for bucket_group in self.bucket_groups + self.expert_parallel_bucket_groups:
            bucket_group.reset()

    def _overwrite_main_grad_config_unsupported(self) -> Optional[str]:
        """Why this model's configuration rules out `skip_grad_zero_single_microbatch`."""
        if importlib.util.find_spec("transformer_engine") is not None and not is_te_min_version(
            SKIP_GRAD_ZERO_MIN_TE_VERSION
        ):
            # Older grouped weight-gradient paths may accumulate into main_grad or leave an
            # empty expert group's main_grad unwritten.
            return (
                f"Transformer Engine {get_te_version()} is older than "
                f"{SKIP_GRAD_ZERO_MIN_TE_VERSION}"
            )
        if self.ddp_config.reuse_grad_buf_for_mxfp8_param_ag:
            return "the grad buffer is reused for the MXFP8 parameter all-gather"
        if (
            self.ddp_config.delay_wgrad_compute
            or getattr(self.config, 'delay_wgrad_compute', False)
            or getattr(self.config, 'overlap_dispatch_backward_with_experts_wgrad', False)
        ):
            return "delayed weight-gradient compute"
        if getattr(self.config, 'defer_embedding_wgrad_compute', False):
            return "deferred embedding weight-gradient compute accumulates into main_grad"
        if getattr(self.config, 'moe_virtual_expert_load_balance', False):
            return "MoonEP writes expert main_grads itself"
        if getattr(self.config, 'moe_megakernel_backend', None) is not None:
            # The MoE megakernel accumulates its weight gradients into main_grad in-kernel.
            return "the MoE megakernel accumulates into main_grad"
        if getattr(self.config, 'mtp_loss_early_backward', False):
            # Each MTP head runs its own backward pass during the forward pass, so the shared
            # output-layer weight receives several weight gradients per micro-batch.
            return "the MTP heads run an early backward pass"
        if getattr(self.config, 'sequence_packing_scheduler', None) is not None:
            return "the sequence packing scheduler sets the micro-batch count of each iteration"
        if getattr(self.config, 'dynamic_context_parallel', False) or getattr(
            self.config, 'hybrid_context_parallel', False
        ):
            # TransformerConfig turns the deprecated hybrid_context_parallel into
            # dynamic_context_parallel.
            return "dynamic context parallelism runs several backward passes per micro-batch"
        pp_group = self.pp_group[0] if isinstance(self.pp_group, list) else self.pp_group
        if pp_group.size() > 1:
            # Not validated; with grad_sync_func a later stage's only backward runs in no_sync().
            return "pipeline parallelism"
        cuda_graph_impl = getattr(self.config, 'cuda_graph_impl', 'none')
        if cuda_graph_impl not in ('none', 'full_iteration'):
            return f"cuda_graph_impl={cuda_graph_impl}"
        if any(buffer.extra_main_grads for buffer in self.buffers + self.expert_parallel_buffers):
            return "extra FP32 main grads"
        for param in self.params_with_grad:
            if getattr(param, 'zero_out_wgrad', False):
                return "a weight shared through zero_out_wgrad"
            if getattr(param, 'is_gtp_weight_remat', False):
                return "GTP weight rematerialization"
        shared = self._shared_params_with_grad()
        if shared:
            return f"weights owned by several modules get one gradient write per use: {shared[0]}"
        return None

    def _shared_params_with_grad(self) -> list:
        """Names of the parameters with a gradient that more than one module owns.

        Each use of such a weight writes its gradient, and Transformer Engine's fused
        weight-gradient GEMMs overwrite main_grad, so all but the last write would be lost.
        Transformer Engine's fusible ops are skipped: they alias the parameters of the Megatron
        module that builds them (the MoE fused grouped MLP) and run in its place. A module
        registered under several names counts once. A weight passed to a module's forward
        instead of owned by it (the tied output layer) is not seen here; Megatron's own
        fused path zeroes before its first write and accumulates afterwards.
        """
        try:
            from transformer_engine.pytorch.ops import FusibleOperation
        except ImportError:
            FusibleOperation = ()
        params = set(self.params_with_grad)
        owners = {}
        for module_name, module in self.module.named_modules(remove_duplicate=False):
            if isinstance(module, FusibleOperation):
                continue
            for name, param in module.named_parameters(recurse=False):
                if param in params:
                    names = owners.setdefault(param, {})
                    names.setdefault((id(module), name), f"{module_name}.{name}".lstrip('.'))
        return [" and ".join(names.values()) for names in owners.values() if len(names) > 1]

    @staticmethod
    def _full_iteration_graph_captured() -> bool:
        """Whether a full-iteration CUDA graph of the training step is captured."""
        # Imported here, as transformer/cuda_graphs.py does, so that importing DDP does not load
        # the full-iteration CUDA-graph module.
        from ..full_cuda_graph import FullCudaGraphWrapper

        return FullCudaGraphWrapper.cuda_graph.get("training") is not None

    def _update_overwrite_main_grad(self) -> bool:
        """Engage or release `overwrite_main_grad` for the coming iteration.

        Returns True if the grad buffers need no zero fill: main_grads will be overwritten,
        and the buffers were zero-filled since engaging, so their padding is zero.
        """
        self._main_grad_written.clear()
        enabled = self.ddp_config.skip_grad_zero_single_microbatch
        was_engaged = self._overwrite_main_grad
        if not enabled and not was_engaged:
            return False
        reason = None
        if enabled:
            if self._overwrite_main_grad_config_reason is _UNSET:
                self._overwrite_main_grad_config_reason = (
                    self._overwrite_main_grad_config_unsupported()
                )
            reason = self._overwrite_main_grad_config_reason
            if reason is None:
                try:
                    num_microbatches = get_num_microbatches()
                except AttributeError:  # The micro-batch calculator is not initialized.
                    num_microbatches = None
                if num_microbatches != 1:
                    reason = f"{num_microbatches} micro-batches per iteration"
            if reason is not None and reason != self._overwrite_main_grad_logged_reason:
                log_single_rank(
                    logger,
                    logging.WARNING,
                    "skip_grad_zero_single_microbatch: the grad buffers stay zero-filled "
                    f"({reason})",
                )
                self._overwrite_main_grad_logged_reason = reason

        engage = enabled and reason is None
        if engage != was_engaged and self._full_iteration_graph_captured():
            # The graph replays the gradient writes it captured: overwriting ones over a
            # zero-filled buffer are only wasteful, but accumulating ones over a buffer that is
            # no longer zero-filled would add to the previous iteration's gradients.
            raise RuntimeError(
                "skip_grad_zero_single_microbatch: the grad buffers would switch "
                f"{'to overwriting' if engage else f'back to the zero fill ({reason})'} after a "
                "full-iteration CUDA graph was captured; reset the graph "
                "(FullCudaGraphWrapper.reset_cuda_graph) before changing the micro-batch count "
                "or this option."
            )
        if engage and not was_engaged:
            # Transformer Engine and Megatron read this at their fused main_grad writes.
            for param in self.params_with_grad:
                self._overwrite_main_grad_saved_attrs[param] = getattr(
                    param, 'overwrite_main_grad', _UNSET
                )
                param.overwrite_main_grad = True
        elif was_engaged and not engage:
            for param, value in self._overwrite_main_grad_saved_attrs.items():
                if value is _UNSET:
                    del param.overwrite_main_grad
                else:
                    param.overwrite_main_grad = value
            self._overwrite_main_grad_saved_attrs = {}
        self._overwrite_main_grad = engage
        return engage and was_engaged

    def broadcast_params(self):
        """
        Syncs parameters across all DP ranks.
        """
        for param in self.module.parameters():
            is_expert_parallel = not getattr(param, 'allreduce', True)

            if is_expert_parallel:
                data_parallel_group = self.expt_dp_group
            else:
                data_parallel_group = self.dp_cp_group
            torch.distributed.broadcast(
                param.data,
                src=torch.distributed.get_global_rank(data_parallel_group, 0),
                group=data_parallel_group,
            )

    def offload_grad_buffers(self, synchronize: bool = True, empty_cache: bool = True) -> None:
        """
        Free all grad_data tensors to release GPU memory.

        Uses storage().resize_(0) to release memory while keeping tensor views intact.
        All bucket.grad_data and param.main_grad views remain valid tensor objects
        (though accessing them during offload is undefined behavior).

        Args:
            synchronize: Whether to call torch.cuda.synchronize() before freeing.
            empty_cache: Whether to call torch.cuda.empty_cache() after freeing.

        Registered gradient storage is deregistered and its private pool is
        destroyed after the storage is released. Parameter pools remain live.
        If deregistration fails, no gradient storage is released, but earlier
        deregistrations are not rolled back. Abort the run; do not retry offload
        or reuse the model with potentially partial registration state.

        Raises:
            RuntimeError: If registered gradient storage was not constructed
                with an offload-capable separate pool, or pool deregistration fails.
        """
        if synchronize:
            torch.cuda.synchronize()

        buffers = self.buffers + self.expert_parallel_buffers
        # Only registered buffers own pools that need collective deregistration and release;
        # every buffer still offloads its gradient storage in the full buffers loop below.
        registered_buffers = [buffer for buffer in buffers if buffer.nccl_mem_pool is not None]
        if any(not buffer.nccl_grad_pool_is_separate for buffer in registered_buffers):
            raise RuntimeError(
                "Gradient-buffer offload requires a separate NCCL gradient pool; construct "
                "DistributedDataParallel with grad_buffer_offload=True."
            )

        # Deregister all pools before releasing any storage. If one fails,
        # storage remains intact, but earlier deregistrations are not undone.
        # The caller must abort the run rather than retry or reuse the model.
        try:
            for buffer in registered_buffers:
                buffer.deregister_grad_pool_for_offload()
        except RuntimeError as error:
            error.add_note(
                "Gradient-buffer offload failed during NCCL pool deregistration. "
                "Registration state may be partial; abort this run and do not retry "
                "offload or reuse this model."
            )
            raise

        for buffer in buffers:
            buffer.offload_to_cpu(move_params=False, move_grads=True)

        for buffer in registered_buffers:
            buffer.release_offloaded_grad_pool()

        if empty_cache:
            torch.cuda.empty_cache()

    def restore_grad_buffers(self, synchronize: bool = True) -> None:
        """
        Reallocate grad_data tensors on GPU.

        All existing views (bucket.grad_data, param.main_grad) automatically
        become valid again since they share the same storage. The grad_data
        is zeroed after reallocation.

        Args:
            synchronize: Whether to call torch.cuda.synchronize() after allocation.
        """
        for buffer in self.buffers + self.expert_parallel_buffers:
            if buffer.nccl_grad_pool_is_separate and buffer.nccl_mem_pool is None:
                buffer.reload_grad_buffer_into_nccl_pool()
            else:
                buffer.reload_from_cpu(move_params=False, move_grads=True)

        if synchronize:
            torch.cuda.synchronize()
