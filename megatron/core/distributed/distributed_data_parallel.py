# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import logging
import math
import weakref
from contextlib import contextmanager
from typing import Dict, List, Optional

import torch

from ..config_logger import has_config_logger_enabled, log_config_to_disk
from ..optimizer.param_layout import FullParamLayout
from ..process_groups_config import (
    IMPLICIT_PARAMETER_DOMAINS,
    ProcessGroupCollection,
    get_parameter_parallel_domain,
    replica_group_shard,
)
from ..transformer.cuda_graphs import is_graph_capturing
from ..transformer.transformer_config import TransformerConfig
from ..utils import PARAM_READY_CALLBACK_ATTR, is_torch_min_version, log_single_rank

try:
    from nemo.lens.helpers import trace_fn as _otel_trace_fn
except ImportError:
    from megatron.core.telemetry.fallbacks import trace_fn as _otel_trace_fn

from .data_parallel_base import _BaseDataParallel
from .distributed_data_parallel_config import DistributedDataParallelConfig
from .param_and_grad_buffer import (
    _ParamAndGradBucketGroup,
    _ParamAndGradBuffer,
    get_all_buffers,
    group_params_for_buffers,
    partition_buckets,
)

logger = logging.getLogger(__name__)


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

        # Replica group of each parameter domain (see get_parameter_parallel_domain). Besides
        # dense and expert parameters, a model can register extra domains, e.g. tables sharded
        # by rows over part of dp_cp and replicated over the rest, in
        # pg_collection.parameter_replica_groups.
        extra_replica_groups = process_group_dict.get('parameter_replica_groups') or {}
        reserved_domains = set(IMPLICIT_PARAMETER_DOMAINS) & extra_replica_groups.keys()
        if reserved_domains:
            raise ValueError(
                f"Parameter domains {sorted(reserved_domains)} are implicit and cannot be "
                "registered in pg_collection.parameter_replica_groups."
            )
        if extra_replica_groups:
            if self.ddp_config.num_distributed_optimizer_instances != 1:
                raise ValueError(
                    "Extra parameter domains require num_distributed_optimizer_instances == 1, "
                    f"got {self.ddp_config.num_distributed_optimizer_instances}."
                )
            # The gradient scaling below, and the parameter norm, take each extra domain to
            # replicate over part of dp_cp, whose other ranks hold the domain's other row
            # shards, and apply no GTP-remat correction to it. These checks do not communicate.
            if ProcessGroupCollection.is_gtp_remat_active(process_group_dict):
                raise ValueError("Extra parameter domains do not support GTP weight remat.")
            dp_cp_ranks = torch.distributed.get_process_group_ranks(self.dp_cp_group)
            for domain, group in extra_replica_groups.items():
                group_ranks = torch.distributed.get_process_group_ranks(group)
                try:
                    replica_group_shard(dp_cp_ranks, group_ranks)
                except ValueError:
                    raise ValueError(
                        f"The replica group of parameter domain {domain!r} (ranks {group_ranks}) "
                        f"must be part of dp_cp (ranks {dp_cp_ranks}) as a strided slice "
                        "dp_cp[o::n], as create_row_parallel_groups(dp_cp, ...) builds it."
                    ) from None
        self.parameter_replica_groups = {
            'dense': self.dp_cp_group,
            'expert': self.expt_dp_group,
            **extra_replica_groups,
        }
        for name, param in self.module.named_parameters():
            domain = get_parameter_parallel_domain(param)
            if domain not in self.parameter_replica_groups:
                raise ValueError(
                    f"Parameter {name} belongs to domain {domain!r}, which has no replica group "
                    "in pg_collection.parameter_replica_groups."
                )
            # An extra domain may accumulate gradients into main_grad itself and hand autograd a
            # placeholder .grad; the backward hook would still add that placeholder to main_grad
            # for a zero_out_wgrad param.
            if domain not in IMPLICIT_PARAMETER_DOMAINS and getattr(param, 'zero_out_wgrad', False):
                raise ValueError(
                    f"Parameter {name} of domain {domain!r} must not set zero_out_wgrad."
                )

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
                parallel_group_sizes={
                    domain: group.size() for domain, group in extra_replica_groups.items()
                },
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
        # Every extra domain gets an entry, empty on ranks that hold none of its parameters.
        self._extra_domain_buffers = {domain: [] for domain in extra_replica_groups}
        pg_collection = ProcessGroupCollection(
            tp=self.tp_group,
            dp_cp=self.dp_cp_group,
            gtp_remat=self.gtp_remat_group,
            expt_gtp_remat=self.expt_gtp_remat_group,
        )
        for buffer_key, (params, param_indices) in buffer_groups.items():
            if buffer_key.parallel_domain is not None:
                # An extra domain reduces over its whole replica group. Its gradients arrive
                # already summed over the rest of dp_cp (e.g. the lookup backward of a table
                # sharded by rows delivers every requester's contribution to the row's owner),
                # so the scaling yields the usual 1/dp_cp mean.
                data_parallel_group = self.parameter_replica_groups[buffer_key.parallel_domain]
                if config.calculate_per_token_loss:
                    scaling_factor = 1.0
                elif self.ddp_config.average_in_collective:
                    scaling_factor = data_parallel_group.size() / self.dp_cp_group.size()
                else:
                    scaling_factor = 1.0 / self.dp_cp_group.size()
            elif buffer_key.is_expert_parallel:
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
            # Extra-domain buffers skip NCCL user-buffer registration. Its warm-up runs barriers
            # over the whole world, whose count would then differ between the pipeline stages
            # that hold a domain and those that do not; it would also initialize the
            # communicator of a single-rank replica group, whose collectives are skipped (see
            # the identity bucket groups below).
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
                self.ddp_config.nccl_ub and buffer_key.parallel_domain is None,
                pg_collection,
                param_layout=param_layout,
            )
            if buffer_key.parallel_domain is not None:
                self._extra_domain_buffers[buffer_key.parallel_domain].append(buffer)
            elif buffer_key.is_expert_parallel:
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
        # Domains never share a bucket group: each one reduces over its own replica group.
        self._extra_domain_bucket_groups = {
            domain: partition_buckets(
                buffers,
                force_single_bucket_group=disable_bucketing,
                reduce_scatter_with_fp32_accumulation=(
                    self.ddp_config.reduce_scatter_with_fp32_accumulation
                ),
            )
            for domain, buffers in self._extra_domain_buffers.items()
        }
        # With a single-rank replica group, an extra domain's reduce-scatter and all-gather are
        # identities: skip them, so its communicator is never initialized. Dense and expert
        # bucket groups keep their collectives whatever their group size.
        for domain, bucket_groups in self._extra_domain_bucket_groups.items():
            if self.parameter_replica_groups[domain].size() == 1:
                for bucket_group in bucket_groups:
                    bucket_group.collectives_are_identity = True

        if self.ddp_config.num_distributed_optimizer_instances > 1:
            assert (
                self.ddp_config.use_distributed_optimizer
            ), 'Partial DistOpt cannot be used without DistOpt'
            for bucket_groups in self.bucket_groups_by_domain.values():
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
            for bucket_groups in self.bucket_groups_by_domain.values():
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
            for bucket_groups in self.bucket_groups_by_domain.values():
                for i in range(1, len(bucket_groups)):
                    bucket_groups[i].previous_grad_reduce_bucket_group = bucket_groups[i - 1]

        # Create map from param to bucket group, used in pre_hook.
        for bucket_groups in self.bucket_groups_by_domain.values():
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

    # The properties below read the extra-domain dicts with getattr: an instance built without
    # __init__ (e.g. a test double that sets only the dense and expert lists) has no extra domain.

    @property
    def buffers_by_domain(self) -> Dict[str, List[_ParamAndGradBuffer]]:
        """Buffers of each parameter domain: 'dense', 'expert', then the extra domains.

        The 'dense' and 'expert' entries are the ``buffers`` and ``expert_parallel_buffers``
        lists themselves.
        """
        return {
            'dense': self.buffers,
            'expert': self.expert_parallel_buffers,
            **getattr(self, '_extra_domain_buffers', {}),
        }

    @property
    def bucket_groups_by_domain(self) -> Dict[str, List[_ParamAndGradBucketGroup]]:
        """Bucket groups of each parameter domain: 'dense', 'expert', then the extra domains.

        The 'dense' and 'expert' entries are the ``bucket_groups`` and
        ``expert_parallel_bucket_groups`` lists themselves.
        """
        return {
            'dense': self.bucket_groups,
            'expert': self.expert_parallel_bucket_groups,
            **getattr(self, '_extra_domain_bucket_groups', {}),
        }

    @property
    def all_buffers(self) -> List[_ParamAndGradBuffer]:
        """Buffers of every parameter domain, in the order of ``buffers_by_domain``."""
        if not getattr(self, '_extra_domain_buffers', None):
            return self.buffers + self.expert_parallel_buffers
        return [buffer for buffers in self.buffers_by_domain.values() for buffer in buffers]

    @property
    def all_bucket_groups(self) -> List[_ParamAndGradBucketGroup]:
        """Bucket groups of every parameter domain, in the order of ``bucket_groups_by_domain``."""
        if not getattr(self, '_extra_domain_bucket_groups', None):
            return self.bucket_groups + self.expert_parallel_bucket_groups
        return [
            bucket_group
            for bucket_groups in self.bucket_groups_by_domain.values()
            for bucket_group in bucket_groups
        ]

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
                if param.grad is not None and (
                    not param.grad_added_to_main_grad or getattr(param, 'zero_out_wgrad', False)
                ):
                    param.main_grad.add_(param.grad.data)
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
        for bucket_group in self.all_bucket_groups:
            bucket_group.is_last_microbatch = False
        try:
            yield
        finally:
            for bucket_group in self.all_bucket_groups:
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

        for bucket_group in self.all_bucket_groups:
            self._start_bucket_group_param_sync(bucket_group, force_sync=force_sync)

    def reset_param_sync_dispatch_state(self):
        """Mark DDP param all-gathers as not dispatched for the next forward pre-hook."""
        for bucket_group in self.all_bucket_groups:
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
        for bucket_group in self.all_bucket_groups:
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
        for bucket_group in self.all_bucket_groups:
            bucket_group.finish_grad_sync(force_all_reduce=force_all_reduce)

    def free_overlap_buffers(self):
        """Free overlap param-gather GPU buffers across all bucket groups."""
        for bucket_group in self.all_bucket_groups:
            bucket_group.free_overlap_buffers()

    def scale_gradients(self, scaling_factor: torch.Tensor):
        """Scale all gradients inside the buffers by `scaling_factor`."""
        for buffer in self.all_buffers:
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
        for buffer in self.all_buffers:
            buffer.reset()
        for bucket_group in self.all_bucket_groups:
            bucket_group.reset()

    def broadcast_params(self):
        """
        Syncs parameters across all DP ranks.
        """
        for param in self.module.parameters():
            domain = get_parameter_parallel_domain(param)
            data_parallel_group = self.parameter_replica_groups[domain]
            if domain not in IMPLICIT_PARAMETER_DOMAINS and data_parallel_group.size() == 1:
                # This rank holds the only copy; a broadcast would just initialize the
                # group's communicator.
                continue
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

        buffers = get_all_buffers(self)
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
        for buffer in get_all_buffers(self):
            if buffer.nccl_grad_pool_is_separate and buffer.nccl_mem_pool is None:
                buffer.reload_grad_buffer_into_nccl_pool()
            else:
                buffer.reload_from_cpu(move_params=False, move_grads=True)

        if synchronize:
            torch.cuda.synchronize()
