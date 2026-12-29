# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import os
from dataclasses import asdict, dataclass, field
from typing import Optional, Tuple

import torch

from ..utils import is_torch_min_version

# Sharding strategy names, ordered as the ZeRO ladder: each level shards one more
# buffer than the last. Both data-parallel axes take a value from this set.
_SHARDING_STRATEGIES = ("no_shard", "optim", "optim_grads", "optim_grads_params")


@dataclass
class DistributedDataParallelConfig:
    """Configuration for DistributedDataParallel."""

    grad_reduce_in_fp32: bool = False
    """If true, accumulate and reduce grads in fp32 with DDP. With Megatron-FSDP,
    explicitly set megatron_fsdp_main_grads_dtype to torch.float32 and
    megatron_fsdp_grad_comm_dtype to torch.float32 or None (inherit main grads).
    This flag validates those MFSDP settings; it does not override them.
    """

    overlap_grad_reduce: bool = False
    """If true, overlap grad all-reduce / reduce-scatter with backward compute."""

    expert_only_grad_reduce_overlap: bool = False
    """With overlap_grad_reduce, bucket only routed expert gradients. Dense reductions
    retain their synchronous unbucketed layout, including GTP shards and replicas."""

    expert_large_param_gather: bool = False
    """Gather all compact expert weights in each buffer together after the optimizer,
    independently of the smaller expert gradient buckets. Uses the same grad storage."""

    overlap_param_gather: bool = False
    """If true, overlap param all-gather with forward compute."""

    align_param_gather: bool = False
    """If true, all PP stages will launch param all-gathers simultaneously. Otherwise, each
    PP stage will independently launch as needed.
    """

    create_all_gather_group: bool = False
    """Create separate data-parallel process groups for parameter all-gathers."""

    gtp_remat_reduce_scatter_with_fp32_accumulation: bool = False
    """Accumulate the GTP weight-rematerialization reduce-scatter in FP32."""

    use_distributed_optimizer: bool = False
    """If true, issue reduce-scatter collectives to aggregate gradients and clean up
       originally allocated model parameters, otherwise issue all-reduce collectives.
    """

    disable_grad_buffers_cpu_backup: bool = False
    """If true, allocate DDP gradient buffers in a torch_memory_saver region without CPU backup."""

    disable_param_buffers_cpu_backup: bool = False
    """If true, allocate DDP parameter buffers in a torch_memory_saver region without CPU backup."""

    num_distributed_optimizer_instances: int = 1
    """Sets the factor by which the DP domain is sharded to have the partial DistOpt
       enabled. Defaults to 1, which means DistOpt is across entire DP domain.
    """

    gtp_shard_replicated_optimizer: bool = False
    """Distribute optimizer state of GTP-replicated dense parameters across DP x CP x GTP.
    GTP weight shards and expert parameters retain their original ownership domains.
    """

    use_layer_wise_param_layout: bool = False
    """Layer-wise (Muon) optimizer only. When True, LayerWise-managed buffers use
       the shard-aligned padded LayerWise param layout. When False (default), the compact
       decoupled layout is selected instead.
    """

    check_for_nan_in_grad: bool = False
    """
    If true, check for NaNs and Infs in gradients _before_ communication collective.
    Invoked by `start_grad_sync` such as in the Megatron-LM DDP training API.
    """

    check_for_large_grads: bool = False
    """If true, check for unexpectedly large gradients _before_ communication collective."""

    bucket_size: Optional[int] = None
    """Maximum number of parameters in each bucket. If unspecified, MCore uses a default
       value of max(40000000, 1000000 * dp_size) parameters (larger DP sizes need larger
       buckets to ensure collectives do not become latency-bound)."""

    num_buckets: Optional[int] = None
    """Number of buckets for data-parallel communication. Should only specify one of
       `bucket_size` and `num_buckets`. If `num_buckets` is specified, `bucket_size`
       will be determined at runtime."""

    _bucket_size_resolved: bool = field(default=False, repr=False)
    """Whether bucket_size has been resolved from the model and process-group size.
    Saved with the config so a resolved num_buckets/bucket_size pair can be restored.
    """

    pad_buckets_for_high_nccl_busbw: bool = False
    """If true, make sure the bucket size is divisible by a large power of 2 (2^16) to
       ensure NCCL collectives have high bus bandwidth at large DP counts, since NCCL
       message size (which for ring algorithms is bucket_size / dp_size) apparently needs
       to be divisible by a power of 2 for high busbw."""

    reduce_scatter_with_fp32_accumulation: bool = False
    """If true, use a reduce-scatter implementation which sends lower-precision values
       over the wire (using an all-to-all to keep total communication overhead in line
       with the standard ring implementation) but performs accumulation locally in FP32."""

    param_name_patterns_for_fp32_local_accumulation: Tuple[str, ...] = ()
    """List of param_name patterns (in Python's fnmatch format) to match against to do
       local gradient accumulation in FP32. The special pattern 'all' matches every
       parameter. Do not specify when grad_reduce_in_fp32 is already True."""

    average_in_collective: bool = False
    """If true, compute average in collective directly, as opposed to dividing by the
       dp_size first and then computing sum in the collective."""

    fp8_param_gather: bool = False
    """If true, keep the compute param in fp8 (do not use any other intermediate dtype) and
       perform the param all-gather in fp8."""

    fp4_param_gather: bool = False
    """If true, keep the compute param in fp4 (do not use any other intermediate dtype) and
       perform the param all-gather in fp4."""

    reuse_grad_buf_for_mxfp8_param_ag: bool = False
    """If true, reuse the grad buffer for param AG when using mxfp8 recipe. Should be 
       set to True only when fp8_recipe is mxfp8 and fp8_param_gather is True."""

    use_megatron_fsdp: bool = False
    """If true, use the FSDP code path for DDP."""

    megatron_fsdp_version: int = 1
    """Megatron-FSDP implementation version. Valid values are 1 and 2."""

    overlap_outer_communication: bool = False
    """Overlap MFSDP v2's last-microbatch outer-DP gradient reduction with inner-DP
    reductions on a separate CUDA stream."""

    use_custom_fsdp: bool = False
    """
    NOTE: The flag `use_custom_fsdp` is deprecated and will be removed in future versions.
    Please use `use_megatron_fsdp` instead, as all functionality will be migrated there.
    Future updates will drop support for `use_custom_fsdp` to avoid confusion.
    """

    data_parallel_sharding_strategy: str = 'no_shard'
    """Sharding strategy for FSDP. Valid values are 'no_shard', 'optim',
      'optim_grads', 'optim_grads_params'."""

    expert_data_parallel_sharding_strategy: Optional[str] = None
    """Sharding strategy applied to expert (MoE) parameters on DP-Shard. Valid values are
      'no_shard', 'optim', 'optim_grads', 'optim_grads_params'. When set,
      `data_parallel_sharding_strategy` only applies to non-expert parameters, which allows
      trading DP-Shard communication against memory separately for the two parameter classes
      (e.g. 'optim' on non-experts and 'optim_grads_params' on experts). Expert parameters are
      already sharded over a narrower DP group than non-expert parameters when expert
      parallelism is enabled, so the two classes have very different traffic-per-byte.
      None is replaced with `data_parallel_sharding_strategy` during finalization."""

    gradient_reduce_div_fusion: bool = True
    """If true, perform gradient reduce and division fusion."""

    suggested_communication_unit_size: int = None
    """Specifies the number of elements to communicate at once during
      FSDP (Fully Sharded Data Parallel) operations. 
      This flag also affects FSDP all-gather prefetch behavior. Setting a larger
      value increases the communication buffer size, while a smaller value
      disables prefetching and may degrade performance. Adjust this value
      based on your system's memory and performance requirements."""

    keep_fp8_transpose_cache: bool = False
    """If true, keep the fp8 transpose cache when using Megatron FSDP."""

    nccl_ub: bool = False
    """If true, allocate and register NCCL userbuffer for param and grad buffer.
      This flag enables SM efficient nccl algorithm that could improve the performance
      of FSDP and DP with comm_overlap. This flag will be much more effective when used
      together with sharp. 
      The follwoing will be the expected number of SM usage for various cases.
      (Note that this is just a reference number and the number of SM usage could vary 
      on message size, communication domain size and nccl version.)
      | Communication domain | use_sharp | SM usage of "AG/RS" |
      |----------------------|-----------|---------------------|
      | NVL                  | N/A       | 4 / 5               |
      | NVL+IB               | False     | 16 / 16             |
      | NVL+IB               | True      | 6 / 6               |
      | IB                   | False     | 1 / 4               |
      | IB                   | True      | 1 / 1               |
    """

    grad_buffer_offload: bool = False
    """If true, gradient buffers may be released between training phases.

    With ``nccl_ub``, gradient storage is allocated in a separate NCCL memory
    pool so that it can be deregistered, released, recreated, and registered
    again without disturbing persistent parameter storage.
    """

    fsdp_double_buffer: bool = False
    """If true, enable persistent communication-buffer pools for Megatron FSDP.
      The legacy option name is retained for compatibility; the number of buffers in
      each pool is controlled by fsdp_buffer_count. Persistent buffers add memory
      overhead but are required for NCCL user-buffer registration. This option is
      automatically enabled when the MaxPool allocator is requested, or when
      nccl_ub=True except with Megatron-FSDP v2, which registers NCCL user buffers
      through symmetric memory.
    """

    fsdp_buffer_count: int = 2
    """Number of persistent buffers allocated for each Megatron FSDP communication pool.
      The default of two preserves the conventional double-buffer behavior. Combined 1F1B
      overlap may require three buffers because a backward/recompute unit, the current
      forward unit, and its forward-prefetched successor can be live concurrently. This
      option may only be changed when fsdp_double_buffer is enabled.
    """

    fsdp_db_use_persist_buf_on_alloc_fail: bool = False
    """Whether to fall back to persistent buffer when a bucket does not
       fit FSDP double buffer size. If true, FSDP will use the persistently 
       allocated buffer for the bucket that does not fit, it will enable NCCL 
       user buffer with the cost of more memory usage. If false, FSDP will use
       Dynamic memory allocator, NCCL user buffer won't not enabled, which 
       usually leads to low performance.
    """

    fsdp_all_gather_in_start_param_sync: bool = True
    """
    If True, use all-gather during the initial Megatron-FSDP parameter
    synchronization step. This can increase overlap between the first
    parameter all-gather and computation, helping to better hide the
    initial communication cost. Should be deactivated when using
    full-iteration CG, or partial CG if AG/RS is launched beyond the
    CG capture scope but is waited on during the capture scope.
    """

    outer_dp_sharding_strategy: str = 'no_shard'
    """
    Sharding strategy for outer data parallel group in Hybrid Sharded Data Parallel (HSDP) mode.
    Valid values are 'no_shard', 'optim'. This option is only effective when Hybrid FSDP is enabled.
    """

    expert_outer_dp_sharding_strategy: Optional[str] = None
    """Sharding strategy for the outer expert data-parallel group in MFSDP v2.
    Valid values are ``'no_shard'``, ``'optim'``, ``'optim_grads'``, and
    ``'optim_grads_params'``. None is replaced with
    ``outer_dp_sharding_strategy`` during finalization.
    """

    disable_symmetric_registration: bool = False
    """If true, disable symmetric (window) registration for NCCL userbuffer registration.
      This option will force to use conventional (local) userbuffer registration 
      when nccl_ub is set.
    """

    fsdp_manual_registration: bool = False
    """If true, manually register the FSDP communication buffers to NCCL user buffer.
      This option is only effective when use_megatron_fsdp and nccl_ub is set.
      For symmetric registration with large models, the registration itself can take 
      a significant amount of time. This option minimizes the number of registration calls
      to minimize the registration time.
    """

    delay_wgrad_compute: bool = False
    """Delay the weight gradient computation to improve batch-level communication overlapping"""

    megatron_fsdp_main_params_dtype: Optional[torch.dtype] = torch.float32
    """Data type for the main weight buffer utilized for distributed optimization
      and quantization with Megatron-FSDP. If set to None, the model compute weight
      buffer will take the role of the main weights, or when no sharding is applied,
      the native model weights become the main weights. Defaults to torch.float32.
    """

    megatron_fsdp_main_grads_dtype: Optional[torch.dtype] = None
    """Data type for the main gradient buffer utilized for distributed optimization with
      Megatron-FSDP. If set to None, main gradients will match the dtype of the model
      compute parameters specified by the user model. Defaults to None.
    """

    megatron_fsdp_grad_comm_dtype: Optional[torch.dtype] = None
    """Data type for gradient gather / scatter communications. Can be utilized to reduce
      communication latency, but adds overhead for type-casting and copy operations.
      If using NCCL UBR v2.27+, gradient reduction may be performed in high-precision
      depending on the network domain (NVLink or IB), and can enable mixed-precision
      communication and accumulation, e.g. setting grad_comm_dtype to `BF16` can support
      `FP32` reduction even though we have `BF16` input and output communication buffers.
      If set to None, the `main_grads_dtype` is used. If using HSDP (either DP-Replicate
      or DP-Outer in `outer_dp_sharding_strategy`), `no_shard`, `optim`, or a
      `FixedPoolAllocator` (`fsdp_double_buffer`), allocating `dtype`-custom gradient
      communication buffers (per FSDP group) adds memory overhead. Defaults to None.
      No additional memory is allocated when `grad_comm_dtype == main_grads_dtype`.
    """

    megatron_fsdp_use_decoupled_grad: bool = False
    """If true, Megatron-FSDP's ParamAndGradBuffer uses the precision-aware optimizer
      gradient path (e.g. `decoupled_grad` on optimizer parameters) instead of casting
      main gradients to parameter dtype for `.grad`.
    """

    megatron_fsdp_prefetch_recompute_forward_weights: bool = False
    """If set to True, Megatron-FSDP prefetches rowwise weights needed by activation
      recomputation during backward before prefetching backward transpose weights.
    """

    megatron_fsdp_cache_param_bucket_views: bool = False
    """If set to True, Megatron-FSDP caches parameter bucket views to reduce repeated
      Python-side view setup when attaching module parameters to all-gather buckets.
    """

    megatron_fsdp_cuda_graph_mode: bool = False
    """If set to True, Megatron-FSDP will practice CUDA graph-safe operations, such as
    not dereferencing `param.grad` after the optimizer step to preserve references for
    CUDA graph replay. Can affect memory utilization in some cases, such as when the
    gradient shard is not a view of the Megatron-FSDP sharded gradient buffer, so
    FusedAdam(use_decoupled_grad=True) + megatron_fsdp_use_decoupled_grad=True or
    setting megatron_fsdp_main_params_dtype == megatron_fsdp_main_grads_dtype is
    recommended to avoid casting the gradient to the parameter precision and creating
    a casted-copy of the gradient shard that cannot be dereferenced due to replay.
    """

    megatron_fsdp_enable_fine_grained_param_gather: bool = False
    """If set to True, enables fine-grained parameter gathering for Megatron-FSDP.
      This feature increases the overlap between parameter all-gather and forward computation,
      at the cost of more frequent communication calls.
      For MXFP8, this approach helps save memory during fine-grained activation
      recomputation, because MXFP8 forward and backward passes use different
      parameter representations (rowwise data for forward, colwise data for backward).
      In this mode, only the rowwise parameters of modules involved in recomputation
      will be unsharded.
    """

    megatron_fsdp_padded_shards: bool = True
    """Megatron-FSDP v2 only. If true (default), pad each parameter group so every rank
    gets an equal shard. If false, pack the group without padding and split it into
    generally unequal per-rank shards at row boundaries (32-row block boundaries for
    MXFP8), which saves the padding memory and communication but is incompatible with
    nccl_ub (symmetric memory).
    """

    megatron_fsdp_max_pool_double_buffer: bool = False
    """
    Builds a double buffer maxpool that can be recycled across asymmetric / hybrid
    FSDP units, instead of the symmetrical FixedPoolAllocator that requires exact
    parity between FSDP units, when using fsdp_double_buffer=True. Enables NCCL
    user buffer registration and CUDA graph replay for models with asymmetrical
    FSDP units, such as models with hybrid architectures (e.g. Mamba and MoE).
    """

    hfsdp_param_gather_overlap: bool = False
    """If true, pipeline HFSDP parameter gathers across the DP-Outer and DP-Inner
    communication domains. DP-Inner retains its size-based prefetch policy, while
    DP-Outer is prefetched one additional FSDP unit beyond the DP-Inner frontier.
    Only effective with ``outer_dp_sharding_strategy='optim'``.
    """

    megatron_fsdp_accumulate_main_grad: bool = False
    """If true, Megatron-FSDP (version 1) accumulates every backward use of a parameter into
      the parameter's unsharded gradient bucket. By default a parameter whose gradients are
      sharded (``optim_grads`` / ``optim_grads_params`` over more than one rank) is marked
      ``overwrite_main_grad`` at every unshard, so a fused weight-gradient kernel (Transformer
      Engine ``fuse_wgrad_accumulation``) writes each use's gradient over the bucket and a
      parameter used several times per microbatch, such as the core of a loop model, keeps the
      gradient of its last-computed use only. With this flag the bucket is zeroed on its first
      fetch after each allocation, every use adds into it, and the reduce-scatter sends the sum.
      Single-use parameters get the same gradients. Requires ``use_megatron_fsdp`` with
      ``megatron_fsdp_version=1``.
    """

    megatron_fsdp_reduce_scatter_per_use: bool = False
    """If true, Megatron-FSDP (version 1) reduce-scatters a sharded gradient bucket after every
      backward use of its FSDP unit, adding each use's reduced shard into the sharded fp32 main
      gradient, and frees the unsharded bucket before the next use. In accumulate mode alone a
      parameter used several times per microbatch (a loop core) keeps its unsharded bucket from
      its first backward use to its last; with this flag only the buckets of the units in
      backward (and of the queued reduce-scatters) are alive. Costs one reduce-scatter per use
      instead of one per microbatch (4x for a core run 4 times). The reduction over DP-Outer
      (HSDP / HFSDP) still runs once per step, after the last use in the last microbatch.
      Requires ``megatron_fsdp_accumulate_main_grad`` (every bucket starts at zero), a
      gradient-sharding strategy (``optim_grads`` / ``optim_grads_params``) and no persistent
      communication buffers (``fsdp_double_buffer`` / ``nccl_ub`` /
      ``megatron_fsdp_max_pool_double_buffer``). Every data-parallel rank must run the same
      FSDP units in the same order (a fixed loop depth).
    """

    @property
    def param_sync_via_bucket_group(self) -> bool:
        """Whether DP parameter synchronization is dispatched through DDP bucket groups.

        ``True``:
        ``_ParamAndGradBucketGroup.start_param_sync()`` is the collective entry point. This is
        the standard DistributedOptimizer path. LayerWise also uses it when overlap needs
        bucket-level prefetch, or when MXFP8 reuse needs ``bucket.grad_data`` as the gather
        buffer. With overlap, the current bucket's forward pre-hook waits for its gather and
        dispatches the next bucket's gather before computation starts, allowing communication
        for the next bucket to overlap with the current computation.

        ``False``:
        DDP bucket groups do not launch parameter all-gather. Then either:

        - No gather is needed because every DP rank runs the same optimizer update.
        - Another component performs the gather. With ``LayerWiseDistributedOptimizer``, this
          happens when ``use_layer_wise_param_layout=False``, parameter-gather overlap is disabled,
          and MXFP8 grad-buffer reuse is disabled. Each rank updates only its assigned parameters,
          then the optimizer calls ``allgather_params()`` synchronously after the step.
        """
        if self.use_distributed_optimizer:
            return True

        # When standard DistOpt is disabled, these flags select the legacy LayerWise
        # bucket-group path: forward-scheduled overlap or synchronous grad-buffer reuse.
        return self.overlap_param_gather or self.reuse_grad_buf_for_mxfp8_param_ag

    def finalize(self) -> None:
        """Resolve local defaults after recipe edits and before wrapper construction.

        Training containers first derive optimizer-owned fields. Standalone MCore
        wrappers also call this method; repeated calls preserve resolved settings.
        """
        self._canonicalize()
        self.validate()

    def _canonicalize(self) -> None:
        """Resolve local defaults and aliases after recipe edits."""
        if self.expert_data_parallel_sharding_strategy is None:
            self.expert_data_parallel_sharding_strategy = self.data_parallel_sharding_strategy
        if self.expert_outer_dp_sharding_strategy is None:
            self.expert_outer_dp_sharding_strategy = self.outer_dp_sharding_strategy
        if self.megatron_fsdp_max_pool_double_buffer or self._nccl_ub_requires_buffer_pool():
            # NCCL user buffers and MaxPoolAllocator require persistent buffer pools.
            self.fsdp_double_buffer = True

    def _nccl_ub_requires_buffer_pool(self) -> bool:
        """Whether NCCL user buffers force persistent FSDP buffer pools.

        Megatron-FSDP v2 registers NCCL user buffers through symmetric memory
        instead, so only other configurations need the pools.
        """
        return self.nccl_ub and not (self.use_megatron_fsdp and self.megatron_fsdp_version == 2)

    def validate(self) -> None:
        """Check user settings without mutation, including edits after construction.

        Optimizer-owned buffer policy may still be stale here. Its resolved layout
        is checked by the training container and at DDP wrapper construction.
        Unresolved defaults are checked without requiring canonicalization first.
        """
        if self.expert_large_param_gather and not self.expert_only_grad_reduce_overlap:
            raise ValueError("Large expert gathers require expert-only gradient overlap")
        if self.expert_only_grad_reduce_overlap:
            if not self.overlap_grad_reduce or self.overlap_param_gather:
                raise ValueError(
                    "Expert-only gradient overlap requires overlap_grad_reduce "
                    "and synchronous parameter gathering"
                )
            if (
                self.use_megatron_fsdp
                or self.use_layer_wise_param_layout
                or self.num_distributed_optimizer_instances != 1
                or not self.grad_reduce_in_fp32
                or self.average_in_collective
                or self.reduce_scatter_with_fp32_accumulation
                or self.gtp_remat_reduce_scatter_with_fp32_accumulation
                or self.grad_buffer_offload
            ):
                raise ValueError(
                    "Expert-only gradient overlap requires single-instance compact "
                    "LayerWise DDP with resident FP32 SUM gradients"
                )
            if self.expert_large_param_gather and not self.reuse_grad_buf_for_mxfp8_param_ag:
                raise ValueError("Large expert gathers require the LayerWise grad-buffer arena")
            if self.bucket_size is not None and self.bucket_size <= 0:
                raise ValueError("Expert gradient bucket size must be positive")
        for name in (
            "data_parallel_sharding_strategy",
            "expert_data_parallel_sharding_strategy",
            "outer_dp_sharding_strategy",
            "expert_outer_dp_sharding_strategy",
        ):
            value = getattr(self, name)
            if value is None and name == "expert_data_parallel_sharding_strategy":
                value = self.data_parallel_sharding_strategy
            if value is None and name == "expert_outer_dp_sharding_strategy":
                value = self.outer_dp_sharding_strategy
            if value not in _SHARDING_STRATEGIES:
                raise ValueError(
                    f"{name} must be one of {list(_SHARDING_STRATEGIES)}, got {value!r}."
                )
        if self.use_megatron_fsdp and self.grad_reduce_in_fp32:
            if self.megatron_fsdp_main_grads_dtype != torch.float32:
                raise ValueError(
                    "grad_reduce_in_fp32=True with Megatron-FSDP requires "
                    "megatron_fsdp_main_grads_dtype=torch.float32 for FP32 accumulation. "
                    "The legacy flag does not override MFSDP dtypes. Set this explicitly "
                    "or set grad_reduce_in_fp32=False to use the configured precision policy."
                )
            if self.megatron_fsdp_grad_comm_dtype not in (None, torch.float32):
                raise ValueError(
                    "grad_reduce_in_fp32=True with Megatron-FSDP requires "
                    "megatron_fsdp_grad_comm_dtype=torch.float32 or None "
                    "(inherit the FP32 main-gradient dtype) for FP32 communication. "
                    "The legacy flag does not override MFSDP dtypes. Set this explicitly "
                    "or set grad_reduce_in_fp32=False to use the configured precision policy."
                )
        if self.megatron_fsdp_version not in (1, 2):
            raise ValueError("megatron_fsdp_version must be either 1 or 2")
        if self.overlap_outer_communication:
            if not self.use_megatron_fsdp:
                raise ValueError("overlap_outer_communication requires Megatron-FSDP.")
            if self.megatron_fsdp_version != 2:
                raise ValueError("overlap_outer_communication requires Megatron-FSDP v2.")

        if self.megatron_fsdp_prefetch_recompute_forward_weights:
            assert (
                self.use_megatron_fsdp
            ), "megatron_fsdp_prefetch_recompute_forward_weights requires use_megatron_fsdp."
            assert self.data_parallel_sharding_strategy == "optim_grads_params", (
                "megatron_fsdp_prefetch_recompute_forward_weights is only supported with "
                "data_parallel_sharding_strategy='optim_grads_params'."
            )

        if self.megatron_fsdp_cache_param_bucket_views:
            assert (
                self.use_megatron_fsdp
            ), "megatron_fsdp_cache_param_bucket_views requires use_megatron_fsdp."

        if self.megatron_fsdp_accumulate_main_grad and not (
            self.use_megatron_fsdp and self.megatron_fsdp_version == 1
        ):
            # Only Megatron-FSDP v1 reads the flag; elsewhere it would be ignored silently.
            raise ValueError(
                "megatron_fsdp_accumulate_main_grad requires use_megatron_fsdp with "
                "megatron_fsdp_version=1."
            )

        if self.megatron_fsdp_reduce_scatter_per_use:
            problems = []
            if not (self.use_megatron_fsdp and self.megatron_fsdp_version == 1):
                problems.append("use_megatron_fsdp with megatron_fsdp_version=1")
            if not self.megatron_fsdp_accumulate_main_grad:
                problems.append("megatron_fsdp_accumulate_main_grad")
            if not {
                self.data_parallel_sharding_strategy,
                self.expert_data_parallel_sharding_strategy,
            } & {"optim_grads", "optim_grads_params"}:
                problems.append("a gradient-sharding strategy (optim_grads or optim_grads_params)")
            if self.fsdp_double_buffer or self.nccl_ub or self.megatron_fsdp_max_pool_double_buffer:
                problems.append(
                    "no persistent communication buffers (fsdp_double_buffer / nccl_ub / "
                    "megatron_fsdp_max_pool_double_buffer)"
                )
            if problems:
                raise ValueError(
                    "megatron_fsdp_reduce_scatter_per_use requires " + "; ".join(problems) + "."
                )

        # NCCL user buffers and MaxPoolAllocator force persistent buffer pools in
        # _canonicalize(); evaluate that here without requiring canonicalization first.
        fsdp_double_buffer = (
            self.fsdp_double_buffer
            or self.megatron_fsdp_max_pool_double_buffer
            or self._nccl_ub_requires_buffer_pool()
        )
        if fsdp_double_buffer:
            if self.fsdp_buffer_count < 2:
                raise ValueError(
                    "fsdp_buffer_count must be at least 2 when fsdp_double_buffer is enabled."
                )
        elif self.fsdp_buffer_count != 2:
            raise ValueError(
                "fsdp_buffer_count may only be changed from its default of 2 when "
                "fsdp_double_buffer is enabled."
            )

        if self.nccl_ub and not is_torch_min_version("2.11.0a0"):
            if 'expandable_segments:True' in os.getenv('PYTORCH_CUDA_ALLOC_CONF', '').split(','):
                raise ValueError(
                    "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True is currently not supported "
                    "with nccl_ub due to compatibility issue with torch.cuda.MemPool API."
                )

        if len(self.param_name_patterns_for_fp32_local_accumulation) > 0:
            assert not self.grad_reduce_in_fp32, (
                "Only need to explicitly specify param_name patterns for FP32 local accumulation "
                "if .main_grads aren't already in FP32"
            )

        if self.num_buckets is not None:
            if not self._bucket_size_resolved:
                assert self.bucket_size is None, "Cannot specify both num_buckets and bucket_size"
            assert self.num_buckets > 0, "num_buckets must be greater than 0"

    def resolve_bucket_size(self, *, num_parameters: int, data_parallel_size: int) -> None:
        """Resolve buckets in place after model construction and process-group setup.

        Repeated calls with the same inputs preserve the resolved value. num_buckets,
        when provided, remains authoritative. An explicit or previously resolved
        bucket_size is otherwise retained. Per-chunk bucketing overrides stay local
        to the wrappers and must not overwrite this run-wide setting.
        Re-resolution is supported before wrapper construction, not after buffers exist.
        """
        if self.num_buckets is not None:
            assert self.num_buckets > 0, "num_buckets must be greater than 0"
            if not self._bucket_size_resolved:
                assert self.bucket_size is None, "Cannot specify both num_buckets and bucket_size"
            bucket_size = num_parameters // self.num_buckets
        elif self.bucket_size is None:
            bucket_size = max(40000000, 1000000 * data_parallel_size)
        else:
            bucket_size = self.bucket_size
        self.bucket_size = bucket_size if self.overlap_grad_reduce else None
        self._bucket_size_resolved = True

    def to_cfg_dict(self) -> dict:
        """Include the resolution marker when saving the otherwise public config."""
        return {
            "_target_": f"{type(self).__module__}.{type(self).__qualname__}",
            **{
                key: list(value) if isinstance(value, tuple) else value
                for key, value in asdict(self).items()
            },
        }
