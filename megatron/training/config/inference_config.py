# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Declarative configuration dataclass for Megatron inference entry points.

This module defines :class:`InferenceSetupConfig`, the inference counterpart to the
training-oriented config dataclasses (e.g. ``TrainingConfig``, ``OptimizerConfig``). It
holds the inference-specific knobs that today live as loose ``args.<attr>`` values
produced by ``_add_inference_args`` in ``megatron.training.arguments``. Field names mirror
the corresponding argparse ``dest`` names one-to-one, so an ``InferenceSetupConfig`` can be
built directly from an ``argparse.Namespace`` via ``_default_config_from_args``.

Layering note
-------------
``InferenceSetupConfig`` is the *declarative, serializable* layer (primitives/strings, safe
to YAML-serialize, built from args before the model or distributed groups exist). It is the
counterpart to ``megatron.training.models.GPTModelConfig``.

The *runtime engine* config consumed by the inference context/engine is
``megatron.core.inference.config.InferenceConfig`` -- it holds rich runtime objects
(``ProcessGroupCollection``, ``MambaInferenceStateConfig``, ``torch.dtype``, a wandb module)
and can only be built once the model and process groups exist.

Use :meth:`InferenceSetupConfig.to_inference_config` to produce the runtime engine config
from this declarative config plus the runtime artifacts. This mirrors the
``GPTModelConfig -> TransformerConfig`` relationship.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Optional

if TYPE_CHECKING:
    from megatron.core.inference.config import InferenceConfig
    from megatron.core.transformer.module import MegatronModule


@dataclass(kw_only=True)
class InferenceSetupConfig:
    """Declarative configuration settings for inference engines and the dynamic context.

    These fields correspond to the ``inference`` argument group defined by
    ``_add_inference_args`` in ``megatron/training/arguments.py``. They cover both
    the static and dynamic inference engines, the KV-cache memory buffer, CUDA graph
    capture during decode, prefix caching, and inference-time logging.

    This is the serializable, args-shaped layer. The runtime engine config consumed by
    the inference context/engine is ``megatron.core.inference.config.InferenceConfig``;
    build it via :meth:`to_inference_config`.
    """

    # ---------------- General inference settings ----------------

    inference_batch_times_seqlen_threshold: int = -1
    """If (batch-size * sequence-length) is smaller than this threshold then batches will not be
    split up for pipelining. Requires setting --pipeline-model-parallel-size > 1. Setting this to
    -1 indicates that batch pipelining is not used."""

    max_tokens_to_oom: int = 12000
    """Maximum number of tokens during inference (# in prompt + # to generate). Allows us to throw
    an error before OOM crashes server."""

    output_bert_embeddings: bool = False
    """Output Bert embeddings (via mean pooling) from model, rather than its binary head output or
    entire hidden batch."""

    bert_embedder_type: Literal["megatron", "huggingface"] = "megatron"
    """Select either Megatron or Huggingface as the Bert embedder."""

    cuda_graph_modules: list[str] = field(default_factory=list)
    """Selects capture coverage within per-layer CUDA graphs (local and transformer_engine
    implementations). An empty list means capturing the whole Transformer layer."""

    use_legacy_static_engine: bool = False
    """Use legacy static engine. (Current static engine uses dynamic engine under the hood.)"""

    inference_max_requests: int = 8
    """Maximum number of requests for inference."""

    inference_max_seq_length: int = 2560
    """Maximum sequence length expected for inference (prefill + decode)."""

    # ---------------- Dynamic batching ----------------

    inference_dynamic_batching: bool = False
    """Enable dynamic batching mode."""

    inference_dynamic_batching_buffer_size_gb: float = 40.0
    """On-GPU portion of the shared KV cache block pool. The total amount of memory allocated for
    the KV cache (CPU + GPU memory) depends on the value set for the unified virtual memory (UVM)
    level (via inference_dynamic_batching_unified_memory_level)."""

    inference_dynamic_batching_paused_buffer_size_gb: float | None = None
    """Memory used to derive the paused-request block retention budget. This does not reserve blocks
    from active requests: active requests may use the entire shared pool of usable KV cache blocks.
    Under allocation pressure, paused requests retain blocks only within this budget and excess
    paused requests may be evicted."""

    inference_dynamic_batching_mamba_memory_ratio: float | None = None
    """Percentage of memory buffer to allocate for Mamba states. If not specified, allocates Mamba
    state tensors for each KV cache block. Only used for hybrid models."""

    inference_dynamic_batching_block_size: int = 256
    """KV cache block size. It should be a multiple of 256."""

    inference_dynamic_batching_max_requests: int | None = None
    """Override the inference context's `max_requests`. By default, `max_requests` is set to the
    number of blocks in the context's memory buffer."""

    inference_dynamic_batching_max_tokens: int | None = None
    """Override the inference context's default `max_tokens`."""

    inference_dynamic_batching_num_cuda_graphs: int = 16
    """Maximum number of cuda graphs to capture, where the cuda graph batch sizes range from 1 to
    `max_requests`. The user can also pass -1, in which case we automatically determine the number
    of graphs to capture based on the `max_requests`."""

    inference_dynamic_batching_track_paused_request_events: bool = False
    """Track paused request ids by adding 'paused' events to each request's event history. This has
    a very minor impact on latency."""

    inference_dynamic_batching_track_generated_token_events: bool = False
    """Track per-token events with timestamps for each generated token. When enabled, each generated
    token creates a GENERATED_TOKEN event with a timestamp, useful for per-token latency analysis."""

    inference_dynamic_batching_unified_memory_level: Literal[0, 1] = 0
    """Set unified memory usage within the dynamic inference context. The levels are: 0) no unified
    memory, 1) allocate `memory_buffer` in unified memory."""

    kv_cache_management_mode: Literal["persist", "offload", "recompute"] = "persist"
    """What the engine does with the KV cache (and Mamba states) while it is suspended:
    persist keeps it on GPU, offload moves it to CPU and restores it on resume,
    recompute frees it and recomputes it on resume."""

    static_kv_memory_pointers: bool = False
    """Keep the KV cache at fixed device addresses across suspend/resume, so CUDA graphs that
    reference it stay valid and are not recaptured."""

    inference_dynamic_batching_cuda_graph_mixed_prefill_count: int = 16
    """Number of mixed prefill requests to capture in a cuda graph."""

    inference_dynamic_batching_cuda_graph_sizing_distribution: Literal[
        "exponential", "linear", "hybrid"
    ] = "hybrid"
    """Spacing of CUDA graph token counts. "exponential" (default) halves from cuda_graph_max_tokens
    down to tp_size, giving a log-spaced distribution with bounded relative padding. "linear" uses
    varying linear strides across the range."""

    inference_dynamic_batching_dsa_backend: Literal["triton", "flashinfer"] = "triton"
    """Kernels for DSA-over-GQA attention in dynamic batching, for decode, prefill and mixed steps
    (CUDA-graph safe): "triton" (Megatron's Triton/Gluon kernels; KV blocks a multiple of 128
    tokens) or "flashinfer" (FlashInfer's DSA kernels and FA4)."""

    inference_dynamic_batching_dsa_indexer_key_dtype: Literal["bf16", "nvfp4"] = "bf16"
    """Format of the DSA-over-GQA index-key cache in dynamic batching: "bf16", or "nvfp4" (keys
    and queries quantized to NVFP4 at cache-write time and scored in NVFP4; needs the
    "flashinfer" DSA backend)."""

    inference_dsa_kv_offload: bool = False
    """DSA K/V cache in host memory with GPU hot buffers (see InferenceConfig.dsa_kv_offload)."""

    inference_dsa_kv_offload_host_gb: Optional[float] = None
    """Host K/V pool (GB per GPU); None: auto-sized from the NUMA node's available memory."""

    inference_dsa_kv_offload_hot_slots: Optional[int] = None
    """Requests that can hold hot buffers at once (None: max requests)."""

    inference_dsa_kv_offload_hot_multiplier: int = 4
    """Hot-buffer rows per (request, layer) as a multiple of top-k."""

    inference_dsa_kv_offload_hot_multiplier_first: int = 8
    """Hot-buffer multiple of the first inference_dsa_kv_offload_first_layers layers."""

    inference_dsa_kv_offload_first_layers: int = 2
    """Attention layers that take the first-layer multiple."""

    inference_dsa_kv_offload_stage_tokens: Optional[int] = None
    """Rows of the HBM prefill staging area (None: derived)."""

    inference_dsa_kv_offload_gather_sms: int = 16
    """Programs of the offload gather and staging copies."""

    inference_dsa_kv_offload_max_misses: Optional[int] = None
    """Most misses filled per (request, layer) and forward (None: all)."""

    inference_dsa_kv_offload_side_stream_sms: int = 0
    """0: same stream; >0: green-context side stream of that many SMs; -1: priority side stream."""

    inference_dsa_kv_offload_keep_host_pool_on_suspend: bool = False
    """Keep the host pool across a recompute-mode suspend."""

    inference_dynamic_batching_sampling_backend: Literal["torch", "flashinfer"] = "flashinfer"
    """Which sampling kernels to use during inference. Defaults to "flashinfer" and falls back to
    "torch" with a warning if the flashinfer package is not installed."""

    offset_sampling_seed_by_dp_rank: bool = True
    """Offset the inference sampling seed by the data-parallel rank so each DP rank gets a unique
    generation seed. Disable with --use-same-sampling-seed-across-dp-ranks. Also forced off when
    --deterministic-mode is enabled."""

    inference_dynamic_batching_async_sched_mode: Literal["async", "legacy"] = "async"
    """Async scheduling mode for dynamic batching. "async" (default) overlaps asynchronous
    scheduling phases by reordering them to prepare-before-resolve. Select "legacy" to disable
    async scheduling and use the resolve-before-prepare path."""

    inference_gc_mode: Literal["default", "defer_full"] = "defer_full"
    """Python garbage collection policy while the inference engine serves requests. `default`
    leaves automatic collection unchanged. `defer_full` keeps collecting young objects and defers
    full collections until the engine is idle, suspended or shut down. Defaults to `defer_full`."""

    inference_dynamic_batching_logprobs_mode: Literal["raw_logprobs", "processed_logprobs"] = (
        "raw_logprobs"
    )
    """How returned inference log-probs are computed engine-wide. "raw_logprobs" (default) uses the
    unmodified model logits; "processed_logprobs" applies temperature and top-k/top-p to
    sampled-token and top-N log-probs. Prompt log-probs, including prompt top-N, are always
    raw."""

    # ---------------- CUDA graphs ----------------

    decode_only_cuda_graphs: bool = False
    """Only use cuda graphs for decode-only steps, not prefill and mixed steps."""

    inference_cuda_graph_all_prefills: bool = False
    """Extend prefill/mixed CUDA graph capture up to `max_tokens`. By default, all graphs are
    limited by the decode limit of `max_requests * (num_speculative_tokens + 1)`."""

    inference_cuda_graph_max_tokens: int = 512
    """Token ceiling for the largest captured prefill/mixed CUDA graph (default: 512)."""

    # ---------------- Chunked prefill / speculation ----------------

    enable_chunked_prefill: bool = False
    """Enable chunked prefill (disabled by default)."""

    num_speculative_tokens: int = 0
    """Number of speculative tokens generated during decode."""

    mamba_replay_ssm: bool = False
    """For Mamba speculative decoding: enable ReplaySSM state management — checkpoint SSM state +
    ring buffer of cached inputs, output-only decode, flush-on-buffer-full, and pointer-move
    rollback. Requires a per-head scalar A (Mamba-2 / TIE_HDIM). Mirrors `--mamba-replay-ssm`."""

    mamba_replay_buffer_len: int = 16
    """ReplaySSM committed-history buffer length B (tokens); logical flush threshold is
    B + (1 + num_speculative_tokens). Mirrors `--mamba-replay-buffer-len`."""

    # ---------------- Prefix caching ----------------

    inference_dynamic_batching_enable_prefix_caching: bool = False
    """Enable/disable prefix caching for dynamic batching inference. When disabled, KV cache blocks
    cannot be shared between requests with identical prompt prefixes."""

    inference_dynamic_batching_prefix_caching_eviction_policy: Literal["ref_zero", "lru"] = "lru"
    """Eviction policy for prefix caching blocks. "ref_zero" immediately returns blocks to
    the free pool when ref_count hits 0. "lru" keeps blocks cached and evicts via LRU only when
    space is needed."""

    inference_dynamic_batching_prefix_caching_coordinator_policy: Literal[
        "longest_prefix", "first_prefix_block", "load_balanced"
    ] = "longest_prefix"
    """Coordinator routing policy for prefix caching. "load_balanced" routes to the rank
    with the fewest in-flight requests, ignoring prefix affinity. "first_prefix_block" routes based
    on the first block hash only. "longest_prefix" (the default) routes to the rank with the longest matching
    prefix. "first_prefix_block" and "longest_prefix" both combine prefix affinity with load
    balancing and fall back to load-balanced routing when prefix caching is disabled or no prefix
    match exists."""

    inference_dynamic_batching_prefix_caching_routing_alpha: float = 1.0
    """How hard to penalise load when routing on prefix affinity:
    score = cache_score - alpha * relative_load, where relative_load is a rank's in-flight count
    measured against the fleet mean. 0 is pure prefix affinity; higher values divert to idle ranks
    more readily as the fleet becomes lopsided. Dimensionless and not capped at 1."""

    inference_dynamic_batching_prefix_cache_ttl_seconds: float = 300.0
    """How long the coordinator assumes an engine still holds a block it routed there. It never
    observes evictions, so entries untouched for this long are dropped rather than kept forever."""

    inference_dynamic_batching_media_cache_coordinator_policy: Literal[
        "affinity", "load_balanced"
    ] = "affinity"
    """Coordinator routing policy for media caching."""

    inference_dynamic_batching_media_cache_routing_weight: float = 1.0
    """Media-cache hit weight in equivalent compact-prompt blocks."""

    inference_dynamic_batching_vision_embedding_cache_max_bytes: int = 0
    """Maximum GPU bytes retained per engine for reusable vision embeddings."""

    inference_dynamic_batching_prefix_caching_mamba_gb: float | None = None
    """GPU memory budget (in GB) for the Mamba state cache used by prefix caching on hybrid models.
    When set, Mamba states at block boundaries are cached for reuse."""

    # ---------------- Logging ----------------

    inference_logging_step_interval: int = 0
    """Step interval for logging inference metrics. Default to 0 to disable inference logging."""

    inference_text_gen_server_logging: bool = False
    """Enable per-request logging in the inference text generation server."""

    inference_wandb_logging: bool = False
    """Enable inference wandb logging."""

    # ---------------- Coordinator / distributed ----------------

    inference_coordinator_port: int | None = None
    """This port will be used to setup the inference coordinator on node-0."""

    inference_use_synchronous_zmq_collectives: bool = False
    """Use synchronous ZMQ collectives for inference. Helps in reducing performance variability for
    MoEs."""

    inference_shards: str | None = None
    """Partition the world using comma-separated ``key=value`` fields per shard, with
    shards separated by ``+`` or ``;``. Keys are ``tp``, ``pp``, ``ep``, ``expt_tp``,
    ``dp``, ``cp`` (currently only 1), and ``role``. For example,
    ``tp=2,role=prefill+tp=1,dp=2,role=decode`` uses four ranks: one TP=2 prefill
    engine and two TP=1 decode engines. Shard sizes (``tp * pp * dp``) must sum to
    the world size. Native disaggregation requires every shard to declare a role,
    both prefill and decode roles to be present, and prefix caching to be enabled.
    See "Disaggregated Prefill and Decode" in ``docs/mcore-inference-user-guide.md``
    for a frontend launch example."""

    disagg_kv_transport_backend: Literal["nixl", "nccl"] = "nixl"
    """Backend for native disaggregated KV and recurrent-state transfers."""

    # ---------------- Mamba inference state dtypes ----------------
    # NOTE: These are provided on the CLI as strings ("bf16"/"fp16"/"fp32") but are mapped to the
    # corresponding torch dtype during argument validation (see validate_args in arguments.py).

    mamba_inference_conv_states_dtype: Literal["bf16", "fp16", "fp32"] = "bf16"
    """Dtype for the Mamba inference conv states tensor."""

    mamba_inference_ssm_states_dtype: Literal["bf16", "fp16", "fp32"] = "bf16"
    """Dtype for the Mamba inference SSM states tensor."""

    # ---------------- Log-prob and RoPE knobs from _add_inference_args ----------------

    return_log_probs: bool = False
    """Return the log probabilities of the final output tokens. Mirrors ``--return-log-probs``.
    Controls ``materialize_only_last_token_logits`` (the engine must materialize all logits when
    log probs are requested, unless ``skip_prompt_log_probs`` is also True)."""

    skip_prompt_log_probs: bool = False
    """Skip prompt log probs. Mirrors ``--skip-prompt-log-probs``. When True, only the last
    token's logits are needed even if ``return_log_probs`` is True, so
    ``materialize_only_last_token_logits`` stays True."""

    use_flashinfer_fused_rope: bool = False
    """Use flashinfer's fused rope implementation. Mirrors ``--use-flashinfer-fused-rope``."""

    inference_dynamic_batching_allow_stale_multimodal_embeddings: bool = False
    """Allow request-local and cached multimodal embeddings across weight-change boundaries."""

    require_gpu_local_cpu_affinity: bool | None = None
    """Check that inference ranks are bound to GPU-local CPUs. None enables it on Grace
    (aarch64) hosts only. Disable with --no-require-gpu-local-cpu-affinity."""

    inference_shortcut_moe_overlap: bool = False
    """Overlap Shortcut MoE routing, experts and communication during dynamic inference."""

    def validate(self) -> None:
        """Check inference setup settings before an engine is built from them."""
        if self.inference_shortcut_moe_overlap:
            if not self.inference_dynamic_batching or self.use_legacy_static_engine:
                raise ValueError(
                    "Shortcut MoE overlap requires dynamic batching without the legacy static engine"
                )
            if self.num_speculative_tokens:
                raise ValueError(
                    "Shortcut MoE overlap with speculative decoding requires further testing"
                )

        mode = self.kv_cache_management_mode
        static_pointers = self.static_kv_memory_pointers
        uvm = self.inference_dynamic_batching_unified_memory_level > 0
        if mode == "offload":
            # Recapturing CUDA graphs runs dummy forward passes that corrupt the preserved KV data.
            if not static_pointers:
                raise ValueError(
                    "--inference-kv-cache-management-mode=offload requires "
                    "--inference-static-kv-memory-pointers"
                )
            # UVM keeps the buffer resident across the switch; there is nothing to offload.
            if uvm:
                raise ValueError(
                    "--inference-kv-cache-management-mode=offload is incompatible with UVM"
                )
        if static_pointers and mode != "persist" and not uvm:
            # Fixed addresses for a cache that leaves GPU memory need a backing mechanism.
            try:
                import torch_memory_saver  # noqa: F401
            except ImportError:
                raise ValueError(
                    "Static KV memory pointers require UVM or torch_memory_saver when the KV cache "
                    "does not persist. Use --inference-kv-cache-management-mode=persist, "
                    "--inference-dynamic-batching-unified-memory-level 1, or install "
                    "torch_memory_saver."
                ) from None

    def to_inference_config(
        self,
        model: "MegatronModule",
        *,
        pg_collection: Any = None,
        metrics_writer: Any = None,
        verbose: bool = True,
    ) -> "InferenceConfig":
        """Build the runtime ``megatron.core.inference.config.InferenceConfig`` from this config.

        This is the bridge from the declarative inference settings to the runtime engine
        config consumed by the dynamic inference context/engine. It supplies the fields that
        depend on the built model (max sequence length, Mamba state config, process groups,
        whether CUDA graphs are captured at all) and the runtime metrics writer; every policy
        value comes from this config, which is validated first.

        Args:
            model: The (possibly wrapped) model to run inference with. Used to derive the
                effective max sequence length, the Mamba inference state config, the CUDA-graph
                scope, and the process group collection when ``pg_collection`` is not provided.
            pg_collection: Process groups for distributed execution. Defaults to the
                model's ``pg_collection`` attribute when None.
            metrics_writer: Optional wandb module for inference metric logging.
            verbose: Whether the context logs detailed configuration at initialization.

        Returns:
            A fully-populated runtime ``InferenceConfig``.
        """
        from megatron.core.inference.config import (
            AsyncScheduleMode,
            CudaGraphSizingDistribution,
            InferenceConfig,
            KVCacheManagementMode,
            MambaInferenceStateConfig,
            MediaCacheCoordinatorPolicy,
            PrefixCachingCoordinatorPolicy,
            PrefixCachingEvictionPolicy,
            mtp_layer_types_from_model,
        )
        from megatron.core.inference.shards_spec import spec_declares_disaggregation
        from megatron.core.transformer.enums import InferenceCudaGraphScope
        from megatron.core.utils import get_attr_wrapped_model

        self.validate()

        model_config = get_attr_wrapped_model(model, "config")
        enable_cuda_graphs = model_config.inference_cuda_graph_scope != InferenceCudaGraphScope.none

        # Effective max sequence length depends on the model's position embedding type.
        position_embedding_type = get_attr_wrapped_model(model, "position_embedding_type")
        model_max_seq_len = get_attr_wrapped_model(model, "max_sequence_length")
        inf_max_seq_len = self.inference_max_seq_length
        max_batch_size = self.inference_dynamic_batching_max_requests

        if position_embedding_type == "learned_absolute":
            # The context's max_sequence_length must not exceed the model's, otherwise the
            # context's position_ids index past the position embedding table.
            if inf_max_seq_len:
                max_sequence_length = min(model_max_seq_len, inf_max_seq_len)
            else:
                max_sequence_length = model_max_seq_len
            assert max_batch_size is None or max_batch_size <= model_max_seq_len
        else:
            max_sequence_length = inf_max_seq_len
        if max_batch_size is not None:
            max_sequence_length = max(max_sequence_length, max_batch_size)

        mamba_inference_state_config = MambaInferenceStateConfig.from_model(
            model,
            conv_states_dtype=self.mamba_inference_conv_states_dtype,
            ssm_states_dtype=self.mamba_inference_ssm_states_dtype,
        )
        if pg_collection is None:
            pg_collection = get_attr_wrapped_model(model, "pg_collection")

        return InferenceConfig(
            inference_shortcut_moe_overlap=self.inference_shortcut_moe_overlap,
            verbose=verbose,
            block_size_tokens=self.inference_dynamic_batching_block_size,
            buffer_size_gb=self.inference_dynamic_batching_buffer_size_gb,
            paused_buffer_size_gb=self.inference_dynamic_batching_paused_buffer_size_gb,
            mamba_memory_ratio=self.inference_dynamic_batching_mamba_memory_ratio,
            num_cuda_graphs=(
                self.inference_dynamic_batching_num_cuda_graphs if enable_cuda_graphs else None
            ),
            max_requests=self.inference_dynamic_batching_max_requests,
            max_tokens=self.inference_dynamic_batching_max_tokens,
            unified_memory_level=self.inference_dynamic_batching_unified_memory_level,
            kv_cache_management_mode=KVCacheManagementMode(self.kv_cache_management_mode),
            cuda_graph_mixed_prefill_count=(
                self.inference_dynamic_batching_cuda_graph_mixed_prefill_count
            ),
            cuda_graph_sizing_distribution=CudaGraphSizingDistribution(
                self.inference_dynamic_batching_cuda_graph_sizing_distribution
            ),
            use_cuda_graphs_for_non_decode_steps=not self.decode_only_cuda_graphs,
            cuda_graph_all_prefills=self.inference_cuda_graph_all_prefills,
            cuda_graph_max_tokens=self.inference_cuda_graph_max_tokens,
            static_kv_memory_pointers=self.static_kv_memory_pointers,
            max_sequence_length=max_sequence_length,
            mamba_inference_state_config=mamba_inference_state_config,
            mtp_layer_type_list=mtp_layer_types_from_model(model),
            pg_collection=pg_collection,
            use_flashinfer_fused_rope=self.use_flashinfer_fused_rope,
            materialize_only_last_token_logits=(
                not (self.return_log_probs and not self.skip_prompt_log_probs)
            ),
            track_generated_token_events=(
                self.inference_dynamic_batching_track_generated_token_events
            ),
            track_paused_request_events=self.inference_dynamic_batching_track_paused_request_events,
            enable_chunked_prefill=self.enable_chunked_prefill,
            enable_prefix_caching=self.inference_dynamic_batching_enable_prefix_caching,
            prefix_caching_eviction_policy=PrefixCachingEvictionPolicy(
                self.inference_dynamic_batching_prefix_caching_eviction_policy
            ),
            prefix_caching_coordinator_policy=PrefixCachingCoordinatorPolicy(
                self.inference_dynamic_batching_prefix_caching_coordinator_policy
            ),
            prefix_caching_routing_alpha=self.inference_dynamic_batching_prefix_caching_routing_alpha,
            prefix_cache_ttl_seconds=self.inference_dynamic_batching_prefix_cache_ttl_seconds,
            media_cache_coordinator_policy=MediaCacheCoordinatorPolicy(
                self.inference_dynamic_batching_media_cache_coordinator_policy
            ),
            media_cache_routing_weight=self.inference_dynamic_batching_media_cache_routing_weight,
            vision_embedding_cache_max_bytes=(
                self.inference_dynamic_batching_vision_embedding_cache_max_bytes
            ),
            allow_stale_multimodal_embeddings=(
                self.inference_dynamic_batching_allow_stale_multimodal_embeddings
            ),
            require_gpu_local_cpu_affinity=self.require_gpu_local_cpu_affinity,
            prefix_caching_mamba_gb=self.inference_dynamic_batching_prefix_caching_mamba_gb,
            disaggregation_shards=(
                self.inference_shards
                if spec_declares_disaggregation(self.inference_shards)
                else None
            ),
            kv_transport_backend=self.disagg_kv_transport_backend,
            metrics_writer=metrics_writer,
            logging_step_interval=self.inference_logging_step_interval,
            num_speculative_tokens=self.num_speculative_tokens,
            mamba_replay_ssm=self.mamba_replay_ssm,
            mamba_replay_buffer_len=self.mamba_replay_buffer_len,
            use_synchronous_zmq_collectives=self.inference_use_synchronous_zmq_collectives,
            dsa_backend=self.inference_dynamic_batching_dsa_backend,
            dsa_indexer_key_dtype=self.inference_dynamic_batching_dsa_indexer_key_dtype,
            sampling_backend=self.inference_dynamic_batching_sampling_backend,
            dsa_kv_offload=self.inference_dsa_kv_offload,
            dsa_kv_offload_host_gb=self.inference_dsa_kv_offload_host_gb,
            dsa_kv_offload_hot_slots=self.inference_dsa_kv_offload_hot_slots,
            dsa_kv_offload_hot_multiplier=self.inference_dsa_kv_offload_hot_multiplier,
            dsa_kv_offload_hot_multiplier_first=self.inference_dsa_kv_offload_hot_multiplier_first,
            dsa_kv_offload_first_layers=self.inference_dsa_kv_offload_first_layers,
            dsa_kv_offload_stage_tokens=self.inference_dsa_kv_offload_stage_tokens,
            dsa_kv_offload_gather_sms=self.inference_dsa_kv_offload_gather_sms,
            dsa_kv_offload_max_misses=self.inference_dsa_kv_offload_max_misses,
            dsa_kv_offload_side_stream_sms=self.inference_dsa_kv_offload_side_stream_sms,
            dsa_kv_offload_keep_host_pool_on_suspend=(
                self.inference_dsa_kv_offload_keep_host_pool_on_suspend
            ),
            offset_sampling_seed_by_dp_rank=self.offset_sampling_seed_by_dp_rank,
            async_sched_mode=AsyncScheduleMode(self.inference_dynamic_batching_async_sched_mode),
            logprobs_mode=self.inference_dynamic_batching_logprobs_mode,
            gc_mode=self.inference_gc_mode,
        )
