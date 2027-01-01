# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import logging
import math
import operator
import warnings
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch  # type: ignore
import torch.nn.functional as F  # type: ignore
from torch import Tensor  # type: ignore

from megatron.core import parallel_state
from megatron.core.inference.batch_dimensions_utils import TOKEN_ROUNDER as _TOKEN_ROUNDER
from megatron.core.inference.batch_dimensions_utils import (
    CUDAGraphBatchDimensionBuilder,
    InferenceBatchDimensions,
)
from megatron.core.inference.config import AsyncScheduleMode, InferenceConfig, KVCacheManagementMode
from megatron.core.inference.disaggregation.transfer_memory import create_transfer_mem_pool
from megatron.core.inference.inference_request import DynamicInferenceRequest
from megatron.core.inference.moe import InferenceGroupedGemmBackend
from megatron.core.inference.moe.vllm_fused_moe import VllmFusedMoeBuffers
from megatron.core.inference.sampling.base import Sampling
from megatron.core.inference.sampling_params import SamplingParams, is_no_op_top_k, is_no_op_top_p
from megatron.core.inference.symmetric_memory import SymmetricMemoryManager
from megatron.core.inference.unified_memory import (
    UnifiedMemoryUnsupportedError,
    create_unified_mempool,
)
from megatron.core.inference.utils import device_memory_summary, tensor_swap
from megatron.core.models.common.embeddings.rope_utils import apply_rotary_pos_emb
from megatron.core.models.hybrid.hybrid_layer_allocation import Symbols
from megatron.core.ssm.ops.gdp.metadata import max_gdp_chunk_counts
from megatron.core.transformer import MLATransformerConfig, TransformerConfig
from megatron.core.transformer.moe.token_dispatcher_inference import (
    InferenceAllGatherDispatcherBase,
    NCCLAllGatherDispatcher,
    NVLSAllGatherVDispatcher,
)
from megatron.core.utils import deprecate_args
from megatron.core.utils import divide as core_divide
from megatron.core.utils import get_pg_rank, get_pg_size, internal_api

from .attention_context.dsa_flashinfer_metadata import FlashInferDSAMetadata
from .attention_context.dsa_metadata import DSAMetadata
from .attention_context.mamba_metadata import (
    MAX_INTERMEDIATE_OFFSETS_PER_REQUEST,
    MambaMetadata,
    PrefixCachedMambaMetadata,
)
from .attention_context.mha_metadata import GraphedMHAMetadata, NonGraphedMHAMetadata
from .base_context import BaseInferenceContext
from .gpu_view import ContextGPUView
from .kv_block_allocator import MAX_CACHED_PROMPT_TOP_N_LOGPROBS, KVBlockAllocator
from .mamba_replay_metadata import MambaReplayMetadata
from .mamba_slot_allocator import MambaSlotAllocator
from .mtp_context_mixin import MTPContextMixin
from .prefix_cache_block_state import PrefixCacheBlockState
from .prefix_cache_registry import PrefixCacheRegistry
from .routing_metadata import RoutingMetadata
from .zero_padding_rows_kernel import zero_padding_rows

# These callbacks are currently consumed only by the Dynamo frontend.
KVEventListener = Callable[[str, dict[str, Any]], None]

try:
    from .fused_kv_append_kernel import triton_append_key_value_cache
except ImportError:
    triton_append_key_value_cache = None

try:
    import flashinfer  # type: ignore # pylint: disable=unused-import

    HAVE_FLASHINFER = True
except ImportError:
    HAVE_FLASHINFER = False

try:
    from torch_memory_saver import torch_memory_saver

    torch_memory_saver.hook_mode = "torch"
    HAVE_TORCH_MEMORY_SAVER = True
except ImportError:
    HAVE_TORCH_MEMORY_SAVER = False

DEPRECATED_ARGS = [
    "params_dtype",
    "num_layers",
    "kv_channels",
    "num_attention_heads",
    "max_sequence_length",
    "buffer_size_gb",
    "paused_buffer_size_gb",
    "max_requests",
    "max_tokens",
    "block_size_tokens",
    "tensor_model_parallel_size",
    "pipeline_model_parallel_size",
    "pg_collection",
    "cache_mla_latent",
    "kv_lora_rank",
    "qk_pos_emb_head_dim",
    "num_cuda_graphs",
    "materialize_only_last_token_logits",
    "mamba_inference_state_config",
    "use_cuda_graphs_for_non_decode_steps",
    "use_flashinfer_fused_rope",
    "unified_memory_level",
    "cuda_graph_max_tokens",
    "cuda_graph_mixed_prefill_count",
    "metrics_writer",
    "request_metadata_types",
    "persist_cuda_graphs",
    "offload_kv_cache",
]


class ContextOverflowError(Exception):
    """Base exception for when a new request does not fit.

    Args:
        is_transient (bool): Flag marking whether error is transient (i.e., may
            work if we try again, but fails due to the current context state), or
            permanent (i.e., request will never fit in this context).
    """

    def __init__(
        self, request_id: Optional[int], message: Optional[str] = None, *, is_transient: bool = True
    ):
        request_str = '--' if request_id is None else str(request_id)
        _message = "" if message is None else f" | {message}"
        super().__init__(f"request {request_str}{_message}")
        self.request_id = request_id
        self.message = message
        self.is_transient = is_transient


class RequestOverflowError(ContextOverflowError):
    """Adding request would overflow max request count."""

    pass


class TokenOverflowError(ContextOverflowError):
    """Adding request would overflow max token count."""

    pass


class MaxSequenceLengthOverflowError(ContextOverflowError):
    """Adding request would overflow max sequence length."""

    def __init__(self, request_id, message: Optional[str] = None):
        super().__init__(request_id, message=message, is_transient=False)


class PromptPreparationError(ContextOverflowError):
    """An external prompt preparer could not build the admitted prompt."""

    def __init__(self, request_id, message: Optional[str] = None):
        super().__init__(request_id, message=message, is_transient=False)


class BlockOverflowError(ContextOverflowError):
    """Adding request would overflow available memory blocks."""

    pass


class ActiveRequestCountOverflowError(ContextOverflowError):
    '''Used when `initialize_attention_state()` is called with
    `num_warmup_requests > max_requests.'''

    def __init__(self, max_request_count, active_request_count):
        assert active_request_count > max_request_count
        super().__init__(
            None,
            "active_request_count (%d) > max_request_count (%d)."
            % (active_request_count, max_request_count),
        )


class TensorStateDeallocatedError(ContextOverflowError):
    """Context's tensor state is currently deallocated, such as when the engine
    has been suspended."""

    pass


class ContextErrorFactory:
    """Factory class for serializing/deserializing context errors."""

    @classmethod
    def serialize(cls, error: ContextOverflowError) -> dict:
        """Serialize error.

        Args:
            error (ContextOverflowError): Error.

        Returns:
            (dict) Serialized error data.
        """
        assert isinstance(error, ContextOverflowError)
        return {
            "type": type(error).__name__,
            "request_id": error.request_id,
            "message": error.message,
            "is_transient": error.is_transient,
        }

    @classmethod
    def deserialize(cls, obj: dict) -> ContextOverflowError:
        """Deserialize error.

        Args:
            obj (dict): Serialized error data.

        Returns:
            (ContextOverflowError) Deserialized error.
        """
        error_cls = {
            "ContextOverflowError": ContextOverflowError,
            "RequestOverflowError": RequestOverflowError,
            "TokenOverflowError": TokenOverflowError,
            "MaxSequenceLengthOverflowError": MaxSequenceLengthOverflowError,
            "PromptPreparationError": PromptPreparationError,
            "BlockOverflowError": BlockOverflowError,
            "ActiveRequestCountOverflowError": ActiveRequestCountOverflowError,
        }[obj["type"]]
        error = ContextOverflowError(**{k: v for k, v in obj.items() if k != "type"})
        error.__class__ = error_cls  # todo (@lmcafee): better/safer alternative?
        return error


def get_mem_size_str(n_bytes: int) -> str:
    """Convert number of bytes to human-readable string."""
    if n_bytes == 0:
        return "0 bytes"
    for exp, suffix in ((4, "TB"), (3, "GB"), (2, "MB"), (3, "KB"), (0, "bytes")):
        nquery = int(1024**exp)
        if round(n_bytes / nquery) >= 1:
            return "%.3g %s" % (n_bytes / nquery, suffix)
    raise Exception(f"something went wrong, n_bytes={n_bytes}.")


@dataclass
class PrefixMatch:
    """What `_compute_prefix_match` decided for one request chunk.

    Args:
        matched_block_ids (list): Cached blocks this chunk will inherit, in prefix order.
        num_blocks_from_pool (int): Blocks that must still be drawn from the free pool.
        already_allocated_blocks (int): Blocks the request owns from earlier chunks.
        overall_required_blocks (int): Blocks the request needs once this chunk is done.
        prefix_skip_tokens (int): Prompt tokens this chunk skips because they are cached.
        effective_prefill_chunk_length (int): Tokens this chunk actually computes.
        backed_off_blocks (int): Matched blocks deliberately NOT inherited, dropped from the tail
            of `matched_block_ids` -- see `_compute_prefix_match` for why. Registration must
            stop at the first declined block to preserve chained ancestry.
        speculative_reserve_blocks (int): Extra block held for the draft loop's writes past
            the prompt; see `_mtp_prefill_reserve_blocks`.
    """

    matched_block_ids: list
    num_blocks_from_pool: int
    already_allocated_blocks: int
    overall_required_blocks: int
    prefix_skip_tokens: int
    effective_prefill_chunk_length: int
    backed_off_blocks: int = 0
    speculative_reserve_blocks: int = 0
    mtp_declined_block_id: Optional[int] = None


@dataclass
class PlannedPrefill:
    """The KV pages, prefix match and recurrent-state slot chosen for one prompt chunk.

    The context that owns the page pool plans the chunk. A second context can
    then place the chunk using the same cache tensors and its own request rows.

    Args:
        match (PrefixMatch): The prefix-cache match for the chunk, including how many
            blocks to take from the pool.
        new_block_ids (Optional[Tensor]): Blocks taken from the pool, in block-table order.
        mtp_replaced_declined_block (bool): Whether MTP replaced a declined matched block.
        mamba_idx (Optional[int]): Live recurrent-state slot chosen by the planner.
        restore_slot (Optional[int]): Mamba prefix-cache slot to restore into `mamba_idx`.
            None means the slot is zeroed. Only used when `mamba_idx` is set.
        chunk_length (int): Number of prompt tokens in this chunk.
        prior_block_ids (list): Blocks of the request's earlier chunks, in block-table order.
    """

    match: PrefixMatch
    new_block_ids: Optional[Tensor]
    mtp_replaced_declined_block: bool = False
    mamba_idx: Optional[int] = None
    restore_slot: Optional[int] = None
    chunk_length: int = 0
    prior_block_ids: list = field(default_factory=list)

    def chunk_block_ids(self) -> List[int]:
        """Return only the blocks acquired by this chunk, in block-table order."""
        blocks = list(self.match.matched_block_ids)
        if self.new_block_ids is not None:
            blocks.extend(self.new_block_ids.tolist())
        return blocks


@dataclass
class PromptLogprobsWrite:
    """Where one request's prompt log-prob rows from one step will be cached.

    Args:
        request_index (int): Active-request index of the rows in the step's output.
        num_rows (int): Number of leading rows that score prompt tokens.
        top_n (int): Top-N width of the rows.
        block_ids (Tensor): Block holding each row's source token.
        slots (Tensor): Position of each row's source token within its block.
        next_token_ids (Tensor): Token each row scores.
    """

    request_index: int
    num_rows: int
    top_n: int
    block_ids: Tensor
    slots: Tensor
    next_token_ids: Tensor


class DynamoHelper:
    """Manage KV-cache lifecycle events consumed by the Dynamo frontend."""

    def __init__(self) -> None:
        self._kv_event_listeners: list[KVEventListener] = []
        self._pending_kv_stored_events: list[dict[str, Any]] = []

    @property
    def has_kv_event_listeners(self) -> bool:
        """Return whether any KV-event listeners are registered."""
        return bool(self._kv_event_listeners)

    def add_kv_event_listener(self, listener: KVEventListener) -> None:
        """Register a KV-cache lifecycle listener.

        Args:
            listener: Callback invoked with the event kind and payload.
        """
        self._kv_event_listeners.append(listener)

    def queue_kv_stored_event(self, payload: dict[str, Any]) -> None:
        """Queue a stored event for publication after a successful forward pass.

        Args:
            payload: Stored-event payload.
        """
        self._pending_kv_stored_events.append(payload)

    def publish_pending_kv_stored_events(self) -> None:
        """Publish blocks whose KV contents were produced by a successful forward pass."""
        pending, self._pending_kv_stored_events = self._pending_kv_stored_events, []
        for payload in pending:
            self._emit_kv_event("stored", payload)

    def discard_pending_kv_stored_events(self) -> None:
        """Discard registrations left by an interrupted or failed forward pass."""
        self._pending_kv_stored_events.clear()

    def on_kv_blocks_deregistered(self, _block_ids: list[int], hashes: set[int]) -> None:
        """Publish removal events for deregistered KV blocks.

        Args:
            _block_ids: Deregistered block IDs, unused by Dynamo.
            hashes: Hashes of the deregistered blocks.
        """
        if hashes:
            self._emit_kv_event("removed", {"block_hashes": list(hashes)})

    def notify_kv_cache_cleared(self) -> None:
        """Notify listeners that no previously advertised block is routable."""
        self.discard_pending_kv_stored_events()
        if self._kv_event_listeners:
            self._emit_kv_event("cleared", {})

    def _emit_kv_event(self, kind: str, payload: dict[str, Any]) -> None:
        """Notify Dynamo listeners without allowing frontend failures to stop inference."""
        for listener in tuple(self._kv_event_listeners):
            try:
                listener(kind, payload)
            except Exception:  # pylint: disable=broad-exception-caught
                logging.exception("KV-event listener failed while handling %r", kind)


@internal_api
# pylint: disable=line-too-long
class DynamicInferenceContext(MTPContextMixin, BaseInferenceContext):
    """Inference context that is passed to the main model in order
    to efficiently calculate and store the KV cache during inference.

    The dynamic inference context manages both: 1) in-flight batching, and 2) a
    memory buffer for the block-level KV cache. For in-flight batching, requests of
    arbitrary sequence length may be added, paused, or removed from the context
    at any step. The only constraint is the maximum number of requests or tokens
    that the context is defined to support. For the block-level KV cache, a memory
    buffer is allocated up front (size `buffer_size_gb` if `unified_memory_level`
    == 0, or `buffer_size_gb + paused_buffer_size_gb` if `unified_memory_level` ==
    1), that is divided into blocks and dynamically assigned to requests. At any
    given step, any unassigned blocks equate to unused space.

    Args:
        model_config (TransformerConfig): Model config.
        inference_config (InferenceConfig): Inference config.
    """

    DEFAULT_MAX_TOKENS = 16384
    TOKEN_ROUNDER = _TOKEN_ROUNDER
    REQUEST_ROUNDER = 4
    TMS_TAG = "inference_context"

    # True when any pipeline stage holds recurrent (Mamba/GDN) layers. `__init__` sets it
    # from a pipeline collective; the default describes an attention-only model.
    pipeline_has_recurrent_layers: bool = False

    @deprecate_args(
        *DEPRECATED_ARGS,
        message=(
            "Argument `{name}` has been deprecated. "
            "Only pass `model_config` and `inference_config`"
        ),
    )
    def __init__(
        self,
        model_config: TransformerConfig,
        inference_config: InferenceConfig,
        *,
        shared_cache: Optional[Dict[str, Tensor]] = None,
    ):
        self._shared_cache = shared_cache
        super().__init__(inference_config=inference_config)

        # Dynamic inference owns a replicated paged KV cache and feeds complete
        # request sequences directly to FlashAttention. It does not partition or
        # gather those sequences across a context-parallel group. Reject CP here,
        # including the direct engine path that bypasses inference-shard parsing,
        # rather than silently returning results from an unsupported layout.
        pg_collection = inference_config.pg_collection
        configured_cp_size = (
            get_pg_size(pg_collection.cp)
            if pg_collection is not None
            else model_config.context_parallel_size
        )
        if model_config.context_parallel_size != 1 or configured_cp_size != 1:
            raise ValueError(
                "Dynamic inference does not support context parallelism; "
                "context_parallel_size and the CP process group must both have size 1."
            )

        # Prefix caching configuration
        self.enable_prefix_caching = inference_config.enable_prefix_caching
        self.prefix_caching_eviction_policy = inference_config.prefix_caching_eviction_policy
        self.prefix_caching_coordinator_policy = inference_config.prefix_caching_coordinator_policy
        # An external router (Dynamo) splits work without shards, so only native
        # disaggregation can be checked here; its factory sets the role first.
        assert (
            inference_config.disaggregation_shards is None
            or inference_config.disaggregation_role is not None
        ), (
            "disaggregation_shards is set but disaggregation_role is not; build the engine "
            "with build_dynamic_inference_engine or set the role before the context"
        )
        # Decode imports each handoff straight into live SSM state and never
        # restores a cached one, so it holds no Mamba prefix cache.
        self.prefix_caching_mamba_gb = (
            None
            if inference_config.disaggregation_role == "decode"
            else inference_config.prefix_caching_mamba_gb
        )

        # Hyperparameter for choosing to prioritize prefix hit matches vs minimizing idle load
        self.prefix_caching_routing_alpha = inference_config.prefix_caching_routing_alpha
        self.prefix_cache_ttl_seconds = inference_config.prefix_cache_ttl_seconds
        self.media_cache_coordinator_policy = inference_config.media_cache_coordinator_policy
        self.media_cache_routing_weight = inference_config.media_cache_routing_weight

        # Monotonic clock for prefix caching LRU eviction ordering.
        # Incremented each engine step but kept independent so the engine step
        # counter is not overloaded with cache-eviction semantics.
        self.prefix_cache_lru_clock = 0

        # Prefix caching hit tracking (accumulated, reset by engine after logging).
        self.prefix_cache_hits = 0  # requests that matched at least one cached block
        self.prefix_cache_blocks_matched = 0  # total matched blocks across all requests
        # Prefill compute accounting (drained into engine accumulators each step).
        # computed = prompt tokens actually run through the model this step;
        # skipped = prompt tokens whose prefill was skipped via a prefix-cache hit.
        # A high skipped fraction confirms prefix caching is saving prefill compute
        # (so any per-step latency growth is attention-over-context, not re-prefill).
        self.prefix_cache_prefill_computed_tokens = 0
        self.prefix_cache_prefill_skipped_tokens = 0

        # Engine step counter (used for logging, metrics, and event tracking)
        self.step_count = 0
        self.async_sched_step_count = 0
        self.async_sched_compaction_step_count = 0

        # Per-request VLM data (empty when not using multimodal).
        self._request_to_image_embeddings: Dict[int, Optional[Tensor]] = {}
        self._request_to_image_token_mask: Dict[int, Optional[Tensor]] = {}
        self._request_to_image_token_count: Dict[int, int] = {}

        self.cache_mla_latent = (
            isinstance(model_config, MLATransformerConfig) and model_config.cache_mla_latents
        )
        # The simplified indexer always projects its own K, independent of main attention K.
        self.cache_dsa_indexer_keys = (
            getattr(model_config, "experimental_attention_variant", None) == "dsa"
            and getattr(model_config, "dsa_indexer_mode", "standard") == "simplified"
        )
        self.dsa_indexer_head_dim = (
            getattr(model_config, "dsa_indexer_head_dim", 0) if self.cache_dsa_indexer_keys else 0
        )
        self.dsa_metadata: Optional[Union[DSAMetadata, FlashInferDSAMetadata]] = None
        if self.cache_dsa_indexer_keys:
            self.dsa_backend = inference_config.dsa_backend
            if self.dsa_backend not in ("triton", "flashinfer"):
                raise ValueError(f"Unknown DSA inference backend {self.dsa_backend!r}.")
        if self.cache_mla_latent:
            assert (
                inference_config.block_size_tokens == 64
            ), "Flash MLA requires a block size of 64. Set --inference-dynamic-batching-block-size 64 to fix this assert"

        # Per partition num heads and hidden size.
        num_attention_heads = model_config.num_query_groups or model_config.num_attention_heads
        projection_size = model_config.kv_channels * num_attention_heads
        if pg_collection is not None:
            tp_size = get_pg_size(pg_collection.tp)
            pp_size = get_pg_size(pg_collection.pp)
        else:
            tp_size = model_config.tensor_model_parallel_size
            pp_size = model_config.pipeline_model_parallel_size
        self.hidden_size_per_attention_head = core_divide(projection_size, num_attention_heads)
        if num_attention_heads >= tp_size:
            self.num_attention_heads_per_partition = core_divide(num_attention_heads, tp_size)
        else:
            self.num_attention_heads_per_partition = 1
        if self.cache_dsa_indexer_keys and self.dsa_backend == "flashinfer":
            # FlashInfer's step plan depends on the query heads (above counts KV heads) and top-k.
            self.dsa_query_heads = core_divide(model_config.num_attention_heads, tp_size)
            self.dsa_index_topk = model_config.dsa_indexer_topk

        self.batch_invariant_mode = model_config.batch_invariant_mode
        self.num_speculative_tokens = inference_config.num_speculative_tokens
        assert self.num_speculative_tokens < inference_config.block_size_tokens, (
            f"num_speculative_tokens ({self.num_speculative_tokens}) must be < "
            f"block_size_tokens ({inference_config.block_size_tokens})"
        )
        self._async_sched_token_offsets = None

        # Intermediate (rollback) buffers checkpoint the state after every verification
        # window position (the guaranteed-accepted free token + the drafted tokens).
        self.num_mamba_intermediate_states = self.num_speculative_tokens + 1

        # Cache the PP group we should use for PP collectives inside the context.
        # If the model provides a pg_collection with a pp group, prefer it.
        # Otherwise:
        # - for PP=1 we don't need a PP group at all
        # - for PP>1 we require Megatron parallel_state to be initialized
        if pg_collection is not None and get_pg_size(pg_collection.pp) > 1:
            self.pipeline_parallel_group = pg_collection.pp
        elif pp_size > 1:
            self.pipeline_parallel_group = parallel_state.get_pipeline_model_parallel_group()
        else:
            self.pipeline_parallel_group = None

        if pg_collection is not None:
            self.expert_model_parallel_group = pg_collection.ep
        elif parallel_state.get_expert_model_parallel_world_size() > 1:
            self.expert_model_parallel_group = parallel_state.get_expert_model_parallel_group()
        else:
            self.expert_model_parallel_group = None

        # Expert tensor-and-model-parallel (tp_ep) group: the group the inference MoE
        # dispatchers gather/scatter tokens over. Equals the EP group when ETP == 1.
        if pg_collection is not None:
            # getattr: callers may build a pg_collection without tp_ep; fall back to the EP
            # group (identical when ETP == 1), matching the engine's fallback.
            self.expert_tensor_and_model_parallel_group = getattr(
                pg_collection, "tp_ep", self.expert_model_parallel_group
            )
        else:
            # Migration fallback for callers that do not pass a pg_collection; mirrors
            # the EP fallback above. None (size 1) when MPU is not initialized.
            self.expert_tensor_and_model_parallel_group = (
                parallel_state.get_expert_tensor_and_model_parallel_group(check_initialized=False)
            )

        # Optional CPU-side collective for EP batch-dimension sync. Populated by
        # the engine via set_ep_zmq_communicator() when available. When set,
        # match_graph_config() uses this to perform the MAX reduction on the
        # CPU, avoiding a per-step NCCL AllReduce kernel on the compute stream.
        self._ep_zmq_communicator = None

        # Persistent logits destination the controller installs under CUDA graphs.
        # The controller owns it, so it is exempt from asserts and deallocation.
        self.logits_output_buffer = None

        # Mamba states.
        mamba_inference_state_config = inference_config.mamba_inference_state_config
        self.is_hybrid_model = mamba_inference_state_config is not None
        # ReplaySSM (Mamba-2 speculative decoding); None unless enabled. Only replaces the
        # intermediate SSM states; the conv intermediate machinery is unchanged.
        self.mamba_replay = MambaReplayMetadata.create(
            enabled=inference_config.mamba_replay_ssm,
            num_speculative_tokens=self.num_speculative_tokens,
            buffer_len=inference_config.mamba_replay_buffer_len,
            state_config=mamba_inference_state_config,
        )
        self.gdp_num_householder = 0
        if self.is_hybrid_model:
            self.mamba_conv_states_shape = mamba_inference_state_config.conv_states_shape
            self.mamba_ssm_states_shape = mamba_inference_state_config.ssm_states_shape
            self.mamba_conv_states_dtype = mamba_inference_state_config.conv_states_dtype
            self.mamba_ssm_states_dtype = mamba_inference_state_config.ssm_states_dtype
            self.mamba_chunk_size = mamba_inference_state_config.mamba_chunk_size
            self.ssm_chunk_alignment = mamba_inference_state_config.ssm_chunk_alignment
            self.gdp_num_householder = mamba_inference_state_config.gdp_num_householder

            if self.batch_invariant_mode:
                if self.enable_prefix_caching:
                    assert inference_config.block_size_tokens % self.ssm_chunk_alignment == 0, (
                        "batch-invariant Mamba prefix caching requires block_size_tokens "
                        "to be a multiple of ssm_chunk_alignment so restored states "
                        "start at the same scan boundary as uncached prefill."
                    )
                assert self.num_speculative_tokens == 0, (
                    "batch_invariant_mode for Mamba dynamic inference only supports "
                    "one-token decode; set num_speculative_tokens=0."
                )
                assert self.mamba_ssm_states_dtype == torch.float32, (
                    "batch_invariant_mode requires FP32 Mamba SSM states so state-passing "
                    "boundaries are not rounded between decode chunks."
                )
        else:
            self.mamba_conv_states_shape, self.mamba_ssm_states_shape = (None, None)

        layer_type_list = inference_config.layer_type_list
        if layer_type_list is None and self.is_hybrid_model:
            layer_type_list = mamba_inference_state_config.layer_type_list
        if layer_type_list is not None:
            # A hybrid model gives cache space only to the layers that use it. Attention, DSA
            # and MLA layers share the paged KV cache, and Mamba and GDN layers share the
            # slot-indexed recurrent-state cache. Build one map per cache in global layer order;
            # independently generated per-symbol maps all start at zero and would alias if they
            # were simply unioned. Hybrid patterns reject standard attention alongside the MLA
            # family, so all KV-cache layers take one buffer layout (MLA latents or per-head
            # keys and values).
            kv_layer_map = {}
            recurrent_layer_map = {}
            for global_layer_idx, layer_type in enumerate(layer_type_list):
                if layer_type in Symbols.KV_CACHE_LAYERS:
                    kv_layer_map[global_layer_idx] = len(kv_layer_map)
                elif layer_type in Symbols.RECURRENT_STATE_LAYERS:
                    recurrent_layer_map[global_layer_idx] = len(recurrent_layer_map)

            self.num_attention_layers = len(kv_layer_map)
            self.num_mamba_layers = len(recurrent_layer_map)
            self.layer_map = kv_layer_map | recurrent_layer_map
        else:
            # The layer map is the identity function for pure Transformer models.
            # Use the same per-PP-rank layer count as TransformerBlock (handles
            # account_for_embedding_in_pipeline_split, account_for_loss_in_pipeline_split,
            # uneven first/last PP stages, and pipeline_model_parallel_layout). Using
            # num_layers // pp_size mis-sizes the KV layer_map and can raise KeyError in
            # append_key_value_cache.
            from megatron.core.transformer.transformer_block import get_num_layers_to_build

            # Interleaved / virtual PP is not used for inference (see
            # AbstractModelInferenceWrapper: Iterable models are rejected). Always pass
            # vp_stage=None into get_num_layers_to_build, consistent with attention inference
            # (e.g. get_transformer_layer_offset(..., vp_stage=None, pp_rank=...)).
            # When pg_collection is set, use the PP group's rank (same as attention.py).
            if pg_collection is not None:
                pp_rank = get_pg_rank(pg_collection.pp)
            else:
                pp_rank = None
            self.num_attention_layers = get_num_layers_to_build(
                model_config, vp_stage=None, pp_rank=pp_rank
            )
            self.num_mamba_layers = 0
            self.layer_map = {i: i for i in range(self.num_attention_layers)}

        self.max_tokens = inference_config.max_tokens or self.DEFAULT_MAX_TOKENS

        # Prefill token budget per step. Batch-invariant hybrid chunked prefill ends
        # every non-final chunk on an SSM chunk boundary, so a step whose decode
        # tokens leave less than `max_tokens` of room would round its prefill chunk
        # down by up to a whole SSM chunk. Budget prefill against `max_tokens` alone
        # and add one SSM chunk of step capacity for the decode tokens, so a mixed
        # step admits at least as many prefill tokens as without batch invariance.
        self.max_prefill_tokens = self.max_tokens
        if (
            self.batch_invariant_mode
            and self.is_hybrid_model
            and inference_config.enable_chunked_prefill
        ):
            self.max_tokens += self.ssm_chunk_alignment

        if self.max_tokens % tp_size:
            raise ValueError(
                f"max_tokens ({self.max_tokens}) must be divisible by tensor parallel size "
                f"({tp_size}) so eager prefill padding fits the input buffers."
            )
        if (
            self.batch_invariant_mode
            and self.round_up_tokens(self.max_tokens, tp_size=tp_size) != self.max_tokens
        ):
            raise ValueError(
                f"max_tokens ({self.max_tokens}) must respect token rounding "
                f"({self.TOKEN_ROUNDER}) and tensor parallel size ({tp_size}) "
                "in batch-invariant mode."
            )

        if (
            model_config.transformer_impl == "inference_optimized"
            and tp_size > 1
            and not model_config.inference_disable_triton_nvls_kernels
        ):
            # Eager prefill can exceed the graph budget. Reserve every local shard's
            # full output before KV-cache sizing and graph capture.
            local_shards = (model_config.batch_invariant_tp_shards or tp_size) // tp_size
            # MTP's embedding/hidden projection also gathers twice the hidden width.
            buffer_width = model_config.hidden_size * max(
                local_shards, 2 if model_config.mtp_num_layers else 1
            )
            nbytes = self.max_tokens * buffer_width * model_config.params_dtype.itemsize
            SymmetricMemoryManager.get_buffer(
                "tp",
                process_group=inference_config.resolve_pg_collection().tp,
                size_mb=math.ceil(nbytes / (1 << 20)),
            )

        self._mtp_initialize_kv_cache(model_config, inference_config.mtp_layer_type_list)

        has_local_kv_layers = self.num_attention_layers > 0
        if not has_local_kv_layers and pp_size == 1:
            raise NotImplementedError(
                f"Using `DynamicInferenceContext` with no attention is not supported."
            )
        # A pipeline stage can hold no KV-cache layer while other stages do, as stage 1 of the
        # hybrid pattern `*|-` does. Its buffer keeps one placeholder plane that no layer maps
        # to, so it sizes its cache and joins the pipeline collective below like the other
        # stages; that collective rejects a model with no KV-cache layer on any stage. The
        # placeholder is not a layer: `num_attention_layers` stays 0, so readers that sum it
        # across stages, such as the disaggregated KV handoff, count only planes a layer uses.
        self.num_kv_cache_planes = max(self.num_attention_layers, 1)

        # Block size tokens, bytes.
        kv_dtype_size_bytes = model_config.params_dtype.itemsize
        self.block_size_tokens = inference_config.block_size_tokens
        if self.cache_mla_latent:
            #   one vector  c_t  (rank)  +  optional RoPE phase slice
            self.kv_reduced_dim = model_config.kv_lora_rank + model_config.qk_pos_emb_head_dim
            self.block_size_bytes = (
                kv_dtype_size_bytes
                * self.num_kv_cache_planes
                * self.block_size_tokens
                * self.kv_reduced_dim
            )
        else:
            self.block_size_bytes = (
                kv_dtype_size_bytes
                * 2  # key, value
                * self.num_kv_cache_planes
                * self.block_size_tokens
                * self.num_attention_heads_per_partition
                * self.hidden_size_per_attention_head
            )
        if self.cache_dsa_indexer_keys:
            self.block_size_bytes += (
                kv_dtype_size_bytes
                * self.num_kv_cache_planes
                * self.block_size_tokens
                * self.dsa_indexer_head_dim
            )
        assert self.block_size_bytes > 0

        mamba_states_memory_per_request = 0
        if self.is_hybrid_model:
            conv_bytes_per_layer = (
                math.prod(self.mamba_conv_states_shape) * self.mamba_conv_states_dtype.itemsize
            )
            ssm_bytes_per_layer = (
                math.prod(self.mamba_ssm_states_shape) * self.mamba_ssm_states_dtype.itemsize
            )
            mamba_states_memory_per_request += (
                conv_bytes_per_layer + ssm_bytes_per_layer
            ) * self.num_mamba_layers
            if self.num_speculative_tokens > 0:
                # Conv intermediate (checkpointed full conv windows).
                intermediate_memory_per_request = (
                    conv_bytes_per_layer
                    * self.num_mamba_layers
                    * self.num_mamba_intermediate_states
                )
                if self.mamba_replay is not None:
                    # ReplaySSM ring buffers instead of SSM intermediates.
                    intermediate_memory_per_request += self.mamba_replay.ring_bytes_per_request(
                        self.num_mamba_layers
                    )
                else:
                    intermediate_memory_per_request += (
                        ssm_bytes_per_layer
                        * self.num_mamba_layers
                        * self.num_mamba_intermediate_states
                    )
                mamba_states_memory_per_request += intermediate_memory_per_request

        # Unified memory and general tensor management.
        self.unified_memory_level = inference_config.unified_memory_level
        self.static_kv_memory_pointers = inference_config.static_kv_memory_pointers
        self.kv_cache_management_mode = inference_config.kv_cache_management_mode

        if self.unified_memory_level != 0:
            try:
                self.unified_memory_mempool = create_unified_mempool()
            except UnifiedMemoryUnsupportedError:
                if torch.distributed.get_rank() == 0:
                    warnings.warn(
                        "Unified memory requested but not available; defaulting to GPU memory."
                    )
                self.unified_memory_level = 0
        # If we are in a mode that requires static KV memory pointers,
        # we must have either UVM or torch_memory_saver.
        if (
            self.static_kv_memory_pointers
            and self.kv_cache_management_mode != KVCacheManagementMode.PERSIST
        ):
            assert HAVE_TORCH_MEMORY_SAVER or self.unified_memory_level != 0, (
                "Static KV memory pointers require UVM or torch_memory_saver when not persisted. "
                "Use --inference-kv-cache-management-mode=persist, "
                "UVM, or install torch_memory_saver."
            )

        # When not using `torch_memory_saver`, we manually offload/restore tensors.
        # We use storage resize, similar to the logic in `core/distributed/param_and_grad_buffer.py`
        # Attribute paths, resolved with `operator.attrgetter`; dotted paths reach tensors held
        # by sub-objects (e.g. `mamba_replay.write_pos`).
        self._offloadable_tensor_names: set[str] = set()
        self._offloadable_cpu_backups: dict[str, torch.Tensor] = {}
        self._offloadable_storage_sizes: dict[str, int] = {}
        self._uses_torch_memory_saver: bool = False
        # VMM pool for the disaggregated transfer buffers (see initialize_all_tensors).
        self._transfer_mem_pool: Optional[torch.cuda.MemPool] = None

        # Initialize block allocator.
        buffer_size_bytes = int(inference_config.buffer_size_gb * 1024**3)
        paused_buffer_size_bytes = (
            0
            if inference_config.paused_buffer_size_gb is None
            else int(inference_config.paused_buffer_size_gb * 1024**3)
        )

        mamba_max_requests = float('inf')
        # Handoff may retain every request-owned recurrent-state slot after the requests leave
        # the batch. An idle rank must still run a dummy forward to join its tp_ep peers'
        # collectives, so disaggregated callers can reserve one slot outside request capacity.
        # The engine's work consensus runs over the tp_ep group (ETP x EP), so a dummy forward
        # can happen whenever that group has more than one rank, including TP > 1 with EP = 1.
        self.reserve_recurrent_state_dummy_slot = bool(
            self.is_hybrid_model
            and inference_config.reserve_recurrent_state_dummy_slot
            and model_config.expert_tensor_parallel_size * model_config.expert_model_parallel_size
            > 1
        )
        reserved_mamba_slots = int(self.reserve_recurrent_state_dummy_slot)
        # Set by setup_kv_transfer. Disaggregated handoffs can hold recurrent-state
        # slots outside request rows, so admission must not assume one slot per row.
        self.kv_transfer_enabled = False
        reserved_mamba_bytes = reserved_mamba_slots * mamba_states_memory_per_request

        if (mamba_memory_ratio := inference_config.mamba_memory_ratio) is not None:
            assert self.is_hybrid_model
            assert mamba_memory_ratio > 0 and mamba_memory_ratio < 1

            # Calculate total memory before partition
            total_memory = buffer_size_bytes + paused_buffer_size_bytes
            mamba_memory_bytes = total_memory * mamba_memory_ratio
            mamba_max_requests = (
                int(mamba_memory_bytes // mamba_states_memory_per_request) - reserved_mamba_slots
            )
            if mamba_max_requests < 1:
                raise ValueError(
                    f"mamba_memory_ratio {mamba_memory_ratio} leaves no request capacity after "
                    f"reserving {reserved_mamba_slots} recurrent-state dummy slot(s)"
                )

            # Reduce buffer sizes for KV cache
            buffer_size_bytes = int(buffer_size_bytes * (1.0 - mamba_memory_ratio))
            paused_buffer_size_bytes = int(paused_buffer_size_bytes * (1.0 - mamba_memory_ratio))

            block_count = buffer_size_bytes // self.block_size_bytes
            block_count = max(2, block_count)  # need >= 1 usable block + 1 dummy block
            paused_block_count = paused_buffer_size_bytes // self.block_size_bytes
        elif self.is_hybrid_model and inference_config.max_requests is not None:
            # Auto-derive mamba/KV split from max_requests. Allocate exactly enough
            # mamba memory for max_requests, and give the rest to KV cache blocks.
            total_memory = buffer_size_bytes + paused_buffer_size_bytes
            mamba_memory_needed = (
                inference_config.max_requests * mamba_states_memory_per_request
                + reserved_mamba_bytes
            )
            assert mamba_memory_needed < total_memory, (
                f"Not enough memory for {inference_config.max_requests} mamba requests "
                f"plus {reserved_mamba_slots} reserved tp_ep dummy slot(s). "
                f"Need {mamba_memory_needed / 1024**3:.2f} GB for recurrent states, "
                f"but total buffer is {total_memory / 1024**3:.2f} GB."
            )
            mamba_max_requests = inference_config.max_requests

            # Subtract Mamba memory proportionally from both configured buffer inputs.
            mamba_memory_ratio = mamba_memory_needed / total_memory
            buffer_size_bytes = int(buffer_size_bytes * (1.0 - mamba_memory_ratio))
            paused_buffer_size_bytes = int(paused_buffer_size_bytes * (1.0 - mamba_memory_ratio))

            block_count = buffer_size_bytes // self.block_size_bytes
            block_count = max(2, block_count)  # need >= 1 usable block + 1 dummy block
            paused_block_count = paused_buffer_size_bytes // self.block_size_bytes
        else:
            block_count = buffer_size_bytes // (
                self.block_size_bytes + mamba_states_memory_per_request
            )
            block_count = max(2, block_count)  # need >= 1 usable block + 1 dummy block
            paused_block_count = paused_buffer_size_bytes // (
                self.block_size_bytes + mamba_states_memory_per_request
            )

        # If using pipeline parallelism synchronize the total block count in case the
        # pipeline stages have different layer allocations. Non-uniform block counts
        # can lead to some ranks pausing requests earlier than other ranks
        # (i.e., divergence in the scheduling behavior). The same collective reports
        # whether every and whether any stage holds recurrent (Mamba/GDN) layers, and
        # whether any stage holds KV-cache layers; the MIN of a negated flag is the
        # negated MAX.
        self.pipeline_has_recurrent_layers = self.is_hybrid_model
        if pp_size > 1:
            has_recurrent_layers = int(self.is_hybrid_model)
            block_count_tensor = torch.tensor(
                (
                    block_count,
                    paused_block_count,
                    has_recurrent_layers,
                    -has_recurrent_layers,
                    -int(has_local_kv_layers),
                ),
                dtype=torch.int32,
                device=torch.cuda.current_device(),
            )
            torch.distributed.all_reduce(
                block_count_tensor,
                op=torch.distributed.ReduceOp.MIN,
                group=self.pipeline_parallel_group,
            )
            block_count = block_count_tensor[0].item()
            paused_block_count = block_count_tensor[1].item()
            all_stages_recurrent = block_count_tensor[2].item() == 1
            self.pipeline_has_recurrent_layers = block_count_tensor[3].item() == -1
            # Every stage sees the same flag, so all of them raise here together.
            if block_count_tensor[4].item() == 0:
                raise NotImplementedError(
                    "Using `DynamicInferenceContext` with no attention is not supported."
                )

            # Every stage must skip the same prompt tokens on a prefix-cache hit. With a
            # Mamba cache budget, a recurrent stage skips only the blocks whose Mamba
            # state it can restore, which a stage without recurrent layers cannot track;
            # the recurrent stages would also wait alone in the cache-capacity
            # negotiation. Every stage sees the same reduced flags, so all of them raise
            # here together. Memory-only prefix caching skips no prompt tokens on any
            # stage (see `_compute_prefix_match`), so it stays available.
            mamba_prefix_cache_requested = (
                self.enable_prefix_caching
                and self.prefix_caching_mamba_gb is not None
                and self.prefix_caching_mamba_gb > 0
            )
            if (
                mamba_prefix_cache_requested
                and self.pipeline_has_recurrent_layers
                and not all_stages_recurrent
            ):
                raise ValueError(
                    "Mamba prefix caching (prefix_caching_mamba_gb > 0) with pipeline "
                    "parallelism requires every pipeline stage of a hybrid model to hold at "
                    "least one Mamba or GDN layer, but this stage holds "
                    f"{'some' if self.is_hybrid_model else 'none'} and another stage "
                    "differs. Place a recurrent layer on every pipeline stage, or leave "
                    "prefix_caching_mamba_gb unset for memory-only prefix caching."
                )

        # Prefix-cache state lives beside the allocator:
        # the host hash registry is shared with the Mamba cache,
        # and the per-block shadow state exists only when prefix caching is on.
        kv_pool_size = (
            block_count if self.unified_memory_level == 0 else block_count + paused_block_count
        )
        self.prefix_cache_registry = PrefixCacheRegistry()
        pc_state: Optional[PrefixCacheBlockState] = None
        if self.enable_prefix_caching:
            pc_state = PrefixCacheBlockState(
                pool_size=kv_pool_size, eviction_policy=self.prefix_caching_eviction_policy
            )
        self.kv_block_allocator = KVBlockAllocator(
            context=self,
            pool_size=kv_pool_size,
            paused_limit=paused_block_count,
            pc_state=pc_state,
            prefix_cache_registry=self.prefix_cache_registry if pc_state is not None else None,
        )
        self.dynamo_helper = DynamoHelper()
        self.kv_block_allocator.add_blocks_deregistered_observer(
            self.dynamo_helper.on_kv_blocks_deregistered
        )

        # Track request metadata.
        request_metadata_types = inference_config.request_metadata_types
        if request_metadata_types is None:
            request_metadata_types = DynamicInferenceRequest.get_metadata_types()
        self.request_metadata_types = request_metadata_types

        # Initialize context state.
        self.params_dtype = model_config.params_dtype
        self.hidden_size = model_config.hidden_size
        self.inference_cuda_graph_scope = model_config.inference_cuda_graph_scope
        self.max_sequence_length = inference_config.max_sequence_length

        # Leave room beyond max_sequence_length for a scheduled verification step and
        # its following draft loop, even when the generated sequence finishes in that step.
        self.max_kv_block_count = math.ceil(self.max_sequence_length / self.block_size_tokens)
        if self.num_speculative_tokens > 0:
            self.max_kv_block_count += math.ceil(
                self._decode_kv_lookahead_tokens / self.block_size_tokens
            )

        # Set max_requests.
        if inference_config.max_requests is None:
            # Maximize compute utilization by defaulting to 1 block per request.
            self.max_requests = self.kv_block_allocator.pool_size - 1  # -1 for dummy block

            # Adjust max_requests for Mamba memory constraints if necessary
            if self.is_hybrid_model and mamba_max_requests < self.max_requests:
                self.max_requests = int(mamba_max_requests)

            self.max_requests = self.max_requests // tp_size * tp_size
            self.max_requests = self.max_requests // self.REQUEST_ROUNDER * self.REQUEST_ROUNDER
        else:
            # User can control request overflow via max_requests.
            self.max_requests = inference_config.max_requests

        assert (
            self.max_requests % tp_size == 0
        ), f"max_requests must be divisible by tp_size ({tp_size}), but got {self.max_requests}"

        # Per-step upper bound on Mamba intermediate-state extractions, shared with
        # MambaMetadata and MambaSlotAllocator so scratch/metadata buffers and the
        # budget accounting agree. Bounded both by the token budget (one block
        # boundary per block_size_tokens) and by the request budget
        # (MAX_INTERMEDIATE_OFFSETS_PER_REQUEST per request);
        token_based_count = math.ceil(self.max_tokens / self.block_size_tokens)
        request_based_count = MAX_INTERMEDIATE_OFFSETS_PER_REQUEST * self.max_requests
        self.max_mamba_intermediate_states_per_step = min(token_based_count, request_based_count)

        assert self.max_tokens >= self.max_requests, (
            f"max_tokens ({self.max_tokens}) must be >= "
            f"max_requests ({self.max_requests}), "
            "to have consistency between cuda graph sizes and the block table size."
        )

        # Attention metadata initialization (tensors are now handled by MHAMetadata classes)

        self.graph_attn_metadata = {}
        self.non_graph_attn_metadata = {}

        self.graph_attn_metadata["mha_metadata"] = GraphedMHAMetadata(
            block_count_total=self.kv_block_allocator.pool_size,
            max_kv_block_count=self.max_kv_block_count,
            max_requests=self.max_requests,
            block_size_tokens=self.block_size_tokens,
            max_seqlen=self.max_sequence_length_for_model,
        )

        self.non_graph_attn_metadata["mha_metadata"] = NonGraphedMHAMetadata(
            block_count_total=self.kv_block_allocator.pool_size,
            max_kv_block_count=self.max_kv_block_count,
            max_requests=self.max_requests,
            block_size_tokens=self.block_size_tokens,
            max_seqlen=self.max_sequence_length_for_model,
        )

        self._mtp_initialize_metadata()

        self.moe_enable_routing_replay = model_config.moe_enable_routing_replay
        if self.moe_enable_routing_replay:
            assert (
                model_config.num_moe_experts is not None
            ), "Router recording/replay requested but no MoE experts specified!"
            self.moe_routing_metadata = RoutingMetadata(self, model_config.moe_router_topk)

        # MoE layers cannot be built without num_moe_experts, so a model without it is dense
        # and must not set up dispatcher state: the NVLS buffers need a symmetric-memory
        # rendezvous over the tp_ep group, which equals the TP group for a dense model.
        has_moe_layers = model_config.num_moe_experts is not None

        # are we using the inference_optimized nccl ep dispatcher for MoEs?
        self._nccl_ep_dispatcher = (
            has_moe_layers
            and get_pg_size(self.expert_model_parallel_group) > 1
            and model_config.inference_moe_token_dispatcher_type == 'nccl'
        )

        # Are MoE layers using the NVLS dispatcher? It gathers over the tp_ep group,
        # so it is active when that group has more than one rank (EP > 1, or EP == 1
        # with ETP > 1). Optimized MoE layers also need the flag at a single rank, so
        # the dispatcher receives the real-token-count tensor and can mask CUDA-graph
        # padding before its communication-free early return.
        self._nvls_dispatcher = (
            has_moe_layers
            and model_config.inference_moe_token_dispatcher_type == 'nvls'
            and (
                get_pg_size(self.expert_tensor_and_model_parallel_group) > 1
                or model_config.transformer_impl == "inference_optimized"
            )
        )

        # are we using the training a2a dispatcher for MoEs?
        # Note that this is not optimal for speed.
        self._training_ep_dispatcher = (
            get_pg_size(self.expert_model_parallel_group) > 1
            and model_config.transformer_impl == "transformer_engine"
        )

        # The FlashInfer MXFP8 token bound (inference_flashinfer_mxfp8_token_capacity) covers
        # the tokens of all EP ranks, so it is safe only when every EP rank is decoding. The
        # NVLS dispatcher it requires does not sync that across EP, so sync it per step.
        self._sync_ep_decode_only = (
            model_config.inference_flashinfer_mxfp8_token_capacity is not None
        )
        self._ep_decode_only = False

        # We only allow non-decode cuda graphs for the nvls dispatcher
        force_disable_non_decode_cuda_graphs = (
            self._nccl_ep_dispatcher or self._training_ep_dispatcher
        )

        self.use_cuda_graphs_for_non_decode_steps = (
            inference_config.use_cuda_graphs_for_non_decode_steps
            and not (force_disable_non_decode_cuda_graphs)
        )

        # CUDA graph token budget for prefill/mixed graphs. Decode graphs are always
        # capped at max_requests * (num_speculative_tokens + 1) inside the helper. By
        # default the prefill/mixed range is bounded by `cuda_graph_max_tokens`, clamped
        # to never fall below that decode bound nor exceed `max_tokens`; setting
        # `cuda_graph_all_prefills` widens the range to the full `max_tokens`.
        decode_bound = self.max_requests * (self.num_speculative_tokens + 1)
        # A ceiling that covers the whole prefill budget also covers the decode headroom
        # added above (a no-op when max_prefill_tokens == max_tokens).
        requested_cuda_graph_max_tokens = inference_config.cuda_graph_max_tokens
        if requested_cuda_graph_max_tokens >= self.max_prefill_tokens:
            requested_cuda_graph_max_tokens = self.max_tokens
        cuda_graph_max_tokens = (
            self.max_tokens
            if inference_config.cuda_graph_all_prefills
            else min(max(requested_cuda_graph_max_tokens, decode_bound), self.max_tokens)
        )

        # CUDA graph config list.
        self.cuda_graph_batch_dimensions_list, self.cuda_graph_token_counts = (
            CUDAGraphBatchDimensionBuilder.generate_cuda_graph_batch_dimensions_list(
                tp_size=tp_size,
                num_cuda_graphs=inference_config.num_cuda_graphs,
                cuda_graph_max_tokens=cuda_graph_max_tokens,
                cuda_graph_mixed_prefill_request_count=inference_config.cuda_graph_mixed_prefill_count,
                max_requests=self.max_requests,
                max_tokens=self.max_tokens,
                max_sequence_length=self.max_sequence_length,
                use_cuda_graphs_for_non_decode_steps=self.use_cuda_graphs_for_non_decode_steps,
                num_speculative_tokens=self.num_speculative_tokens,
                sizing_distribution=inference_config.cuda_graph_sizing_distribution,
                # Prefill-only steps fill at most the prefill budget: capture it exactly
                # rather than padding those steps to the larger mixed-step capacity.
                extra_prefill_token_counts=(
                    (self.max_prefill_tokens,) if self.max_prefill_tokens < self.max_tokens else ()
                ),
            )
        )

        # Allocate per-step dispatcher buffers upfront so update_metadata never
        # triggers an allocation inside a captured CUDA graph.
        #
        # The shared _valid_tokens_tensor scalar is read as a pointer by both fused
        # MoE backends (mcore_fused_moe and vllm_fused_moe) regardless of EP size, so
        # allocate it unconditionally (covers EP=1, where no dispatcher comm buffers
        # exist). The EP>1 dispatchers below reallocate it as part of their own buffer
        # setup, which is harmless.
        InferenceAllGatherDispatcherBase.allocate_valid_tokens_tensor()
        if self._nccl_ep_dispatcher:
            NCCLAllGatherDispatcher.allocate_buffers()
        elif self._nvls_dispatcher and get_pg_size(self.expert_tensor_and_model_parallel_group) > 1:
            # Symmetric buffers are only needed when the tp_ep gather has more than one
            # participant: EP > 1, or EP == 1 with expert tensor parallelism (ETP > 1).
            # Use moe_latent_size if set (latent MoE: SuperV3, UltraV3), else hidden_size.
            moe_hidden_size = model_config.moe_latent_size or model_config.hidden_size
            NVLSAllGatherVDispatcher.allocate_buffers(
                per_rank_worst_case_token_count=self.round_up_tokens(self.max_tokens) // tp_size,
                topk=model_config.moe_router_topk,
                hidden_size=moe_hidden_size,
                tp_ep_group=self.expert_tensor_and_model_parallel_group,
                ep_invariant_combine=model_config.moe_ep_invariant_combine,
            )

        # Pre-allocate the vLLM fused-MoE intermediates so no allocation happens
        # inside CUDA graph capture; one buffer set is shared by all MoE layers
        # and graphs. Like the dispatcher buffers above, these persist across
        # engine suspend/resume.
        if (
            model_config.num_moe_experts
            and model_config.inference_grouped_gemm_backend == InferenceGroupedGemmBackend.VLLM
        ):
            ep_size = get_pg_size(self.expert_model_parallel_group)
            tp_ep_size = get_pg_size(self.expert_tensor_and_model_parallel_group)
            etp_size = max(1, tp_ep_size // ep_size)
            moe_hidden_size = model_config.moe_latent_size or model_config.hidden_size
            # Worst-case rows entering the MoE: the fixed NVLS AGV buffer height
            # (per-rank worst case * tp_ep_size); max_tokens covers the EP=1 / NCCL paths.
            moe_max_rows = max(
                self.max_tokens, self.round_up_tokens(self.max_tokens) // tp_size * tp_ep_size
            )
            VllmFusedMoeBuffers.allocate_buffers(
                max_tokens=moe_max_rows,
                topk=model_config.moe_router_topk,
                # Expert weights are sharded along the FFN dim across expert-TP ranks.
                fc1_output_size=model_config.moe_ffn_hidden_size
                // etp_size
                * (2 if model_config.gated_linear_unit else 1),
                hidden_size=moe_hidden_size,
                num_local_experts=model_config.num_moe_experts // ep_size,
            )

        # Deal with chunked prefill
        self.enable_chunked_prefill = inference_config.enable_chunked_prefill
        if self.batch_invariant_mode and self.is_hybrid_model and self.enable_chunked_prefill:
            # A chunk plus its final token must fit in one step; otherwise a prompt
            # of that length can never advance without an invalid one-token tail.
            assert self.max_prefill_tokens > self.ssm_chunk_alignment, (
                "batch-invariant SSM chunked prefill requires max_tokens > "
                f"ssm_chunk_alignment ({self.ssm_chunk_alignment})."
            )

        # FlashInfer's fused RoPE does not produce the same bits as the RoPE path
        # used by a policy forward. Batch-invariant mode promises parity between
        # dynamic generation and that forward, so keep both on the shared path.
        if self.batch_invariant_mode:
            if inference_config.use_flashinfer_fused_rope is True:
                raise ValueError(
                    "batch_invariant_mode does not support FlashInfer fused RoPE; "
                    "set use_flashinfer_fused_rope=False or None."
                )
            inference_config.use_flashinfer_fused_rope = False
        elif inference_config.use_flashinfer_fused_rope is True:
            assert HAVE_FLASHINFER, "flashinfer is not installed"
        elif inference_config.use_flashinfer_fused_rope is None:
            inference_config.use_flashinfer_fused_rope = HAVE_FLASHINFER
        self.use_flashinfer_fused_rope = inference_config.use_flashinfer_fused_rope
        self.inference_grouped_gemm_backend = model_config.inference_grouped_gemm_backend

        # Placeholder for the MTP decoder hidden-states buffer; allocated inside
        # initialize_all_tensors() when num_speculative_tokens > 0.
        self.mtp_decoder_hidden_states = None

        # Allocate GPU state.
        self.is_tensor_state_allocated = False
        self._bookkeeping_no_real_work = False
        self.initialize_all_tensors()

        # Print info.
        pool_size = self.kv_block_allocator.pool_size
        usable_blocks = pool_size - 1
        paused_limit = self.kv_block_allocator.paused_limit
        pool_size_bytes = pool_size * self.block_size_bytes
        usable_bytes = usable_blocks * self.block_size_bytes
        paused_limit_bytes = paused_limit * self.block_size_bytes

        log_lines = [
            "DynamicInferenceContext: configuration summary",
            f"  max_requests:            {self.max_requests}",
            f"  max_tokens:              {self.max_tokens}",
            f"  max_prefill_tokens:      {self.max_prefill_tokens}",
            f"  max_sequence_length:     {self.max_sequence_length}",
            f"  model_forward_seq_length: {self.max_sequence_length_for_model}",
            f"  block_size_tokens:       {self.block_size_tokens}",
            f"  max_kv_blocks_per_req:   {self.max_kv_block_count}",
            f"  KV cache:",
            f"    block_size_bytes:      {get_mem_size_str(self.block_size_bytes)}",
            f"    pool_size:             {pool_size} ({get_mem_size_str(pool_size_bytes)})",
            f"    usable_blocks:         {usable_blocks} ({get_mem_size_str(usable_bytes)})",
            f"    paused_limit:          {paused_limit} "
            f"({get_mem_size_str(paused_limit_bytes)})",
        ]

        if self.is_hybrid_model:
            mamba_conv_bytes = (
                math.prod(self.mamba_conv_states_shape)
                * self.mamba_conv_states_dtype.itemsize
                * self.num_mamba_layers
            )
            mamba_ssm_bytes = (
                math.prod(self.mamba_ssm_states_shape)
                * self.mamba_ssm_states_dtype.itemsize
                * self.num_mamba_layers
            )
            mamba_bytes_per_req = mamba_conv_bytes + mamba_ssm_bytes
            state_slot_count = self.max_requests + int(self.reserve_recurrent_state_dummy_slot)
            mamba_total_bytes = mamba_bytes_per_req * state_slot_count
            log_lines += [
                f"  Mamba states:",
                f"    num_mamba_layers:      {self.num_mamba_layers}",
                f"    conv_state_shape:      {self.mamba_conv_states_shape}",
                f"    ssm_state_shape:       {self.mamba_ssm_states_shape}",
                f"    per_request:           {get_mem_size_str(mamba_bytes_per_req)}",
                f"    total ({state_slot_count} state slots):  "
                f"{get_mem_size_str(mamba_total_bytes)}",
            ]

            if self.num_speculative_tokens > 0:
                conv_int_bytes = mamba_conv_bytes * self.num_mamba_intermediate_states
                if self.mamba_replay is not None:
                    ssm_int_bytes = self.mamba_replay.ring_bytes_per_request(self.num_mamba_layers)
                    spec_label = f"ReplaySSM ring buffers, buf={self.mamba_replay.cache_buf_len}"
                else:
                    ssm_int_bytes = mamba_ssm_bytes * self.num_mamba_intermediate_states
                    spec_label = "full intermediate states"
                spec_bytes_per_req = conv_int_bytes + ssm_int_bytes
                spec_total_bytes = spec_bytes_per_req * state_slot_count
                log_lines += [
                    f"  Mamba speculative buffers ({spec_label}, "
                    f"num_speculative_tokens={self.num_speculative_tokens}):",
                    f"    per_request:           {get_mem_size_str(spec_bytes_per_req)}",
                    f"    total ({state_slot_count} state slots):  "
                    f"{get_mem_size_str(spec_total_bytes)}",
                ]

            prefix_caching_mamba_gb = self.prefix_caching_mamba_gb
            if (
                inference_config.enable_prefix_caching
                and prefix_caching_mamba_gb is not None
                and prefix_caching_mamba_gb > 0
            ):
                assert self.mamba_slot_allocator is not None
                prefix_cache_bytes = int(prefix_caching_mamba_gb * 1024**3)
                # The allocator contains the PP-synchronized durable capacity.
                # Scratch remains stage-local because it is temporary forward
                # storage and does not participate in prefix-cache matching.
                scratch_slots = self.max_mamba_intermediate_states_per_step
                scratch_bytes = scratch_slots * mamba_bytes_per_req
                durable_slots = self.mamba_slot_allocator.max_slots
                log_lines += [
                    f"  Mamba prefix cache:",
                    f"    budget:                {get_mem_size_str(prefix_cache_bytes)}",
                    f"    extraction_scratch:    {scratch_slots} slots "
                    f"({get_mem_size_str(scratch_bytes)})",
                    f"    durable_slots:         {durable_slots} "
                    f"({get_mem_size_str(durable_slots * mamba_bytes_per_req)})",
                    f"    per_slot:              {get_mem_size_str(mamba_bytes_per_req)}",
                ]

        if inference_config._verbose and torch.distributed.get_rank() == 0:
            logging.info("\n".join(log_lines))

    def inference_state_tensors(self) -> Dict[str, Tensor]:
        """Return this context's KV and recurrent-state tensors, keyed by name.

        Pass these tensors as `shared_cache` to a context on the same device.
        Only the owner may allocate pages and slots. The other context must
        place requests with plans from the owner and finish writing before
        the owner registers or reuses those pages.
        """
        tensors = {
            name: getattr(self, name, None)
            for name in (
                "memory_buffer",
                "dsa_memory_buffer",
                "mamba_conv_states",
                "mamba_ssm_states",
            )
        }
        if self.mamba_slot_allocator is not None:
            tensors["mamba_cache_conv_states"] = self.mamba_slot_allocator.conv_states
            tensors["mamba_cache_ssm_states"] = self.mamba_slot_allocator.ssm_states
        # Skip tensors this model does not use.
        return {name: tensor for name, tensor in tensors.items() if tensor is not None}

    def _cache_tensor(self, name, shape, *, dtype, device):
        """Return the shared cache tensor `name`, or a new uninitialized one if not sharing."""
        if self._shared_cache is None:
            return torch.empty(shape, dtype=dtype, device=device)
        tensor = self._shared_cache[name]
        if tensor.shape != shape or tensor.dtype != dtype or tensor.device != torch.device(device):
            raise ValueError(f"Incompatible shared inference cache tensor {name}")
        return tensor

    def _allocate_memory_buffer(self):
        """Allocate the KV cache memory buffer."""
        if self.cache_mla_latent:
            self.memory_buffer = self._cache_tensor(
                "memory_buffer",
                (
                    self.num_kv_cache_planes,
                    self.kv_block_allocator.pool_size,
                    self.block_size_tokens,
                    self.kv_reduced_dim,
                ),
                dtype=self.params_dtype,
                device=torch.cuda.current_device(),
            )
        else:
            # FA3 paged attention can load the physical tail of the final KV page even when
            # seqused_k excludes it. Keep every unwritten cache location finite so those loads
            # cannot contaminate valid query rows before a page is fully populated.
            self.memory_buffer = self._cache_tensor(
                "memory_buffer",
                (
                    2,  # key and value
                    self.num_kv_cache_planes,
                    self.kv_block_allocator.pool_size,
                    self.block_size_tokens,
                    self.num_attention_heads_per_partition,
                    self.hidden_size_per_attention_head,
                ),
                dtype=self.params_dtype,
                device=torch.cuda.current_device(),
            )
            if self._shared_cache is None:
                # A shared cache was already zeroed by the context that allocated it.
                self.memory_buffer.zero_()
        if self.cache_dsa_indexer_keys:
            self.dsa_memory_buffer = self._cache_tensor(
                "dsa_memory_buffer",
                (
                    self.num_kv_cache_planes,
                    self.kv_block_allocator.pool_size,
                    self.block_size_tokens,
                    self.dsa_indexer_head_dim,
                ),
                dtype=self.params_dtype,
                device=torch.cuda.current_device(),
            )
        if (
            self.kv_cache_management_mode == KVCacheManagementMode.OFFLOAD
            and not self._uses_torch_memory_saver
        ):
            assert self.unified_memory_level == 0
            self._offloadable_tensor_names.add("memory_buffer")
            self._offloadable_cpu_backups["memory_buffer"] = torch.empty_like(
                self.memory_buffer, device="cpu"
            ).pin_memory()
            if self.cache_dsa_indexer_keys:
                self._offloadable_tensor_names.add("dsa_memory_buffer")
                self._offloadable_cpu_backups["dsa_memory_buffer"] = torch.empty_like(
                    self.dsa_memory_buffer, device="cpu"
                ).pin_memory()

    def _queue_kv_page_zeroing(self, block_ids: Sequence[int] | Tensor) -> None:
        """Queue newly acquired KV pages to be zeroed before their first model write.

        Paged attention multiplies the masked (zero) probabilities of a request's last page by
        that page's unwritten rows, and 0 * NaN is NaN, so those rows must be finite. The next
        transfer_bookkeeping_to_gpu() zeroes the queued pages, ahead of the forward that first
        writes them: acquiring a block (e.g. in the async-scheduling prepare, while the previous
        forward is in flight) must not wait on the GPU.

        The zeroing belongs to the owner that acquired the block: it is dropped if the block
        returns to the free pool before the publish, since its next owner may write the page
        outside a forward. A disaggregated KV import does: it transfers prompt KV into the
        blocks it acquires and does not queue them. Queue each acquisition once.
        """
        if len(block_ids) > 0:
            block_ids = torch.as_tensor(block_ids, device="cpu").to(torch.int64, copy=True)
            generations = self.kv_block_allocator.block_generation[block_ids]
            self._pending_kv_pages.append((block_ids, generations))

    def _zero_pending_kv_pages(self) -> None:
        """Zero the KV pages queued by `_queue_kv_page_zeroing` since the last publish.

        Runs ahead of the bookkeeping H2D in transfer_bookkeeping_to_gpu(). That copy either
        blocks or is tracked by the event async scheduling synchronizes before re-staging, which
        also guards the reuse of the pinned id buffer.
        """
        if not self._pending_kv_pages:
            return
        block_ids = torch.cat([ids for ids, _ in self._pending_kv_pages])
        generations = torch.cat([queued for _, queued in self._pending_kv_pages])
        self._pending_kv_pages.clear()
        # Drop pages whose block returned to the free pool after it was queued. A block leaves
        # the pool once per generation and each acquisition is queued once, so the remaining
        # ids are distinct and fit the one-slot-per-block buffers.
        block_ids = block_ids[self.kv_block_allocator.block_generation[block_ids] == generations]
        count = block_ids.numel()
        if count == 0:
            return
        self._kv_page_ids_cpu[:count] = block_ids
        page_ids = self._kv_page_ids_gpu[:count]
        page_ids.copy_(self._kv_page_ids_cpu[:count], non_blocking=True)
        # MHA keys need no initialization (masked scores are assigned, not multiplied); MLA
        # latents hold the values, so latent pages are zeroed whole.
        pages = self.memory_buffer if self.cache_mla_latent else self.memory_buffer[1]
        pages.index_fill_(1, page_ids, 0)

    def _allocate_mamba_states(self):
        """Allocate Mamba states for hybrid models."""
        if self.is_hybrid_model:
            # The prefix-cached subclass carries the intermediate-state extraction machinery.
            use_prefix_cached = (
                self.config.enable_prefix_caching
                and self.prefix_caching_mamba_gb is not None
                and self.prefix_caching_mamba_gb > 0
            )
            if use_prefix_cached:
                self.mamba_metadata = PrefixCachedMambaMetadata(
                    max_requests=self.max_requests,
                    max_tokens=self.max_tokens,
                    max_intermediate_count=self.max_mamba_intermediate_states_per_step,
                    reserve_dummy_state_slot=self.reserve_recurrent_state_dummy_slot,
                    mamba_chunk_size=self.mamba_chunk_size,
                    d_conv=self.mamba_conv_states_shape[-1],
                    decode_indices_dtype=self._mamba_decode_indices_dtype,
                    gdp_num_householder=self.gdp_num_householder,
                )
            else:
                self.mamba_metadata = MambaMetadata(
                    max_requests=self.max_requests,
                    max_tokens=self.max_tokens,
                    reserve_dummy_state_slot=self.reserve_recurrent_state_dummy_slot,
                    mamba_chunk_size=self.mamba_chunk_size,
                    d_conv=self.mamba_conv_states_shape[-1],
                    decode_indices_dtype=self._mamba_decode_indices_dtype,
                    gdp_num_householder=self.gdp_num_householder,
                )
            # Bind the unified CPU/GPU buffers so the per-step Mamba metadata
            # fields ride along with the single coalesced H2D in
            # transfer_bookkeeping_to_gpu().
            _mamba_cpu_bufs = {
                "batch_indices_decode": self._cpu_mamba_batch_indices_decode,
                "batch_indices_prefill": self._cpu_mamba_batch_indices_prefill,
                "seq_idx": self._cpu_mamba_seq_idx,
                "cu_seqlens": self._cpu_mamba_cu_seqlens,
                "cu_chunk_seqlens": self._cpu_mamba_cu_chunk_seqlens,
                "last_chunk_indices": self._cpu_mamba_last_chunk_indices,
                "seq_idx_for_varlen": self._cpu_mamba_seq_idx_for_varlen,
                "conv_seq_idx": self._cpu_mamba_conv_seq_idx,
                "conv_seq_start": self._cpu_mamba_conv_seq_start,
            }
            if self.gdp_num_householder > 0:
                _mamba_cpu_bufs.update(
                    {
                        "gdp_chunk_indices": self._cpu_gdp_chunk_indices,
                        "gdp_chunk_indices_dp": self._cpu_gdp_chunk_indices_dp,
                        "gdp_chunk_offsets": self._cpu_gdp_chunk_offsets,
                    }
                )
            self.mamba_metadata.bind_cpu_buffers(_mamba_cpu_bufs)
            self.mamba_metadata.bind_gpu_buffers(self.gpu_view)
            state_slot_count = self.max_requests + int(self.reserve_recurrent_state_dummy_slot)
            self.mamba_conv_states = self._cache_tensor(
                "mamba_conv_states",
                (self.num_mamba_layers, state_slot_count) + self.mamba_conv_states_shape,
                dtype=self.mamba_conv_states_dtype,
                device=torch.cuda.current_device(),
            )
            self.mamba_ssm_states = self._cache_tensor(
                "mamba_ssm_states",
                (self.num_mamba_layers, state_slot_count) + self.mamba_ssm_states_shape,
                dtype=self.mamba_ssm_states_dtype,
                device=torch.cuda.current_device(),
            )
            if self.num_speculative_tokens > 0:
                self.mamba_intermediate_conv_states = torch.empty(
                    (
                        self.num_mamba_layers,
                        state_slot_count,
                        self.num_mamba_intermediate_states,
                        *self.mamba_conv_states_shape,
                    ),
                    dtype=self.mamba_conv_states_dtype,
                    device=torch.cuda.current_device(),
                )
                if self.mamba_replay is not None:
                    # ReplaySSM ring buffers replace the intermediate SSM states entirely; the
                    # live mamba_ssm_states become the checkpoint (stale between flush steps).
                    # Sized like the states so the reserved EP dummy slot is covered too.
                    self.mamba_replay.allocate(
                        self.num_mamba_layers, state_slot_count, torch.cuda.current_device()
                    )
                else:
                    self.mamba_intermediate_ssm_states = torch.empty(
                        (
                            self.num_mamba_layers,
                            state_slot_count,
                            self.num_mamba_intermediate_states,
                            *self.mamba_ssm_states_shape,
                        ),
                        dtype=self.mamba_ssm_states_dtype,
                        device=torch.cuda.current_device(),
                    )
            if (
                self.kv_cache_management_mode == KVCacheManagementMode.OFFLOAD
                and not self._uses_torch_memory_saver
            ):
                assert self.unified_memory_level == 0
                self._offloadable_tensor_names.add("mamba_conv_states")
                self._offloadable_cpu_backups["mamba_conv_states"] = torch.empty_like(
                    self.mamba_conv_states, device="cpu"
                ).pin_memory()
                self._offloadable_tensor_names.add("mamba_ssm_states")
                self._offloadable_cpu_backups["mamba_ssm_states"] = torch.empty_like(
                    self.mamba_ssm_states, device="cpu"
                ).pin_memory()
                if self.num_speculative_tokens > 0:
                    self._offloadable_tensor_names.add("mamba_intermediate_conv_states")
                    self._offloadable_cpu_backups["mamba_intermediate_conv_states"] = (
                        torch.empty_like(
                            self.mamba_intermediate_conv_states, device="cpu"
                        ).pin_memory()
                    )
                    if self.mamba_replay is not None:
                        for name in MambaReplayMetadata.PERSISTENT_TENSORS:
                            name = f"mamba_replay.{name}"
                            self._offloadable_tensor_names.add(name)
                            self._offloadable_cpu_backups[name] = torch.empty_like(
                                operator.attrgetter(name)(self), device="cpu"
                            ).pin_memory()
                    else:
                        self._offloadable_tensor_names.add("mamba_intermediate_ssm_states")
                        self._offloadable_cpu_backups["mamba_intermediate_ssm_states"] = (
                            torch.empty_like(
                                self.mamba_intermediate_ssm_states, device="cpu"
                            ).pin_memory()
                        )
        else:
            self.mamba_metadata = None

    def initialize_all_tensors(self) -> None:
        """Allocate all GPU state during initial construction."""
        # Mark allocated.
        if self.is_tensor_state_allocated:
            return
        self.is_tensor_state_allocated = True

        # Validate no tensors allocated prior to this method.
        for key in vars(self).keys():
            if key == "logits_output_buffer":
                continue
            value = getattr(self, key)
            assert not isinstance(value, torch.Tensor), (
                "All tensors should be allocated within `initialize_all_tensors()`. "
                f"Please move tensor '{key}'."
            )

        # Per-request state (CPU, pinned memory for fast H2D transfer).
        self.request_ids = torch.full(
            (self.max_requests,), -1, dtype=torch.int32, device='cpu', pin_memory=True
        )
        # request_query_lengths is the input prompt tokens length during prefill phase (1st step) and then 1 for the decode phase (i.e During generation)
        self.request_query_lengths = torch.empty(
            self.max_requests, dtype=torch.int32, device='cpu', pin_memory=True
        )
        # True only for a new request , then after a forward pass it is set to False
        self.request_in_prefill_status_tensor = torch.empty(
            self.max_requests, dtype=torch.int32, device='cpu', pin_memory=True
        )
        # request_output_lengths is len(input_prompt_tokens) + num_tokens_to_generate
        self.request_output_lengths = torch.empty(
            self.max_requests, dtype=torch.int32, device='cpu', pin_memory=True
        )
        # request_kv_length_offsets is the same as query length during prefill phase (1st step) and then 1 for the decode phase (i.e During generation)
        self.request_kv_length_offsets = torch.empty(
            self.max_requests, dtype=torch.int32, device='cpu', pin_memory=True
        )
        self.request_kv_block_counts = torch.empty(
            self.max_requests, dtype=torch.int32, device='cpu', pin_memory=True
        )
        self.request_last_kv_block_id = torch.empty(
            self.max_requests, dtype=torch.int32, device='cpu', pin_memory=True
        )
        # request_last_kv_block_offset represents number of tokens in the last kv block
        self.request_last_kv_block_offset = torch.empty(
            self.max_requests, dtype=torch.int32, device='cpu', pin_memory=True
        )
        self.request_to_kv_block_ids = torch.full(
            (self.max_requests, self.max_kv_block_count),
            -1,
            dtype=torch.int,
            device='cpu',
            pin_memory=True,
        )
        self._async_sched_token_offsets = torch.arange(
            self.num_speculative_tokens + 1, device='cpu'
        )

        # Track request metadata. Backed by pinned CPU memory: bookkeeping is
        # CPU-resident; GPU consumers read from the active-slice mirror in
        # `active_request_metadata` (also CPU pinned, refreshed each step).
        # Zero-filled, so a column nothing has written yet reads as False / 0 (e.g. no
        # request is greedy) rather than as stale memory.
        self.request_metadata = {
            label: torch.zeros((self.max_requests,), dtype=dtype, device='cpu', pin_memory=True)
            for label, dtype in self.request_metadata_types
        }

        # Static tensor addresses of active slices to enable fast inference
        # kernels. Pinned CPU mirrors of `request_metadata`, refreshed each
        # step by `build_active_slices()` from the active subrange.
        self.active_request_metadata = {
            label: torch.empty_like(tensor, pin_memory=True).zero_()
            for label, tensor in self.request_metadata.items()
        }

        # Coalesced pinned CPU buffer for the bookkeeping fields that get
        # transferred to GPU each step via transfer_bookkeeping_to_gpu().
        # Layout matches ContextGPUView._buf so a single cudaMemcpyAsync
        # suffices. Int64 token fields come first (8-byte aligned automatically),
        # then int32 token fields, then int32/float32 request-staging fields.
        #   token_to_input_ids                         (int64,   max_tokens)
        #   token_to_pos_ids                           (int64,   max_tokens)
        #   token_to_block_idx                         (int64,   max_tokens)
        #   token_to_local_position_within_kv_block    (int32,   max_tokens)
        #   token_to_request_idx                       (int32,   max_tokens)
        #   token_to_position_in_request               (int32,   max_tokens)
        #   request_in_prefill_status        (staging) (int32,   max_requests)
        #   request_query_lengths            (staging) (int32,   max_requests)
        #   request_kv_length_offsets        (staging) (int32,   max_requests)
        #   temperature                      (staging) (float32, max_requests)
        #   top_k                            (staging) (int32,   max_requests)
        #   top_p                            (staging) (float32, max_requests)
        #   is_greedy                        (staging) (int32,   max_requests)
        #   active_request_last_token_idxs   (alias)   (int32,   max_requests)
        #
        # Token fields are aliased with the source-of-truth attributes
        # (`self.token_to_input_ids`, etc.) because the forward pass reads
        # `gpu_view.token_to_input_ids[:n_tok]` which matches the CPU slot
        # layout `[0, n_tok)`. Request fields, however, are read on GPU at
        # `[:n_active]` but on CPU at `[paused_count:total_count)` — so the
        # staging slots here are refreshed each step by copying the active
        # slice from the persistent `request_*` tensors above.
        _tok_int64_bytes = self.max_tokens * 8
        _tok_int32_bytes = self.max_tokens * 4
        # Request-level fields are all 4 bytes wide (6 int32 + 2 float32 = 8 fields).
        _req_4byte_bytes = self.max_requests * 4
        # Scalar: real (unpadded) token count for the current step. Refreshed
        # in transfer_bookkeeping_to_gpu(); read on GPU via
        # `gpu_view.real_token_count` (MoE routing masks padding tokens).
        _real_token_count_bytes = 4
        # MHA section: 5 fields (int32) shared between GraphedMHAMetadata and
        # NonGraphedMHAMetadata. max_bs == max_requests.
        _mha_query_lengths_bytes = self.max_requests * 4
        _mha_cu_query_seq_lengths_bytes = (self.max_requests + 1) * 4
        _mha_kv_seq_lengths_bytes = self.max_requests * 4
        _mha_cu_kv_seq_lengths_bytes = (self.max_requests + 1) * 4
        _mha_block_table_bytes = self.max_requests * self.max_kv_block_count * 4
        _pre_mamba_bytes = (
            3 * _tok_int64_bytes
            + 3 * _tok_int32_bytes
            + 8 * _req_4byte_bytes
            + _real_token_count_bytes
            + _mha_query_lengths_bytes
            + _mha_cu_query_seq_lengths_bytes
            + _mha_kv_seq_lengths_bytes
            + _mha_cu_kv_seq_lengths_bytes
            + _mha_block_table_bytes
        )
        # Mamba section (hybrid models only). Must match the MambaMetadata
        # shapes (mirrors the layout documented in ContextGPUView).
        # batch_indices_decode is int32 in batch-invariant mode and int64 otherwise;
        # all other fields are int32.
        if self.is_hybrid_model:
            self._mamba_decode_indices_dtype = (
                torch.int32 if self.batch_invariant_mode else torch.int64
            )
            _decode_index_bytes = 4 if self.batch_invariant_mode else 8
            _mamba_align_pad = (
                _decode_index_bytes - _pre_mamba_bytes % _decode_index_bytes
            ) % _decode_index_bytes
            self._max_mamba_chunks = self.max_tokens // self.mamba_chunk_size + self.max_requests
            _mamba_batch_indices_decode_bytes = self.max_requests * _decode_index_bytes
            _mamba_batch_indices_prefill_bytes = self.max_requests * 4
            _mamba_seq_idx_bytes = self.max_tokens * 4
            _mamba_cu_seqlens_bytes = (self.max_requests + 1) * 4
            _mamba_cu_chunk_seqlens_bytes = (self._max_mamba_chunks + 1) * 4
            _mamba_last_chunk_indices_bytes = self.max_requests * 4
            _mamba_seq_idx_for_varlen_bytes = self._max_mamba_chunks * 4
            _mamba_conv_seq_idx_bytes = self.max_tokens * 4
            _mamba_conv_seq_start_bytes = self.max_tokens * 4
        else:
            _mamba_align_pad = 0
            self._max_mamba_chunks = 0
            _mamba_batch_indices_decode_bytes = 0
            _mamba_batch_indices_prefill_bytes = 0
            _mamba_seq_idx_bytes = 0
            _mamba_cu_seqlens_bytes = 0
            _mamba_cu_chunk_seqlens_bytes = 0
            _mamba_last_chunk_indices_bytes = 0
            _mamba_seq_idx_for_varlen_bytes = 0
            _mamba_conv_seq_idx_bytes = 0
            _mamba_conv_seq_start_bytes = 0
        _total_bytes = (
            _pre_mamba_bytes
            + _mamba_align_pad
            + _mamba_batch_indices_decode_bytes
            + _mamba_batch_indices_prefill_bytes
            + _mamba_seq_idx_bytes
            + _mamba_cu_seqlens_bytes
            + _mamba_cu_chunk_seqlens_bytes
            + _mamba_last_chunk_indices_bytes
            + _mamba_seq_idx_for_varlen_bytes
            + _mamba_conv_seq_idx_bytes
            + _mamba_conv_seq_start_bytes
        )
        # GDP chunk descriptor section, only present for GDP models. All int32,
        # so no alignment padding is needed after the Mamba section.
        #   gdp_chunk_indices     int32 (max_gdp_chunks, 2)
        #   gdp_chunk_indices_dp  int32 (max_gdp_chunks_dp, 2)
        #   gdp_chunk_offsets     int32 (max_requests + 1,)
        if self.gdp_num_householder > 0:
            self._max_gdp_chunks, self._max_gdp_chunks_dp = max_gdp_chunk_counts(
                self.max_tokens, self.max_requests, self.gdp_num_householder
            )
            _gdp_chunk_indices_bytes = self._max_gdp_chunks * 2 * 4
            _gdp_chunk_indices_dp_bytes = self._max_gdp_chunks_dp * 2 * 4
            _gdp_chunk_offsets_bytes = (self.max_requests + 1) * 4
        else:
            self._max_gdp_chunks = 0
            self._max_gdp_chunks_dp = 0
            _gdp_chunk_indices_bytes = 0
            _gdp_chunk_indices_dp_bytes = 0
            _gdp_chunk_offsets_bytes = 0
        _total_bytes += (
            _gdp_chunk_indices_bytes + _gdp_chunk_indices_dp_bytes + _gdp_chunk_offsets_bytes
        )
        self._cpu_bookkeeping_buf = torch.empty(
            _total_bytes, dtype=torch.uint8, device='cpu', pin_memory=True
        )
        # token_to_input_ids and token_to_pos_ids were previously torch.full(0);
        # zero the whole buffer so their views start at 0 too, and so the
        # request staging slots start with a deterministic value.
        self._cpu_bookkeeping_buf.fill_(0)

        _off = 0
        # Per-token state (source-of-truth lives in the coalesced buffer since
        # the CPU-side bookkeeping and the GPU forward pass use the same
        # `[:n_tok]` slice).
        self.token_to_input_ids = self._cpu_bookkeeping_buf[_off : _off + _tok_int64_bytes].view(
            torch.long
        )
        _off += _tok_int64_bytes
        self.token_to_pos_ids = self._cpu_bookkeeping_buf[_off : _off + _tok_int64_bytes].view(
            torch.long
        )
        _off += _tok_int64_bytes
        self.token_to_block_idx = self._cpu_bookkeeping_buf[_off : _off + _tok_int64_bytes].view(
            torch.int64
        )
        _off += _tok_int64_bytes
        # i.e For a set of tokens A B C D E F ..  and block_size 4:
        # token_to_position_in_request is  [0, 1, 2, 3, 4, 5]
        # token_to_local_position_within_kv_block is [0 , 1, 2, 3, 0, 1, 2]
        self.token_to_local_position_within_kv_block = self._cpu_bookkeeping_buf[
            _off : _off + _tok_int32_bytes
        ].view(torch.int32)
        _off += _tok_int32_bytes
        self.token_to_request_idx = self._cpu_bookkeeping_buf[_off : _off + _tok_int32_bytes].view(
            torch.int32
        )
        _off += _tok_int32_bytes
        self.token_to_position_in_request = self._cpu_bookkeeping_buf[
            _off : _off + _tok_int32_bytes
        ].view(torch.int32)
        _off += _tok_int32_bytes

        # Request-level staging views into the coalesced buffer. Write-only on
        # CPU (refreshed from persistent tensors in transfer_bookkeeping_to_gpu);
        # read-only on GPU via matching slots in ContextGPUView._buf.
        self._staging_request_in_prefill_status = self._cpu_bookkeeping_buf[
            _off : _off + _req_4byte_bytes
        ].view(torch.int32)
        _off += _req_4byte_bytes
        self._staging_request_query_lengths = self._cpu_bookkeeping_buf[
            _off : _off + _req_4byte_bytes
        ].view(torch.int32)
        _off += _req_4byte_bytes
        self._staging_request_kv_length_offsets = self._cpu_bookkeeping_buf[
            _off : _off + _req_4byte_bytes
        ].view(torch.int32)
        _off += _req_4byte_bytes

        # Sampling-parameter staging slots, refreshed from `active_request_metadata`
        # in transfer_bookkeeping_to_gpu(). FlashInfer reads these via
        # `gpu_view.{temperature, top_k, top_p, is_greedy}`.
        self._staging_temperature = self._cpu_bookkeeping_buf[_off : _off + _req_4byte_bytes].view(
            torch.float32
        )
        _off += _req_4byte_bytes
        self._staging_top_k = self._cpu_bookkeeping_buf[_off : _off + _req_4byte_bytes].view(
            torch.int32
        )
        _off += _req_4byte_bytes
        self._staging_top_p = self._cpu_bookkeeping_buf[_off : _off + _req_4byte_bytes].view(
            torch.float32
        )
        _off += _req_4byte_bytes
        self._staging_is_greedy = self._cpu_bookkeeping_buf[_off : _off + _req_4byte_bytes].view(
            torch.int32
        )
        _off += _req_4byte_bytes

        # Per-request last-token row indices. Aliased with the matching gpu_view slot:
        # build_active_slices/pad_active_slices populate this CPU view.
        self.active_request_last_token_idxs = self._cpu_bookkeeping_buf[
            _off : _off + _req_4byte_bytes
        ].view(torch.int32)
        _off += _req_4byte_bytes

        # Scalar staging slot for the real (unpadded) token count. Refreshed
        # from `self.batch_dimensions.token_count` in transfer_bookkeeping_to_gpu()
        # and read on GPU via `gpu_view.real_token_count`.
        self._staging_real_token_count = self._cpu_bookkeeping_buf[
            _off : _off + _real_token_count_bytes
        ].view(torch.int32)
        _off += _real_token_count_bytes

        # Static tensor addresses to make `last_token_logits` graphable with speculative decoding.
        max_logit_idxs = self.max_requests * (self.num_speculative_tokens + 1)
        self.active_logit_idxs = torch.zeros(
            max_logit_idxs, dtype=torch.int32, device=torch.cuda.current_device()
        )
        self._decode_logit_idxs = torch.arange(
            max_logit_idxs, dtype=torch.int32, device=torch.cuda.current_device()
        )
        # A partial prefill chunk's last logit predicts a known prompt token, not
        # the provisional sample that is discarded after the step. The scheduler
        # permits only one partial chunk, so one stable scalar is sufficient.
        self.chunked_prefill_next_prompt_token = torch.empty(
            (), dtype=torch.int64, device=torch.cuda.current_device()
        )
        self.chunked_prefill_next_prompt_token_id = -1

        # MHA flash-attention metadata views (write-only on CPU, read-only on
        # GPU via the matching region of ContextGPUView._buf). Populated per
        # step by initialize_attention_state(); transferred as part of the
        # single coalesced H2D in transfer_bookkeeping_to_gpu().
        self._cpu_mha_query_lengths = self._cpu_bookkeeping_buf[
            _off : _off + _mha_query_lengths_bytes
        ].view(torch.int32)
        _off += _mha_query_lengths_bytes
        self._cpu_mha_cu_query_seq_lengths = self._cpu_bookkeeping_buf[
            _off : _off + _mha_cu_query_seq_lengths_bytes
        ].view(torch.int32)
        _off += _mha_cu_query_seq_lengths_bytes
        self._cpu_mha_kv_seq_lengths = self._cpu_bookkeeping_buf[
            _off : _off + _mha_kv_seq_lengths_bytes
        ].view(torch.int32)
        _off += _mha_kv_seq_lengths_bytes
        self._cpu_mha_cu_kv_seq_lengths = self._cpu_bookkeeping_buf[
            _off : _off + _mha_cu_kv_seq_lengths_bytes
        ].view(torch.int32)
        _off += _mha_cu_kv_seq_lengths_bytes
        self._cpu_mha_block_table = (
            self._cpu_bookkeeping_buf[_off : _off + _mha_block_table_bytes]
            .view(torch.int32)
            .view(self.max_requests, self.max_kv_block_count)
        )
        _off += _mha_block_table_bytes

        # Mamba varlen metadata views (hybrid models only). Populated per step
        # by MambaMetadata.compute_cpu_metadata(); transferred as part of the
        # single coalesced H2D in transfer_bookkeeping_to_gpu().
        if self.is_hybrid_model:
            _off += _mamba_align_pad
            self._cpu_mamba_batch_indices_decode = self._cpu_bookkeeping_buf[
                _off : _off + _mamba_batch_indices_decode_bytes
            ].view(self._mamba_decode_indices_dtype)
            _off += _mamba_batch_indices_decode_bytes
            self._cpu_mamba_batch_indices_prefill = self._cpu_bookkeeping_buf[
                _off : _off + _mamba_batch_indices_prefill_bytes
            ].view(torch.int32)
            _off += _mamba_batch_indices_prefill_bytes
            self._cpu_mamba_seq_idx = (
                self._cpu_bookkeeping_buf[_off : _off + _mamba_seq_idx_bytes]
                .view(torch.int32)
                .view(1, self.max_tokens)
            )
            _off += _mamba_seq_idx_bytes
            self._cpu_mamba_cu_seqlens = self._cpu_bookkeeping_buf[
                _off : _off + _mamba_cu_seqlens_bytes
            ].view(torch.int32)
            _off += _mamba_cu_seqlens_bytes
            self._cpu_mamba_cu_chunk_seqlens = self._cpu_bookkeeping_buf[
                _off : _off + _mamba_cu_chunk_seqlens_bytes
            ].view(torch.int32)
            _off += _mamba_cu_chunk_seqlens_bytes
            self._cpu_mamba_last_chunk_indices = self._cpu_bookkeeping_buf[
                _off : _off + _mamba_last_chunk_indices_bytes
            ].view(torch.int32)
            _off += _mamba_last_chunk_indices_bytes
            self._cpu_mamba_seq_idx_for_varlen = self._cpu_bookkeeping_buf[
                _off : _off + _mamba_seq_idx_for_varlen_bytes
            ].view(torch.int32)
            _off += _mamba_seq_idx_for_varlen_bytes
            self._cpu_mamba_conv_seq_idx = self._cpu_bookkeeping_buf[
                _off : _off + _mamba_conv_seq_idx_bytes
            ].view(torch.int32)
            _off += _mamba_conv_seq_idx_bytes
            self._cpu_mamba_conv_seq_start = self._cpu_bookkeeping_buf[
                _off : _off + _mamba_conv_seq_start_bytes
            ].view(torch.int32)
            _off += _mamba_conv_seq_start_bytes

        if self.gdp_num_householder > 0:
            self._cpu_gdp_chunk_indices = (
                self._cpu_bookkeeping_buf[_off : _off + _gdp_chunk_indices_bytes]
                .view(torch.int32)
                .view(self._max_gdp_chunks, 2)
            )
            _off += _gdp_chunk_indices_bytes
            self._cpu_gdp_chunk_indices_dp = (
                self._cpu_bookkeeping_buf[_off : _off + _gdp_chunk_indices_dp_bytes]
                .view(torch.int32)
                .view(self._max_gdp_chunks_dp, 2)
            )
            _off += _gdp_chunk_indices_dp_bytes
            self._cpu_gdp_chunk_offsets = self._cpu_bookkeeping_buf[
                _off : _off + _gdp_chunk_offsets_bytes
            ].view(torch.int32)
            _off += _gdp_chunk_offsets_bytes

        assert _off == _total_bytes, f"layout bug: wrote {_off} of {_total_bytes} bytes"

        # GPU view: the single interface for GPU code to read context state.
        # Populated per-step by transfer_bookkeeping_to_gpu().
        self.gpu_view = ContextGPUView(
            max_requests=self.max_requests,
            max_tokens=self.max_tokens,
            max_kv_blocks=self.max_kv_block_count,
            device=torch.cuda.current_device(),
            max_mamba_chunks=self._max_mamba_chunks,
            max_gdp_chunks=self._max_gdp_chunks,
            max_gdp_chunks_dp=self._max_gdp_chunks_dp,
            # Same presence predicate as the CPU-side GDP section above; the two
            # layouts must byte-match, so they gate on the same flag.
            has_gdp=self.gdp_num_householder > 0,
            mamba_decode_indices_dtype=(
                self._mamba_decode_indices_dtype if self.is_hybrid_model else torch.int64
            ),
        )
        self._bookkeeping_h2d_done_event = torch.cuda.Event()

        # Bind the GPU real-token-count tensor onto the NVLS dispatcher class
        # so it can mask out CUDA-graph padding tokens during routing. The
        # tensor lives inside gpu_view._buf (fixed address) and is refreshed
        # each step by transfer_bookkeeping_to_gpu(). NVLS-only — the NCCL
        # dispatcher requires equal token counts across ranks already.
        # Bound here, not in __init__: a RECOMPUTE resume rebuilds gpu_view.
        if self._nvls_dispatcher:
            NVLSAllGatherVDispatcher.set_real_token_count_tensor(self.gpu_view.real_token_count)

        if self.cache_dsa_indexer_keys:
            if self.dsa_backend == "flashinfer":
                from megatron.core.transformer.experimental_attention_variant import (
                    dsa_gqa_flashinfer,
                )

                dsa_gqa_flashinfer.require_flashinfer_dsa()
                self.dsa_metadata = FlashInferDSAMetadata(
                    max_requests=self.max_requests,
                    max_tokens=self.max_tokens,
                    max_kv_blocks=self.max_kv_block_count,
                    block_size_tokens=self.block_size_tokens,
                    max_sequence_length=self.max_sequence_length,
                    query_heads=self.dsa_query_heads,
                    index_topk=self.dsa_index_topk,
                    union_key_limits=dsa_gqa_flashinfer.union_key_limits(
                        torch.cuda.current_device(), self.dsa_query_heads, self.dsa_index_topk
                    ),
                )
            else:
                self.dsa_metadata = DSAMetadata(
                    max_requests=self.max_requests, max_tokens=self.max_tokens
                )

        # Cache of (input_ids_view, pos_ids_view) keyed by num_tokens. Instead of slicing and
        # unsqueezing on every new inference step (constructing new TensorImpls at 30-60 us),
        # we fix the underlying storage so views are reusable across steps. The number of entries
        # is bounded by the graph sizes plus eager-mode token counts, which are rounded up to
        # multiples of TOKEN_ROUNDER and capped at max_tokens / TOKEN_ROUNDER distinct values.
        self._input_position_views: Dict[int, Tuple[Tensor, Tensor]] = {}

        # Bind the shared MHA GPU views to both graph and non-graph metadata;
        # only one is active per step, so sharing storage is safe.
        self.graph_attn_metadata["mha_metadata"].bind_gpu_buffers(self.gpu_view)
        self.non_graph_attn_metadata["mha_metadata"].bind_gpu_buffers(self.gpu_view)

        # Deferred Mamba GPU operations.  Populated by add_request() /
        # update_requests() (CPU phase), executed by transfer_bookkeeping_to_gpu().
        self._pending_mamba_zeros: list = []
        self._pending_mamba_restores: list = []
        # (prefix-cache slot, live slot) pairs chosen by a planning context (see plan_prefill).
        self._pending_mamba_slot_restores: list = []

        # Deferred KV page initialization: (block ids, their allocator generations).
        # Populated wherever KV blocks are acquired (CPU phase), executed by
        # transfer_bookkeeping_to_gpu(), which stages the block ids through pinned
        # memory. One slot per block bounds a step's ids.
        self._pending_kv_pages: List[Tuple[Tensor, Tensor]] = []
        self._kv_page_ids_cpu = torch.empty(
            self.kv_block_allocator.pool_size, dtype=torch.int64, device="cpu", pin_memory=True
        )
        self._kv_page_ids_gpu = torch.empty(
            self.kv_block_allocator.pool_size, dtype=torch.int64, device=torch.cuda.current_device()
        )

        # Allocate large non-graphed buffers.
        need_static_addr = (
            self.static_kv_memory_pointers
            and self.kv_cache_management_mode != KVCacheManagementMode.PERSIST
        )

        ctx_manager = nullcontext()
        if self.unified_memory_level != 0:
            ctx_manager = torch.cuda.use_mem_pool(self.unified_memory_mempool)
        elif HAVE_TORCH_MEMORY_SAVER and need_static_addr:
            ctx_manager = torch_memory_saver.region(
                tag=self.TMS_TAG,
                enable_cpu_backup=(self.kv_cache_management_mode == KVCacheManagementMode.OFFLOAD),
            )
            self._uses_torch_memory_saver = True
        elif self.kv_cache_management_mode == KVCacheManagementMode.PERSIST:
            # Disaggregated peers read these buffers through CUDA IPC handles; FABRIC
            # handles (VMM pool) are importable across nodes of one NVLink domain.
            if self._transfer_mem_pool is None:
                self._transfer_mem_pool = create_transfer_mem_pool(
                    self.config.kv_transfer_fabric_memory,
                    self.config.disaggregation_role,
                    self.config.kv_transport_backend,
                )
                if self._transfer_mem_pool is not None and (
                    not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
                ):
                    logging.info(
                        "Disaggregated transfer buffers use a CUDA VMM pool with FABRIC "
                        "handles (cross-node NVLink reads)."
                    )
            if self._transfer_mem_pool is not None:
                ctx_manager = torch.cuda.use_mem_pool(self._transfer_mem_pool)
        with ctx_manager:
            self._allocate_memory_buffer()
            self._allocate_mamba_states()

        if isinstance(self.dsa_metadata, FlashInferDSAMetadata):
            from megatron.core.transformer.experimental_attention_variant import dsa_gqa_flashinfer

            # Compile the union core's kernels now rather than at the first prefill step (or
            # the first eager step past 256 union-core groups).
            dsa_gqa_flashinfer.warm_up_union_core(
                self.dsa_metadata,
                self.memory_buffer[0, 0],
                self.memory_buffer[1, 0],
                index_topk=self.dsa_index_topk,
            )

        # Allocate Mamba prefix cache if configured
        self.mamba_slot_allocator: Optional[MambaSlotAllocator] = None
        if (
            self.is_hybrid_model
            and self.prefix_caching_mamba_gb is not None
            and self.prefix_caching_mamba_gb > 0
            and self.config.enable_prefix_caching
        ):
            self._allocate_mamba_cache(self.prefix_caching_mamba_gb)
        elif (
            self.is_hybrid_model
            and self.config.enable_prefix_caching
            # Decode skips the cache by design; the warning is for a forgotten budget.
            and self.config.disaggregation_role != "decode"
        ):
            # Memory-only mode: prefix caching on a hybrid model without a Mamba
            # cache budget deduplicates identical KV prefixes for memory savings,
            # but does NOT cache Mamba recurrent state. Prefill skipping is
            # therefore disabled (prefix_skip_tokens is forced to 0) and every
            # token is recomputed, so results stay correct -- but the main latency
            # benefit of prefix caching is forgone. Warn so a user who expected
            # full caching knows to set prefix_caching_mamba_gb.
            logging.warning(
                "enable_prefix_caching is set on a hybrid (Mamba) model but "
                "prefix_caching_mamba_gb is not configured (got %r). Running in "
                "memory-only mode: identical KV prefixes are deduplicated for "
                "memory savings, but Mamba state caching and prefill skipping are "
                "disabled (every token is recomputed). Set prefix_caching_mamba_gb "
                "> 0 to enable full prefix caching.",
                self.prefix_caching_mamba_gb,
            )

        self._mtp_allocate_buffers()

        # Reset tensor-related metadata.
        self.reset_metadata()

    def reinitialize_inference_state_buffers(self):
        """Restore large tensors (KV cache, Mamba states) after a suspend.

        Called by the engine during `resume()`. Initial allocation is in `initialize_all_tensors()`.
        """
        if self.is_tensor_state_allocated:
            return
        self.is_tensor_state_allocated = True

        if self.kv_cache_management_mode == KVCacheManagementMode.PERSIST:
            return

        if self.unified_memory_level != 0 or self._uses_torch_memory_saver:
            # Need to bring back the memory block before we reset it.
            if self._uses_torch_memory_saver:
                tag = self.TMS_TAG
                if torch.distributed.get_rank() == 0:
                    logging.info(
                        "torch_memory_saver: resuming %s, before: %s", tag, device_memory_summary()
                    )
                torch_memory_saver.resume(tag)
                if torch.distributed.get_rank() == 0:
                    logging.info(
                        "torch_memory_saver: resumed  %s, after:  %s", tag, device_memory_summary()
                    )
            if self.kv_cache_management_mode == KVCacheManagementMode.RECOMPUTE:
                self.reset_metadata()
            return

        if self.kv_cache_management_mode == KVCacheManagementMode.OFFLOAD:
            for name, tensor in (
                (n, operator.attrgetter(n)(self)) for n in self._offloadable_tensor_names
            ):
                tensor.storage().resize_(self._offloadable_storage_sizes[name])
                tensor.copy_(self._offloadable_cpu_backups[name], non_blocking=True)
        elif self.kv_cache_management_mode == KVCacheManagementMode.RECOMPUTE:
            self.is_tensor_state_allocated = False
            self.initialize_all_tensors()

    def deallocate_inference_state_buffers(self):
        """Deallocate large tensors (KV cache, Mamba states) during suspend.

        Called by the engine during `suspend()`. Mirror to `reinitialize_inference_state_buffers()`.
        """
        if not self.is_tensor_state_allocated:
            return
        self.is_tensor_state_allocated = False

        if self.kv_cache_management_mode == KVCacheManagementMode.PERSIST:
            return

        if self.unified_memory_level != 0:
            return

        if self._uses_torch_memory_saver:
            tag = self.TMS_TAG
            if torch.distributed.get_rank() == 0:
                logging.info(
                    "torch_memory_saver: pausing %s, before: %s", tag, device_memory_summary()
                )
            torch_memory_saver.pause(tag)
            if torch.distributed.get_rank() == 0:
                logging.info(
                    "torch_memory_saver: paused  %s, after:  %s", tag, device_memory_summary()
                )
            return

        # The early-return paths above preserve addresses and their captured graphs.
        if isinstance(self.dsa_metadata, DSAMetadata):
            self.dsa_metadata.topk_workspace = None

        if self.kv_cache_management_mode == KVCacheManagementMode.OFFLOAD:
            for name, tensor in (
                (n, operator.attrgetter(n)(self)) for n in self._offloadable_tensor_names
            ):
                self._offloadable_storage_sizes[name] = tensor.storage().size()
                self._offloadable_cpu_backups[name].copy_(tensor, non_blocking=True)
                tensor.storage().resize_(0)
        elif self.kv_cache_management_mode == KVCacheManagementMode.RECOMPUTE:
            # TODO(@lmcafee): check that device == 'cuda'?
            for key in list(vars(self).keys()):
                if key == "logits_output_buffer":
                    continue
                value = getattr(self, key)
                if isinstance(value, torch.Tensor):
                    delattr(self, key)
            # The MTP scratch buffers hang off `self.mtp_metadata`, so the sweep above misses them.
            self.mtp_metadata.deallocate()
            # Likewise the ReplaySSM ring buffers, which hang off `self.mamba_replay`.
            if self.mamba_replay is not None:
                self.mamba_replay.deallocate()
            self.dsa_metadata = None

    @classmethod
    def round_up_tokens(cls, value, tp_size=None):
        """Round up to nearest multiple of `TOKEN_ROUNDER` that is also divisible by tensor model parallel size."""
        # Make sure divisible by TP size
        if tp_size is None:
            # Check if parallel state is initialized before trying to get TP size
            if parallel_state.is_initialized():
                tp_size = parallel_state.get_tensor_model_parallel_world_size()
            else:
                tp_size = 1
        token_rounder = math.ceil(cls.TOKEN_ROUNDER / tp_size) * tp_size

        return token_rounder * int(math.ceil(int(value) / token_rounder))

    @classmethod
    def round_up_requests(cls, value, tp_size=None):
        """Round up to nearest multiple of `REQUEST_ROUNDER` that is also divisible by tensor model parallel size."""
        # Make sure divisible by TP size
        if tp_size is None:
            # Check if parallel state is initialized before trying to get TP size
            if parallel_state.is_initialized():
                tp_size = parallel_state.get_tensor_model_parallel_world_size()
            else:
                tp_size = 1
        request_rounder = math.ceil(cls.REQUEST_ROUNDER / tp_size) * tp_size

        return request_rounder * int(math.ceil(int(value) / request_rounder))

    def is_static_batching(self) -> bool:
        """Is static batching? False."""
        return False

    @property
    def max_sequence_length_for_model(self) -> int:
        """Include unpublished speculative lookahead in model-forward capacity."""
        return self.max_sequence_length + self.num_speculative_tokens

    def is_decode_only(self) -> bool:
        """
        Return if this iteration we run decode only implementation.

        When CUDA graphs are active, uses padded_batch_dimensions because it
        reflects the post-expert-parallel sync state.  Otherwise falls back to
        num_prefill_requests which is always up-to-date regardless of where we
        are in the step lifecycle.
        """
        # The MTP commit pass is a varlen forward even on a pure-decode step, so it says so
        # rather than being inferred from the request counts.
        if self.mtp_metadata.is_varlen_forward:
            return False
        # The graphed commit pass is uniform (num_speculative_tokens rows per request) and is
        # captured once per request count, so it takes the decode kernel even on a mixed step.
        if self.mtp_metadata.is_graphed_commit_forward:
            return True
        if self._using_cuda_graph_this_step:
            return self.padded_batch_dimensions.prefill_req_count == 0
        return self.num_prefill_requests == 0

    def is_ep_decode_only(self) -> bool:
        """Return whether every expert-parallel rank runs a decode-only step."""
        return self._ep_decode_only and self.is_decode_only()

    def using_cuda_graph_this_step(self) -> bool:
        """Returns True if cuda graphs are being used for this step."""
        return self._using_cuda_graph_this_step

    def zero_padding_tokens(self, tensor: Tensor, sequence_parallel_rank: int = 0) -> None:
        """Zero, in place, the rows of a token-major activation that belong to padding tokens.

        Rows at or past this step's real token count are padding. Their values still reach
        the amax of FP8/FP4 GEMMs, so callers zero them before quantized layers. The count is
        read on device from ``gpu_view.real_token_count`` rather than taken from
        ``padding_slice``: a Python slice is frozen when a CUDA graph is captured, and capture
        fills the graph with dummy tokens, so slice-based zeroing would be empty on every
        replay.

        Args:
            tensor: Activation whose first dimension is the padded token dimension.
            sequence_parallel_rank: If ``tensor`` is this rank's sequence-parallel shard, the
                rank's index in the tensor-parallel group, so that local row ``i`` is treated
                as token ``i + sequence_parallel_rank * tensor.shape[0]``.
        """
        zero_padding_rows(
            tensor,
            self.gpu_view.real_token_count,
            first_token_idx=sequence_parallel_rank * tensor.shape[0],
        )

    def has_unfinished_requests(self) -> bool:
        """Test if any requests remain."""
        return self.total_request_count > 0

    def cu_query_lengths(self) -> Tuple[Tensor, int]:
        """Cumulative query sequence lengths."""
        assert self.active_attn_metadata is not None
        return (
            self.active_attn_metadata["mha_metadata"].state_data["cu_query_seq_lengths"],
            self.active_attn_metadata["mha_metadata"].state_data["max_seqlen_q"],
        )

    def cu_kv_lengths(self) -> Tuple[Tensor, Tensor, int]:
        """Cumulative key/value sequence lengths."""
        assert self.active_attn_metadata is not None
        return (
            self.active_attn_metadata["mha_metadata"].state_data["cu_kv_seq_lengths"],
            self.active_attn_metadata["mha_metadata"].state_data["kv_seq_lengths"],
            self.active_attn_metadata["mha_metadata"].state_data["max_seqlen_k"],
        )

    def get_active_sequence_lengths(self) -> Tensor:
        """Total sequence length (query + key) for active requests."""
        lengths = self.request_kv_length_offsets + self.request_query_lengths
        lengths = lengths[self.paused_request_count : self.total_request_count]
        return lengths

    def get_max_sequence_lengths(self) -> Tensor:
        """Maximum sequence length for active requests."""
        return self.request_output_lengths[self.paused_request_count : self.total_request_count]

    def get_active_request_count(self):
        """Returns the current number of active requests."""
        return self.total_request_count - self.paused_request_count

    def build_active_slices(self, batch_size: int):
        """Build the active slices of specific tensors. This is run on every forward step.

        If the context is reordered to active -> paused -> finished, this can be graphed.
        """
        padded_slice = slice(self.paused_request_count, self.paused_request_count + batch_size)

        # Request metadata all needs to be sliced.
        for label in self.request_metadata:
            self.active_request_metadata[label][:batch_size].copy_(
                self.request_metadata[label][padded_slice], non_blocking=True
            )

        torch.cumsum(
            self.request_query_lengths[padded_slice],
            dim=0,
            out=self.active_request_last_token_idxs[:batch_size],
        )
        self.active_request_last_token_idxs[:batch_size].sub_(1)

    def pad_active_slices(self):
        """Pad the active slices of specific tensors."""
        active_request_count = self.total_request_count - self.paused_request_count
        active_decode_count = self.num_decode_requests
        active_prefill_count = active_request_count - active_decode_count
        active_decode_token_count = active_decode_count * (self.num_speculative_tokens + 1)

        # Decode prefix: positions [0, 1, ..., active_decode_token_count - 1].
        self.active_logit_idxs[:active_decode_token_count].copy_(
            self._decode_logit_idxs[:active_decode_token_count]
        )

        # Prefill last-token positions: cumsum the prefill query lengths in place,
        # then shift by (active_decode_token_count - 1) to get absolute positions.
        prefill_dst = self.active_logit_idxs[
            active_decode_token_count : active_decode_token_count + active_prefill_count
        ]
        prefill_idxs = self.paused_request_count + active_decode_count
        prefill_lengths = self.request_query_lengths[prefill_idxs : self.total_request_count]
        if active_prefill_count > 0:
            prefill_cumsum = torch.cumsum(prefill_lengths, dim=0, dtype=torch.int32)
            prefill_cumsum.add_(active_decode_token_count - 1)
            prefill_dst.copy_(prefill_cumsum, non_blocking=True)

        self.active_logit_idxs[active_decode_token_count + active_prefill_count :].zero_()

        padding_request_slice = slice(active_request_count, self.padded_active_request_count)

        # Sampling metadata: pad with neutral defaults, so that the kernel early-exits.
        self.active_request_metadata["temperature"][padding_request_slice].fill_(1.0)
        self.active_request_metadata["top_k"][padding_request_slice].fill_(0)
        self.active_request_metadata["top_p"][padding_request_slice].fill_(0.0)
        self.active_request_metadata["is_greedy"][padding_request_slice].fill_(False)
        # Padded gather indices fan in to row 0 harmlessly when used by FlashInfer.
        self.active_request_last_token_idxs[padding_request_slice].fill_(0)

    def _clear_input_id_padding(self) -> None:
        """Restore zero-filled padding without touching active VLM ``-1`` placeholders."""
        self.token_to_input_ids[self.padding_slice].zero_()

    def append_key_value_cache(self, layer_number: int, key: Tensor, value: Tensor) -> None:
        """Append to KV cache.

        Args:
            layer_number (int): Layer number.
            key (Tensor): Key tensor.
            value (Tensor): Value tensor.
        """
        if self.mtp_metadata.forward_active:
            # Redirect the MTP draft attention to its reserved KV-buffer slot regardless of the
            # inner layer's layer_number (which reuses decoder numbering for router/aux-loss).
            attention_layer_number = self.mtp_kv_layer_slot
        else:
            attention_layer_number = self.layer_map[layer_number - 1]

        if triton_append_key_value_cache is not None and not self.cache_mla_latent:
            # currently does not support MLA latent cache
            return triton_append_key_value_cache(
                layer_number=attention_layer_number,
                key=key,
                value=value,
                memory_buffer=self.memory_buffer,
                padded_active_token_count=self.padded_active_token_count,
                token_to_block_idx=self.gpu_view.token_to_block_idx,
                token_to_local_position_within_kv_block=self.gpu_view.token_to_local_position_within_kv_block,
                dummy_block_idx=self.kv_block_allocator.dummy_block_idx,
            )

        block_idx = self.gpu_view.token_to_block_idx[: self.padded_active_token_count]
        local_kv_seq_idx = self.gpu_view.token_to_local_position_within_kv_block[
            : self.padded_active_token_count
        ]

        if not self.cache_mla_latent:
            assert key.size(1) == 1 and value.size(1) == 1

        key = key.squeeze(1)
        # There is no value cache in FlashMLA/absorption
        if not self.cache_mla_latent:
            value = value.squeeze(1)

        if self.cache_mla_latent:
            # We pass the kv_concat as the key in cache_mla_latent
            kv_concat = key
            self.memory_buffer[attention_layer_number, block_idx, local_kv_seq_idx] = kv_concat[
                : self.padded_active_token_count
            ]
        else:
            self.memory_buffer[0, attention_layer_number, block_idx, local_kv_seq_idx] = key[
                : self.padded_active_token_count
            ]
            self.memory_buffer[1, attention_layer_number, block_idx, local_kv_seq_idx] = value[
                : self.padded_active_token_count
            ]

    def key_value_cache(self, layer_number: int) -> Tuple[Tensor, Optional[Tensor], Tensor]:
        """Read from KV cache.

        Args:
            layer_number (int): Layer number.

        Return:
            (Tuple[Tensor, Tensor, Tensor]) The key and value pointer tensors that point
            to blocks within the block-level memory buffer as well as the block table.
        """
        if self.mtp_metadata.forward_active:
            attention_layer_number = self.mtp_kv_layer_slot
        else:
            attention_layer_number = self.layer_map[layer_number - 1]

        assert self.active_attn_metadata is not None

        if self.cache_mla_latent:
            return (
                self.memory_buffer[attention_layer_number],
                None,
                self.active_attn_metadata["mha_metadata"].state_data["block_table"],
            )
        else:
            return (
                self.memory_buffer[0, attention_layer_number],
                self.memory_buffer[1, attention_layer_number],
                self.active_attn_metadata["mha_metadata"].state_data["block_table"],
            )

    def append_dsa_key_cache(self, layer_number: int, key: Tensor) -> None:
        """Append learned simplified-indexer keys to their paged cache."""
        assert self.cache_dsa_indexer_keys, "DSA indexer key cache is not enabled."
        attention_layer_number = self.layer_map[layer_number - 1]
        block_idx = self.gpu_view.token_to_block_idx[: self.padded_active_token_count]
        local_kv_seq_idx = self.gpu_view.token_to_local_position_within_kv_block[
            : self.padded_active_token_count
        ]

        if key.dim() == 4:
            assert key.size(1) == 1 and key.size(2) == 1
            key = key.squeeze(1).squeeze(1)
        elif key.dim() == 3:
            assert key.size(1) == 1
            key = key.squeeze(1)

        self.dsa_memory_buffer[attention_layer_number, block_idx, local_kv_seq_idx] = key[
            : self.padded_active_token_count
        ]

    def dsa_key_cache(self, layer_number: int) -> Tuple[Tensor, Tensor]:
        """Return a layer's learned indexer-key cache and active block table."""
        assert self.cache_dsa_indexer_keys, "DSA indexer key cache is not enabled."
        attention_layer_number = self.layer_map[layer_number - 1]
        assert self.active_attn_metadata is not None
        return (
            self.dsa_memory_buffer[attention_layer_number],
            self.active_attn_metadata["mha_metadata"].state_data["block_table"],
        )

    def mamba_states_cache(
        self, layer_number: int, intermediate: bool = False
    ) -> Tuple[Tensor, Tensor]:
        """Returns the Mamba state tensors for the given layer."""
        assert self.is_hybrid_model, "Only hybrid models have Mamba state tensors"

        mamba_layer_number = self.layer_map[layer_number - 1]
        if intermediate:
            conv_state = self.mamba_intermediate_conv_states[mamba_layer_number]
            # In ReplaySSM mode there is no full intermediate SSM buffer.
            ssm_state = (
                None
                if self.mamba_replay is not None
                else self.mamba_intermediate_ssm_states[mamba_layer_number]
            )
        else:
            conv_state = self.mamba_conv_states[mamba_layer_number]
            ssm_state = self.mamba_ssm_states[mamba_layer_number]

        return (conv_state, ssm_state)

    # =========================================================================
    # Mamba prefix cache infrastructure
    # =========================================================================

    def _allocate_mamba_cache(self, mamba_gb: float) -> None:
        """Allocate the Mamba state cache for prefix caching.

        Args:
            mamba_gb: GPU memory budget in GB for the cache.
        """
        import math as _math

        conv_size = _math.prod(self.mamba_conv_states_shape) * self.mamba_conv_states_dtype.itemsize
        ssm_size = _math.prod(self.mamba_ssm_states_shape) * self.mamba_ssm_states_dtype.itemsize
        per_slot_bytes = self.num_mamba_layers * (conv_size + ssm_size)
        total_bytes = int(mamba_gb * 1024**3)

        # Two GPU buffer families with the same per-slot footprint are charged to
        # this budget, and both are allocated below only once the checks pass:
        #   - "durable" cache:  MambaSlotAllocator.ssm_states / conv_states, sized
        #                       to `max_slots` slots (computed below).
        #   - "scratch" buffers: PrefixCachedMambaMetadata.intermediate_ssm_out /
        #                       intermediate_conv_out,
        #                       fixed CUDA-graph-safe staging for intermediate-state
        #                       extraction, sized to the per-step token-budget cap
        #                       `scratch_slots` = max_mamba_intermediate_states_per_step.
        # The scratch is not part of the durable cache but consumes the same
        # per-slot bytes, so reserve it from the budget up front before sizing the
        # durable cache; otherwise total usage silently exceeds mamba_gb (and can
        # OOM) when scratch_slots > max_slots.
        scratch_slots = self.max_mamba_intermediate_states_per_step
        scratch_bytes = scratch_slots * per_slot_bytes
        max_slots = (total_bytes - scratch_bytes) // per_slot_bytes  # durable slots
        local_max_slots = max_slots

        # Prefix-cache state is replicated across pipeline stages. Use the
        # smallest stage-local capacity so identical cache operations produce
        # identical block-to-slot mappings on every stage. A recurrent prefix
        # is executable only when all stages retain its state, so additional
        # slots on an individual stage would not increase usable cache capacity.
        if get_pg_size(self.pipeline_parallel_group) > 1:
            max_slots_tensor = torch.tensor(
                max_slots, dtype=torch.int64, device=torch.cuda.current_device()
            )
            torch.distributed.all_reduce(
                max_slots_tensor,
                op=torch.distributed.ReduceOp.MIN,
                group=self.pipeline_parallel_group,
            )
            max_slots = int(max_slots_tensor.item())

        if max_slots < 1:
            if local_max_slots >= 1:
                raise ValueError(
                    f"Mamba prefix cache budget (prefix_caching_mamba_gb={mamba_gb:.4g} GB) "
                    f"has room for {local_max_slots} durable slots on this pipeline stage, but "
                    f"another stage has room for fewer than one. Cache capacity is mirrored to "
                    f"the minimum across stages; increase prefix_caching_mamba_gb, reduce "
                    f"max_tokens, or rebalance the Mamba layers."
                )
            raise ValueError(
                f"Mamba prefix cache budget (prefix_caching_mamba_gb={mamba_gb:.4g} GB) "
                f"is too small. The CUDA-graph extraction scratch reserves "
                f"{scratch_bytes / 1024**3:.4g} GB ({scratch_slots} slots x "
                f"{per_slot_bytes / 1024:.1f} KB/slot), leaving room for "
                f"fewer than one durable cache slot. Increase prefix_caching_mamba_gb "
                f"to at least {(scratch_bytes + per_slot_bytes) / 1024**3:.4g} GB, or "
                f"reduce max_tokens."
            )

        self.mamba_metadata.allocate_scratch_buffers(
            num_mamba_layers=self.num_mamba_layers,
            conv_states_shape=self.mamba_conv_states_shape,
            ssm_states_shape=self.mamba_ssm_states_shape,
            conv_states_dtype=self.mamba_conv_states_dtype,
            ssm_states_dtype=self.mamba_ssm_states_dtype,
        )
        shared = self._shared_cache
        self.mamba_slot_allocator = MambaSlotAllocator(
            context=self,
            max_slots=max_slots,
            num_mamba_layers=self.num_mamba_layers,
            conv_states_shape=self.mamba_conv_states_shape,
            ssm_states_shape=self.mamba_ssm_states_shape,
            conv_states_dtype=self.mamba_conv_states_dtype,
            ssm_states_dtype=self.mamba_ssm_states_dtype,
            prefix_cache_registry=self.prefix_cache_registry,
            shared_states=(
                None
                if shared is None
                else (shared["mamba_cache_conv_states"], shared["mamba_cache_ssm_states"])
            ),
        )

        logging.info(
            "Mamba prefix cache: %d durable slots (%.3f GB) + %d scratch slots "
            "(%.3f GB) = %.3f GB total within %.3f GB budget, per-slot %.1f KB",
            max_slots,
            max_slots * per_slot_bytes / 1024**3,
            scratch_slots,
            scratch_bytes / 1024**3,
            (max_slots + scratch_slots) * per_slot_bytes / 1024**3,
            mamba_gb,
            per_slot_bytes / 1024,
        )

    def apply_fused_qk_rotary_emb(
        self, query: Tensor, key: Tensor, cos_sin_emb: Tensor, config: TransformerConfig
    ) -> Tuple[Tensor, Tensor]:
        """
        Apply rotary embedding to query and key tensors using flashinfer's fused rope.
        Args:
            query (Tensor): Query tensor.
            key (Tensor): Key tensor.
            cos_sin_emb (Tensor): Rotary embeddings.
            config (TransformerConfig): Transformer config.

        Return:
            (Tuple[Tensor, Tensor]) Query and Key tensors after applying rotary embeddings.
        """
        assert self.use_flashinfer_fused_rope, "flashinfer fused rope is not enabled"
        n = self.padded_active_token_count
        num_q_heads, head_size = query.shape[-2], query.shape[-1]
        num_k_heads = key.shape[-2]

        if head_size == 16 and not config.rotary_interleaved:
            # FlashInfer's NeoX D16 vector crosses the half-head boundary and reads other heads.
            rotary_dim = cos_sin_emb.shape[-1]
            cos, sin = cos_sin_emb[self.gpu_view.token_to_pos_ids[:n]].float().chunk(2, dim=-1)
            cos, sin = cos[:, None, None, :], sin[:, None, None, :]

            def rotate(tensor):
                first, second = tensor[:n, ..., :rotary_dim].float().chunk(2, dim=-1)
                return torch.cat(
                    (
                        first * cos - second * sin,
                        second * cos + first * sin,
                        tensor[:n, ..., rotary_dim:],
                    ),
                    dim=-1,
                ).to(tensor.dtype)

            return rotate(query), rotate(key)

        # use .view instead of .reshape to avoid extra transpose operations
        query_rope, key_rope = flashinfer.rope.apply_rope_with_cos_sin_cache(
            positions=self.gpu_view.token_to_pos_ids[:n],
            query=query[:n].reshape(n, num_q_heads * head_size),
            key=key[:n].reshape(n, num_k_heads * head_size),
            head_size=head_size,
            cos_sin_cache=cos_sin_emb,
            is_neox=not config.rotary_interleaved,
        )
        return query_rope.reshape(n, 1, num_q_heads, head_size), key_rope.reshape(
            n, 1, num_k_heads, head_size
        )

    def apply_rotary_emb_query(
        self,
        query: Tensor,
        query_emb: Tensor,
        config: TransformerConfig,
        cu_seqlens_q: Tensor,
        cp_group: torch.distributed.ProcessGroup,
        mscale: float = 1.0,
    ) -> Tensor:
        """Apply rotary embedding to query tensor.

        Args:
            query (Tensor): Query tensor.
            query_emb (Tensor): Query rotary embeddings.
            config (TransformerConfig): Transformer config.
            cu_seqlens_q (Tensor): Cumulative sequence lengths.
            cp_group (torch.distributed.ProcessGroup): Process group for context parallel.

        Return:
            (Tensor) Query tensor after applying rotary embeddings.
        """
        n = self.padded_active_token_count
        query_seq_idx = self.gpu_view.token_to_pos_ids[:n]
        query_emb = query_emb[query_seq_idx]
        # Frequencies are already selected per token, including decode offsets.
        # Passing cu_seqlens again would reindex them by request-local positions
        # (and mis-handle padding). Use the token-aligned SBHD path for THD Q too.
        query_tokens = query[:n]
        packed_query = query_tokens.dim() == 3
        rotated_query = apply_rotary_pos_emb(
            t=query_tokens.unsqueeze(1) if packed_query else query_tokens,
            freqs=query_emb[:n],
            config=config,
            cu_seqlens=None,
            cp_group=cp_group,
            mscale=mscale,
            mla_rotary_interleaved=config.multi_latent_attention,
        )
        query[:n] = rotated_query.squeeze(1) if packed_query else rotated_query
        return query

    def apply_rotary_emb_key(
        self,
        key: Tensor,
        key_emb: Tensor,
        config: TransformerConfig,
        cp_group: torch.distributed.ProcessGroup,
        mscale: float = 1.0,
    ) -> Tensor:
        """Apply rotary embedding to key tensor.

        Args:
            key (Tensor): Key tensor.
            key_emb (Tensor): Key rotary embeddings.
            config (TransformerConfig): Transformer config.
            cp_group (torch.distributed.ProcessGroup): Process group for context parallel.

        Return:
            (Tensor) Key tensor after applying rotary embeddings.
        """
        n = self.padded_active_token_count
        key_seq_idx = self.gpu_view.token_to_position_in_request[:n]
        key_emb = key_emb[key_seq_idx]
        if self.is_decode_only():
            if key.shape[0] != n:
                raise AssertionError(
                    f"apply_rotary_emb_key: key.shape[0]={key.shape[0]} != n={n}; "
                    f"padded_active_request_count={self.padded_active_request_count}, "
                    f"active_token_count={self.active_token_count}, total_request_count={self.total_request_count}, "
                    f"paused_request_count={self.paused_request_count}"
                )
            key = apply_rotary_pos_emb(
                t=key[:n],
                freqs=key_emb[:n],
                config=config,
                cp_group=cp_group,
                mscale=mscale,
                mla_rotary_interleaved=config.multi_latent_attention,
            )
        else:
            key[:n] = apply_rotary_pos_emb(
                t=key[:n],
                freqs=key_emb[:n],
                config=config,
                cp_group=cp_group,
                mscale=mscale,
                mla_rotary_interleaved=config.multi_latent_attention,
            )
        return key

    def set_ep_zmq_communicator(self, communicator) -> None:
        """Attach an EP-group ZMQ communicator for CPU-side sync collectives.

        When set, match_graph_config() uses this communicator's
        sync_all_reduce_max() to perform the EP batch-dimension MAX reduction on
        the CPU instead of launching a NCCL AllReduce kernel on the compute
        stream. Expected to be called once by the inference engine after both
        the context and the communicator have been created.

        Args:
            communicator: AsyncZMQCommunicator over the EP process group.
        """
        self._ep_zmq_communicator = communicator

    def reset_attention_state(self) -> None:
        """Reset state used within attention, after each step."""
        # Attention metadata reset is now handled by MHAMetadata.reset()
        for attn_metadata in self.non_graph_attn_metadata.values():
            attn_metadata.reset()
        for attn_metadata in self.graph_attn_metadata.values():
            attn_metadata.reset()
        self.active_attn_metadata = None
        dsa_metadata = getattr(self, "dsa_metadata", None)
        if dsa_metadata is not None:
            dsa_metadata.reset()

        if self.is_hybrid_model:
            self.mamba_metadata.reset_varlen_metadata()

    def reset_mamba_state(self) -> None:
        """Reset state used within Mamba layers."""
        if self.is_hybrid_model:
            self.mamba_metadata.reset()

    def add_dummy_requests_parallel(
        self, requests: Sequence[DynamicInferenceRequest], *, count_as_prefill: bool = True
    ) -> None:
        """Fast path to add dummy requests without allocating real KV blocks."""

        if not requests:
            return

        num_new_requests = len(requests)
        if self.total_request_count + num_new_requests > self.max_requests:
            raise RequestOverflowError(requests[-1].request_id)

        lengths: List[int] = []
        num_tokens_to_generate: List[int] = []
        request_ids: List[int] = []
        prompt_tokens: List[Tensor] = []
        metadata_cols: List[List] = [[] for _ in self.request_metadata_types]

        for req in requests:
            assert isinstance(
                req, DynamicInferenceRequest
            ), "add_dummy_requests_parallel expects DynamicInferenceRequest objects"
            assert (
                req.finished_chunk_token_count == 0
            ), "chunked requests are not supported in add_dummy_requests_parallel"
            assert req.remaining_prompt_tokens is not None, "request missing prompt tokens"
            assert req.sampling_params is not None, "request missing sampling params"
            prefill_chunk_length = req.remaining_prompt_length
            assert prefill_chunk_length > 0, "request without prompt tokens is not supported"
            lengths.append(prefill_chunk_length)
            num_tokens_to_generate.append(req.sampling_params.num_tokens_to_generate)
            request_ids.append(req.request_id)
            prompt_tokens.append(
                req.remaining_prompt_tokens.to(
                    device=self.token_to_input_ids.device, dtype=self.token_to_input_ids.dtype
                )
            )
            for i, m in enumerate(req.tracked_metadata):
                metadata_cols[i].append(m)

        total_new_tokens = sum(lengths)
        if self.active_token_count + total_new_tokens > self.max_tokens:
            raise TokenOverflowError(requests[-1].request_id)

        device = self.request_ids.device
        lengths_tensor = torch.tensor(
            lengths, dtype=self.request_query_lengths.dtype, device=device
        )
        tokens_to_generate_tensor = torch.tensor(
            num_tokens_to_generate, dtype=self.request_query_lengths.dtype, device=device
        )
        request_ids_tensor = torch.tensor(request_ids, dtype=self.request_ids.dtype, device=device)

        block_counts = torch.div(
            lengths_tensor + (self.block_size_tokens - 1),
            self.block_size_tokens,
            rounding_mode="floor",
        )

        start_request_idx = self.total_request_count
        end_request_idx = start_request_idx + num_new_requests
        request_slice = slice(start_request_idx, end_request_idx)

        self.request_ids[request_slice] = request_ids_tensor
        self.request_query_lengths[request_slice] = lengths_tensor
        self.request_in_prefill_status_tensor[request_slice] = 1
        self.request_output_lengths[request_slice] = lengths_tensor + tokens_to_generate_tensor
        self.request_kv_length_offsets[request_slice] = 0
        self.mtp_metadata.reset_request_rows(request_slice)
        self.request_kv_block_counts[request_slice] = block_counts
        for i, (label, dtype) in enumerate(self.request_metadata_types):
            self.request_metadata[label][request_slice] = torch.tensor(
                metadata_cols[i], dtype=dtype, device='cpu'
            )

        dummy_block_idx = self.kv_block_allocator.dummy_block_idx
        self.request_last_kv_block_id[request_slice] = dummy_block_idx
        self.request_last_kv_block_offset[request_slice] = torch.remainder(
            lengths_tensor - 1, self.block_size_tokens
        )

        kv_block_view = self.request_to_kv_block_ids[request_slice]
        kv_block_view.fill_(-1)
        block_counts_list = block_counts.tolist()
        for row, block_count in enumerate(block_counts_list):
            kv_block_view[row, :block_count] = dummy_block_idx

        token_start = self.active_token_count
        token_end = token_start + total_new_tokens
        token_slice = slice(token_start, token_end)

        concatenated_tokens = torch.cat(prompt_tokens, dim=0)
        assert concatenated_tokens.numel() == total_new_tokens
        self.token_to_input_ids[token_slice] = concatenated_tokens

        lengths_long = lengths_tensor.to(dtype=torch.long)
        request_indices = torch.arange(
            start_request_idx,
            end_request_idx,
            device=self.token_to_request_idx.device,
            dtype=self.token_to_request_idx.dtype,
        )
        token_request_indices = torch.repeat_interleave(
            request_indices.to(dtype=torch.long), lengths_long
        )
        self.token_to_request_idx[token_slice] = token_request_indices

        max_length = int(lengths_tensor.max().item())
        position_template = torch.arange(
            max_length,
            device=self.token_to_position_in_request.device,
            dtype=self.token_to_position_in_request.dtype,
        )
        expanded_positions = position_template.unsqueeze(0).expand(num_new_requests, -1)
        mask = position_template.unsqueeze(0) < lengths_long.unsqueeze(1)
        positions = expanded_positions[mask]
        assert positions.numel() == total_new_tokens
        self.token_to_position_in_request[token_slice] = positions
        self.token_to_pos_ids[token_slice] = positions
        self.token_to_local_position_within_kv_block[token_slice] = torch.remainder(
            positions, self.block_size_tokens
        )
        self.token_to_block_idx[token_slice] = dummy_block_idx

        if self.is_hybrid_model:
            for logical_idx, request_idx in enumerate(range(start_request_idx, end_request_idx)):
                mamba_idx = self.mamba_metadata.allocate_slot()
                if mamba_idx is None:
                    raise ContextOverflowError(
                        requests[logical_idx].request_id, "No Mamba slots available"
                    )
                self._pending_mamba_zeros.append(mamba_idx)
                self.mamba_metadata.request_to_mamba_state_idx[request_idx] = mamba_idx

        self.active_token_count = token_end
        self.total_request_count = end_request_idx
        if count_as_prefill:
            self.num_prefill_requests += num_new_requests

    def add_dummy_requests_for_cudagraph_capture(
        self, graph_dimensions: InferenceBatchDimensions
    ) -> None:
        """
        Adds dummy requests to reflect the number of prefill and decode requests in the graph config.
        These are using during cuda graph captures.
        """
        prefill_tokens = graph_dimensions.token_count - (
            graph_dimensions.decode_req_count * (self.num_speculative_tokens + 1)
        )

        # Pre-construct shared objects (safe due to deep copy in DynamicInferenceRequest.__post_init__)
        shared_sampling_params = SamplingParams(num_tokens_to_generate=1, termination_id=-1)
        shared_decode_tokens = torch.zeros(
            self.num_speculative_tokens + 1, dtype=torch.long, device='cpu'
        )

        decode_requests = [
            DynamicInferenceRequest(
                request_id=i,
                prompt_tokens=shared_decode_tokens,
                sampling_params=shared_sampling_params,
            )
            for i in range(graph_dimensions.decode_req_count)
        ]
        self.add_dummy_requests_parallel(decode_requests, count_as_prefill=False)
        if graph_dimensions.prefill_req_count == 0:
            self.num_prefill_requests = 0
            return

        per_prefill_tokens = prefill_tokens // graph_dimensions.prefill_req_count
        rem_prefill_tokens = prefill_tokens % graph_dimensions.prefill_req_count

        # If there are remaining prefill tokens, we evenly distribute them to the prefill requests
        # starting from the first prefill request until we run out of remaining prefill tokens

        prefill_token_counts = [
            per_prefill_tokens + (1 if i < rem_prefill_tokens else 0)
            for i in range(graph_dimensions.prefill_req_count)
        ]

        assert per_prefill_tokens > 0
        # Create a single large tensor and slice from it for each prefill request
        max_prefill_tokens = per_prefill_tokens + (1 if rem_prefill_tokens > 0 else 0)
        shared_prefill_tokens = torch.zeros(max_prefill_tokens, dtype=torch.long, device='cpu')

        prefill_requests = [
            DynamicInferenceRequest(
                request_id=i + graph_dimensions.decode_req_count,
                prompt_tokens=shared_prefill_tokens[: prefill_token_counts[i]],
                sampling_params=shared_sampling_params,
            )
            for i in range(graph_dimensions.prefill_req_count)
        ]
        self.add_dummy_requests_parallel(prefill_requests)
        self.num_prefill_requests = graph_dimensions.prefill_req_count

    @property
    def num_decode_requests(self) -> int:
        """
        Returns the number of decode requests.
        """
        return self.total_request_count - self.paused_request_count - self.num_prefill_requests

    def add_dummy_requests_for_expert_parallel_step(
        self, graph_dimensions: InferenceBatchDimensions
    ) -> None:
        """Minimal context setup so an EP rank with no real requests can replay
        an already-captured cuda graph without crashing or corrupting memory.

        This is the fast alternative to add_dummy_requests_for_cudagraph_capture
        (which goes through the heavyweight add_dummy_requests_parallel path).

        We setup minimal state such that initialize_attention_state and the forward
        pass can run without error.

        Called AFTER the EP sync so graph_dimensions reflects the agreed-upon graph.
        """
        # The dummy request takes row 0 and the step ends with a context reset, so no request
        # may be resident (evict_overflow_paused_requests never leaves paused requests without
        # an active one).
        assert (
            self.paused_request_count == 0
        ), f"EP dummy step with {self.paused_request_count} paused requests resident"
        N_decode = graph_dimensions.decode_req_count
        N_prefill = graph_dimensions.prefill_req_count
        N = N_decode + N_prefill
        tokens_per_decode_request = self.num_speculative_tokens + 1
        T = graph_dimensions.token_count
        dummy_block_idx = self.kv_block_allocator.dummy_block_idx

        # 1. Request counts and token count.
        self.total_request_count = N
        self.active_token_count = T
        self.num_prefill_requests = N_prefill

        # 2. Per-request state consumed by initialize_attention_state().
        #    Decode requests come first, followed by prefill requests.
        self.request_query_lengths[0:N_decode].fill_(tokens_per_decode_request)
        if N_prefill > 0:
            prefill_tokens = T - N_decode * tokens_per_decode_request
            per_prefill_tokens = prefill_tokens // N_prefill
            rem_prefill_tokens = prefill_tokens % N_prefill
            self.request_query_lengths[N_decode:N].fill_(per_prefill_tokens)
            if rem_prefill_tokens > 0:
                self.request_query_lengths[N_decode : N_decode + rem_prefill_tokens] += 1

        self.request_kv_length_offsets[0:N].fill_(0)
        self.mtp_metadata.reset_request_rows(slice(0, N))
        self.request_to_kv_block_ids[0:N, 0] = dummy_block_idx

        # 3. Token-level state consumed by the triton KV append kernel.
        # Dummy slots are active, so initialize their embedding IDs explicitly.
        self.token_to_input_ids[0:T].zero_()
        self.token_to_block_idx[0:T] = dummy_block_idx
        # Compute per-request token positions: e.g. query_lengths [3,2] -> [0,1,2,0,1]
        query_lengths = self.request_query_lengths[0:N]
        starts = torch.cumsum(query_lengths, dim=0) - query_lengths
        # Per-token start offset: e.g. starts [0,3], query_lengths [3,2] -> [0,0,0,3,3]
        per_token_start = torch.repeat_interleave(starts, query_lengths)
        positions = torch.arange(T, device=query_lengths.device) - per_token_start
        self.token_to_local_position_within_kv_block[0:T] = torch.remainder(
            positions, self.block_size_tokens
        )

        if self.is_hybrid_model:
            # 4. token_to_request_idx: needed by mamba_metadata.update() for hybrid models.
            self.token_to_request_idx[0:T] = torch.repeat_interleave(
                torch.arange(
                    0,
                    N,
                    device=self.token_to_request_idx.device,
                    dtype=self.token_to_request_idx.dtype,
                ),
                self.request_query_lengths[0:N],
            )

            # 5. An EP dummy step has one synthetic decode request. Its output is discarded, so
            # the dedicated slot can be reused without request allocation or handoff retention.
            if self.mamba_metadata.dummy_state_idx is not None:
                assert N == 1, "The reserved recurrent-state dummy slot supports one request"
            else:
                # No request is resident (asserted above), so a slot can be held outside the
                # request rows only by a chunked prefill request between chunks or, with KV
                # transfer, by a handoff (which reserves the dummy slot instead).
                dummy_slots = self.mamba_metadata.batch_allocate_slots(N)
                assert dummy_slots is not None, (
                    f"No free recurrent-state slots for {N} expert-parallel dummy request(s); "
                    f"{self.mamba_metadata.mamba_state_free_slot_count} free, "
                    f"chunked prefill request {self.chunked_prefill_request_id}"
                )
                self.mamba_metadata.request_to_mamba_state_idx[0:N] = dummy_slots
                # Queue them for zeroing like every other allocation site so the deferred Mamba
                # ops (state zeroing + ReplaySSM cursor reset) treat them uniformly.
                self._pending_mamba_zeros.extend(dummy_slots.tolist())

    def initialize_attention_state(
        self,
        *,
        construct_graph_dimensions: Optional[InferenceBatchDimensions] = None,
        is_expert_parallel_dummy_cuda_graph_step: bool = False,
        transfer_bookkeeping_to_gpu: bool = True,
        record_bookkeeping_done_event: bool = False,
    ) -> Optional[torch.cuda.Event]:
        """Initialize attention state so that every layer can use it.

        Args:
            construct_graph_dimensions (Optional[InferenceBatchDimensions]):
                The graph config to use for constructing the cuda graphs.
            is_expert_parallel_dummy_cuda_graph_step (bool):
                Whether this is a dummy expert model parallel step.
            transfer_bookkeeping_to_gpu (bool): Whether to publish the prepared
                CPU bookkeeping snapshot to GPU before returning. Legacy
                callers publish immediately; async scheduling binds the GPU
                views here and publishes their values later.
            record_bookkeeping_done_event (bool): Whether to record an event
                after the bookkeeping H2D transfer.

        Returns:
            Optional[torch.cuda.Event]: Event marking bookkeeping H2D
                completion, or `None` when no event was requested or no
                transfer was performed.
        """
        # Launch deferred Mamba GPU ops first (state zeroing/restore) so they
        # overlap with the CPU work below.  These are non-blocking GPU kernels.
        self._execute_pending_mamba_ops()

        self.is_creating_cuda_graphs = construct_graph_dimensions is not None
        assert not (
            self.is_creating_cuda_graphs and is_expert_parallel_dummy_cuda_graph_step
        ), "Dummy expert model parallel steps should not be creating cuda graphs."

        # If in CUDA graph creation mode, add dummy requests for CUDA graph capture.
        # EP dummy requests are added AFTER the EP sync below.
        if self.is_creating_cuda_graphs:
            self.add_dummy_requests_for_cudagraph_capture(construct_graph_dimensions)
        elif is_expert_parallel_dummy_cuda_graph_step:
            self.add_dummy_requests_for_expert_parallel_step(
                InferenceBatchDimensions(
                    token_count=self.num_speculative_tokens + 1,
                    prefill_req_count=0,
                    decode_req_count=1,
                )
            )

        batch_dimensions = InferenceBatchDimensions(
            token_count=self.active_token_count,
            prefill_req_count=self.num_prefill_requests,
            decode_req_count=self.num_decode_requests,
        )

        self.batch_dimensions = batch_dimensions

        best_graph = CUDAGraphBatchDimensionBuilder.match_graph_config(
            batch_dimensions,
            self.cuda_graph_batch_dimensions_list,
            strict=self.is_hybrid_model,
            ep_group=self.expert_model_parallel_group,
            match_ep_token_counts=self._nccl_ep_dispatcher or self._training_ep_dispatcher,
            ep_zmq_communicator=self._ep_zmq_communicator,
            num_speculative_tokens=self.num_speculative_tokens,
        )
        if self._sync_ep_decode_only:
            self._ep_decode_only = (
                InferenceBatchDimensions.adjust_batch_dims_for_expert_parallelism(
                    batch_dimensions,
                    ep_group=self.expert_model_parallel_group,
                    ep_zmq_communicator=self._ep_zmq_communicator,
                )
                is not None
            )
            # Decode graphs may have been captured with the token bound, so a decode-only
            # rank must not replay one while another EP rank is prefilling.
            if not self._ep_decode_only and best_graph is not None:
                if best_graph.prefill_req_count == 0:
                    best_graph = None
        self._using_cuda_graph_this_step = best_graph is not None

        if construct_graph_dimensions is not None:
            assert self._using_cuda_graph_this_step

        if self.using_cuda_graph_this_step():
            self.padded_batch_dimensions = best_graph
        else:
            if self.is_decode_only():
                if self.num_speculative_tokens > 0:
                    padded_decode_req_count = min(
                        self.max_requests, self.round_up_requests(self.num_decode_requests)
                    )
                    padded_token_count = padded_decode_req_count * (self.num_speculative_tokens + 1)
                else:
                    padded_token_count = min(
                        self.max_tokens,
                        self.max_requests,
                        self.round_up_tokens(self.active_token_count),
                    )
                    padded_decode_req_count = padded_token_count
                padded_prefill_req_count = 0
            else:
                padded_token_count = min(
                    self.max_tokens, self.round_up_tokens(self.active_token_count)
                )
                target_padding_req_count = min(
                    self.max_requests,
                    self.round_up_requests(self.total_request_count - self.paused_request_count),
                )
                padded_decode_req_count = self.num_decode_requests
                padded_prefill_req_count = target_padding_req_count - padded_decode_req_count
            self.padded_batch_dimensions = InferenceBatchDimensions(
                token_count=padded_token_count,
                prefill_req_count=padded_prefill_req_count,
                decode_req_count=padded_decode_req_count,
            )
        self.padded_active_token_count = self.padded_batch_dimensions.token_count
        self.padded_active_request_count = self.padded_batch_dimensions.req_count
        self.padding_slice = slice(self.active_token_count, self.padded_active_token_count)
        self._clear_input_id_padding()

        self.build_active_slices(
            min(self.padded_active_request_count, self.max_requests - self.paused_request_count)
        )
        self.pad_active_slices()

        # Update token position indexes.
        self.token_to_block_idx[self.active_token_count : self.padded_active_token_count] = (
            self.kv_block_allocator.dummy_block_idx
        )
        self.token_to_local_position_within_kv_block[
            self.active_token_count : self.padded_active_token_count
        ] = 0
        self.token_to_position_in_request[
            self.active_token_count : self.padded_active_token_count
        ] = 0

        self.active_attn_metadata = (
            self.graph_attn_metadata  # type: ignore[assignment]
            if self.using_cuda_graph_this_step()
            else self.non_graph_attn_metadata  # type: ignore[assignment]
        )

        # Update cu_query_seq_lengths, max_seqlen_q.
        active_slice = slice(self.paused_request_count, self.total_request_count)
        query_lengths_view = self.request_query_lengths[active_slice]
        request_kv_length_offsets_view = self.request_kv_length_offsets[active_slice]
        request_to_kv_block_ids_view = self.request_to_kv_block_ids[active_slice]

        attn_dimensions = batch_dimensions
        if self.using_cuda_graph_this_step():
            # Treat some decode requests as prefill requests to fit the cuda graph batch dimension.
            if batch_dimensions.decode_req_count > self.padded_batch_dimensions.decode_req_count:
                total_req = batch_dimensions.req_count
                adjusted_decode_req_count = self.padded_batch_dimensions.decode_req_count
                adjusted_prefill_req_count = total_req - adjusted_decode_req_count
                attn_dimensions = InferenceBatchDimensions(
                    token_count=batch_dimensions.token_count,
                    prefill_req_count=adjusted_prefill_req_count,
                    decode_req_count=adjusted_decode_req_count,
                )

        assert self.active_attn_metadata is not None

        # Compute MHA metadata directly into the pinned CPU section of
        # _cpu_bookkeeping_buf. The single coalesced H2D in
        # transfer_bookkeeping_to_gpu() covers these fields along with the rest
        # of the bookkeeping state, so no ephemeral tensors and no per-field
        # cudaMemcpyAsyncs.
        real_bs = attn_dimensions.req_count
        padded_bs = self.padded_batch_dimensions.req_count
        mha = self.active_attn_metadata["mha_metadata"]

        # Query lengths: [0:real_bs] real data, [real_bs:padded_bs] zero pad.
        self._cpu_mha_query_lengths[:real_bs] = query_lengths_view[:real_bs]
        if real_bs < padded_bs:
            self._cpu_mha_query_lengths[real_bs:padded_bs] = 0

        # Cumulative query lengths (padded slots repeat cu[real_bs]).
        self._cpu_mha_cu_query_seq_lengths[0] = 0
        if real_bs > 0:
            self._cpu_mha_cu_query_seq_lengths[1 : real_bs + 1] = torch.cumsum(
                query_lengths_view[:real_bs], dim=0
            )
        if real_bs < padded_bs:
            self._cpu_mha_cu_query_seq_lengths[real_bs + 1 : padded_bs + 1] = (
                self._cpu_mha_cu_query_seq_lengths[real_bs]
            )

        # KV sequence lengths: [0:real_bs] = kv_offsets + query_lengths.
        self._cpu_mha_kv_seq_lengths[:real_bs] = (
            request_kv_length_offsets_view[:real_bs] + query_lengths_view[:real_bs]
        )
        if real_bs < padded_bs:
            self._cpu_mha_kv_seq_lengths[real_bs:padded_bs] = 0

        # Cumulative KV lengths.
        self._cpu_mha_cu_kv_seq_lengths[0] = 0
        if real_bs > 0:
            self._cpu_mha_cu_kv_seq_lengths[1 : real_bs + 1] = torch.cumsum(
                self._cpu_mha_kv_seq_lengths[:real_bs], dim=0
            )
        if real_bs < padded_bs:
            self._cpu_mha_cu_kv_seq_lengths[real_bs + 1 : padded_bs + 1] = (
                self._cpu_mha_cu_kv_seq_lengths[real_bs]
            )

        # Block table: [0:real_bs] real, [real_bs:padded_bs] = dummy block.
        self._cpu_mha_block_table[:real_bs] = request_to_kv_block_ids_view[:real_bs]
        if real_bs < padded_bs:
            self._cpu_mha_block_table[real_bs:padded_bs] = self.kv_block_allocator.dummy_block_idx
        # Real rows must avoid having a -1 sentinel in their trailing columns,
        # because the kernel treats the -1 sentinel as a real value.
        # We cannot avoid writing -1 into `request_to_kv_block_ids`; other logic needs it.
        # The only option is to overwrite the -1 with a dummy block index via `masked_fill`.
        if real_bs > 0:
            _real_rows = self._cpu_mha_block_table[:real_bs]
            # masked_fill_ over the pinned int32 view: no index_put/nonzero
            # temporaries on the per-step CPU path.
            _real_rows.masked_fill_(_real_rows < 0, self.kv_block_allocator.dummy_block_idx)

        # Max sequence lengths (Python scalars; consumed as kernel launch args).
        if not self.using_cuda_graph_this_step() and real_bs > 0:
            # NonGraphedMHAMetadata: use actual max values.
            max_seqlen_q = self._cpu_mha_query_lengths[:real_bs].max().item()
            max_seqlen_k = self._cpu_mha_kv_seq_lengths[:real_bs].max().item()
            # Prefill batches take the varlen kernel, where FlashAttention-2 reads
            # max_seqlen_q == 1 as one query token per sequence and, under GQA, reshapes q
            # assuming total_q == num_seqs; padding breaks that. Raising the bound is safe.
            if self.num_prefill_requests > 0:
                max_seqlen_q = max(2, max_seqlen_q)
        else:
            # GraphedMHAMetadata: use conservative bounds.
            if self.padded_batch_dimensions.prefill_req_count == 0:
                max_seqlen_q = self.num_speculative_tokens + 1
            else:
                max_seqlen_q = max(2, self.padded_batch_dimensions.token_count)
            max_seqlen_k = mha.max_seqlen
        if not self.using_cuda_graph_this_step() and real_bs == 0:
            max_seqlen_q = self.num_speculative_tokens + 1
            max_seqlen_k = 1
        assert self.is_decode_only() or max_seqlen_q > 1, (
            "a batch routed to the varlen attention kernel must publish max_seqlen_q > 1, "
            f"got {max_seqlen_q}"
        )

        # Bind state_data to GPU views now. set_state_data() only creates Python
        # slice references into the GPU buffer (no GPU reads), so it's safe to
        # call before the H2D in transfer_bookkeeping_to_gpu(). This guarantees
        # that callers reading state_data["block_table"] etc. between
        # initialize_attention_state() and transfer_bookkeeping_to_gpu() see
        # populated entries (the actual data fill happens at the H2D).
        mha.set_state_data(
            padded_active_request_count=padded_bs,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
        )

        if self.cache_dsa_indexer_keys:
            # The triton backend's plan also splits off the leading decode requests.
            extra = {}
            if isinstance(self.dsa_metadata, DSAMetadata):
                extra["num_decode_requests"] = attn_dimensions.decode_req_count
            else:
                # Only prefill requests can take the FlashInfer plan's prefill tiles, so size them
                # by the graph's padded prefill count (the step's own when eager), not every request.
                extra["padded_prefill_requests"] = (
                    self.padded_batch_dimensions.prefill_req_count
                    if self.using_cuda_graph_this_step()
                    else attn_dimensions.prefill_req_count
                )
            self.dsa_metadata.update(
                self._cpu_mha_query_lengths[:real_bs].tolist(),
                self._cpu_mha_kv_seq_lengths[:real_bs].tolist(),
                **extra,
                padded_tokens=self.padded_active_token_count,
                padded_requests=padded_bs,
                decode_only=self.is_decode_only(),
            )

        if self.is_hybrid_model:
            # Mamba metadata update is deferred to transfer_bookkeeping_to_gpu()
            # because it writes to GPU buffers. Store the parameters here.
            # intermediate_offsets_gpu / intermediate_counts_gpu get the CPU-side
            # slices here; H2D transfer happens in transfer_bookkeeping_to_gpu().
            intermediate_offsets_gpu = None
            intermediate_counts_gpu = None
            if isinstance(self.mamba_metadata, PrefixCachedMambaMetadata):
                intermediate_offsets_gpu, intermediate_counts_gpu = (
                    self.mamba_metadata.get_intermediate_cpu_data(self)
                )
            active_mamba_indices = self.mamba_metadata.request_to_mamba_state_idx[active_slice]
            if (
                is_expert_parallel_dummy_cuda_graph_step
                and self.mamba_metadata.dummy_state_indices is not None
            ):
                active_mamba_indices = self.mamba_metadata.dummy_state_indices
            self._pending_mamba_transfer = self.mamba_metadata.compute_cpu_metadata(
                active_mamba_indices=active_mamba_indices,
                token_to_request_idx=self.token_to_request_idx[: self.active_token_count],
                cpu_cu_query=self._cpu_mha_cu_query_seq_lengths,
                batch_dimensions=attn_dimensions,
                padded_batch_dimensions=self.padded_batch_dimensions,
                enable_chunked_prefill=self.is_chunked_prefill_enabled(),
                intermediate_offsets_gpu=intermediate_offsets_gpu,
                intermediate_counts_gpu=intermediate_counts_gpu,
            )

        if self.moe_enable_routing_replay:
            if (
                self.config.async_sched_mode == AsyncScheduleMode.ASYNC
                or self.using_cuda_graph_this_step()
            ):
                self.moe_routing_metadata.enable_static_buffer_recording()
            else:
                self.moe_routing_metadata.disable_static_buffer_recording()

        # Flip NCCLAllGather dispatcher's path selector to not use allgathers.
        # _nccl_ep_dispatcher already implies ep_size > 1, so no extra EP guard.
        if self._nccl_ep_dispatcher:
            NCCLAllGatherDispatcher._use_allgather_v = not self.using_cuda_graph_this_step()

        # Flush any Mamba ops queued by add_dummy_requests_for_cudagraph_capture
        # (warmup) or add_dummy_requests_for_expert_parallel_step (EP dummy step).
        # The earlier call at the top drained ops queued by add_request() before
        # this function ran; this call covers ops queued during the function.
        # No-op when the queue is already empty (regular non-warmup steps).
        self._execute_pending_mamba_ops()

        # Record whether this step produces real output — false on CUDA-graph
        # capture (warmup) or dummy EP steps. Used by transfer_bookkeeping_to_gpu
        # to publish real_token_count=0 so MoE routing masks all padding tokens.
        self._bookkeeping_no_real_work = (
            construct_graph_dimensions is not None or is_expert_parallel_dummy_cuda_graph_step
        )

        # Preserve the existing behavior for callers that do not publish explicitly.
        if transfer_bookkeeping_to_gpu:
            return self.transfer_bookkeeping_to_gpu(record_done_event=record_bookkeeping_done_event)
        return None

    def _execute_pending_mamba_ops(self) -> None:
        """Execute Mamba GPU operations deferred from add_request() / update_requests().

        This runs at the start of initialize_attention_state() so that all GPU
        Mamba state is correct before the forward pass.
        """
        if not (
            self._pending_mamba_restores
            or self._pending_mamba_slot_restores
            or self._pending_mamba_zeros
        ):
            return

        # ReplaySSM: any slot that is (re)initialized — zeroed for a new request or
        # restored from the prefix cache — starts with an empty ring buffer. The
        # restored/zeroed state is the checkpoint; cursors must reset with it.
        if self.mamba_replay is not None:
            self.mamba_replay.reset_slots(
                [m for _, _, m in self._pending_mamba_restores]
                + [m for _, m in self._pending_mamba_slot_restores]
                + list(self._pending_mamba_zeros)
            )

        if self._pending_mamba_slot_restores:
            cache_slots, live_slots = zip(*self._pending_mamba_slot_restores)
            self.mamba_slot_allocator.restore_slots_to_live(list(cache_slots), list(live_slots))
            self._pending_mamba_slot_restores.clear()

        # Restore cached Mamba state to live buffers.  On failure, fall back to zeroing.
        for request_idx, block_id, mamba_idx in self._pending_mamba_restores:
            restored = self.mamba_slot_allocator.restore_to_live(request_idx, block_id)
            if not restored:
                self._pending_mamba_zeros.append(mamba_idx)
        self._pending_mamba_restores.clear()

        # Batch-zero newly allocated Mamba slots.
        if self._pending_mamba_zeros:
            device = self.mamba_conv_states.device
            indices = torch.tensor(self._pending_mamba_zeros, dtype=torch.long, device=device)
            self.mamba_conv_states[:, indices] = 0.0
            self.mamba_ssm_states[:, indices] = 0.0
            self._pending_mamba_zeros.clear()

    def transfer_bookkeeping_to_gpu(
        self, skip_token_input_ids: bool = False, record_done_event: bool = False
    ) -> Optional[torch.cuda.Event]:
        """Batch transfer CPU bookkeeping state to GPU staging buffers.

        Legacy steps call this from initialize_attention_state(). Async
        scheduling instead delays publication until after preparation and the
        GPU sample-to-input copy. Legacy transfers block because the pinned CPU
        source is re-staged in place. Async scheduling requests an event-tracked
        non-blocking copy and synchronizes that event before reusing the source.

        The bookkeeping fields are backed by one contiguous pinned CPU buffer
        and one contiguous GPU buffer; a single memcpy covers the whole
        transfer. Request-level staging slots are refreshed from the persistent
        CPU tensors immediately before the H2D (GPU reads them at `[:n_active]`
        while CPU bookkeeping keeps them at `[paused_count:total_count)`).

        Args:
            skip_token_input_ids (bool): If true, leave
                `gpu_view.token_to_input_ids` unchanged while copying the rest
                of the bookkeeping buffer.
            record_done_event (bool): Whether to record and return an event after
                an asynchronous bookkeeping transfer.

        Returns:
            Optional[torch.cuda.Event]: Event marking H2D completion, or `None`
                when no event was requested.
        """
        n_active = self.total_request_count - self.paused_request_count
        active_slice = slice(self.paused_request_count, self.total_request_count)
        padded_active = max(n_active, self.padded_active_request_count)

        # Refresh request-level staging slots from the persistent CPU source.
        # CPU-to-CPU slice assignment on pinned memory (~15 KB total for 6
        # 4-byte fields at max_requests=624). Negligible vs. the launch overhead
        # we save by merging the H2D memcpys into 1.
        self._staging_request_in_prefill_status[:n_active] = self.request_in_prefill_status_tensor[
            active_slice
        ]
        self._staging_request_query_lengths[:n_active] = self.request_query_lengths[active_slice]
        self._staging_request_kv_length_offsets[:n_active] = self.request_kv_length_offsets[
            active_slice
        ]
        # Sampling-parameter staging slots: read from `active_request_metadata`,
        # which `build_active_slices` + `pad_active_slices` already populated for
        # `[:padded_active]` (active values + neutral padding defaults).
        self._staging_temperature[:padded_active] = self.active_request_metadata["temperature"][
            :padded_active
        ]
        self._staging_top_k[:padded_active] = self.active_request_metadata["top_k"][:padded_active]
        self._staging_top_p[:padded_active] = self.active_request_metadata["top_p"][:padded_active]
        self._staging_is_greedy[:padded_active] = self.active_request_metadata["is_greedy"][
            :padded_active
        ]

        # Full-iteration CUDA graphs may have captured GPU consumers with the
        # padded graph request count. Keep those padded staging rows bounded so
        # graph replay never builds indices from stale request lengths.
        if n_active < padded_active:
            self._staging_request_in_prefill_status[n_active:padded_active] = 0
            self._staging_request_query_lengths[n_active:padded_active] = 0
            self._staging_request_kv_length_offsets[n_active:padded_active] = 0

        # Real (unpadded) token count for this step. CUDA-graph replay pads
        # the token dim to a captured size; MoE routing reads this on GPU and
        # rewrites padding rows' routing entries to -1 so they don't go to
        # any expert. Set to 0 on CUDA-graph capture / dummy EP steps so
        # every row gets masked out.
        self._staging_real_token_count[0] = (
            0 if self._bookkeeping_no_real_work else self.batch_dimensions.token_count
        )

        # Zero the KV pages acquired since the last publish before this step's
        # forward writes them.
        self._zero_pending_kv_pages()

        # Coalesced H2D: one copy for the entire bookkeeping buffer.
        # Copying the whole (max_tokens + max_requests)-sized buffer including
        # unused slots is cheap (~71 KB total, ~3-5 us on PCIe Gen4) and saves
        # redundant launch overheads vs. per-field copies. Async scheduling
        # decode steps skip token_to_input_ids here because sampled tokens are
        # already GPU-resident and copied directly into the GPU input buffer.
        if skip_token_input_ids:
            token_to_input_ids_offset = (
                self.token_to_input_ids.numel() * self.token_to_input_ids.element_size()
            )
        else:
            token_to_input_ids_offset = 0
        # Only event-tracked callers may leave the copy in flight; legacy callers
        # block before the pinned CPU source can be re-staged.
        self.gpu_view._buf[token_to_input_ids_offset:].copy_(
            self._cpu_bookkeeping_buf[token_to_input_ids_offset:], non_blocking=record_done_event
        )

        # MHA metadata GPU views were already bound to state_data in
        # initialize_attention_state(); the H2D above populates the underlying
        # bytes. Nothing else to do here for MHA.

        if self.cache_dsa_indexer_keys:
            self.dsa_metadata.transfer(
                self.active_attn_metadata["mha_metadata"].state_data["block_table"],
                non_blocking=record_done_event,
            )

        # Mamba metadata: copy pre-computed CPU tensors to GPU buffers.
        if hasattr(self, '_pending_mamba_transfer') and self._pending_mamba_transfer is not None:
            self.mamba_metadata.load_from_cpu(self._pending_mamba_transfer)
            self._pending_mamba_transfer = None

        done_event = None
        if record_done_event:
            done_event = self._bookkeeping_h2d_done_event
            done_event.record(torch.cuda.current_stream())

        return done_event

    def copy_async_sched_sample_to_forward(
        self, sampled_tokens_cuda: Tensor, sampled_mtp_tokens_cuda: Optional[Tensor] = None
    ) -> None:
        """Populate GPU input token IDs from sampled CUDA tokens for async scheduling.

        Async scheduling keeps sampled tokens GPU-resident for the next decode
        forward. CPU bookkeeping is prepared independently and published later;
        this direct GPU copy populates the live input-ID view without waiting
        for the sample's CPU copy.

        Args:
            sampled_tokens_cuda (Tensor): 1D CUDA tensor containing one sampled
                token per active decode request.
            sampled_mtp_tokens_cuda (Optional[Tensor]): MTP draft tokens with shape
                ``[num_speculative_tokens, active_request_count]``.
        """
        active_request_count = self.total_request_count - self.paused_request_count

        if self.num_speculative_tokens > 0:
            expected_shape = (self.num_speculative_tokens, active_request_count)
            if sampled_mtp_tokens_cuda is None or tuple(sampled_mtp_tokens_cuda.shape) != (
                expected_shape
            ):
                actual_shape = (
                    None if sampled_mtp_tokens_cuda is None else sampled_mtp_tokens_cuda.shape
                )
                raise RuntimeError(
                    f"Expected MTP draft token shape {expected_shape}, got {actual_shape}."
                )

        tokens_per_request = self.num_speculative_tokens + 1
        token_count = active_request_count * tokens_per_request
        grouped_tokens = self.gpu_view.token_to_input_ids[:token_count].view(
            active_request_count, tokens_per_request
        )
        grouped_tokens[:, 0].copy_(sampled_tokens_cuda, non_blocking=True)
        if sampled_mtp_tokens_cuda is not None:
            grouped_tokens[:, 1:].copy_(sampled_mtp_tokens_cuda.transpose(0, 1), non_blocking=True)
        if token_count < self.padded_active_token_count:
            self.gpu_view.token_to_input_ids[token_count : self.padded_active_token_count].zero_()

    def reset_tensors(self) -> None:
        """Fill all bookkeeping tensors with sentinel values."""

        # Reset request indexes.
        self.request_ids.fill_(-1)
        self.request_query_lengths.fill_(0)
        self.request_output_lengths.fill_(0)
        self.request_kv_length_offsets.fill_(0)
        self.request_kv_block_counts.fill_(0)
        self.request_last_kv_block_id.fill_(-1)
        self.mtp_metadata.reset_request_rows()
        self.request_last_kv_block_offset.fill_(0)
        self.request_to_kv_block_ids.fill_(-1)
        self.request_in_prefill_status_tensor.fill_(-1)

        # Reset request metadata.
        for metadata_tensor in self.request_metadata.values():
            metadata_tensor.fill_(0)

        # Reset token indexes.
        self.token_to_input_ids.fill_(0)
        self.token_to_pos_ids.fill_(0)
        self.token_to_request_idx.fill_(-1)
        self.token_to_position_in_request.fill_(0)
        self.token_to_block_idx.fill_(-1)
        self.token_to_local_position_within_kv_block.fill_(0)

    def reset_metadata(
        self, preserve_prefix_cache: bool = False, *, preserve_counters: bool = False
    ) -> None:
        """Reset all bookkeeping state: counters, block allocator, attention/mamba state.

        This must be called after ``initialize_all_tensors()`` and after any
        suspend/resume cycle to bring the context back to a clean state.

        Args:
            preserve_prefix_cache: When True, keep the KV block allocator's prefix-cache
                state (hash index, ref counts, cached blocks) intact. Used by the idle
                ``dummy_forward`` path, which only needs to clear the transient one-token
                step state -- wiping the allocator there would destroy cross-request prefix
                reuse for any subsequent request (the engine idles between requests at low
                concurrency, especially with EP > 1).
            preserve_counters: When True, keep engine-step, prefix-cache clock,
                prefill-token, and async-scheduling counters intact.
        """
        # There is no prefix-cache state to preserve when caching is disabled.
        preserve_prefix_cache = preserve_prefix_cache and self.enable_prefix_caching

        # Reset request/token counts.
        self.total_request_count = 0
        self.active_token_count = 0
        if not preserve_counters:
            self.lifetime_prefill_token_count = 0
            self.async_sched_step_count = 0
            self.async_sched_compaction_step_count = 0
        self.paused_request_count = 0
        self.batch_dimensions = InferenceBatchDimensions(
            token_count=0, prefill_req_count=0, decode_req_count=0
        )
        self.padded_batch_dimensions = InferenceBatchDimensions(
            token_count=0, prefill_req_count=0, decode_req_count=0
        )
        self.padded_active_token_count = 0
        self.padded_active_request_count = 0
        self.paused_tokens = None
        self.paused_speculative_tokens = None

        # Reset attention, mamba, and block allocator state.
        self.reset_attention_state()
        self.reset_mamba_state()
        if not preserve_prefix_cache:
            self.kv_block_allocator.reset()
            # The dummy block is never acquired, so it is queued here. Padding rows, and the
            # block-table columns past a row's last block, point at it; a kernel must not read
            # it for a real row. Padding tokens map to it, but the fused MHA append skips their
            # writes, so it would otherwise keep whatever the pool held when allocated.
            self._queue_kv_page_zeroing([self.kv_block_allocator.dummy_block_idx])
        self.request_to_kv_block_ids.fill_(-1)

        # Reset chunked prefill state. The MTP draft-KV boundary carry is keyed to the request
        # named here, so it dies with it -- otherwise a request that restarts at a new offset
        # after this reset could still match a carry describing its pre-reset chunk.
        self.chunked_prefill_request_id = -1
        self.mtp_metadata.invalidate_chunk_boundary()
        self.num_prefill_requests = 0
        self._using_cuda_graph_this_step = False
        self.is_creating_cuda_graphs = False
        self.padded_batch_dimensions = InferenceBatchDimensions(
            token_count=0, prefill_req_count=0, decode_req_count=0
        )

        # Reset VLM data.
        # Guarded because tests can construct via __new__ and skip __init__.
        getattr(self, "_request_to_image_embeddings", {}).clear()
        getattr(self, "_request_to_image_token_mask", {}).clear()
        getattr(self, "_request_to_image_token_count", {}).clear()

    def reset(
        self, preserve_prefix_cache: bool = False, *, preserve_counters: bool = False
    ) -> None:
        """Reset entire context.

        This method does:
        - Fill all GPU tensors with sentinel values.
        - Reset active/paused request/token counts to zero.
        - Reset available blocks to entire memory.

        This method is useful after cuda graph warmup iterations, where the
        context's memory buffer is referenced by the cuda graph system and
        cannot be deallocated.

        Args:
            preserve_prefix_cache: When True, keep the KV and Mamba prefix-cache
                state (hash indices and cached blocks/slots) intact. Used by
                the idle ``dummy_forward`` path so an idle step between requests does
                not destroy cross-request prefix reuse.
            preserve_counters: When True, keep engine-step, prefix-cache clock,
                prefill-token, and async-scheduling counters intact.
        """
        # There is no prefix-cache state to preserve when caching is disabled.
        preserve_prefix_cache = preserve_prefix_cache and self.enable_prefix_caching
        self.dynamo_helper.discard_pending_kv_stored_events()
        self.reset_tensors()
        self.reset_metadata(
            preserve_prefix_cache=preserve_prefix_cache, preserve_counters=preserve_counters
        )

        if not preserve_counters:
            self.step_count = 0
            self.prefix_cache_lru_clock = 0

        # Reset Mamba cache state.
        if not preserve_prefix_cache and self.mamba_slot_allocator is not None:
            self.mamba_slot_allocator.reset()
        if not preserve_prefix_cache:
            self.dynamo_helper.notify_kv_cache_cleared()

    def current_input_and_position_ids(
        self, *, num_warmup_tokens: Optional[int] = None
    ) -> Tuple[Tensor, Tensor]:
        """Flattened input and position IDs for forward pass.

        Args:
            num_warmup_tokens (Optional[int]): Number of tokens to return for
                warming up cuda graphs. Must be less than or equal to
                `max_tokens`.

        Return:
            (Tuple[Tensor, Tensor]) Flattened active input and position IDs.
        """
        num_tokens = num_warmup_tokens or self.padded_active_token_count
        assert num_tokens >= self.padded_batch_dimensions.decode_req_count * (
            self.num_speculative_tokens + 1
        )
        cached = self._input_position_views.get(num_tokens)
        if cached is not None:
            return cached
        input_ids = self.gpu_view.token_to_input_ids[:num_tokens].unsqueeze(0)
        pos_ids = self.gpu_view.token_to_pos_ids[:num_tokens].unsqueeze(0)
        cached = (input_ids, pos_ids)
        self._input_position_views[num_tokens] = cached
        return cached

    def speculative_required_logit_indices(self) -> Tensor:
        """Token-level indices needed for speculative decode verification.

        Returns all decode token positions (base + speculative) concatenated
        with the last token position of each prefill request.

        Return:
            (Tensor) 1-D indices into the packed token sequence, length
            ``num_decode_requests * (num_speculative_tokens + 1) + num_prefill_requests``
            in eager, or the equivalent padded count under non-eager.
        """
        return self.active_logit_idxs[: self.num_last_token_logits]

    @property
    def num_last_token_logits(self) -> int:
        """Number of rows produced by `last_token_logits` for the current step.

        Single source of truth for the bound: one row per request, with
        `(num_speculative_tokens + 1)` rows per decode request when MTP is active.
        """
        if self.num_speculative_tokens > 0:
            if self._using_cuda_graph_this_step:
                return (
                    self.padded_batch_dimensions.decode_req_count
                    * (self.num_speculative_tokens + 1)
                    + self.padded_batch_dimensions.prefill_req_count
                )
            else:
                return (
                    self.num_decode_requests * (self.num_speculative_tokens + 1)
                    + self.num_prefill_requests
                )
        else:
            if self._using_cuda_graph_this_step:
                return self.padded_active_request_count
            else:
                return self.total_request_count - self.paused_request_count

    def last_token_logits(self, logits: Tensor) -> Tensor:
        """Select the logit positions needed for token generation.

        When speculative decoding is active, decode requests need logits for all
        their tokens (base + speculative) for verification, while prefill requests
        only need the last token logit. This avoids materializing the full
        vocab-sized logits for every prefill token, which causes large memory
        spikes during prefill-heavy batches.

        Args:
            logits (Tensor): Output logits of forward pass, shape [1, S, H].

        Return:
            (Tensor) Selected logits, shape [N, H], where N == num_last_token_logits.
        """
        # todo: @lmcafee, remove these asserts?
        assert logits.size(0) == 1, f"logits.size(0) ({tuple(logits.shape)}) != 1"
        assert logits.size(1) == self.padded_active_token_count, (
            f"logits.size(1) ({tuple(logits.shape)}) != "
            f"padded_active_token_count ({self.padded_active_token_count})."
        )
        return logits.squeeze(0)[self.active_logit_idxs[: self.num_last_token_logits], :]

    def _find_mamba_match_count(
        self, req: DynamicInferenceRequest, start_block: int, end_block: int
    ) -> int:
        """Find the farthest cached Mamba state within a chunk-local block range.

        Mamba state restore is only valid for blocks that the current chunk also
        assigns from the KV cache. Chunked prefill can schedule a prompt prefix
        that is shorter than the farthest cached full-prompt Mamba boundary, so
        this helper intentionally uses the same block domain as KV matching.
        """
        if self.mamba_slot_allocator is None or not req.precomputed_block_hashes:
            return 0

        end_block = min(end_block, len(req.precomputed_block_hashes))
        if start_block >= end_block:
            return 0

        hashes = req.precomputed_block_hashes[start_block:end_block]
        return self.prefix_cache_registry.match_mamba_farthest(hashes)

    @staticmethod
    def _prompt_logprobs_top_n(req: DynamicInferenceRequest) -> Optional[int]:
        """Return the top-N width of the prompt log-probs `req` needs, or None."""
        sampling_params = req.sampling_params
        if not sampling_params.return_log_probs or sampling_params.skip_prompt_log_probs:
            return None
        return sampling_params.top_n_logprobs

    def _compute_prefix_match(
        self,
        req: DynamicInferenceRequest,
        prefill_chunk_length: int,
        record_mamba_match: bool = False,
    ) -> "PrefixMatch":
        """Compute prefix match results and skip counts for a request chunk.

        Shared by check_availability (budget checks) and add_request (execution).

        Args:
            req: Request being scheduled.
            prefill_chunk_length: Number of prompt tokens considered in this chunk.
            record_mamba_match: If True, store the chunk-local executable Mamba
                match count on the request for diagnostics/tests.

        Returns:
            (PrefixMatch): The blocks to inherit, the pool draw, and this chunk's skip counts.
        """
        finished = req.finished_chunk_token_count
        already_allocated_blocks = (finished + self.block_size_tokens - 1) // self.block_size_tokens
        overall_required_blocks = (
            finished + prefill_chunk_length + self.block_size_tokens - 1
        ) // self.block_size_tokens
        speculative_reserve_blocks = self._mtp_prefill_reserve_blocks(req, prefill_chunk_length)
        # Fast path: skip all prefix matching when disabled.
        if not self.enable_prefix_caching:
            return PrefixMatch(
                matched_block_ids=[],
                num_blocks_from_pool=max(
                    0,
                    overall_required_blocks + speculative_reserve_blocks - already_allocated_blocks,
                ),
                speculative_reserve_blocks=speculative_reserve_blocks,
                already_allocated_blocks=already_allocated_blocks,
                overall_required_blocks=overall_required_blocks,
                prefix_skip_tokens=0,
                effective_prefill_chunk_length=prefill_chunk_length,
            )

        matched_block_ids, _ = self._find_kv_match_count(
            req, already_allocated_blocks, overall_required_blocks
        )

        matched_block_ids, mtp_backed_off_blocks, mtp_declined_block_id = (
            self._mtp_trim_prefix_match(req, matched_block_ids, already_allocated_blocks)
        )

        num_matched = len(matched_block_ids)

        # A skipped token's prompt log-prob must come from its block, so a request
        # that needs prompt log-probs may skip only blocks that have them cached.
        num_skippable = num_matched
        prompt_logprobs_top_n = self._prompt_logprobs_top_n(req)
        if prompt_logprobs_top_n is not None and num_matched > 0:
            num_skippable = (
                self.kv_block_allocator.match_prompt_logprob_blocks(
                    matched_block_ids,
                    already_allocated_blocks,
                    req.prompt_tokens,
                    prompt_logprobs_top_n,
                )
                if prompt_logprobs_top_n <= MAX_CACHED_PROMPT_TOP_N_LOGPROBS
                else 0
            )

        block_aligned = finished % self.block_size_tokens == 0
        if num_skippable > 0 and block_aligned:
            prefix_skip_tokens = min(
                num_skippable * self.block_size_tokens, prefill_chunk_length - 1
            )
        else:
            prefix_skip_tokens = 0

        # Hybrid models can skip tokens only when the first chunk restores a
        # matching Mamba state. Continuation chunks carry live state from the
        # previous chunk and must compute every subsequent recurrent transition,
        # even when their attention KV blocks are already cached.
        if self.is_hybrid_model and self.mamba_slot_allocator is not None and finished == 0:
            num_mamba_matched = self._find_mamba_match_count(
                req=req,
                start_block=already_allocated_blocks,
                end_block=already_allocated_blocks + num_skippable,
            )
            if record_mamba_match:
                req._mamba_num_matched_blocks = num_mamba_matched
            assert (
                num_mamba_matched <= num_skippable
            ), f"Mamba match ({num_mamba_matched}) > skippable KV match ({num_skippable})"
            if num_mamba_matched > 0 and block_aligned:
                raw_skip = num_mamba_matched * self.block_size_tokens
                if raw_skip >= prefill_chunk_length:
                    # Back off to previous block with cached Mamba state
                    backed_off_blocks = self.prefix_cache_registry.find_mamba_backoff(
                        req.precomputed_block_hashes, num_mamba_matched - 1
                    )
                    prefix_skip_tokens = backed_off_blocks * self.block_size_tokens
                else:
                    prefix_skip_tokens = raw_skip
            else:
                prefix_skip_tokens = 0
        elif self.is_hybrid_model or self.pipeline_has_recurrent_layers:
            # A stage without recurrent layers in a hybrid pipeline follows the
            # recurrent stages' rule, so every stage skips the same prompt tokens.
            if record_mamba_match:
                req._mamba_num_matched_blocks = 0
            prefix_skip_tokens = 0

        # A continuation chunk holding the MTP boundary carry must start at `finished`, where
        # the carry is consumable, so it inherits its matched blocks without skipping them.
        if self.enable_mtp_kv_cache and self.mtp_metadata.chunk_boundary_req_id == req.request_id:
            prefix_skip_tokens = 0

        # A one-token chunk is fine: `initialize_attention_state` keeps max_seqlen_q >= 2
        # for any batch containing prefill.

        effective_prefill_chunk_length = prefill_chunk_length - prefix_skip_tokens
        num_blocks_from_pool = max(
            0,
            overall_required_blocks
            + speculative_reserve_blocks
            - already_allocated_blocks
            - num_matched,
        )

        return PrefixMatch(
            matched_block_ids=matched_block_ids,
            num_blocks_from_pool=num_blocks_from_pool,
            already_allocated_blocks=already_allocated_blocks,
            overall_required_blocks=overall_required_blocks,
            prefix_skip_tokens=prefix_skip_tokens,
            effective_prefill_chunk_length=effective_prefill_chunk_length,
            backed_off_blocks=mtp_backed_off_blocks,
            speculative_reserve_blocks=speculative_reserve_blocks,
            mtp_declined_block_id=mtp_declined_block_id,
        )

    def check_availability(
        self, req: DynamicInferenceRequest, prefill_chunk_length: Optional[int] = None
    ) -> Tuple[bool, bool, bool]:
        """
        Check if the request can be added to the context.

        Args:
            req (DynamicInferenceRequest): Request to check.
            prefill_chunk_length (Optional[int]): Prompt tokens in the chunk to admit.
                Defaults to the whole remaining prompt.
        """
        request_can_be_added = (
            self.total_request_count < self.max_requests and self.paused_request_count == 0
        )
        # Hybrid models also need a free recurrent-state slot. The slot pool has one
        # entry per request row, but with KV transfer slots can be held by state that
        # owns no row: a prefill engine keeps a finished handoff's slot until the
        # decode peer has read it, and a decode engine reserves a slot for each
        # incoming handoff before that request is admitted. A free row therefore does
        # not imply a free slot, and add_request would fail mid-allocation without
        # this check. Without KV transfer, the only slot held outside the counted rows
        # is a chunked prefill request's between chunks: update_requests hides its row
        # past total_request_count until the next chunk re-adds it, but keeps its slot.
        if self.is_hybrid_model:
            has_free_mamba_slot = self.mamba_metadata.mamba_state_free_slot_count > 0
            if not self.kv_transfer_enabled and request_can_be_added:
                assert has_free_mamba_slot or (
                    self.chunked_prefill_request_id != -1
                    and self.get_index_of_chunked_prefill_request(safe=True) == -1
                ), (
                    "A free request row has no free Mamba state slot, but only KV transfer "
                    "or a hidden chunked prefill request may hold slots outside request rows"
                )
            request_can_be_added &= has_free_mamba_slot

        if prefill_chunk_length is None:
            prefill_chunk_length = req.remaining_prompt_length

        match = self._compute_prefix_match(req, prefill_chunk_length)
        matched_block_ids = match.matched_block_ids
        num_blocks_from_pool = match.num_blocks_from_pool

        request_tokens_can_be_added = (
            self.active_token_count + match.effective_prefill_chunk_length <= self.max_tokens
        )
        # add_request pins the inherited matches before allocating. Only matches that
        # are currently evictable (ref_count == 0) count against the evictable
        # pool; matches already pinned by another in-flight request are not in
        # get_evictable_block_count() and pinning them frees nothing. Reserve only
        # the ref_count == 0 matches so availability is not under-reported.
        potential_matched_count = 0
        if matched_block_ids:
            matched_tensor = torch.tensor(matched_block_ids, dtype=torch.int32, device='cpu')
            potential_matched_count = int(
                (self.kv_block_allocator.pc_state.block_ref_counts[matched_tensor] == 0).sum()
            )
        kv_cache_available = self.kv_block_allocator.is_memory_available(
            num_blocks_from_pool, potential_matched_count=potential_matched_count
        )
        return request_can_be_added, request_tokens_can_be_added, kv_cache_available

    def _find_kv_match_count(
        self, req: DynamicInferenceRequest, start_block: int, end_block: int
    ) -> tuple[list[int], int]:
        """Find cached blocks matching a range of the prompt using precomputed hashes.

        Looks up hashes in req.precomputed_block_hashes[start_block:end_block] against
        the prefix-cache registry. Stops at the first non-match.

        Args:
            req: The inference request with precomputed_block_hashes set.
            start_block: First block index to match (inclusive).
            end_block: Last block index to match (exclusive); clamped to hash count.

        Returns:
            Tuple of:
            - List of matched block IDs (consecutive from start_block)
            - Parent hash of the last matched block (0 if no matches)
        """
        # Early return if prefix caching is disabled
        if not self.enable_prefix_caching:
            return [], 0

        # Early return if request has no precomputed hashes
        if not req.precomputed_block_hashes:
            return [], 0

        # Clamp end_block to the number of precomputed hashes (the trailing
        # partial block has no hash).
        end_block = min(end_block, len(req.precomputed_block_hashes))
        if start_block >= end_block:
            return [], 0

        hashes = req.precomputed_block_hashes[start_block:end_block]
        return self.prefix_cache_registry.match_kv_prefix(hashes)

    def _acquire_prefill_blocks(
        self, req: DynamicInferenceRequest, prefill_chunk_length: int
    ) -> PlannedPrefill:
        """Match a chunk against the prefix cache, pin the matched blocks and allocate the rest."""
        if self._shared_cache is not None:
            raise ValueError("Only the cache owner can allocate prefill blocks")
        match = self._compute_prefix_match(req, prefill_chunk_length, record_mamba_match=True)
        matched_block_ids = match.matched_block_ids
        num_blocks_from_pool = match.num_blocks_from_pool
        already_allocated_blocks = match.already_allocated_blocks
        prefix_skip_tokens = match.prefix_skip_tokens
        num_matched_blocks = len(matched_block_ids)

        # Pin matched (shared) blocks BEFORE allocation. allocate_memory_blocks()
        # may trigger LRU eviction, and a matched block still at ref_count == 0
        # would be an eviction candidate — descendant-first LRU could evict a
        # matched leaf and immediately reuse its ID for a new block, leaving the
        # block table with a duplicate ID and a dangling parent. Incrementing ref
        # counts first removes matched blocks from the evictable set (see
        # evict_lru_blocks / get_evictable_block_count), so eviction falls back to
        # genuinely unused cached blocks.
        matched_tensor = None
        if num_matched_blocks > 0:
            matched_tensor = torch.tensor(matched_block_ids, dtype=torch.int32, device='cpu')
            self.kv_block_allocator.pc_state.retain(matched_tensor, self.prefix_cache_lru_clock)

        # Before drawing from the pool, so an evicted declined block is reusable right away.
        mtp_replaced_declined_block = self._mtp_try_replace_declined_block(match)

        new_block_ids = None
        if num_blocks_from_pool > 0:
            new_block_ids = self.kv_block_allocator.allocate_memory_blocks(num_blocks_from_pool)
            if new_block_ids is None or len(new_block_ids) != num_blocks_from_pool:
                # Roll back the pin so a failed add does not leak ref counts on
                # the matched blocks (which would make them permanently unevictable).
                if matched_tensor is not None:
                    self.kv_block_allocator.pc_state.block_ref_counts[matched_tensor] -= 1
                raise BlockOverflowError(req.request_id)

        # Track prefix cache hits only after allocation succeeds. Matched blocks
        # measure KV reuse, while num_cached_tokens accumulates the prefill tokens
        # actually skipped after Mamba and minimum-prefill backoff.
        if num_matched_blocks > 0:
            self.prefix_cache_hits += 1
            self.prefix_cache_blocks_matched += num_matched_blocks
            req.num_cached_tokens += prefix_skip_tokens

        # Skipped tokens produce no log-prob rows, so hand the request their cached rows.
        prompt_logprobs_top_n = self._prompt_logprobs_top_n(req)
        if prompt_logprobs_top_n is not None and prefix_skip_tokens > 0:
            start = req.finished_chunk_token_count
            req.cached_prompt_log_probs.append(
                (
                    start,
                    *self.kv_block_allocator.read_prompt_logprobs(
                        matched_block_ids,
                        already_allocated_blocks,
                        start,
                        start + prefix_skip_tokens,
                        prompt_logprobs_top_n,
                    ),
                )
            )

        return PlannedPrefill(
            match=match,
            new_block_ids=new_block_ids,
            mtp_replaced_declined_block=mtp_replaced_declined_block,
        )

    def _register_prompt_block_hashes(
        self,
        req: DynamicInferenceRequest,
        prefill_chunk_length: int,
        match: PrefixMatch,
        row_block_ids: Tensor,
        mtp_replaced_declined_block: bool,
    ) -> None:
        """Register the prefix-cache hashes of the blocks a prompt chunk completes.

        Args:
            row_block_ids (Tensor): The request's block-table row after this chunk.
        """
        already_allocated_blocks = match.already_allocated_blocks
        num_matched_blocks = len(match.matched_block_ids)
        # Register hashes for completely filled blocks (skip matched blocks).
        # Two disjoint ranges may need registration:
        #   Range 1: [previously_complete, min(already_allocated_blocks, num_complete_blocks))
        #       — the partial block from a prior chunk that this chunk's tokens completed
        #   Range 2: [already_allocated_blocks + num_matched_blocks, num_complete_blocks)
        #       — newly allocated blocks that are now complete
        if self.enable_prefix_caching and req.precomputed_block_hashes:
            total_tokens_after = req.finished_chunk_token_count + prefill_chunk_length
            num_complete_blocks = total_tokens_after // self.block_size_tokens
            previously_complete = req.finished_chunk_token_count // self.block_size_tokens
            if (
                match.backed_off_blocks
                and not mtp_replaced_declined_block
                and req.mtp_private_suffix_start is None
            ):
                req.mtp_private_suffix_start = already_allocated_blocks + num_matched_blocks

            def _register_range(start: int, end: int):
                # Declined blocks belong to the producer's chain. Registering a descendant
                # would leave it dependent on an ancestor this request does not retain. Keep
                # the entire suffix private, including partial blocks completed by later chunks.
                if req.mtp_private_suffix_start is not None:
                    end = min(end, req.mtp_private_suffix_start)
                if start >= end:
                    return
                block_ids_to_hash = row_block_ids[start:end].tolist()
                block_hashes_slice = req.precomputed_block_hashes[start:end]
                # Parent hash of block k is the hash of block k-1 in the chain;
                # block 0 is a root (parent hash 0). Enables LRU eviction to keep
                # parents cached until their children are gone.
                parent_hashes_slice = [
                    req.precomputed_block_hashes[k - 1] if k > 0 else 0 for k in range(start, end)
                ]
                registered_block_ids = self.kv_block_allocator.register_kv_block_hashes(
                    block_ids_to_hash, block_hashes_slice, parent_hashes_slice
                )
                if self.enable_mtp_kv_cache:
                    # Record the token each block's final draft slot is paired with, so a later
                    # request can tell whether that slot is reusable. Only tokens this chunk
                    # actually computed count: a block completed exactly at a chunk boundary has
                    # its successor in the NEXT chunk and its slot is still unwritten, so it
                    # records -1 here and is upgraded below once that chunk arrives.
                    # A prior chunk's partial block may already be shared. Preserve its
                    # producer's metadata when registration skips it.
                    newly_registered = set(registered_block_ids)
                    for offset, block_id in enumerate(block_ids_to_hash):
                        if block_id not in newly_registered:
                            continue
                        next_token_idx = (start + offset + 1) * self.block_size_tokens
                        self.kv_block_allocator.pc_state.block_mtp_next_token[block_id] = (
                            int(req.prompt_tokens[next_token_idx])
                            if next_token_idx < total_tokens_after
                            else -1
                        )
                if self.dynamo_helper.has_kv_event_listeners:
                    token_start = start * self.block_size_tokens
                    token_end = end * self.block_size_tokens
                    token_ids = req.prompt_tokens[token_start:token_end].tolist()
                    self.dynamo_helper.queue_kv_stored_event(
                        {
                            "block_hashes": list(block_hashes_slice),
                            "token_ids": token_ids,
                            "num_block_tokens": [self.block_size_tokens] * (end - start),
                            "parent_hash": (
                                int(req.precomputed_block_hashes[start - 1]) if start > 0 else None
                            ),
                        }
                    )

            if (
                self.enable_mtp_kv_cache
                and previously_complete > 0
                and req.finished_chunk_token_count % self.block_size_tokens == 0
            ):
                # The block ending exactly at `finished` has its successor token in THIS chunk,
                # where the boundary carry pairs it into that block's final draft slot. The slot
                # becomes real during this step's commit pass, which runs before any draft read,
                # so recording it here is the earliest point a later request may inherit it.
                prev_block = int(row_block_ids[previously_complete - 1].item())
                self.kv_block_allocator.pc_state.block_mtp_next_token[prev_block] = int(
                    req.prompt_tokens[req.finished_chunk_token_count]
                )

            # Range 1: prior-chunk partial block that this chunk just completed
            _register_range(previously_complete, min(already_allocated_blocks, num_complete_blocks))
            # Range 2: newly allocated complete blocks. Both ranges honor the persistent MTP
            # exclusion above so no registered descendant can outlive an unowned ancestor.
            _register_range(already_allocated_blocks + num_matched_blocks, num_complete_blocks)

    def plan_prefill(
        self,
        req: DynamicInferenceRequest,
        prefill_chunk_length: Optional[int] = None,
        *,
        prior_block_ids: Sequence[int] = (),
        mamba_idx: Optional[int] = None,
    ) -> PlannedPrefill:
        """Choose KV pages and a recurrent-state slot for a prompt chunk without placing it.

        Runs the same prefix matching, pinning and allocation as `add_request`. Another
        context that shares this context's memory then places the chunk with
        `add_request(req, plan=plan)`. The chunk's blocks join the prefix cache only when
        `register_prefill_plan` is called after the prefill has written them. If a plan is
        never placed, release it with `release_prefill_plan`.

        Args:
            req: The request. `finished_chunk_token_count` marks where this chunk starts.
            prefill_chunk_length: Number of prompt tokens in this chunk. None means the
                rest of the prompt.
            prior_block_ids: Blocks planned for the request's earlier chunks.
            mamba_idx: Recurrent-state slot from the request's first chunk. Only used for
                later chunks.
        """
        if not self.is_tensor_state_allocated:
            raise TensorStateDeallocatedError(req.request_id)
        if prefill_chunk_length is None:
            prefill_chunk_length = req.remaining_prompt_length
        if not 0 < prefill_chunk_length <= req.remaining_prompt_length:
            raise ValueError("Invalid prefill chunk length")
        first_chunk = req.finished_chunk_token_count == 0
        expected_blocks = (
            req.finished_chunk_token_count + self.block_size_tokens - 1
        ) // self.block_size_tokens
        if len(prior_block_ids) != expected_blocks:
            raise ValueError("Prior block count does not match finished prompt tokens")
        if self.is_hybrid_model and not first_chunk and mamba_idx is None:
            raise ValueError("A continuation requires the first chunk's Mamba slot")
        # The new pages are not queued for zeroing here. The placing context zeroes them
        # before its forward (see add_request). Zeroing them at this context's next step
        # could wipe data the placing context has already written.
        plan = self._acquire_prefill_blocks(req, prefill_chunk_length)
        plan.chunk_length = prefill_chunk_length
        plan.prior_block_ids = list(prior_block_ids)
        match = plan.match
        if plan.new_block_ids is not None:
            plan.new_block_ids = plan.new_block_ids.clone()
        # Carry the request's run of matched blocks to its next chunk, as add_request does.
        num_matched = len(match.matched_block_ids)
        if num_matched and req.num_matched_prefix_blocks >= match.already_allocated_blocks:
            req.num_matched_prefix_blocks = match.already_allocated_blocks + num_matched
        if self.is_hybrid_model and not first_chunk:
            plan.mamba_idx = mamba_idx
        elif self.is_hybrid_model:
            plan.mamba_idx = self.mamba_metadata.allocate_slot()
            if plan.mamba_idx is None:
                self.release_prefill_plan(plan)
                raise ContextOverflowError(req.request_id, "No Mamba slots available")
            restore_block_count = match.prefix_skip_tokens // self.block_size_tokens
            if restore_block_count > 0 and self.mamba_slot_allocator is not None:
                restore_block_id = match.matched_block_ids[restore_block_count - 1]
                slot = int(self.mamba_slot_allocator.block_to_slot[restore_block_id])
                plan.restore_slot = slot if slot >= 0 else None
        return plan

    def register_prefill_plan(
        self, req: DynamicInferenceRequest, plan: PlannedPrefill
    ) -> List[int]:
        """Publish completed blocks and return the full block row for the next chunk or decode.

        Call after the worker has written the chunk's KV and before advancing the request.
        """
        blocks = plan.prior_block_ids + plan.chunk_block_ids()
        if self.enable_prefix_caching and req.precomputed_block_hashes:
            self._register_prompt_block_hashes(
                req,
                plan.chunk_length,
                plan.match,
                torch.tensor(blocks, dtype=self.request_to_kv_block_ids.dtype),
                plan.mtp_replaced_declined_block,
            )
        return blocks

    def release_prefill_plan(self, plan: PlannedPrefill) -> None:
        """Cancel one chunk. Earlier chunks retain ownership of their pages and slot."""
        self.release_prefill_resources(
            plan.chunk_block_ids(), None if plan.prior_block_ids else plan.mamba_idx
        )

    def release_prefill_resources(self, blocks: List[int], mamba_idx: Optional[int]) -> None:
        """Return the supplied pages and recurrent-state slot to their pools."""
        if blocks:
            self.kv_block_allocator.release_memory_blocks(
                torch.tensor(blocks, dtype=torch.int32, device="cpu")
            )
        if mamba_idx is not None:
            self.mamba_metadata.free_slot(mamba_idx)

    def add_request(
        self,
        req: DynamicInferenceRequest,
        prefill_chunk_length: Optional[int] = None,
        *,
        plan: Optional[PlannedPrefill] = None,
    ) -> None:
        """Add request to context. At this stage, we assume that the request is valid and can be added, as the checks are done in the schedule function.

        Args:
            req (DynamicInferenceRequest): Request to add.
            prefill_chunk_length (Optional[int]): Length of prefill chunk to add. If None, the request will be fully added.
            plan (Optional[PlannedPrefill]): Pages and slots that another context already
                chose for this chunk (see `plan_prefill`). If given, the chunk is placed
                without prefix matching, allocation or hash registration.

        Return:
            None
        """
        # If tensor state is deallocated, do not add request.
        if not self.is_tensor_state_allocated:
            raise TensorStateDeallocatedError(req.request_id)

        # An external plan owns both the page reservation and the chunk length.
        register_locally = plan is None
        if plan is not None:
            if prefill_chunk_length is not None and prefill_chunk_length != plan.chunk_length:
                raise ValueError("Chunk length does not match prefill plan")
            prefill_chunk_length = plan.chunk_length
        elif prefill_chunk_length is None:
            prefill_chunk_length = req.remaining_prompt_length

        assert prefill_chunk_length > 0, "Chunk length is 0"
        assert (
            prefill_chunk_length <= req.remaining_prompt_length
        ), "Prefill chunk length is greater than remaining prompt length"

        if prefill_chunk_length < req.remaining_prompt_length:
            self.chunked_prefill_next_prompt_token.copy_(
                req.remaining_prompt_tokens[prefill_chunk_length]
            )
            self.chunked_prefill_next_prompt_token_id = int(
                req.remaining_prompt_tokens[prefill_chunk_length]
            )

        # =========================================================================
        # Block allocation + prefix matching + prefill skipping
        # =========================================================================
        if plan is None:
            plan = self._acquire_prefill_blocks(req, prefill_chunk_length)
        if plan.new_block_ids is not None:
            # The context that places the chunk zeroes its new pages, before its forward.
            self._queue_kv_page_zeroing(plan.new_block_ids)
        match = plan.match
        matched_block_ids = match.matched_block_ids
        already_allocated_blocks = match.already_allocated_blocks
        overall_required_blocks = match.overall_required_blocks
        prefix_skip_tokens = match.prefix_skip_tokens
        effective_prefill_chunk_length = match.effective_prefill_chunk_length
        num_matched_blocks = len(matched_block_ids)
        effective_kv_offset = req.finished_chunk_token_count + prefix_skip_tokens
        new_block_ids = plan.new_block_ids
        mtp_replaced_declined_block = plan.mtp_replaced_declined_block
        matched_tensor = (
            torch.tensor(matched_block_ids, dtype=torch.int32, device='cpu')
            if num_matched_blocks > 0
            else None
        )

        # Slice tokens to skip matched prefix
        this_round_tokens = req.remaining_prompt_tokens[prefix_skip_tokens:prefill_chunk_length]

        # Note that we decremented the total_request_count for the chunked prefill request
        # in update_requests, so setting current_id to the total_request_count will again
        # make the last request the continuing chunked prefill request if one exists.
        current_id = self.total_request_count

        if current_id >= self.max_requests:
            raise RequestOverflowError(req.request_id)

        if plan.prior_block_ids:
            # A later chunk of a planned request: restore the block-table row that its
            # earlier chunks filled.
            prior = torch.tensor(plan.prior_block_ids, dtype=self.request_to_kv_block_ids.dtype)
            self.request_to_kv_block_ids[current_id, : prior.numel()] = prior
            if self.is_hybrid_model:
                self.mamba_metadata.request_to_mamba_state_idx[current_id] = plan.mamba_idx

        if self.active_token_count + effective_prefill_chunk_length > self.max_tokens:
            raise TokenOverflowError(req.request_id)

        self.request_ids[current_id] = req.request_id

        # Handle request metadata.
        assert (
            req.get_metadata_types() == self.request_metadata_types
        ), "Request added to context with invalid metadata types"
        metadata = req.tracked_metadata
        metadata_types = req.get_metadata_types()
        for m, m_type in zip(metadata, metadata_types):
            label, _ = m_type
            if not isinstance(m, torch.Tensor):
                m = torch.as_tensor(
                    m,
                    device=self.request_metadata[label].device,
                    dtype=self.request_metadata[label].dtype,
                )

            self.request_metadata[label][current_id] = m

        # Handle length and block assignments.
        self.request_query_lengths[current_id] = effective_prefill_chunk_length
        self.request_in_prefill_status_tensor[current_id] = 1
        self.request_output_lengths[current_id] = (
            req.finished_chunk_token_count
            + prefill_chunk_length
            + req.sampling_params.num_tokens_to_generate
        )

        # Assign blocks: matched blocks at [already_allocated, already_allocated + num_matched),
        # then newly allocated blocks after that.
        match_start = already_allocated_blocks
        new_block_start = already_allocated_blocks + num_matched_blocks
        if num_matched_blocks > 0:
            self.request_to_kv_block_ids[current_id][
                match_start : match_start + num_matched_blocks
            ] = matched_tensor
        if new_block_ids is not None:
            self.request_to_kv_block_ids[current_id][
                new_block_start : new_block_start + len(new_block_ids)
            ] = new_block_ids

        self.request_kv_length_offsets[current_id] = effective_kv_offset
        self.request_kv_block_counts[current_id] = (
            overall_required_blocks + match.speculative_reserve_blocks
        )
        # The reserve is counted above but NOT pointed at: the pointer names the last
        # token-bearing block, and the row crosses into the reserve only when its main tokens
        # actually reach the boundary. Owned capacity is tracked by the block count.
        self.request_last_kv_block_id[current_id] = self.request_to_kv_block_ids[current_id][
            overall_required_blocks - 1
        ]
        self.request_last_kv_block_offset[current_id] = (
            prefill_chunk_length + req.finished_chunk_token_count - 1
        ) % self.block_size_tokens

        token_offset_range = torch.arange(
            effective_kv_offset,
            effective_kv_offset + effective_prefill_chunk_length,
            device=self.token_to_pos_ids.device,
        )
        self.token_to_pos_ids[
            self.active_token_count : self.active_token_count + effective_prefill_chunk_length
        ] = token_offset_range
        self.token_to_input_ids[
            self.active_token_count : self.active_token_count + effective_prefill_chunk_length
        ] = this_round_tokens
        self.token_to_request_idx[
            self.active_token_count : self.active_token_count + effective_prefill_chunk_length
        ] = current_id
        self.token_to_position_in_request[
            self.active_token_count : self.active_token_count + effective_prefill_chunk_length
        ] = token_offset_range
        self.token_to_block_idx[
            self.active_token_count : self.active_token_count + effective_prefill_chunk_length
        ] = self.request_to_kv_block_ids[current_id][token_offset_range // self.block_size_tokens]
        if num_matched_blocks > 0:
            # Some tokens we are about to compute may land inside a block we matched
            # by hash. That block already holds the correct KV for exactly these
            # tokens and is shared with whoever cached it, so send those writes to the
            # dummy block rather than perturb a concurrent reader's values.
            #
            # Only the write mapping moves. `request_to_kv_block_ids` still points at
            # the real block, so attention reads the cached KV through the block table,
            # and `token_to_block_idx` is rebuilt every step so nothing needs restoring.
            #
            # All positions below are absolute token positions within the request.
            # A chunk resuming mid-block, with one fresh block past the match:
            #
            #   token      0     B     2B    3B    4B
            #   blocks     |--0--|--1--|--2--|--3--|
            #   matched    [=================]        blocks 0-2 were hash-matched
            #   chunk               [==============]  tokens computed this step
            #   redirect            [========]        the overlap -> dummy block
            #   write                        [=====]  the rest -> real block 3

            # 1. The blocks matched here sit right after the blocks this request
            #    already owns. The partial block carried over from the previous
            #    chunk joins them when it was itself matched earlier -- the tokens
            #    completing it are cached too, and it is still shared with whoever
            #    cached it. Everything before that is a prefix of matched blocks, so
            #    starting the span at 0 is safe; the intersection below clips it.
            matched_prefix_start_token = (
                0
                if req.num_matched_prefix_blocks >= already_allocated_blocks
                else already_allocated_blocks * self.block_size_tokens
            )
            matched_prefix_end_token = (
                already_allocated_blocks + num_matched_blocks
            ) * self.block_size_tokens

            # 2. This chunk computes the tokens starting at `effective_kv_offset`
            #    (the prompt offset left over after skipping the cached prefix).
            chunk_start_token = effective_kv_offset
            chunk_end_token = effective_kv_offset + effective_prefill_chunk_length

            # 3. The redundant tokens are where those two spans overlap. Non-empty
            #    whenever we matched more blocks than we skipped tokens for: a fully
            #    cached chunk still computing its last token, the Mamba back-off, or
            #    memory-only hybrid mode where nothing is skipped but blocks are shared.
            overlap_start_token = max(matched_prefix_start_token, chunk_start_token)
            overlap_end_token = min(matched_prefix_end_token, chunk_end_token)

            # 4. Rebase the overlap onto this chunk's slots and redirect it. The
            #    overlap starts past the chunk start only when this chunk's own
            #    matched blocks begin later than the tokens it computes, i.e. the
            #    chunk opens inside a freshly allocated block that it must write.
            if overlap_end_token > overlap_start_token:
                redirect_start = self.active_token_count + overlap_start_token - chunk_start_token
                redirect_end = self.active_token_count + overlap_end_token - chunk_start_token
                self.token_to_block_idx[redirect_start:redirect_end] = (
                    self.kv_block_allocator.dummy_block_idx
                )
        self.token_to_local_position_within_kv_block[
            self.active_token_count : self.active_token_count + effective_prefill_chunk_length
        ] = (token_offset_range % self.block_size_tokens)

        if register_locally:
            self._register_prompt_block_hashes(
                req,
                prefill_chunk_length,
                match,
                self.request_to_kv_block_ids[current_id],
                mtp_replaced_declined_block,
            )

        if self.is_hybrid_model and req.finished_chunk_token_count == 0:
            # Allocate a slot for Mamba states
            planned_slot = plan.mamba_idx is not None
            mamba_idx = plan.mamba_idx if planned_slot else self.mamba_metadata.allocate_slot()
            if mamba_idx is None:
                raise ContextOverflowError(req.request_id, "No Mamba slots available")
            self.mamba_metadata.request_to_mamba_state_idx[self.total_request_count] = mamba_idx

            # Restore Mamba state from the block corresponding to prefix_skip_tokens
            restore_block_count = prefix_skip_tokens // self.block_size_tokens
            if planned_slot:
                # The planner already resolved the prefix-cache slot to restore from.
                if plan.restore_slot is not None:
                    self._pending_mamba_slot_restores.append((plan.restore_slot, mamba_idx))
                else:
                    self._pending_mamba_zeros.append(mamba_idx)
            elif restore_block_count > 0 and self.mamba_slot_allocator is not None:
                restore_block_id = matched_block_ids[restore_block_count - 1]
                self._pending_mamba_restores.append(
                    (self.total_request_count, restore_block_id, mamba_idx)
                )
            else:
                self._pending_mamba_zeros.append(mamba_idx)

        # compute_and_store_offsets sets CPU state + GPU staging buffers that
        # commit_intermediate_states() consumes after the forward pass. Run it for
        # EVERY prefill chunk (not just the first): the last complete block of a
        # multi-chunk prompt falls in a continuation chunk, and caching its Mamba
        # state is precisely what lets a later turn skip prefill on a hybrid model.
        # Mamba slot allocation / state restore above stays first-chunk-only.
        if isinstance(self.mamba_metadata, PrefixCachedMambaMetadata):
            self.mamba_metadata.compute_and_store_offsets(
                self,
                req,
                current_id,
                prefix_skip_tokens,
                prefill_chunk_length,
                num_matched_blocks,
                matched_block_ids,
                overall_required_blocks,
            )

        # Extend the request's run of matched blocks, so a later chunk knows not to
        # rewrite the partial block it inherits from this one. Only extend when this
        # chunk's matches continue the run: a gap means the blocks in between were
        # computed by this request and the tokens completing them must be written.
        if num_matched_blocks > 0 and req.num_matched_prefix_blocks >= already_allocated_blocks:
            req.num_matched_prefix_blocks = already_allocated_blocks + num_matched_blocks
        # Mirror onto the context for the MTP commit pass, which cannot reach `req`.
        if self.enable_mtp_kv_cache:
            self.mtp_metadata.request_matched_prefix_blocks[current_id] = (
                req.num_matched_prefix_blocks
            )

        self.active_token_count += effective_prefill_chunk_length
        self.lifetime_prefill_token_count += effective_prefill_chunk_length
        if self.enable_prefix_caching:
            self.prefix_cache_prefill_computed_tokens += effective_prefill_chunk_length
            self.prefix_cache_prefill_skipped_tokens += prefix_skip_tokens
        self.total_request_count += 1
        self.num_prefill_requests += 1

    def _move_book_keeping_tensors(
        self, src_idxs, dst_idxs, next_tokens, new_speculative_tokens=None
    ):
        """
        Move all the relevent booking tensors with src idxs to dst idxs
        """
        self.request_kv_length_offsets[dst_idxs] = self.request_kv_length_offsets[src_idxs]
        self.mtp_metadata.move_request_rows(src_idxs, dst_idxs)
        self.request_in_prefill_status_tensor[dst_idxs] = self.request_in_prefill_status_tensor[
            src_idxs
        ]
        self.request_query_lengths[dst_idxs] = self.request_query_lengths[src_idxs]
        self.request_output_lengths[dst_idxs] = self.request_output_lengths[src_idxs]
        self.request_ids[dst_idxs] = self.request_ids[src_idxs]
        next_tokens[dst_idxs] = next_tokens[src_idxs]  # num tokens sames as num samples
        if new_speculative_tokens is not None:
            new_speculative_tokens[:, dst_idxs] = new_speculative_tokens[:, src_idxs]
        self.request_to_kv_block_ids[dst_idxs] = self.request_to_kv_block_ids[src_idxs]
        self.request_kv_block_counts[dst_idxs] = self.request_kv_block_counts[src_idxs]
        self.request_last_kv_block_id[dst_idxs] = self.request_last_kv_block_id[src_idxs]
        self.request_last_kv_block_offset[dst_idxs] = self.request_last_kv_block_offset[src_idxs]

        for metadata_tensor in self.request_metadata.values():
            metadata_tensor[dst_idxs] = metadata_tensor[src_idxs]

        if self.is_hybrid_model:
            self.mamba_metadata.request_to_mamba_state_idx[dst_idxs] = (
                self.mamba_metadata.request_to_mamba_state_idx[src_idxs]
            )

    def _swap_book_keeping_tensors(
        self, src_idxs, dst_idxs, next_tokens=None, new_speculative_tokens=None
    ):
        """
        Swaps all the relevent booking tensors with src idxs to dst idxs
        """
        tensor_swap(self.request_kv_length_offsets, src_idxs, dst_idxs)
        self.mtp_metadata.swap_request_rows(src_idxs, dst_idxs)
        tensor_swap(self.request_query_lengths, src_idxs, dst_idxs)
        tensor_swap(self.request_in_prefill_status_tensor, src_idxs, dst_idxs)
        tensor_swap(self.request_output_lengths, src_idxs, dst_idxs)
        tensor_swap(self.request_ids, src_idxs, dst_idxs)
        tensor_swap(self.request_to_kv_block_ids, src_idxs, dst_idxs)
        tensor_swap(self.request_kv_block_counts, src_idxs, dst_idxs)
        tensor_swap(self.request_last_kv_block_id, src_idxs, dst_idxs)
        tensor_swap(self.request_last_kv_block_offset, src_idxs, dst_idxs)

        if next_tokens is not None:
            tensor_swap(next_tokens, src_idxs, dst_idxs)

        if new_speculative_tokens is not None:
            # new_speculative_tokens has request dimension as second dimension,
            # so swap on transposed view
            tensor_swap(new_speculative_tokens.t(), src_idxs, dst_idxs)

        for metadata_tensor in self.request_metadata.values():
            tensor_swap(metadata_tensor, src_idxs, dst_idxs)

        if self.is_hybrid_model:
            tensor_swap(self.mamba_metadata.request_to_mamba_state_idx, src_idxs, dst_idxs)

    def get_index_of_chunked_prefill_request(self, safe: bool = True) -> int:
        """
        Get the index of the chunked prefill request in the context.

        If `safe` is True, then clamp the search space to the current total request count.
        Otherwise, expand the search beyond the current total request count.

        Return:
            (int) Index of the chunked prefill request, or -1 if none exists.
        """
        if self.chunked_prefill_request_id == -1:
            return -1

        request_ids = self.request_ids
        if safe:
            request_ids = request_ids[: self.total_request_count]

        matches = torch.where(request_ids == self.chunked_prefill_request_id)[0]
        if len(matches) > 0:
            return matches[0].item()
        return -1

    def get_index_of_request(self, request_id: int) -> int:
        """Row of a resident request, paused or active, or -1 when it is not resident."""
        matches = torch.where(self.request_ids[: self.total_request_count] == request_id)[0]
        return int(matches[0].item()) if len(matches) > 0 else -1

    def is_chunked_prefill_enabled(self) -> bool:
        """Returns whether chunked prefill is enabled."""
        return self.enable_chunked_prefill

    def release_memory_blocks_from_request_indexes(self, request_indexes) -> None:
        """Release memory blocks used by the given request idxs.

        Args:
            request_indexes (torch.Tensor): Request indexes. (*Note*, NOT request
                ids.)
        """
        kv_blocks_assigned = self.request_to_kv_block_ids[request_indexes]
        non_zero_values_in_kv_memory = kv_blocks_assigned[kv_blocks_assigned != -1]
        self.kv_block_allocator.release_memory_blocks(non_zero_values_in_kv_memory)

        # Reset the KV blocks for finished requests.
        # Note: do not use fill_() (or add_() and similar inplace ops) here.
        # The combinition of indexing with a tensor (like finished_idxs) and
        # fill_()/add_() creates a clone and updates it instead of the original
        # tensor.
        self.request_to_kv_block_ids[request_indexes] = -1
        self.mtp_metadata.reset_request_rows(request_indexes)

        # Free Mamba slots.
        if self.is_hybrid_model:
            self.mamba_metadata.free_slots(request_indexes)

        # Clear intermediate offset entries for released requests (CPU writes).
        if isinstance(self.mamba_metadata, PrefixCachedMambaMetadata):
            self.mamba_metadata.clear_request_entries(request_indexes)

    def _get_paused_request_count_within_block_budget(self) -> int:
        """Count the left-most paused requests whose blocks fit the paused budget."""
        block_budget = self.kv_block_allocator.paused_limit
        if self.paused_request_count == 0 or block_budget == 0:
            return 0

        if not self.enable_prefix_caching:
            paused_block_counts = self.request_kv_block_counts[: self.paused_request_count]
            cumulative_block_counts = paused_block_counts.cumsum(dim=0)
            return int(torch.count_nonzero(cumulative_block_counts <= block_budget).item())

        seen_block_ids: set[int] = set()
        retained_request_count = 0
        for request_idx in range(self.paused_request_count):
            block_ids = self.request_to_kv_block_ids[request_idx]
            seen_block_ids.update(block_ids[block_ids >= 0].tolist())
            if len(seen_block_ids) > block_budget:
                break
            retained_request_count += 1
        return retained_request_count

    def _get_releasable_block_counts(
        self, request_start_idx: int, request_end_idx: int
    ) -> list[int]:
        """Count blocks made allocatable by each right-most request suffix.

        The returned list has one entry for every possible suffix length, including
        zero. For prefix caching, a shared block is credited only once all selected
        request references account for its current allocator reference count.
        """
        suffix_request_count = request_end_idx - request_start_idx
        releasable_counts = [0] * (suffix_request_count + 1)
        if suffix_request_count == 0:
            return releasable_counts

        if not self.enable_prefix_caching:
            suffix_block_counts = (
                self.request_kv_block_counts[request_start_idx:request_end_idx]
                .flip(dims=[0])
                .cumsum(dim=0)
            )
            return [0, *suffix_block_counts.tolist()]

        block_rows = self.request_to_kv_block_ids[request_start_idx:request_end_idx]
        request_offsets, block_offsets = torch.where(block_rows >= 0)
        if request_offsets.numel() == 0:
            return releasable_counts

        block_ids = block_rows[request_offsets, block_offsets].long()
        unique_block_ids, inverse, selected_reference_counts = torch.unique(
            block_ids, return_inverse=True, return_counts=True
        )
        current_reference_counts = self.kv_block_allocator.pc_state.block_ref_counts[
            unique_block_ids
        ]
        assert torch.all(
            selected_reference_counts <= current_reference_counts
        ), "selected more KV block references than the allocator owns"

        # A fully selected block becomes releasable when the suffix reaches its
        # left-most reference.
        suffix_depths = suffix_request_count - request_offsets
        release_suffix_depths = torch.zeros_like(unique_block_ids)
        release_suffix_depths.scatter_reduce_(
            0, inverse, suffix_depths, reduce="amax", include_self=True
        )
        fully_selected = selected_reference_counts == current_reference_counts
        releases_by_suffix = torch.bincount(
            release_suffix_depths[fully_selected], minlength=suffix_request_count + 1
        )
        return releases_by_suffix.cumsum(dim=0).tolist()

    def resume_paused_requests(
        self, active_request_count: int, newly_paused_request_ids: Optional[torch.Tensor]
    ) -> tuple[int, Optional[torch.Tensor]]:
        """Resume as many paused requests as compute and KV capacity permit.

        Args:
            active_request_count (int): Number of active requests.
            newly_paused_request_ids (Optional[torch.Tensor]): Newly paused request ids.

        Returns:
            (tuple[int, Optional[torch.Tensor]]) Updated active count and newly paused ids.
        """

        # Assign released blocks to paused requests.
        # todo: @shanmugamr, un-pause requests using FIFO, rather than LIFO.
        resume_request_count = 0
        if self.paused_request_count > 0:
            # Check which paused requests will actually need a new block upon
            # resuming. Flip before cumsum because requests resume from the right.
            needs_new_block = self._next_decode_block_counts(
                slice(0, self.paused_request_count)
            ).flip(dims=[0])

            # Constrain resumptions by the maximum allowed active requests and tokens
            max_allowed_active = min(
                self.max_requests, self.max_tokens // (self.num_speculative_tokens + 1)
            )
            allowed_to_resume = max(0, max_allowed_active - active_request_count)
            candidate_count = min(self.paused_request_count, allowed_to_resume)

            if candidate_count > 0:
                new_block_counts_cumsum = needs_new_block[:candidate_count].cumsum(dim=0)
                max_new_block_count = int(new_block_counts_cumsum[-1].item())
                block_count_avail = self.kv_block_allocator.pool_avail
                if max_new_block_count > block_count_avail:
                    block_count_avail = self.kv_block_allocator.get_allocatable_count()
                resume_request_count = int(
                    torch.count_nonzero(new_block_counts_cumsum <= block_count_avail).item()
                )

        self.paused_request_count -= resume_request_count
        active_request_count += resume_request_count

        # Resume requests by assigning blocks and updating bookkeeping tensors.
        resumed_request_ids = None
        if resume_request_count > 0:
            resume_start = self.paused_request_count
            resume_end = self.paused_request_count + resume_request_count
            resumed_request_ids = self.request_ids[resume_start:resume_end]

            resume_slice = slice(resume_start, resume_end)
            if self.enable_mtp_kv_cache:
                self._allocate_mtp_decode_blocks(resume_slice)
            else:
                # Check which resumed requests actually need a new block.
                offsets = self.request_last_kv_block_offset[resume_slice]
                needs_new_block = offsets >= (
                    self.block_size_tokens - 1 - self.num_speculative_tokens
                )
                num_new_blocks = needs_new_block.sum().item()

                if num_new_blocks > 0:
                    block_ids = self.kv_block_allocator.allocate_memory_blocks(num_new_blocks)
                    assert (
                        block_ids is not None and block_ids.numel() == num_new_blocks
                    ), f"failed to allocate {num_new_blocks} blocks for resumed requests"
                    self._queue_kv_page_zeroing(block_ids)

                    # Apply updates only to the requests that required a new block
                    relative_row_idx = torch.nonzero(needs_new_block).squeeze(1)
                    row_idx = resume_start + relative_row_idx
                    col_idx = self.request_kv_block_counts[row_idx]

                    self.request_to_kv_block_ids[row_idx, col_idx] = block_ids
                    self.request_kv_block_counts[row_idx] += 1
                    self.request_last_kv_block_id[row_idx] = block_ids

        # Eviction may change which paused suffix resumes, so filter by identity
        # rather than assuming every resumed request is at the end of this list.
        if newly_paused_request_ids is not None and resume_request_count > 0:
            newly_paused_request_ids = newly_paused_request_ids[
                ~torch.isin(newly_paused_request_ids, resumed_request_ids)
            ]

        return active_request_count, newly_paused_request_ids

    def evict_overflow_paused_requests(
        self,
        active_request_count: int,
        next_tokens: torch.Tensor,
        new_speculative_tokens: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """Evict requests that overflow the paused-block retention budget.

        Args:
            active_request_count (int): Number of active requests.
            next_tokens (torch.Tensor): Sampled tokens.
            new_speculative_tokens (Optional[torch.Tensor]): Speculative tokens.

        Returns:
            (Optional[torch.Tensor]) Evicted request ids.
        """

        # Keep the largest left-most paused prefix that fits the configured
        # paused-block retention budget. Requests to its right must either resume
        # or be evicted.
        retained_paused_request_count = self._get_paused_request_count_within_block_budget()
        max_allowed_active = min(
            self.max_requests, self.max_tokens // (self.num_speculative_tokens + 1)
        )
        allowed_to_resume = max(0, max_allowed_active - active_request_count)

        # Budget the same block counts as resume, including MTP draft lookahead.
        needs_new_block = self._next_decode_block_counts(slice(0, self.paused_request_count))
        block_count_avail = self.kv_block_allocator.get_allocatable_count()

        def plan_eviction(retained: int) -> Optional[int]:
            """Smallest right-most suffix to evict so that every paused request right of the
            `retained` prefix that is not evicted can resume, or None if there is none."""
            overflow = self.paused_request_count - retained
            releasable_block_counts = self._get_releasable_block_counts(
                retained, self.paused_request_count
            )
            new_block_counts_by_survivor_count = needs_new_block[
                retained : self.paused_request_count
            ].cumsum(dim=0)
            new_block_counts_by_survivor_count = torch.cat(
                (
                    new_block_counts_by_survivor_count.new_zeros(1),
                    new_block_counts_by_survivor_count,
                )
            )
            for candidate_evict_count in range(overflow + 1):
                survivor_count = overflow - candidate_evict_count
                if survivor_count > allowed_to_resume:
                    continue
                survivor_new_block_count = int(
                    new_block_counts_by_survivor_count[survivor_count].item()
                )
                candidate_avail = block_count_avail + releasable_block_counts[candidate_evict_count]
                if survivor_new_block_count <= candidate_avail:
                    return candidate_evict_count
            return None

        # Preserve current ordering: evict the smallest right-most suffix whose
        # physical releases let every remaining overflow request resume.
        evict_request_count = plan_eviction(retained_paused_request_count)

        # Retention assumes that running requests will free blocks for the paused ones. A
        # chunked prefill request still mid-prompt does not count: update_requests hides it
        # after this call, and its next chunk is admitted only if a block is free. No new
        # request is admitted while any is paused. So with no other active request, a paused
        # request that cannot resume now never will, and the rank stalls (an expert-parallel
        # rank would then run its dummy forwards with the paused requests resident). Retain
        # fewer until some paused request can resume or none is left paused, evicting the
        # fewest right-most requests that allows it.
        chunked_prefill_request_idx = self.get_index_of_chunked_prefill_request(safe=True)
        decode_request_count = active_request_count - int(
            chunked_prefill_request_idx >= self.paused_request_count
        )
        if decode_request_count == 0:
            while retained_paused_request_count > 0:
                overflow = self.paused_request_count - retained_paused_request_count
                if evict_request_count is not None and overflow - evict_request_count > 0:
                    break
                retained_paused_request_count -= 1
                evict_request_count = plan_eviction(retained_paused_request_count)

        if self.paused_request_count == retained_paused_request_count:
            return None

        assert evict_request_count is not None
        if evict_request_count == 0:
            return None

        # Eviction index range.
        evict_start_idx = self.paused_request_count - evict_request_count
        evict_end_idx = self.paused_request_count
        evict_request_idxs = torch.arange(evict_start_idx, evict_end_idx, device='cpu')
        # Clone needed: subsequent release_memory_blocks_from_request_indexes and
        # _swap_book_keeping_tensors calls mutate self.request_ids in place.
        evict_request_ids = self.request_ids[evict_start_idx:evict_end_idx].clone()

        # Release memory.
        self.release_memory_blocks_from_request_indexes(evict_request_idxs)

        # Move evicted requests to the right of active requests, while minimizing
        # movement.
        if evict_request_count < active_request_count:
            # Swap all evicted requests with right-most active requests.
            src_idxs = torch.arange(
                self.paused_request_count - evict_request_count,
                self.paused_request_count,
                device='cpu',
            )
            dst_idxs = torch.arange(
                self.total_request_count - evict_request_count,
                self.total_request_count,
                device='cpu',
            )
        else:
            # Swap all active requests with left-most evicted requests.
            src_idxs = torch.arange(
                self.paused_request_count - evict_request_count,
                self.paused_request_count - evict_request_count + active_request_count,
                device='cpu',
            )
            dst_idxs = torch.arange(
                self.paused_request_count,
                self.paused_request_count + active_request_count,
                device='cpu',
            )

        # Swap evicted and active requests.
        self._swap_book_keeping_tensors(
            src_idxs=src_idxs,
            dst_idxs=dst_idxs,
            next_tokens=next_tokens,
            new_speculative_tokens=new_speculative_tokens,
        )

        # Update tracking vars.
        self.paused_request_count -= evict_request_count
        self.total_request_count -= evict_request_count

        # Reset unused block ids.
        evict_slice = slice(
            self.total_request_count, self.total_request_count + evict_request_count
        )
        self.request_to_kv_block_ids[evict_slice] = -1
        self.mtp_metadata.reset_request_rows(evict_slice)
        if self.is_hybrid_model:
            self.mamba_metadata.request_to_mamba_state_idx[evict_slice] = -1

        return evict_request_ids

    def get_committed_kv_block_counts(self, request_indexes) -> Tensor:
        """Count token-bearing blocks, excluding reserved lookahead capacity.

        Call after admission, preparation, or rewind has established the main token
        span. Owned block counts may exceed this value because MTP retains lookahead.
        """
        token_counts = (
            self.request_kv_length_offsets[request_indexes]
            + self.request_query_lengths[request_indexes]
        )
        return (token_counts + self.block_size_tokens - 1) // self.block_size_tokens

    def get_committed_kv_block_ids(self, request_index: int) -> list[int]:
        """Ids of the token-bearing blocks a resident request owns, in sequence order."""
        committed_blocks = int(self.get_committed_kv_block_counts(request_index).item())
        blocks = self.request_to_kv_block_ids[request_index, :committed_blocks]
        return blocks[blocks >= 0].tolist()

    def _next_decode_block_counts(self, request_slice: slice) -> Tensor:
        """Additional owned blocks required before the next verification/draft step."""
        if self.enable_mtp_kv_cache:
            return self._mtp_next_decode_block_counts(request_slice)
        return (
            self.request_last_kv_block_offset[request_slice]
            >= self.block_size_tokens - 1 - self.num_speculative_tokens
        ).to(self.request_kv_block_counts.dtype)

    def _get_async_sched_rows_requiring_new_block(self) -> Tensor:
        """Return active request rows that need a block during the next prepare.

        Returns:
            Tensor: Boolean mask over active request rows.
        """
        active_slice = slice(self.paused_request_count, self.total_request_count)
        return self._next_decode_block_counts(active_slice) > 0

    def can_prepare_requests(self) -> bool:
        """Return whether requests can be prepared without lifecycle changes.

        Returns:
            bool: Whether all requests are active decode requests, their successor
                positions fit the model-forward capacity, and the shared KV-block
                pool can satisfy the exact next-step allocation demand.
        """
        if self.num_prefill_requests != 0 or self.paused_request_count != 0:
            return False

        # Overlap launches the successor burst before the pending burst retires terminal
        # rows. Resolve first if that successor would exceed the physical lookahead bound.
        next_last_token_positions = self.get_active_sequence_lengths() + self.num_speculative_tokens
        if torch.any(next_last_token_positions >= self.max_sequence_length_for_model):
            return False

        counts = self._next_decode_block_counts(
            slice(self.paused_request_count, self.total_request_count)
        )
        return int(counts.sum().item()) <= self.kv_block_allocator.get_allocatable_count()

    def prepare_requests(self) -> None:
        """Speculatively prepare active decode requests for the next forward pass.

        Async scheduling only supports decode-only steps with no pause,
        evict, or resume lifecycle changes. If preparation cannot allocate the
        required KV blocks without a lifecycle change, this method raises. The
        prepared decode layout establishes the active token count.
        """
        active_request_count = self.total_request_count - self.paused_request_count
        if self.num_prefill_requests != 0:
            raise RuntimeError("Async scheduling only supports decode-only steps.")
        if self.paused_request_count != 0:
            raise RuntimeError("Async scheduling does not support paused requests.")

        if active_request_count == 0:
            self.active_token_count = 0
            return

        active_slice = slice(0, active_request_count)
        tokens_per_request = self.num_speculative_tokens + 1
        last_block_offsets = self.request_last_kv_block_offset[active_slice]
        token_offsets = self._async_sched_token_offsets
        if self.enable_mtp_kv_cache:
            if not self.can_prepare_requests():
                raise RuntimeError("Async scheduling cannot pause requests to allocate new blocks.")
            self._allocate_mtp_decode_blocks(active_slice)
            self.active_token_count = active_request_count * tokens_per_request
            active_token_slice = slice(0, self.active_token_count)
        else:
            rows_requiring_new_block = self._get_async_sched_rows_requiring_new_block()
            num_new_blocks = int(rows_requiring_new_block.sum().item())

            block_ids = None
            if num_new_blocks > 0:
                if num_new_blocks > self.kv_block_allocator.get_allocatable_count():
                    raise RuntimeError(
                        "Async scheduling cannot pause requests to allocate new blocks."
                    )

                block_ids = self.kv_block_allocator.allocate_memory_blocks(num_new_blocks)
                if block_ids is None:
                    raise RuntimeError(
                        "Async scheduling cannot evict requests to allocate new blocks."
                    )
                self._queue_kv_page_zeroing(block_ids)

            self.active_token_count = active_request_count * tokens_per_request
            active_token_slice = slice(0, self.active_token_count)
            grouped_token_block_ids = self.token_to_block_idx[active_token_slice].view(
                active_request_count, tokens_per_request
            )
            grouped_token_block_ids.copy_(self.request_last_kv_block_id[active_slice, None])

            if block_ids is not None:
                row_idx = torch.nonzero(rows_requiring_new_block, as_tuple=True)[0]
                col_idx = self.request_kv_block_counts[row_idx]
                self.request_to_kv_block_ids[row_idx, col_idx] = block_ids
                self.request_kv_block_counts[row_idx] += 1
                self.request_last_kv_block_id[row_idx] = block_ids
                grouped_token_block_ids[row_idx] = torch.where(
                    last_block_offsets[row_idx, None] + 1 + token_offsets[None, :]
                    >= self.block_size_tokens,
                    block_ids[:, None],
                    grouped_token_block_ids[row_idx],
                )

        self.request_kv_length_offsets[active_slice].add_(self.request_query_lengths[active_slice])
        self.request_query_lengths[active_slice].fill_(tokens_per_request)
        self.request_last_kv_block_offset[active_slice] = (
            last_block_offsets + tokens_per_request
        ) % self.block_size_tokens

        token_positions = (
            self.request_kv_length_offsets[active_slice, None] + token_offsets[None, :]
        )
        token_request_idxs = torch.arange(active_request_count, device='cpu').repeat_interleave(
            tokens_per_request
        )
        self.token_to_pos_ids[active_token_slice] = token_positions.flatten()
        self.token_to_request_idx[active_token_slice] = token_request_idxs
        self.token_to_position_in_request[active_token_slice] = self.token_to_pos_ids[
            active_token_slice
        ]
        self.token_to_local_position_within_kv_block[active_token_slice] = (
            self.token_to_pos_ids[active_token_slice] % self.block_size_tokens
        )

        if self.enable_mtp_kv_cache:
            self._mtp_map_next_decode_tokens(active_slice)

    def commit_sampled_tokens(
        self, sampled_tokens_cpu: Tensor, sampled_mtp_tokens_cpu: Optional[Tensor] = None
    ) -> None:
        """Commit sampled CPU token IDs to the prepared request state.

        This establishes the post-resolution active token count and populates
        the CPU input-ID staging rows in survivor order. Overlapped async
        scheduling has already copied the same samples into the live GPU input
        view for the speculative forward.

        Args:
            sampled_tokens_cpu (Tensor): Sampled CPU token for each active request.
            sampled_mtp_tokens_cpu (Optional[Tensor]): MTP draft tokens with shape
                ``[num_speculative_tokens, active_request_count]``.
        """
        assert sampled_tokens_cpu.device == torch.device(
            'cpu'
        ), "Sampled tokens must be on the CPU before they are committed."

        if sampled_mtp_tokens_cpu is not None:
            assert sampled_mtp_tokens_cpu.device == torch.device(
                'cpu'
            ), "MTP draft tokens must be on the CPU before they are committed."

        active_request_count = self.total_request_count - self.paused_request_count
        if sampled_tokens_cpu.numel() != active_request_count:
            raise RuntimeError(
                f"Expected {active_request_count} new tokens, got {sampled_tokens_cpu.numel()}."
            )

        expected_mtp_shape = (self.num_speculative_tokens, active_request_count)
        if self.num_speculative_tokens == 0:
            if sampled_mtp_tokens_cpu is not None and sampled_mtp_tokens_cpu.numel() != 0:
                raise RuntimeError(
                    "Received MTP draft tokens when speculative decoding is disabled."
                )
        else:
            if sampled_mtp_tokens_cpu is None or tuple(sampled_mtp_tokens_cpu.shape) != (
                expected_mtp_shape
            ):
                actual_shape = (
                    None if sampled_mtp_tokens_cpu is None else sampled_mtp_tokens_cpu.shape
                )
                raise RuntimeError(
                    f"Expected MTP draft token shape {expected_mtp_shape}, got {actual_shape}."
                )

        tokens_per_request = self.num_speculative_tokens + 1
        active_token_count = active_request_count * tokens_per_request
        self.active_token_count = active_token_count
        grouped_tokens = self.token_to_input_ids[:active_token_count].view(
            active_request_count, tokens_per_request
        )
        grouped_tokens[:, 0] = sampled_tokens_cpu
        if sampled_mtp_tokens_cpu is not None:
            grouped_tokens[:, 1:] = sampled_mtp_tokens_cpu.transpose(0, 1)

    def resolve_requests(self, active_requests_mask: Tensor) -> Tuple[Tensor, Tensor]:
        """Resolve finished requests after an async scheduling forward pass.

        Prefill requests transition to decode during resolution. Request rows use
        the same hole-filling order as ``update_requests`` so seeded sampling stays
        consistent with legacy scheduling. Token tensors and the active token
        count are left untouched; prepare rebuilds derived token metadata and the
        controller commits sampled input IDs after resolution.

        Args:
            active_requests_mask (Tensor): 1D mask marking requests that remain active.

        Returns:
            Tuple[Tensor, Tensor]: Request IDs that finished and source row indices
                for surviving requests in their resolved destination order.
        """
        if active_requests_mask.is_cuda:
            active_requests_mask = active_requests_mask.cpu()

        if self.paused_request_count != 0:
            raise RuntimeError("Async scheduling does not support paused requests.")

        old_active_request_count = self.total_request_count
        if active_requests_mask.numel() != old_active_request_count:
            raise RuntimeError(
                f"Expected active mask of length {old_active_request_count}, "
                f"got {active_requests_mask.numel()}."
            )

        self.num_prefill_requests = 0
        self.request_in_prefill_status_tensor[self.request_in_prefill_status_tensor == 1] = 0

        finished_idxs = torch.nonzero(active_requests_mask == 0, as_tuple=True)[0]
        finished_request_ids = self.request_ids[finished_idxs].clone()

        active_request_count = int(active_requests_mask.sum().item())
        survivor_idxs = torch.arange(active_request_count, device='cpu')
        finished_idxs_on_left = torch.nonzero(
            active_requests_mask[:active_request_count] == 0, as_tuple=True
        )[0]
        active_idxs_on_right = (
            torch.nonzero(active_requests_mask[active_request_count:] == 1, as_tuple=True)[0]
            + active_request_count
        )
        assert finished_idxs_on_left.numel() == active_idxs_on_right.numel()
        survivor_idxs[finished_idxs_on_left] = active_idxs_on_right

        self.reset_attention_state()

        if finished_idxs.numel() > 0:
            self.release_memory_blocks_from_request_indexes(finished_idxs)

        if active_request_count == 0:
            self.request_to_kv_block_ids.fill_(-1)
            self.total_request_count = 0
            # Finished request slots were freed above. Detached handoff/import
            # slots remain owned outside the batch until their explicit release.
            return finished_request_ids, survivor_idxs

        dst_idxs = torch.arange(active_request_count, device='cpu')
        if not torch.equal(survivor_idxs, dst_idxs):
            self.request_kv_length_offsets[dst_idxs] = self.request_kv_length_offsets[survivor_idxs]
            self.mtp_metadata.move_request_rows(survivor_idxs, dst_idxs)
            self.request_query_lengths[dst_idxs] = self.request_query_lengths[survivor_idxs]
            self.request_output_lengths[dst_idxs] = self.request_output_lengths[survivor_idxs]
            self.request_ids[dst_idxs] = self.request_ids[survivor_idxs]
            self.request_to_kv_block_ids[dst_idxs] = self.request_to_kv_block_ids[survivor_idxs]
            self.request_kv_block_counts[dst_idxs] = self.request_kv_block_counts[survivor_idxs]
            self.request_last_kv_block_id[dst_idxs] = self.request_last_kv_block_id[survivor_idxs]
            self.request_last_kv_block_offset[dst_idxs] = self.request_last_kv_block_offset[
                survivor_idxs
            ]
            if self.is_hybrid_model:
                self.mamba_metadata.request_to_mamba_state_idx[dst_idxs] = (
                    self.mamba_metadata.request_to_mamba_state_idx[survivor_idxs]
                )
            for metadata_tensor in self.request_metadata.values():
                metadata_tensor[dst_idxs] = metadata_tensor[survivor_idxs]
        stale_slice = slice(active_request_count, old_active_request_count)
        self.request_to_kv_block_ids[stale_slice] = -1
        self.mtp_metadata.reset_request_rows(stale_slice)
        if self.is_hybrid_model:
            self.mamba_metadata.request_to_mamba_state_idx[stale_slice] = -1
        self.total_request_count = active_request_count
        return finished_request_ids, survivor_idxs

    def update_requests(
        self,
        active_requests_mask: Tensor,
        new_tokens: Tensor,
        new_speculative_tokens: Tensor = None,
    ) -> Tensor:
        """Update context state after calling engine.step().

        This method is responsible for:
        - Update prefill requests to decode requests.
        - Persist decode requests as decode requests.
        - Terminate requests by length or termination id.

        *Note*: All bookkeeping tensors (i.e., `self.request_*`) are laid out
        contiguously, with a conceptual division between paused requests on the
        'left' (or, lower indices) and active requests in the 'middle' (or, middle
        indices) and completed requests on the 'right' (or, higher indices). The integers
        `paused_request_count` and `total_request_count`  are used to track the boundaries
        between these request groups.
        - 0:paused_request_count -> paused requests
        - paused_request_count:total_request_count -> active requests
        - total_request_count:max_requests -> completed requests are moved here.
        The reason for maintaining contiguous tensors rather than multiple
        smaller (e.g., per-group or per-request) tensors is for both 1) speed
        (avoid unnecessary tensor allocations), and 2) compatibility with the
        Flash Attention kernels, which packed contiguous tensors.

        The following happens in this code :
        1. The active token mask tells us which requests are still active and which are completed
        2. If no paused requests are present and no active requests we release all memory and reset.
        3. Concatenate the paused tokens to the active tokens
        4. For the finished requests we release memory blocks and move them to the right
        5. We identify requests that require a new block and add them to the paused requests (i.e move them left)
        6. Resume paused requests & evict overflowing paused requests.
        7. We make changes to the request book keeping tesnsors and setup the tokens for next iteration
        8. We make relevant changes to the token bookkeeping tensors

        Args:
            active_requests_mask (Tensor): 1D Mask tensor marking active requests. (Active request length)
            new_tokens (Tensor): Newly sampled tokens, with one token per active request. (Active request length)
            new_speculative_tokens (Tensor): Newly sampled speculative tokens,
                with num_speculative tokens per active request.
                (num_speculative_tokens, active_request_length)

        Return:
            (Tensor) Newly paused request IDs.
        """
        # 1. The active token mask tells us which requests are still active and which are completed
        # active_request_count -> This corresponds to requests that have not reached EOD or max length
        # finished_request_count are requests that have reached the termination criterion

        # Ensure all inputs are on CPU for bookkeeping operations.
        if active_requests_mask.is_cuda:
            active_requests_mask = active_requests_mask.cpu()
        if new_tokens.is_cuda:
            new_tokens = new_tokens.cpu()
        if new_speculative_tokens is not None and new_speculative_tokens.is_cuda:
            new_speculative_tokens = new_speculative_tokens.cpu()

        self.num_prefill_requests = 0  # all turns to decode
        # All request that were in prefill become decode requests.
        # For the chunked prefill request we will overwrite this the next time add_request
        # is called on that request.
        self.request_in_prefill_status_tensor[self.request_in_prefill_status_tensor == 1] = 0

        if (
            chunked_prefill_request_idx := self.get_index_of_chunked_prefill_request(safe=True)
        ) != -1:
            # Chunked prefill request was active this step.
            # We must keep it active so that the next iteration will add a new chunk to it.
            active_requests_mask[-1] = 1

        active_request_count = (active_requests_mask == 1).sum().item()
        finished_request_count = (active_requests_mask == 0).sum().item()
        assert (
            active_request_count + finished_request_count + self.paused_request_count
            == self.total_request_count
        )

        # Reset attention state.
        self.reset_attention_state()

        # Update total_request_count.
        self.total_request_count = active_request_count + self.paused_request_count

        # 2. If no paused requests are present and no active requests we release memory and reset.
        # Note that this requires no pending chunked prefill request
        if (
            active_request_count + self.paused_request_count == 0
            and self.get_index_of_chunked_prefill_request(safe=False) == -1
        ):
            if finished_request_count > 0:
                finished_idxs = (
                    torch.nonzero(active_requests_mask == 0, as_tuple=True)[0]
                    + self.paused_request_count
                )
                self.release_memory_blocks_from_request_indexes(finished_idxs)

            # Reset request/token counts.
            self.request_to_kv_block_ids.fill_(-1)
            self.total_request_count = 0
            self.active_token_count = 0

            # Request cleanup already returned bound Mamba slots and attention
            # reset cleared varlen metadata. Do not free detached handoff slots.
            return

        # 3. Concatenate the paused tokens to the active tokens if present.
        if self.paused_request_count != 0:
            assert self.paused_tokens is not None
            next_tokens = torch.cat((self.paused_tokens, new_tokens))
            if new_speculative_tokens is not None and self.paused_speculative_tokens is not None:
                new_speculative_tokens = torch.cat(
                    (self.paused_speculative_tokens, new_speculative_tokens), dim=1
                )
        else:
            next_tokens = new_tokens

        # 4. For the finished requests we release memory blocks and move them to the right:-
        #       a) Release all their memory
        #       b) Swap them to the right, so that we have this order [Paused, Active, Finished]
        if finished_request_count > 0:
            finished_idxs = (
                torch.nonzero(active_requests_mask == 0, as_tuple=True)[0]
                + self.paused_request_count
            )
            self.release_memory_blocks_from_request_indexes(finished_idxs)

            if active_request_count > 0:
                finished_idxs_on_left = (
                    torch.nonzero(active_requests_mask[:active_request_count] == 0, as_tuple=True)[
                        0
                    ]
                    + self.paused_request_count
                )
                active_idxs_on_right = (
                    torch.nonzero(active_requests_mask[active_request_count:], as_tuple=True)[0]
                    + active_request_count
                    + self.paused_request_count
                )

                self._move_book_keeping_tensors(
                    src_idxs=active_idxs_on_right,
                    dst_idxs=finished_idxs_on_left,
                    next_tokens=next_tokens,
                    new_speculative_tokens=new_speculative_tokens,
                )

                # Reset chunk ids for recently moved requests.
                self.request_to_kv_block_ids[active_idxs_on_right] = -1
                self.mtp_metadata.reset_request_rows(active_idxs_on_right)
                if self.is_hybrid_model:
                    self.mamba_metadata.request_to_mamba_state_idx[active_idxs_on_right] = -1

        # 5. We identify requests that require a new block and add them to the paused requests (i.e move them left) :-
        #       a) Put requests that have filled their current block and  require a new one in a pause state temporarily
        #       b) Move the paused requests to the left, and active requets to the right
        #       c) Update the paused request count and active_request_count appropriately
        newly_paused_request_ids = None
        if active_request_count > 0:
            active_slice_for_spare = slice(
                self.paused_request_count, active_request_count + self.paused_request_count
            )
            active_requests_requiring_new_block = (
                self._next_decode_block_counts(active_slice_for_spare) > 0
            ).byte()

            # Find the id in request_ids that is the chunked_prefill_request_id. Only one request should be chunked.
            if (
                chunked_prefill_request_idx := self.get_index_of_chunked_prefill_request(safe=True)
            ) != -1:
                active_requests_requiring_new_block[
                    chunked_prefill_request_idx - self.paused_request_count
                ] = 0  # chunked prefill should not be paused
            else:
                max_allowed_active = min(
                    self.max_requests, self.max_tokens // (self.num_speculative_tokens + 1)
                )
                if active_request_count > max_allowed_active:
                    # Force-pause excess requests in a decode-only batch
                    active_requests_requiring_new_block[max_allowed_active:] = 1

            active_requests_requiring_new_block_count = (
                (active_requests_requiring_new_block == 1).sum().item()
            )

            # Swap unfinished active requests on the left side with paused requests on the right side
            # NOTE : We add paused request count because we concatenate
            # paused tokens to the left at the beginning of update requests
            if (
                active_requests_requiring_new_block_count > 0
                and active_requests_requiring_new_block_count != active_request_count
            ):
                active_request_ids_on_left = (
                    torch.nonzero(
                        active_requests_requiring_new_block[
                            :active_requests_requiring_new_block_count
                        ]
                        == 0,
                        as_tuple=True,
                    )[0]
                    + self.paused_request_count
                )
                paused_requests_idxs_on_right = (
                    torch.nonzero(
                        active_requests_requiring_new_block[
                            active_requests_requiring_new_block_count:
                        ],
                        as_tuple=True,
                    )[0]
                    + active_requests_requiring_new_block_count
                    + self.paused_request_count
                )
                dst_idxs = torch.cat((active_request_ids_on_left, paused_requests_idxs_on_right))
                src_idxs = torch.cat((paused_requests_idxs_on_right, active_request_ids_on_left))
                self._move_book_keeping_tensors(
                    src_idxs=src_idxs,
                    dst_idxs=dst_idxs,
                    next_tokens=next_tokens,
                    new_speculative_tokens=new_speculative_tokens,
                )

            if active_requests_requiring_new_block_count > 0:
                # Clone required: request_ids is mutated later in update_requests,
                # while this snapshot is returned to the caller.
                newly_paused_request_ids = self.request_ids[
                    self.paused_request_count : self.paused_request_count
                    + active_requests_requiring_new_block_count
                ].clone()

            self.paused_request_count += active_requests_requiring_new_block_count
            active_request_count -= active_requests_requiring_new_block_count

        # 6. Now that we have the requests in following order [Paused, Active, Finished]
        # We determine how many requests we can resume and resume them

        # For multi-token generation: store previous block IDs BEFORE resume allocates new blocks.
        # This allows us to know which block tokens should go to if they don't cross the boundary.
        # After resume_paused_requests, request_last_kv_block_id will be updated to the NEW block
        # for resumed requests, but we need the OLD block for tokens that don't cross.
        prev_last_block_ids = None
        if self.num_speculative_tokens > 0 and not self.enable_mtp_kv_cache:
            # Clone needed: resume_paused_requests mutates request_last_kv_block_id
            # (assigns new block IDs), but we need the old values later to determine
            # which block tokens should go to when they don't cross a block boundary.
            prev_last_block_ids = self.request_last_kv_block_id.clone()

        # 6.a. First, resume temporarily paused requests.
        active_request_count, newly_paused_request_ids = self.resume_paused_requests(
            active_request_count, newly_paused_request_ids
        )

        # 6.b. Evict requests that overflow the paused-block retention budget.
        evict_request_ids = self.evict_overflow_paused_requests(
            active_request_count, next_tokens, new_speculative_tokens
        )

        # 6.c. Resume any additional requests.
        active_request_count, newly_paused_request_ids = self.resume_paused_requests(
            active_request_count, newly_paused_request_ids
        )

        assert (
            active_request_count > 0
            or self.total_request_count == 0
            or self.chunked_prefill_request_id != -1
        ), "active_request_count == %d with %d paused requests and no hidden chunked prefill." % (
            active_request_count,
            self.paused_request_count,
        )

        # 6.d. Swap the chunked prefill request to the end of the active requests
        # to obey the invariance.
        if (
            chunked_prefill_request_idx := self.get_index_of_chunked_prefill_request(safe=False)
        ) != -1:
            if chunked_prefill_request_idx < self.total_request_count:
                # Chunked prefill request was active this step.
                # Swap to the end of active, then hide it out of bounds.
                self._swap_book_keeping_tensors(
                    src_idxs=torch.tensor(
                        [chunked_prefill_request_idx], device=self.request_ids.device
                    ),
                    dst_idxs=torch.tensor(
                        [self.total_request_count - 1], device=self.request_ids.device
                    ),
                    next_tokens=next_tokens,
                    new_speculative_tokens=new_speculative_tokens,
                )

                # Explicitly decrement the active and total request counts here so that the chunked
                # prefill request metadata is not updated. This will all be restored when the next
                # chunk is added through add_request.
                active_request_count -= 1
                self.total_request_count -= 1
            else:
                # Chunked prefill request was inactive/hidden this step.
                # Pull it to the new boundary so it doesn't drift.
                if chunked_prefill_request_idx != self.total_request_count:
                    self._swap_book_keeping_tensors(
                        src_idxs=torch.tensor(
                            [chunked_prefill_request_idx], device=self.request_ids.device
                        ),
                        dst_idxs=torch.tensor(
                            [self.total_request_count], device=self.request_ids.device
                        ),
                        next_tokens=None,  # Do not swap next_tokens as these indices are out of bounds
                        new_speculative_tokens=None,
                    )

        # 7. We make changes to the request book keeping tesnsors and setup the tokens for next iteration
        assert self.total_request_count == active_request_count + self.paused_request_count

        if self.paused_request_count > 0:
            # Clone needed: next_tokens is a shared buffer that will be overwritten in
            # the next iteration; paused_tokens must persist independently.
            self.paused_tokens = next_tokens[: self.paused_request_count].clone()
            if new_speculative_tokens is not None:
                # Clone needed: same reason as paused_tokens above.
                self.paused_speculative_tokens = new_speculative_tokens[
                    :, : self.paused_request_count
                ].clone()

        # add_ and fill_ calls seems to work as intended with sliced indexing
        # (i.e. x[3:5].add(...) or x[3:5].fill_) but when another tensor is used
        # for indexing, it does not work as expected (i.e. x[y] if x and y are torch tensors)
        self.request_kv_length_offsets[self.paused_request_count : self.total_request_count].add_(
            self.request_query_lengths[self.paused_request_count : self.total_request_count]
        )

        num_generated_tokens = 1 + self.num_speculative_tokens
        self.request_query_lengths[self.paused_request_count : self.total_request_count].fill_(
            num_generated_tokens
        )

        # Clone needed: old_offsets is reused later to compute raw_positions
        # for block-boundary detection. The write-back on the next line overwrites the
        # underlying tensor, so without clone the boundary-crossing logic would see the
        # new offsets instead of the pre-update values.
        old_offsets = self.request_last_kv_block_offset[
            self.paused_request_count : self.total_request_count
        ].clone()

        self.request_last_kv_block_offset[self.paused_request_count : self.total_request_count] = (
            old_offsets + num_generated_tokens
        ) % self.block_size_tokens

        self.active_token_count = active_request_count * num_generated_tokens
        sampled_tokens = next_tokens[self.paused_request_count : self.total_request_count]

        if self.num_speculative_tokens > 0:
            # new_speculative_tokens has shape [num_spec_tokens, num_requests],
            # slice the request dimension (dim 1)
            sampled_speculative_tokens = new_speculative_tokens[
                :, self.paused_request_count : self.total_request_count
            ]
            # This will become [sampled, spec1, spec2, sampled, spec1, spec2 ...]
            # For every request we will have the sampled token followed by the
            # speculative tokens (i.e next indices)
            next_tokens = torch.vstack(
                [sampled_tokens.unsqueeze(0), sampled_speculative_tokens]
            ).T.reshape(-1)
        else:
            next_tokens = sampled_tokens

        self.token_to_input_ids[: self.active_token_count] = next_tokens

        # Req kv length offsets : [0, 5, 10 ... ]
        # For num spec tokens = 2 , this will become [0, 1, 2, 5, 6, 7 10, 11, 12 ...]
        self.token_to_pos_ids[: self.active_token_count] = self.request_kv_length_offsets[
            self.paused_request_count : self.total_request_count
        ].repeat_interleave(num_generated_tokens) + torch.arange(
            num_generated_tokens, device='cpu'
        ).repeat(
            active_request_count
        )
        #
        # Token to request idx : [0, 0, 0, 1, 1, 1, 2, 2, 2 ...]
        self.token_to_request_idx[: self.active_token_count] = torch.arange(
            self.paused_request_count, self.total_request_count, device='cpu'
        ).repeat_interleave(num_generated_tokens)

        self.token_to_position_in_request[: self.active_token_count] = self.token_to_pos_ids[
            : self.active_token_count
        ]

        self.token_to_local_position_within_kv_block[: self.active_token_count] = (
            self.token_to_pos_ids[: self.active_token_count] % self.block_size_tokens
        )

        if self.enable_mtp_kv_cache:
            self._mtp_map_next_decode_tokens(
                slice(self.paused_request_count, self.total_request_count)
            )
            return {
                "newly_paused_request_ids": newly_paused_request_ids,
                "evict_request_ids": evict_request_ids,
            }

        current_block_ids = self.request_last_kv_block_id[
            self.paused_request_count : self.total_request_count
        ]

        # raw positions shape : [active_request_count, num_generated_tokens]
        # e.g block size 6, old_offsets = [1,5,2] , num_generated_tokens = 3
        # raw_positions = [[1, 2, 3], [5, 6, 7], [2, 3, 4]]
        # crosses_boundary = [[False, False, False], [False, True, True], [False, False, False]]
        raw_positions = (
            old_offsets[:, None]
            + 1  # Offset by 1 because old_offsets points to the LAST token
            + torch.arange(num_generated_tokens, device='cpu')[None, :]
        )
        #
        # A token crosses to the next block if its raw_position >= block_size
        crosses_boundary = raw_positions >= self.block_size_tokens

        if not crosses_boundary.any() or self.num_speculative_tokens == 0:
            # Fast path: no tokens cross block boundary, all use current block
            self.token_to_block_idx[: self.active_token_count] = self.request_last_kv_block_id[
                self.paused_request_count : self.total_request_count
            ].repeat_interleave(num_generated_tokens)
        else:

            # Some tokens cross to the next block (this happens for resumed requests)
            #
            # When a request is paused and resumed:
            # 1. It was paused because remaining_space < num_tokens_per_step
            # 2. A NEW block is allocated in resume_paused_requests
            # 3. request_last_kv_block_id is updated to the NEW block
            # 4. The old offset is preserved (wasn't reset)
            #
            # So for resumed requests:
            # - Tokens before the boundary (raw_pos < block_size): go to PREVIOUS block
            # - Tokens at/after the boundary (raw_pos >= block_size): go to CURRENT (new) block
            #
            # For non-resumed requests (no boundary crossing): all go to current block
            #
            # We use prev_last_block_ids which was stored BEFORE resume_paused_requests
            # was called, so it contains the OLD block IDs before new blocks were allocated.

            # Get previous block IDs (stored before resume_paused_requests)
            prev_block_ids = prev_last_block_ids[
                self.paused_request_count : self.total_request_count
            ]  # [active_count]

            # For each request, check if ANY token crosses (i.e., request was resumed)
            request_has_crossing = crosses_boundary.any(dim=1)  # [active_count]

            # Build block_idx: [active_count, N]
            # Start with current (new) block for all
            # Lets say current block ids is [a1, a2 , a3] and num generated_tokens is 3
            # This will be [[a1, a1, a1], [a2, a2, a2], [a3, a3, a3]]
            # No clone needed: expand() returns a read-only view, and downstream
            # torch.where() and .flatten() both return new tensors without in-place mutation.
            block_idx = current_block_ids[:, None].expand(
                -1, num_generated_tokens
            )  # [active_count, N]

            # For requests that have crossing, tokens BEFORE boundary use prev block
            # crosses_boundary is False for tokens before boundary
            # So: where request_has_crossing AND NOT crosses_boundary, use prev_block
            use_prev_block = request_has_crossing[:, None] & ~crosses_boundary  # [active_count, N]

            # Apply previous block IDs where needed
            prev_block_ids_expanded = prev_block_ids[:, None].expand(-1, num_generated_tokens)
            block_idx = torch.where(use_prev_block, prev_block_ids_expanded, block_idx)

            # Convert back to 1d tensor
            self.token_to_block_idx[: self.active_token_count] = block_idx.flatten()

        return {
            "newly_paused_request_ids": newly_paused_request_ids,
            "evict_request_ids": evict_request_ids,
        }

    def active_sampling_filter_flags(
        self, active_request_count: Optional[int] = None
    ) -> Tuple[bool, bool]:
        """Return `(no_top_k, no_top_p)` batch-level flags for the active batch.

        These are read from the pinned CPU sampling metadata, so they incur no GPU sync.
        They are used in several places to decide whether to skip sampling-filtering work.
        """
        if active_request_count is None:
            active_request_count = self.total_request_count - self.paused_request_count
        if active_request_count <= 0:
            return True, True

        top_k = self.active_request_metadata["top_k"][:active_request_count]
        top_p = self.active_request_metadata["top_p"][:active_request_count]
        no_top_k = bool(is_no_op_top_k(top_k).all())
        no_top_p = bool(is_no_op_top_p(top_p).all())
        return no_top_k, no_top_p

    def _processed_log_probs(
        self, logits: Tensor, sampling: Optional[Sampling], row_to_request: Optional[Tensor] = None
    ) -> Tensor:
        """Calculate raw or sampling-processed per-row log probabilities.

        Args:
            logits (Tensor): Raw logits with shape `[num_rows, vocab_size]`.
            sampling (Optional[Sampling]): Backend providing processed logprobs.
            row_to_request (Optional[Tensor]): Explicit CPU mapping from each
                logit row to an active request, or `None` if row `i` belongs to
                active request `i`.

        Returns:
            Tensor: Per-row log probabilities over the vocabulary.
        """
        if self.config.logprobs_mode == "raw_logprobs":
            return F.log_softmax(logits, dim=-1)

        assert sampling is not None, "processed_logprobs requires a sampling backend"
        return sampling.log_probs_kernel(logits, self, token_to_request_index=row_to_request)

    def calculate_log_probs_tensors(
        self,
        logits: Tensor,
        new_tokens: Tensor,
        only_last_token_logits: Optional[bool] = False,
        sampling: Optional[Sampling] = None,
        row_to_request: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Calculate selected-token and full-distribution log probabilities.

        Args:
            logits (Tensor): Raw model output logits with shape
                `[1, sequence_length, vocab_size]`.
            new_tokens (Tensor): Newly sampled tokens for active requests.
            only_last_token_logits (Optional[bool]): Whether logits contain only
                each request's final token row.
            sampling (Optional[Sampling]): Sampling backend used for processed
                log probabilities.
            row_to_request (Optional[Tensor]): Explicit CPU mapping from each
                logit row to an active request.

        Returns:
            Tuple[Tensor, Tensor]: Selected-token log probabilities flattened in
                active-token order and the full per-row log-probability tensor.
        """
        logits_squeezed = logits.squeeze(0)
        n_active = self.total_request_count - self.paused_request_count

        if only_last_token_logits or self.is_decode_only():
            seq_idx = torch.arange(len(new_tokens), dtype=torch.int32, device=logits.device)
            active_logits = logits_squeezed[: len(new_tokens)].float()
            log_probs = self._processed_log_probs(active_logits, sampling, row_to_request)
            selected_log_probs = log_probs[seq_idx, new_tokens]
            if self.config.logprobs_mode != "raw_logprobs" and not all(
                self.active_sampling_filter_flags(n_active)
            ):
                if row_to_request is None:
                    temperature = self.gpu_view.temperature[: len(new_tokens)]
                else:
                    temperature = self.gpu_view.temperature[
                        row_to_request.to(logits.device, non_blocking=True)
                    ]
                # Greedy rows carry the neutral temperature 1.0, so every divisor is positive.
                scaled = active_logits / temperature.unsqueeze(1)
                gathered = scaled.gather(1, new_tokens.view(-1, 1).long()).squeeze(1)
                tempered = gathered - scaled.logsumexp(dim=1)
                selected_log_probs = torch.where(
                    torch.isfinite(selected_log_probs), selected_log_probs, tempered
                )
            return selected_log_probs, log_probs

        logits_squeezed = logits_squeezed.float()
        active_query_lengths_gpu = self.gpu_view.request_query_lengths[:n_active]

        # Shift away each request's first prompt token, then insert its sampled token.
        active_token_ids = self.gpu_view.token_to_input_ids[: self.active_token_count].roll(-1, 0)
        new_token_idx = active_query_lengths_gpu.cumsum(0) - 1
        active_token_ids[new_token_idx] = new_tokens

        # Prompt rows score tokens the engine did not sample, so they always use the
        # raw distribution. Sampling settings apply only to engine-sampled rows. Top-N
        # log-probs are read from `log_probs`, so prompt top-N stays raw as well.
        log_probs = F.log_softmax(logits_squeezed, dim=-1)
        num_sampled = 0
        if self.config.logprobs_mode != "raw_logprobs":
            # A partial chunk's final row scores its next prompt token. The chunked
            # prefill request is always the last active request.
            num_sampled = n_active
            chunked_idx = self.get_index_of_chunked_prefill_request(safe=True)
            if chunked_idx != -1:
                assert (
                    chunked_idx == self.total_request_count - 1
                ), "chunked prefill request must be the last active request"
                num_sampled -= 1
            if num_sampled > 0:
                sampled_idx = new_token_idx[:num_sampled]
                sampled_logits = logits_squeezed[sampled_idx]
                log_probs[sampled_idx] = self._processed_log_probs(
                    sampled_logits, sampling, torch.arange(num_sampled)
                )
        seq_idx = torch.arange(self.active_token_count, device=log_probs.device)
        selected_log_probs = log_probs[seq_idx, active_token_ids]
        if num_sampled > 0 and not all(self.active_sampling_filter_flags(n_active)):
            # Sampled tokens outside the filtered support fall back to the tempered logprob.
            temperature = self.gpu_view.temperature[:num_sampled]
            scaled = sampled_logits / temperature.unsqueeze(1)
            gathered = scaled.gather(1, new_tokens[:num_sampled].view(-1, 1).long()).squeeze(1)
            tempered = gathered - scaled.logsumexp(dim=1)
            sampled = selected_log_probs[sampled_idx]
            selected_log_probs[sampled_idx] = torch.where(
                torch.isfinite(sampled), sampled, tempered
            )
        return selected_log_probs, log_probs

    def calculate_log_probs(
        self,
        logits: Tensor,
        new_tokens: Tensor,
        only_last_token_logits: Optional[bool] = False,
        sampling: Optional[Sampling] = None,
    ) -> Tuple[List[List[float]], Tensor]:
        """Calculate log probs for all active requests and return them.

        TODO: @wdykas support top-n log probs.

        Args:
            logits (Tensor): Raw model output logits with shape [1, sequence_length, vocab_size].
            new_tokens (Tensor): The newly sampled tokens.
            only_last_token_logits (bool): If set, the logits are from only the last token in each request
            sampling (Optional[Sampling]): Backend used to optionally modify log-probs.

        Returns:
            List of lists where each inner list contains log probs for a request in the
            same order as the active requests (from paused_request_count to total_request_count).
            log_probs (Tensor): Used to compute top n logprobs later if required.
        """

        selected_log_probs, log_probs = self.calculate_log_probs_tensors(
            logits, new_tokens, only_last_token_logits=only_last_token_logits, sampling=sampling
        )

        if only_last_token_logits or self.is_decode_only():
            return [[lp] for lp in selected_log_probs.tolist()], log_probs

        active_slice = slice(self.paused_request_count, self.total_request_count)
        active_query_lengths = self.request_query_lengths[active_slice]
        selected_log_probs_list = selected_log_probs.cpu().split(
            active_query_lengths.tolist(), dim=0
        )

        # Convert each log prob tensor into a list
        return [lp.tolist() for lp in selected_log_probs_list], log_probs

    def capture_prompt_logprob_writes(self) -> List[PromptLogprobsWrite]:
        """Record where this step's prompt log-prob rows will be cached, and pin those blocks.

        Must run before `update_requests`, while the active layout still describes
        the forward that produced the rows. The pin keeps a finished request's
        blocks from being evicted and reused before `commit_prompt_logprob_writes`
        stores the rows, which under async scheduling happens after admission.

        Returns:
            List[PromptLogprobsWrite]: One entry per prefill request with prompt rows.
        """
        if not self.enable_prefix_caching:
            return []
        n_active = self.total_request_count - self.paused_request_count
        metadata = self.active_request_metadata
        top_n = metadata["top_n_logprobs"][:n_active]
        active_slice = slice(self.paused_request_count, self.total_request_count)
        caches_prompt_logprobs = (
            metadata["return_log_probs"][:n_active]
            & ~metadata["skip_prompt_log_probs"][:n_active]
            & (top_n <= MAX_CACHED_PROMPT_TOP_N_LOGPROBS)
            & (self.request_in_prefill_status_tensor[active_slice] == 1)
        )
        if not caches_prompt_logprobs.any():
            return []

        query_lengths = self.request_query_lengths[active_slice]
        row_offsets = (query_lengths.cumsum(0) - query_lengths).tolist()
        chunked_index = self.get_index_of_chunked_prefill_request(safe=True)
        writes = []
        for request_index in caches_prompt_logprobs.nonzero().flatten().tolist():
            first_row = row_offsets[request_index]
            num_rows = int(query_lengths[request_index])
            is_partial_chunk = request_index == chunked_index - self.paused_request_count
            # A completed prompt's final row scores the first generated token.
            num_prompt_rows = num_rows if is_partial_chunk else num_rows - 1
            if num_prompt_rows <= 0:
                continue
            rows = slice(first_row, first_row + num_prompt_rows)
            positions = self.token_to_position_in_request[rows]
            next_token_ids = self.token_to_input_ids[first_row + 1 : first_row + num_rows].clone()
            if is_partial_chunk:
                next_token_ids = torch.cat(
                    (next_token_ids, torch.tensor([self.chunked_prefill_next_prompt_token_id]))
                )
            writes.append(
                PromptLogprobsWrite(
                    request_index=request_index,
                    num_rows=num_prompt_rows,
                    top_n=int(top_n[request_index]),
                    block_ids=self.request_to_kv_block_ids[
                        self.paused_request_count + request_index
                    ][positions // self.block_size_tokens].clone(),
                    slots=positions % self.block_size_tokens,
                    next_token_ids=next_token_ids,
                )
            )
        if writes:
            self.kv_block_allocator.retain_memory_blocks(
                torch.cat([write.block_ids for write in writes]).unique().tolist()
            )
        return writes

    def commit_prompt_logprob_writes(
        self,
        writes: List[PromptLogprobsWrite],
        log_probs: Optional[List[List[float]]],
        top_n_logprobs: Optional[Dict[int, List[Tuple[Tensor, Tensor]]]],
    ) -> None:
        """Cache captured prompt log-prob rows on their blocks and release the pins.

        Args:
            writes: Destinations returned by `capture_prompt_logprob_writes`.
            log_probs: Selected log-probs per active request for the same step.
            top_n_logprobs: Top-N values and token IDs per active request and row.
        """
        if not writes:
            return
        allocator = self.kv_block_allocator
        try:
            for write in writes:
                rows = log_probs[write.request_index][: write.num_rows]
                if write.top_n > 0:
                    top_n_rows = top_n_logprobs[write.request_index][: write.num_rows]
                    top_n_values = torch.stack([values for values, _ in top_n_rows])
                    top_n_ids = torch.stack([token_ids for _, token_ids in top_n_rows])
                else:
                    top_n_values = torch.empty((write.num_rows, 0), dtype=torch.float32)
                    top_n_ids = torch.empty((write.num_rows, 0), dtype=torch.int64)
                allocator.store_prompt_logprobs(
                    block_ids=write.block_ids.numpy(),
                    slots=write.slots.numpy(),
                    log_probs=torch.tensor(rows, dtype=torch.float32).numpy(),
                    top_n_log_probs=top_n_values.float().numpy(),
                    top_n_token_ids=top_n_ids.long().numpy(),
                    next_token_ids=write.next_token_ids.numpy(),
                )
        finally:
            allocator.release_memory_blocks(
                torch.cat([write.block_ids for write in writes]).unique()
            )

    def get_kvcache_utilization_stats(self) -> dict:
        """Compute KV cache buffer utilization stats for the current step.

        Returns a dictionary with counts and percentages for both allocated block
        usage (overall buffer occupancy) and active usage (blocks referenced by
        currently active requests this step).

        Return:
            {
            'total_blocks': int,
            'allocated_blocks': int,
            'active_unique_blocks': int,
            'allocated_utilization': float,
            'active_utilization': float,
            'active_request_count': int,
            'paused_request_count': int,
            'gtd_block_count': int,
            }
        """
        # Total usable blocks exclude the reserved dummy block.
        total_blocks = max(self.kv_block_allocator.pool_size - 1, 1)
        block_count_avail = int(self.kv_block_allocator.pool_avail)

        # Overall allocated blocks in the buffer right now.
        allocated_blocks = (self.kv_block_allocator.pool_size - 1) - block_count_avail
        allocated_blocks = int(max(0, allocated_blocks))

        # Active unique blocks referenced by current active requests only.
        active_start = self.paused_request_count
        active_end = self.total_request_count
        if active_end > active_start:
            active_rows = self.request_to_kv_block_ids[active_start:active_end]
            # Filter valid block ids (>= 0) and count unique ids.
            valid_ids = active_rows[active_rows >= 0]
            if valid_ids.numel() > 0:
                unique_ids = torch.unique(valid_ids)
                active_unique_blocks = int(unique_ids.numel())
            else:
                active_unique_blocks = 0
        else:
            active_unique_blocks = 0

        allocated_utilization = float(allocated_blocks) / float(total_blocks)
        active_utilization = float(active_unique_blocks) / float(total_blocks)

        # Diagnostic helpers
        total_request_count = int(self.total_request_count)
        return {
            'total_blocks': int(total_blocks),
            'allocated_blocks': int(allocated_blocks),
            'active_unique_blocks': int(active_unique_blocks),
            'allocated_utilization': allocated_utilization,
            'active_utilization': active_utilization,
            'active_request_count': int(self.get_active_request_count()),
            'paused_request_count': int(self.paused_request_count),
            'block_count_avail': int(block_count_avail),
            'active_token_count': int(self.active_token_count),
            'total_request_count': int(total_request_count),
            'max_requests': int(self.max_requests),
        }

    # ----- VLM per-request data management -----

    def add_vlm_request_data(
        self,
        request_id: int,
        image_embeddings: Optional[Tensor] = None,
        image_token_mask: Optional[Tensor] = None,
    ) -> None:
        """Attach per-request image data to the context.

        Called at add_request time when a multimodal request has images.
        No-op overhead for text-only requests that never call this.

        Args:
            request_id: The request identifier.
            image_embeddings: Tensor of shape [seq_img, 1, hidden] or None.
            image_token_mask: 1-D tensor with -1 for text positions and
                non-negative indices for image embedding positions; or None.
        """
        self._request_to_image_embeddings[request_id] = image_embeddings
        self._request_to_image_token_mask[request_id] = image_token_mask
        if image_embeddings is not None:
            self._request_to_image_token_count[request_id] = int(
                image_embeddings.shape[0] * image_embeddings.shape[1]
            )
        else:
            self._request_to_image_token_count[request_id] = 0

    def remove_vlm_request_data(self, request_id: int) -> None:
        """Remove image data for a finished request."""
        self._request_to_image_embeddings.pop(request_id, None)
        self._request_to_image_token_mask.pop(request_id, None)
        self._request_to_image_token_count.pop(request_id, None)

    @property
    def has_vlm_data(self) -> bool:
        """True iff any active request has attached image data.

        Used by callers on the hot path (``TextGenerationController._
        dynamic_step_forward_logits``) to skip ``current_image_token_mask``
        / ``current_image_embeddings`` entirely on text-only workloads.
        """
        return bool(self._request_to_image_token_mask)

    def current_image_token_mask(self) -> Optional[Tensor]:
        """Flattened image-token mask aligned with current_input_ids.

        Returns a [1, padded_active_token_count] tensor with -1 for non-image
        positions and non-negative indices into the concatenated image
        embeddings, or None when there are no active tokens. During
        decode-only steps (no image tokens consumed) returns all -1.
        """
        # Text-only workloads never populate the per-request VLM dicts; short-
        # circuit so the decode hot path doesn't pay for .tolist() / torch.cat.
        if not self._request_to_image_token_mask:
            return None

        if self.padded_active_token_count is None or self.padded_active_token_count == 0:
            return None

        if self.is_decode_only():
            # Return the same [1, padded_active_token_count] shape the prefill
            # branch does. Callers advanced-index a batch-first [b, seq, h]
            # embedding tensor with this mask; the 2D form is the one that
            # broadcasts correctly across the batch axis, a 1D mask would
            # attempt to select along dim 0 and either error or silently
            # index wrong.
            return torch.full(
                (1, self.padded_active_token_count),
                -1,
                dtype=torch.long,
                device=torch.cuda.current_device(),
            )

        # Batch the three device→host copies into a single sync to keep the
        # prefill hot path from stalling three separate times per step. A full
        # vectorization (build the flat mask on-device via cumsum + gather)
        # would remove even this remaining sync; TODO before this path takes
        # heavy multimodal traffic.
        active_slice = slice(self.paused_request_count, self.total_request_count)
        _sync_batch = torch.stack(
            [
                self.request_ids[active_slice],
                self.request_query_lengths[active_slice],
                # KV offset — how far into the stored prompt this step begins.
                # Non-zero under chunked prefill and after pause/resume, so
                # slicing per_request_mask must start at kv_offset, not 0.
                self.request_kv_length_offsets[active_slice],
            ],
            dim=0,
        ).tolist()
        active_request_ids, active_query_lengths, active_kv_offsets = (
            _sync_batch[0],
            _sync_batch[1],
            _sync_batch[2],
        )

        segments: List[Tensor] = []
        cumulative_offset = 0
        for request_id, query_len, kv_offset in zip(
            active_request_ids, active_query_lengths, active_kv_offsets
        ):
            per_request_mask = self._request_to_image_token_mask.get(request_id, None)
            if per_request_mask is None or kv_offset >= per_request_mask.numel():
                # Past the end of the stored prompt mask — decode step, or a
                # text-only request. Return an all-text (-1) segment; the
                # stored mask is prompt-length and doesn't cover generated
                # positions.
                seg = torch.full(
                    (query_len,), -1, dtype=torch.long, device=torch.cuda.current_device()
                )
            else:
                # kv_offset is normally 0 for a fresh prefill and grows with
                # chunked prefill / pause-and-resume — slice into the stored
                # mask from where this step actually resumes.
                seg = per_request_mask[kv_offset : kv_offset + query_len].clone()
                # Pad if the request is being prefilled beyond the mask (mixed
                # prefill+decode chunk).
                if seg.numel() < query_len:
                    pad = torch.full(
                        (query_len - seg.numel(),), -1, dtype=seg.dtype, device=seg.device
                    )
                    seg = torch.cat([seg, pad])
                positive = seg >= 0
                if positive.any():
                    seg[positive] += cumulative_offset

            segments.append(seg)
            cumulative_offset += int(self._request_to_image_token_count.get(request_id, 0))

        if len(segments) == 0:
            return None

        mask = torch.cat(segments, dim=0)
        if mask.numel() < int(self.padded_active_token_count):
            pad = torch.full(
                (int(self.padded_active_token_count) - mask.numel(),),
                -1,
                dtype=torch.long,
                device=mask.device,
            )
            mask = torch.cat([mask, pad], dim=0)
        return mask.unsqueeze(0)

    def current_image_embeddings(self) -> Optional[Tensor]:
        """Concatenate image embeddings for active requests.

        Each per-request embedding has shape [seq_img_i, 1, hidden] where
        seq_img_i may vary across requests under dynamic resolution. Each is
        flattened to [seq_img_i, hidden], concatenated along dim 0, and
        unsqueezed to [sum(seq_img_i), 1, hidden]. The downstream consumer
        does ``permute(1, 0, 2).reshape(-1, hidden)`` to yield the flat
        [total_image_tokens, hidden] array indexed by
        :meth:`current_image_token_mask`.

        Returns tensor of shape [total_image_tokens, 1, hidden] or None.
        """
        # Text-only workloads never populate the per-request VLM dicts; short-
        # circuit so the decode hot path doesn't pay for .tolist() / torch.cat.
        if not self._request_to_image_embeddings:
            return None

        # Decode steps consume no image tokens, so the concatenated embedding
        # is unused. Short-circuit before the .tolist() sync + torch.cat to
        # keep the decode critical path free of the D2H stall that would
        # otherwise fire on every step, mirroring the mask helper above.
        if self.is_decode_only():
            return None

        active_request_ids = self.request_ids[
            self.paused_request_count : self.total_request_count
        ].tolist()

        parts: List[Tensor] = []
        for request_id in active_request_ids:
            emb = self._request_to_image_embeddings.get(request_id, None)
            if emb is not None:
                parts.append(emb.reshape(-1, emb.shape[-1]))
        if not parts:
            return None
        return torch.cat(parts, dim=0).unsqueeze(1)
