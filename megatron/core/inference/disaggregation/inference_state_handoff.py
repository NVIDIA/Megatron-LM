# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Engine-side lifecycle for disaggregated prefill/decode state handoff."""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections import deque
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Dict

import torch

from megatron.core.inference.config import KVCacheManagementMode
from megatron.core.inference.disaggregation.coordinator_setup import NativeDisaggregationConfig
from megatron.core.inference.disaggregation.decode_admission import (
    additional_decode_blocks,
    admit_prefilled_decode,
    can_admit_prefilled_decode,
)
from megatron.core.inference.disaggregation.handoff_completion_tracker import (
    HandoffCompletionTracker,
)
from megatron.core.inference.disaggregation.handoff_wire_protocol import (
    strip_registered_nixl_agent_metadata,
)
from megatron.core.inference.disaggregation.mtp_draft_handoff import (
    MTP_DRAFT_Q_KEY,
    MTP_DRAFT_SAMPLE_METHOD_KEY,
    MTP_VERIFICATION_KEY,
    decode_mtp_draft_q,
    encode_mtp_draft_q,
)
from megatron.core.inference.disaggregation.pending_handoff_imports import (
    DeferredKvHandoff,
    HandoffRequestMetadata,
    PendingKvImport,
    PendingSSMImport,
    publishable_block_count,
)
from megatron.core.inference.disaggregation.ssm_reshard import SSMShardLayout, SSMStateDims
from megatron.core.inference.disaggregation.transfer_backends.base import (
    TransferStartError,
    construct_kv_transfer_backend_class,
)
from megatron.core.inference.disaggregation.utils import (
    drop_transfer_prefix_blocks,
    dsa_index_key_transfer_view,
    dsa_transfer_meta,
    transfer_block_count,
    transfer_peer_records,
)
from megatron.core.inference.inference_request import (
    DynamicInferenceEvent,
    DynamicInferenceEventType,
    Status,
    compute_block_hashes_batched,
)
from megatron.core.utils import get_pg_rank, get_pg_size

if TYPE_CHECKING:
    from megatron.core.inference.engines.dynamic_engine import RequestEntry
    from megatron.core.inference.inference_request import DynamicInferenceRequest
    from megatron.core.inference.sampling_params import SamplingParams

_SSM_STATE_KINDS = ("conv", "recurrent")


def _pack_block_hash_salt(block_hash_salt: dict[int, str]) -> list[tuple[int, str]]:
    """Encode an integer-keyed salt map without MessagePack map keys."""
    return sorted(block_hash_salt.items())


def _unpack_block_hash_salt(packed_salt) -> dict[int, str] | None:
    """Decode and validate a position-to-salt sequence from handoff metadata."""
    if packed_salt is None:
        return None
    if isinstance(packed_salt, dict):
        entries = packed_salt.items()
    elif isinstance(packed_salt, (list, tuple)):
        entries = packed_salt
    else:
        raise TypeError("block_hash_salt must be a mapping or sequence of (position, salt) pairs.")
    block_hash_salt = {}
    for entry in entries:
        if (
            not isinstance(entry, (list, tuple))
            or len(entry) != 2
            or type(entry[0]) is not int
            or entry[0] < 0
            or not isinstance(entry[1], str)
        ):
            raise TypeError("block_hash_salt entries must be (non-negative int, str) pairs.")
        position, salt = entry
        if position in block_hash_salt:
            raise ValueError(f"Duplicate block_hash_salt position: {position}.")
        block_hash_salt[position] = salt
    return block_hash_salt


@dataclass(frozen=True)
class _PreparedHandoffMetadata:
    """Per-request metadata assembled once for a completed prefill batch."""

    local_blocks: list[int]  # Full prompt block table, including a partial tail.
    local_ssm_slot: int | None
    kv_meta: Any
    ssm_meta: Any
    resume_tokens: list[int]
    resume_log_probs: list[float]
    mtp_draft_q: dict | None = None  # Encoded draft distributions for rejection verification.


class InferenceStateHandoffMixin:
    """Optional KV/SSM handoff behavior composed into the dynamic engine."""

    requires_recurrent_state_dummy_slot = True

    def _finalize_request(self, request_entry: RequestEntry) -> DynamicInferenceRequest:
        """Attach merged RL history before the completion is consumed or sent."""
        request = super()._finalize_request(request_entry)
        if request.disaggregated_params:
            # The merged record includes evictions from all prefill checkpoints.
            request.disaggregated_params["kv_meta"]["request_metadata"] = asdict(
                HandoffRequestMetadata.from_request(request)
            )
        return request

    def _initialize_disaggregation_state(self) -> None:
        """Initialize state without importing or constructing a transfer backend."""

        self._disagg_config: NativeDisaggregationConfig | None = None
        self._require_handoff_claim = False
        self._pinned_handoff_blocks: Dict[int, list] = {}  # Request ID -> pinned KV block IDs.
        self._pinned_handoff_ssm_slots: Dict[int, int] = {}  # Request ID -> detached live slot.
        self._kv_transfer_agent = None
        self._dsa_transfer_agent = None  # DSA indexer-key cache, paged like the KV cache.
        self._dsa_local_meta = None
        self._kv_peer_metas = None  # KV descriptors for this PP stage's TP ranks.
        self._pp_kv_peer_metas = None  # Each PP stage's set of TP KV descriptors.
        self._ssm_transfer_agents = {}
        self._pp_ssm_peer_metas = None  # Each PP stage's TP SSM descriptors.
        self._deferred_kv_handoffs = deque()
        self._pending_kv_imports = deque()
        self._quarantined_kv_imports: list[PendingKvImport] = []
        self._pending_handoff_hash_owners: dict[int, int] = {}
        self._handoff_completion_tracker: HandoffCompletionTracker | None = None
        # Request ID -> (failed, all model-parallel ranks are source-safe).
        self._handoff_completion_notifications: dict[int, tuple[bool, bool]] = {}
        self._failed_handoff_requests: set[int] = set()
        self._pending_kv_pushes: list = []
        self._deferred_handoff_releases: set[int] = set()
        self._kv_transfer_role: str | None = None

    def _get_disaggregation_config(self) -> NativeDisaggregationConfig | None:
        return self._disagg_config

    def _is_disaggregated_role(self, role: str) -> bool:
        return self._kv_transfer_role == role

    def _handoff_push_error_source_safe(self, error: Exception) -> bool:
        return not isinstance(error, TransferStartError) or error.storage_safe

    def _notify_kv_read_done(self, request_id: int) -> None:
        """Hook for control planes that release source storage after transfer completion."""

    def _notify_kv_transfer_ready(self, request_id: int, cached_prefix_blocks: int) -> None:
        """Hook used when decode commits storage for a two-sided transfer."""

    def _setup_handoff_completion_tracking(self, hostname: str | None = None) -> None:
        """Create the CPU path used to aggregate model-parallel transfer completion."""

        self._handoff_completion_tracker = HandoffCompletionTracker(
            self.zmq_context, self.pg_collection.mp, hostname
        )
        self.zmq_sockets.extend(self._handoff_completion_tracker.sockets)

    def _drain_handoff_completion_notifications(self) -> list[tuple[int, bool, bool]]:
        """Collect decisions that the existing MP schedule broadcast must distribute.

        Side: decode MP coordinator; pull and push transport paths.
        """

        if self._handoff_completion_tracker is None:
            return []
        return self._handoff_completion_tracker.drain_completed()

    def _record_handoff_completion_notification(
        self, request_id: int, failed: bool, source_safe: bool
    ) -> None:
        """Record the coordinator's shared admission decision on every MP rank.

        Side: decode engine; pull and push transport paths.
        """

        if request_id in self._failed_handoff_requests:
            if failed and source_safe:
                self._failed_handoff_requests.remove(request_id)
                self._notify_kv_read_done(request_id)
                self._notify_request_aborted(request_id, source_safe=True)
            return
        if not failed and source_safe:
            self._notify_kv_read_done(request_id)
        self._handoff_completion_notifications[request_id] = (failed, source_safe)

    @property
    def pending_kv_import_count(self) -> int:
        """Number of decode requests waiting for capacity or transfer completion.

        Side: decode engine; pull and push transport paths.
        """

        return len(self._deferred_kv_handoffs) + len(self._pending_kv_imports)

    @property
    def has_admittable_kv_import(self) -> bool:
        """Whether a completed import can be handled at the next admission point."""

        for pending in self._pending_kv_imports:
            decision = self._handoff_completion_notifications.get(pending.request_id)
            if decision is None:
                continue
            failed, _ = decision
            if (
                failed
                or pending.cancel_requested
                or can_admit_prefilled_decode(self.context, len(pending.resume_tokens))
            ):
                return True
        return False

    @property
    def pending_kv_push_count(self) -> int:
        """Number of prefill sends waiting for transport completion.

        Side: prefill engine; push transport path only.
        """

        return len(self._pending_kv_pushes)

    @property
    def pinned_handoff_block_count(self) -> int:
        """Number of prefill KV blocks retained for unfinished handoffs."""

        return sum(len(blocks) for blocks in self._pinned_handoff_blocks.values())

    def _reset_pending_kv_imports(self) -> None:
        """Drain and release pending handoff transfers before an engine reset."""

        unsafe_pushes = []
        for request_id, handles in self._pending_kv_pushes:
            if not self._wait_for_transfer_handles(*handles):
                unsafe_pushes.append((request_id, handles))
        self._pending_kv_pushes = unsafe_pushes
        for request_id in list(self._deferred_handoff_releases):
            self._deferred_handoff_releases.discard(request_id)
            self.release_handoff_blocks(request_id)

        while self._deferred_kv_handoffs:
            handoff = self._deferred_kv_handoffs.popleft()
            if not handoff.future.done():
                handoff.future.cancel()
        unsafe = deque()
        while self._pending_kv_imports:
            pending = self._pending_kv_imports.popleft()
            safe_to_release = self._wait_for_pending_storage(pending)
            if safe_to_release:
                self._release_pending_kv_import(pending)
                if not pending.future.done():
                    pending.future.cancel()
            else:
                unsafe.append(pending)
        self._pending_kv_imports = unsafe
        quarantined = []
        for pending in self._quarantined_kv_imports:
            safe_to_release = self._wait_for_pending_storage(pending)
            if safe_to_release:
                self._release_pending_kv_import(pending)
            else:
                quarantined.append(pending)
        self._quarantined_kv_imports = quarantined
        if unsafe_pushes or unsafe or quarantined:
            raise RuntimeError(
                "Cannot reset while KV handoff transfers may still access cache storage"
            )
        if self._pinned_handoff_blocks or self._pinned_handoff_ssm_slots:
            raise RuntimeError(
                "Cannot reset while handoff state remains pinned; wait for RELEASE_KV"
            )
        self._handoff_completion_notifications.clear()
        self._failed_handoff_requests.clear()
        self._pending_handoff_hash_owners.clear()

    def _pending_prefill_block_hashes(self) -> set[int]:
        """Prevent recovery prefill from duplicating blocks reserved by imports."""
        return set(self._pending_handoff_hash_owners)

    def schedule_waiting_requests(self) -> None:
        """Recover evicted decodes locally, but reject new prompt submissions.

        Side: decode engine; pull and push transport paths.
        """

        if self._kv_transfer_role == "decode":
            for request_id in self.waiting_request_ids:
                if not any(
                    event.type == DynamicInferenceEventType.EVICT
                    for event in self.get_request(request_id).events
                ):
                    raise RuntimeError(
                        "A disaggregated decode engine cannot schedule prompt prefill requests"
                    )
            # The base engine checkpoints an evicted request's prompt + output.
            # Reuse its recovery path (including hybrid state and logprobs) for
            # both native and external control planes. No new source read is needed.
            super().schedule_waiting_requests()
            # Async scheduling reaches this point after consuming the previous
            # forward's logits. The legacy path does not retain logits across steps.
            self._admit_pending_kv_imports()
            return
        super().schedule_waiting_requests()

    def setup_kv_transfer(self, role: str, *, require_handoff_claim: bool = False) -> None:
        """Bring up the KV transfer agents for this engine.

        This method must be called collectively by every model-parallel rank in
        the engine because each rank participates in PP and TP metadata gathers.

        Args:
            role: "prefill" or "decode"; used to name the local transfer agent.
            require_handoff_claim: The external control plane guarantees a
                successful source-coordinator claim before every remote read.
                Enables expiration of unclaimed offers; never expires readers.
        """
        if role not in ("prefill", "decode"):
            raise ValueError(f"KV transfer role must be 'prefill' or 'decode', got {role!r}")
        if self.context.cache_dsa_indexer_keys and self.context.num_speculative_tokens:
            raise ValueError(
                "Disaggregated KV transfer does not support DSA models with MTP speculative "
                "decoding; DSA inference decodes one token per request"
            )
        if self.context.is_hybrid_model:
            if role == "decode" and self.context.mamba_slot_allocator is not None:
                raise RuntimeError(
                    "A hybrid decode handoff writes directly into live SSM state, but "
                    "this context allocated a Mamba prefix cache; build it with "
                    "InferenceConfig.disaggregation_role='decode'"
                )
        if self.context.kv_cache_management_mode != KVCacheManagementMode.PERSIST:
            raise ValueError(
                "Disaggregated KV transfer requires kv_cache_management_mode='persist'; "
                "offload and recompute invalidate registered transfer buffers"
            )
        if self.context.moe_enable_routing_replay:
            raise ValueError(
                "Disaggregated KV transfer does not support MoE routing replay; "
                "handoffs do not transfer the prompt's routing-replay buffers"
            )
        if role == "decode":
            # Shared launch flags still apply to prefill workers. Disable only
            # this engine's admission gate so eviction recovery cannot wait for
            # a missing graph; existing captured graphs remain usable.
            self.cuda_graph_all_prefills = False
        self._kv_transfer_role = role
        self.context.kv_transfer_enabled = True
        self._require_handoff_claim = require_handoff_claim
        backend_cls = construct_kv_transfer_backend_class(self.context.config.kv_transport_backend)

        # Prefill output blocks stay pinned until the peer finishes reading
        # them. Decode requests consume imports but do not produce another
        # handoff, so pinning their completed blocks would retain cache state
        # without a downstream release acknowledgement.
        allocator = self.context.kv_block_allocator
        assert allocator.enable_prefix_caching, (
            "KV handoff requires prefix caching on both prefill and decode "
            "engines (--inference-dynamic-batching-prefix-caching)."
        )
        allocator.enable_handoff_pinning = role == "prefill"

        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        agent_name = f"{role}-rank{rank}-{uuid.uuid4().hex}"

        # TP topology, so a peer at a different TP can re-shard our KV heads.
        # KV heads under GQA == num_query_groups (falls back to attention heads).
        model_config = self.controller.inference_wrapped_model.model.config
        num_kv_heads_global = model_config.num_query_groups or model_config.num_attention_heads
        tp_size = get_pg_size(self.pg_collection.tp)
        tp_rank = get_pg_rank(self.pg_collection.tp)

        # Compute this PP rank's global attention- and SSM-layer ranges. A stage without
        # KV-cache layers reports 0 and owns an empty range, though its buffer keeps a
        # placeholder plane.
        pp_size = get_pg_size(self.pg_collection.pp)
        pp_rank = get_pg_rank(self.pg_collection.pp)
        local_num_layers = self.context.num_attention_layers
        local_num_ssm_layers = self.context.num_mamba_layers

        if pp_size > 1 and torch.distributed.is_initialized():
            layer_counts: list = [None] * pp_size
            torch.distributed.all_gather_object(
                layer_counts, (local_num_layers, local_num_ssm_layers), group=self.pg_collection.pp
            )
            layer_start = sum(counts[0] for counts in layer_counts[:pp_rank])
            num_layers_global = sum(counts[0] for counts in layer_counts)
            ssm_layer_start = sum(counts[1] for counts in layer_counts[:pp_rank])
        else:
            layer_start = 0
            num_layers_global = local_num_layers
            ssm_layer_start = 0
        layer_end = layer_start + local_num_layers

        self._kv_transfer_agent = backend_cls(
            agent_name=agent_name,
            memory_buffer=self.context.memory_buffer,
            expected_num_blocks=self.context.kv_block_allocator.pool_size,
            tp_size=tp_size,
            tp_rank=tp_rank,
            num_kv_heads_global=num_kv_heads_global,
            heads_per_partition=self.context.num_attention_heads_per_partition,
            head_dim=self.context.hidden_size_per_attention_head,
            tokens_per_block=self.context.block_size_tokens,
            global_rank=rank,
            pp_size=pp_size,
            pp_rank=pp_rank,
            num_layers_global=num_layers_global,
            layer_start=layer_start,
            layer_end=layer_end,
        )

        # DSA index keys share the KV block IDs. They are one TP-replicated head, so the
        # KV reshard planner reads each decode rank's keys from one prefill replica.
        if self.context.cache_dsa_indexer_keys:
            dsa_view = dsa_index_key_transfer_view(self.context.dsa_memory_buffer)
            self._dsa_transfer_agent = self._kv_transfer_agent.new_registered_buffer(
                agent_name=f"{agent_name}-dsa",
                memory_buffer=dsa_view,
                expected_num_blocks=self.context.kv_block_allocator.pool_size,
                tp_size=tp_size,
                tp_rank=tp_rank,
                num_kv_heads_global=1,
                heads_per_partition=1,
                head_dim=int(dsa_view.shape[-1]),
                tokens_per_block=int(dsa_view.shape[3]),
                global_rank=rank,
                pp_size=pp_size,
                pp_rank=pp_rank,
                num_layers_global=num_layers_global,
                layer_start=layer_start,
                layer_end=layer_end,
            )

        # Both roles transfer directly between live recurrent-state slots. Prefill
        # detaches its source slot until decode acknowledges transfer completion.
        if self.context.is_hybrid_model:
            conv_states = self.context.mamba_conv_states
            recurrent_states = self.context.mamba_ssm_states
            state_slot_count = int(conv_states.shape[1])
            if recurrent_states.shape[1] != state_slot_count:
                raise ValueError("SSM conv and recurrent state buffers have different slot counts")
            if state_slot_count < self.context.max_requests:
                raise ValueError(
                    "SSM state buffers have fewer slots than the configured request capacity"
                )

            conv_shape = conv_states.shape
            ssm_shape = recurrent_states.shape
            nheads_local = int(ssm_shape[-3])
            nheads_global = nheads_local * tp_size
            configured_nheads = model_config.mamba_num_heads
            if configured_nheads is not None and configured_nheads != nheads_global:
                raise ValueError(
                    f"SSM state shape implies {nheads_global} global heads, "
                    f"but model config specifies {configured_nheads}"
                )
            # Mamba2 stores recurrent state as [heads, headdim, d_state]; Gated DeltaProduct
            # stores [heads, d_state, headdim] and packs H value and key conv bands.
            num_householder = int(getattr(self.context, "gdp_num_householder", 0) or 0)
            if num_householder > 0:
                d_state, headdim = int(ssm_shape[-2]), int(ssm_shape[-1])
            else:
                headdim, d_state = int(ssm_shape[-2]), int(ssm_shape[-1])
            ssm_dims = SSMStateDims(
                nheads=nheads_global,
                headdim=headdim,
                d_state=d_state,
                ngroups=int(model_config.mamba_num_groups),
                d_conv=int(conv_shape[-1]),
                num_householder=max(1, num_householder),
            )
            ssm_layout = SSMShardLayout(
                global_rank=rank,
                tp_size=tp_size,
                tp_rank=tp_rank,
                layer_start=ssm_layer_start,
                num_layers=local_num_ssm_layers,
                dims=ssm_dims,
            )
            if int(conv_shape[-2]) != ssm_layout.conv_dim_local:
                raise ValueError(
                    "SSM conv state shape does not match the model TP layout: "
                    f"{conv_shape[-2]} vs {ssm_layout.conv_dim_local}"
                )
            state_specs = {
                "conv": (conv_states, conv_states.shape[-2], conv_states.shape[-1]),
                "recurrent": (
                    recurrent_states,
                    recurrent_states.shape[-3],
                    recurrent_states.shape[-2] * recurrent_states.shape[-1],
                ),
            }
            for state_kind, (memory_buffer, width, state_dim) in state_specs.items():
                self._ssm_transfer_agents[state_kind] = (
                    self._kv_transfer_agent.new_registered_buffer(
                        agent_name=f"{agent_name}-ssm-{state_kind}",
                        memory_buffer=memory_buffer,
                        expected_num_blocks=state_slot_count,
                        heads_per_partition=width,
                        head_dim=state_dim,
                        tokens_per_block=1,
                        ssm_layout=ssm_layout,
                        ssm_state_kind=state_kind,
                    )
                )
            ssm_peer_metas = {
                state_kind: agent.export_meta()
                for state_kind, agent in self._ssm_transfer_agents.items()
            }
        else:
            ssm_peer_metas = {}

        # The state buffers share one NIXL agent, and each descriptor carries a snapshot of
        # that agent's registrations. A peer loads the agent once, from whichever descriptor
        # it reads first, so export the KV and DSA descriptors after the last registration.
        kv_meta = self._kv_transfer_agent.export_meta()
        if self.context.cache_dsa_indexer_keys:
            self._dsa_local_meta = self._dsa_transfer_agent.export_meta()
            self._dsa_local_meta["index_key_dtype"] = getattr(
                self.context, "dsa_indexer_key_dtype", "bf16"
            )
            kv_meta["dsa"] = self._dsa_local_meta

        # Transport descriptors do not change between requests. Collect each
        # stage's TP descriptors once and reuse them for every handoff.
        local_peer_metas = {"kv": kv_meta, "ssm": ssm_peer_metas}
        if torch.distributed.is_initialized() and tp_size > 1:
            gathered_tp_metas: list = [None] * tp_size
            torch.distributed.all_gather_object(
                gathered_tp_metas, local_peer_metas, group=self.pg_collection.tp
            )
            ssm_state_kinds = [set(entry["ssm"]) for entry in gathered_tp_metas]
            if any(kinds != ssm_state_kinds[0] for kinds in ssm_state_kinds[1:]):
                raise RuntimeError("SSM handoff agents are not configured on every TP rank")
            self._kv_peer_metas = [entry["kv"] for entry in gathered_tp_metas]
            tp_ssm_peer_metas = {
                state_kind: [entry["ssm"][state_kind] for entry in gathered_tp_metas]
                for state_kind in ssm_state_kinds[0]
            }
        else:
            self._kv_peer_metas = local_peer_metas["kv"]
            tp_ssm_peer_metas = dict(local_peer_metas["ssm"])

        local_stage_metas = {"kv": self._kv_peer_metas, "ssm": tp_ssm_peer_metas}
        gathered_stage_metas = [local_stage_metas]
        if torch.distributed.is_initialized() and pp_size > 1:
            gathered_stage_metas = [None] * pp_size
            torch.distributed.all_gather_object(
                gathered_stage_metas, local_stage_metas, group=self.pg_collection.pp
            )
        self._pp_kv_peer_metas = [entry["kv"] for entry in gathered_stage_metas]
        self._pp_ssm_peer_metas = [entry["ssm"] for entry in gathered_stage_metas]

    def push_handoff_kv(
        self, request_id: int, decode_metas: list, cached_prefix_blocks: int = 0
    ) -> None:
        """Push a pinned hand-off's KV and live SSM state to the decode
        instance described by `decode_metas` (two-sided transports only).

        The decode committed its destination storage before requesting these
        sends. Sends are reaped asynchronously and pins stay until RELEASE_KV.

        Side: prefill engine; push transport path only.
        """
        block_ids = self._pinned_handoff_blocks.get(request_id)
        if not block_ids:
            if self._ssm_transfer_agents and request_id in self._pinned_handoff_ssm_slots:
                raise RuntimeError(
                    f"Handoff request {request_id} has detached SSM state but no pinned KV blocks"
                )
            logging.warning(
                "SEND_KV for request %d with no pinned hand-off blocks; skipping", request_id
            )
            return

        if not 0 <= cached_prefix_blocks <= len(block_ids):
            raise ValueError(
                f"Invalid cached prefix length {cached_prefix_blocks} for "
                f"{len(block_ids)} handoff blocks"
            )

        ssm_pushes = []
        if self._ssm_transfer_agents:
            slot = self._pinned_handoff_ssm_slots.get(request_id)
            if slot is None:
                raise RuntimeError(f"No detached SSM state for handoff request {request_id}")
            for state_kind in _SSM_STATE_KINDS:
                try:
                    peer_metas = [entry["ssm"][state_kind] for entry in decode_metas]
                except (KeyError, TypeError) as error:
                    raise RuntimeError(
                        f"Decode metadata is missing {state_kind} SSM transfer state"
                    ) from error
                ssm_pushes.append((self._ssm_transfer_agents[state_kind], peer_metas, [slot]))

        kv_peer = {"tp_metas": list(decode_metas)}
        plans = [
            self._kv_transfer_agent.prepare_push_blocks(kv_peer, block_ids[cached_prefix_blocks:])
        ]
        if self._dsa_transfer_agent is not None:
            # Same blocks and order as the decode's receives.
            plans.append(
                self._dsa_transfer_agent.prepare_push_blocks(
                    dsa_transfer_meta(kv_peer, self._dsa_local_meta),
                    block_ids[cached_prefix_blocks:],
                )
            )
        # The source live slot remains detached until RELEASE_KV, so request
        # cleanup cannot reuse it while these sends are active.
        for agent, peer_metas, slots in ssm_pushes:
            plans.append(agent.prepare_push_blocks({"tp_metas": peer_metas}, slots))
        handles = [self._kv_transfer_agent.start_prepared(plans)]
        self._pending_kv_pushes.append((request_id, handles))
        logging.info(
            "DISAGG_PREFILL_PUSH request_id=%d blocks=%d ssm=%d",
            request_id,
            len(block_ids) - cached_prefix_blocks,
            len(ssm_pushes),
        )

    def _poll_pending_kv_pushes(self) -> int:
        """Reap completed push sends; unfinished ones stay pending.

        Side: prefill engine; push transport path only.
        """
        if not self._pending_kv_pushes:
            return 0
        remaining = []
        releasable = []
        reaped = 0
        for request_id, handles in self._pending_kv_pushes:
            try:
                complete = all(handle.poll() for handle in handles)
            except Exception:
                if not all(handle.storage_safe for handle in handles):
                    remaining.append((request_id, handles))
                    logging.exception(
                        "Handoff push failed while source storage is still in use: request_id=%d",
                        request_id,
                    )
                    continue
                logging.exception("Handoff push failed: request_id=%d", request_id)
                complete = True
            if not complete:
                remaining.append((request_id, handles))
                continue
            reaped += 1
            if request_id in self._deferred_handoff_releases:
                releasable.append(request_id)
        self._pending_kv_pushes = remaining
        for request_id in releasable:
            self._deferred_handoff_releases.discard(request_id)
            self.release_handoff_blocks(request_id)
        return reaped

    def _prepare_handoff_metadata_batch(
        self,
        requests_and_state: list[tuple["DynamicInferenceRequest", list[int], int | None]],
        decode_tokens_by_request: Dict[int, list[int]],
        decode_log_probs_by_request: Dict[int, list[float]],
    ) -> dict[int, _PreparedHandoffMetadata]:
        """Assemble metadata for all handoffs completed by one engine step.

        Side: prefill engine; pull and push transport paths.
        """

        handoffs = []
        for request, block_ids, ssm_slot in requests_and_state:
            if not request.sampling_params.do_kv_handoff:
                continue
            prompt_block_count = (
                len(request.prompt_tokens) + self.context.block_size_tokens - 1
            ) // self.context.block_size_tokens
            handoffs.append((request, list(block_ids[:prompt_block_count]), ssm_slot))
        if not handoffs:
            return {}

        try:
            if self._kv_peer_metas is None:
                raise RuntimeError("KV handoff requested before transfer setup")

            pp_size = get_pg_size(self.pg_collection.pp)
            static_pp_metas = self._pp_kv_peer_metas or [self._kv_peer_metas]
            static_pp_ssm_metas = self._pp_ssm_peer_metas or [{}]
            if len(static_pp_metas) != pp_size:
                raise RuntimeError(
                    f"Expected static metadata for {pp_size} pipeline stages, "
                    f"got {len(static_pp_metas)}"
                )
            if len(static_pp_ssm_metas) != pp_size:
                raise RuntimeError(
                    f"Expected static SSM metadata for {pp_size} pipeline stages, "
                    f"got {len(static_pp_ssm_metas)}"
                )

            prepared = {}
            for request, candidate_blocks, ssm_slot in handoffs:
                resume_tokens = list(decode_tokens_by_request.get(request.request_id, []))
                resume_log_probs = (
                    list(decode_log_probs_by_request.get(request.request_id, []))
                    if request.sampling_params.return_log_probs
                    else []
                )
                expected_resume_tokens = self.context.num_speculative_tokens + 1
                if len(resume_tokens) != expected_resume_tokens:
                    raise RuntimeError(
                        "Cannot create a decode-only handoff without one sampled token plus "
                        f"the configured MTP proposals: expected {expected_resume_tokens}, "
                        f"got {len(resume_tokens)}"
                    )
                if request.sampling_params.return_log_probs and len(resume_log_probs) != 1:
                    raise RuntimeError(
                        "Cannot create a decode-only handoff without the first sampled "
                        f"token log probability: expected 1, got {len(resume_log_probs)}"
                    )
                if not candidate_blocks:
                    raise RuntimeError(
                        "Cannot create a decode-only handoff without the prompt KV state"
                    )
                if self._ssm_transfer_agents and ssm_slot is None:
                    raise RuntimeError(
                        "Cannot create a hybrid decode-only handoff without the exact final "
                        "SSM state"
                    )
                block_ids = candidate_blocks
                if pp_size > 1:
                    # Model-parallel ranks receive the same request stream and
                    # use synchronized KV and recurrent-state cache capacities.
                    # Their deterministic allocators therefore assign the same
                    # physical IDs, while transport descriptors remain stage- and
                    # rank-specific metadata collected once during setup.
                    kv_meta: Any = {
                        "pp_metas": [
                            {"tp_metas": stage_meta, "block_ids": block_ids}
                            for stage_meta in static_pp_metas
                        ]
                    }
                else:
                    kv_meta = self._kv_peer_metas

                ssm_meta = None
                if self._ssm_transfer_agents:
                    stage_state_metas = [
                        self._ssm_stage_transfer_meta(static_meta, ssm_slot)
                        for static_meta in static_pp_ssm_metas
                    ]
                    ssm_meta = {}
                    for state_kind in _SSM_STATE_KINDS:
                        if pp_size > 1:
                            ssm_meta[state_kind] = {
                                "pp_metas": [
                                    {"tp_metas": stage_meta[state_kind]}
                                    for stage_meta in stage_state_metas
                                ]
                            }
                        else:
                            ssm_meta[state_kind] = stage_state_metas[0][state_kind]

                prepared[request.request_id] = _PreparedHandoffMetadata(
                    local_blocks=block_ids,
                    local_ssm_slot=ssm_slot,
                    kv_meta=kv_meta,
                    ssm_meta=ssm_meta,
                    resume_tokens=resume_tokens,
                    resume_log_probs=resume_log_probs,
                    mtp_draft_q=self._export_handoff_mtp_draft_q(request, resume_tokens),
                )
            return prepared
        except Exception:
            # The controller temporarily transfers ownership for every finished
            # request on a prefill engine, including regular requests. Return all
            # of it if metadata preparation aborts before the per-request loop.
            for _, block_ids, ssm_slot in requests_and_state:
                self._release_pinned_handoff_blocks(block_ids)
                self._release_pinned_handoff_ssm_slot(ssm_slot)
            raise

    def _export_handoff_mtp_draft_q(
        self, request: "DynamicInferenceRequest", resume_tokens: list[int]
    ) -> dict | None:
        """Encode the draft distributions q behind a handoff's MTP proposals.

        Under rejection verification the decode engine needs the q each proposal in
        `resume_tokens[1:]` was sampled from to verify them by chain speculative sampling on the
        imported request's first decode step. Greedy requests and greedy-drafting engines
        (one-hot q, verified by exact match) send nothing.

        Side: prefill engine, in the step whose draft loop produced the proposals.
        """
        controller = getattr(self, "controller", None)
        shape_fn = getattr(controller, "mtp_draft_q_shape", None)
        shape = shape_fn() if shape_fn is not None else None
        if shape is None or request.sampling_params.top_k == 1:
            return None
        exported = controller.export_mtp_draft_q(request.request_id)
        if exported is None:
            return None
        q, drafts = exported
        num_depths = shape[0]
        if drafts != resume_tokens[1 : 1 + num_depths]:
            logging.warning(
                "Not sending MTP draft q for handoff request %d: stored drafts %s do not match "
                "its resume proposals %s; decode verifies them by exact match",
                request.request_id,
                drafts,
                resume_tokens[1 : 1 + num_depths],
            )
            return None
        return encode_mtp_draft_q(q, drafts)

    @staticmethod
    def _ssm_stage_transfer_meta(static_metas: dict, selected_slot: int) -> dict:
        """Attach the final recurrent-state slot to one stage's descriptors."""

        state_metas = {}
        selected_slots = [selected_slot]
        for state_kind in _SSM_STATE_KINDS:
            state_static_metas = static_metas.get(state_kind)
            if state_static_metas is None:
                raise RuntimeError(f"Missing static {state_kind} SSM handoff metadata")
            if isinstance(state_static_metas, list):
                state_metas[state_kind] = [
                    {**meta, "block_ids": selected_slots} for meta in state_static_metas
                ]
            else:
                state_metas[state_kind] = {**state_static_metas, "block_ids": selected_slots}
        return state_metas

    def _capture_handoff_meta(
        self, request: "DynamicInferenceRequest", prepared: _PreparedHandoffMetadata | None
    ) -> None:
        """Attach prepared transfer metadata and retain the request's blocks.

        Side: prefill engine; pull and push transport paths.
        """

        if prepared is None:
            raise RuntimeError(
                f"No handoff metadata was prepared for completed request {request.request_id}"
            )

        rid = request.request_id
        block_ids = prepared.local_blocks
        kv_meta = prepared.kv_meta
        ssm_meta = prepared.ssm_meta

        self._pinned_handoff_blocks[rid] = list(block_ids)
        if prepared.local_ssm_slot is not None:
            self._pinned_handoff_ssm_slots[rid] = prepared.local_ssm_slot

        if isinstance(kv_meta, list):
            kv_meta = {"tp_metas": kv_meta}
        else:
            # TP=1 caches one static metadata dictionary for the engine. Keep
            # request-specific SSM metadata out of that shared object.
            kv_meta = dict(kv_meta)
        kv_meta["resume_tokens"] = prepared.resume_tokens
        kv_meta.update(self._mtp_handoff_modes())
        if prepared.mtp_draft_q is not None:
            kv_meta[MTP_DRAFT_Q_KEY] = prepared.mtp_draft_q
        if request.block_hash_salt is not None:
            kv_meta["block_hash_salt"] = _pack_block_hash_salt(request.block_hash_salt)
        if prepared.resume_log_probs:
            kv_meta["resume_log_probs"] = prepared.resume_log_probs
        if ssm_meta is not None:
            kv_meta["ssm"] = ssm_meta
        if self._disagg_config is not None and self.context.config.kv_transport_backend == "nixl":
            # Native engines register static NIXL agent blobs once. Keep each
            # request payload limited to addresses, layouts, and block mappings.
            kv_meta = strip_registered_nixl_agent_metadata(kv_meta)

        request.disaggregated_params = {
            "request_id": rid,
            "block_ids": block_ids,
            "kv_meta": kv_meta,
        }
        logging.info(
            "DISAGG_PREFILL_HANDOFF request_id=%d pinned_blocks=%d ssm_blocks=%d",
            rid,
            len(block_ids),
            int(ssm_meta is not None),
        )

    def release_handoff_blocks(self, request_id: int) -> None:
        """Release blocks pinned by a previous do_kv_handoff completion.

        Side: prefill engine; pull and push transport paths.
        """
        if any(pending_id == request_id for pending_id, _ in self._pending_kv_pushes):
            self._deferred_handoff_releases.add(request_id)
            return

        block_ids = self._pinned_handoff_blocks.pop(request_id, None)
        ssm_slot = self._pinned_handoff_ssm_slots.pop(request_id, None)
        if not block_ids and ssm_slot is None:
            return
        released = self._release_pinned_handoff_blocks(block_ids or [])
        self._release_pinned_handoff_ssm_slot(ssm_slot)
        logging.info(
            "DISAGG_PREFILL_RELEASE request_id=%d released_blocks=%d ssm=%d",
            request_id,
            released,
            int(ssm_slot is not None),
        )

    def _release_pinned_handoff_blocks(self, block_ids: list) -> int:
        """Release this request's ownership of its pinned handoff blocks.

        Side: prefill engine; pull and push transport paths.
        """
        if not block_ids:
            return 0
        allocator = self.context.kv_block_allocator
        allocator.release_memory_blocks(torch.tensor(block_ids, dtype=torch.int32, device="cpu"))
        return len(block_ids)

    def _release_pinned_handoff_ssm_slot(self, ssm_slot: int | None) -> None:
        """Release a prefill live-state slot after its handoff ownership ends."""

        if ssm_slot is not None:
            self.context.mamba_metadata.free_slot(ssm_slot)

    def add_request_with_kv_handoff(
        self,
        request_id: int,
        prompt: list,
        sampling_params: "SamplingParams",
        kv_meta: dict,
        src_block_ids: list,
        *,
        offload_params: dict | None = None,
    ) -> "asyncio.Future[DynamicInferenceRequest]":
        """Start or capacity-queue a KV import and return its completion future.

        Side: decode engine; pull and push transport paths. A pull backend starts
        the read here, while a push backend posts the matching receive.
        """
        allocator = self.context.kv_block_allocator
        if not allocator.enable_prefix_caching:
            raise RuntimeError(
                "add_request_with_kv_handoff requires "
                "--inference-dynamic-batching-prefix-caching on the decode engine; "
                "the prefill-skip path uses the prefix-cache match logic."
            )

        ssm_meta = kv_meta.get("ssm") if isinstance(kv_meta, dict) else None
        local_has_ssm = bool(self._ssm_transfer_agents)
        if self.context.is_hybrid_model and not local_has_ssm:
            raise RuntimeError("Hybrid decode received a handoff before SSM transfer setup")
        if local_has_ssm and ssm_meta is None:
            raise RuntimeError(
                "Decode has SSM state transfer agents but the handoff contains no "
                "SSM metadata; prefill and decode must use the same hybrid model"
            )
        if local_has_ssm:
            if not isinstance(ssm_meta, dict):
                raise RuntimeError("SSM handoff metadata must be a mapping")
            missing_state_kinds = [kind for kind in _SSM_STATE_KINDS if kind not in ssm_meta]
            if missing_state_kinds:
                raise RuntimeError(
                    f"SSM handoff metadata is missing state kinds {missing_state_kinds}"
                )
        if not self.context.is_hybrid_model and ssm_meta is not None:
            raise RuntimeError("Transformer decode received SSM metadata from a hybrid prefill")
        if self._kv_transfer_agent is None:
            raise RuntimeError("KV handoff received without a transfer backend")
        # DSA index keys move in the same transfer as the KV blocks. Reject a mismatch here,
        # before KV_TRANSFER_READY: the prefill would fail its push after this decode posted
        # its receives, leaving the decode engine blocked in the NCCL rendezvous.
        peer_has_dsa = ["dsa" in peer for peer, _ in transfer_peer_records(kv_meta, src_block_ids)]
        if self._dsa_transfer_agent is None:
            if any(peer_has_dsa):
                raise RuntimeError(
                    "Non-DSA decode received DSA index-key metadata from a DSA prefill"
                )
        else:
            if not all(peer_has_dsa):
                raise RuntimeError(
                    "DSA decode received a handoff without DSA index-key metadata; "
                    "prefill and decode must use the same DSA model"
                )
            dsa_transfer_meta(kv_meta, self._dsa_local_meta)  # Index-key cache geometry.

        block_hash_salt = _unpack_block_hash_salt(kv_meta.get("block_hash_salt"))
        if block_hash_salt is not None:
            kv_meta = dict(kv_meta)
            kv_meta["block_hash_salt"] = block_hash_salt

        resume_tokens = (
            [int(token) for token in kv_meta.get("resume_tokens", [])]
            if isinstance(kv_meta, dict)
            else []
        )
        expected_resume_tokens = self.context.num_speculative_tokens + 1
        if len(resume_tokens) != expected_resume_tokens:
            raise RuntimeError(
                "Decode-only handoff requires one sampled token plus the configured "
                f"MTP proposals: expected {expected_resume_tokens}, got {len(resume_tokens)}"
            )
        if sampling_params.top_n_logprobs > 0:
            raise NotImplementedError(
                "Decode-only handoff does not yet transfer top-token log probabilities"
            )
        if sampling_params.return_log_probs and not sampling_params.skip_prompt_log_probs:
            raise NotImplementedError(
                "Decode-only handoff does not transfer prompt log probabilities"
            )
        resume_log_probs = [float(value) for value in kv_meta.get("resume_log_probs", [])]
        expected_log_probs = 1 if sampling_params.return_log_probs else 0
        if len(resume_log_probs) != expected_log_probs:
            raise ValueError(
                "Decode-only handoff has an invalid first-token log probability count: "
                f"expected {expected_log_probs}, got {len(resume_log_probs)}"
            )

        mtp_draft_q = self._import_handoff_mtp_draft_q(request_id, kv_meta, resume_tokens)

        prompt_tensor = torch.tensor(prompt, dtype=torch.int64)
        hashes = compute_block_hashes_batched(
            prompt_tensor, self.context.block_size_tokens, cache_salt=block_hash_salt
        )
        num_blocks = transfer_block_count(kv_meta, src_block_ids)
        expected_blocks = (
            len(prompt) + self.context.block_size_tokens - 1
        ) // self.context.block_size_tokens
        # Hashes cover complete blocks; the transfer also includes a partial tail.
        if not len(hashes) <= expected_blocks <= len(hashes) + 1:
            raise RuntimeError("Prompt hash and transfer block counts are inconsistent")
        if num_blocks != expected_blocks:
            raise RuntimeError(
                "Decode-only handoff requires every prompt KV block, including the partial tail: "
                f"expected {expected_blocks}, got {num_blocks}"
            )
        future = self._loop.create_future()
        request_metadata = kv_meta.get("request_metadata")
        handoff = DeferredKvHandoff(
            request_id=request_id,
            prompt=prompt,
            sampling_params=sampling_params,
            kv_meta=kv_meta,
            resume_tokens=resume_tokens,
            resume_log_probs=resume_log_probs,
            src_block_ids=list(src_block_ids),
            hashes=hashes,
            num_blocks=num_blocks,
            future=future,
            offload_params=offload_params,
            request_metadata=(
                HandoffRequestMetadata(**request_metadata) if request_metadata is not None else None
            ),
            mtp_draft_q=mtp_draft_q,
        )
        # Preserve receive order under backpressure. This is required by NCCL's
        # two-sided transport and also prevents a stream of small handoffs from
        # starving an older, larger one.
        if self._deferred_kv_handoffs:
            self._deferred_kv_handoffs.append(handoff)
            logging.debug(
                "DISAGG_DECODE_CAPACITY_QUEUE request_id=%d queued=%d",
                request_id,
                len(self._deferred_kv_handoffs),
            )
            return future

        started = self._try_start_kv_handoff_import(handoff)
        if not started:
            self._deferred_kv_handoffs.append(handoff)
            logging.debug(
                "DISAGG_DECODE_CAPACITY_QUEUE request_id=%d queued=%d",
                request_id,
                len(self._deferred_kv_handoffs),
            )
        return future

    def _mtp_handoff_modes(self) -> dict:
        """The prefill engine's MTP verification mode and draft sampling method, for kv_meta.

        Side: prefill engine. Empty without speculative decoding.
        """
        if self.context.num_speculative_tokens == 0:
            return {}
        return {
            MTP_VERIFICATION_KEY: getattr(self.controller, "mtp_verification", "exact_match"),
            MTP_DRAFT_SAMPLE_METHOD_KEY: getattr(
                self.controller, "mtp_draft_sample_method", "greedy"
            ),
        }

    def _import_handoff_mtp_draft_q(
        self, request_id: int, kv_meta: dict, resume_tokens: list[int]
    ) -> torch.Tensor | None:
        """Validate and decode the draft distributions sent with a handoff, if usable here.

        Returns None (the imported request's first verification uses exact match) when this
        engine does not verify by rejection sampling with a stored q (exact-match mode, or
        greedy drafts), the request is greedy, or the prefill engine sent no q. Exact match is
        precisely the rejection rule for greedy (one-hot) drafts, so a greedy-drafting prefill
        loses nothing; a probabilistic prefill in exact-match mode is logged once, since its
        first drafts then verify at exact-match acceptance. A q that does not match the local
        MTP depth / vocabulary or the handoff's drafts is rejected as an incompatible handoff.

        Side: decode engine.
        """
        if self.context.num_speculative_tokens == 0 or not isinstance(kv_meta, dict):
            return None
        shape_fn = getattr(self.controller, "mtp_draft_q_shape", None)
        shape = shape_fn() if shape_fn is not None else None
        if shape is None:
            return None
        local_mode = getattr(self.controller, "mtp_verification", "exact_match")
        source_mode = kv_meta.get(MTP_VERIFICATION_KEY)
        source_method = kv_meta.get(MTP_DRAFT_SAMPLE_METHOD_KEY)
        if source_mode is not None and source_mode != local_mode:
            if source_method != "greedy" and not getattr(
                self, "_warned_mtp_verification_mismatch", False
            ):
                logging.warning(
                    "Disaggregated prefill verifies MTP drafts by %r but this decode engine by "
                    "%r; imported requests' first drafts use exact-match verification",
                    source_mode,
                    local_mode,
                )
                self._warned_mtp_verification_mismatch = True
            return None
        payload = kv_meta.get(MTP_DRAFT_Q_KEY)
        if payload is None:
            return None
        num_depths, vocab = shape
        try:
            return decode_mtp_draft_q(
                payload,
                num_depths=num_depths,
                vocab=vocab,
                drafts=resume_tokens[1 : 1 + num_depths],
            )
        except ValueError as error:
            raise RuntimeError(
                f"Invalid MTP draft distributions in handoff request {request_id}: {error}"
            ) from error

    def _try_start_kv_handoff_import(self, handoff: DeferredKvHandoff) -> bool:
        """Reserve cache state and start one import, or return without mutation.

        Side: decode engine; pull and push transport paths.
        """

        # Recovery publishes prefix hashes before its forward completes. Do not
        # reuse those blocks or reserve a later chunk's hashes until it finishes.
        if self.context.num_prefill_requests or self.context.chunked_prefill_request_id != -1:
            return False
        allocator = self.context.kv_block_allocator
        cached_blocks, shared_block_count = self._find_cached_handoff_prefix(
            handoff.hashes, handoff.num_blocks, handoff.prompt
        )

        hashes_to_import = handoff.hashes[
            len(cached_blocks) : publishable_block_count(handoff.num_blocks, shared_block_count)
        ]
        num_blocks_to_import = handoff.num_blocks - len(cached_blocks)
        resume_tokens = handoff.resume_tokens
        resume_log_probs = handoff.resume_log_probs
        ssm_meta = handoff.kv_meta.get("ssm") if isinstance(handoff.kv_meta, dict) else None
        continuation_block_count = (
            additional_decode_blocks(
                len(handoff.prompt),
                len(resume_tokens),
                self.context.block_size_tokens,
                mtp_kv_cache=getattr(self.context, "enable_mtp_kv_cache", False),
            )
            if resume_tokens
            else 0
        )
        if not self._handoff_capacity_available(
            num_blocks_to_import + continuation_block_count, cached_blocks
        ):
            return False
        if ssm_meta and self.context.mamba_metadata.mamba_state_free_slot_count < 1:
            return False
        if not self._reserve_handoff_hashes(handoff.request_id, hashes_to_import):
            return False

        retained_cached_blocks = False
        try:
            allocator.retain_memory_blocks(cached_blocks)
            retained_cached_blocks = True
            allocated_blocks_tensor = allocator.allocate_memory_blocks(
                num_blocks_to_import + continuation_block_count
            )
            if allocated_blocks_tensor is None:
                raise RuntimeError("KV allocator capacity changed during handoff admission")
        except Exception:
            if retained_cached_blocks and cached_blocks:
                allocator.release_memory_blocks(
                    torch.tensor(cached_blocks, dtype=torch.int32, device="cpu")
                )
            self._release_handoff_hash_reservations(handoff.request_id, hashes_to_import)
            raise
        allocated_blocks = [int(block) for block in allocated_blocks_tensor.tolist()]
        imported_blocks = allocated_blocks[:num_blocks_to_import]
        continuation_blocks = allocated_blocks[num_blocks_to_import:]
        # The transfer writes the imported blocks; only the decode continuation needs zeroing.
        self.context._queue_kv_page_zeroing(continuation_blocks)
        local_blocks = cached_blocks + imported_blocks
        owned_blocks_tensor = torch.tensor(
            local_blocks + continuation_blocks, dtype=torch.int32, device="cpu"
        )

        handle = None
        dsa_handle = None
        start_error = None
        ssm_import = None
        if ssm_meta:
            try:
                ssm_import = self._reserve_ssm_handoff_import()
            except Exception:
                allocator.release_memory_blocks(owned_blocks_tensor)
                self._release_handoff_hash_reservations(handoff.request_id, hashes_to_import)
                raise

        if imported_blocks or ssm_import is not None:
            try:
                transfer_meta, transfer_src_blocks = drop_transfer_prefix_blocks(
                    handoff.kv_meta, handoff.src_block_ids, len(cached_blocks)
                )
                dsa_meta = None
                if imported_blocks and self._dsa_transfer_agent is not None:
                    dsa_meta = dsa_transfer_meta(transfer_meta, self._dsa_local_meta)
                if self._kv_transfer_agent.is_push:
                    plans = []
                    if imported_blocks:
                        plans.append(
                            self._kv_transfer_agent.prepare_pull_blocks(
                                transfer_meta, transfer_src_blocks, imported_blocks
                            )
                        )
                    if dsa_meta is not None:
                        plans.append(
                            self._dsa_transfer_agent.prepare_pull_blocks(
                                dsa_meta, transfer_src_blocks, imported_blocks
                            )
                        )
                    if ssm_import is not None:
                        for state_kind in _SSM_STATE_KINDS:
                            plans.append(
                                self._ssm_transfer_agents[state_kind].prepare_pull_blocks(
                                    ssm_meta[state_kind], [], [ssm_import.live_slot]
                                )
                            )
                    # NCCL may rendezvous while posting a first-use P2P batch. Let
                    # prefill post the matching sends after all receive resources
                    # have been reserved and validated, but before entering that call.
                    self._notify_kv_transfer_ready(handoff.request_id, len(cached_blocks))
                    handle = self._kv_transfer_agent.start_prepared(plans)
                else:
                    if imported_blocks:
                        handle = self._kv_transfer_agent.begin_pull_blocks(
                            transfer_meta, transfer_src_blocks, imported_blocks
                        )
                    if dsa_meta is not None:
                        dsa_handle = self._dsa_transfer_agent.begin_pull_blocks(
                            dsa_meta, transfer_src_blocks, imported_blocks
                        )
                    if ssm_import is not None:
                        self._start_ssm_handoff_import(handoff.request_id, ssm_meta, ssm_import)
            except Exception as exc:
                start_error = exc

        pending = PendingKvImport(
            request_id=handoff.request_id,
            prompt=handoff.prompt,
            offload_params=handoff.offload_params,
            sampling_params=handoff.sampling_params,
            local_blocks=local_blocks,
            hashes=handoff.hashes,
            block_hash_salt=handoff.kv_meta.get("block_hash_salt"),
            request_metadata=handoff.request_metadata,
            cached_prefix_block_count=len(cached_blocks),
            shared_block_count=shared_block_count,
            handle=handle,
            dsa_handle=dsa_handle,
            future=handoff.future,
            ssm=ssm_import,
            resume_tokens=resume_tokens,
            resume_log_probs=resume_log_probs,
            continuation_blocks=continuation_blocks,
            mtp_draft_q=handoff.mtp_draft_q,
            local_error=start_error,
            destinations_safe=(
                start_error is None
                or not isinstance(start_error, TransferStartError)
                or start_error.storage_safe
            ),
        )
        self._pending_kv_imports.append(pending)
        logging.debug(
            "DISAGG_DECODE_PULL_SUBMIT request_id=%d prompt_tokens=%d "
            "cached_blocks=%d imported_blocks=%d pending_imports=%d",
            handoff.request_id,
            len(handoff.prompt),
            len(cached_blocks),
            len(imported_blocks),
            len(self._pending_kv_imports),
        )
        self._loop.call_soon_threadsafe(self._loop.create_task, self._notify_cond_for_new_request())
        return True

    def _reserve_handoff_hashes(self, request_id: int, hashes: list[int]) -> bool:
        """Reserve unregistered hashes until one decode import publishes them."""

        for block_hash in hashes:
            owner = self._pending_handoff_hash_owners.get(block_hash)
            if owner is not None and owner != request_id:
                return False
        for block_hash in hashes:
            self._pending_handoff_hash_owners[block_hash] = request_id
        return True

    def _release_handoff_hash_reservations(self, request_id: int, hashes: list[int]) -> None:
        """Release every pending hash owned by one decode import."""

        for block_hash in hashes:
            if self._pending_handoff_hash_owners.get(block_hash) == request_id:
                self._pending_handoff_hash_owners.pop(block_hash)

    def _find_cached_handoff_prefix(
        self, hashes: list[int], num_blocks: int, prompt: list[int]
    ) -> tuple[list[int], int | None]:
        """Find the contiguous handoff prefix already cached on decode.

        With the MTP KV cache, a block's final draft slot pairs its last token with the token
        after the block, which the block hash does not cover. As in the local prefix match
        (`_mtp_trim_prefix_match`), a cached block is reused only while that token matches this
        prompt's; the imported copy of a declined block, and every block after it, stay private.

        Side: decode engine; pull and push transport paths.

        Returns:
            (tuple): the cached block ids to reuse, and how many leading prompt blocks this
            import may publish in the prefix cache (None: no limit, nothing was declined).
        """

        mtp_next_token = None
        if getattr(self.context, "enable_mtp_kv_cache", False):
            mtp_next_token = self.context.kv_block_allocator.pc_state.block_mtp_next_token
        block_size = self.context.block_size_tokens
        cached_blocks = []
        for index, block_hash in enumerate(hashes[:num_blocks]):
            block_id = self.context.prefix_cache_registry.kv_hash_to_block_id.get(block_hash)
            if block_id is None:
                break
            if mtp_next_token is not None:
                next_index = (index + 1) * block_size
                our_next = int(prompt[next_index]) if next_index < len(prompt) else -1
                producer_next = int(mtp_next_token[block_id])
                if producer_next < 0 or producer_next != our_next:
                    # Another request owns this hash with a different draft slot.
                    return cached_blocks, len(cached_blocks)
            cached_blocks.append(int(block_id))
        return cached_blocks, None

    def _handoff_capacity_available(self, num_blocks: int, cached_blocks: list[int]) -> bool:
        """Check capacity in the rank-local mirror of model-parallel allocator state.

        Side: decode engine; pull and push transport paths.
        """

        allocator = self.context.kv_block_allocator
        potential_matched_count = 0
        if cached_blocks:
            block_tensor = torch.tensor(cached_blocks, dtype=torch.int32, device="cpu")
            potential_matched_count = int(
                (allocator.pc_state.block_ref_counts[block_tensor] == 0).sum()
            )
        # Model-parallel ranks process the same request and allocator operations
        # in lockstep, so capacity must remain mirrored without a per-request collective.
        return allocator.is_memory_available(
            num_blocks, potential_matched_count=potential_matched_count
        )

    def _drain_deferred_kv_handoffs(self) -> int:
        """Start queued handoffs in FIFO order while the queue head fits.

        Side: decode engine; pull and push transport paths.
        """

        started_count = 0
        while self._deferred_kv_handoffs:
            handoff = self._deferred_kv_handoffs[0]
            started = self._try_start_kv_handoff_import(handoff)
            if not started:
                break
            self._deferred_kv_handoffs.popleft()
            started_count += 1
            logging.debug(
                "DISAGG_DECODE_CAPACITY_ADMIT request_id=%d queued=%d",
                handoff.request_id,
                len(self._deferred_kv_handoffs),
            )
        return started_count

    def abort_kv_handoff(self, request_id: int) -> bool:
        """Cancel a deferred or transferring decode handoff."""

        remaining = deque()
        deferred = None
        while self._deferred_kv_handoffs:
            handoff = self._deferred_kv_handoffs.popleft()
            if handoff.request_id == request_id:
                deferred = handoff
            else:
                remaining.append(handoff)
        self._deferred_kv_handoffs = remaining
        if deferred is not None:
            if not deferred.future.done():
                deferred.future.cancel()
            self._notify_request_aborted(request_id, source_safe=True)
            return True

        for pending in self._pending_kv_imports:
            if pending.request_id == request_id:
                pending.cancel_requested = True
                return True
        return False

    @staticmethod
    def _pending_transfer_handles(pending: PendingKvImport) -> list:
        """Return this decode import's active KV and SSM transfer handles.

        Side: decode engine; pull and push transport paths.
        """

        handles = [pending.handle, pending.dsa_handle]
        if pending.ssm is not None:
            handles.extend(pending.ssm.handles)
        if isinstance(pending.local_error, TransferStartError):
            handles.extend(pending.local_error.cleanup_handles)
        return [handle for handle in handles if handle is not None]

    @staticmethod
    def _pending_destinations_safe(pending: PendingKvImport) -> bool:
        """Return whether a failed transfer has stopped accessing its destinations."""

        if pending.destinations_safe:
            return True
        error = pending.local_error
        return isinstance(error, TransferStartError) and error.storage_safe

    def _wait_for_pending_storage(self, pending: PendingKvImport) -> bool:
        """Wait for trackable operations and return whether storage can be reused."""

        error = pending.local_error
        if not pending.destinations_safe and (
            not isinstance(error, TransferStartError) or not error.cleanup_handles
        ):
            return False
        return self._wait_for_transfer_handles(
            *self._pending_transfer_handles(pending)
        ) and self._pending_destinations_safe(pending)

    def _validate_decode_ready_handoff(self, pending: PendingKvImport) -> None:
        """Validate that transferred state can start decode without prompt execution."""

        expected_tokens = self.context.num_speculative_tokens + 1
        if len(pending.resume_tokens) != expected_tokens:
            raise RuntimeError(
                "Decode-only handoff is missing its sampled token or MTP proposals: "
                f"expected {expected_tokens}, got {len(pending.resume_tokens)}"
            )
        if self.context.is_hybrid_model and pending.ssm is None:
            raise RuntimeError("Hybrid decode-only handoff is missing transferred SSM state")
        expected_log_probs = 1 if pending.sampling_params.return_log_probs else 0
        if len(pending.resume_log_probs) != expected_log_probs:
            raise RuntimeError(
                "Decode-only handoff has an invalid first-token log probability count: "
                f"expected {expected_log_probs}, got {len(pending.resume_log_probs)}"
            )

    def _finalize_kv_handoff_import(self, pending: PendingKvImport) -> None:
        """Register transferred blocks and admit the decode request.

        Side: decode engine; pull and push transport paths.
        """

        allocator = self.context.kv_block_allocator
        local_blocks = pending.local_blocks
        cached_prefix_block_count = pending.cached_prefix_block_count
        hashed_block_count = min(len(local_blocks), len(pending.hashes))
        registration_end = publishable_block_count(hashed_block_count, pending.shared_block_count)
        num_hashes_to_register = registration_end - cached_prefix_block_count

        if num_hashes_to_register > 0:
            # The imported suffix extends any retained local prefix. Preserve
            # that predecessor link in the allocator's parent-aware LRU forest.
            parent_hashes = [
                pending.hashes[block_idx - 1] if block_idx > 0 else 0
                for block_idx in range(cached_prefix_block_count, registration_end)
            ]
            registered = allocator.register_kv_block_hashes(
                local_blocks[cached_prefix_block_count:registration_end],
                pending.hashes[cached_prefix_block_count:registration_end],
                parent_hashes=parent_hashes,
            )
            if getattr(self.context, "enable_mtp_kv_cache", False):
                # The token each imported block's final draft slot is paired with, as the local
                # prefill records it: the prompt's next token, or -1 at the end of the prompt.
                block_size = self.context.block_size_tokens
                newly_registered = set(registered)
                for block_idx in range(cached_prefix_block_count, registration_end):
                    block_id = local_blocks[block_idx]
                    if block_id not in newly_registered:
                        continue
                    next_index = (block_idx + 1) * block_size
                    allocator.pc_state.block_mtp_next_token[block_id] = (
                        int(pending.prompt[next_index]) if next_index < len(pending.prompt) else -1
                    )
        self._release_handoff_hash_reservations(
            pending.request_id, pending.hashes[cached_prefix_block_count:registration_end]
        )

        logging.debug(
            "DISAGG_DECODE_IMPORT request_id=%d prompt_tokens=%d "
            "cached_blocks=%d imported_blocks=%d hashes_registered=%d pending_imports=%d",
            pending.request_id,
            len(pending.prompt),
            cached_prefix_block_count,
            len(local_blocks) - cached_prefix_block_count,
            num_hashes_to_register,
            len(self._pending_kv_imports),
        )

        request_future = self.add_request(
            pending.request_id,
            pending.prompt,
            pending.sampling_params,
            offload_params=pending.offload_params,
            precomputed_block_hashes=(
                pending.hashes[:hashed_block_count] if hashed_block_count > 0 else None
            ),
        )

        request = self.get_request(pending.request_id)
        if registration_end < hashed_block_count:
            # Keep the unpublished suffix private for any later registration (e.g. recompute).
            request.mtp_private_suffix_start = registration_end
        # The precomputed hashes already use this salt. Retain it for extending
        # the chain after eviction, without hashing the same prompt twice.
        request.block_hash_salt = pending.block_hash_salt
        if request.status == Status.FAILED:
            # add_request() reports validation failures through its own future.
            self._release_pending_kv_import(pending)
        else:
            queued_request_id = self.waiting_request_ids[-1]
            if queued_request_id != pending.request_id:
                raise RuntimeError(
                    "Decode-only admission expected the imported request at the waiting queue "
                    f"tail: expected {pending.request_id}, got {queued_request_id}"
                )
            self.waiting_request_ids.pop()
            self._validate_decode_ready_handoff(pending)
            first_token = pending.resume_tokens[0]
            if request.sampling_params.num_tokens_to_generate > 0:
                request.generated_tokens.append(first_token)
                if pending.resume_log_probs:
                    request.generated_log_probs = list(pending.resume_log_probs)
                if self.track_generated_token_events:
                    first_token_event = request.add_event_generated_token(first_token)
                else:
                    first_token_event = DynamicInferenceEvent(
                        type=DynamicInferenceEventType.GENERATED_TOKEN,
                        payload={"token_id": first_token},
                    )
                request.ttft = first_token_event.timestamp - request.event_add_engine.timestamp

                stop_word_hit = False
                if request.stop_word_ids:
                    stop_word_hit, _, _ = self._check_stop_words_for_request_post_append(request)
                # Match on every model-declared EOS, not just the request's single
                # termination_id, so an imported prefill that already produced e.g.
                # `<|im_end|>` stops here instead of resuming decode past it.
                if first_token in self._terminating_token_ids(request) or stop_word_hit:
                    # Preserve the cause even when the matched string was stripped.
                    request.finish_reason = "stop"
                if self.context.num_speculative_tokens > 0 and request.generated_tokens:
                    # The prefill engine's step emitted this token; record it as a collocated
                    # engine would, after stop-word trimming, so acceptance_step_lengths sums
                    # to the generated length.
                    request.acceptance_step_lengths.append(1)

            request.num_cached_tokens = len(pending.prompt)
            finished = request.finish_reason == "stop" or (
                len(request.generated_tokens) >= request.sampling_params.num_tokens_to_generate
            )
            if pending.request_metadata is not None:
                pending.request_metadata.restore(
                    request, None if finished else self._generation_epoch
                )
            if finished:
                self._release_pending_kv_import(pending)
                self._complete_handoff_request_without_forward(pending.request_id)
            else:
                admit_prefilled_decode(
                    self.context,
                    request,
                    local_blocks,
                    pending.continuation_blocks,
                    pending.resume_tokens,
                    ssm_state_idx=(pending.ssm.live_slot if pending.ssm is not None else None),
                )
                if pending.mtp_draft_q is not None:
                    # Keyed by request id: the rejection planner finds the request's row at
                    # its first verification, after any reordering or compaction.
                    num_depths = pending.mtp_draft_q.shape[0]
                    self.controller.import_mtp_draft_q(
                        pending.request_id,
                        pending.mtp_draft_q,
                        pending.resume_tokens[1 : 1 + num_depths],
                    )
                    pending.mtp_draft_q = None
                pending.ssm = None
                pending.local_blocks = []
                pending.continuation_blocks = []
                if self.use_coordinator and self.is_mp_coordinator:
                    self._try_send_streaming_partials()

        def _relay_result(src: asyncio.Future) -> None:
            """Forward decode completion to the handoff future."""

            if pending.future.done():
                return
            if src.cancelled():
                pending.future.cancel()
                return
            exc = src.exception()
            if exc is not None:
                pending.future.set_exception(exc)
            else:
                pending.future.set_result(src.result())

        request_future.add_done_callback(_relay_result)

    def _complete_handoff_request_without_forward(self, request_id: int) -> None:
        """Complete an imported request whose transferred token already satisfies it."""

        request_entry = self.requests.pop(request_id)
        request = request_entry.record[-1]
        self._set_finish_reason(request)
        request.generated_length = len(request.generated_tokens)
        request.status = Status.COMPLETED
        self._complete_request(request_entry, reply_now=True)

        if self.use_coordinator and self.is_mp_coordinator:
            self._partial_emit_lengths.pop(request_id, None)

    def _release_pending_kv_import(self, pending: PendingKvImport) -> None:
        """Release storage owned by an unadmitted decode import.

        Side: decode engine; pull and push transport paths.
        """

        registration_end = publishable_block_count(
            min(len(pending.local_blocks), len(pending.hashes)), pending.shared_block_count
        )
        owned_blocks = pending.local_blocks + pending.continuation_blocks
        if owned_blocks:
            block_tensor = torch.tensor(owned_blocks, dtype=torch.int32, device="cpu")
            self.context.kv_block_allocator.release_memory_blocks(block_tensor)
        pending.local_blocks = []
        pending.continuation_blocks = []
        if pending.ssm is not None:
            self.context.mamba_metadata.free_slot(pending.ssm.live_slot)
            pending.ssm = None
        self._release_handoff_hash_reservations(
            pending.request_id, pending.hashes[pending.cached_prefix_block_count : registration_end]
        )

    @staticmethod
    def _wait_for_transfer_handles(*handles) -> bool:
        """Wait for known handles; return false if any may still access storage."""

        safe_to_release = True
        for handle in handles:
            if handle is None:
                continue
            try:
                handle.wait()
            except Exception:
                # Backends may expose transport-specific failures. Their common
                # storage_safe contract determines whether buffers can be reused.
                if not handle.storage_safe:
                    safe_to_release = False
                logging.exception("KV handoff transfer failed while waiting for completion")
        return safe_to_release

    def _report_completed_kv_imports(self) -> None:
        """Report locally terminal imports without synchronizing the compute ranks.

        Side: decode engine; pull and push transport paths.
        """

        for pending in self._pending_kv_imports:
            request_id = pending.request_id
            if pending.terminal_state_reported:
                continue
            failed = pending.local_error is not None
            if not failed:
                try:
                    if not all(handle.poll() for handle in self._pending_transfer_handles(pending)):
                        continue
                except Exception as exc:
                    pending.local_error = exc
                    failed = True

            source_safe = self._pending_destinations_safe(pending) and all(
                handle.storage_safe for handle in self._pending_transfer_handles(pending)
            )
            if (
                self._handoff_completion_tracker is None
                or self._handoff_completion_tracker.world_size == 1
            ):
                if get_pg_size(self.pg_collection.mp) != 1:
                    raise RuntimeError(
                        "Model-parallel KV handoff requires coordinator completion tracking"
                    )
                self._record_handoff_completion_notification(request_id, failed, source_safe)
            else:
                self._handoff_completion_tracker.report(request_id, failed, source_safe)
            pending.terminal_state_reported = True

    def _poll_pending_kv_imports(self) -> int:
        """Progress imports without mutating the active decode batch.

        Side: decode engine; pull and push transport paths.
        """

        self._poll_quarantined_kv_imports()
        self._drain_deferred_kv_handoffs()
        if not self._pending_kv_imports:
            return 0
        self._report_completed_kv_imports()
        return int(self.has_admittable_kv_import)

    def _quarantine_kv_import(self, pending: PendingKvImport) -> None:
        """Retain unsafe storage, but stop reserving hashes this import cannot publish."""
        self._release_handoff_hash_reservations(pending.request_id, pending.hashes)
        self._quarantined_kv_imports.append(pending)

    def _poll_quarantined_kv_imports(self) -> None:
        """Reclaim failed imports once their transfer handles become terminal."""

        remaining = []
        for pending in self._quarantined_kv_imports:
            handles = self._pending_transfer_handles(pending)
            for handle in handles:
                try:
                    handle.poll()
                except Exception:
                    # A terminal error can keep raising on subsequent polls.
                    # Other KV/SSM handles still need polling to settle before
                    # any storage can be reclaimed.
                    logging.exception(
                        "Polling quarantined KV import failed for request_id=%d", pending.request_id
                    )
            if self._pending_destinations_safe(pending) and all(
                handle.storage_safe for handle in handles
            ):
                self._release_pending_kv_import(pending)
                if (
                    self._handoff_completion_tracker is None
                    or self._handoff_completion_tracker.world_size == 1
                ):
                    if pending.request_id in self._failed_handoff_requests:
                        self._record_handoff_completion_notification(
                            pending.request_id, failed=True, source_safe=True
                        )
                    else:
                        self._notify_kv_read_done(pending.request_id)
                        self._notify_request_aborted(pending.request_id, source_safe=True)
                else:
                    self._handoff_completion_tracker.report(pending.request_id, True, True)
            else:
                remaining.append(pending)
        self._quarantined_kv_imports = remaining

    def _admit_pending_kv_imports(self) -> int:
        """Handle completed imports at an engine scheduling admission point.

        Side: decode engine; pull and push transport paths.
        """

        ready = 0
        remaining = deque()
        while self._pending_kv_imports:
            pending = self._pending_kv_imports.popleft()
            decision = self._handoff_completion_notifications.get(pending.request_id)
            if decision is None:
                remaining.append(pending)
                continue
            failed, source_safe = decision
            try:
                if failed:
                    raise pending.local_error or RuntimeError(
                        "KV handoff transfer failed on a model-parallel peer"
                    )
                if pending.cancel_requested:
                    self._handoff_completion_notifications.pop(pending.request_id)
                    safe_to_release = self._wait_for_transfer_handles(
                        *self._pending_transfer_handles(pending)
                    )
                    if safe_to_release:
                        self._release_pending_kv_import(pending)
                    else:
                        self._quarantine_kv_import(pending)
                    if not pending.future.done():
                        pending.future.cancel()
                    self._notify_request_aborted(pending.request_id, source_safe=safe_to_release)
                    continue
                self._validate_decode_ready_handoff(pending)
                if not can_admit_prefilled_decode(self.context, len(pending.resume_tokens)):
                    remaining.append(pending)
                    continue
                self._handoff_completion_notifications.pop(pending.request_id)
                self._finalize_kv_handoff_import(pending)
                ready += 1
            except Exception as exc:
                pending.local_error = exc
                self._handoff_completion_notifications.pop(pending.request_id, None)
                # A peer can fail before posting its half of a two-sided transfer.
                # Do not wait on this rank's unmatched operation; quarantine its
                # destination unless its own handle already reached a terminal state.
                safe_to_release = (
                    pending.terminal_state_reported and self._pending_destinations_safe(pending)
                )
                safe_to_release = safe_to_release and all(
                    handle.storage_safe for handle in self._pending_transfer_handles(pending)
                )
                if safe_to_release:
                    self._release_pending_kv_import(pending)
                else:
                    self._quarantine_kv_import(pending)
                    logging.error(
                        "Quarantining request %d cache storage after an incomplete handoff",
                        pending.request_id,
                    )
                if not pending.future.done():
                    pending.future.set_exception(exc)
                if failed and not source_safe:
                    self._failed_handoff_requests.add(pending.request_id)
                self._notify_request_error(pending.request_id, exc, source_safe=source_safe)
                logging.exception("DISAGG_DECODE_PULL_FAILED request_id=%d", pending.request_id)
                if failed:
                    if self._kv_transfer_agent.is_push and not source_safe:
                        raise RuntimeError(
                            "NCCL handoff failed while transfer storage may still be in use"
                        ) from exc
                    continue
                remaining.extend(self._pending_kv_imports)
                self._pending_kv_imports = remaining
                raise
        self._pending_kv_imports = remaining
        if ready:
            self._loop.call_soon_threadsafe(
                self._loop.create_task, self._notify_cond_for_new_request()
            )
        return ready

    def _reserve_ssm_handoff_import(self) -> PendingSSMImport:
        """Reserve the live request slot that receives exact SSM state."""

        if not self._ssm_transfer_agents:
            raise RuntimeError(
                "Received SSM handoff state but this decode engine has no "
                "SSM transfer agents. Ensure KV transfer was initialized on a "
                "hybrid decode engine."
            )
        live_slot = self.context.mamba_metadata.allocate_slot()
        if live_slot is None:
            raise RuntimeError("Live SSM slot capacity changed during handoff admission")
        return PendingSSMImport(handles=[], live_slot=int(live_slot))

    def _start_ssm_handoff_import(
        self, request_id: int, ssm_meta: dict, pending: PendingSSMImport
    ) -> None:
        """Post transfers into slots already reserved for one handoff."""

        pending.handles.clear()
        for state_kind in _SSM_STATE_KINDS:
            agent = self._ssm_transfer_agents[state_kind]
            pending.handles.append(
                agent.begin_pull_blocks(ssm_meta[state_kind], [], [pending.live_slot])
            )
        logging.debug("DISAGG_DECODE_SSM_IMPORT_SUBMIT request_id=%d ssm_blocks=%d", request_id, 1)
