# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Dynamic inference engine composed with the KV/state hand-off behavior."""

import asyncio
import logging

from megatron.core.inference.disaggregation.coordinator_setup import NativeDisaggregationConfig
from megatron.core.inference.disaggregation.inference_state_handoff import (
    InferenceStateHandoffMixin,
)
from megatron.core.inference.engines.dynamic_engine import DynamicInferenceEngine
from megatron.core.inference.headers import Headers
from megatron.core.inference.inference_request import (
    DynamicInferenceRequest,
    FinishedRequestRecord,
    OffloadedRequestPayload,
    RequestPayloadStager,
)
from megatron.core.utils import internal_api, trace_async_exceptions

logger = logging.getLogger(__name__)

try:
    import msgpack
except ImportError:
    msgpack = None


class StateHandoffDynamicInferenceEngine(InferenceStateHandoffMixin, DynamicInferenceEngine):
    """Dynamic engine with control-plane-neutral KV/state handoff behavior.

    External control planes can use this class directly and configure the
    transfer role with :meth:`setup_kv_transfer`. It intentionally does not
    install the coordinator-native registration protocol below.
    """

    def _record_and_serialize_finished_request(
        self, request: DynamicInferenceRequest
    ) -> dict | None:
        """A prefill handoff is intermediate, not a ledger/stager completion."""
        if request.disaggregated_params:
            self._stage_handoff_payload(request)
            routing = getattr(request, "routing_indices", None)
            if routing is None:
                return request.serialize()
            # Routing never rides the handoff: each engine reports the routing it records.
            request.routing_indices = None
            try:
                return request.serialize()
            finally:
                request.routing_indices = routing
        return super()._record_and_serialize_finished_request(request)

    def _stage_handoff_payload(self, request: DynamicInferenceRequest) -> None:
        """Hand a prefill handoff's payload to the payload stager, without waiting.

        Side: prefill engine, model-parallel rank zero. The stager sees the handoff with
        ``handoff=True`` (see :class:`RequestPayloadStager`). With MoE routing replay, the
        payload carries the prompt's routing, its only record: the decode engine reports
        routing only from the prompt's end. Staging runs on a worker thread while the
        handoff goes on; the payload holds host copies, which stay valid after the
        request's KV blocks are released.
        """
        routing_replay = getattr(getattr(self, "context", None), "moe_enable_routing_replay", False)
        if routing_replay and getattr(request, "routing_indices", None) is None:
            logger.warning(
                "Prefill handoff has no prompt routing to stage (a prompt block holds no "
                "routing): request_id=%s uid=%s",
                request.request_id,
                request.uid,
            )
        stager = self.payload_stager
        if stager is None:
            if routing_replay and not getattr(self, "_warned_unstaged_routing", False):
                self._warned_unstaged_routing = True
                logger.warning(
                    "MoE routing replay is on, but this prefill engine has no payload_stager; "
                    "prompt routing is dropped and decode completions report routing only "
                    "from the prompt's end"
                )
            return
        payload = OffloadedRequestPayload.from_request(request)
        task = asyncio.get_running_loop().create_task(
            self._stage_handoff(
                stager,
                request.uid,
                payload,
                FinishedRequestRecord.from_request(request),
                request.offload_params,
            )
        )
        # Shares the completions' staging task set, so shutdown waits for it too.
        self._staging_tasks.add(task)
        task.add_done_callback(self._staging_tasks.discard)
        self._staging_tasks_peak = max(self._staging_tasks_peak, len(self._staging_tasks))

    @staticmethod
    @trace_async_exceptions
    async def _stage_handoff(
        stager: RequestPayloadStager,
        uid: str,
        payload: OffloadedRequestPayload,
        finished_metadata: FinishedRequestRecord,
        offload_params: dict | None,
    ) -> None:
        """Run one handoff ``stage()`` call on a worker thread; log a failure."""
        try:
            await asyncio.to_thread(
                stager.stage,
                uid,
                payload,
                finished_metadata=finished_metadata,
                offload_params=offload_params,
                handoff=True,
            )
        except Exception:  # pylint: disable=broad-except
            logger.exception("Handoff payload staging failed for request %s", uid)

    def _send_requests_to_coordinator(self, requests: list[DynamicInferenceRequest]) -> None:
        """Register external handoffs before publishing their source descriptors."""
        if self._get_disaggregation_config() is None:
            # External control planes need ownership at the source before the
            # adapter can publish metadata to a decode worker. Same-socket ordering
            # guarantees REGISTER_KV is processed before ENGINE_REPLY.
            for request in requests:
                if request.disaggregated_params:
                    self.socket_for_receiving_requests.send(
                        msgpack.packb(
                            [
                                Headers.REGISTER_KV.value,
                                request.request_id,
                                self._require_handoff_claim,
                            ]
                        )
                    )
        super()._send_requests_to_coordinator(requests)


class DisaggDynamicInferenceEngine(StateHandoffDynamicInferenceEngine):
    """Dynamic inference engine with prefill/decode state hand-off support.

    This subclass adds the coordinator-native registration callbacks. External
    control planes should use :class:`StateHandoffDynamicInferenceEngine`.
    """

    def _record_and_serialize_finished_request(
        self, request: DynamicInferenceRequest
    ) -> dict | None:
        """Send handoff metadata and canonical tokens on the internal decode hop."""
        if self._is_disaggregated_role("prefill") and request.disaggregated_params:
            self._stage_handoff_payload(request)
            return {
                "request_id": request.request_id,
                "disaggregated_params": request.disaggregated_params,
                # Tokenization or prompt preparation may have changed the input.
                # Keep the canonical tokens opaque to the coordinator.
                "prompt_frame": msgpack.packb(request.prompt_tokens.tolist(), use_bin_type=True),
                "offload_frame": msgpack.packb(request.offload_params, use_bin_type=True),
            }
        return super()._record_and_serialize_finished_request(request)

    @internal_api
    def set_disaggregation_config(
        self, *, role, identity, spawn_coordinator, coordinator_group
    ) -> None:
        """Configure one coordinator-native prefill or decode instance."""

        if role not in ("prefill", "decode"):
            raise ValueError(f"invalid disaggregation role {role!r}")
        self._disagg_config = NativeDisaggregationConfig(
            role=role,
            identity=identity,
            spawn_coordinator=spawn_coordinator,
            coordinator_group=coordinator_group,
        )
        self.setup_kv_transfer(role)
        self._instance_transfer_meta = self._build_instance_transfer_meta()

    def _build_instance_transfer_meta(self) -> list[dict]:
        """Flatten this instance's PP/TP transport descriptors for registration."""

        instance_meta = []
        # Keep PP stages aligned for models without SSM state.
        pp_ssm_metas = self._pp_ssm_peer_metas or [{}] * len(self._pp_kv_peer_metas)
        ssm_capacity = self.context.max_requests if self.context.is_hybrid_model else None
        for kv_stage, ssm_stage in zip(self._pp_kv_peer_metas, pp_ssm_metas):
            # TP=1 exports one descriptor; TP>1 exports one per rank.
            kv_rank_metas = kv_stage if isinstance(kv_stage, list) else [kv_stage]
            for tp_index, kv_meta in enumerate(kv_rank_metas):
                rank_meta = dict(kv_meta)
                # Flow control uses the lowest capacity advertised by the MP ranks.
                rank_meta["request_capacity"] = self.context.max_requests
                rank_ssm_meta = {}
                # Pair each KV descriptor with the SSM buffers on the same TP rank.
                for state_kind, state_metas in ssm_stage.items():
                    if isinstance(state_metas, list):
                        rank_ssm_meta[state_kind] = state_metas[tp_index]
                    else:
                        rank_ssm_meta[state_kind] = state_metas
                if rank_ssm_meta:
                    rank_meta["ssm"] = rank_ssm_meta
                if ssm_capacity is not None:
                    rank_meta["ssm_slot_capacity"] = ssm_capacity
                    # One hybrid handoff owns one live slot across all SSM state buffers.
                    rank_meta["ssm_handoff_max_slots"] = 1
                instance_meta.append(rank_meta)
        return instance_meta

    def _notify_kv_read_done(self, request_id: int) -> None:
        """Tell the native coordinator that decode no longer needs source storage."""

        if self._disagg_config is not None and self.is_mp_coordinator:
            self.socket_for_receiving_requests.send(
                msgpack.packb([Headers.KV_READ_DONE.value, int(request_id)], use_bin_type=True)
            )

    def _notify_kv_transfer_ready(self, request_id: int, cached_prefix_blocks: int) -> None:
        """Tell the native coordinator that NCCL destination storage is committed."""

        if self._disagg_config is not None and self.is_mp_coordinator:
            self.socket_for_receiving_requests.send(
                msgpack.packb(
                    [Headers.KV_TRANSFER_READY.value, int(request_id), int(cached_prefix_blocks)],
                    use_bin_type=True,
                )
            )
