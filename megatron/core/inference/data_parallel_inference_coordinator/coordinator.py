# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import errno
import faulthandler
import json
import logging
import signal
import time
import uuid
from collections import OrderedDict, deque
from multiprocessing import Event
from multiprocessing.connection import Connection
from typing import Any

import numpy as np
import torch

from megatron.core.inference.bind_address import advertised_endpoint, resolve_bind_host
from megatron.core.inference.config import (
    MediaCacheCoordinatorPolicy,
    PrefixCachingCoordinatorPolicy,
)
from megatron.core.inference.disaggregation.coordinator_runtime import DisaggCoordinatorRuntime
from megatron.core.inference.disaggregation.handoff_ownership import HandoffOwnership
from megatron.core.inference.headers import Headers, UnknownHeaderError
from megatron.core.inference.inference_request import (
    DynamicInferenceRequest,
    Status,
    compute_routing_block_hashes,
)
from megatron.core.inference.routing import select_engine
from megatron.core.inference.sampling_params import SamplingParams
from megatron.core.inference.utils import detokenize_tokens

from .handlers import HANDLERS
from .state import CoordinatorState

try:
    import zmq

    HAVE_ZMQ = True
except:
    HAVE_ZMQ = False

try:
    import msgpack

    HAVE_MSGPACK = True
except:
    HAVE_MSGPACK = False

# Bound coordinator routing metadata; engine-side embedding caches are
# byte-bounded separately, so older affinity entries are only opportunistic.
_DEFAULT_MEDIA_CACHE_AFFINITY_MAX_ENTRIES = 65_536

# Register faulthandler to emit stack traces upon process kill.
faulthandler.enable()
faulthandler.register(signal.SIGTERM, all_threads=False, chain=True)
faulthandler.register(signal.SIGINT, all_threads=False, chain=True)


class DataParallelInferenceCoordinator:
    """
    Coordinates inference requests between clients and distributed model engines.

    This class acts as a central server. It uses a ZMQ ROUTER socket to manage
    communication flows between multiple clients and multiple data parallel ranks.

    The coordinator's main responsibilities are:
    1.  **Worker Registration**: It waits for a specified number of data parallel ranks
        (representing distributed model instances) to connect and register themselves.
    2.  **Client Connection**: It accepts connections from external clients, like
        `InferenceClient`, and performs a simple handshake.
    3.  **Request Forwarding**: It receives inference requests from clients, assigns a
        unique server-side request ID, tokenizes the prompt, and forwards the request
        to one of the available data parallel ranks using load-balanced (and,
        when prefix caching is enabled, prefix-affinity-aware) routing.
    4.  **Response Routing**: It receives completed results from
        the data parallel ranks and routes them back to the original client that made the
        request.
    5.  **Control Signal Broadcasting**: It relays control signals (e.g., PAUSE, STOP)
        from a client to all connected data parallel ranks.

    Message handling is split out into handlers.py: the event loop in start()
    dispatches each message to the handler registered for its header, so
    supporting a new message type requires no changes here.

    Attributes:
        router_socket (zmq.Socket): The central ZMQ ROUTER socket for all communication.
        data_parallel_size (int): The number of data parallel workers to expect.
        identities_of_data_parallel_ranks (deque): A deque holding the ZMQ
            identities of connected data parallel instances, used for request routing.
        request_id_to_client_id (dict): Maps server-side request IDs to the ZMQ
            identity of the client that initiated the request.
        request_id_to_client_request_id (dict): Maps server-side request IDs to the
            original request ID provided by the client.
        next_request_id (int): A counter for generating unique server-side request IDs.
    """

    disaggregated_runtime: DisaggCoordinatorRuntime | None = None

    # Exposed as a class attribute for backwards compatibility; the canonical
    # definition lives in state.py.
    CoordinatorState = CoordinatorState

    def __init__(
        self,
        pipe_connection: Connection,
        data_parallel_size: int,
        tokenizer,
        max_requests,
        inference_coordinator_port: int | None = None,
        deterministic_mode: bool = False,
        block_size_tokens: int | None = None,
        enable_prefix_caching: bool = False,
        prefix_caching_coordinator_policy: PrefixCachingCoordinatorPolicy = (
            PrefixCachingCoordinatorPolicy.LONGEST_PREFIX
        ),
        prefix_caching_routing_alpha: float = 1.0,
        prefix_cache_ttl_seconds: float = 300.0,
        media_cache_coordinator_policy: MediaCacheCoordinatorPolicy = (
            MediaCacheCoordinatorPolicy.AFFINITY
        ),
        media_cache_routing_weight: float = 1.0,
        vision_embedding_cache_enabled: bool = False,
        schedule_output_path: str | None = None,
        hostname: str | None = None,
        disaggregated: bool = False,
        initial_state: CoordinatorState = CoordinatorState.RUNNING,
        expandable_token_ids: set[int] | None = None,
    ):
        """
        Initializes the inference coordinator.

        This sets up the ZMQ context and a ROUTER socket, binding it to the given
        port. It then enters a blocking loop to wait for all expected data parallel
        ranks to connect before proceeding.

        Args:
            pipe_connection (Connection): A connecting pipe to the parent process.
            data_parallel_size (int): The number of data parallel instances that are
                expected to connect.
            tokenizer: The tokenizer to use for prompt tokenization and detokenization.
            inference_coordinator_port (Optional[int]): The TCP port number to bind the server to.
            hostname (str | None): Address to bind the ROUTER socket to. Defaults to loopback;
                see `megatron.core.inference.bind_address`. The address reported to the parent
                is one a peer can connect to, even when this is a wildcard like ``0.0.0.0``.
            prefix_cache_ttl_seconds (float): How long routed prefix blocks and media are
                assumed to remain cached by their assigned engines.
            prefix_caching_routing_alpha (float): How hard to penalise load when
                routing on prefix affinity: score = cache_score - alpha *
                relative_load, measured against the fleet mean. Dimensionless and
                not capped at 1.
            media_cache_coordinator_policy (MediaCacheCoordinatorPolicy):
                Routing policy for media-cache affinity.
            media_cache_routing_weight (float): Estimated vision-encoder cost in
                units of one cached prompt block, used for multimodal routing.
            vision_embedding_cache_enabled (bool): Whether engines retain
                reusable projected media embeddings.
            max_requests (int): Max concurrent requests per rank, used to cap load
                balancing and to gate media affinity on spare capacity.
            expandable_token_ids (Optional[set[int]]): Compact media token IDs whose
                consecutive expanded runs are collapsed for routing hashes.
            initial_state (CoordinatorState): State the control-signal machine starts in.
                RUNNING by default; SUSPENDED when the engines are constructed without weights.
                It must match the engines' start state: RESUME is honored only from SUSPENDED,
                so engines built suspended behind a RUNNING coordinator never resume.
        """
        assert HAVE_ZMQ, (
            "please install the pyzmq library to use DataParallelInferenceCoordinator\n"
            "pip install pyzmq"
        )
        assert HAVE_MSGPACK, (
            "please install the messagepack library to use DataParallelInferenceCoordinator\n"
            "pip install msgpack"
        )
        assert initial_state in (CoordinatorState.RUNNING, CoordinatorState.SUSPENDED)
        self.pipe_connection = pipe_connection
        self.instance_id = uuid.uuid4().hex
        self.data_parallel_size = data_parallel_size
        self.context = zmq.Context()

        # This is the central router socket
        # 1. data parallel ranks connect to this socket to register themselves
        # 2. Users connect to this socket and submit their requests. We transmit them to
        #    data parallel ranks in a round robin fashion
        # 3. data parallel ranks return completed requests to this socket. We route them back to
        #    the user that had submitted the request originally.

        local_ip = resolve_bind_host(hostname)

        self.router_socket = self.context.socket(zmq.ROUTER)
        # Raise error if the other side of the connection has dropped.
        self.router_socket.setsockopt(zmq.ROUTER_MANDATORY, 1)
        is_bound = False
        if inference_coordinator_port is not None:
            try:
                self.router_socket.bind(f"tcp://{local_ip}:{inference_coordinator_port}")
                is_bound = True
            except zmq.error.ZMQError as e:
                if e.errno == errno.EADDRINUSE:
                    logging.warning(
                        f"Port {inference_coordinator_port} is already in use. "
                        "Binding to a random available port instead."
                    )
            except Exception:
                logging.warning(
                    f"Unknown error when binding to port {inference_coordinator_port}. "
                    "Attempting to bind to a random available port instead."
                )
        if not is_bound:
            self.router_socket.bind_to_random_port(f"tcp://{local_ip}")
        self.addr = advertised_endpoint(
            self.router_socket.getsockopt_string(zmq.LAST_ENDPOINT), local_ip
        )

        # Send the address to the parent process.
        self.pipe_connection.send(self.addr)

        logging.info("Inference Coordinator: waiting for connections from data parallel ranks...")
        # First wait for all data parallel ranks to establish connections.
        self.identities_of_data_parallel_ranks = deque([])
        # time.sleep(5)  # Give data parallel ranks time to spawn and connect.
        for _ in range(data_parallel_size):
            identity, _ = self.router_socket.recv_multipart()
            assert identity not in self.identities_of_data_parallel_ranks
            self.identities_of_data_parallel_ranks.append(identity)
        logging.info("Inference Coordinator: Connected with data parallel ranks...")

        # In deterministic mode, sort identities for consistent scheduling order.
        if deterministic_mode:
            self.identities_of_data_parallel_ranks = deque(
                sorted(self.identities_of_data_parallel_ranks)
            )

        self.request_id_to_client_id = {}
        self.request_id_to_client_request_id = {}
        self.request_id_to_rank = {}  # Maps request_id → rank identity for pending count tracking
        self.request_id_to_sampling_params = {}
        self._kv_handoff_request_ids: set[int] = set()
        self._pending_kv_handoff_aborts: set[int] = set()
        self._unconfirmed_kv_handoff_ranks: dict[Any, Any] = {}
        self.removed_engine_identities = set()
        self.client_request_to_request_id = {}

        self.next_request_id = 0
        self.tokenizer = tokenizer
        self.state = initial_state

        # Prefix caching state for routing.
        self.block_size_tokens = block_size_tokens
        self.enable_prefix_caching = enable_prefix_caching
        self.prefix_caching_coordinator_policy = prefix_caching_coordinator_policy
        self.prefix_caching_routing_alpha = prefix_caching_routing_alpha
        self.prefix_cache_ttl_seconds = prefix_cache_ttl_seconds
        self.media_cache_coordinator_policy = media_cache_coordinator_policy
        self.media_cache_routing_weight = media_cache_routing_weight
        self.expandable_token_ids = set(expandable_token_ids or ())
        self.vision_embedding_cache_enabled = vision_embedding_cache_enabled
        if self.media_cache_routing_weight < 0:
            raise ValueError("media_cache_routing_weight must be non-negative.")
        self.max_requests = max_requests
        assert self.max_requests is not None and self.max_requests > 0

        # Schedule recording.
        self.schedule_output_path = schedule_output_path
        self.schedule_records = [] if schedule_output_path else None

        # Deterministic rank index mapping (sorted identity -> 0-based index).
        sorted_identities = sorted(self.identities_of_data_parallel_ranks)
        self.identity_to_rank_index = {
            identity: idx for idx, identity in enumerate(sorted_identities)
        }

        # Numpy arrays for vectorized scoring (indexed by rank index).
        n_ranks = len(sorted_identities)
        self._identities_list = list(sorted_identities)  # rank_index → identity
        self._pending_counts = np.zeros(n_ranks, dtype=np.int32)

        # Hash → {rank_idx: touch_time} dict for prefix cache affinity routing.
        # Each key is a block hash; each value maps rank indices to the monotonic
        # time that rank was last routed the block. Missing entries are misses.
        self._hash_table: dict[int, dict[int, float]] = {}
        # (touch_time, hash) in insertion order, so expiry is a sweep from the
        # front costing only what it evicts. Deliberately not keyed on rank index:
        # removing an engine renumbers the ranks, which would leave queued entries
        # pointing at the wrong one.
        self._hash_expiry: deque = deque()
        self._media_cache_affinity: OrderedDict[tuple[str, ...], dict[bytes, float]] = OrderedDict()
        self._media_cache_affinity_max_entries = _DEFAULT_MEDIA_CACHE_AFFINITY_MAX_ENTRIES
        self._media_affinity_expiry: deque = deque()

        # Clients that have completed the CONNECT handshake.
        self.known_clients = set()
        self.handoff_ownership = HandoffOwnership()

        # Header -> handler dispatch table, sourced from the handler registry.
        self._handlers = dict(HANDLERS)
        self.disaggregated_runtime = DisaggCoordinatorRuntime(self) if disaggregated else None

    def is_disaggregated_inference(self) -> bool:
        """Whether this coordinator manages native prefill/decode handoffs."""
        return self.disaggregated_runtime is not None

    def get_least_loaded_data_parallel_rank(self):
        """
        Selects the data parallel rank with the fewest in-flight requests.

        Ties are broken by lowest rank index for deterministic behavior.

        Returns:
            bytes: The ZMQ identity of the least-loaded data parallel rank.
        """
        return select_engine(self._identities_list, self._pending_counts)

    def _update_media_affinity(self, media_hash_keychain: tuple[str, ...], identity: bytes) -> None:
        """Record every rank assigned the complete media keychain."""
        now = time.monotonic()
        assigned_identities = self._media_cache_affinity.pop(media_hash_keychain, {})
        assigned_identities[identity] = now
        self._media_cache_affinity[media_hash_keychain] = assigned_identities
        self._media_affinity_expiry.append((now, media_hash_keychain, identity))
        if len(self._media_cache_affinity) > self._media_cache_affinity_max_entries:
            self._media_cache_affinity.popitem(last=False)

        self._expire_media_affinity(now)

    def _expire_media_affinity(self, now):
        """Prune media-engine assignments that exceed the cache TTL."""
        ttl = self.prefix_cache_ttl_seconds
        while self._media_affinity_expiry:
            touched, media_hash_keychain, identity = self._media_affinity_expiry[0]
            if now - touched <= ttl:
                break
            self._media_affinity_expiry.popleft()
            assigned_identities = self._media_cache_affinity.get(media_hash_keychain)
            if assigned_identities is None or assigned_identities.get(identity) != touched:
                continue
            del assigned_identities[identity]
            if not assigned_identities:
                del self._media_cache_affinity[media_hash_keychain]

    def _register_rank_identity(self, identity):
        """Register a new rank identity in the scoring data structures.

        Called when a rank dynamically connects to a running coordinator
        (e.g. in tests that spawn the coordinator with data_parallel_size=0
        and let engines register after the fact).
        """
        if identity in self.identity_to_rank_index:
            return
        new_idx = len(self._identities_list)
        self.identity_to_rank_index[identity] = new_idx
        self._identities_list.append(identity)
        self._pending_counts = np.append(self._pending_counts, np.int32(0))
        logging.info(
            "Coordinator: registered engine %s as rank index %d (now %d engines)",
            identity,
            new_idx,
            len(self._identities_list),
        )

    def _is_request_owner(self, sender_identity, request_id) -> bool:
        """Check whether ``sender_identity`` owns ``request_id`` when ownership is tracked."""
        owner = self.request_id_to_rank.get(request_id)
        if owner is None:
            owner = self._unconfirmed_kv_handoff_ranks.get(request_id)
        if owner is None:
            return request_id not in self._kv_handoff_request_ids
        return owner == sender_identity

    def _forget_client_request(self, request_id):
        """Remove both directions of client routing and return the former client IDs."""
        self._kv_handoff_request_ids.discard(request_id)
        self._pending_kv_handoff_aborts.discard(request_id)
        self._unconfirmed_kv_handoff_ranks.pop(request_id, None)
        self.request_id_to_sampling_params.pop(request_id, None)
        client_identity = self.request_id_to_client_id.pop(request_id, None)
        client_request_id = self.request_id_to_client_request_id.pop(request_id, None)
        if client_identity is not None and client_request_id is not None:
            self.client_request_to_request_id.pop((client_identity, client_request_id), None)
        return client_identity, client_request_id

    def _remove_engine(self, identity):
        """Remove a disconnected engine from all routing bookkeeping.
        Called both during shutdown and when an engine becomes unreachable mid-operation
        (e.g. zmq.EHOSTUNREACH in _send_to_engine). The O(n) index-shifting and hash-table
        rebuild are acceptable because the number of connected engines is small; optimize
        only if dynamic registration/deregistration at high engine counts becomes a use case.
        """
        if identity not in self.identities_of_data_parallel_ranks:
            return
        if not self.is_disaggregated_inference():
            affected_request_ids = [
                request_id
                for request_id, assigned_identity in self.request_id_to_rank.items()
                if assigned_identity == identity
            ]
            for request_id in affected_request_ids:
                self._fail_request(
                    request_id,
                    f"engine {identity!r} disconnected",
                    source_safe=request_id not in self._kv_handoff_request_ids,
                )

        self.identities_of_data_parallel_ranks.remove(identity)
        self.removed_engine_identities.add(identity)
        remaining_media_affinity = OrderedDict()
        for media_keychain, assigned_identities in self._media_cache_affinity.items():
            remaining_identities = {
                assigned_identity: timestamp
                for assigned_identity, timestamp in assigned_identities.items()
                if assigned_identity != identity
            }
            if remaining_identities:
                remaining_media_affinity[media_keychain] = remaining_identities
        self._media_cache_affinity = remaining_media_affinity
        # Losing the control connection does not prove source allocations are gone.
        # Keep handoff ownership so cleanup can retry if the engine reconnects.
        idx = self.identity_to_rank_index.pop(identity, None)
        if idx is None:
            return
        self._identities_list.pop(idx)
        self._pending_counts = np.delete(self._pending_counts, idx)
        # Shift indices for engines that came after the removed slot.
        for ident in self.identity_to_rank_index:
            if self.identity_to_rank_index[ident] > idx:
                self.identity_to_rank_index[ident] -= 1
        # Drop hash-table entries for the removed rank; shift indices above it.
        new_hash_table = {}
        for h, rank_ts in self._hash_table.items():
            # h is hash index
            # rank_ts is a dict mapping rank_idx → timestamp
            new_row = {}
            for r, ts in rank_ts.items():
                if r == idx:
                    # skip this rank as it is removed
                    continue
                new_r = r - 1 if r > idx else r
                new_row[new_r] = ts
            if new_row:
                new_hash_table[h] = new_row
        self._hash_table = new_hash_table
        # Remove role routing and fail disaggregated work assigned to the dead engine.
        if self.is_disaggregated_inference():
            self.disaggregated_runtime.remove_engine(identity)
        logging.warning(
            "Coordinator: removed engine %s (now %d engines)",
            identity,
            len(self.identities_of_data_parallel_ranks),
        )

    def _send_to_engine(self, identity, frames, *, remove_unreachable=True):
        """Send a message to an engine, optionally removing it if unreachable.

        Args:
            identity: ZMQ identity of the target engine.
            frames (list): Raw frames to send, metadata frame first.

        Returns:
            True if the send succeeded, otherwise False.
        """
        try:
            self.router_socket.send_multipart([identity, *frames])
            return True
        except zmq.error.ZMQError as e:
            if e.errno == zmq.EHOSTUNREACH:
                if remove_unreachable:
                    self._remove_engine(identity)
                return False
            raise

    def _send_to_client(self, frames):
        """Best-effort reply to a client that may have disconnected.

        Frames include the ROUTER identity. Request bookkeeping must still finish
        when the consumer has gone away; transport errors other than an absent
        route remain fatal.
        """
        try:
            self.router_socket.send_multipart(frames)
            return True
        except zmq.ZMQError as error:
            if error.errno != zmq.EHOSTUNREACH:
                raise
            self.known_clients.discard(frames[0])
            logging.warning("Coordinator: client %r disconnected before its reply", frames[0])
            return False

    def _cleanup_request(self, request_id):
        """Release one request's client ownership and engine load exactly once."""
        self._kv_handoff_request_ids.discard(request_id)
        self._pending_kv_handoff_aborts.discard(request_id)
        self._unconfirmed_kv_handoff_ranks.pop(request_id, None)
        client_identity = self.request_id_to_client_id.pop(request_id, None)
        client_request_id = self.request_id_to_client_request_id.pop(request_id, None)
        sampling_params = self.request_id_to_sampling_params.pop(request_id, None)
        if client_identity is not None and client_request_id is not None:
            self.client_request_to_request_id.pop((client_identity, client_request_id), None)

        assigned_rank = self.request_id_to_rank.pop(request_id, None)
        if assigned_rank is not None:
            idx = self.identity_to_rank_index.get(assigned_rank)
            if idx is not None:
                assert self._pending_counts[idx] >= 1
                self._pending_counts[idx] -= 1
        return client_identity, client_request_id, sampling_params

    def _fail_request(self, request_id, reason, sampling_params=None, *, source_safe: bool = True):
        """Fail an owned request without implying that a disconnected peer stopped reading."""
        is_kv_handoff = request_id in self._kv_handoff_request_ids
        if is_kv_handoff and not source_safe:
            client_identity = self.request_id_to_client_id.get(request_id)
            client_request_id = self.request_id_to_client_request_id.get(request_id)
            if client_identity is None or client_request_id is None:
                return False

            # Release engine load but keep the route for a late source-safety acknowledgement.
            assigned_rank = self.request_id_to_rank.pop(request_id, None)
            if assigned_rank is not None:
                self._unconfirmed_kv_handoff_ranks[request_id] = assigned_rank
                idx = self.identity_to_rank_index.get(assigned_rank)
                if idx is not None and self._pending_counts[idx] > 0:
                    self._pending_counts[idx] -= 1

            logging.error("Coordinator: failing request %d: %s", request_id, reason)
            metadata = msgpack.packb(
                [Headers.REQUEST_ERROR.value, client_request_id, reason, False], use_bin_type=True
            )
            self._send_to_client([client_identity, metadata])
            return True

        client_identity, client_request_id, stored_sampling_params = self._cleanup_request(
            request_id
        )
        if client_identity is None or client_request_id is None:
            return False

        logging.error("Coordinator: failing request %d: %s", request_id, reason)
        serialized_sampling_params = (
            sampling_params if sampling_params is not None else stored_sampling_params
        )
        try:
            params = (
                serialized_sampling_params
                if isinstance(serialized_sampling_params, SamplingParams)
                else SamplingParams.deserialize(serialized_sampling_params or {})
            )
        except (AssertionError, TypeError, ValueError):
            # Invalid saved parameters must not prevent a terminal failure reply.
            logging.warning(
                "Coordinator: invalid sampling parameters for failed request %d", request_id
            )
            params = SamplingParams()
        failed_request = DynamicInferenceRequest(
            request_id=request_id,
            prompt_tokens=torch.empty(0, dtype=torch.int64),
            sampling_params=params,
            status=Status.FAILED,
        )
        failed_request.add_event_fail()
        metadata_fields = (
            [Headers.ENGINE_REPLY.value, client_request_id]
            if source_safe
            else [Headers.ENGINE_REPLY.value, client_request_id, False]
        )
        metadata = msgpack.packb(metadata_fields, use_bin_type=True)
        body = msgpack.packb(failed_request.serialize(), use_bin_type=True)
        self._send_to_client([client_identity, metadata, body])
        return True

    def _broadcast_to_engines(self, payload):
        """Send a deserialized payload to every connected data parallel rank."""
        serialized = msgpack.packb(payload, use_bin_type=True)
        for data_parallel_rank_id in list(self.identities_of_data_parallel_ranks):
            self._send_to_engine(data_parallel_rank_id, [serialized])

    def compute_request_hashes(self, prompt):
        """Compute compact-prompt affinity hashes on CPU.

        Callers decide whether hashes are wanted at all: computing them requires
        the decoded prompt, and decoding it is the cost the caller is usually
        trying to avoid. See handle_submit_request.

        Multimodal hashes are not salted into request hashes, as they need to
        align with the position of multimodal embeddings associated with a media
        item to ensure prefix block hashes are computed accurately for caching.
        A position-to-hash mapping will be passed to compute_block_hashes_batched
        as block-wise cache salt in the inference engine.

        Args:
            prompt: Either a string (to be tokenized) or a list of token IDs.

        Returns:
            List of integer routing hashes, one per complete block in the prompt.
        """
        if isinstance(prompt, str):
            tokens = self.tokenizer.tokenize(prompt)
        else:
            tokens = list(prompt)
        return compute_routing_block_hashes(
            tokens, self.block_size_tokens, self.expandable_token_ids
        )

    def get_best_data_parallel_rank(
        self, request_hashes, media_hash_keychain: tuple[str, ...] | None = None
    ):
        """Select the best DP rank based on media affinity, prefix affinity, and load.

        Uses ``score = cache_score - alpha * relative_load``, where
        ``cache_score`` combines reusable prefix blocks with a weighted media-cache
        hit, and ``relative_load`` is the rank's in-flight count measured against
        the fleet mean. Both terms are normalized, so ``alpha`` is dimensionless.

        Args:
            request_hashes: List of block hashes for the request.
            media_hash_keychain: Internally generated content keys for request media.

        Returns:
            bytes: The ZMQ identity of the selected data parallel rank.
        """
        return select_engine(
            self._identities_list,
            self._pending_counts,
            affinity_scores=self.get_routing_affinity(
                self._identities_list, self._pending_counts, request_hashes, media_hash_keychain
            ),
            routing_alpha=self.prefix_caching_routing_alpha,
        )

    def get_routing_affinity(
        self,
        identities: list[bytes],
        counts: np.ndarray,
        request_hashes: list[int],
        media_hash_keychain: tuple[str, ...] | None = None,
    ) -> np.ndarray | None:
        """Read normalized cache affinity for an ordered eligible engine pool.

        Return None when no candidate has a policy-enabled cache hit. Counts
        align with identities and gate media affinity at request capacity.
        Cache state stays here; callers own eligibility, load and selection.
        """
        # Use load-balancing if text or multimodal coordination affinity is deactivated.
        has_media = (
            isinstance(media_hash_keychain, tuple)
            and bool(media_hash_keychain)
            and all(isinstance(key, str) and key for key in media_hash_keychain)
        )
        use_prefix_affinity = (
            self.enable_prefix_caching
            and bool(request_hashes)
            and self.prefix_caching_coordinator_policy
            != PrefixCachingCoordinatorPolicy.LOAD_BALANCED
        )
        use_media_affinity = (
            has_media
            and self.vision_embedding_cache_enabled
            and self.media_cache_coordinator_policy == MediaCacheCoordinatorPolicy.AFFINITY
        )
        if not use_prefix_affinity and not use_media_affinity:
            return None

        # Compute text affinity.
        n_ranks = len(identities)
        prefix_blocks = np.zeros(n_ranks, dtype=np.float64)
        if use_prefix_affinity:
            prefix_blocks = self._prefix_depth_vector(request_hashes)
            if identities is not self._identities_list:
                prefix_blocks = prefix_blocks[
                    [self.identity_to_rank_index[identity] for identity in identities]
                ]

        # Compute multimodal affinity.
        media_hit = np.zeros(n_ranks, dtype=np.float64)
        if use_media_affinity:
            # Lookup engine ranks that have affinity with the keychain.
            media_identities = self._media_cache_affinity.get(media_hash_keychain, {})
            for media_identity in media_identities:
                if media_identity in identities:
                    media_rank_idx = identities.index(media_identity)
                    if counts[media_rank_idx] < self.max_requests:
                        # Multimodal keychain engine rank affinity hit.
                        media_hit[media_rank_idx] = 1.0

        # If there are no hits anywhere, just fall-back to load balancing.
        if not prefix_blocks.any() and not media_hit.any():
            return None

        # Fraction of this request's reusable work that each rank already holds,
        # combining prompt blocks with a weighted media hit. Normalized by the most
        # any rank could reuse, so it lands in [0, 1] and is comparable against the
        # load term below.
        prefix_block_count = len(request_hashes) if use_prefix_affinity else 0
        reusable_work = prefix_blocks + media_hit * self.media_cache_routing_weight
        maximum_reusable_work = prefix_block_count + (
            self.media_cache_routing_weight if use_media_affinity else 0.0
        )
        return reusable_work / maximum_reusable_work if maximum_reusable_work > 0 else reusable_work

    def _update_rank_hashes(self, rank_identity, request_hashes):
        """Record that a rank owns the given hashes.

        Args:
            rank_identity: ZMQ identity of the target rank.
            request_hashes: List of block hashes assigned to this rank.
        """
        rank_idx = self.identity_to_rank_index[rank_identity]
        # One timestamp for the whole call keeps the expiry queue sorted.
        now = time.monotonic()
        for h in request_hashes:
            self._hash_table.setdefault(h, {})[rank_idx] = now
            self._hash_expiry.append((now, h))
        # Swept here rather than on a timer: the coordinator is a single event
        # loop with nothing else to run it, and expiry only needs to keep pace
        # with the traffic that grows the table.
        self._expire_rank_hashes(now)

    def _expire_rank_hashes(self, now):
        """Drop hash entries no request has touched for the TTL.

        The coordinator's table is a guess about what each engine still holds: it
        sees blocks being routed, never blocks being evicted. Left alone the guess
        only gets staler, and the coordinator keeps sending requests to a rank for
        a prefix it dropped long ago, paying a cold prefill and passing up a rank
        that could have served it.

        The queue is insertion-ordered, so expired entries form a prefix of it and
        the sweep stops at the first live one -- the cost is what it evicts, not
        the size of the table. An entry re-routed since it was queued carries a
        newer timestamp than the queue entry and is left alone, which is what
        makes a stale duplicate harmless.
        """
        ttl = self.prefix_cache_ttl_seconds
        while self._hash_expiry:
            ts, h = self._hash_expiry[0]
            if now - ts <= ttl:
                break
            self._hash_expiry.popleft()
            row = self._hash_table.get(h)
            if row is None:
                continue
            for rank_idx in [r for r, touched in row.items() if touched <= ts]:
                del row[rank_idx]
            if not row:
                del self._hash_table[h]

    def _prefix_depth_vector(self, hashes):
        """Return each rank's contiguous prefix depth, in blocks.

        Prefix cache
        reuse requires an unbroken chain from the first block -- each block hash
        chains the previous one's digest -- so a rank only benefits up to its
        first miss. Walking forward and dropping ranks as they miss gives each
        rank its true depth, and the loop exits as soon as no rank is left.

        Counting forward also refuses to credit a rank for a deep block whose
        prefix has been evicted: that KV cannot be reused, because reaching it
        requires the blocks before it.

        """
        n_ranks = len(self._identities_list)
        depth = np.zeros(n_ranks, dtype=np.int64)
        alive = np.ones(n_ranks, dtype=bool)
        for h in hashes:
            row = self._hash_table.get(h)
            if row is None:
                break
            present = np.zeros(n_ranks, dtype=bool)
            rank_idxs = np.fromiter(row.keys(), dtype=np.intp, count=len(row))
            present[rank_idxs] = True
            alive &= present
            if not alive.any():
                break
            depth += alive
        return depth.astype(np.float64)

    def start(self):
        """
        Starts the main event loop for the coordinator.

        This method runs an infinite loop, continuously listening for incoming
        messages on the ZMQ ROUTER socket. It reads the message header and
        dispatches to the handler registered for it (see handlers.py).
        A handler that returns a truthy value stops the loop.
        """
        # Todo [Siddharth]: Make this more robust to handle invalid messages.
        self.router_socket.setsockopt(zmq.RCVTIMEO, 1000)
        next_handoff_sweep = 0.0
        while True:
            now = time.monotonic()
            if now >= next_handoff_sweep:
                if self.pipe_connection.poll(0):
                    break
                for request_id, engine in self.handoff_ownership.expired_unclaimed():
                    if self._send_to_engine(
                        engine,
                        [msgpack.packb([Headers.RELEASE_KV.value, request_id])],
                        remove_unreachable=False,
                    ):
                        self.handoff_ownership.release(request_id)
                next_handoff_sweep = now + 1.0
            # Messages are one or more frames. frames[0] is the metadata frame:
            # a header plus whatever the coordinator needs to route the message.
            # Any later frames are opaque payload bodies, forwarded without ever
            # being decoded here -- that is what keeps this loop's cost
            # independent of prompt length.
            try:
                sender_identity, *frames = self.router_socket.recv_multipart()
            except zmq.Again:
                if self.pipe_connection.poll(0):
                    break
                continue

            # An empty payload is a data parallel rank (re-)registering itself.
            if frames[0] == b"":
                self._handle_rank_registration(sender_identity)
                continue

            metadata = msgpack.unpackb(frames[0], raw=False)
            header = Headers(metadata[0])

            handler = self._handlers.get(header)
            if handler is None:
                raise UnknownHeaderError(header)
            if handler(self, sender_identity, metadata, frames[1:]):
                break

    def _handle_rank_registration(self, sender_identity):
        """Register a data parallel rank that connected to a running coordinator."""
        if sender_identity not in self.identities_of_data_parallel_ranks:
            self.identities_of_data_parallel_ranks.append(sender_identity)
            self._register_rank_identity(sender_identity)
        self._replay_pending_kv_handoff_aborts(sender_identity)

    def _replay_pending_kv_handoff_aborts(self, sender_identity):
        """Replay aborts on reconnect since the client sends each abort only once."""
        for request_id in list(self._pending_kv_handoff_aborts):
            if (
                self._unconfirmed_kv_handoff_ranks.get(request_id) == sender_identity
                or self.request_id_to_rank.get(request_id) == sender_identity
            ):
                metadata = msgpack.packb(
                    [Headers.ABORT_REQUEST.value, request_id, True], use_bin_type=True
                )
                if not self._send_to_engine(sender_identity, [metadata]):
                    break

    def finalize_text(self, finished_request: dict) -> None:
        """Populate ``generated_text`` by detokenizing a finished request's tokens.

        The coordinator does this only when ``detokenize_generations`` is enabled.
        The ``/v1/chat/completions`` and ``/v1/completions`` handlers disable it,
        so their reply bodies pass through unchanged and the frontend detokenizes
        the generated token IDs while formatting the response.

        Args:
            finished_request (dict): The serialized merged request containing the
                generated tokens to be detokenized. It is modified in place.
        """
        # Defaults to True, matching SamplingParams: params serialized before
        # this field existed still expect detokenization.
        if not (finished_request.get("sampling_params", {}) or {}).get(
            "detokenize_generations", True
        ):
            return

        detokenize_stop_sequence = (finished_request.get("sampling_params", {}) or {}).get(
            "detokenize_stop_sequence", False
        )
        finished_request["generated_text"] = detokenize_tokens(
            self.tokenizer,
            finished_request["generated_tokens"],
            remove_EOD=not detokenize_stop_sequence,
        )

    @classmethod
    def entrypoint(
        cls,
        pipe_connection: Connection,
        ready_event: Event,
        data_parallel_size: int,
        tokenizer,
        max_requests,
        inference_coordinator_port: int | None = None,
        deterministic_mode: bool = False,
        block_size_tokens: int | None = None,
        enable_prefix_caching: bool = False,
        prefix_caching_coordinator_policy: PrefixCachingCoordinatorPolicy = (
            PrefixCachingCoordinatorPolicy.LONGEST_PREFIX
        ),
        prefix_caching_routing_alpha: float = 1.0,
        prefix_cache_ttl_seconds: float = 300.0,
        media_cache_coordinator_policy: MediaCacheCoordinatorPolicy = (
            MediaCacheCoordinatorPolicy.AFFINITY
        ),
        media_cache_routing_weight: float = 1.0,
        vision_embedding_cache_enabled: bool = False,
        schedule_output_path: str | None = None,
        hostname: str | None = None,
        disaggregated: bool = False,
        initial_state: CoordinatorState = CoordinatorState.RUNNING,
        expandable_token_ids: set[int] | None = None,
    ):
        """
        Class method to instantiate and run the coordinator, for use in a separate process.

        This method initializes the coordinator, signals a `ready_event` to indicate
        that it is fully initialized and listening, and then starts the main event loop.

        Args:
            pipe_connection (Connection): A connecting pipe to the parent process.
            ready_event (Event): A threading or multiprocessing event object that is set()
                once the coordinator is ready to accept connections.
            inference_coordinator_port (int): The port to bind to.
            data_parallel_size (int): The number of expected data parallel instances.
            deterministic_mode (bool): Whether to enable deterministic scheduling.
            block_size_tokens (Optional[int]): Token block size for prefix caching hashing.
            enable_prefix_caching (bool): Whether prefix caching is enabled.
            prefix_caching_coordinator_policy (PrefixCachingCoordinatorPolicy): Routing policy.
            schedule_output_path (Optional[str]): Path to write scheduling decisions JSON.
            prefix_caching_routing_alpha (float): Weight for prefix-aware routing score.
            media_cache_coordinator_policy (MediaCacheCoordinatorPolicy):
                Routing policy for media-cache affinity.
            media_cache_routing_weight (float): Vision reuse cost in equivalent
                cached prompt blocks.
            vision_embedding_cache_enabled (bool): Whether engines retain
                reusable projected media embeddings.
            max_requests (int): Max concurrent requests per rank.
            initial_state (CoordinatorState): State the control-signal machine starts in.
                RUNNING by default; SUSPENDED when the engines are constructed without weights.
            expandable_token_ids (Optional[set[int]]): Compact media token IDs whose
                consecutive expanded runs are collapsed for routing hashes.
        """
        coordinator = cls(
            pipe_connection,
            data_parallel_size,
            tokenizer,
            max_requests,
            inference_coordinator_port,
            deterministic_mode=deterministic_mode,
            block_size_tokens=block_size_tokens,
            enable_prefix_caching=enable_prefix_caching,
            prefix_caching_coordinator_policy=prefix_caching_coordinator_policy,
            prefix_caching_routing_alpha=prefix_caching_routing_alpha,
            prefix_cache_ttl_seconds=prefix_cache_ttl_seconds,
            media_cache_coordinator_policy=media_cache_coordinator_policy,
            media_cache_routing_weight=media_cache_routing_weight,
            vision_embedding_cache_enabled=vision_embedding_cache_enabled,
            schedule_output_path=schedule_output_path,
            hostname=hostname,
            disaggregated=disaggregated,
            initial_state=initial_state,
            expandable_token_ids=expandable_token_ids,
        )
        ready_event.set()
        try:
            coordinator.start()
        except KeyboardInterrupt:
            logging.info("Coordinator process interrupted. Exiting...")
        coordinator.stop()
        logging.info("Inference Coordinator: shut down successfully.")

    def stop(self):
        """
        Stops the inference coordinator, performing any necessary cleanup operations.
        """
        if self.schedule_output_path and self.schedule_records:
            schedule_data = {
                "policy": self.prefix_caching_coordinator_policy.value,
                "data_parallel_size": self.data_parallel_size,
                "num_requests": len(self.schedule_records),
                "records": self.schedule_records,
            }
            with open(self.schedule_output_path, "w") as f:
                json.dump(schedule_data, f, indent=2)
        self.router_socket.close()
        self.context.term()
