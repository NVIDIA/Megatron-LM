# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Direct NIXL backend for disaggregated prefill/decode KV transfer.

Each rank registers its paged KV buffer once, exports NIXL peer metadata, and
the decode side pulls source block ranges directly into its local KV blocks.

Backend selection belongs in ``transfer_backends.base`` and is supplied
explicitly by the launcher.
"""

from __future__ import annotations

import base64
import functools
import importlib.metadata as importlib_metadata
import logging
import os
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any, Deque, Dict, List, NamedTuple, Optional, Tuple

import torch

from megatron.core.extensions.nixl_transfers import (
    DEFAULT_POLL_INTERVAL_S,
    NixlTransfers,
    post_xfer,
    validate_ucx_tls_for_cuda,
    validate_ucx_version_for_progress_thread,
)
from megatron.core.inference.disaggregation.kv_reshard import KVShardLayout, plan_kv_reshard
from megatron.core.inference.disaggregation.ssm_reshard import (
    SSMReshardTransfer,
    SSMShardLayout,
    coalesced_ssm_plan,
)
from megatron.core.inference.disaggregation.transfer_backends.base import (
    TransferStartError,
    compute_buffer_geometry,
)
from megatron.core.inference.disaggregation.utils import transfer_peer_records

logger = logging.getLogger(__name__)


def _detect_nixl_variant(api_module_name: str) -> Optional[str]:
    """Return the installed distribution that provides the active NIXL API module."""
    package_name = api_module_name.split(".", maxsplit=1)[0]
    for distribution_name in importlib_metadata.packages_distributions().get(package_name, []):
        normalized = distribution_name.lower().replace("-", "_")
        if normalized.startswith("nixl_cu"):
            return normalized
    return None


try:
    from nixl import _api as _nixl_api  # type: ignore[import-not-found]

    nixl_agent = _nixl_api.nixl_agent
    nixl_agent_config = _nixl_api.nixl_agent_config
    _NIXL_VARIANT = _detect_nixl_variant(_nixl_api.__name__)

    _HAVE_NIXL = True
except ImportError:
    nixl_agent = None  # type: ignore[assignment]
    nixl_agent_config = None  # type: ignore[assignment]
    _NIXL_VARIANT = None
    _HAVE_NIXL = False


class BlockRun(NamedTuple):
    """``count`` consecutive blocks read from ``src_start`` into ``dst_start``."""

    src_start: int
    dst_start: int
    count: int


# A pull whose source and destination split the KV heads differently (prefill TP1 ->
# decode TP4, say) wants a head sub-range of every token. Copying that sub-range directly
# takes one descriptor per token, and UCX cuda_ipc issues one CUDA copy per descriptor on
# the posting thread (~45k copies and ~90 ms of CPU per request for Nano 3.5). Instead the
# pull reads whole source token rows into this registered staging memory, one descriptor
# per layer plane and run of source blocks, and a GPU copy then moves the wanted heads into
# the paged cache. 0 disables staging.
_RESHARD_STAGING_BYTES = 1 << 30
_STAGING_ALIGN_BYTES = 256

# Same-width integer dtypes for byte-exact copies of any KV element type (fp8 included).
_COPY_DTYPE_BY_ELEMENT_SIZE = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def _contiguous_block_runs(src_block_ids: List[int], dst_block_ids: List[int]) -> List[BlockRun]:
    """Group block pairs into runs that are consecutive on both sides."""
    runs: List[BlockRun] = []
    for src_b, dst_b in zip(src_block_ids, dst_block_ids):
        src_b, dst_b = int(src_b), int(dst_b)
        if runs:
            last = runs[-1]
            if src_b == last.src_start + last.count and dst_b == last.dst_start + last.count:
                runs[-1] = last._replace(count=last.count + 1)
                continue
        runs.append(BlockRun(src_b, dst_b, 1))
    return runs


@functools.lru_cache(maxsize=256)
def _ssm_pull_plan(
    sources: Tuple[SSMShardLayout, ...], local: SSMShardLayout, state_kind: str
) -> Tuple[Tuple[int, Tuple[SSMReshardTransfer, ...]], ...]:
    """Coalesced ranges of one SSM state kind to read from each source rank.

    Validates that the ranges tile every local layer exactly and stay inside one
    layer slot on both sides. Layouts are static, so the result is cached.
    """
    is_conv = state_kind == "conv"

    def width(layout: SSMShardLayout) -> int:
        return layout.conv_dim_local if is_conv else layout.nheads_local

    by_rank = {source.global_rank: source for source in sources}
    transfers = [t for t in coalesced_ssm_plan(sources, (local,)) if t.is_conv == is_conv]
    for layer in range(local.num_layers):
        intervals = sorted((t.dst_lo, t.dst_hi) for t in transfers if t.dst_layer == layer)
        if not intervals or intervals[0][0] != 0 or intervals[-1][1] != width(local):
            raise ValueError(f"incomplete SSM {state_kind} coverage for layer {layer}")
        if any(a[1] != b[0] for a, b in zip(intervals, intervals[1:])):
            raise ValueError(f"non-contiguous SSM {state_kind} coverage for layer {layer}")
    for t in transfers:
        source = by_rank[t.src_rank]
        if not (
            0 <= t.src_lo < t.src_hi <= width(source)
            and 0 <= t.dst_lo < t.dst_hi <= width(local)
            and t.src_hi - t.src_lo == t.dst_hi - t.dst_lo
            and 0 <= t.src_layer < source.num_layers
            and 0 <= t.dst_layer < local.num_layers
        ):
            raise ValueError(f"SSM transfer {t} is outside a layer slot")
    ranks = sorted({t.src_rank for t in transfers})
    return tuple((rank, tuple(t for t in transfers if t.src_rank == rank)) for rank in ranks)


def _validate_ucx_transport_config(memory_buffer: torch.Tensor) -> None:
    """Configure safe UCX memory detection and reject host-only transports."""
    # Explicit registration makes the UCX memtype cache unnecessary and avoids
    # stale host classifications for reused CUDA virtual addresses.
    os.environ.setdefault("UCX_MEMTYPE_CACHE", "n")

    if memory_buffer.is_cuda:
        validate_ucx_tls_for_cuda("NIXL disaggregated inference")


def _validate_nixl_cuda_support(agent: Any, memory_buffer: torch.Tensor) -> None:
    """Reject a NIXL/UCX runtime that cannot safely register CUDA memory."""
    if not memory_buffer.is_cuda:
        return

    cuda_version = torch.version.cuda
    if cuda_version and _NIXL_VARIANT:
        expected_variant = f"nixl_cu{cuda_version.split('.', maxsplit=1)[0]}"
        if _NIXL_VARIANT.startswith("nixl_cu") and _NIXL_VARIANT != expected_variant:
            expected_package = expected_variant.replace("_", "-")
            raise RuntimeError(
                f"PyTorch uses CUDA {cuda_version}, but NIXL selected {_NIXL_VARIANT}. "
                f"Install the matching backend with `pip install {expected_package}` "
                "before starting a disaggregated worker. A mismatched NIXL backend can make "
                "UCX classify GPU buffers as host memory."
            )

    get_memory_types = getattr(agent, "get_backend_mem_types", None)
    if get_memory_types is None:
        return
    ucx_memory_types = {str(mem_type).lower() for mem_type in get_memory_types("UCX")}
    if not any("cuda" in mem_type or "vram" in mem_type for mem_type in ucx_memory_types):
        raise RuntimeError(
            "The NIXL UCX backend does not report CUDA/VRAM memory support "
            f"(reported memory types: {sorted(ucx_memory_types)}). Install a NIXL backend "
            "built for this CUDA major version, or rebuild UCX with `--with-cuda=<cuda-root>`."
        )


class _ReshardStaging:
    """Registered scratch memory that head-resharded KV pulls read into.

    Regions are handed out first fit. A region returns to the free list once the GPU
    copy reading it has run, so the next pull cannot overwrite rows not yet copied.
    """

    def __init__(self, agent: Any, device: torch.device, capacity: int):
        self.buffer = torch.empty(capacity, dtype=torch.uint8, device=device)
        self.reg_handle = agent.register_memory(self.buffer)
        self.ptr = self.buffer.data_ptr()
        self.capacity = capacity
        # Sorted, coalesced [offset, size] ranges.
        self._free: List[List[int]] = [[0, capacity]]
        # Regions whose copy is queued on the GPU, with the event that marks it done.
        self._retiring: Deque[Tuple[int, int, Optional[torch.cuda.Event]]] = deque()
        # Pulls still holding regions; polled to reclaim space when the pool is full.
        self._pulls: Deque[NixlPullHandle] = deque()

    def allocate(self, nbytes: int) -> Optional[int]:
        """Reserve ``nbytes`` and return the offset, or None if the pool cannot hold it."""
        nbytes = -(-nbytes // _STAGING_ALIGN_BYTES) * _STAGING_ALIGN_BYTES
        if nbytes > self.capacity:
            return None
        self._reclaim(wait=False)
        offset = self._take(nbytes)
        if offset is not None:
            return offset
        # Full: let settled pulls copy out now, then wait for those copies to finish.
        for pull in list(self._pulls):
            try:
                pull.poll()
            except Exception:  # noqa: BLE001 - the pull's owner sees the error on its own poll
                logger.debug("NixlTransferBackend: polling a staged pull failed", exc_info=True)
        self._prune_settled()
        self._reclaim(wait=True)
        return self._take(nbytes)

    def track(self, pull: "NixlPullHandle") -> None:
        """Remember a pull holding regions so a full pool can reclaim them."""
        self._prune_settled()
        self._pulls.append(pull)

    def _prune_settled(self) -> None:
        # Drop every settled pull, not only a settled head: one pull stuck in flight must
        # not pin every handle queued behind it.
        self._pulls = deque(pull for pull in self._pulls if not pull.done)

    def retire(self, offset: int, nbytes: int, after_copy: bool) -> Optional[torch.cuda.Event]:
        """Return a region; with ``after_copy``, only once the queued GPU copy has run.

        Returns the event that marks that copy done, or None when the region is released
        at once (or the staging memory is on the host).
        """
        event = None
        if after_copy and self.buffer.is_cuda:
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream(self.buffer.device))
        self._retiring.append((offset, nbytes, event))
        return event

    def close(self, agent: Any) -> None:
        """Deregister the staging memory."""
        try:
            agent.deregister_memory(self.reg_handle)
        except Exception:  # noqa: BLE001 - shutdown path
            logger.exception("NixlTransferBackend: staging deregister_memory failed")

    def _reclaim(self, wait: bool) -> None:
        while self._retiring:
            offset, nbytes, event = self._retiring[0]
            if event is not None:
                if wait:
                    event.synchronize()
                elif not event.query():
                    break
            self._retiring.popleft()
            self._give_back(offset, nbytes)

    def _take(self, nbytes: int) -> Optional[int]:
        for i, (offset, size) in enumerate(self._free):
            if size >= nbytes:
                if size == nbytes:
                    del self._free[i]
                else:
                    self._free[i] = [offset + nbytes, size - nbytes]
                return offset
        return None

    def _give_back(self, offset: int, nbytes: int) -> None:
        nbytes = -(-nbytes // _STAGING_ALIGN_BYTES) * _STAGING_ALIGN_BYTES
        i = 0
        while i < len(self._free) and self._free[i][0] < offset:
            i += 1
        self._free.insert(i, [offset, nbytes])
        if i + 1 < len(self._free) and offset + nbytes == self._free[i + 1][0]:
            self._free[i][1] += self._free.pop(i + 1)[1]
        if i > 0 and self._free[i - 1][0] + self._free[i - 1][1] == offset:
            self._free[i - 1][1] += self._free.pop(i)[1]


@dataclass
class _StagedScatter:
    """Copies the wanted heads of staged token rows into the paged cache.

    ``src`` views the staging region as ``[planes, staged blocks, tokens, heads, dim]``,
    already narrowed to the wanted heads; ``dst`` views the cache the same way with the
    destination's heads. ``runs`` maps staged block runs onto destination block runs.
    """

    staging: _ReshardStaging
    offset: int
    nbytes: int
    src: torch.Tensor
    dst: torch.Tensor
    runs: List[Tuple[int, int, int]]
    # Marks the queued copy done once ``run`` has queued it; None until then, and for
    # host memory.
    copy_event: Optional[torch.cuda.Event] = field(default=None, init=False)

    def run(self) -> None:
        """Queue the copy on the current stream and release the region after it."""
        try:
            for staged_b, dst_b, count in self.runs:
                self.dst[:, dst_b : dst_b + count].copy_(self.src[:, staged_b : staged_b + count])
        finally:
            # Even a copy that raised may have queued reads of the region, so it is
            # released behind whatever reached the stream.
            self.copy_event = self.staging.retire(self.offset, self.nbytes, after_copy=True)

    def discard(self) -> None:
        """Release the region of a transfer that failed or was abandoned."""
        self.staging.retire(self.offset, self.nbytes, after_copy=False)


@dataclass
class NixlPullHandle(NixlTransfers):
    """Pollable handle for one logical pull made of one or more NIXL transfers.

    Transfers settle in order and are released once each (see ``NixlTransfers``).
    """

    # Head-resharded transfers land in staging memory; these copy them into the cache
    # once every transfer has settled.
    scatters: List[_StagedScatter] = field(default_factory=list)
    # Staging regions of transfers that will never be copied out (their pull failed to
    # start); released, without copying, once every transfer here has settled.
    released: List[_StagedScatter] = field(default_factory=list)
    # Events marking the queued staged-to-cache copies done.
    copy_events: List[torch.cuda.Event] = field(default_factory=list)

    @property
    def storage_safe(self) -> bool:
        """Whether every operation has stopped accessing its buffers.

        A settled pull may still have staged-to-cache copies queued on the stream. They
        run before anything later on that stream, and ``storage_safe`` is also what tells
        the prefill side its source blocks are free, so it must not wait for them. The
        paths that go on to free the destination blocks of a pull that failed or was
        cancelled (``wait`` and a failed scatter) wait for the copies first.
        """

        return self.done

    def wait(self, poll_interval_s: float = DEFAULT_POLL_INTERVAL_S) -> None:
        """Block until every transfer settles and its queued cache copies have run.

        Raises like ``NixlTransfers.wait``. A caller that frees the destination blocks
        after this returns or raises cannot race a copy still writing them.
        """
        try:
            super().wait(poll_interval_s)
        finally:
            self._wait_for_copies()

    def _wait_for_copies(self) -> None:
        """Block until the copies queued so far have run on the GPU."""
        events, self.copy_events = self.copy_events, []
        for event in events:
            event.synchronize()

    def poll(self) -> bool:
        """Return True once every transfer has settled and its staged rows are queued
        for copying into the cache, without blocking. Raises like ``NixlTransfers.poll``."""
        try:
            settled = super().poll()
        except TimeoutError:
            # Transfers may still write their staging regions; keep them reserved.
            raise
        except RuntimeError:
            # Every transfer is terminal, but one failed: no staged row is copied.
            self._finish_staging()
            raise
        if settled:
            self._finish_staging()
            if self.error is not None:
                raise RuntimeError(self.error)
        return settled

    def _finish_staging(self) -> None:
        """Queue the copies of settled staged rows into the cache, or release them.

        Runs once every transfer has settled, before the caller sees the pull done.
        """
        if self.scatters:
            # Queued on the current stream before the request is admitted, so the forward
            # that reads these blocks runs after the copy, as with the NCCL backend. Each
            # scatter leaves the list before it runs, so a copy that raises is never
            # repeated by a later poll and no region is returned twice. A failed copy
            # fails the pull, and the remaining regions are released without copying.
            with torch.inference_mode():
                while self.scatters:
                    scatter = self.scatters.pop(0)
                    if self.failed_contexts:
                        scatter.discard()
                        continue
                    try:
                        scatter.run()
                    except Exception as exc:  # noqa: BLE001 - reported as a failed pull
                        logger.exception("NixlTransferBackend: staged KV scatter failed")
                        self.failed_contexts = (self.failed_contexts or []) + [
                            f"staged scatter: {exc}"
                        ]
                        self.error = f"NIXL transfer failed ({', '.join(self.failed_contexts)})"
                    finally:
                        if scatter.copy_event is not None:
                            self.copy_events.append(scatter.copy_event)
            if self.failed_contexts:
                # Scatters that ran before the failure queued copies into destination
                # blocks the caller is about to free. Let them land first, so a later pull
                # into those blocks is not overwritten by a stale copy.
                self._wait_for_copies()
        while self.released:
            self.released.pop().discard()


class _NixlAgentContext:
    """NIXL resources shared by the state buffers on one rank."""

    def __init__(self, agent_name: str):
        # One-sided reads require the passive peer to make transport progress.
        # A single shared progress thread avoids contention with model execution
        # while still progressing KV, convolution-state, and SSM-state transfers.
        agent_config = nixl_agent_config(enable_prog_thread=True)
        self.agent_name = agent_name
        self.agent = nixl_agent(agent_name, agent_config)
        validate_ucx_version_for_progress_thread("NIXL disaggregated inference")
        self.known_peers: Dict[str, Any] = {}
        self.ref_count = 0
        # Exported metadata snapshots the agent's registrations, and peers load
        # an agent once by name, so a later registration would be unreachable.
        self.metadata_exported = False

    def acquire(self) -> Any:
        """Retain the shared agent for one buffer registration."""
        if self.agent is None:
            raise RuntimeError("NIXL agent context is closed")
        self.ref_count += 1
        return self.agent

    def release(self) -> None:
        """Release one registration and drop the agent after the last user closes."""
        if self.ref_count <= 0:
            raise RuntimeError("NIXL agent context released without an owner")
        self.ref_count -= 1
        if self.ref_count == 0:
            self.known_peers.clear()
            self.agent = None


class NixlTransferBackend:
    """Per-buffer registration on a rank's NIXL agent.

    Per-block transfers are descriptor ranges over that registration. Peer
    metadata is exchanged by the control plane and registered lazily on first
    pull.
    """

    name = "nixl"
    is_push = False

    def __init__(
        self,
        agent_name: str,
        memory_buffer: torch.Tensor,
        expected_num_blocks: int,
        tp_size: Optional[int] = None,
        tp_rank: Optional[int] = None,
        num_kv_heads_global: Optional[int] = None,
        heads_per_partition: Optional[int] = None,
        head_dim: Optional[int] = None,
        tokens_per_block: Optional[int] = None,
        global_rank: Optional[int] = None,
        pp_size: Optional[int] = None,
        pp_rank: Optional[int] = None,
        num_layers_global: Optional[int] = None,
        layer_start: Optional[int] = None,
        layer_end: Optional[int] = None,
        ssm_layout: Optional[SSMShardLayout] = None,
        ssm_state_kind: Optional[str] = None,
        reshard_staging_bytes: int = _RESHARD_STAGING_BYTES,
        _shared_context: Optional[_NixlAgentContext] = None,
    ):
        if not _HAVE_NIXL:
            raise RuntimeError(
                "NixlTransferBackend requires the nixl Python package. Install the "
                "NIXL runtime and `pip install nixl` before launching "
                "disaggregated workers."
            )
        self._memory_buffer = memory_buffer

        # Addressing geometry shared with the other backends.
        geometry = compute_buffer_geometry(
            memory_buffer,
            expected_num_blocks,
            backend_name="NixlTransferBackend",
            tp_size=tp_size,
            tp_rank=tp_rank,
            num_kv_heads_global=num_kv_heads_global,
            heads_per_partition=heads_per_partition,
            head_dim=head_dim,
            tokens_per_block=tokens_per_block,
            global_rank=global_rank,
            pp_size=pp_size,
            pp_rank=pp_rank,
            num_layers_global=num_layers_global,
            layer_start=layer_start,
            layer_end=layer_end,
            ssm_layout=ssm_layout,
            ssm_state_kind=ssm_state_kind,
        )
        self._geometry = geometry
        shape = list(memory_buffer.shape)
        self._buf_ptr = geometry.buf_ptr
        self._element_size = geometry.element_size
        self._device_id = geometry.device_id
        self._outer_stride_bytes = geometry.outer_stride_bytes
        self._num_outer = geometry.num_outer
        self._bytes_per_slice = geometry.bytes_per_slice
        self._blocks_axis = geometry.blocks_axis
        self._num_blocks = geometry.num_blocks
        self._heads_per_partition = geometry.heads_per_partition
        self._head_dim = geometry.head_dim
        self._tokens_per_block = geometry.tokens_per_block
        self._layout = geometry.layout
        self._ssm_layout = ssm_layout
        self._ssm_state_kind = ssm_state_kind
        # Allocated on the first head-resharded pull, so matched layouts never pay for it.
        # It is only a local READ destination, so registering it after export_meta() is
        # fine: peers never address it.
        self._reshard_staging_bytes = reshard_staging_bytes
        self._staging: Optional[_ReshardStaging] = None
        self._staging_unavailable = reshard_staging_bytes <= 0
        self._warned_staging_full = False

        _validate_ucx_transport_config(memory_buffer)
        if _shared_context is None:
            _shared_context = _NixlAgentContext(agent_name)
        self._agent_context = _shared_context
        self._agent = _shared_context.acquire()
        try:
            _validate_nixl_cuda_support(self._agent, memory_buffer)
            self._reg_handle = self._agent.register_memory(memory_buffer)
        except Exception:
            self._agent = None
            self._agent_context = None
            _shared_context.release()
            raise

        # Peer agent_name -> id returned by add_remote_agent.
        self._known_peers = _shared_context.known_peers

        logger.info(
            "NixlTransferBackend[%s] registered %d-block buffer "
            "(blocks_axis=%d, %d outer-slices/block × %d bytes/slice = "
            "%d bytes/block, device=%d, shape=%s)",
            agent_name,
            self._num_blocks,
            self._blocks_axis,
            self._num_outer,
            self._bytes_per_slice,
            self._num_outer * self._bytes_per_slice,
            self._device_id,
            shape,
        )

    def new_registered_buffer(self, **kwargs) -> "NixlTransferBackend":
        """Register another state buffer on this backend's NIXL agent."""

        if self._agent_context is None:
            raise RuntimeError("cannot register a buffer on a closed NIXL backend")
        if self._agent_context.metadata_exported:
            raise RuntimeError(
                f"NIXL agent {self._agent_context.agent_name!r} already exported its metadata; "
                "register every state buffer before calling export_meta()"
            )
        return type(self)(_shared_context=self._agent_context, **kwargs)

    def export_meta(self) -> Dict[str, Any]:
        """Return JSON/msgpack-safe metadata for shipping to a decode peer.

        Layout fields describe the scatter-gather address ranges needed to pull
        source blocks into decode-owned blocks.
        """
        agent_metadata = self._agent.get_agent_metadata()
        self._agent_context.metadata_exported = True
        meta = {
            "agent_name": self._agent_context.agent_name,
            "agent_metadata_b64": base64.b64encode(agent_metadata).decode("ascii"),
            "base_addr": self._buf_ptr,
            "outer_stride_bytes": self._outer_stride_bytes,
            "device_id": self._device_id,
            "num_outer": self._num_outer,
            "bytes_per_slice": self._bytes_per_slice,
            "blocks_axis": self._blocks_axis,
            "num_blocks": self._num_blocks,
            "heads_per_partition": self._heads_per_partition,
            "head_dim": self._head_dim,
            "tokens_per_block": self._tokens_per_block,
            "element_size": self._element_size,
        }
        if self._layout is not None:
            layer_start, layer_end = self._layout.layer_range()
            meta.update(
                {
                    "global_rank": self._layout.global_rank,
                    "tp_size": self._layout.tp_size,
                    "tp_rank": self._layout.tp_rank,
                    "pp_size": self._layout.pp_size,
                    "pp_rank": self._layout.pp_rank,
                    "num_layers_global": self._layout.num_layers,
                    "num_kv_heads_global": self._layout.num_heads,
                    "layer_start": layer_start,
                    "layer_end": layer_end,
                }
            )
        if self._ssm_layout is not None:
            meta["ssm_layout"] = asdict(self._ssm_layout)
        return meta

    def _ensure_peer_registered(self, peer_meta: Dict[str, Any]) -> str:
        """Register the peer with NIXL on first use; return its agent id."""
        peer_name = peer_meta["agent_name"]
        existing = self._known_peers.get(peer_name)
        if existing is not None:
            return existing
        metadata_b64 = peer_meta.get("agent_metadata_b64")
        if not metadata_b64:
            raise ValueError(f"peer_meta for {peer_name!r} is missing agent_metadata_b64")
        peer_id = self._agent.add_remote_agent(base64.b64decode(metadata_b64))
        resolved = peer_id if peer_id else peer_name
        self._known_peers[peer_name] = resolved
        logger.info(
            "NixlTransferBackend[%s] registered peer %s", self._agent_context.agent_name, peer_name
        )
        return resolved

    def _validate_peer(
        self,
        meta: Dict[str, Any],
        src_block_ids: List[int],
        dst_block_ids: List[int],
        *,
        matched_layout: bool = False,
    ) -> None:
        """Validate block mappings and physical transfer compatibility."""

        if len(src_block_ids) != len(dst_block_ids):
            raise ValueError(
                f"source/destination block_id length mismatch for peer "
                f"{meta.get('agent_name')!r}: {len(src_block_ids)} vs {len(dst_block_ids)}"
            )
        for block in src_block_ids:
            if not 0 <= block < int(meta["num_blocks"]):
                raise ValueError(f"source block {block} is outside pool [0, {meta['num_blocks']})")
        for block in dst_block_ids:
            if not 0 <= block < self._num_blocks:
                raise ValueError(
                    f"destination block {block} is outside pool [0, {self._num_blocks})"
                )

        local = {
            "head_dim": self._head_dim,
            "tokens_per_block": self._tokens_per_block,
            "element_size": self._element_size,
            "num_outer": self._num_outer,
            "bytes_per_slice": self._bytes_per_slice,
            "blocks_axis": self._blocks_axis,
            "heads_per_partition": self._heads_per_partition,
        }
        fields = ["head_dim", "tokens_per_block", "element_size"]
        if matched_layout:
            fields.extend(["num_outer", "bytes_per_slice", "blocks_axis", "heads_per_partition"])
        mismatches = [
            f"{field}: peer={meta.get(field)} local={local[field]}"
            for field in fields
            if meta.get(field) is not None
            and local[field] is not None
            and meta.get(field) != local[field]
        ]
        if mismatches:
            kind = "matched-layout" if matched_layout else "transfer"
            raise ValueError(f"{kind} geometry mismatch: {', '.join(mismatches)}")

    @staticmethod
    def _kv_layout_from_meta(meta: Dict[str, Any]) -> KVShardLayout:
        """Reconstruct a main-planner KV layout from peer wire metadata."""

        keys = (
            "global_rank",
            "tp_size",
            "tp_rank",
            "pp_size",
            "pp_rank",
            "num_layers_global",
            "num_kv_heads_global",
            "layer_start",
            "layer_end",
        )
        missing = [key for key in keys if meta.get(key) is None]
        if missing:
            raise ValueError(f"peer metadata missing KV layout fields: {missing}")
        return KVShardLayout(
            num_layers=int(meta["num_layers_global"]),
            num_heads=int(meta["num_kv_heads_global"]),
            tp_size=int(meta["tp_size"]),
            tp_rank=int(meta["tp_rank"]),
            pp_size=int(meta["pp_size"]),
            pp_rank=int(meta["pp_rank"]),
            global_rank=int(meta["global_rank"]),
            layer_start=int(meta["layer_start"]),
            num_local_layers=int(meta["layer_end"]) - int(meta["layer_start"]),
        )

    def begin_pull_blocks(
        self, peer_meta: Any, src_block_ids: List[int], dst_block_ids: List[int]
    ) -> NixlPullHandle:
        """Submit a pull and return a handle that can be polled later."""
        if not isinstance(peer_meta, dict) or "pp_metas" not in peer_meta:
            if not src_block_ids and not dst_block_ids:
                return NixlPullHandle(
                    agent=self._agent,
                    xfers=[],
                    contexts=[],
                    submitted_at=time.perf_counter(),
                    done=True,
                )

        xfers: List[Any] = []
        contexts: List[str] = []
        scatters: List[_StagedScatter] = []
        submitted_at = time.perf_counter()
        try:
            if self._ssm_layout is not None:
                state_kind = self._ssm_state_kind
                assert state_kind is not None
                width = (
                    self._ssm_layout.conv_dim_local
                    if state_kind == "conv"
                    else self._ssm_layout.nheads_local
                )
                if (
                    self._heads_per_partition != width
                    or self._num_outer != self._ssm_layout.num_layers
                    or self._blocks_axis != 1
                ):
                    raise ValueError(f"local {state_kind} geometry does not match its SSM layout")

                sources = []
                peers_by_rank = {}
                for meta, blocks in transfer_peer_records(peer_meta, src_block_ids):
                    raw_layout = meta.get("ssm_layout")
                    if not isinstance(raw_layout, dict):
                        raise ValueError("peer metadata is missing ssm_layout")
                    layout = SSMShardLayout(**raw_layout)
                    self._validate_peer(meta, blocks, dst_block_ids)
                    peer_width = (
                        layout.conv_dim_local if state_kind == "conv" else layout.nheads_local
                    )
                    if (
                        meta.get("heads_per_partition") != peer_width
                        or int(meta["num_outer"]) != layout.num_layers
                        or int(meta["blocks_axis"]) != 1
                    ):
                        raise ValueError(
                            f"peer {state_kind} geometry does not match its SSM layout"
                        )
                    if layout.global_rank in peers_by_rank:
                        raise ValueError(
                            f"duplicate source global_rank={layout.global_rank} " "in SSM metadata"
                        )
                    sources.append(layout)
                    peers_by_rank[layout.global_rank] = (meta, blocks)
                if not sources:
                    raise ValueError("SSM handoff contains no source peer metadata")

                # One NIXL request per source peer carrying all of its ranges: per-request
                # setup and completion polling cost far more than a descriptor.
                for src_rank, transfers in _ssm_pull_plan(
                    tuple(sources), self._ssm_layout, state_kind
                ):
                    meta, blocks = peers_by_rank[src_rank]
                    xfer, ctx = self._begin_ssm_transfer(meta, blocks, dst_block_ids, transfers)
                    xfers.append(xfer)
                    contexts.append(ctx)
            elif self._layout is not None:
                sources = []
                peers_by_rank = {}
                for meta, blocks in transfer_peer_records(peer_meta, src_block_ids):
                    layout = self._kv_layout_from_meta(meta)
                    self._validate_peer(meta, blocks, dst_block_ids)
                    if meta.get("heads_per_partition") != layout.local_num_heads():
                        raise ValueError("peer heads_per_partition does not match its KV layout")
                    # A pipeline stage without KV-cache layers owns no layer and sources no
                    # transfer, though its buffer keeps one placeholder plane.
                    peer_num_layers = layout.local_num_layers()
                    if peer_num_layers and int(meta["num_outer"]) % peer_num_layers:
                        raise ValueError("peer num_outer is not divisible by its local layer count")
                    if layout.global_rank in peers_by_rank:
                        raise ValueError(
                            f"duplicate source global_rank={layout.global_rank} in KV metadata"
                        )
                    sources.append(layout)
                    peers_by_rank[layout.global_rank] = (meta, blocks, layout)
                if not sources:
                    raise ValueError("KV handoff contains no source peer metadata")

                # A destination stage without KV-cache layers receives no transfer.
                local_num_layers = self._layout.local_num_layers()
                local_planes = self._num_outer // local_num_layers if local_num_layers else 0
                for transfer in plan_kv_reshard(sources, [self._layout]):
                    meta, blocks, source_layout = peers_by_rank[transfer.src_rank]
                    source_planes = int(meta["num_outer"]) // source_layout.local_num_layers()
                    if source_planes != local_planes:
                        raise ValueError(
                            f"outer-plane mismatch peer={source_planes} local={local_planes}"
                        )

                    src_layers = transfer.src_layer_slice(source_layout)
                    dst_layers = transfer.dst_layer_slice(self._layout)
                    src_heads = transfer.src_head_slice(source_layout)
                    dst_heads = transfer.dst_head_slice(self._layout)
                    layer_count = src_layers.stop - src_layers.start
                    head_count = src_heads.stop - src_heads.start
                    full_heads = (
                        src_heads.start == 0
                        and src_heads.stop == source_layout.local_num_heads()
                        and dst_heads.start == 0
                        and dst_heads.stop == self._layout.local_num_heads()
                        and int(meta["bytes_per_slice"]) == self._bytes_per_slice
                    )
                    full_layers = (
                        src_layers.start == 0
                        and src_layers.stop == source_layout.local_num_layers()
                        and dst_layers.start == 0
                        and dst_layers.stop == self._layout.local_num_layers()
                    )
                    if full_heads and full_layers:
                        xfer, ctx = self._begin_transfer(
                            meta, blocks, dst_block_ids, 0, 0, self._num_outer
                        )
                        xfers.append(xfer)
                        contexts.append(ctx)
                        continue
                    if not full_heads and (int(meta["blocks_axis"]) != 2 or self._blocks_axis != 2):
                        raise NotImplementedError(
                            "KV head resharding requires the [2, L, B, T, H, d] layout"
                        )

                    for plane in range(local_planes):
                        src_o_start = plane * source_layout.local_num_layers() + src_layers.start
                        dst_o_start = plane * self._layout.local_num_layers() + dst_layers.start
                        staged = None
                        if not full_heads:
                            staged = self._begin_staged_reshard(
                                meta,
                                blocks,
                                dst_block_ids,
                                src_o_start,
                                dst_o_start,
                                layer_count,
                                src_heads.start,
                                dst_heads.start,
                                head_count,
                            )
                        if staged is not None:
                            xfer, ctx, scatter = staged
                            scatters.append(scatter)
                        else:
                            xfer, ctx = self._begin_transfer(
                                meta,
                                blocks,
                                dst_block_ids,
                                src_o_start,
                                dst_o_start,
                                layer_count,
                                0 if full_heads else src_heads.start,
                                0 if full_heads else dst_heads.start,
                                0 if full_heads else head_count,
                            )
                        xfers.append(xfer)
                        contexts.append(ctx)
            else:
                records = transfer_peer_records(peer_meta, src_block_ids)
                if len(records) != 1:
                    raise ValueError("matched-layout transfer requires exactly one source peer")
                meta, blocks = records[0]
                self._validate_peer(meta, blocks, dst_block_ids, matched_layout=True)
                xfer, ctx = self._begin_transfer(meta, blocks, dst_block_ids, 0, 0, self._num_outer)
                xfers.append(xfer)
                contexts.append(ctx)
        except Exception as exc:
            storage_safe = not isinstance(exc, TransferStartError) or exc.storage_safe
            unsafe_cleanup = None
            cleanup = None
            if xfers:
                cleanup = NixlPullHandle(
                    agent=self._agent, xfers=xfers, contexts=contexts, submitted_at=submitted_at
                )
                try:
                    cleanup.wait()
                except TimeoutError:
                    # Tell the owner not to recycle the destination storage while
                    # an already-submitted transfer may still write to it.
                    storage_safe = False
                    unsafe_cleanup = cleanup
                except Exception:
                    # Transfer errors are reported only after every submitted
                    # transfer has reached a terminal state.
                    pass
            if cleanup is not None and not cleanup.done:
                # A submitted transfer may still write its staging region (wait() timed out,
                # or raised before proving every transfer terminal): free the regions once
                # the transfers settle.
                self._release_after(cleanup, scatters)
            else:
                # Every submitted transfer is terminal, so no staging region is still written.
                for scatter in scatters:
                    scatter.discard()
            if isinstance(exc, TransferStartError):
                if unsafe_cleanup is not None:
                    exc.resources = (unsafe_cleanup, exc.resources)
                    exc.cleanup_handles.append(unsafe_cleanup)
                raise
            if not storage_safe:
                raise TransferStartError(
                    str(exc),
                    storage_safe=False,
                    resources=unsafe_cleanup,
                    cleanup_handles=[unsafe_cleanup],
                ) from exc
            raise
        handle = NixlPullHandle(
            agent=self._agent,
            xfers=xfers,
            contexts=contexts,
            submitted_at=submitted_at,
            scatters=scatters,
        )
        if scatters:
            self._staging.track(handle)
        return handle

    def _reshard_staging(self) -> Optional[_ReshardStaging]:
        """Return the staging pool, allocating and registering it on first use."""
        if self._staging is None and not self._staging_unavailable:
            try:
                self._staging = _ReshardStaging(
                    self._agent, self._memory_buffer.device, self._reshard_staging_bytes
                )
                logger.info(
                    "NixlTransferBackend[%s] registered %d-byte KV reshard staging buffer",
                    self._agent_context.agent_name,
                    self._reshard_staging_bytes,
                )
            except Exception:  # noqa: BLE001 - per-token descriptors still work
                logger.exception(
                    "NixlTransferBackend: cannot allocate KV reshard staging; "
                    "head-resharded pulls fall back to one descriptor per token"
                )
                self._staging_unavailable = True
        return self._staging

    def _begin_staged_reshard(
        self,
        peer_meta: Dict[str, Any],
        src_block_ids: List[int],
        dst_block_ids: List[int],
        src_o_start: int,
        dst_o_start: int,
        n_outer: int,
        src_h0: int,
        dst_h0: int,
        n_heads: int,
    ) -> Optional[tuple[Any, str, _StagedScatter]]:
        """Pull whole source token rows into staging; return None to use per-token descriptors.

        Staging holds ``[n_outer, len(src_block_ids)]`` source slices, so each layer plane
        and run of consecutive source blocks is one descriptor. The returned scatter copies
        heads ``[src_h0, src_h0 + n_heads)`` of every staged token into heads
        ``[dst_h0, dst_h0 + n_heads)`` of the destination blocks.
        """
        pm = peer_meta
        copy_dtype = _COPY_DTYPE_BY_ELEMENT_SIZE.get(self._element_size)
        if copy_dtype is None:
            return None
        peer_heads = int(pm["heads_per_partition"])
        if not (
            0 <= src_h0
            and src_h0 + n_heads <= peer_heads
            and 0 <= dst_h0
            and dst_h0 + n_heads <= self._heads_per_partition
        ):
            # Slicing would silently clamp the head range and copy the wrong heads.
            raise ValueError(
                f"KV head range out of bounds: source heads [{src_h0}, {src_h0 + n_heads}) of "
                f"{peer_heads}, destination heads [{dst_h0}, {dst_h0 + n_heads}) of "
                f"{self._heads_per_partition}"
            )
        T, d = self._tokens_per_block, self._head_dim
        peer_bps = int(pm["bytes_per_slice"])
        if peer_bps != T * peer_heads * d * self._element_size or (
            self._bytes_per_slice != T * self._heads_per_partition * d * self._element_size
        ):
            return None
        staging = self._reshard_staging()
        if staging is None:
            return None
        n_blocks = len(src_block_ids)
        nbytes = n_outer * n_blocks * peer_bps
        offset = staging.allocate(nbytes)
        if offset is None:
            if not self._warned_staging_full:
                logger.warning(
                    "NixlTransferBackend: KV reshard staging (%d bytes) cannot hold a %d-byte "
                    "pull; using one descriptor per token until space frees up",
                    staging.capacity,
                    nbytes,
                )
                self._warned_staging_full = True
            return None

        try:
            peer_id = self._ensure_peer_registered(pm)
            peer_base, peer_device_id = pm["base_addr"], pm.get("device_id", 0)
            peer_os = pm["outer_stride_bytes"]
            staging_base = staging.ptr + offset
            src_tuples: List[Any] = []
            dst_tuples: List[Any] = []
            staged_ids = list(range(n_blocks))
            for src_b, staged_b, count in _contiguous_block_runs(src_block_ids, staged_ids):
                for i in range(n_outer):
                    src_tuples.append(
                        (
                            peer_base + (src_o_start + i) * peer_os + src_b * peer_bps,
                            count * peer_bps,
                            peer_device_id,
                        )
                    )
                    dst_tuples.append(
                        (
                            staging_base + (i * n_blocks + staged_b) * peer_bps,
                            count * peer_bps,
                            self._device_id,
                        )
                    )

            elem = self._element_size
            src = (
                staging.buffer[offset : offset + nbytes]
                .view(copy_dtype)
                .view(n_outer, n_blocks, T, peer_heads, d)[:, :, :, src_h0 : src_h0 + n_heads]
            )
            cache = self._memory_buffer.view(copy_dtype)
            cache = cache.as_strided(
                (self._num_outer, self._num_blocks, T, self._heads_per_partition, d),
                (
                    self._outer_stride_bytes // elem,
                    self._bytes_per_slice // elem,
                    self._heads_per_partition * d,
                    d,
                    1,
                ),
                (self._buf_ptr - cache.untyped_storage().data_ptr()) // elem,
            )
            dst = cache[dst_o_start : dst_o_start + n_outer, :, :, dst_h0 : dst_h0 + n_heads]
            scatter = _StagedScatter(
                staging=staging,
                offset=offset,
                nbytes=nbytes,
                src=src,
                dst=dst,
                runs=_contiguous_block_runs(staged_ids, dst_block_ids),
            )
        except Exception:
            # Nothing was submitted, so the region goes straight back.
            staging.retire(offset, nbytes, after_copy=False)
            raise
        ctx = (
            f"staged reshard peer={peer_id} outer[{src_o_start}:+{n_outer}] "
            f"heads[{src_h0}:+{n_heads}] blocks={n_blocks}"
        )
        try:
            xfer, ctx = self._submit_read(peer_id, src_tuples, dst_tuples, ctx)
        except TransferStartError as exc:
            if exc.storage_safe:
                scatter.discard()
            elif exc.cleanup_handles:
                # The transport may have accepted the READ, so the region is freed only
                # once the transfer settles.
                self._release_after(exc.cleanup_handles[0], [scatter])
            else:
                logger.error(
                    "NixlTransferBackend: leaking %d bytes of KV reshard staging after a "
                    "failed transfer start with no cleanup handle",
                    nbytes,
                )
            raise
        except Exception:
            scatter.discard()
            raise
        return xfer, ctx, scatter

    def _release_after(self, handle: NixlPullHandle, scatters: List[_StagedScatter]) -> None:
        """Free ``scatters``' staging regions, without copying, once ``handle`` settles."""
        if not scatters:
            return
        handle.released.extend(scatters)
        # Tracked so a full pool polls the handle and reclaims the regions.
        scatters[0].staging.track(handle)

    def _begin_transfer(
        self,
        peer_meta: Dict[str, Any],
        src_block_ids: List[int],
        dst_block_ids: List[int],
        src_o_start: int,
        dst_o_start: int,
        n_outer: int,
        src_h0: int = 0,
        dst_h0: int = 0,
        n_heads: int = 0,
    ) -> tuple[Any, str]:
        """Submit one full-slice or head-fragment NIXL transfer."""
        pm = peer_meta
        peer_base = pm["base_addr"]
        peer_device_id = pm.get("device_id", 0)
        peer_bps = pm["bytes_per_slice"]
        peer_os = pm["outer_stride_bytes"]
        peer_id = self._ensure_peer_registered(pm)

        bps = self._bytes_per_slice
        local_os = self._outer_stride_bytes

        src_tuples: List[Any] = []
        dst_tuples: List[Any] = []

        if n_heads == 0:
            # One descriptor per outer slice and run of blocks: within an outer slice,
            # consecutive blocks are adjacent, so consecutive source blocks read into
            # consecutive destination blocks are one contiguous range on each side.
            # Fewer, larger descriptors cut per-descriptor transport cost (UCX cuda_ipc
            # issues one copy per descriptor).
            if peer_bps == bps:
                runs = _contiguous_block_runs(src_block_ids, dst_block_ids)
            else:
                runs = [BlockRun(int(s), int(d), 1) for s, d in zip(src_block_ids, dst_block_ids)]
            for run in runs:
                for i in range(n_outer):
                    src_o = src_o_start + i
                    dst_o = dst_o_start + i
                    src_tuples.append(
                        (
                            peer_base + src_o * peer_os + run.src_start * peer_bps,
                            run.count * peer_bps,
                            peer_device_id,
                        )
                    )
                    dst_tuples.append(
                        (
                            self._buf_ptr + dst_o * local_os + run.dst_start * bps,
                            run.count * bps,
                            self._device_id,
                        )
                    )
            ctx = (
                f"matched peer={peer_id} outer[{src_o_start}:+{n_outer}] "
                f"blocks={len(src_block_ids)}"
            )
        else:
            # Head sub-range copy: one descriptor per token.
            assert self._head_dim is not None
            assert self._heads_per_partition is not None
            assert self._tokens_per_block is not None
            d_bytes = self._head_dim * self._element_size
            local_token_stride = self._heads_per_partition * d_bytes
            peer_token_stride = pm["heads_per_partition"] * d_bytes
            T = self._tokens_per_block
            frag_bytes = n_heads * d_bytes
            src_h_off = src_h0 * d_bytes
            dst_h_off = dst_h0 * d_bytes

            for src_b, dst_b in zip(src_block_ids, dst_block_ids):
                for i in range(n_outer):
                    src_o = src_o_start + i
                    dst_o = dst_o_start + i
                    src_slice = peer_base + src_o * peer_os + src_b * peer_bps + src_h_off
                    dst_slice = self._buf_ptr + dst_o * local_os + dst_b * bps + dst_h_off
                    for t in range(T):
                        src_tuples.append(
                            (src_slice + t * peer_token_stride, frag_bytes, peer_device_id)
                        )
                        dst_tuples.append(
                            (dst_slice + t * local_token_stride, frag_bytes, self._device_id)
                        )
            ctx = (
                f"reshard peer={peer_id} outer[{src_o_start}:+{n_outer}] "
                f"heads[{src_h0}:+{n_heads}] blocks={len(src_block_ids)}"
            )

        return self._submit_read(peer_id, src_tuples, dst_tuples, ctx)

    def _begin_ssm_transfer(
        self,
        peer_meta: Dict[str, Any],
        src_slots: List[int],
        dst_slots: List[int],
        transfers: Tuple[SSMReshardTransfer, ...],
    ) -> tuple[Any, str]:
        """Submit one NIXL READ for every (layer, channel range, slot) from one peer.

        Each transfer is a channel (conv) or head (recurrent) range of one layer's
        slot (checked by ``_ssm_pull_plan``); a slot's per-layer state is contiguous,
        so each range is one descriptor.
        """
        pm = peer_meta
        peer_id = self._ensure_peer_registered(pm)
        # _validate_peer checked that both sides have the same row (head_dim) size.
        unit = self._head_dim * self._element_size
        peer_base, peer_device_id = pm["base_addr"], pm.get("device_id", 0)
        peer_os, peer_bps = pm["outer_stride_bytes"], pm["bytes_per_slice"]
        src_tuples: List[Any] = []
        dst_tuples: List[Any] = []
        for src_slot, dst_slot in zip(src_slots, dst_slots):
            for t in transfers:
                nbytes = (t.src_hi - t.src_lo) * unit
                src_tuples.append(
                    (
                        peer_base
                        + t.src_layer * peer_os
                        + int(src_slot) * peer_bps
                        + t.src_lo * unit,
                        nbytes,
                        peer_device_id,
                    )
                )
                dst_tuples.append(
                    (
                        self._buf_ptr
                        + t.dst_layer * self._outer_stride_bytes
                        + int(dst_slot) * self._bytes_per_slice
                        + t.dst_lo * unit,
                        nbytes,
                        self._device_id,
                    )
                )
        ctx = (
            f"ssm {self._ssm_state_kind} peer={peer_id} ranges={len(transfers)} "
            f"slots={len(dst_slots)}"
        )
        return self._submit_read(peer_id, src_tuples, dst_tuples, ctx)

    def _submit_read(
        self, peer_id: str, src_tuples: List[Any], dst_tuples: List[Any], ctx: str
    ) -> tuple[Any, str]:
        """Post one NIXL READ request (remote ``src_tuples`` into local ``dst_tuples``)."""
        src_descs = self._agent.get_xfer_descs(src_tuples, mem_type="VRAM")
        dst_descs = self._agent.get_xfer_descs(dst_tuples, mem_type="VRAM")
        # READ pulls remote -> local. Signature is (op, local, remote, peer).
        xfer = self._agent.initialize_xfer("READ", dst_descs, src_descs, peer_id)
        try:
            post_xfer(self._agent, xfer, ctx)
        except Exception as exc:
            # The transport may have accepted the operation before surfacing an
            # error, so its destination cannot be proven safe for immediate reuse.
            cleanup = NixlPullHandle(
                agent=self._agent, xfers=[xfer], contexts=[ctx], submitted_at=time.perf_counter()
            )
            raise TransferStartError(
                str(exc),
                storage_safe=False,
                resources=(xfer, src_descs, dst_descs),
                cleanup_handles=[cleanup],
            ) from exc
        return xfer, ctx

    def close(self) -> None:
        """Release this buffer registration and its reference to the shared agent."""
        if self._agent is None:
            return
        agent = self._agent
        agent_context = self._agent_context
        if self._staging is not None:
            self._staging.close(agent)
            self._staging = None
        try:
            agent.deregister_memory(self._reg_handle)
        except Exception:  # noqa: BLE001 - shutdown path
            logger.exception("NixlTransferBackend: deregister_memory failed")
        finally:
            self._agent = None
            self._agent_context = None
            self._known_peers = {}
            self._reg_handle = None
            agent_context.release()
