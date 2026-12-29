# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Early integer DSA selector exchange on adjacent stages of the split-depth ring."""

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from weakref import WeakKeyDictionary

import torch
import torch.distributed as dist

from megatron.core.pipeline_parallel.schedules import get_schedule_table
from megatron.core.transformer.loop.shifted_heads_p2p import ShiftedHeadsCommunicator

_ACTIVE = ContextVar("ring_selector_link", default=None)
_PAIR_GROUPS = WeakKeyDictionary()


def current_ring_selector_link():
    """The original forward's side channel, absent on checkpoint replays."""
    return _ACTIVE.get()


def selector_edges(config, offset, length, role):
    """One-based producer ordinals needed across either boundary of this chunk."""
    from megatron.core.transformer.experimental_attention_variant.dsa import (
        source_dsa_compute_layer,
    )

    first, last = (offset + 1) // 2 + 1, (offset + length + 1) // 2
    if first > last:
        return None, None
    coda_start = (config.num_layers - config.loop_coda_sublayers) // 2 + 1
    if role == "core":
        start, end = config.loop_prelude_sublayers // 2 + 1, coda_start - 1
    elif role == "coda":
        start, end = coda_start, config.num_layers // 2
    else:
        raise ValueError(f"Unsupported ring selector role {role}")

    def source(block):
        return source_dsa_compute_layer(block, start, config.dsa_indexer_topk_freq)

    incoming = source(first) if source(first) != first else None
    outgoing = source(last + 1) if last < end and source(last + 1) <= last else None
    if outgoing is not None and outgoing < first:
        raise ValueError(f"A {role} selector sharing group may cross only one pipeline edge")
    return incoming, outgoing


def initialize_ring_pairs(pp):
    """Create the same ordered list of stage-pair groups on the entire training world.

    Adjacent pairs overlap. With local-synchronization group creation the membership-
    dependent creation count can differ between peers, yielding different NCCL/Gloo
    rendezvous keys. Enumerating actual PP lanes also supports noncontiguous ranks.
    """
    if pp in _PAIR_GROUPS:
        return
    lane = tuple(dist.get_process_group_ranks(pp))
    lanes = [None] * dist.get_world_size()
    dist.all_gather_object(lanes, lane)
    unique = sorted(set(lanes))
    if sorted(rank for group in unique for rank in group) != list(range(dist.get_world_size())):
        raise ValueError("Split ring requires disjoint pipeline lanes covering the training world")
    rank = dist.get_rank()
    backend = dist.get_backend(pp)
    cache = {}
    for group in unique:
        for left, (src, dst) in enumerate(zip(group, group[1:])):
            pair = dist.new_group(ranks=[src, dst], backend=backend)
            if rank in (src, dst):
                cache[left] = pair
    # Bootstrap before any vertex captures its first NCCL operation. At this point
    # all groups are registered in the same order; bring up neighbors from left to right.
    device = torch.device("cuda", torch.cuda.current_device()) if backend == "nccl" else "cpu"
    for pair in cache.values():
        dist.all_reduce(torch.zeros(1, dtype=torch.int32, device=device), group=pair)
    _PAIR_GROUPS[pp] = cache


def get_ring_pair(pp, left):
    """Look up an initialized lane-local pair without creating communicators at run time."""
    return _PAIR_GROUPS[pp][left]


class _Endpoints:
    def __init__(self, pp, config, decoder, include_mtp, role="coda"):
        stage = pp.rank()
        self.role = role
        self.incoming, self.outgoing = selector_edges(
            config, decoder.loop_ring.offset, getattr(decoder.loop_ring.local, role), role
        )
        self.mtp_out = include_mtp and stage == pp.size() - 2
        mtp_in = include_mtp and stage == pp.size() - 1
        self.width = config.dsa_indexer_topk
        self.recv_pair = self.send_pair = None
        if self.incoming is not None or mtp_in:
            self.recv_pair = get_ring_pair(pp, stage - 1)
            self.prev = dist.get_global_rank(pp, stage - 1)
        if self.outgoing is not None or self.mtp_out:
            self.send_pair = get_ring_pair(pp, stage)
            self.next = dist.get_global_rank(pp, stage + 1)


class SelectorLink:
    """One immutable publication and at most one incoming packet for this visit."""

    def __init__(self, endpoints, *, prewarm=False):
        self.prewarm = prewarm
        self.ends = endpoints
        self.receive = self.send = None
        self.consumed = False

    @contextmanager
    def bind(self):
        """Make this selector link available to the current pipeline task."""
        token = _ACTIVE.set(self)
        try:
            yield self
        finally:
            _ACTIVE.reset(token)

    def prepost(self, batch, rows, device):
        """Allocate and post the receive buffer for the next selector payload."""
        if self.receive is not None:
            raise RuntimeError("Duplicate ring selector receive")
        n = batch * rows
        packet = torch.empty(n * (self.ends.width + 1), device=device, dtype=torch.int32)
        op = dist.P2POp(dist.irecv, packet, self.ends.prev, self.ends.recv_pair)
        self.receive = (dist.batch_isend_irecv([op]), packet, batch, rows)

    def consume(self):
        """Return the received indices and lengths after the producer completes."""
        if self.consumed or self.receive is None:
            raise RuntimeError("Ring selector receive was not posted exactly once for this visit")
        requests, packet, batch, rows = self.receive
        for req in requests:
            req.wait()
        self.consumed = True
        self.receive = None
        width = self.ends.width
        return packet[: -batch * rows].view(batch, rows, width), packet[-batch * rows :].view(
            batch, rows
        )

    def publish(self, indices, lengths, *, skv, fused):
        """Export this visit's payload for its later consumer."""
        if self.send is not None or self.ends.send_pair is None:
            raise RuntimeError("Unexpected or duplicate selector publication")
        if lengths is None:
            if fused:
                # Match FlashMLA's ordinary handling of absent lengths (compact and sort).
                from ..experimental_attention_variant.dsa_cudnn_kernels import (
                    _prepare_attention_topk_indices,
                )

                indices, lengths = _prepare_attention_topk_indices(indices, skv)
            else:
                lengths = (indices >= 0).sum(dim=-1, dtype=torch.int32)
        if indices.ndim != 3 or lengths.shape != indices.shape[:2]:
            raise ValueError(
                f"Invalid ring selector shape {indices.shape}, lengths {lengths.shape}"
            )
        width = self.ends.width
        if indices.size(-1) > width:
            raise ValueError(f"Selector width {indices.size(-1)} exceeds the configured {width}")
        if indices.size(-1) < width:
            indices = torch.nn.functional.pad(indices, (0, width - indices.size(-1)), value=-1)
        # Freeze the publication before the producer's own sparse kernel uses the indices.
        packet = torch.cat((indices.reshape(-1), lengths.reshape(-1))).to(torch.int32)
        op = dist.P2POp(dist.isend, packet, self.ends.next, self.ends.send_pair)
        self.send = (dist.batch_isend_irecv([op]), packet)

    def finish_send(self):
        """Wait for the send before releasing the selector storage."""
        if self.send is not None:
            for req in self.send[0]:
                req.wait()
            self.send = None


class RingSelectorCommunicator(ShiftedHeadsCommunicator):
    """Prepost each selector receive alongside, and before waiting for, its hidden state."""

    def __init__(self, pp_group, config, num_microbatches, *, core, coda):
        super().__init__(pp_group, config, num_microbatches)
        views = config.virtual_pipeline_model_parallel_size
        self._links = {}
        # Later visits read the first-core selection from each consumer's sparse bank.
        for view, decoder, role in ((1, core, "core"), (views - 1, coda, "coda")):
            ends = _Endpoints(pp_group, config, decoder, include_mtp=role == "coda", role=role)
            if ends.recv_pair is not None or ends.send_pair is not None:
                self._links[view] = [SelectorLink(ends) for _ in range(num_microbatches)]
        self._selector_receives = iter(
            get_schedule_table(num_microbatches, views, config.microbatch_group_size_per_vp_stage)
        )

    def for_microbatch(self, view, microbatch):
        """Return the transport state for this microbatch."""
        links = self._links.get(view)
        return links[microbatch].bind() if links is not None else nullcontext()

    def _communicate(self, *, recv_prev, tensor_shape, **kwargs):
        if recv_prev and self.current_stage > 0:
            mb, view = next(self._selector_receives)
            links = self._links.get(view)
            if links is not None and links[mb].ends.recv_pair is not None:
                # DCP packs each local activation to a constant row cap even when the
                # ordinary P2P code exchanges the shape at runtime.
                if self.config.dynamic_context_parallel:
                    rows, batch = self.config.max_seqlen_per_dp_cp_rank, 1
                else:
                    rows, batch = tensor_shape[:2]
                links[mb].prepost(batch, rows, torch.cuda.current_device())
        return super()._communicate(recv_prev=recv_prev, tensor_shape=tensor_shape, **kwargs)

    def finish(self):
        """Complete outstanding transfers and retire this schedule's state."""
        for links in self._links.values():
            for link in links:
                if link.ends.recv_pair is not None and not link.consumed:
                    raise RuntimeError("A split-ring selector was never consumed")
                if link.ends.send_pair is not None and link.send is None:
                    raise RuntimeError("A split-ring selector was never sent")
                link.finish_send()


def prewarm_selector_link(decoder):
    """The single synthetic layer-prewarm request uses real cross-rank selectors."""
    return SelectorLink(
        _Endpoints(
            decoder.pg_collection.pp,
            decoder.config,
            decoder,
            include_mtp=False,
            role=decoder.loop_ring.role,
        ),
        prewarm=True,
    )
