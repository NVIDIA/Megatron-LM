# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Cross-stage first-pass DSA bank for the two-copy, owner-updated GLM pipeline."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from weakref import WeakKeyDictionary

import torch
import torch.distributed as dist

from .cross_loop_kv import CrossLoopPass


_ACTIVE = WeakKeyDictionary()
_GROUPS = WeakKeyDictionary()
_LATENT, _INDICES, _LENGTHS = "dsa_latent", "dsa_topk", "dsa_topk_length"


def get_core_cache(pp):
    return _ACTIVE[pp]


def _groups(pp, device):
    if pp not in _GROUPS:
        # The pairs are disjoint across PP lanes. Separate communicators allow opposite
        # directions from different microbatches to make progress in steady 1F1B.
        peers = [dist.get_global_rank(pp, stage) for stage in (1, 2)]
        groups = []
        for _ in range(2):
            group = dist.new_group(
                peers, backend=dist.get_backend(pp), use_local_synchronization=True
            )
            dist.all_reduce(
                torch.zeros(1, dtype=torch.int32, device=device), group=group
            )
            groups.append(group)
        _GROUPS[pp] = groups
    return _GROUPS[pp]


@dataclass(frozen=True)
class _Geometry:
    layers: range
    frequency: int
    rows: int
    batch: int
    width: int
    latent_dim: int
    latent_dtype: torch.dtype

    def selector(self, layer):
        return layer - (layer - self.layers.start) % self.frequency

    def shape(self, name):
        if name == _LATENT:
            return (self.rows, self.batch, 1, self.latent_dim), self.latent_dtype
        if name == _INDICES:
            return (self.batch, self.rows, self.width), torch.int32
        if name == _LENGTHS:
            return (self.batch, self.rows), torch.int32
        raise ValueError(f"Unknown cross-stage DSA tensor {name}")

    def forward_fields(self):
        for layer in self.layers:
            yield layer, _LATENT
            if self.selector(layer) == layer:
                yield layer, _INDICES
                yield layer, _LENGTHS


class _GradInbox:
    """PP1 receives the PP2 contribution before its original KV gradient hook fires."""

    def __init__(self, transport):
        self.transport = transport
        self.receives = {}

    def merge(self, layer, gradient):
        buffer, request = self.receives.pop(layer)
        with (
            torch.cuda.nvtx.range("loop_contiguous/dkv_wait")
            if buffer.is_cuda
            else nullcontext()
        ):
            request.wait()
        self.transport.gradient_merges += 1
        return gradient + buffer


class _GradOutbox:
    """Autograd can deliver neighboring gradients in any order within one checkpoint."""

    def __init__(self, transport):
        self.transport = transport
        self.next_layer = transport.geometry.layers.stop - 1
        self.pending = {}

    def ready(self, layer, gradient):
        if layer in self.pending or layer > self.next_layer:
            raise RuntimeError(f"Duplicate recurrent KV adjoint for core layer {layer}")
        self.pending[layer] = gradient.detach()
        while self.next_layer in self.pending:
            self.transport.send(self.pending.pop(self.next_layer), backward=True)
            self.next_layer -= 1
            self.transport.gradient_sends += 1


class _SourcePass(CrossLoopPass):
    def __init__(self, transport, inbox):
        super().__init__(0, {})
        self.transport = transport
        self.inbox = inbox
        self.fields = iter(transport.geometry.forward_fields())

    def publish(self, module, name, value):
        if self._saved is None:
            # The original producer hook already owns the KV adjoint during replay.
            return
        geometry = self.transport.geometry
        layer = module.layer_number
        if layer not in geometry.layers:
            raise ValueError(f"Unexpected source DSA layer {layer}")
        if name != _LATENT and layer != geometry.selector(layer):
            # Native skip layers consume their producer's same selection and document mask.
            return
        if next(self.fields, None) != (layer, name):
            raise RuntimeError(f"Out-of-order GLM cache publication for {layer} {name}")
        shape, dtype = geometry.shape(name)
        if name == _INDICES and value.size(-1) < geometry.width:
            value = torch.nn.functional.pad(
                value, (0, geometry.width - value.size(-1)), value=-1
            )
        if name != _LATENT:
            value = value.to(dtype=dtype)
        if value.dtype != dtype or tuple(value.shape) != shape:
            raise ValueError(
                f"Layer {layer} {name}: expected {shape} {dtype}, got {value.shape} {value.dtype}"
            )
        self.transport.send(value.detach(), backward=False)
        if name == _LATENT and self.inbox is not None:
            if not value.requires_grad:
                raise RuntimeError(
                    "Original source KV must be differentiable under checkpointing"
                )
            # Keep only the adjoint inbox, independently of this producer's forward graph.
            inbox = self.inbox
            value.register_hook(lambda grad: inbox.merge(layer, grad))

    def finish_source(self):
        if next(self.fields, None) is not None:
            raise RuntimeError("Incomplete first-pass GLM cache publication")
        super().finish_source()


class _ConsumerPass(CrossLoopPass):
    def __init__(self, transport, receives):
        super().__init__(1, {})
        self.geometry = transport.geometry
        self.receives = receives
        self.outbox = None if transport.forward_only else _GradOutbox(transport)

    def read(self, module, name):
        layer = module.layer_number
        if layer not in self.geometry.layers:
            raise ValueError(f"Unexpected recurrent DSA layer {layer}")
        key = (layer if name == _LATENT else self.geometry.selector(layer), name)
        if key not in self._saved:
            value, request = self.receives.pop(key)
            with (
                torch.cuda.nvtx.range("loop_contiguous/cache_wait")
                if value.is_cuda
                else nullcontext()
            ):
                request.wait()
            if name == _LATENT and self.outbox is not None:
                value.requires_grad_()
                outbox = self.outbox

                # Checkpoint replay reuses the same leaf. Release its gradient as soon
                # as it has been enqueued for return to the owner.
                def return_grad(tensor):
                    outbox.ready(layer, tensor.grad)
                    tensor.grad = None

                value.register_post_accumulate_grad_hook(return_grad)
            self._saved[key] = value
        return self._saved[key]


class ContiguousCoreCache:
    """A bounded FIFO of per-microbatch banks, driven by the native PP4 schedule."""

    def __init__(self, pp, geometry, count, *, device, forward_only):
        self.pp = pp
        self.stage = pp.rank()
        self.geometry = geometry
        self.device = device
        self.count = count
        self.forward_only = forward_only
        self.forward_receives = self.backward_receives = self.visits = 0
        self.gradient_sends = self.gradient_merges = 0
        self.inboxes = {}
        self.consumer_inputs = {}
        self.sends = []
        if self.stage in (1, 2):
            self.peer = dist.get_global_rank(pp, 3 - self.stage)
            self.forward_group, self.backward_group = _groups(pp, device)

    @classmethod
    def begin(cls, pp, config, count, seq_length, batch, forward_only):
        if config.dynamic_context_parallel:
            rows = config.max_seqlen_per_dp_cp_rank
            batch = 1
        else:
            rows = seq_length // config.context_parallel_size
        first = config.loop_prelude_sublayers // 2 + 1
        stop = (config.num_layers - config.loop_coda_sublayers) // 2 + 1
        geometry = _Geometry(
            range(first, stop),
            config.dsa_indexer_topk_freq,
            rows,
            batch,
            config.dsa_indexer_topk,
            config.kv_lora_rank + config.qk_pos_emb_head_dim,
            config.params_dtype,
        )
        if config.context_parallel_size > 1 and not config.loop_shard_packed_sparse_kv:
            raise ValueError("Contiguous DSA requires packed, CP-sharded first-pass KV")
        device = (
            torch.device("cuda", torch.cuda.current_device())
            if dist.get_backend(pp) == "nccl"
            else torch.device("cpu")
        )
        result = cls(pp, geometry, count, device=device, forward_only=forward_only)
        _ACTIVE[pp] = result
        return result

    def send(self, value, *, backward):
        group = self.backward_group if backward else self.forward_group
        wire = value.contiguous()
        label = "loop_contiguous/send_dkv" if backward else "loop_contiguous/send_cache"
        with torch.cuda.nvtx.range(label) if wire.is_cuda else nullcontext():
            work = dist.isend(wire, self.peer, group=group)
        self.sends.append((work, wire))

    def _receive(self, name, group):
        shape, dtype = self.geometry.shape(name)
        buffer = torch.empty(shape, dtype=dtype, device=self.device)
        label = (
            "loop_contiguous/recv_dkv"
            if group is self.backward_group
            else "loop_contiguous/recv_cache"
        )
        with torch.cuda.nvtx.range(label) if buffer.is_cuda else nullcontext():
            work = dist.irecv(buffer, self.peer, group=group)
        return buffer, work

    def before_p2p(self, recv_prev, recv_next):
        # Post the sideband before waiting for the ordinary hidden-state edge.
        # Both native 1F1B receive streams visit microbatches in ascending order.
        if self.stage == 2 and recv_prev:
            mb = self.forward_receives
            self.consumer_inputs[mb] = {
                key: self._receive(key[1], self.forward_group)
                for key in self.geometry.forward_fields()
            }
            self.forward_receives += 1
        if self.stage == 1 and recv_next:
            inbox = self.inboxes.pop(self.backward_receives)
            for layer in reversed(self.geometry.layers):
                inbox.receives[layer] = self._receive(_LATENT, self.backward_group)
            self.backward_receives += 1
        if self.sends:
            self.sends = [
                (work, buf) for work, buf in self.sends if not work.is_completed()
            ]

    def for_microbatch(self, mb):
        if mb != self.visits or mb >= self.count:
            raise RuntimeError(
                f"Unexpected GLM core visit {mb}; expected {self.visits}/{self.count}"
            )
        self.visits += 1
        if self.stage == 2:
            return _ConsumerPass(self, self.consumer_inputs.pop(mb))
        if self.stage != 1:
            raise ValueError("Only PP1 and PP2 run the recurrent core")
        inbox = None
        if not self.forward_only:
            inbox = self.inboxes[mb] = _GradInbox(self)
        return _SourcePass(self, inbox)

    def finish(self):
        if self.stage in (1, 2) and self.visits != self.count:
            raise RuntimeError(
                f"Only {self.visits}/{self.count} GLM core visits completed"
            )
        if self.stage in (1, 2) and not self.forward_only:
            expected = self.count * len(self.geometry.layers)
            observed = self.gradient_merges if self.stage == 1 else self.gradient_sends
            if observed != expected:
                raise RuntimeError(
                    f"PP{self.stage} processed {observed}/{expected} recurrent KV gradients"
                )
        if self.consumer_inputs or self.inboxes:
            raise RuntimeError(
                "GLM pipeline finished with unconsumed cache microbatches"
            )
        for work, _ in self.sends:
            work.wait()
        self.sends.clear()
        _ACTIVE.pop(self.pp, None)
