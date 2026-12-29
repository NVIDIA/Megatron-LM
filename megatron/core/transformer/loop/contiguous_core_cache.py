# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Cross-stage first-pass DSA bank for the two-copy, owner-updated GLM pipeline.

Coalesced 1F1B-paired transport:
- PP1 stashes each microbatch's KV + top-k tensors during forward (zero NCCL ops during MoK).
- PP2 stashes each microbatch's dKV tensors during backward (zero NCCL ops during MoK).
- At Megatron's exact 1F1B P2P boundary (`before_p2p`), PP1 and PP2 exchange the coalesced
  buffers using `dist.batch_isend_irecv` on one 2-rank group, strictly paired 1-to-1 with
  1F1B's own `send_next<->recv_prev` and `send_prev<->recv_next` handshakes.
  This eliminates both 1F1B AB-BA deadlocks and persistent NCCL irecv SM contention with MoK.
"""

from __future__ import annotations

from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import timedelta
from weakref import WeakKeyDictionary

import torch
import torch.distributed as dist

from .cross_loop_kv import CrossLoopPass

_ACTIVE = WeakKeyDictionary()
_PAIR_GROUP = WeakKeyDictionary()
_LATENT, _INDICES, _LENGTHS = "dsa_latent", "dsa_topk", "dsa_topk_length"


def get_core_cache(pp):
    """Return the active cache for this pipeline group."""
    return _ACTIVE[pp]


def _pair_group(pp, device):
    if pp not in _PAIR_GROUP:
        peers = [dist.get_global_rank(pp, stage) for stage in (1, 2)]
        group = dist.new_group(
            peers,
            backend=dist.get_backend(pp),
            timeout=timedelta(minutes=30),
            use_local_synchronization=True,
        )
        dist.all_reduce(torch.zeros(1, dtype=torch.int32, device=device), group=group)
        _PAIR_GROUP[pp] = group
    return _PAIR_GROUP[pp]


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
        """Find the source selector for this local layer."""
        return layer - (layer - self.layers.start) % self.frequency

    def shape(self, name):
        """Return the local shape and dtype for a field in the cache."""
        if name == _LATENT:
            return (self.rows, self.batch, 1, self.latent_dim), self.latent_dtype
        if name == _INDICES:
            return (self.batch, self.rows, self.width), torch.int32
        if name == _LENGTHS:
            return (self.batch, self.rows), torch.int32
        raise ValueError(f"Unknown cross-stage DSA tensor {name}")

    def forward_fields(self):
        """Yield each latent and distinct selector payload in wire order."""
        for layer in self.layers:
            yield layer, _LATENT
            if self.selector(layer) == layer:
                yield layer, _INDICES
                yield layer, _LENGTHS

    def selector_layers(self):
        """List the layers that produce their own selections."""
        return [l for l in self.layers if self.selector(l) == l]


class _GradInbox:
    """PP1 receives the PP2 contribution before its original KV gradient hook fires."""

    def __init__(self, transport):
        self.transport = transport
        self.receives = {}

    def merge(self, layer, gradient):
        """Add the remote second-visit gradient to the first visit's local contribution."""
        buffer = self.receives.pop(layer)
        self.transport.gradient_merges += 1
        return gradient + buffer


class _GradOutbox:
    """Autograd can deliver neighboring gradients in any order within one checkpoint."""

    def __init__(self, transport):
        self.transport = transport
        self.next_layer = transport.geometry.layers.stop - 1
        self.pending = {}
        self.ordered = []
        self.expected = len(transport.geometry.layers)

    def ready(self, layer, gradient):
        """Queue an available gradient in the order expected by its peer."""
        if layer in self.pending or layer > self.next_layer:
            raise RuntimeError(f"Duplicate recurrent KV adjoint for core layer {layer}")
        self.pending[layer] = gradient.detach().contiguous()
        while self.next_layer in self.pending:
            self.ordered.append(self.pending.pop(self.next_layer))
            self.next_layer -= 1
            self.transport.gradient_sends += 1
        if len(self.ordered) == self.expected:
            # Stack in descending layer order into one contiguous tensor for 1F1B send_prev.
            packed = torch.stack(self.ordered, dim=0).contiguous()
            self.ordered.clear()
            self.transport.pending_bwd_sends.append(packed)


class _SourcePass(CrossLoopPass):
    def __init__(self, transport, inbox):
        super().__init__(0, {})
        self.transport = transport
        self.inbox = inbox
        self.fields = iter(transport.geometry.forward_fields())
        self.latents = []
        self.indices = []
        self.lengths = []

    def publish(self, module, name, value):
        if self._saved is None:
            return
        geometry = self.transport.geometry
        layer = module.layer_number
        if layer not in geometry.layers:
            raise ValueError(f"Unexpected source DSA layer {layer}")
        if name != _LATENT and layer != geometry.selector(layer):
            return
        if next(self.fields, None) != (layer, name):
            raise RuntimeError(f"Out-of-order GLM cache publication for {layer} {name}")
        shape, dtype = geometry.shape(name)
        if name == _INDICES and value.size(-1) < geometry.width:
            value = torch.nn.functional.pad(value, (0, geometry.width - value.size(-1)), value=-1)
        if name != _LATENT:
            value = value.to(dtype=dtype)
        if value.dtype != dtype or tuple(value.shape) != shape:
            raise ValueError(
                f"Layer {layer} {name}: expected {shape} {dtype}, got {value.shape} {value.dtype}"
            )
        detached = value.detach().contiguous()
        if name == _LATENT:
            self.latents.append(detached)
        elif name == _INDICES:
            self.indices.append(detached)
        else:
            self.lengths.append(detached)
        if name == _LATENT and self.inbox is not None:
            if not value.requires_grad:
                raise RuntimeError("Original source KV must be differentiable under checkpointing")
            inbox = self.inbox
            value.register_hook(lambda grad: inbox.merge(layer, grad))

    def finish_source(self):
        if next(self.fields, None) is not None:
            raise RuntimeError("Incomplete first-pass GLM cache publication")
        packed_latents = torch.stack(self.latents, dim=0).contiguous()
        packed_indices = torch.stack(self.indices, dim=0).contiguous()
        packed_lengths = torch.stack(self.lengths, dim=0).contiguous()
        self.latents.clear()
        self.indices.clear()
        self.lengths.clear()
        self.transport.pending_fwd_sends.append((packed_latents, packed_indices, packed_lengths))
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
            value = self.receives.pop(key)
            if name == _LATENT and self.outbox is not None:
                value.requires_grad_()
                outbox = self.outbox

                def return_grad(tensor):
                    outbox.ready(layer, tensor.grad)
                    tensor.grad = None

                value.register_post_accumulate_grad_hook(return_grad)
            self._saved[key] = value
        return self._saved[key]


class ContiguousCoreCache:
    """A bounded FIFO of per-microbatch banks, strictly paired with native 1F1B P2P."""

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
        self.pending_fwd_sends = deque()
        self.pending_bwd_sends = deque()
        if self.stage in (1, 2):
            self.peer = dist.get_global_rank(pp, 3 - self.stage)
            self.pair_group = _pair_group(pp, device)

    @classmethod
    def begin(cls, pp, config, count, seq_length, batch, forward_only):
        """Create one cache exchange for a pipeline step."""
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

    def before_p2p(self, recv_prev, recv_next, send_next=False, send_prev=False):
        """Order cache transfers with the corresponding pipeline exchanges."""
        if self.stage not in (1, 2):
            return
        ops = []
        recv_fwd_bufs = None
        recv_bwd_buf = None
        keepalive = []

        n_layers = len(self.geometry.layers)
        sel_layers = self.geometry.selector_layers()
        n_sel = len(sel_layers)
        lat_shape, lat_dtype = self.geometry.shape(_LATENT)
        idx_shape, idx_dtype = self.geometry.shape(_INDICES)
        len_shape, len_dtype = self.geometry.shape(_LENGTHS)

        if self.stage == 1:
            if send_next:
                p_lat, p_idx, p_len = self.pending_fwd_sends.popleft()
                keepalive.extend((p_lat, p_idx, p_len))
                ops.append(dist.P2POp(dist.isend, p_lat, self.peer, group=self.pair_group))
                ops.append(dist.P2POp(dist.isend, p_idx, self.peer, group=self.pair_group))
                ops.append(dist.P2POp(dist.isend, p_len, self.peer, group=self.pair_group))
            if recv_next:
                recv_bwd_buf = torch.empty(
                    (n_layers, *lat_shape), dtype=lat_dtype, device=self.device
                )
                ops.append(dist.P2POp(dist.irecv, recv_bwd_buf, self.peer, group=self.pair_group))
        elif self.stage == 2:
            if recv_prev:
                r_lat = torch.empty((n_layers, *lat_shape), dtype=lat_dtype, device=self.device)
                r_idx = torch.empty((n_sel, *idx_shape), dtype=idx_dtype, device=self.device)
                r_len = torch.empty((n_sel, *len_shape), dtype=len_dtype, device=self.device)
                recv_fwd_bufs = (r_lat, r_idx, r_len)
                ops.append(dist.P2POp(dist.irecv, r_lat, self.peer, group=self.pair_group))
                ops.append(dist.P2POp(dist.irecv, r_idx, self.peer, group=self.pair_group))
                ops.append(dist.P2POp(dist.irecv, r_len, self.peer, group=self.pair_group))
            if send_prev:
                p_dkv = self.pending_bwd_sends.popleft()
                keepalive.append(p_dkv)
                ops.append(dist.P2POp(dist.isend, p_dkv, self.peer, group=self.pair_group))

        if ops:
            with (
                torch.cuda.nvtx.range("loop_contiguous/paired_p2p")
                if self.device.type == "cuda"
                else nullcontext()
            ):
                reqs = dist.batch_isend_irecv(ops)
                for req in reqs:
                    req.wait()

        if recv_fwd_bufs is not None:
            r_lat, r_idx, r_len = recv_fwd_bufs
            mb = self.forward_receives
            bank = {}
            for i, layer in enumerate(self.geometry.layers):
                bank[(layer, _LATENT)] = r_lat[i].clone()
            for i, layer in enumerate(sel_layers):
                bank[(layer, _INDICES)] = r_idx[i].clone()
                bank[(layer, _LENGTHS)] = r_len[i].clone()
            self.consumer_inputs[mb] = bank
            self.forward_receives += 1

        if recv_bwd_buf is not None:
            inbox = self.inboxes.pop(self.backward_receives)
            self.backward_receives += 1
            for i, layer in enumerate(reversed(self.geometry.layers)):
                inbox.receives[layer] = recv_bwd_buf[i]

    def for_microbatch(self, mb):
        """Return the transport state for this microbatch."""
        if mb != self.visits or mb >= self.count:
            raise RuntimeError(
                f"Unexpected GLM core visit {mb}; expected {self.visits}/{self.count}"
            )
        self.visits += 1
        if self.stage == 2:
            return _ConsumerPass(self, self.consumer_inputs.pop(mb))
        if self.stage != 1:
            raise ValueError("Only PP1 and PP2 run the recurrent core")
        inbox = None if self.forward_only else self.inboxes.setdefault(mb, _GradInbox(self))
        return _SourcePass(self, inbox)

    def finish(self):
        """Complete outstanding transfers and retire this schedule's state."""
        if self.stage in (1, 2) and self.visits != self.count:
            raise RuntimeError(f"Only {self.visits}/{self.count} GLM core visits completed")
        if self.stage in (1, 2) and not self.forward_only:
            expected = self.count * len(self.geometry.layers)
            observed = self.gradient_merges if self.stage == 1 else self.gradient_sends
            if observed != expected:
                raise RuntimeError(
                    f"PP{self.stage} processed {observed}/{expected} recurrent KV gradients"
                )
        if self.consumer_inputs or self.inboxes or self.pending_fwd_sends or self.pending_bwd_sends:
            raise RuntimeError("GLM pipeline finished with unconsumed cache microbatches")
        _ACTIVE.pop(self.pp, None)
