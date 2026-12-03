# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""CSA2-owned shared-state layouts and differentiable CP partitions.

Only attention consumers materialize canonical keys. PP and graph boundaries
carry the representation described by the static local-consumer plan.
"""

from typing import Optional, Sequence

import torch
import torch.distributed as dist


def shared_state_shard_shape(shape: Sequence[int], cp_size: int) -> tuple[int, ...]:
    """Return the padded shape for an equal partition of the first axis."""
    shape = tuple(shape)
    if not isinstance(cp_size, int) or isinstance(cp_size, bool) or cp_size < 1:
        raise ValueError(f"cp_size must be a positive integer, got {cp_size!r}")
    if not shape or any(
        not isinstance(size, int) or isinstance(size, bool) or size < 0 for size in shape
    ):
        raise ValueError(
            f"CSA2 shared state needs a nonnegative shape with a row axis, got {shape}"
        )
    return ((shape[0] + cp_size - 1) // cp_size, *shape[1:])


def scatter_shared_state(
    tensor: torch.Tensor, cp_group: Optional[dist.ProcessGroup]
) -> torch.Tensor:
    """Slice a replicated canonical tensor into this CP rank's padded shard.

    Native slice/pad autograd places this rank's gradient back into the full
    tensor with zeros elsewhere. In particular, it does not gather gradients:
    the original model CP gather will sum them along with local consumers.
    ``None`` explicitly means CP size one, never the default process group.
    """
    cp_size = 1 if cp_group is None else cp_group.size()
    shard_shape = shared_state_shard_shape(tensor.shape, cp_size)
    if cp_size == 1:
        return tensor
    start = min(cp_group.rank() * shard_shape[0], tensor.shape[0])
    rows = min(shard_shape[0], tensor.shape[0] - start)
    shard = tensor.narrow(0, start, rows)
    if rows < shard_shape[0]:
        padding = tensor.new_zeros((shard_shape[0] - rows, *shard_shape[1:]))
        shard = torch.cat((shard, padding), dim=0)
    return shard.contiguous()


class _GatherSharedState(torch.autograd.Function):
    @staticmethod
    def forward(ctx, shard, full_shape, cp_group):
        ctx.cp_group = cp_group
        ctx.shard_shape = tuple(shard.shape)
        ctx.padded_shape = (shard.shape[0] * cp_group.size(), *shard.shape[1:])
        if shard.numel() == 0:
            return shard.new_empty(full_shape)
        full = shard.new_empty(ctx.padded_shape)
        dist.all_gather_into_tensor(full, shard.contiguous(), group=cp_group)
        return full.narrow(0, 0, full_shape[0])

    @staticmethod
    def backward(ctx, gradient):
        shard_gradient = gradient.new_empty(ctx.shard_shape)
        if shard_gradient.numel() == 0:
            return shard_gradient, None, None
        padding_rows = ctx.padded_shape[0] - gradient.shape[0]
        if padding_rows:
            padding = gradient.new_zeros((padding_rows, *gradient.shape[1:]))
            gradient = torch.cat((gradient, padding), dim=0)
        dist.reduce_scatter_tensor(
            shard_gradient, gradient.contiguous(), op=dist.ReduceOp.SUM, group=ctx.cp_group
        )
        return shard_gradient, None, None


def gather_shared_state(
    shard: torch.Tensor, full_shape: Sequence[int], cp_group: Optional[dist.ProcessGroup]
) -> torch.Tensor:
    """Restore canonical row order and sum consumer gradients into CP shards.

    All CP peers must agree on shape and participate in forward and backward
    collectives in the same order. If only some peers use a restored tensor in
    backward, the caller must provide zero-gradient participation on the others;
    this helper cannot infer absent consumers. A tensor unused by every peer
    retains normal autograd ``None`` semantics.
    ``None`` explicitly means CP size one, never the default process group.
    """
    full_shape = tuple(full_shape)
    cp_size = 1 if cp_group is None else cp_group.size()
    expected_shape = shared_state_shard_shape(full_shape, cp_size)
    if tuple(shard.shape) != expected_shape:
        raise ValueError(f"expected CSA2 shard shape {expected_shape}, got {tuple(shard.shape)}")
    if cp_size == 1:
        return shard
    return _GatherSharedState.apply(shard, full_shape, cp_group)


class CSA2SharedStatePlan:
    """Keep full KV/K only between the first and last consumers in a local chunk.

    This host-only plan describes tensor shapes to state codecs and transitions
    to CSA2 itself. Integer routing state is query-local and is never partitioned.
    A Full layer starts a new owner interval for both KV and indexer K.
    """

    def __init__(self, config, cp_size, stage_start=0, stage_end=None):
        shared_state_shard_shape((0,), cp_size)
        self.cp_size = cp_size
        self.enabled = getattr(config, 'dsv41_pipeline_cp_sharding', False) and cp_size > 1
        self.start = stage_start
        self.end = config.num_layers if stage_end is None else stage_end
        if not 0 <= self.start <= self.end <= config.num_layers:
            raise ValueError('CSA2 shared-state plan requires a valid local layer interval')
        self.sources = tuple(config.csa2_kv_source_layers)
        self.index_sources = frozenset(config.csa2_index_source_layers)
        self.compressed_layers = frozenset(
            layer for layer, ratio in enumerate(config.csa_compress_ratios) if ratio
        )
        self.candidate_source = getattr(config, 'csa2_candidate_source_layer', None)
        self.consumers = {}
        self.local_consumers = {}
        for pos, owner in enumerate(self.sources):
            end = self.sources[pos + 1] if pos + 1 < len(self.sources) else config.num_layers
            for key in ('global_kv', 'indexer_k'):
                consumers = tuple(
                    layer
                    for layer in range(owner, end)
                    if config.csa_compress_ratios[layer]
                    and (key == 'global_kv' or layer in config.csa2_index_source_layers)
                )
                self.consumers[key, owner] = consumers
                self.local_consumers[key, owner] = tuple(
                    layer for layer in consumers if self.start <= layer < self.end
                )

    def attention_fields(self, layer):
        """Declare CSA2 fields read or produced by this layer's attention.

        Boundary schemas determine which declared inputs/outputs are live.
        Other fields remain with the caller, preserving their storage and
        gradient edges without entering this consumer's graph. Consumption
        does not depend on CP layout or auxiliary-loss gradient eligibility.
        """
        if layer not in self.compressed_layers:
            return frozenset()
        fields = {'global_kv', 'global_indices'}
        if layer in self.index_sources:
            fields.update(('indexer_k', 'indexer_loss'))
            if self.candidate_source is not None and layer >= self.candidate_source:
                fields.update(('candidate_ids', 'candidate_counts'))
        return frozenset(fields)

    def _owner(self, layer):
        return next((source for source in reversed(self.sources) if source <= layer), None)

    def is_sharded(self, key, boundary):
        """Return the static representation before zero-based physical layer boundary."""
        if not self.enabled or key not in ('global_kv', 'indexer_k'):
            return False
        consumers = self.local_consumers.get((key, self._owner(boundary - 1)), ())
        return not (consumers and consumers[0] < boundary <= consumers[-1])

    def tensor_shape(self, key, boundary, full_shape):
        """Describe an execution boundary without communicating or allocating."""
        if self.is_sharded(key, boundary):
            return shared_state_shard_shape(full_shape, self.cp_size)
        return tuple(full_shape)

    def needs_gather(self, key, layer):
        """Only the first local consumer restores an externally produced field."""
        if not self.enabled:
            return False
        owner = self._owner(layer)
        consumers = self.local_consumers.get((key, owner), ())
        return bool(consumers and consumers[0] == layer and owner != layer)

    def needs_scatter(self, key, layer):
        """Partition after the last local consumer only if later consumers exist."""
        if not self.enabled:
            return False
        owner = self._owner(layer)
        consumers = self.local_consumers.get((key, owner), ())
        return bool(consumers and consumers[-1] == layer and self.consumers[key, owner][-1] > layer)
