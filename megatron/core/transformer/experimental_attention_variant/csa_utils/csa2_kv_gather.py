# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Hide the CP all-gather of CSA2's shared global KV, and its reduce-scatter, behind the indexer.

Under context parallelism a CSA2 KV source (a Full layer) all-gathers two tensors over the CP
group in its forward, the indexer keys (``indexer_k``, 128 features) and then the global KV
(``global_kv``, 512 features; 33.6 MB per rank-gather for the 64K CP16 proxy's ratio-2 layers,
67 MB for ratio 1), and reduce-scatters their gradients in the backward (the gathers' backward).
``CompressedSparseAttention2._shared_global_attention`` waited for both gathers before the
indexer, although the indexer (``CSA2Indexer.forward_with_scores``: its query and head-weight
projections, the scores and the Top-K) reads only the indexer keys. The
global KV's gather starts when the indexer keys' gather ends (one NCCL stream), so all CP ranks
then idled for its transfer (in a 16-GPU profile, 73 us of an 86 us gather per ratio-2 layer and
microbatch, 115 of 137 us for ratio 1, on every rank). In the backward, the global KV's
reduce-scatter ran synchronously after the indexer's projection backward, with its consumers (the
RoPE and compressor backward) right behind it.

MCORE_CSA2_DEFER_KV_GATHER_WAIT=1 (opt-in; read once at import) launches both gathers as before
(the indexer keys first) and joins only the indexer keys before the indexer (gather_shared_k).
The global KV is joined, put into sequence-major order and packed after the indexer
(join_shared_kv), so its gather runs under the indexer's projections and scoring. The
backward's order of collectives and the work between them stay as before.

MCORE_CSA2_EARLY_KV_REDUCE_SCATTER=1 (opt-in; implies the first) also creates the global KV
gather's autograd node where the gather is joined, after the indexer, instead of where it is
launched, and makes its backward reduce-scatter asynchronous, with the wait at its consumer
(packed_sparse_attention.defer_reduce_scatter_wait, the edge DSv4 CSA uses since #5691; the
gather itself is launched without an autograd node, _LaunchedGather). Autograd runs the newest
ready node first, so the backward now launches the global KV's reduce-scatter right after the
global KV's sequence-major backward and runs the indexer's projection backward (the head-weight
and query projections' weight-gradient GEMMs, the query RoPE) and the indexer keys'
sequence-major backward while it is in flight; the indexer keys' reduce-scatter (still
synchronous, queued behind it on the CP communicator) and the RoPE and compressor backward
follow as before. The Q/KV projections' backward still runs after the compressor's (its nodes
are older); that needs the compressor to run before the Q projections in the forward.

Both switches act only where a CP KV source is also an index source (all of the proxy's Full
layers), the work the gather then overlaps being its indexer. Every collective runs on the same
tensors and communicator in the same order as before, and every other kernel reads the same
values; gradient contributions are added in the same order (the global KV and the indexer keys
are independent branches: the indexer reads a detached latent when it is supervised, and an
undetached latent receives two contributions, whose sum does not depend on their order). So
outputs, losses and gradients stay bit-identical. Capture-safe: NCCL launches and event waits
only. Memory: the gathered global KV is held from the gather to its join, as the sequence-major
copy that replaces it was before; the reduce-scatter keeps its input gradient until its
consumer's wait, ~0.1 ms longer.
"""

from __future__ import annotations

import torch
from torch import Tensor

from megatron.core.env_flags import env_flag
from megatron.core.tensor_parallel.mappings import (
    async_gather_from_sequence_parallel_region,
    async_reduce_scatter_along_first_dim,
    dist_all_gather_func,
)

from .packed_sparse_attention import defer_reduce_scatter_wait

DEFER_KV_GATHER_WAIT = env_flag("MCORE_CSA2_DEFER_KV_GATHER_WAIT", False)
EARLY_KV_REDUCE_SCATTER = env_flag("MCORE_CSA2_EARLY_KV_REDUCE_SCATTER", False)


def defers_kv_gather(is_index_source: bool) -> bool:
    """Whether a CP KV source joins its global KV gather after its indexer (either switch, and
    only in a layer that selects: the indexer is the work the gather then overlaps)."""
    return (DEFER_KV_GATHER_WAIT or EARLY_KV_REDUCE_SCATTER) and is_index_source


class _LaunchedGather:
    """An equal-split all-gather along dim 0, launched now, without an autograd node."""

    def __init__(self, input_: Tensor, group: torch.distributed.ProcessGroup) -> None:
        shape = list(input_.shape)
        shape[0] *= group.size()
        self.group = group
        self.output = torch.empty(shape, dtype=input_.dtype, device=input_.device)
        # Keep the contiguous input alive until NCCL has read it (the join).
        self._input = input_.detach().contiguous()
        self._work = dist_all_gather_func(self.output, self._input, group=group, async_op=True)

    def wait(self) -> Tensor:
        """Make the current stream wait for the gather and hand over its output (once)."""
        if self._work is not None:
            self._work.wait()
            self._work = self._input = None
        output, self.output = self.output, None
        if output is None:
            raise RuntimeError("CSA2 launched gather joined twice")
        return output


class _JoinLaunchedGather(torch.autograd.Function):
    """Join a _LaunchedGather of ``input_``: the gather's autograd node, created at the join.

    Backward launches the reduce-scatter of the gradient asynchronously and returns its pending
    output; ``rs_state`` (from defer_reduce_scatter_wait on ``input_``'s producer side) carries the
    handle to the edge that waits for it.
    """

    @staticmethod
    def forward(ctx, input_, gather, rs_state):
        """Wait for the gather (an event wait) and return its output."""
        ctx.group, ctx.rs_state = gather.group, rs_state
        return gather.wait()

    @staticmethod
    def backward(ctx, grad_output):
        """Launch the reduce-scatter; the deferred edge waits for it before its consumer."""
        handle = async_reduce_scatter_along_first_dim(grad_output, group=ctx.group)
        ctx.rs_state.handle = handle
        return handle.tensor, None, None


class PendingSharedKV:
    """The global KV gather of a CP KV source, from before its launch to its join."""

    def __init__(self, layout, local_kv: Tensor, group: torch.distributed.ProcessGroup) -> None:
        self.layout, self.local_kv, self.group = layout, local_kv, group
        self.edge = self.rs_state = self.gather = self.handle = None
        if EARLY_KV_REDUCE_SCATTER and torch.is_grad_enabled() and local_kv.requires_grad:
            # Older than the indexer keys' gather node: the backward then queues the indexer keys'
            # reduce-scatter (its node) behind the global KV's before this edge waits.
            self.edge, self.rs_state = defer_reduce_scatter_wait(
                local_kv, "csa2_cp_kv_reduce_scatter_consumer_wait"
            )

    def launch(self) -> None:
        """Launch the gather (after the indexer keys', the default order on the communicator)."""
        if self.edge is not None:
            self.gather = _LaunchedGather(self.edge, self.group)
        else:
            # The default gather, autograd node and synchronous reduce-scatter included.
            self.handle = async_gather_from_sequence_parallel_region(
                self.local_kv, group=self.group
            )
        self.local_kv = None

    def join(self) -> Tensor:
        """The gathered global KV in sequence-major order, graph-connected (once)."""
        if self.gather is not None:
            gathered = _JoinLaunchedGather.apply(self.edge, self.gather, self.rs_state)
        elif self.handle is not None:
            gathered = self.handle.wait()
        else:
            raise RuntimeError("CSA2 pending global KV joined twice")
        self.edge = self.rs_state = self.gather = self.handle = None
        return self.layout.to_sequence_major(gathered)


def gather_shared_k(state, layout, group: torch.distributed.ProcessGroup) -> PendingSharedKV:
    """The CP gathers of ``_shared_global_attention`` with the global KV left pending.

    Launches the indexer keys' and then the global KV's gather (the default order on the CP
    communicator) and joins the indexer keys into ``state.indexer_k`` (sequence-major, as by
    default). ``state.global_kv`` is None until join_shared_kv.
    """
    pending = PendingSharedKV(layout, state.global_kv, group)
    indexer_gather = async_gather_from_sequence_parallel_region(state.indexer_k, group=group)
    pending.launch()
    state.indexer_k = layout.to_sequence_major(indexer_gather.wait())
    state.global_kv = None
    return pending


def join_shared_kv(state, pending: PendingSharedKV, pack: bool) -> None:
    """Join the pending global KV after the indexer and leave it in ``state`` as the default path
    does: sequence-major, and packed into ``global_kv_flat`` for the fused kernels (``pack``)."""
    state.global_kv = pending.join()
    if pack:
        state.prepare_fused_kv()
