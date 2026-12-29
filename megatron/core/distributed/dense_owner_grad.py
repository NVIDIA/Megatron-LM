# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Microbatch gradient reduction to the existing matrix and flat-shard owners."""

from collections import defaultdict, deque

import torch
import torch.distributed as dist


class _OwnerParameter(torch.nn.Parameter):
    @property
    def main_grad(self):
        """Expose the writable microbatch gradient or the finalized owner shard."""
        state = self._dense_owner_grad
        if state.reducer.finalized:
            return state.local_gradient
        # Several fused operators inspect shape/dtype in forward. They consume the
        # writable tensor only during backward; do not reserve every matrix up front.
        if torch._C._current_graph_task_id() == -1:
            return state.metadata
        return state.working_gradient()

    @main_grad.setter
    def main_grad(self, grad):
        # Fused implementations can restore the tensor they just fetched.
        if grad is not self._dense_owner_grad.working:
            raise RuntimeError("Cannot rebind an owner-sharded dense main gradient")


class _OwnerGradient:
    index: int

    def __init__(self, reducer, param, bucket, distributed_adam) -> None:
        self.reducer = reducer
        self.param = param
        self.metadata = param.main_grad
        self.scale = bucket.gradient_scaling_factor
        self.local_gradient = None
        self.working = None
        self.spans = []
        self.is_muon = False
        if distributed_adam:
            start, stop = bucket.param_to_index[param]
            shard = bucket.grad_data.numel() // reducer.world
            for rank in range(start // shard, (stop - 1) // shard + 1):
                first = max(start, rank * shard)
                last = min(stop, (rank + 1) * shard)
                self.spans.append((rank, first - start, last - first))

    def set_muon_owner(self, rank):
        """Register the exact owner selected by the layer-wise matrix optimizer."""
        self.spans = [(rank, 0, self.param.numel())]
        self.is_muon = True

    def init_local(self):
        """Allocate only the gradient slice owned by this rank."""
        if not self.spans:
            raise RuntimeError("Compact dense parameter has no registered optimizer owner")
        for owner, _, length in self.spans:
            if owner == self.reducer.rank:
                shape = self.param.shape if self.is_muon else (length,)
                self.local_gradient = torch.zeros(
                    shape, dtype=torch.float32, device=self.param.device
                )
                break

    def working_gradient(self):
        """Get temporary gradient storage for the current backward pass."""
        if self.working is None:
            self.working = torch.zeros_like(
                self.param, dtype=torch.float32, memory_format=torch.contiguous_format
            )
            self.reducer.live_work_bytes += self.working.numel() * 4
            self.reducer.peak_work_bytes = max(
                self.reducer.live_work_bytes, self.reducer.peak_work_bytes
            )
        return self.working


class DenseOwnerGradients:
    """Keep persistent accumulation only at optimizer owners; stage one backward at a time.

    The first microbatch observes hook order and multiplicity, including reentrant
    checkpoints. All ranks subsequently launch in the same learned order, even when
    local autograd scheduling differs. The tail of each microbatch also handles
    absent gradients (a rank contributes zero). A separate stream reduces and adds
    the results while the default stream runs the next backward operators.
    """

    def __init__(self, buffers, group, average, check_for_nan=False, coalesce_window=0) -> None:
        self.check_for_nan = check_for_nan
        self.coalesce_window = coalesce_window
        self.small_writes = None
        self.small_flushes = None
        self.small_reduce_inputs = 0
        self.small_reduce_calls = 0
        self.coalescing_buffer_bytes = 0
        self.local_norms: list[torch.Tensor] = []
        self.rank = group.rank()
        self.world = group.size()
        self.group = group
        self.global_ranks = dist.get_process_group_ranks(group)
        self.stream = torch.cuda.Stream()
        self.op = dist.ReduceOp.AVG if average else dist.ReduceOp.SUM
        self.states: list[_OwnerGradient] = []
        for buffer in buffers:
            for bucket in buffer.buckets:
                for param in bucket.params_list:
                    if (
                        type(param) is not torch.nn.Parameter
                        or param.main_grad.dtype != torch.float32
                    ):
                        raise ValueError(
                            "Dense owner reduction requires ordinary parameters and FP32 grads"
                        )
                    state = _OwnerGradient(
                        self, param, bucket, buffer.num_optimizer_shards is not None
                    )
                    del param.main_grad
                    param._dense_owner_grad = state
                    param.__class__ = _OwnerParameter
                    state.index = len(self.states)
                    self.states.append(state)
        self.finalized = False
        self.active = False
        self.initialized = False
        self.buckets = None
        self.pending: deque[tuple[torch.cuda.Event, list[torch.Tensor], int]] = deque()
        self.live_work_bytes = 0
        self.peak_work_bytes = 0
        self.launched_buckets = 0
        self.ready_buckets = 0
        self.microbatches = 0
        self.max_pending = 0
        self.max_packed_bytes = 0

    def stats(self):
        """Physical allocation and scheduling counters on this rank, per optimizer step."""
        return dict(
            owner_storage_bytes=sum(
                s.local_gradient.numel() * 4 for s in self.states if s.local_gradient is not None
            ),
            scratch_live_bytes=self.live_work_bytes,
            scratch_peak_bytes=self.peak_work_bytes,
            launched_buckets=self.launched_buckets,
            launched_during_backward=self.ready_buckets,
            microbatches=self.microbatches,
            max_pending_buckets=self.max_pending,
            max_comm_pack_bytes=self.max_packed_bytes,
            small_reduce_inputs_per_microbatch=self.small_reduce_inputs,
            small_reduce_calls_per_microbatch=self.small_reduce_calls,
            coalescing_buffer_bytes=self.coalescing_buffer_bytes,
        )

    def reset(self):
        """Prepare empty gradient shards and counters for an optimizer step."""
        if self.active or self.pending:
            raise RuntimeError("Cannot reset unfinished dense owner reductions")
        for s in self.states:
            if not self.initialized:
                s.init_local()
            elif s.local_gradient is not None:
                s.local_gradient.zero_()
        self.initialized = True
        self.finalized = False
        self.max_packed_bytes = 0
        self.local_norms.clear()
        self.peak_work_bytes = self.live_work_bytes
        self.launched_buckets = self.ready_buckets = self.microbatches = self.max_pending = 0

    def begin_microbatch(self):
        """Start counting gradient contributions for the next microbatch."""
        if not self.initialized:
            self.reset()
        if self.active:
            self.end_microbatch()
        self.active = True
        self.counts = defaultdict(int)
        self.order = {}
        self.next_bucket = 0
        self.published = set()

    def ready(self, state):
        """Publish a gradient contribution and launch any complete buckets."""
        if not self.active:
            self.begin_microbatch()
        idx = state.index
        if idx in self.published:
            raise RuntimeError(
                "Dense gradient received an additional hook after its bucket was reduced"
            )
        self.counts[idx] += 1
        if self.buckets is None:
            # Order reused parameters by their last gradient hook.
            self.order.pop(idx, None)
            self.order[idx] = None
        else:
            while self.next_bucket < len(self.buckets):
                bucket = self.buckets[self.next_bucket]
                if not all(self.counts.get(i, 0) >= max(1, self.expected[i]) for i in bucket):
                    break
                self._launch_bucket(bucket)
                self.ready_buckets += 1

    def _learn_schedule(self):
        order = list(self.order)
        order.extend(i for i in range(len(self.states)) if i not in self.order)
        # Hook multiplicity is rank-local. Only the collective order is shared.
        self.expected = [self.counts.get(i, 0) for i in range(len(self.states))]
        if self.world > 1:
            order_tensor = torch.tensor(order, dtype=torch.int32, device='cuda')
            dist.broadcast(order_tensor, src=self.global_ranks[0], group=self.group)
            order = order_tensor.tolist()
        self.buckets = []
        members = []
        elements = 0
        for idx in order:
            size = self.states[idx].param.numel()
            if members and elements + size > 4 * 1024 * 1024:
                self.buckets.append(members)
                members = []
                elements = 0
            members.append(idx)
            elements += size
        if members:
            self.buckets.append(members)
        if self.coalesce_window and self.world > 1:
            self._plan_small_reduces()

    def _use_reduce_scatter(self, width, total):
        return self.world > 1 and width * self.world <= 2 * total

    def _plan_small_reduces(self):
        """Assign reusable pack slices using the common bucket and optimizer-owner order."""
        windows = []
        max_elements = 0
        for first in range(0, len(self.buckets), self.coalesce_window):
            packets = defaultdict(list)
            end = min(first + self.coalesce_window, len(self.buckets))
            for bucket_id in range(first, end):
                shards = defaultdict(list)
                sizes = defaultdict(int)
                for idx in self.buckets[bucket_id]:
                    for owner, _, length in self.states[idx].spans:
                        shards[owner].append((idx, length))
                        sizes[owner] += length
                if self._use_reduce_scatter(max(sizes.values()), sum(sizes.values())):
                    continue
                for owner, size in sizes.items():
                    if size * 4 <= 1024 * 1024:
                        packets[owner].append((bucket_id, shards[owner], size))
                        self.small_reduce_inputs += 1

            self.small_reduce_calls += len(packets)
            groups = [(owner, group) for owner, group in sorted(packets.items()) if len(group) > 1]
            elements = sum(size for _, group in groups for _, _, size in group)
            max_elements = max(max_elements, elements)
            windows.append(groups)

        if not max_elements:
            return
        self.small_writes = [{} for _ in self.buckets]
        self.small_flushes = [[] for _ in self.buckets]
        self.coalescing_buffer_bytes = max_elements * 4
        # All writes, collectives and owner adds run on self.stream. The next window
        # reuses the same arena only after the previous window's owner adds.
        with torch.cuda.stream(self.stream):
            arena = torch.empty(
                max_elements, device=self.states[0].param.device, dtype=torch.float32
            )
        for groups in windows:
            offset = 0
            for owner, group in groups:
                start = offset
                targets = []
                reduced = []
                for bucket_id, shards, _ in group:
                    views = []
                    for idx, length in shards:
                        view = arena.narrow(0, offset, length)
                        views.append(view)
                        offset += length
                        if owner == self.rank:
                            targets.append(self.states[idx].local_gradient.view(-1))
                            reduced.append(view)
                    self.small_writes[bucket_id][owner] = views
                # Flush as soon as this owner's last contributor arrives, inside its
                # original ready-bucket launch. Large messages keep their original trigger.
                last = group[-1][0]
                self.small_flushes[last].append((owner, arena[start:offset], targets, reduced))

    def _retire(self):
        done, refs, size = self.pending.popleft()
        # Capacitate the CUDA stream, without blocking the training thread. These
        # gradients were allocated on the compute stream, which may now reuse them.
        torch.cuda.current_stream().wait_event(done)
        self.live_work_bytes -= size

    def _launch_bucket(self, bucket):
        if len(self.pending) >= 2:
            self._retire()
        refs = []
        by_rank = defaultdict(list)
        local = []
        for idx in bucket:
            state = self.states[idx]
            grad = state.working_gradient().view(-1)
            refs.append(grad)
            for owner, offset, length in state.spans:
                by_rank[owner].append(grad.narrow(0, offset, length))
                if owner == self.rank:
                    local.append(state.local_gradient.view(-1))
            state.working = None
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            if self.check_for_nan:
                # Detect bad values at the producer, before scaling/reduction. Defer
                # the host/rerun check to the GA fence to preserve backward overlap.
                self.local_norms.append(torch.stack(torch._foreach_norm(refs)).amax())
            for idx, grad in zip(bucket, refs):
                scale = self.states[idx].scale
                if scale != 1.0:
                    grad.mul_(scale)
            # Equal, adjacent slices of a large Adam matrix can use one
            # reduce-scatter without packing or replicating temporary storage.
            sizes = [sum(t.numel() for t in by_rank.get(r, ())) for r in range(self.world)]
            width = max(sizes)
            if self._use_reduce_scatter(width, sum(sizes)):
                # The vocab matrix often straddles Adam's bucket-aligned owner
                # boundaries. Padding preserves the exact owner split with one NCCL
                # call. If already aligned, the contiguous source goes directly to NCCL.
                local_offset = 0
                if len(refs) == 1 and min(sizes) == width:
                    source = refs[0]
                elif (
                    len(refs) == 1
                    and len(by_rank) > 1
                    and all(sizes[r] == width for r in range(min(by_rank) + 1, max(by_rank)))
                ):
                    first = min(by_rank)
                    first_gap = width - sizes[first]
                    prefix = first * width + first_gap
                    suffix = self.world * width - prefix - refs[0].numel()
                    source = torch.nn.functional.pad(refs[0], (prefix, suffix))
                    if self.rank == first:
                        local_offset = first_gap
                    self.max_packed_bytes = max(self.max_packed_bytes, source.numel() * 4)
                else:
                    source = refs[0].new_empty(self.world * width)
                    for owner in range(self.world):
                        pieces = by_rank.get(owner, [])
                        start = owner * width
                        for piece in pieces:
                            source.narrow(0, start, piece.numel()).copy_(piece)
                            start += piece.numel()
                        source.narrow(0, start, width - sizes[owner]).zero_()
                    self.max_packed_bytes = max(self.max_packed_bytes, source.numel() * 4)
                result = source.new_empty(width)
                dist.reduce_scatter_tensor(
                    result, source, op=self.op, group=self.group, async_op=True
                ).wait()
                result = result.narrow(0, local_offset, sizes[self.rank])
            else:
                result = None
                writes = self.small_writes[self.next_bucket] if self.small_writes else {}
                for owner, pieces in sorted(by_rank.items()):
                    if owner in writes:
                        # Copy only these slices. A small tail of a large gradient must
                        # not keep the large working tensor alive until this group flushes.
                        torch._foreach_copy_(writes[owner], pieces)
                        if owner == self.rank:
                            local = []
                        continue
                    packed = pieces[0] if len(pieces) == 1 else torch.cat(pieces)
                    if self.world > 1:
                        dist.reduce(
                            packed,
                            dst=self.global_ranks[owner],
                            op=self.op,
                            group=self.group,
                            async_op=True,
                        ).wait()
                    if owner == self.rank:
                        result = packed
            if local:
                for target, reduced in zip(local, result.split([t.numel() for t in local])):
                    target.add_(reduced)
            if self.small_flushes:
                for owner, packed, targets, reduced in self.small_flushes[self.next_bucket]:
                    dist.reduce(
                        packed,
                        dst=self.global_ranks[owner],
                        op=self.op,
                        group=self.group,
                        async_op=True,
                    ).wait()
                    if targets:
                        torch._foreach_add_(targets, reduced)
            done = self.stream.record_event()
        self.pending.append((done, refs, sum(t.numel() * 4 for t in refs)))
        self.max_pending = max(self.max_pending, len(self.pending))
        self.published.update(bucket)
        self.next_bucket += 1
        self.launched_buckets += 1

    def end_microbatch(self):
        """Learn the first backward order and launch outstanding reductions."""
        if not self.active:
            return
        if self.buckets is None:
            self._learn_schedule()
        while self.next_bucket < len(self.buckets):
            self._launch_bucket(self.buckets[self.next_bucket])
        self.active = False
        self.microbatches += 1

    def finish(self):
        """Wait for outstanding communication and validate gradient norms."""
        self.end_microbatch()
        while self.pending:
            self._retire()
        if self.local_norms:
            from megatron.core.rerun_state_machine import get_rerun_state_machine

            maximum = torch.stack(self.local_norms).amax()
            rerun = get_rerun_state_machine()
            for reject, reason in ((torch.isnan, "NaN"), (torch.isinf, "Inf")):
                rerun.validate_result(
                    result=maximum,
                    rejection_func=reject,
                    message=f"found {reason} in FP32 dense grad norm before owner reduction",
                    tolerance=0.001,
                    fatal=True,
                )
            self.local_norms.clear()
        self.finalized = True

    def scale(self, factor):
        """Scale the gradient shards held on this rank."""
        for state in self.states:
            if state.local_gradient is not None:
                state.local_gradient.mul_(factor)
