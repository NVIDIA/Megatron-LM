# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""One optimizer owner for a contiguous, twice-visited pipeline core."""

import hashlib
from contextlib import nullcontext
from datetime import timedelta
from functools import partial

import torch
import torch.distributed as dist


def _weight_storage(param):
    # TE's MXFP8 weights are compound tensors. Use the live row/column payload
    # and both scales, without dequantizing or reconstructing storage addresses.
    if isinstance(param, torch.nn.Parameter) and not (
        hasattr(param, 'split_into_quantized_tensors') or hasattr(param, 'get_metadata')
    ):
        # Some TE releases expose the storage subclass on Parameter.data.
        param = param.data
    if hasattr(param, 'split_into_quantized_tensors'):
        from megatron.core.fp8_utils import get_grouped_tensor_members

        for member in get_grouped_tensor_members(param, create_if_missing=True):
            yield from _weight_storage(member)
    elif hasattr(param, 'get_metadata') and hasattr(param, 'dequantize'):
        for field in param.get_metadata().values():
            if isinstance(field, torch.Tensor):
                yield field
    else:
        yield param.detach()


class CorePipelineReplica:
    """Pair matching PP lanes; PP1 owns every optimizer state, PP2 only compute weights.

    Both stages publish weights in ascending layer order at schedule entry. Only
    the consumer waits on an individual layer's publication before reading it.
    In the last local backward PP2 emits complete routed-expert groups in reverse
    execution order; all other gradients, including unused zero contributions,
    follow at the end. PP1 adds these raw gradients before its normal DP/CP
    reduction, clipping and optimizer step.
    """

    def __init__(self, layers, pp_group, grad_reduce_in_fp32=False):
        self.layers = tuple(layers)
        stage = dist.get_group_rank(pp_group, dist.get_rank())
        if stage not in (1, 2) or not self.layers:
            raise ValueError('The shared core must occupy pipeline ranks 1 and 2')
        pair = [dist.get_global_rank(pp_group, i) for i in (1, 2)]
        self.owner, self.peer = pair
        self.secondary = stage == 2
        backend = dist.get_backend(pp_group)
        self.groups = [
            dist.new_group(
                pair, backend=backend, timeout=timedelta(minutes=30), use_local_synchronization=True
            )
            for _ in range(2)
        ]
        self.params = []
        self.router_counts = []
        self.biases = []
        self.grad_batches = []
        self.expert_batches = 0
        self.grad_reduce_in_fp32 = grad_reduce_in_fp32
        self.weight_work = []
        self.grad_work = []
        self.receives = {}
        self.in_last_backward = False
        seen = set()
        names = []
        for layer in self.layers:
            named = [(n, p) for n, p in layer.named_parameters() if id(p) not in seen]
            seen.update(id(p) for _, p in named)
            self.params.append(tuple(p for _, p in named))
            names.append([(n, tuple(p.shape), str(p.dtype), p.requires_grad) for n, p in named])
            bias_group = []
            for module in layer.modules():
                bias = getattr(module, 'expert_bias', None)
                if bias is not None:
                    self.router_counts.append(module.local_tokens_per_expert)
                    bias_group.append(bias)
                    if self.secondary:
                        module.loop_core_replica_router = True
            self.biases.append(bias_group)
        # A compact signature prevents mismatched tensor counts/shapes from
        # silently cross-wiring layers or hanging the first data collective.
        signature = hashlib.sha256(repr(names).encode()).digest()
        self.device = self.params[0][0].device
        token = torch.tensor(list(signature), device=self.device, dtype=torch.uint8)
        other = token.clone()
        dist.broadcast(other, self.owner, group=self.groups[0])
        mismatch = (token != other).any().to(torch.int32)
        dist.all_reduce(mismatch, group=self.groups[0])
        if mismatch.item():
            raise ValueError('PP1 and PP2 shared core parameter schemas differ')
        dist.all_reduce(torch.zeros_like(mismatch), group=self.groups[1])

        # Parameters appear once even if MoK exposes the same weights through
        # several module aliases. Dense tensors follow the expert groups because
        # DSA intentionally skips some projections and the selector on visit 2.
        dense = []
        for params in reversed(self.params):
            expert = [p for p in params if p.requires_grad and not getattr(p, 'allreduce', True)]
            if expert:
                self.grad_batches.append(expert)
            dense_params = [p for p in params if p.requires_grad and getattr(p, 'allreduce', True)]
            if dense_params:
                dense.append(dense_params)
        self.expert_batches = len(self.grad_batches)
        self.grad_batches.extend(dense)
        self.membership = {
            id(p): index for index, batch in enumerate(self.grad_batches) for p in batch
        }

        if self.secondary:
            for index, layer in enumerate(self.layers):
                layer.register_forward_pre_hook(partial(self._before_layer, index))
            for params in self.params:
                for param in params:
                    param.loop_core_replica = True
                    param.shared = True
                    if not param.requires_grad:
                        continue
                    dtype = torch.float32 if grad_reduce_in_fp32 else param.dtype
                    param.main_grad = torch.zeros(param.shape, device=param.device, dtype=dtype)
                    param.grad_added_to_main_grad = False
                    param.register_post_accumulate_grad_hook(self._capture_grad)

    def _range(self, operation):
        if self.device.type == 'cuda':
            return torch.cuda.nvtx.range('loop_contiguous/' + operation)
        return nullcontext()

    def _broadcast(self, tensors, source, group):
        if self.device.type == 'cuda':
            with dist._coalescing_manager(group=group, device=self.device, async_ops=True) as work:
                for tensor in tensors:
                    dist.broadcast(tensor, source, group=group, async_op=True)
            return [work]
        return [dist.broadcast(t, source, group=group, async_op=True) for t in tensors]

    @torch.no_grad()
    def begin_step(self):
        """Publish current owner weights before the first PP2 forward of this step."""
        self.weight_work = []
        self.grad_work = []
        self.waited_layers = set()
        for i, params in enumerate(self.params):
            payload = [t for p in params for t in _weight_storage(p)]
            payload.extend(self.biases[i])
            role = 'recv' if self.secondary else 'send'
            with self._range(f'weight_{role}/layer{i}'):
                work = self._broadcast(payload, self.owner, self.groups[0]) if payload else []
            self.weight_work.append(work)
            for p in params:
                if not p.requires_grad:
                    continue
                if self.secondary:
                    p.grad_added_to_main_grad = False
                    p.main_grad.zero_()
                elif id(p) not in self.receives:
                    target = getattr(p, 'main_grad', None)
                    dtype = (
                        target.dtype
                        if target is not None
                        else (torch.float32 if self.grad_reduce_in_fp32 else p.dtype)
                    )
                    self.receives[id(p)] = torch.empty(p.shape, device=p.device, dtype=dtype)

    def _before_layer(self, index, module, inputs):
        if index not in self.waited_layers:
            with self._range(f'weight_wait/layer{index}'):
                for work in self.weight_work[index]:
                    work.wait()
            self.waited_layers.add(index)

    def wait_weights(self):
        """Wait until the shared-core parameters can be read locally."""
        for worklist in self.weight_work:
            for work in worklist:
                work.wait()

    def begin_final_backward(self):
        """Prepare the replica for the final backward pass of the step."""
        self.in_last_backward = True
        self.next_batch = 0
        self.pending = [len(batch) for batch in self.grad_batches]
        self.seen_final = set()
        self.post_gradient_receives()

    def post_gradient_receives(self):
        """Post receives for the remote contributions to the owned gradients."""
        if self.secondary or self.grad_work:
            return
        for index, batch in enumerate(self.grad_batches):
            payload = [self.receives[id(p)] for p in batch]
            with self._range(f'gradient_recv/batch{index}'):
                self.grad_work.append(self._broadcast(payload, self.peer, self.groups[1]))

    @torch.no_grad()
    def _capture_grad(self, p):
        if p.grad is not None and (
            not p.grad_added_to_main_grad or getattr(p, 'zero_out_wgrad', False)
        ):
            p.main_grad.add_(p.grad)
        p.grad = None
        if self.in_last_backward:
            index = self.membership[id(p)]
            if id(p) in self.seen_final:
                if index < self.next_batch:
                    raise RuntimeError(
                        'A core parameter received another gradient after it was sent'
                    )
                return
            self.seen_final.add(id(p))
            self.pending[index] -= 1
            while self.next_batch < self.expert_batches and not self.pending[self.next_batch]:
                self._send_next()

    def _send_next(self):
        payload = [p.main_grad for p in self.grad_batches[self.next_batch]]
        with self._range(f'gradient_send/batch{self.next_batch}'):
            self.grad_work.append(self._broadcast(payload, self.peer, self.groups[1]))
        self.next_batch += 1

    def end_final_backward(self):
        """Verify that every expected gradient transfer was issued."""
        if self.secondary:
            while self.next_batch < len(self.grad_batches):
                self._send_next()
        self.in_last_backward = False

    @torch.no_grad()
    def finish_gradients(self):
        """Join the PP transfer before DDP consumes the combined owner contributions."""
        if len(self.grad_work) != len(self.grad_batches):
            raise RuntimeError(
                'The final shared-core backward did not issue all gradient transfers'
            )
        for index, (batch, works) in enumerate(zip(self.grad_batches, self.grad_work)):
            with self._range(f'gradient_wait/batch{index}'):
                for work in works:
                    work.wait()
            if not self.secondary:
                for p in batch:
                    target = getattr(p, 'main_grad', None)
                    if target is None:
                        if p.grad is None:
                            p.grad = torch.zeros_like(p)
                        target = p.grad
                    target.add_(self.receives[id(p)])
        self.wait_weights()
        # The owner updates router bias exactly once from both visits' tokens.
        if self.router_counts:
            counts = torch.stack(self.router_counts)
            dist.reduce(counts, dst=self.owner, group=self.groups[1])
            if not self.secondary:
                for target, combined in zip(self.router_counts, counts.unbind()):
                    target.copy_(combined)
