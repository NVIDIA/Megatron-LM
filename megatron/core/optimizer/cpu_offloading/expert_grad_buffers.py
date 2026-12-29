# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Release replicated expert gradients while compact LayerWise Muon updates its owners."""

from contextlib import contextmanager

import torch


class ExpertGradBufferWindow:
    """Own the transition between finalized gradients and synchronous parameter gather."""

    def __init__(self, layerwise):
        self.layerwise = layerwise
        self.buffers = []
        for chunk in layerwise.model_chunks:
            for buffer in chunk.expert_parallel_buffers:
                if not buffer._is_layer_wise_buffer:
                    continue
                if (
                    buffer.ddp_config.use_distributed_optimizer
                    or buffer.param_data is not None
                    or buffer.grad_dtype != torch.bfloat16
                    or buffer.nccl_mem_pool is not None
                    or buffer.extra_main_grads
                ):
                    raise ValueError(
                        "Expert gradient buffer offload requires private, unregistered BF16 "
                        "compact LayerWise gradient storage with no parameter aliases."
                    )
                self.buffers.append(buffer)
        if not self.buffers:
            raise ValueError("Expert gradient buffer offload found no compact expert buffers.")
        targets = {param for buffer in self.buffers for param in buffer.params}
        self.owners = [
            param
            for child in layerwise.chained_optimizers
            for group in getattr(child, "float16_groups", ())
            for param in group
            if param in targets
        ]
        self.old_views = {}
        self.released = []

    def evict(self):
        """Keep this rank's reduced BF16 owner gradients, then release the replica arena."""
        torch.cuda.synchronize()
        saved = {}
        for param in self.owners:
            original = param.main_grad
            # These snapshots are short-lived. Using the pinned host allocator leaves
            # an extra owner-sized cache resident alongside persistent FP32 masters, Muon
            # momentum and activation checkpoints after the optimizer's first real update.
            saved[param] = original.to(device="cpu", copy=True)
            self.old_views[param] = original
        for buffer in self.buffers:
            buffer.offload_to_cpu(move_params=False, move_grads=True)
            self.released.append(buffer)
        while saved:
            param, host = saved.popitem()
            param.main_grad = host.to(device=self.old_views[param].device)
            del host
        # Native optimizer conversion, clipping, norm and update operate on these BF16 values.

    def restore_before_gather(self):
        """Release temporary owner storage and rebuild the compact gather arena."""
        if not self.released:
            return
        for child in self.layerwise.chained_optimizers:
            for param in child.get_parameters():
                param.grad = None
        for param, original in self.old_views.items():
            param.main_grad = original
        self.layerwise.offload_optimizer_state_for_forward()
        # Canonical pinned CPU master bindings are readable after the D2H stream completes.
        torch.cuda.synchronize()
        for buffer in self.released:
            buffer.reload_from_cpu(move_params=False, move_grads=True)
        self.released.clear()
        self.old_views.clear()


@contextmanager
def expert_grad_buffer_window(optimizer):
    """Enter after rerun decisions, gradient checkpointing and pre-update observers."""
    from ..layer_wise_optimizer import LayerWiseDistributedOptimizer

    candidates = [optimizer, *getattr(optimizer, "chained_optimizers", ())]
    layers = [child for child in candidates if isinstance(child, LayerWiseDistributedOptimizer)]
    if len(layers) != 1:
        raise ValueError("Expert gradient buffer offload requires one compact LayerWise optimizer.")
    layerwise = layers[0]
    window = ExpertGradBufferWindow(layerwise)
    if getattr(layerwise, "_expert_grad_buffer_window", None) is not None:
        raise RuntimeError("An expert gradient buffer update is already active.")
    layerwise._expert_grad_buffer_window = window
    try:
        window.evict()
        optimizer.prefetch_optimizer_state_for_gradient_finalization()
        yield
    finally:
        # Found-inf, norm skip or pre-update failure can bypass the native parameter gather.
        try:
            window.restore_before_gather()
        finally:
            layerwise._expert_grad_buffer_window = None
