# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
from types import SimpleNamespace

import pytest
import torch

from megatron.core.optimizer.cpu_offloading.expert_grad_buffers import ExpertGradBufferWindow


class _Buffer:
    """Exercise the same shared-storage resize as compact DDP on an ordinary CPU tensor."""

    _is_layer_wise_buffer = True
    ddp_config = SimpleNamespace(use_distributed_optimizer=False)
    param_data = None
    grad_dtype = torch.bfloat16
    nccl_mem_pool = None
    extra_main_grads = ()

    def __init__(self):
        self.grad_data = torch.arange(32, dtype=torch.bfloat16)
        self.params = [torch.nn.Parameter(torch.ones(16, dtype=torch.bfloat16)) for _ in range(2)]
        for param, grad in zip(self.params, self.grad_data.chunk(2)):
            param.main_grad = grad
        self.size = self.grad_data.untyped_storage().nbytes()

    def offload_to_cpu(self, *, move_params, move_grads):
        assert not move_params and move_grads
        self.grad_data.untyped_storage().resize_(0)

    def reload_from_cpu(self, *, move_params, move_grads):
        assert not move_params and move_grads
        self.grad_data.untyped_storage().resize_(self.size)
        self.grad_data.zero_()


def _window(buffer):
    master = torch.nn.Parameter(torch.ones(16))
    master.grad = torch.ones_like(master)
    child = SimpleNamespace(float16_groups=[[buffer.params[0]]], get_parameters=lambda: [master])
    layerwise = SimpleNamespace(
        model_chunks=[SimpleNamespace(expert_parallel_buffers=[buffer])],
        chained_optimizers=[child],
        offload_optimizer_state_for_forward=lambda: None,
    )
    return ExpertGradBufferWindow(layerwise), master


def test_owner_gradient_and_arena_alias_survive_repeated_windows(monkeypatch):
    empty = torch.empty_like
    monkeypatch.setattr(
        torch, "empty_like", lambda t, *, device, pin_memory: empty(t, device=device)
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    stream = SimpleNamespace(synchronize=lambda: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    buffer = _Buffer()
    saved_views = [p.main_grad for p in buffer.params]
    window, master = _window(buffer)
    for value in (11, 13):
        buffer.grad_data.mul_(0).add_(value)
        master.grad = torch.full_like(master, value)
        window.evict()
        assert buffer.grad_data.untyped_storage().nbytes() == 0
        assert window.owners == [buffer.params[0]]
        assert buffer.params[0].main_grad.tolist() == [value] * 16
        assert buffer.params[0].main_grad is not saved_views[0]
        window.restore_before_gather()
        window.restore_before_gather()
        assert master.grad is None
        assert buffer.grad_data.untyped_storage().nbytes() == buffer.size
        assert all(param.main_grad is view for param, view in zip(buffer.params, saved_views))
        assert not torch.count_nonzero(buffer.grad_data)


@pytest.mark.parametrize("field", ["param_data", "nccl_mem_pool", "grad_dtype", "extra_main_grads"])
def test_rejects_public_or_incompatible_storage(field):
    buffer = _Buffer()
    setattr(
        buffer,
        field,
        {"grad_dtype": torch.float32, "extra_main_grads": [object()]}.get(field, object()),
    )
    with pytest.raises(ValueError, match="private, unregistered BF16"):
        _window(buffer)
