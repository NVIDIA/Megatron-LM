# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer


def _make_stub_distrib_optimizer(param, inner_optimizer):
    stub = DistributedOptimizer.__new__(DistributedOptimizer)
    stub.optimizer = inner_optimizer
    stub.grad_scaler = None
    stub.ddp_config = SimpleNamespace(use_megatron_fsdp=False)
    stub.gbuf_ranges = [{"gbuf": {"param_map": {param: {}}}}]
    stub.per_model_buffers = [[SimpleNamespace(param_index_map={param: 0})]]
    stub.model_chunks = []
    stub.data_parallel_group = MagicMock()
    stub.get_main_grads_for_grad_norm = lambda: []
    return stub


def test_state_dict_with_empty_native_optimizer_state(monkeypatch):
    """Resuming torch_dist calls state_dict() before any step() has populated state."""
    import megatron.core.optimizer.distrib_optimizer as distrib_mod

    monkeypatch.setattr(distrib_mod, "HAVE_APEX_OR_TE", False)

    param = torch.nn.Parameter(torch.randn(4, 4))
    inner_opt = torch.optim.AdamW([param], lr=1e-3)
    assert len(inner_opt.state) == 0

    distrib_opt = _make_stub_distrib_optimizer(param, inner_opt)
    sd = distrib_opt.state_dict()

    assert "optimizer" in sd
    assert len(sd["optimizer"]["param_groups"]) == 1
    assert "step" not in sd["optimizer"]["param_groups"][0]


def test_state_dict_with_populated_native_optimizer_state(monkeypatch):
    """Populated native optimizer state still exports scalar step onto param_groups."""
    import megatron.core.optimizer.distrib_optimizer as distrib_mod

    monkeypatch.setattr(distrib_mod, "HAVE_APEX_OR_TE", False)

    param = torch.nn.Parameter(torch.randn(4, 4))
    inner_opt = torch.optim.AdamW([param], lr=1e-3)
    param.grad = torch.ones_like(param)
    inner_opt.step()

    distrib_opt = _make_stub_distrib_optimizer(param, inner_opt)
    sd = distrib_opt.state_dict()

    assert sd["optimizer"]["param_groups"][0]["step"] == 1.0
