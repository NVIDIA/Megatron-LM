# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Optimizer CUDA graph lifetime across RL rollout offload."""

import pytest
import torch

from megatron.core.optimizer import OptimizerConfig
from megatron.core.optimizer.optimizer import ChainedOptimizer, Float16OptimizerWithFloat16Params
from megatron.core.optimizer.optimizer_cuda_graph import OptimizerCudaGraphWrapper
from tests.unit_tests.test_utilities import Utils


@pytest.mark.parametrize("chained", [False, True])
def test_optimizer_graph_updates_restored_state(chained: bool) -> None:
    """After a rollout, eager warmup, capture and replay must all update the restored tensors."""
    Utils.initialize_distributed()
    weight = torch.nn.Parameter(torch.ones(8, device="cuda", dtype=torch.bfloat16))
    weight.main_grad = torch.empty_like(weight, dtype=torch.float32)
    inner = torch.optim.SGD([weight], lr=0.25, momentum=0.5, foreach=False)
    leaf = Float16OptimizerWithFloat16Params(
        inner,
        OptimizerConfig(bf16=True, clip_grad=0.0, optimizer_cuda_graph=True),
        grad_scaler=None,
        init_state_fn=lambda *_: None,
    )
    optimizer = ChainedOptimizer([leaf]) if chained else leaf
    # Capture the update without the chained gradient-norm reduction, which needs TE in a graph.
    optimizer.step = OptimizerCudaGraphWrapper(optimizer.step_with_ready_grads)
    master = weight.main_param
    expected = torch.ones_like(master)
    momentum = torch.zeros_like(master)

    try:
        for step in range(6):
            if step == 3:
                # Keep the original allocations live so restore cannot reuse their addresses.
                old_master = master.detach()
                old_momentum = inner.state[master]["momentum_buffer"]
                optimizer.offload_to_cpu()
                assert master.is_cpu
                optimizer.restore_from_cpu()
                assert master.data_ptr() != old_master.data_ptr()
                assert inner.state[master]["momentum_buffer"].data_ptr() != old_momentum.data_ptr()

            weight.main_grad.fill_(step + 1)
            optimizer.prepare_grads()
            optimizer.step()
            if step in (2, 5):
                assert optimizer.step.cuda_graph is not None

            momentum.mul_(0.5).add_(weight.main_grad)
            expected.add_(momentum, alpha=-0.25)
            torch.testing.assert_close(master, expected, rtol=0, atol=0)
            torch.testing.assert_close(weight, expected.bfloat16(), rtol=0, atol=0)
            torch.testing.assert_close(
                inner.state[master]["momentum_buffer"], momentum, rtol=0, atol=0
            )
    finally:
        del optimizer.step
