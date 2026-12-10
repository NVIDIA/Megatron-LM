# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from contextlib import nullcontext
from unittest.mock import MagicMock, patch

import pytest
import torch

from megatron.core.full_cuda_graph import (
    FullCudaGraphWrapper,
    StaticBufferLoader,
    _release_full_cuda_graphs,
)


def _cpu_copy(src):
    """CPU stand-in for copy_tensors_in_struct, which moves tensors to CUDA."""
    if isinstance(src, dict):
        return {k: _cpu_copy(v) for k, v in src.items()}
    if isinstance(src, torch.Tensor):
        return src.clone().detach()
    return src


@pytest.fixture(autouse=True)
def cpu_static_loader():
    """Run StaticBufferLoader on CPU and restore the class-level state afterwards."""
    saved_buffers = StaticBufferLoader.static_buffers
    StaticBufferLoader.static_buffers = {'training': [], 'validation': []}
    with (
        patch("megatron.core.full_cuda_graph.torch.cuda.Stream", MagicMock),
        patch("megatron.core.full_cuda_graph.torch.cuda.stream", lambda _: nullcontext()),
        patch("megatron.core.full_cuda_graph.torch.cuda.current_stream", MagicMock),
        patch("megatron.core.full_cuda_graph.copy_tensors_in_struct", _cpu_copy),
        patch("megatron.core.full_cuda_graph.get_rerun_state_machine", MagicMock),
    ):
        yield
    StaticBufferLoader.static_buffers = saved_buffers


def _batch(value, rows=2):
    return {"tokens": torch.full((rows, 8), value, dtype=torch.long)}


@pytest.mark.parametrize("stage", ["training", "validation"])
def test_reset_cuda_graph_clears_static_buffers(stage):
    wrapper = FullCudaGraphWrapper(forward_backward_func=lambda **kw: None)
    wrapper.static_loader(_batch(7, rows=2), stage, 0)
    assert StaticBufferLoader.static_buffers[stage]

    FullCudaGraphWrapper.reset_cuda_graph(stage)
    assert StaticBufferLoader.static_buffers[stage] == []

    # A smaller batch after the reset gets a fresh buffer of its own shape.
    reused = wrapper.static_loader(_batch(7, rows=1), stage, 0)
    assert reused["tokens"].shape == (1, 8)


def test_reset_cuda_graph_for_one_stage_keeps_the_other():
    wrapper = FullCudaGraphWrapper(forward_backward_func=lambda **kw: None)
    wrapper.static_loader(_batch(1), 'training', 0)
    wrapper.static_loader(_batch(2), 'validation', 0)

    FullCudaGraphWrapper.reset_cuda_graph('validation')

    assert len(StaticBufferLoader.static_buffers['training']) == 1
    assert StaticBufferLoader.static_buffers['validation'] == []


def test_release_full_cuda_graphs_clears_static_buffers():
    wrapper = FullCudaGraphWrapper(forward_backward_func=lambda **kw: None)
    wrapper.static_loader(_batch(1), 'training', 0)
    wrapper.static_loader(_batch(2), 'validation', 0)

    _release_full_cuda_graphs()

    assert StaticBufferLoader.static_buffers == {'training': [], 'validation': []}
