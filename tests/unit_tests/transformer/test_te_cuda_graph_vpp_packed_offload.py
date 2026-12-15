# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit tests for TE CUDA graph capture with multi-group fine-grained activation offloading."""

import pytest
import torch

from megatron.core.activation_policy.offload.fine_grained_activation_offload import (
    ChunkOffloadHandler,
    OffloadTensorGroup,
    PipelineOffloadManager,
)
from megatron.core.extensions.te_cuda_graphs import TECudaGraphOffloadingInterface
from megatron.core.transformer.cuda_graphs import _set_capture_end, _set_capture_start


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for graph capture.")
def test_cuda_graph_capture_offload_stream_sync():
    """Capture skips uncaptured offload streams and joins an h2d_stream forked inside capture."""
    PipelineOffloadManager.reset_instance()
    try:
        mgr = PipelineOffloadManager.get_instance()
        iface = TECudaGraphOffloadingInterface.get_instance()
        chunk = ChunkOffloadHandler(0, None)
        mgr._cur_backward_chunk = chunk

        stream = torch.cuda.Stream()
        x = torch.ones(4, device="cuda", requires_grad=True)
        src = torch.full((4,), 3.0, device="cuda")
        dst = torch.zeros(4, device="cuda")

        # Warm up autograd on capture stream before CUDA graph capture.
        with torch.cuda.stream(stream):
            iface.backward_record(x).sum().backward()
            iface.forward_record()
            x.grad.zero_()
        torch.cuda.synchronize()

        # 1. Resident capture: uncaptured d2h/h2d streams must not trigger capture isolation error.
        g_resident = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_resident, stream=stream):
            y = iface.backward_record(x)
            iface.forward_record()
            y.sum().backward()
        g_resident.replay()
        torch.cuda.synchronize()

        # 2. Intra-graph reload: forked h2d_stream must be joined by on_group_commit_backward.
        chunk._reloading_group = [OffloadTensorGroup("core_attn")]
        g_reload = torch.cuda.CUDAGraph()
        _set_capture_start()
        try:
            with torch.cuda.graph(g_reload, stream=stream):
                mgr.h2d_stream.wait_stream(stream)
                with torch.cuda.stream(mgr.h2d_stream):
                    dst.copy_(src)
                chunk.on_group_commit_backward("core_attn")
        finally:
            _set_capture_end()
        assert chunk._reloading_group == []
        g_reload.replay()
        torch.cuda.synchronize()
        assert torch.equal(dst, src)
    finally:
        PipelineOffloadManager.reset_instance()
