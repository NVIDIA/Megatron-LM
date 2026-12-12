# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit tests for TE CUDA graph capture with VPP/packed fine-grained activation offloading."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

import megatron.core.transformer.cuda_graphs as cuda_graphs
from megatron.core.extensions.te_cuda_graphs import (
    TECudaGraphBackwardReloadSyncFunction,
    TECudaGraphOffloadingInterface,
)
from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
    PipelineOffloadManager,
)


class _FakeManager:
    def __init__(self, d2h_stream, h2d_stream):
        self.d2h_stream = d2h_stream
        self.h2d_stream = h2d_stream


def test_forward_record_skips_wait_when_d2h_stream_not_capturing(monkeypatch):
    """During graph capture, forward_record must not wait on an uncaptured d2h_stream."""
    cur_stream = MagicMock()
    d2h_stream = MagicMock()
    h2d_stream = MagicMock()
    mgr = _FakeManager(d2h_stream=d2h_stream, h2d_stream=h2d_stream)
    iface = TECudaGraphOffloadingInterface(mgr)

    monkeypatch.setattr(torch.cuda, "current_stream", lambda: cur_stream)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(TECudaGraphOffloadingInterface, "_stream_is_capturing", staticmethod(lambda s: False))

    iface.forward_record()
    cur_stream.record_event.assert_called_once_with(iface.cuda_graph_event())
    cur_stream.wait_stream.assert_not_called()

    monkeypatch.setattr(TECudaGraphOffloadingInterface, "_stream_is_capturing", staticmethod(lambda s: True))
    iface.forward_record()
    cur_stream.wait_stream.assert_called_once_with(d2h_stream)


def test_backward_record_skips_wait_when_h2d_stream_not_capturing(monkeypatch):
    """During graph capture, backward reload sync must not wait on an uncaptured h2d_stream."""
    cur_stream = MagicMock()
    h2d_stream = MagicMock()
    mgr = _FakeManager(d2h_stream=MagicMock(), h2d_stream=h2d_stream)
    iface = TECudaGraphOffloadingInterface(mgr)

    monkeypatch.setattr(TECudaGraphOffloadingInterface, "get_instance", classmethod(lambda cls: iface))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: cur_stream)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(TECudaGraphOffloadingInterface, "_stream_is_capturing", staticmethod(lambda s: False))

    grad = torch.ones(2)
    (out,) = TECudaGraphBackwardReloadSyncFunction.backward(SimpleNamespace(), grad)
    assert out is grad
    cur_stream.record_event.assert_called_once_with(iface.cuda_graph_event())
    cur_stream.wait_stream.assert_not_called()

    monkeypatch.setattr(TECudaGraphOffloadingInterface, "_stream_is_capturing", staticmethod(lambda s: True))
    TECudaGraphBackwardReloadSyncFunction.backward(SimpleNamespace(), grad)
    cur_stream.wait_stream.assert_called_once_with(h2d_stream)


def test_capture_num_microbatches_matches_recorded_offload_chunks(monkeypatch):
    """Packed PP/VPP capture aligns num_microbatches with recorded warmup offload chunks."""
    mgr = SimpleNamespace(_cached_chunks_forward=[object()] * (16 * 4))
    monkeypatch.setattr(PipelineOffloadManager, "get_instance", classmethod(lambda cls: mgr))
    monkeypatch.setattr(cuda_graphs, "get_num_microbatches", lambda: 32)

    captured_n = None

    def fake_get_pp_rank_mbs(num_microbatches, *args, **kwargs):
        nonlocal captured_n
        captured_n = num_microbatches
        raise StopIteration

    monkeypatch.setattr(
        "megatron.core.pipeline_parallel.schedules.get_pp_rank_microbatches",
        fake_get_pp_rank_mbs,
    )

    helper = cuda_graphs.TECudaGraphHelper.__new__(cuda_graphs.TECudaGraphHelper)
    helper.pp_group = SimpleNamespace(size=lambda: 2)
    helper.num_model_chunks = 4
    helper.p2p_communicator = None
    helper.config = SimpleNamespace(
        overlap_moe_expert_parallel_comm=False,
        fine_grained_activation_offloading=True,
        microbatch_group_size_per_vp_stage=2,
    )
    with pytest.raises(StopIteration):
        helper._get_cuda_graph_input_data()
    assert helper.num_microbatches == 16
    assert captured_n == 16


def test_commit_backward_joins_capturing_h2d_stream(monkeypatch):
    """Under graph capture, on_group_commit_backward joins h2d_stream if it is capturing."""
    import contextlib
    import megatron.core.activation_policy.offload.fine_grained_activation_offload as fgao

    cur_stream = MagicMock()
    h2d_stream = MagicMock()
    group = SimpleNamespace(_name="core_attn", wait_reload_event=MagicMock())

    chunk = fgao.ChunkOffloadHandler.__new__(fgao.ChunkOffloadHandler)
    chunk.do_offload = True
    chunk.h2d_stream = h2d_stream
    chunk._reloading_group = [group]

    mgr = SimpleNamespace(cur_backward_chunk=lambda: chunk)
    monkeypatch.setattr(fgao.PipelineOffloadManager, "get_instance", classmethod(lambda cls: mgr))
    monkeypatch.setattr(fgao, "is_graph_capturing", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: cur_stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)

    chunk.on_group_commit_backward("core_attn")
    cur_stream.wait_stream.assert_called_once_with(h2d_stream)
    group.wait_reload_event.assert_not_called()
    assert chunk._reloading_group == []
