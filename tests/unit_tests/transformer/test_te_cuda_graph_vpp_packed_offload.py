# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit tests for TE CUDA graph capture with multi-group fine-grained activation offloading."""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.activation_policy.offload import (
    fine_grained_activation_offload as offload_module,
)
from megatron.core.activation_policy.offload.fine_grained_activation_offload import (
    ChunkOffloadHandler,
    OffloadTensorGroup,
    PipelineOffloadManager,
)
from megatron.core.extensions.te_cuda_graphs import TECudaGraphMixin, TECudaGraphOffloadingInterface
from megatron.core.num_microbatches_calculator import (
    destroy_num_microbatches_calculator,
    init_num_microbatches_calculator,
)
from megatron.core.transformer import cuda_graphs as cuda_graphs_module
from megatron.core.transformer.cuda_graphs import (
    TECudaGraphHelper,
    _set_capture_end,
    _set_capture_start,
)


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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for graph capture.")
def test_packed_offload_capture_keeps_source_batch_bound(monkeypatch):
    """Two warmup offload packs must not shrink capture slots below four source microbatches."""
    PipelineOffloadManager.reset_instance()
    destroy_num_microbatches_calculator()
    try:
        init_num_microbatches_calculator(
            rank=0,
            global_batch_size=4,
            micro_batch_size=1,
            data_parallel_size=1,
            decrease_batch_size_if_needed=False,
        )
        mgr = PipelineOffloadManager.get_instance()
        # Simulate PP2 x VPP2 warmup that packed 4 source samples into 2 microbatches (4 chunks).
        for vp_stage in (0, 0, 1, 1):
            mgr.init_model_chunk_offload_handler(
                pp_rank=0,
                vp_size=2,
                vp_stage=vp_stage,
                min_offloaded_tensor_size=0,
                delta_offload_bytes_across_pp_ranks=0,
                activation_offload_fraction=1.0,
            )
            mgr.cur_forward_chunk().on_group_start_forward("core_attn")
        monkeypatch.setattr(
            offload_module, "print_offload_summary_table", lambda *args, **kwargs: None
        )
        mgr.reset()
        assert len(mgr._cached_chunks_forward) == 4

        pp_group = SimpleNamespace(size=lambda: 2, rank=lambda: 0)
        config = SimpleNamespace(
            overlap_moe_expert_parallel_comm=False,
            microbatch_group_size_per_vp_stage=2,
            cuda_graph_retain_backward_graph=False,
            cuda_graph_warmup_steps=1,
            fp8=None,
            fp4=None,
            fine_grained_activation_offloading=True,
            sequence_packing_scheduler="dp_balanced",
            cuda_graph_impl="transformer_engine",
            pipeline_model_parallel_size=2,
        )
        helper = object.__new__(TECudaGraphHelper)
        helper.pp_group = pp_group
        helper.tp_group = None
        helper.dp_cp_group = None
        helper.p2p_communicator = SimpleNamespace(
            pp_group=pp_group, virtual_pipeline_model_parallel_size=2
        )
        helper.config = config
        helper.num_model_chunks = 2
        helper.num_layers_per_chunk = [1, 1]
        helper._get_sample_arguments = lambda order, chunk_id_list: ([], {})

        monkeypatch.setattr(torch.distributed, "get_rank", lambda *args, **kwargs: 0)
        monkeypatch.setattr(
            cuda_graphs_module, "log_on_each_pipeline_stage", lambda **kwargs: None
        )

        _, kwargs = helper._get_cuda_graph_input_data()
        assert helper.num_microbatches == 4
        assert len(kwargs["_order"]) == 4 * 2 * 2

        # A later step with 4 packed microbatches must index all 4 captured slots without error.
        mixin = object.__new__(TECudaGraphMixin)
        mixin.config = config
        mixin.te_cuda_graphs = [object()] * helper.num_microbatches
        assert [mixin._te_cuda_graph_index(mb) for mb in range(4)] == [0, 1, 2, 3]
    finally:
        destroy_num_microbatches_calculator()
        PipelineOffloadManager.reset_instance()
