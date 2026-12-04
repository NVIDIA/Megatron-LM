# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron.core.inference.moe.megamoe import _kernel_config, _logical_scales, run_megamoe
from megatron.core.inference.utils import InferenceMode


def test_megamoe_uses_logical_scale_bytes_for_each_expert():
    # Two distinct experts and both row and column tiles expose a transposed
    # tile or a scale tensor accidentally broadcast across experts.
    logical = torch.randint(0, 255, (2, 256, 8), dtype=torch.uint8)
    swizzled = logical.reshape(2, 2, 4, 32, 2, 4).permute(0, 1, 4, 3, 2, 5).contiguous()
    packed = swizzled.view(torch.int32).reshape(2, 256, 2)
    weights = SimpleNamespace(scale=packed, logical_rows=256, logical_cols=256)
    assert torch.equal(_logical_scales(weights).view(torch.uint8), logical)


def test_megamoe_workspace_config(monkeypatch):
    """Resolve the public FlashInfer tuning knobs down to the kernel configuration."""
    pytest.importorskip("flashinfer.moe_ep")
    from flashinfer.moe_ep import FleetParams
    from flashinfer.moe_ep.backends.mega.kernel.sm107.validation import make_workspace_config

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 7))
    config = _kernel_config("cuda", 1024, 4)
    workspace = make_workspace_config(
        config,
        FleetParams(num_experts=32, max_tokens_per_rank=32, token_hidden_size=768),
        rank=0,
        world_size=4,
        quant_kind=config.kind,
        gate_up_clamp=None,
        overrides={},
    )
    assert workspace.activation == "clamped_relu2"


def test_mixed_precision_dispatch_updates_live_rows(monkeypatch):
    """A BF16 follower consumes metadata written by the MXFP8 synchronization owner."""
    from megatron.core.transformer.moe.moe_layer import MoELayer
    from megatron.core.transformer.moe.token_dispatcher_inference import NVLSAllGatherVDispatcher

    owner = Mock(spec=NVLSAllGatherVDispatcher)
    owner._runs_metadata_sync = True
    owner._real_token_count_tensor = None
    counts = []
    owner.update_metadata.side_effect = counts.append
    follower = Mock(spec=NVLSAllGatherVDispatcher)
    observed = []

    def dispatch_bf16(x, probs):
        observed.append(counts[-1])
        return x, probs

    follower.token_dispatch.side_effect = dispatch_bf16
    layer = SimpleNamespace(
        config=SimpleNamespace(overlap_dispatch_backward_with_experts_wgrad=False)
    )
    monkeypatch.setattr(InferenceMode, "megamoe_capacity", 4)
    for n in (4, 2):
        x, probs = torch.empty(n, 3), torch.ones(n, 1)
        for dispatcher, quantized in ((owner, True), (follower, False)):
            layer.token_dispatcher = dispatcher
            layer.experts = Mock(_uses_mxfp8_weights=quantized)
            MoELayer.dispatch(layer, x, probs)
            assert layer._use_megamoe == quantized
    assert counts == observed == [4, 2]
    monkeypatch.setattr(InferenceMode, "megamoe_capacity", 0)
    layer.token_dispatcher = owner
    MoELayer.dispatch(layer, x, probs)
    owner.token_dispatch.assert_called_once_with(x, probs)
    assert not layer._use_megamoe


def test_generic_refit_rejects_live_megamoe_plan():
    """The generic module refresh used by resharding must reject stale packed scales."""
    from megatron.core.resharding.execution import refresh_module_caches
    from megatron.core.transformer.moe.experts import InferenceGroupedMLP

    experts = InferenceGroupedMLP.__new__(InferenceGroupedMLP)
    torch.nn.Module.__init__(experts)
    experts._megamoe_plan = object()
    with pytest.raises(RuntimeError, match="restarting inference"):
        refresh_module_caches(experts)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires Rubin EP4")
def test_megamoe_decode_graph_bit_exact_replay(monkeypatch):
    """Replay two routing maps and restore the first, checking every returned byte."""
    from tests.unit_tests.test_utilities import Utils

    if torch.cuda.get_device_capability() != (10, 7) or Utils.world_size != 4:
        pytest.skip("requires four SM107 GPUs under torchrun")
    Utils.initialize_distributed()
    group = torch.distributed.group.WORLD

    def weight(rows, cols):
        w = torch.zeros((8, rows, cols), device="cuda", dtype=torch.bfloat16)
        w[:, 0, 0] = 1
        return SimpleNamespace(
            data=w.to(torch.float8_e4m3fn),
            logical_rows=rows,
            logical_cols=cols,
            scale=torch.full((8, rows, cols // 32), 127, dtype=torch.uint8, device="cuda").view(
                torch.int32
            ),
        )

    experts = SimpleNamespace(
        _fc1_weight=weight(1024, 768),
        _fc2_weight=weight(768, 1024),
        _megamoe_plan=None,
        config=SimpleNamespace(num_moe_experts=32, moe_router_topk=4),
    )
    x = torch.zeros((32, 768), dtype=torch.bfloat16, device="cuda")
    x[:, 0] = 1
    routes = (torch.arange(128, device="cuda").view(32, 4) + group.rank()) % 32
    dispatcher = SimpleNamespace(ep_group=group, routing_map=routes)
    probs = torch.full((32, 4), 0.25, device="cuda")
    monkeypatch.setattr(InferenceMode, "megamoe_capacity", 32)
    graph = torch.cuda.CUDAGraph()
    try:
        eager = run_megamoe(experts, dispatcher, x, probs).clone()
        assert torch.all(eager[:, 0] > 0)
        original = routes.clone()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            output = run_megamoe(experts, dispatcher, x, probs)
        graph.replay()
        assert torch.equal(output, eager)
        routes[::2].fill_(-1)
        graph.replay()
        assert torch.equal(output[1::2], eager[1::2])
        assert torch.count_nonzero(output[::2]) == 0
        routes.copy_(original)
        graph.replay()
        assert torch.equal(output, eager)
    finally:
        graph.reset()
        if experts._megamoe_plan is not None:
            experts._megamoe_plan.destroy()
