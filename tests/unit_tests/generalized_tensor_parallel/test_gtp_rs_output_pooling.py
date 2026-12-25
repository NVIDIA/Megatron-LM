# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Reduce-scatter output buffer pooling under full-iteration CUDA graphs."""

import pytest
import torch

from megatron.core.full_cuda_graph import FullCudaGraphWrapper
from megatron.core.tensor_parallel import generalized_tensor_parallelism as gtp
from tests.unit_tests.generalized_tensor_parallel.gtp_test_utils import (
    _torchrun_dist_init,
    reset_gtp_globals,
)


@pytest.mark.parametrize(
    "graphed, full_iteration, pooled",
    [
        (False, False, True),
        (False, True, True),
        # Independently replayed per-layer graphs may overlap: keep the buffer.
        (True, False, False),
        # One graph with a fixed order: pool the buffer as eager does.
        (True, True, True),
    ],
)
def test_reduce_scatter_output_pooling(monkeypatch, graphed, full_iteration, pooled):
    """A graphed reduce-scatter output is exclusive only under per-layer graphs."""
    monkeypatch.setattr(gtp, "_FULL_ITERATION", full_iteration)
    monkeypatch.setattr(gtp, "_chain_is_graphed", lambda chain_id: graphed)
    cache = gtp.GTPWeightCache()
    key = ("rs", "key")
    buf = torch.empty(4)
    cache._slots[0] = gtp._TicketSlot(
        key=key, param=None, dtype=torch.float32, reduce_scatter=True, fwd=False, buf=buf
    )
    cache.release(0)
    if pooled:
        assert cache._slots[0].buf is None
        assert len(cache._pool[key]) == 1 and cache._pool[key][0] is buf
    else:
        assert cache._slots[0].buf is buf
        assert not cache._pool[key]


def test_full_iteration_pooled_reduce_scatter_outputs_replay_correctly(monkeypatch):
    """Same-key weights share a pooled RS output inside a full-iteration graph, and the replays
    still deliver each weight's own gradient.

    Each async reduce-scatter is added into main_grad when the next one is issued, so the third
    weight takes the output buffer the first one released. If the third collective could write
    it before the first weight's addition had read it, the replayed main_grad values would be
    wrong.
    """
    group = torch.distributed.group.WORLD
    world_size, rank = group.size(), group.rank()
    monkeypatch.setattr("megatron.core.full_cuda_graph.get_all_rng_states", lambda: {})
    monkeypatch.setattr(gtp, "_wgrad_buf_pool", {})
    monkeypatch.setattr(gtp, "_FULL_ITERATION", True)
    monkeypatch.setattr(gtp.GTP_CONFIG, "async_reduction", True)
    # Per-token loss skips the 1/world pre-scale, so the expected sums are exact.
    monkeypatch.setattr(gtp.GTP_CONFIG, "calculate_per_token_loss", True)
    monkeypatch.setattr(gtp.GTP_CONFIG, "check_param_states", False)
    assert not gtp.uses_gtp_symm_pool(group, collective="rs")

    module = torch.nn.Module()
    names = [f"weight{i}" for i in range(3)]
    for name in names:
        module.register_parameter(
            name,
            torch.nn.Parameter(
                torch.zeros((64 * world_size, 64), dtype=torch.bfloat16, device="cuda")
            ),
        )
    gtp.wrap_module_params_gtp(module, names, group)
    gtp.classify_gtp_chains(module)
    weights = [getattr(module, name) for name in names]
    for weight in weights:
        weight.prev_w = object()  # Keep each reduction asynchronous until the next one.
        weight.main_grad = torch.zeros(weight.shape, dtype=torch.float32, device="cuda")
    sources = [torch.empty(weights[0]._unsharded_shape, device="cuda") for _ in weights]

    cache = gtp.get_global_GTP_cache()
    captured_outputs = []
    cache_get = cache.get

    def recording_get(ticket):
        buffer = cache_get(ticket)
        if torch.cuda.is_current_stream_capturing() and cache._slots[ticket].reduce_scatter:
            captured_outputs.append((ticket, buffer.data_ptr()))
        return buffer

    monkeypatch.setattr(cache, "get", recording_get)

    def forward_backward_func(**_):
        for weight in weights:
            weight.main_grad.zero_()
        for weight, source in zip(weights, sources):
            buffer = weight.get_wgrad_tensor()
            buffer.copy_(source)
            weight.wgrad_reduce_scatter(buffer)
        gtp._collect_inflight_wgrad_reduce_scatters()
        torch.cuda.current_stream().wait_stream(weights[0]._cached_rs_stream)
        return [{"loss": weights[0].main_grad}]

    wrapper = FullCudaGraphWrapper(forward_backward_func, cuda_graph_warmup_steps=1)
    wrapper.reset_cuda_graph()
    kwargs = dict(
        model=[torch.nn.Identity()],
        data_iterator=None,
        num_microbatches=1,
        seq_length=1,
        forward_only=False,
    )
    try:
        for step in range(6):  # eager warmup, capture, replays
            for index, source in enumerate(sources):
                source.fill_((rank + 1 + step) * (index + 1))
            wrapper(**kwargs)
            torch.cuda.synchronize()
            ranks_sum = world_size * (world_size + 1) / 2 + world_size * step
            for index, weight in enumerate(weights):
                torch.testing.assert_close(
                    weight.main_grad,
                    torch.full_like(weight.main_grad, (index + 1) * ranks_sum),
                    atol=0,
                    rtol=0,
                )
            if step == 1:
                pointers = {}
                for ticket, pointer in captured_outputs:
                    pointers.setdefault(ticket, pointer)
                first, second, third = (pointers[w._rs_ticket] for w in weights)
                # The third weight's output reuses the storage the first one released.
                assert first == third and second != first, pointers
    finally:
        torch.cuda.synchronize()
        wrapper.reset_cuda_graph()
