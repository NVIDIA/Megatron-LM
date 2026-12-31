# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Configurable wgrad reduce-scatter depth, async chain-head RS, and schedule-boundary drain."""

import contextlib
from types import SimpleNamespace

import pytest
import torch

from megatron.core.enums import ModelType
from megatron.core.full_cuda_graph import FullCudaGraphWrapper
from megatron.core.model_parallel_config import ModelParallelConfig
from megatron.core.pipeline_parallel import schedules
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel import generalized_tensor_parallelism as gtp
from megatron.core.tensor_parallel import gtp_api, gtp_placements
from megatron.core.tensor_parallel.gtp_symmetric_memory import (
    deregister_and_clear_gtp_symm_pools,
    register_gtp_symm_pool,
)
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.generalized_tensor_parallel.gtp_test_utils import (  # noqa: F401
    _torchrun_dist_init,
    reset_gtp_globals,
)


@pytest.mark.parametrize("lag", [1, 2, 3])
def test_full_iteration_wgrad_reduce_scatter_lag_k(monkeypatch, lag):
    """Lag-K keeps up to K async reduce-scatters in flight and replays each gradient accurately."""
    group = torch.distributed.group.WORLD
    world_size, rank = group.size(), group.rank()
    monkeypatch.setattr("megatron.core.full_cuda_graph.get_all_rng_states", lambda: {})
    monkeypatch.setattr(gtp, "_wgrad_buf_pool", {})
    monkeypatch.setattr(gtp, "_FULL_ITERATION", True)
    monkeypatch.setattr(gtp.GTP_CONFIG, "async_reduction", True)
    monkeypatch.setattr(gtp.GTP_CONFIG, "wgrad_finalize_depth", lag)
    monkeypatch.setattr(gtp.GTP_CONFIG, "calculate_per_token_loss", True)
    monkeypatch.setattr(gtp.GTP_CONFIG, "check_param_states", False)

    module = torch.nn.Module()
    num_weights = lag + 2
    names = [f"weight{i}" for i in range(num_weights)]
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
        weight.prev_w = object()
        weight.main_grad = torch.zeros(weight.shape, dtype=torch.float32, device="cuda")
    sources = [torch.empty(weights[0]._unsharded_shape, device="cuda") for _ in weights]

    queue_depths = []

    def forward_backward_func(**_):
        for weight in weights:
            weight.main_grad.zero_()
        for weight, source in zip(weights, sources):
            buffer = weight.get_wgrad_tensor()
            buffer.copy_(source)
            weight.wgrad_reduce_scatter(buffer)
            if not torch.cuda.is_current_stream_capturing():
                queue_depths.append(len(gtp._INFLIGHT_WGRAD_RS[weight.chain_id]))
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
        for step in range(5):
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
        assert max(queue_depths) == lag
    finally:
        torch.cuda.synchronize()
        wrapper.reset_cuda_graph()


def test_full_iteration_wgrad_rs_lag_registered_symm_pool_reuse(monkeypatch):
    """Registered-pool lag-K replay recycles one symmetric buffer behind a delayed RS."""
    world_size = torch.distributed.get_world_size()
    rank = torch.distributed.get_rank()
    if not gtp.HAVE_TE or world_size < 2:
        pytest.skip("requires TransformerEngine GTP and at least two ranks")

    lag = 3
    num_weights = lag + 2
    group = torch.distributed.new_group(list(range(world_size)))
    wrapper = None
    try:
        monkeypatch.setattr("megatron.core.full_cuda_graph.get_all_rng_states", lambda: {})
        monkeypatch.setattr(gtp, "_FULL_ITERATION", True)
        monkeypatch.setattr(gtp.GTP_CONFIG, "async_reduction", True)
        monkeypatch.setattr(gtp.GTP_CONFIG, "wgrad_finalize_depth", lag)
        monkeypatch.setattr(gtp.GTP_CONFIG, "calculate_per_token_loss", True)
        monkeypatch.setattr(gtp.GTP_CONFIG, "reduce_scatter_with_fp32_accumulation", False)
        monkeypatch.setattr(gtp.GTP_CONFIG, "check_param_states", False)

        orig_reduce_scatter = gtp_placements.reduce_scatter_along_first_dim
        rs_calls = 0

        def delayed_reduce_scatter(*args, **kwargs):
            nonlocal rs_calls
            rs_calls += 1
            torch.cuda._sleep(20_000_000)
            return orig_reduce_scatter(*args, **kwargs)

        monkeypatch.setattr(
            gtp_placements, "reduce_scatter_along_first_dim", delayed_reduce_scatter
        )

        register_gtp_symm_pool(group)
        module = torch.nn.Module()
        names = [f"weight{i}" for i in range(num_weights)]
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
            weight.prev_w = object()
            weight.main_grad = torch.zeros(weight.shape, dtype=torch.float32, device="cuda")
        sources = [torch.empty(weights[0]._unsharded_shape, device="cuda") for _ in weights]

        pointers = []
        queue_depths = []

        def forward_backward_func(**_):
            for weight in weights:
                weight.main_grad.zero_()
            for weight, source in zip(weights, sources):
                buffer = weight.get_wgrad_tensor()
                assert getattr(weight._wgrad_symm_slot, "_gtp_symm_group", None) is group
                pointers.append(buffer.data_ptr())
                # Overwriting the recycled buffer must wait on the prior weight's rs_event.
                buffer.copy_(source)
                weight.wgrad_reduce_scatter(buffer)
                if not torch.cuda.is_current_stream_capturing():
                    queue_depths.append(len(gtp._INFLIGHT_WGRAD_RS[weight.chain_id]))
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
        for step in range(5):
            for index, source in enumerate(sources):
                source.fill_((rank + 1 + step) * (index + 1))
            wrapper(**kwargs)
            torch.cuda.synchronize()
            ranks_sum = world_size * (world_size + 1) // 2 + world_size * step
            for index, weight in enumerate(weights):
                assert torch.equal(
                    weight.main_grad, torch.full_like(weight.main_grad, (index + 1) * ranks_sum)
                )
        assert len(pointers) == 2 * num_weights
        assert len(set(pointers)) == 1
        assert rs_calls == 2 * num_weights
        assert max(queue_depths) == lag
    finally:
        torch.cuda.synchronize()
        if wrapper is not None:
            wrapper.reset_cuda_graph()
        deregister_and_clear_gtp_symm_pools()
        torch.distributed.destroy_process_group(group)


def test_gtp_remat_wgrad_rs_lag_config(monkeypatch):
    """ModelParallelConfig validates gtp_remat_wgrad_rs_lag and recipe config applies it."""
    monkeypatch.setattr(gtp.GTP_CONFIG, "wgrad_finalize_depth", 4)
    with pytest.raises(ValueError, match="gtp_remat_wgrad_rs_lag must be >= 1"):
        ModelParallelConfig(gtp_remat_wgrad_rs_lag=0)
    cfg = ModelParallelConfig(gtp_remat_wgrad_rs_lag=6)
    gtp.configure_gtp_remat_from_recipe(wgrad_finalize_depth=cfg.gtp_remat_wgrad_rs_lag)
    assert gtp.GTP_CONFIG.wgrad_finalize_depth == 6


@pytest.mark.parametrize(
    "async_reduction, async_op_arg, expected_async",
    [(True, None, True), (False, None, False), (True, False, False)],
)
def test_chain_head_wgrad_rs_follows_async_reduction_config(
    monkeypatch, async_reduction, async_op_arg, expected_async
):
    """Chain-head (prev_w is None) wgrad RS stays async whenever async_reduction is enabled."""
    from collections import defaultdict

    monkeypatch.setattr(gtp.GTP_CONFIG, "async_reduction", async_reduction)
    monkeypatch.setattr(gtp.GTP_CONFIG, "wgrad_finalize_depth", 4)
    monkeypatch.setattr(gtp, "_FULL_ITERATION", False)
    monkeypatch.setattr(gtp, "_INFLIGHT_WGRAD_RS", defaultdict(list))
    monkeypatch.setattr(gtp, "_INFLIGHT_WGRAD_RS_AT_FENCE", [])
    monkeypatch.setattr(gtp, "_inflight_comm_params", set())
    monkeypatch.setattr(gtp, "_chain_is_grouped", lambda cid: False)
    monkeypatch.setattr(gtp, "_chain_is_graphed", lambda cid: False)
    monkeypatch.setattr(gtp, "get_rs_stream", lambda cid, group: None)
    monkeypatch.setattr(gtp, "register_capture_comm", lambda *args, **kwargs: None)

    seen_async = []

    class _Stub:
        pass

    stub = _Stub()
    stub.prev_w = None
    stub.chain_id = "chain_head_test"
    stub.group = None
    stub._wgrad_accum_buf = None
    stub._wgrad_input_bufs = None
    stub._wgrad_rs_handle = None
    stub.main_grad = torch.zeros(1)
    stub.rs_event = SimpleNamespace(record=lambda: None)
    stub._drain_own_reduce_scatter = lambda: None
    stub._max_inflight_wgrad_rs = lambda: gtp.GTPShardedParam._max_inflight_wgrad_rs(stub)
    stub._record_wgrad_ring_slots_ready = lambda: None
    stub._release_wgrad_scratch = lambda ready_event=None: None
    stub._handle_megatron_grad_accum = lambda p: None
    stub._finalize_pending_wgrad_rs = lambda: None
    stub._reduce_scatter = lambda grads, async_op=False, nvtx_label=None: (
        seen_async.append(async_op) or ([torch.zeros(1)], object() if async_op else None, None)
    )
    stub._weights = [stub]

    gtp.GTPShardedParam.wgrad_reduce_scatter(stub, torch.zeros(1), async_op=async_op_arg)
    assert seen_async == [expected_async]
    if expected_async:
        assert gtp._INFLIGHT_WGRAD_RS["chain_head_test"] == [stub]
    else:
        assert not any(gtp._INFLIGHT_WGRAD_RS.values())


class _ChainHeadWgradRSOp(torch.autograd.Function):
    """Minimal autograd op whose backward issues an async GTP wgrad reduce-scatter."""

    @staticmethod
    def forward(ctx, dummy_in, weight, source):
        ctx.weight = weight
        ctx.source = source
        return dummy_in.clone()

    @staticmethod
    def backward(ctx, grad_out):
        buf = ctx.weight.get_wgrad_tensor()
        buf.copy_(ctx.source)
        ctx.weight.wgrad_reduce_scatter(buf)
        return grad_out, None, None


def test_full_iteration_schedule_drains_gtp_rs_once_at_no_sync_exit(monkeypatch):
    """Schedule drains deferred chain-head RS once before no_sync exits, not per microbatch."""
    group = torch.distributed.group.WORLD
    world_size, rank = group.size(), group.rank()
    monkeypatch.setattr("megatron.core.full_cuda_graph.get_all_rng_states", lambda: {})
    monkeypatch.setattr(gtp, "_wgrad_buf_pool", {})
    monkeypatch.setattr(gtp, "_FULL_ITERATION", True)
    monkeypatch.setattr(gtp.GTP_CONFIG, "async_reduction", True)
    monkeypatch.setattr(gtp.GTP_CONFIG, "wgrad_finalize_depth", 4)
    monkeypatch.setattr(gtp.GTP_CONFIG, "calculate_per_token_loss", True)
    monkeypatch.setattr(gtp.GTP_CONFIG, "check_param_states", False)

    sync_enabled = True
    grad_ready_states = []
    capture_mb1_inflight = []
    mb_counter = 0

    @contextlib.contextmanager
    def fake_no_sync():
        nonlocal sync_enabled
        sync_enabled = False
        try:
            yield
        finally:
            sync_enabled = True

    module = torch.nn.Module()
    module.register_parameter(
        "weight",
        torch.nn.Parameter(torch.zeros((64 * world_size, 64), dtype=torch.bfloat16, device="cuda")),
    )
    gtp.wrap_module_params_gtp(module, ["weight"], group)
    gtp.classify_gtp_chains(module)
    weight = module.weight
    weight.prev_w = None
    weight.main_grad = torch.zeros(weight.shape, dtype=torch.float32, device="cuda")
    weight.register_grad_accum_hook(None, lambda: grad_ready_states.append(sync_enabled))

    def finalize_grads(*_args, **_kwargs):
        gtp.wait_for_gtp_grad_reduction_on_current_stream()

    config = TransformerConfig(
        num_layers=1,
        hidden_size=64,
        num_attention_heads=1,
        gtp_weight_remat_size=max(2, world_size),
        no_sync_func=fake_no_sync,
        finalize_model_grads_func=finalize_grads,
        calculate_per_token_loss=True,
    )
    module.config = config
    module.model_type = ModelType.encoder_or_decoder
    module.set_input_tensor = lambda _x: None

    sources = [torch.empty(weight._unsharded_shape, device="cuda") for _ in range(3)]
    dummy_in = torch.ones(1, device="cuda", requires_grad=True)
    one_token = torch.ones([], dtype=torch.int, device="cuda")
    pg_collection = ProcessGroupCollection()
    pg_collection.tp = group
    pg_collection.cp = SimpleNamespace(size=lambda: 1)

    def forward_step_func(_data_iterator, model):
        nonlocal mb_counter
        mb_idx = mb_counter % 3
        mb_counter += 1
        if torch.cuda.is_current_stream_capturing() and mb_idx == 1:
            capture_mb1_inflight.append(len(gtp._INFLIGHT_WGRAD_RS[weight.chain_id]))
        out = _ChainHeadWgradRSOp.apply(dummy_in, model.weight, sources[mb_idx])

        def loss_func(output_tensor):
            return output_tensor.sum(), one_token, {"loss": weight.main_grad}

        return out, loss_func

    def forward_backward_func(**kwargs):
        weight.main_grad.zero_()
        return schedules.forward_backward_no_pipelining(
            forward_step_func=forward_step_func, pg_collection=pg_collection, **kwargs
        )

    wrapper = FullCudaGraphWrapper(forward_backward_func, cuda_graph_warmup_steps=1)
    wrapper.reset_cuda_graph()
    kwargs = dict(
        model=[module],
        data_iterator=[None],
        num_microbatches=3,
        seq_length=1,
        micro_batch_size=1,
        forward_only=False,
    )
    try:
        for step in range(5):
            for mb_idx, source in enumerate(sources):
                source.fill_((rank + 1 + step) * (mb_idx + 1))
            wrapper(**kwargs)
            torch.cuda.synchronize()
            ranks_sum = world_size * (world_size + 1) / 2 + world_size * step
            torch.testing.assert_close(
                weight.main_grad, torch.full_like(weight.main_grad, 6 * ranks_sum), atol=0, rtol=0
            )
        # During capture, MB0's tail RS remains in flight across MB1's forward (no per-MB stall).
        assert capture_mb1_inflight == [1]
        # Both eager warmup (step 0) and CG capture (step 1) drain MB0/MB1 strictly inside no_sync
        # and MB2 outside no_sync.
        assert grad_ready_states == [False, False, True, False, False, True]
    finally:
        torch.cuda.synchronize()
        wrapper.reset_cuda_graph()

    # Single-microbatch no_pipelining skips the no_sync drain completely.
    drain_calls = 0
    orig_drain = gtp_api.drain_inflight_gtp_wgrad_reduce_scatters

    def counting_drain():
        nonlocal drain_calls
        drain_calls += 1
        orig_drain()

    monkeypatch.setattr(gtp_api, "drain_inflight_gtp_wgrad_reduce_scatters", counting_drain)
    weight.main_grad.zero_()
    schedules.forward_backward_no_pipelining(
        forward_step_func=forward_step_func,
        data_iterator=[None],
        model=[module],
        num_microbatches=1,
        seq_length=1,
        micro_batch_size=1,
        forward_only=False,
        pg_collection=pg_collection,
    )
    torch.cuda.synchronize()
    assert drain_calls == 0


def test_pipeline_schedule_drains_gtp_rs_before_explicit_grad_sync(monkeypatch):
    """Pipeline schedule drains queued async chain-head RS before explicit grad_sync_func."""
    group = torch.distributed.group.WORLD
    world_size, rank = group.size(), group.rank()
    monkeypatch.setattr("megatron.core.full_cuda_graph.get_all_rng_states", lambda: {})
    monkeypatch.setattr(gtp, "_wgrad_buf_pool", {})
    monkeypatch.setattr(gtp, "_FULL_ITERATION", True)
    monkeypatch.setattr(gtp.GTP_CONFIG, "async_reduction", True)
    monkeypatch.setattr(gtp.GTP_CONFIG, "wgrad_finalize_depth", 4)
    monkeypatch.setattr(gtp.GTP_CONFIG, "calculate_per_token_loss", True)
    monkeypatch.setattr(gtp.GTP_CONFIG, "check_param_states", False)

    module = torch.nn.Module()
    module.register_parameter(
        "weight",
        torch.nn.Parameter(torch.zeros((64 * world_size, 64), dtype=torch.bfloat16, device="cuda")),
    )
    gtp.wrap_module_params_gtp(module, ["weight"], group)
    gtp.classify_gtp_chains(module)
    weight = module.weight
    weight.prev_w = None
    weight.main_grad = torch.zeros(weight.shape, dtype=torch.float32, device="cuda")

    synced_grad = torch.zeros_like(weight.main_grad)
    inflight_at_grad_sync = []

    def explicit_grad_sync(_params):
        inflight_at_grad_sync.append(len(gtp._INFLIGHT_WGRAD_RS[weight.chain_id]))
        synced_grad.copy_(weight.main_grad)

    @contextlib.contextmanager
    def fake_no_sync():
        yield

    config = TransformerConfig(
        num_layers=2,
        hidden_size=64,
        num_attention_heads=1,
        pipeline_model_parallel_size=2,
        pipeline_dtype=torch.bfloat16,
        gtp_weight_remat_size=max(2, world_size),
        no_sync_func=fake_no_sync,
        grad_sync_func=explicit_grad_sync,
        finalize_model_grads_func=lambda *_a, **_kw: gtp.wait_for_gtp_grad_reduction_on_current_stream(),
        calculate_per_token_loss=True,
        variable_seq_lengths=True,
    )
    module.config = config
    module.model_type = ModelType.encoder_or_decoder
    module.set_input_tensor = lambda _x: None

    communicator = SimpleNamespace(
        config=config,
        total_stages=2,
        current_stage=1,
        is_pp_first_stage=False,
        is_pp_last_stage=True,
        recv_forward=lambda *_args: None,
        send_forward=lambda *_args: None,
        send_forward_recv_backward=lambda *_args: None,
        send_backward_recv_forward=lambda *_args: None,
        recv_backward=lambda *_args: None,
        send_backward=lambda *_args: None,
    )
    pg_collection = ProcessGroupCollection()
    pg_collection.tp = group
    pg_collection.cp = SimpleNamespace(size=lambda: 1)

    sources = [torch.empty(weight._unsharded_shape, device="cuda") for _ in range(2)]
    dummy_in = torch.ones(1, device="cuda", requires_grad=True)
    one_token = torch.ones([], dtype=torch.int, device="cuda")
    mb_counter = 0

    def forward_step_func(_data_iterator, model):
        nonlocal mb_counter
        mb_idx = mb_counter % 2
        mb_counter += 1
        out = _ChainHeadWgradRSOp.apply(dummy_in, model.weight, sources[mb_idx])

        def loss_func(output_tensor):
            return output_tensor.sum(), one_token, {"loss": synced_grad}

        return out, loss_func

    def forward_backward_func(**kwargs):
        weight.main_grad.zero_()
        synced_grad.zero_()
        return schedules.forward_backward_pipelining_without_interleaving(
            forward_step_func=forward_step_func,
            p2p_communicator=communicator,
            pg_collection=pg_collection,
            **kwargs,
        )

    wrapper = FullCudaGraphWrapper(forward_backward_func, cuda_graph_warmup_steps=1)
    wrapper.reset_cuda_graph()
    kwargs = dict(
        model=[module],
        data_iterator=[None],
        num_microbatches=2,
        seq_length=1,
        micro_batch_size=1,
        forward_only=False,
    )
    try:
        for step in range(5):
            for mb_idx, source in enumerate(sources):
                source.fill_((rank + 1 + step) * (mb_idx + 1))
            wrapper(**kwargs)
            torch.cuda.synchronize()
            ranks_sum = world_size * (world_size + 1) / 2 + world_size * step
            torch.testing.assert_close(
                synced_grad, torch.full_like(synced_grad, 3 * ranks_sum), atol=0, rtol=0
            )
        assert inflight_at_grad_sync == [0, 0]
    finally:
        torch.cuda.synchronize()
        wrapper.reset_cuda_graph()

    # Non-GTP configs are a no-op; expert-GTP-only configs also trigger the drain.
    drain_calls = 0

    def _count():
        nonlocal drain_calls
        drain_calls += 1

    monkeypatch.setattr(gtp_api, "drain_inflight_gtp_wgrad_reduce_scatters", _count)
    schedules._drain_gtp_wgrad_reduce_scatters(ModelParallelConfig())
    assert drain_calls == 0
    schedules._drain_gtp_wgrad_reduce_scatters(ModelParallelConfig(expert_gtp_weight_remat_size=2))
    assert drain_calls == 1
