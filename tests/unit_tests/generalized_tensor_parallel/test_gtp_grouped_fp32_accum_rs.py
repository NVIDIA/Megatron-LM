# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Regression tests for stream-ordered batched FP32-accumulating reduce-scatter."""

import contextlib

import pytest
import torch

from megatron.core.tensor_parallel import generalized_tensor_parallelism as gtp
from tests.unit_tests.generalized_tensor_parallel.gtp_test_utils import reset_gtp_globals
from tests.unit_tests.test_utilities import Utils

NUM_WEIGHTS = 8


@pytest.fixture(autouse=True)
def _reset_gtp():
    yield
    reset_gtp_globals()


def _grouped_weights(group, shape):
    """Build routed-expert style weights that reduce-scatter as one batch."""
    module = torch.nn.Module()
    names = [f"weight{i}" for i in range(NUM_WEIGHTS)]
    for name in names:
        module.register_parameter(
            name, torch.nn.Parameter(torch.zeros(shape, dtype=torch.bfloat16, device="cuda"))
        )
    gtp.wrap_module_params_gtp(module, names, group, is_grouped=True)
    return module.weight0


@contextlib.contextmanager
def _test_group(wrapped):
    """Yield WORLD or a debug-wrapped group over all ranks, destroying temporary groups."""
    Utils.initialize_distributed()
    if not wrapped:
        yield torch.distributed.group.WORLD
        return
    level = torch.distributed.get_debug_level()
    torch.distributed.set_debug_level(torch.distributed.DebugLevel.DETAIL)
    try:
        group = torch.distributed.new_group(list(range(torch.distributed.get_world_size())))
    finally:
        torch.distributed.set_debug_level(level)
    try:
        yield group
    finally:
        torch.distributed.destroy_process_group(group)


def _configure_fp32_accumulation(monkeypatch, group):
    if group.size() <= 2:
        pytest.skip("FP32-accumulation reduce-scatter requires more than two ranks")
    assert not gtp.uses_gtp_symm_pool(group, collective="rs")
    monkeypatch.setattr(gtp, "_wgrad_buf_pool", {})
    monkeypatch.setattr(gtp.GTP_CONFIG, "reduce_scatter_with_fp32_accumulation", True)
    monkeypatch.setattr(gtp.GTP_CONFIG, "calculate_per_token_loss", True)
    monkeypatch.setattr(gtp.GTP_CONFIG, "check_param_states", False)


@pytest.mark.parametrize("wrapped", [False, True], ids=["plain", "debug-wrapped"])
@pytest.mark.parametrize("async_op", [False, True])
def test_batched_fp32_accum_rs_coalesced_stream_ordered(monkeypatch, async_op, wrapped):
    """Batched FP32-accum RS coalesces all-to-alls synchronously on the active stream."""
    with _test_group(wrapped) as group:
        _configure_fp32_accumulation(monkeypatch, group)
        weight = _grouped_weights(group, (64 * group.size(), 64))
        coalesced_regions = []
        orig_cm = torch.distributed._coalescing_manager

        def recording_cm(*args, **kwargs):
            coalesced_regions.append(kwargs)
            return orig_cm(*args, **kwargs)

        monkeypatch.setattr(torch.distributed, "_coalescing_manager", recording_cm)
        wgrads = [
            torch.full(
                (64 * group.size(), 64), group.rank() + 1, dtype=torch.bfloat16, device="cuda"
            )
            for _ in range(NUM_WEIGHTS)
        ]
        outputs, handle, _ = weight._reduce_scatter(wgrads, async_op=async_op)
        assert handle is None, "FP32-accum RS should complete stream-ordered without a handle"
        assert len(coalesced_regions) == 1
        assert coalesced_regions[0].get("device") is not None
        assert coalesced_regions[0].get("async_ops") is False
        torch.cuda.synchronize()
        expected = group.size() * (group.size() + 1) / 2
        assert all(output.dtype == torch.float32 for output in outputs)
        assert all(torch.equal(output, torch.full_like(output, expected)) for output in outputs)


@pytest.mark.parametrize("wrapped", [False, True], ids=["plain", "debug-wrapped"])
@pytest.mark.parametrize("async_op", [False, True])
def test_batched_fp32_accum_rs_never_sums_unwritten_scratch(monkeypatch, async_op, wrapped):
    """FP32 sums must read completed all-to-all scratch on both NCCL and NCCL2 backends."""
    with _test_group(wrapped) as group:
        _configure_fp32_accumulation(monkeypatch, group)
        world_size = group.size()
        shape = (2048 * world_size, 4096)
        weight = _grouped_weights(group, shape)
        pool_get = gtp._wgrad_pool_get

        def poisoned_pool_get(*args, **kwargs):
            scratch = pool_get(*args, **kwargs)
            scratch.fill_(float("nan"))
            return scratch

        monkeypatch.setattr(gtp, "_wgrad_pool_get", poisoned_pool_get)
        expected = world_size * (world_size + 1) / 2
        rs_stream = gtp.get_rs_stream(weight.chain_id, group)
        for _ in range(5):
            wgrads = [
                torch.full(shape, group.rank() + 1, dtype=torch.bfloat16, device="cuda")
                for _ in range(NUM_WEIGHTS)
            ]
            outputs, handle, release_bufs = weight._reduce_scatter(wgrads, async_op=async_op)
            assert handle is None
            # Check on the issuing stream before any device-wide synchronization.
            check_ctx = torch.cuda.stream(rs_stream) if async_op else contextlib.nullcontext()
            with check_ctx:
                wrong = [int((output != expected).sum().item()) for output in outputs]
            assert wrong == [0] * NUM_WEIGHTS, f"wrong elements per weight: {wrong}"
            assert all(output.dtype == torch.float32 for output in outputs)
            weight._release_wgrad_scratch(("_rs_a2a_bufs",))
            del outputs, release_bufs, wgrads
            cache = gtp.get_global_GTP_cache()
            for w in weight._weights:
                if w._rs_ticket is not None:
                    cache.release(w._rs_ticket)
            torch.cuda.synchronize()
