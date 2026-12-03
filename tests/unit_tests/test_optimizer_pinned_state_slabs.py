# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Canonical host storage for chunked optimizer offload."""

import gc
import weakref

import pytest
import torch

from megatron.core.optimizer.cpu_offloading.chunked_optimizer_state_offload import (
    ChunkedOptimizerStateOffloader,
    _PinnedStateSlabs,
)


def test_pinned_slab_planner_accounts_for_native_allocator_sizes():
    mib = 1024**2
    assert _PinnedStateSlabs._slot_count(96 * mib, 175) == 5
    assert _PinnedStateSlabs._slot_count(48 * mib, 175) == 21
    assert _PinnedStateSlabs._slot_count(96 * mib, 2) == 1
    assert _PinnedStateSlabs._slot_count(2**22, 128) == 1
    assert _PinnedStateSlabs._slot_count(2**30 + 1, 50) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires pinned CUDA host memory")
def test_pinned_owner_byte_counts_and_disjoint_transfers():
    # Match an actual expert FC1 (96 MiB). Five views occupy one 512-MiB allocator block.
    mib = 1024**2
    shape = (4096, 6144)
    owned = [torch.empty(shape, device="meta") for _ in range(5)]
    pool = _PinnedStateSlabs(owned)
    torch.cuda.synchronize()
    torch._C._host_emptyCache()
    before = torch.cuda.host_memory_stats()["allocated_bytes.current"]
    buffers = [pool.allocate(param, None) for param in owned]
    current = torch.cuda.host_memory_stats()["allocated_bytes.current"] - before
    assert current == 512 * mib
    assert len({buf.untyped_storage().data_ptr() for buf in buffers}) == 1
    assert [buf.storage_offset() for buf in buffers] == [i * owned[0].numel() for i in range(5)]
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for index, buf in enumerate(buffers):
            buf.copy_(torch.full(shape, float(index), device="cuda"), non_blocking=True)
        restored = [buf.to("cuda", non_blocking=True) for buf in buffers]
    stream.synchronize()
    for i, out in enumerate(restored):
        assert (out == i).all().item()
    print(f"expert FC1: 5 requests of 96 MiB; pinned allocator delta {current // mib} MiB")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("optimizer_type", ["adam", "muon"])
def test_packed_offloader_matches_updates_and_checkpoint_reload(optimizer_type):
    shape = (96, 256)
    torch.manual_seed(482)
    params = [torch.nn.Parameter(torch.randn(shape, device="cuda")) for _ in range(7)]
    refs = [torch.nn.Parameter(p.detach().clone()) for p in params]
    if optimizer_type == "adam":
        opt = torch.optim.Adam(params, lr=0.01, foreach=False)
        ref = torch.optim.Adam(refs, lr=0.01, foreach=False)
        keys = ("exp_avg", "exp_avg_sq")
    else:
        from megatron.core.optimizer.emerging_optimizers import TensorParallelMuon

        for p in params + refs:
            p.partition_dim = -1
            p.tensor_model_parallel = False
        opt = TensorParallelMuon(params, lr=0.01, pg_collection=None)
        ref = TensorParallelMuon(refs, lr=0.01, pg_collection=None)
        keys = ("momentum_buffer",)
    offload = ChunkedOptimizerStateOffloader(
        opt, params, 196608, 1.0, (torch.float32,) * len(keys), pack_cpu_buffers=True
    )
    for step in range(3):
        offload.ensure_master_for_param_sync()
        for p, mirror in zip(params, refs):
            mirror.grad = torch.randn_like(mirror)
            p.grad = mirror.grad.clone()
        ref.step()
        offload.step()
        offload.synchronize_for_checkpoint()
        for p, mirror in zip(params, refs):
            assert p.device.type == "cpu" and p.is_pinned()
            torch.testing.assert_close(p, mirror.cpu(), rtol=0, atol=0)
            for key in keys:
                assert opt.state[p][key].is_pinned()
                torch.testing.assert_close(
                    opt.state[p][key], ref.state[mirror][key].cpu(), rtol=0, atol=0
                )
        if step == 1:
            # A loader can replace pinned destinations with regular CPU tensors.
            loaded = opt.state_dict()
            loaded["state"] = {
                i: {
                    k: v if not isinstance(v, torch.Tensor) else v.to("cpu", copy=True)
                    for k, v in values.items()
                }
                for i, values in loaded["state"].items()
            }
            offload.load_state_dict_without_device_cast(loaded)
    for key in keys:
        assert len({opt.state[p][key].untyped_storage().data_ptr() for p in params}) < len(params)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires pinned CUDA host memory")
def test_changed_dtype_and_removed_state_release_old_slabs():
    ps = [torch.nn.Parameter(torch.ones(3, 8192, device="cuda")) for _ in range(7)]
    opt = torch.optim.SGD(ps, lr=0.1)
    manager = ChunkedOptimizerStateOffloader(
        opt, [], 0, 1.0, (torch.float32,), pack_cpu_buffers=True
    )
    for p in ps:
        opt.state[p]["first"] = torch.full(p.shape, 19.0, dtype=torch.float32)
        opt.state[p]["second"] = torch.full(p.shape, 7.0, dtype=torch.bfloat16)
    manager.adopt_cpu_optimizer_state()
    old_slab = weakref.ref(opt.state[ps[0]]["first"]._base)
    for p in ps:
        assert opt.state[p]["first"].dtype == torch.float32
        assert opt.state[p]["second"].dtype == torch.bfloat16
        del opt.state[p]["first"]
        opt.state[p]["second"] = torch.full(p.shape, 23, dtype=torch.int16)
    manager.adopt_cpu_optimizer_state()
    gc.collect()
    assert old_slab() is None
    for p in ps:
        assert manager._cpu_state[p].keys() == {"second"}
        assert manager._cpu_state[p]["second"].dtype == torch.int16
        assert manager._cpu_state[p]["second"].is_pinned()
        assert torch.all(manager._cpu_state[p]["second"] == 23)
