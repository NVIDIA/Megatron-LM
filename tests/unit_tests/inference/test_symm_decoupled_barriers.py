# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Tests for the symmetric-memory collectives with ``decoupled_barriers=True``, which sync
in separate barrier kernels instead of inside every block.

They check that results are bitwise identical in both modes and survive peers' next
collectives, and that a barrier fails instead of waiting forever for a peer that never
arrives."""

import datetime
import os
import subprocess
import sys
import time

import pytest
import torch
import torch.distributed as dist

from megatron.core.inference.communication import torch_symm_triton as C
from megatron.core.inference.communication.torch_symm_triton.barrier import decoupled_barrier
from megatron.core.inference.communication.torch_symm_triton.utils import is_device_nvls_capable
from megatron.core.inference.symmetric_memory import SymmetricMemoryBuffer, SymmetricMemoryManager
from tests.unit_tests.test_utilities import Utils

H = 1024


def _symm(buf, shape, dtype):
    nbytes = torch.Size(shape).numel() * torch.tensor([], dtype=dtype).element_size()
    return buf.symm_buffer[:nbytes].view(dtype).view(*shape)


def _run(buf, decoupled, seed):
    rank, ws, hdl = dist.get_rank(), dist.get_world_size(), buf.symm_mem_hdl
    gen = torch.Generator(device="cuda").manual_seed(seed * 1000 + rank)
    out = {}
    n = 3 * H
    x = torch.randn(n, dtype=torch.bfloat16, device="cuda", generator=gen)
    o = _symm(buf, (n * ws,), torch.bfloat16)
    C.multimem_all_gather(o, x, hdl, barrier_before=True, decoupled_barriers=decoupled)
    torch.cuda.synchronize()
    out["ag"] = o.clone()
    dist.barrier()
    inp = _symm(buf, (n * ws,), torch.bfloat16)
    inp.copy_(torch.randn(n * ws, dtype=torch.bfloat16, device="cuda", generator=gen))
    torch.cuda.synchronize()
    dist.barrier()
    y = torch.empty(n, dtype=torch.bfloat16, device="cuda")
    C.multimem_reduce_scatter(y, inp, hdl, decoupled_barriers=decoupled)
    torch.cuda.synchronize()
    out["rs"] = y.clone()
    dist.barrier()
    toks = [max(0, 37 - r) for r in range(ws)]
    off = torch.tensor([sum(toks[:rank])], dtype=torch.int32, device="cuda")
    mx = torch.tensor([max(toks)], dtype=torch.int32, device="cuda")
    x = torch.randn(toks[rank], H, dtype=torch.bfloat16, device="cuda", generator=gen)
    o = _symm(buf, (sum(toks), H), torch.bfloat16)
    C.multimem_all_gather_v(o, x, hdl, off, mx, max(toks), decoupled_barriers=decoupled)
    torch.cuda.synchronize()
    out["agv"] = o.clone()
    dist.barrier()
    o.copy_(torch.randn(sum(toks), H, dtype=torch.bfloat16, device="cuda", generator=gen))
    torch.cuda.synchronize()
    dist.barrier()
    y = torch.empty(toks[rank], H, dtype=torch.bfloat16, device="cuda")
    C.multimem_reduce_scatter_v(y, o, hdl, off, mx, max(toks), decoupled_barriers=decoupled)
    torch.cuda.synchronize()
    out["rsv"] = y.clone()
    dist.barrier()
    return out


@pytest.mark.skipif(
    not torch.cuda.is_available() or not is_device_nvls_capable(torch.device("cuda")),
    reason="requires NVLS-capable GPUs",
)
class TestDecoupledBarriers:

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_bitwise_parity(self):
        buf = SymmetricMemoryBuffer(16, dist.group.WORLD)
        if buf.symm_mem_hdl is None:
            pytest.skip(buf.init_failure_reason)
        if not buf.has_multicast:
            # A single rank, or a group PyTorch mapped without NVLS, has no multicast address.
            pytest.skip("requires an NVLS multicast mapping (2 or more GPUs, torchrun)")
        for seed in range(2):
            coupled = _run(buf, False, seed)
            decoupled = _run(buf, True, seed)
            for key in coupled:
                assert torch.equal(coupled[key], decoupled[key]), key

    def test_sequence_parallel_gather_survives_next_all_gather(self):
        """Checks that a sequence-parallel gather stays intact while peers run their next
        all-gather on the shared buffer, however late this rank reads it."""
        from megatron.core.inference.symmetric_memory import SymmetricMemoryManager
        from megatron.core.inference.thread_state import thread_state_scope
        from megatron.core.tensor_parallel.inference_layers import (
            symmetric_gather_from_sequence_parallel_region,
        )

        rank, ws, group = dist.get_rank(), dist.get_world_size(), dist.group.WORLD
        if ws < 2:
            pytest.skip("requires 2 or more GPUs (torchrun)")
        with thread_state_scope("sequence-parallel-gather-test"):
            SymmetricMemoryManager.set_decoupled_barriers(True)
            buf = SymmetricMemoryManager.get_buffer("tp", process_group=group, size_mb=16)
            if buf.symm_mem_hdl is None:
                pytest.skip(buf.init_failure_reason)
            x = torch.full((4, 1, H), rank + 1, dtype=torch.bfloat16, device="cuda")
            gathered = symmetric_gather_from_sequence_parallel_region(x, group)
            if rank == 0:
                # Hold rank 0 back while the others start their next all-gather.
                torch.cuda._sleep(1 << 30)
            seen = gathered.clone()
            out = buf.maybe_get_tensor([4 * ws, 1, H], dtype=torch.bfloat16)["tensor"]
            C.multimem_all_gather(out, -x, buf.symm_mem_hdl, decoupled_barriers=True)
            torch.cuda.synchronize()
            SymmetricMemoryManager.destroy("tp")
            SymmetricMemoryManager.set_decoupled_barriers(False)
        expected = torch.arange(1, ws + 1, dtype=torch.bfloat16, device="cuda")
        assert torch.equal(seen, expected.repeat_interleave(4)[:, None, None].expand(-1, 1, H))


def test_decoupled_barriers_setting_is_per_thread_state():
    from megatron.core.inference.symmetric_memory import SymmetricMemoryManager
    from megatron.core.inference.thread_state import thread_state_scope

    assert SymmetricMemoryManager.decoupled_barriers() is False
    with thread_state_scope("decode"):
        SymmetricMemoryManager.set_decoupled_barriers(True)
        assert SymmetricMemoryManager.decoupled_barriers() is True
    with thread_state_scope("prefill"):
        assert SymmetricMemoryManager.decoupled_barriers() is False
    assert SymmetricMemoryManager.decoupled_barriers() is False
    with thread_state_scope("decode"):
        SymmetricMemoryManager.set_decoupled_barriers(False)


def test_symmetric_collectives_required_only_while_inference_is_active():
    """Checks that symmetric collectives are required only while an engine is active.

    A trainer sharing the thread of a suspended engine keeps using NCCL."""
    from megatron.core.inference.thread_state import thread_state_scope
    from megatron.core.inference.utils import InferenceMode, symmetric_collectives_required

    with thread_state_scope("required-test"):
        SymmetricMemoryManager.set_decoupled_barriers(True)
        assert not symmetric_collectives_required()
        with InferenceMode.active():
            assert symmetric_collectives_required()
        SymmetricMemoryManager.set_decoupled_barriers(False)
        with InferenceMode.active():
            assert not symmetric_collectives_required()


def test_decoupled_barrier_fails_when_a_peer_never_arrives():
    """Checks that a decoupled barrier fails when a peer never arrives.

    It waits as long as the default process group's timeout, then fails the process with a
    CUDA error, as the NCCL watchdog does."""
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        pytest.skip("starts its own two ranks")
    if torch.cuda.device_count() < 2 or not is_device_nvls_capable(torch.device("cuda")):
        pytest.skip("requires 2 NVLS-capable GPUs")
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), *[os.pardir] * 3))
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone"]
    command += ["--nproc-per-node=2", os.path.abspath(__file__), "--stalled-peer"]
    environment = {**os.environ, "PYTHONPATH": root}
    start = time.monotonic()
    result = subprocess.run(
        command, capture_output=True, text=True, timeout=300, env=environment, cwd=root
    )
    output = result.stdout + result.stderr
    assert result.returncode != 0, output[-4000:]
    assert "failed to receive signal from rank 1" in output, output[-4000:]
    assert "STALLED PEER BARRIER RETURNED" not in output
    assert time.monotonic() - start < 240


def _stalled_peer():
    """Runs two ranks where rank 1 never enters the barrier that rank 0 waits in."""
    dist.init_process_group("nccl", timeout=datetime.timedelta(seconds=5))
    rank = dist.get_rank()
    torch.cuda.set_device(rank)
    SymmetricMemoryManager.set_decoupled_barriers(True)
    assert SymmetricMemoryManager.barrier_timeout_ms() == 5000
    buf = SymmetricMemoryBuffer(1, dist.group.WORLD)
    if rank == 0:
        decoupled_barrier(buf.symm_mem_hdl)
        torch.cuda.synchronize()
        print("STALLED PEER BARRIER RETURNED", flush=True)
    else:
        # The launcher stops this rank once rank 0 fails.
        time.sleep(120)


if __name__ == "__main__" and "--stalled-peer" in sys.argv:
    _stalled_peer()
