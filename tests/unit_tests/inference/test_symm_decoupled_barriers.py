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
from megatron.core.inference.symmetric_memory import SymmetricMemoryBuffer
from tests.unit_tests.test_utilities import Utils

H = 1024


def _symm(buf, shape, dtype):
    nbytes = torch.Size(shape).numel() * torch.tensor([], dtype=dtype).element_size()
    return buf.symm_buffer[:nbytes].view(dtype).view(*shape)


def _run(buf, indices, probs, decoupled, seed):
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
    routing = torch.randint(128, (toks[rank], 8), device="cuda", generator=gen)
    weights = torch.rand(toks[rank], 8, device="cuda", generator=gen)
    routes = _symm(indices, (sum(toks), 8), torch.int64)
    gathered = _symm(probs, (sum(toks), 8), torch.float32)
    C.multimem_all_gatherv_3tensor(
        o,
        routes,
        gathered,
        x,
        routing,
        weights,
        hdl,
        indices.symm_mem_hdl,
        probs.symm_mem_hdl,
        off,
        mx,
        max(toks),
        decoupled_barriers=decoupled,
    )
    out["hidden"] = o.clone()
    out["routes"] = routes.clone()
    out["weights"] = gathered.clone()
    dist.barrier()
    # Cover the fixed fused gather, with three distinct outputs.
    slots = _symm(buf, (3, ws * n), torch.bfloat16)
    parts = [torch.randn(n, dtype=torch.bfloat16, device="cuda", generator=gen) for _ in range(3)]
    stride = n * ws * parts[0].element_size()
    C.multimem_all_gather_fused(
        slots[0],
        parts[0],
        0,
        slots[1],
        parts[1],
        stride,
        slots[2],
        parts[2],
        2 * stride,
        hdl,
        decoupled_barriers=decoupled,
    )
    out["fused_ag"] = slots.clone()
    dist.barrier()
    residual = parts[0].view(-1, H)
    residual_out = torch.empty_like(residual)
    weights = torch.ones(H, dtype=torch.bfloat16, device="cuda")
    inp = slots[0].view(-1, H)
    C.fused_multimem_rs_add_norm_ag(
        residual_out, inp, hdl, residual, weights, 1e-6, decoupled_barriers=decoupled
    )
    out["norm"] = inp.clone()
    out["residual"] = residual_out.clone()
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

    def test_graph_replay_on_two_streams(self):
        """Independent groups of launches can progress even with opposite rank submission order."""
        buffers = [SymmetricMemoryBuffer(2, dist.group.WORLD) for _ in range(2)]
        if not all(b.symm_mem_hdl and b.symm_mem_hdl.multicast_ptr for b in buffers):
            pytest.skip("requires NVLS multicast")
        streams = [torch.cuda.Stream() for _ in buffers]
        graphs = [torch.cuda.CUDAGraph() for _ in buffers]
        rank, world = dist.get_rank(), dist.get_world_size()
        inputs = [torch.empty(H, device="cuda", dtype=torch.bfloat16) for _ in buffers]
        outputs = [_symm(b, (world, H), torch.bfloat16) for b in buffers]
        for i, buf in enumerate(buffers):

            def gather():
                C.multimem_all_gather(
                    outputs[i],
                    inputs[i],
                    buf.symm_mem_hdl,
                    barrier_before=True,
                    decoupled_barriers=True,
                )

            with torch.cuda.stream(streams[i]):
                inputs[i].fill_(rank)
                gather()
            streams[i].synchronize()
            with torch.cuda.graph(graphs[i], stream=streams[i]):
                gather()
        for step in range(4):
            for i in (rank % 2, 1 - rank % 2):
                with torch.cuda.stream(streams[i]):
                    inputs[i].fill_(rank + i * 32 + step)
                    graphs[i].replay()
            torch.cuda.synchronize()
            for i, output in enumerate(outputs):
                expected = torch.arange(world, device="cuda") + i * 32 + step
                assert torch.equal(output, expected[:, None].expand_as(output))
            dist.barrier()

    def test_bitwise_parity(self):
        buf = SymmetricMemoryBuffer(16, dist.group.WORLD)
        if buf.symm_mem_hdl is None:
            pytest.skip(buf.init_failure_reason)
        if not buf.symm_mem_hdl.multicast_ptr:
            # A single rank, or a group PyTorch mapped without NVLS, has no multicast address.
            pytest.skip("requires an NVLS multicast mapping (2 or more GPUs, torchrun)")
        indices, probs = [SymmetricMemoryBuffer(2, dist.group.WORLD) for _ in range(2)]
        if not all(b.symm_mem_hdl and b.symm_mem_hdl.multicast_ptr for b in (indices, probs)):
            pytest.skip("requires NVLS multicast")
        for seed in range(2):
            coupled = _run(buf, indices, probs, False, seed)
            decoupled = _run(buf, indices, probs, True, seed)
            for key in coupled:
                assert torch.equal(coupled[key], decoupled[key]), key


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
