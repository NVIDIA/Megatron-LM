# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact check of the NVLS symmetric-memory collectives launched with PDL.

The collectives run on every rank of a launch with two or more NVLink ranks (skipped otherwise).
See test_inference_triton_pdl.py for the single-rank kernels and the check itself.

This file runs in its own CI bucket. The NVLS multicast buffers need torch's default (CUDA)
symmetric-memory backend, and that choice is process-global and cannot change once symmetric
memory has been used, whereas other kernel tests (the virtual-expert planner) need the NCCL
backend. Keep it out of the shared ``determinism/kernels`` pytest process.
"""

import pytest
import torch

from tests.unit_tests.determinism.kernels.harness import seeded

# ``pytestmark`` is the same hardware gate as the single-rank PDL tests.
from tests.unit_tests.determinism.kernels.test_inference_triton_pdl import (  # noqa: F401
    _dev_scalar,
    assert_pdl_launch_bit_exact,
    pytestmark,
    seeded_randn,
)

# --- Multi-rank symmetric-memory collectives -------------------------------------------------
#
# The NVLS collectives synchronise ranks through symmetric-memory barriers. Each rank launches
# its collective with PDL after a producer that writes the collective's input late; a missing
# wait would publish this rank's stale (garbage) data to its peers.

_LOCAL_TOKENS, _HIDDEN = 16, 2688
_SYMM_KEYS = ("pdl_test_0", "pdl_test_1", "pdl_test_2")


@pytest.fixture
def nvls_group():
    from megatron.core import parallel_state
    from megatron.core.inference.communication.torch_symm_triton import is_device_nvls_capable
    from megatron.core.inference.symmetric_memory import SymmetricMemoryManager
    from tests.unit_tests.test_utilities import Utils

    if Utils.world_size < 2:
        pytest.skip("multi-rank PDL cases need at least two ranks")
    if not is_device_nvls_capable(torch.device("cuda")):
        pytest.skip("NVLS multicast is unavailable")
    Utils.initialize_model_parallel(tensor_model_parallel_size=Utils.world_size)
    group = parallel_state.get_tensor_model_parallel_group()
    buffers = [
        SymmetricMemoryManager.get_buffer(key, process_group=group, size_mb=64)
        for key in _SYMM_KEYS
    ]
    try:
        if any(b.symm_mem_hdl is None for b in buffers):
            pytest.skip(f"symmetric memory unavailable: {buffers[0].init_failure_reason}")
        yield group, buffers
    finally:
        torch.cuda.synchronize()
        torch.distributed.barrier()
        for key in _SYMM_KEYS:
            SymmetricMemoryManager.destroy(key)
        Utils.destroy_model_parallel()


def _collective_case(name, group, buffers):
    from megatron.core.inference.communication import torch_symm_triton as st

    rank, world = torch.distributed.get_rank(group), torch.distributed.get_world_size(group)
    bf16 = torch.bfloat16

    def symm(index, shape, dtype=bf16):
        result = buffers[index].maybe_get_tensor(list(shape), dtype)
        return result["tensor"], result["handle"]

    def rank_input(like):
        return lambda i: seeded_randn(like, 1000 * rank + i)

    if name == "all_gather":
        out, hdl = symm(0, (_LOCAL_TOKENS * world, _HIDDEN))
        inp = torch.empty(_LOCAL_TOKENS, _HIDDEN, device="cuda", dtype=bf16)
        return dict(
            call=lambda: [st.multimem_all_gather(out, inp, hdl)],
            root=inp,
            make_input=rank_input(inp),
            outputs=(out,),
        )

    if name == "reduce_scatter":
        inp, hdl = symm(0, (_LOCAL_TOKENS * world, _HIDDEN))
        out = torch.empty(_LOCAL_TOKENS, _HIDDEN, device="cuda", dtype=bf16)
        return dict(
            call=lambda: [st.multimem_reduce_scatter(out, inp, hdl)],
            root=inp,
            make_input=rank_input(inp),
            outputs=(out,),
        )

    # Variable-count EP collectives: rank r holds 8 + 2r tokens (at most per_rank_max).
    counts = [8 + 2 * r for r in range(world)]
    per_rank_max = max(counts)
    offset = _dev_scalar(sum(counts[:rank]))
    ep_max = _dev_scalar(per_rank_max)
    local, total = counts[rank], sum(counts)

    if name in ("reduce_scatter_v", "reduce_scatter_v_cast"):
        dtype = torch.float32 if name == "reduce_scatter_v_cast" else bf16
        inp, hdl = symm(0, (per_rank_max * world, _HIDDEN), dtype)
        out = torch.empty(local, _HIDDEN, device="cuda", dtype=bf16)

        def call():
            st.multimem_reduce_scatter_v(out, inp, hdl, offset, ep_max, per_rank_max)
            return [out]

        return dict(call=call, root=inp, make_input=rank_input(inp), outputs=(out,))

    if name == "all_gather_v_3tensor":
        topk = 8
        out_h, hdl_h = symm(0, (per_rank_max * world, _HIDDEN))
        out_r, hdl_r = symm(1, (per_rank_max * world, topk), torch.int64)
        out_p, hdl_p = symm(2, (per_rank_max * world, topk), torch.float32)
        hidden = torch.empty(local, _HIDDEN, device="cuda", dtype=bf16)
        generator = torch.Generator(device="cuda").manual_seed(90 + rank)
        routing = torch.randint(0, 128, (local, topk), generator=generator, device="cuda")
        probs = torch.rand(local, topk, generator=generator, device="cuda")

        def call():
            st.multimem_all_gatherv_3tensor(
                out_h,
                out_r,
                out_p,
                hidden,
                routing,
                probs,
                hdl_h,
                hdl_r,
                hdl_p,
                rank_token_offset=offset,
                ep_max_tokens=ep_max,
                per_rank_max_tokens=per_rank_max,
            )
            return [out_h[:total], out_r[:total], out_p[:total]]

        return dict(
            call=call, root=hidden, make_input=rank_input(hidden), outputs=(out_h, out_r, out_p)
        )

    raise ValueError(name)


@pytest.mark.parametrize(
    "case",
    [
        "all_gather",
        "reduce_scatter",
        "reduce_scatter_v",
        "reduce_scatter_v_cast",
        "all_gather_v_3tensor",
    ],
)
def test_pdl_collective_launch_is_bit_exact(case, monkeypatch, nvls_group):
    """Every rank launches its NVLS collective with PDL right after a producer that writes the
    collective's input late; all ranks match the non-PDL launch byte for byte."""
    group, buffers = nvls_group
    seeded()
    assert_pdl_launch_bit_exact(
        monkeypatch, **_collective_case(case, group, buffers), what=case, group=group
    )


def test_reduce_scatter_v_casts_after_fp32_sum(nvls_group):
    """Compare with a separate cast, including an empty rank and a partial final tile."""
    from megatron.core.inference.communication import torch_symm_triton as st

    group, buffers = nvls_group
    rank = torch.distributed.get_rank(group)
    world = torch.distributed.get_world_size(group)
    # Four FP32 elements fit in the last 128-bit load. The BF16 row is only 8-byte aligned.
    hidden = 4100
    counts = [2 * r for r in range(world)]
    offset = _dev_scalar(sum(counts[:rank]))
    maximum = _dev_scalar(max(counts))
    buf = buffers[0].maybe_get_tensor([sum(counts), hidden], torch.float32)
    inp = buf["tensor"]
    # Exactly representable multiples avoid dependence on the switch's summation order.
    inp.copy_(seeded_randn(inp, 1000 + rank).mul(1024).round())
    # Rounding the operands before reduction would lose the residual.
    inp[:, 0] = (257.0, -256.0)[rank] if rank < 2 else 0.0
    args = (inp, buf["handle"], offset, maximum, max(counts))
    reference = torch.empty(counts[rank], hidden, dtype=torch.float32, device="cuda")
    actual = torch.empty_like(reference, dtype=torch.bfloat16)
    st.multimem_reduce_scatter_v(reference, *args)
    st.multimem_reduce_scatter_v(actual, *args)
    assert torch.equal(actual.view(torch.int16), reference.bfloat16().view(torch.int16))
    assert (actual[:, 0] == 1).all()
