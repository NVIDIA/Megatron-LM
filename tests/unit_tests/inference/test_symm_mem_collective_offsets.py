# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""NVLS symmetric-memory collectives on views that do not start at the beginning of the buffer.

Each collective runs on a view at a nonzero offset inside the symmetric buffer while the bytes in
front of it hold a sentinel. A kernel that addresses the buffer from its start instead of from
the view reads the sentinel (reductions) or overwrites it (gathers); either way the check fails.
The expected values are small integers, exact in bf16 and fp32, so every check is exact except
the RMSNorm output of the fused kernel.
"""

import pytest
import torch
import torch.distributed as dist

from megatron.core import parallel_state
from megatron.core.inference.communication.torch_symm_triton import (
    fused_multimem_rs_add_norm_ag,
    is_device_nvls_capable,
    multimem_all_gather,
    multimem_all_gather_fused,
    multimem_all_gatherv_3tensor,
    multimem_reduce_scatter,
    multimem_reduce_scatter_v,
)
from megatron.core.inference.symmetric_memory import SymmetricMemoryManager
from tests.unit_tests.test_utilities import Utils

_KEY = "offset_test"
_HIDDEN = 1024
_ROWS = 4  # rows per rank for the uniform collectives
# One bf16 row plus 16 bytes: 16-byte aligned but neither 0 nor a multiple of a row.
_OFFSET = _HIDDEN * 2 + 16
_SENTINEL = 0x7F  # every byte; a huge value in bf16 and fp32


@pytest.fixture(scope="module")
def symm():
    """(buffer, handle, rank, world) for a symmetric buffer over the tensor-parallel group."""
    if Utils.world_size < 2:
        pytest.skip("needs at least two ranks")
    if not is_device_nvls_capable(torch.device("cuda", torch.cuda.current_device())):
        pytest.skip("NVLS multicast requires a Hopper+ GPU (SM >= 9)")
    Utils.initialize_model_parallel(tensor_model_parallel_size=Utils.world_size)
    group = parallel_state.get_tensor_model_parallel_group()
    buf = SymmetricMemoryManager.get_buffer(_KEY, process_group=group, size_mb=4)
    try:
        if buf.symm_mem_hdl is None:
            pytest.skip(f"symmetric memory unavailable: {buf.init_failure_reason}")
        yield buf, buf.symm_mem_hdl, dist.get_rank(group), dist.get_world_size(group)
    finally:
        torch.cuda.synchronize()
        dist.barrier()
        SymmetricMemoryManager.destroy(_KEY)
        Utils.destroy_model_parallel()


def _sync():
    torch.cuda.synchronize()
    dist.barrier()


def _views(buf, *specs, offset=_OFFSET):
    """Views of the given (shape, dtype) specs packed in the buffer after ``offset`` bytes.

    The whole buffer front is filled with the sentinel on every rank before anyone runs the
    collective, so peers' multicast stores of the collective are not overwritten afterwards.
    """
    packed = buf.maybe_get_tensors(
        [(offset, torch.uint8)] + [(_numel(shape), dtype) for shape, dtype in specs]
    )["tensors"]
    views = []
    for (raw, byte_offset), (shape, dtype) in zip(packed[1:], specs):
        assert byte_offset >= offset
        views.append(raw.view(dtype).view(shape))
    end = packed[-1][1] + packed[-1][0].numel()
    buf.symm_buffer[:end].fill_(_SENTINEL)
    return views


def _numel(shape):
    n = 1
    for d in shape:
        n *= d
    return n


def _pattern(rows, cols, rank, dtype, device="cuda"):
    """(rank + 1) * (1 + (flat index mod 5)): rank-tagged small integers."""
    base = (torch.arange(rows * cols, device=device) % 5 + 1).view(rows, cols)
    return (base * (rank + 1)).to(dtype)


def _sentinel_intact(buf, offset=_OFFSET):
    return bool((buf.symm_buffer[:offset] == _SENTINEL).all())


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_reduce_scatter_reads_its_input_at_its_offset(symm, dtype):
    buf, hdl, rank, world = symm
    (inp,) = _views(buf, ((_ROWS * world, _HIDDEN), dtype))
    inp.copy_(_pattern(_ROWS * world, _HIDDEN, rank, dtype))
    out = torch.zeros(_ROWS, _HIDDEN, dtype=dtype, device="cuda")
    _sync()
    multimem_reduce_scatter(out, inp, hdl)
    _sync()
    total = _pattern(_ROWS * world, _HIDDEN, 0, torch.float32) * (world * (world + 1) // 2)
    assert torch.equal(out, total[rank * _ROWS : (rank + 1) * _ROWS].to(dtype))


def test_all_gather_writes_its_output_at_its_offset(symm):
    buf, hdl, rank, world = symm
    (out,) = _views(buf, ((_ROWS * world, _HIDDEN), torch.bfloat16))
    out.zero_()
    x = _pattern(_ROWS, _HIDDEN, rank, torch.bfloat16)
    _sync()
    multimem_all_gather(out, x, hdl)
    _sync()
    expected = torch.cat([_pattern(_ROWS, _HIDDEN, r, torch.bfloat16) for r in range(world)])
    assert torch.equal(out, expected)
    assert _sentinel_intact(buf)


def test_fused_all_gather_writes_each_output_at_its_offset(symm):
    buf, hdl, rank, world = symm
    widths = (_HIDDEN, 64, 128)
    outs = _views(buf, *[((_ROWS * world, w), torch.bfloat16) for w in widths])
    for out in outs:
        out.zero_()
    xs = [_pattern(_ROWS, w, rank + i, torch.bfloat16) for i, w in enumerate(widths)]
    offsets = [out.data_ptr() - hdl.buffer_ptrs[hdl.rank] for out in outs]
    _sync()
    multimem_all_gather_fused(
        outs[0], xs[0], offsets[0], outs[1], xs[1], offsets[1], outs[2], xs[2], offsets[2], hdl
    )
    _sync()
    for i, (out, w) in enumerate(zip(outs, widths)):
        expected = torch.cat([_pattern(_ROWS, w, r + i, torch.bfloat16) for r in range(world)])
        assert torch.equal(out, expected), f"output {i}"
    assert _sentinel_intact(buf)


def test_fused_reduce_scatter_add_norm_all_gather_uses_its_input_offset(symm):
    buf, hdl, rank, world = symm
    bf16, eps = torch.bfloat16, 1e-5
    (inp,) = _views(buf, ((_ROWS * world, _HIDDEN), bf16))
    inp.copy_(_pattern(_ROWS * world, _HIDDEN, rank, bf16))
    residual_in = [_pattern(_ROWS, _HIDDEN, 2 * r + 1, bf16) for r in range(world)]
    weight = (torch.arange(_HIDDEN, device="cuda") % 3 + 1).to(bf16)
    residual_out = torch.zeros(_ROWS, _HIDDEN, dtype=bf16, device="cuda")
    _sync()
    fused_multimem_rs_add_norm_ag(residual_out, inp, hdl, residual_in[rank], weight, eps)
    _sync()

    total = _pattern(_ROWS * world, _HIDDEN, 0, torch.float32) * (world * (world + 1) // 2)
    summed = [total[r * _ROWS : (r + 1) * _ROWS] + residual_in[r].float() for r in range(world)]
    # Small integers: the reduce-scatter plus residual add is exact.
    assert torch.equal(residual_out, summed[rank].to(bf16))
    normed = torch.cat(
        [s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + eps) * weight.float() for s in summed]
    )
    torch.testing.assert_close(inp.float(), normed, rtol=1.6e-2, atol=1e-2)
    assert _sentinel_intact(buf)


def _scalar(value):
    return torch.tensor([value], dtype=torch.int32, device="cuda")


def _variable_counts(rank, world):
    """Per-rank token counts, this rank's token offset, the max count and the row capacity."""
    counts = [2 + r for r in range(world)]
    return counts, _scalar(sum(counts[:rank])), _scalar(max(counts)), max(counts) * world


def test_reduce_scatter_v_reads_its_input_at_its_offset(symm):
    # The batch-invariant ordered_reduce_scatter_v is covered in test_ep_invariant_ordered_rsv.py.
    buf, hdl, rank, world = symm
    counts, rank_offset, ep_max, rows = _variable_counts(rank, world)
    (inp,) = _views(buf, ((rows, _HIDDEN), torch.float32))
    inp.copy_(_pattern(rows, _HIDDEN, rank, torch.float32))
    out = torch.zeros(counts[rank], _HIDDEN, dtype=torch.float32, device="cuda")
    _sync()
    multimem_reduce_scatter_v(out, inp, hdl, rank_offset, ep_max, max(counts))
    _sync()
    start = sum(counts[:rank])
    total = _pattern(rows, _HIDDEN, 0, torch.float32) * (world * (world + 1) // 2)
    assert torch.equal(out, total[start : start + counts[rank]])


def test_all_gather_v_3tensor_writes_each_output_at_its_offset(symm):
    buf, hdl, rank, world = symm
    counts, rank_offset, ep_max, rows = _variable_counts(rank, world)
    # topk 6: int64 rows take the 128-bit path, fp32 rows (24 bytes) the 64-bit path.
    topk = 6
    specs = (((rows, _HIDDEN), torch.bfloat16), ((rows, topk), torch.int64))
    specs += (((rows, topk), torch.float32),)
    outs = _views(buf, *specs)
    for out in outs:
        out.zero_()

    def inputs(r):
        n = counts[r]
        return (
            _pattern(n, _HIDDEN, r, torch.bfloat16),
            _pattern(n, topk, r + 1, torch.int64),
            _pattern(n, topk, r + 2, torch.float32),
        )

    hidden, routing, probs = inputs(rank)
    _sync()
    multimem_all_gatherv_3tensor(
        *outs,
        hidden,
        routing,
        probs,
        hdl,
        hdl,
        hdl,
        rank_token_offset=rank_offset,
        ep_max_tokens=ep_max,
        per_rank_max_tokens=max(counts),
    )
    _sync()
    total = sum(counts)
    for i, out in enumerate(outs):
        expected = torch.cat([inputs(r)[i] for r in range(world)])
        assert torch.equal(out[:total], expected), f"output {i}"
    assert _sentinel_intact(buf)


def test_fused_metadata_update_uses_its_buffer_offset(symm):
    from megatron.core.inference.moe.metadata import fused_metadata_update

    buf, hdl, rank, world = symm
    (local_buf,) = _views(buf, ((world,), torch.int32))
    counts = [3 + 2 * r for r in range(world)]
    step_metadata = torch.zeros(3, dtype=torch.int32, device="cuda")
    _sync()
    fused_metadata_update(counts[rank], local_buf, hdl, step_metadata)
    _sync()
    assert step_metadata.tolist() == [sum(counts), sum(counts[:rank]), max(counts)]
    assert _sentinel_intact(buf)


def test_misplaced_tensors_are_rejected(symm):
    """Tensors outside the buffer, misaligned views and mismatched explicit offsets raise."""
    buf, hdl, rank, world = symm
    rows = _ROWS * world
    (view,) = _views(buf, ((rows, _HIDDEN), torch.bfloat16))
    out = torch.empty(_ROWS, _HIDDEN, dtype=torch.bfloat16, device="cuda")
    outside = torch.empty(rows, _HIDDEN, dtype=torch.bfloat16, device="cuda")
    misaligned = buf.symm_buffer[8 : 8 + rows * _HIDDEN * 2].view(torch.bfloat16).view(rows, -1)
    _sync()
    with pytest.raises(ValueError, match="does not lie inside"):
        multimem_reduce_scatter(out, outside, hdl)
    with pytest.raises(ValueError, match="not 16-byte aligned"):
        multimem_reduce_scatter(out, misaligned, hdl)
    with pytest.raises(ValueError, match="does not match"):
        multimem_all_gather(view, out, hdl, byte_offset=0)
    _sync()
