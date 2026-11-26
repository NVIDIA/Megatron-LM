# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""One-launch quantile-balancing expert-bias update over every router, in CuTe DSL.

Replaces ``get_updated_expert_bias_with_quantile`` (``megatron/core/transformer/moe/moe_utils.py``)
over the stacked histograms of a model's global-batch quantile routers, and the copies of its
results into each router's ``expert_bias`` / ``qb_bin_bounds``: one CTA per router reads its
pooled int32 histogram ``[E, B]`` and writes the router's bias and bin bounds in place.

Terms and dtypes follow the torch chain, per router (``topk`` of ``E`` experts, ``B`` bins):

* ``total`` = the histogram total of expert 0 (every expert's total is the token count);
  ``target_quantile = fp32(total) * (topk / E)``, ``target_rank = max(ceil(target_quantile), 1)``.
* Per expert, ``selected`` = the first bin whose inclusive cumulative count reaches
  ``target_rank`` (0 when none does); ``before`` = the cumulative count of the bins before it
  (0 for bin 0); ``interp = clamp((target_quantile - fp32(before)) / fp32(max(hist[selected],
  1)), 0, 1)``; ``bias = lower + (fp32(selected) + interp) * ((upper - lower) / B)`` with
  ``(lower, upper)`` the router's bin bounds.
* ``bias -= mean(bias)`` over the experts, then, when ``total > 0``, the router's bias becomes it
  and its bounds ``(min(bias) - 1, max(bias) + 1)``; otherwise both are left as they are.

Integer counts are exact (an inclusive count is at most the token total, below 2**31 as for the
int32 histogram itself). The fp32 mean sums the experts in index order, which may round
differently from ``torch.mean``'s reduction tree; every other term is the chain's operation on
the same operands (contraction into an FMA, where the compiler forms one, rounds once where torch
rounds twice).

Sample inputs: tens of routers, ``E = 128`` experts, ``B = 1000`` bins, ``topk`` 10; the
stacked int32 histogram all-reduced over the data-parallel ranks.

Registered as ``torch.ops.megatron_moe_quantile_bias.quantile_bias_update``;
``PreparedQuantileUpdate`` builds the address table of the routers' bias and bounds once and
launches it.
"""

from functools import lru_cache
from typing import Callable

import cutlass
import cutlass.cute as cute
import numpy as np
import torch
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
from cutlass.experimental import primitives as prims

THREADS = 512
_WARP = 32
_NW = THREADS // _WARP
MAX_EXPERTS = 1024
"""Experts per router the kernel holds in shared memory."""


@cute.jit
def _expert_bias(hp, row, nbins, target, tq, lower, bw, lane):
    """The unnormalized bias of the expert whose histogram row starts at ``hp + row``, by the
    warp: a warp-wide inclusive scan of 32 bins at a time until the cumulative count reaches
    ``target``."""
    carry = cutlass.Int32(0)
    selected = cutlass.Int32(0)
    before = cutlass.Int32(0)
    count = (hp + row).load()  # the bin-0 count, for a row that never reaches the target
    found = cutlass.Int32(0)
    c = cutlass.Int32(0)
    while cutlass.Int32(c < nbins) * (1 - found) != 0:
        i = c + lane
        h = cutlass.Int32(0)
        if i < nbins:
            h = (hp + row + i).load()
        x = h
        for sh in [1, 2, 4, 8, 16]:
            y = cute.arch.shuffle_sync_up(x, sh)
            if lane >= sh:
                x = x + y
        cum = carry + x
        # Past the row's end counts as reached, so the reached lanes are a suffix of the warp.
        reached = cutlass.Int32(i >= nbins) | cutlass.Int32(cum >= target)
        ballot = cute.arch.vote_ballot_sync(reached != 0)
        first = cutlass.Int32(_WARP) - cute.arch.popc(ballot)
        # A reached lane in the row: the first one is the selected bin.
        if cutlass.Int32(first < _WARP) * cutlass.Int32(c + first < nbins) != 0:
            found = cutlass.Int32(1)
            selected = c + first
            src = first - 1
            if src < 0:
                src = cutlass.Int32(0)
            prev = cute.arch.shuffle_sync(x, src)
            if first == 0:
                prev = cutlass.Int32(0)
            before = carry + prev
            count = cute.arch.shuffle_sync(h, first)
        carry = carry + cute.arch.shuffle_sync(x, _WARP - 1)
        c = c + _WARP
    if found == 0:
        before = cutlass.Int32(0)
    if selected == 0:
        before = cutlass.Int32(0)
    if count < 1:
        count = cutlass.Int32(1)
    interp = (tq - cutlass.Float32(before)) / cutlass.Float32(count)
    if interp < cutlass.Float32(0.0):
        interp = cutlass.Float32(0.0)
    if interp > cutlass.Float32(1.0):
        interp = cutlass.Float32(1.0)
    return lower + (cutlass.Float32(selected) + interp) * bw


@cute.kernel
def _quantile_kernel(
    hist: cute.Tensor,  # int32 [routers * experts * bins]
    table: cute.Tensor,  # int64 [2 * routers]: bias addresses, then bounds addresses
    routers: cutlass.Int32,
    experts: cutlass.Int32,
    nbins: cutlass.Int32,
    ratio: cutlass.Float32,  # topk / experts
) -> None:
    tid, _, _ = cute.arch.thread_idx()
    r, _, _ = cute.arch.block_idx()
    lane = tid % _WARP
    warp = tid // _WARP
    bias_s = cutlass.Array(cutlass.Float32, MAX_EXPERTS, space=cutlass.AddressSpace.smem)
    shared = cutlass.Array(cutlass.Int32, 1, space=cutlass.AddressSpace.smem)
    bsp = bias_s.data_ptr()
    shp = shared.data_ptr()
    hp = hist.iterator.raw_ptr()
    tp = table.iterator.raw_ptr()
    base = cutlass.Int64(r) * cutlass.Int64(experts) * cutlass.Int64(nbins)
    hpr = hp + base
    bias_ptr = cute.make_ptr(
        cutlass.Float32, (tp + r).load(), cute.AddressSpace.gmem, assumed_align=4
    ).raw_ptr()
    bounds_ptr = cute.make_ptr(
        cutlass.Float32, (tp + routers + r).load(), cute.AddressSpace.gmem, assumed_align=4
    ).raw_ptr()

    # The token total: expert 0's row sum, by warp 0.
    if warp == 0:
        t = cutlass.Int32(0)
        for i in range(lane, nbins, _WARP):
            t = t + (hpr + i).load()
        for sh in [16, 8, 4, 2, 1]:
            t = t + cute.arch.shuffle_sync_bfly(t, sh)
        if lane == 0:
            shp.store(t)
    prims.barrier_cta_sync(0)
    total = shp.load()
    tq = cutlass.Float32(total) * ratio
    target = cutlass.Int32(tq)
    if cutlass.Float32(target) < tq:
        target = target + 1
    if target < 1:
        target = cutlass.Int32(1)
    lower = bounds_ptr.load()
    upper = (bounds_ptr + 1).load()
    bw = (upper - lower) / cutlass.Float32(nbins)

    for e in range(warp, experts, _NW):
        b = _expert_bias(hpr, e * nbins, nbins, target, tq, lower, bw, lane)
        if lane == 0:
            (bsp + e).store(b)
    prims.barrier_cta_sync(0)

    if tid == 0:
        s = cutlass.Float32(0.0)
        for e in range(experts):
            s = s + (bsp + e).load()
        mean = s / cutlass.Float32(experts)
        if total > 0:
            lo = (bsp + 0).load() - mean
            hi = lo
            for e in range(experts):
                v = (bsp + e).load() - mean
                (bias_ptr + e).store(v)
                if v < lo:
                    lo = v
                if v > hi:
                    hi = v
            bounds_ptr.store(lo - cutlass.Float32(1.0))
            (bounds_ptr + 1).store(hi + cutlass.Float32(1.0))


@cute.jit
def _quantile_host(
    hist: cute.Tensor,
    table: cute.Tensor,
    routers: cutlass.Int32,
    experts: cutlass.Int32,
    nbins: cutlass.Int32,
    ratio: cutlass.Float32,
    stream,
) -> None:
    _quantile_kernel(hist, table, routers, experts, nbins, ratio).launch(
        grid=(routers, 1, 1), block=(THREADS, 1, 1), stream=stream
    )


@lru_cache(maxsize=None)
def compile_quantile() -> Callable:
    """Compile the quantile update kernel."""
    return cute.compile(
        _quantile_host,
        make_fake_compact_tensor(cutlass.Int32, (cute.sym_int64(),), assumed_align=4),
        make_fake_compact_tensor(cutlass.Int64, (cute.sym_int64(),), assumed_align=8),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Float32(0.0),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def _update_cuda(hist, table, experts, nbins, ratio):
    compile_quantile()(hist, table, table.numel() // 2, experts, nbins, ratio)


_LIB = torch.library.Library("megatron_moe_quantile_bias", "DEF")
_LIB.define(
    "quantile_bias_update(Tensor hist, Tensor table, int experts, int nbins, float ratio) -> ()"
)
_LIB.impl("quantile_bias_update", _update_cuda, "CUDA")


class PreparedQuantileUpdate:
    """The update of fixed routers' ``expert_bias`` (fp32 ``[E]``) and ``qb_bin_bounds`` (fp32
    ``[2]``) tensors from their stacked histograms, in one launch per call; the tensors must stay
    in place while it is used."""

    __slots__ = ("table", "experts", "nbins", "ratio")

    def __init__(self, biases, bounds, nbins: int, topk: int):
        h = np.array([t.data_ptr() for t in biases] + [t.data_ptr() for t in bounds], np.int64)
        self.table = torch.from_numpy(h).to(biases[0].device)
        self.experts = biases[0].numel()
        self.nbins = nbins
        self.ratio = topk / self.experts

    def __call__(self, hist: torch.Tensor) -> None:
        """Update from ``hist`` (contiguous int32 ``[routers, E, B]``) on the current stream."""
        torch.ops.megatron_moe_quantile_bias.quantile_bias_update(
            hist.view(-1), self.table, self.experts, self.nbins, self.ratio
        )


def prepare_quantile_update(biases, bounds, nbins: int, topk: int):
    """A ``PreparedQuantileUpdate`` for contiguous fp32 biases of one size (at most
    ``MAX_EXPERTS``) and fp32 ``[2]`` bounds on one CUDA device; None otherwise."""
    if not biases or len(biases) != len(bounds):
        return None
    dev = biases[0].device
    experts = biases[0].numel()
    if dev.type != "cuda" or not 0 < experts <= MAX_EXPERTS:
        return None
    for b, q in zip(biases, bounds):
        for t, n in ((b, experts), (q, 2)):
            if t.dtype is not torch.float32 or t.device != dev or not t.is_contiguous():
                return None
            if t.numel() != n:
                return None
    return PreparedQuantileUpdate(biases, bounds, nbins, topk)
