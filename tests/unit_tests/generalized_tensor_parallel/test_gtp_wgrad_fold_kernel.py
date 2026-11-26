# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The CuTe DSL GTP wgrad fold kernel is bitwise the ATen chain it replaces.

The chain: the fp32-accumulating reduce-scatter's shard sum (K > 1), then ``copy_`` or
``add_`` into main_grad, and a NaN/Inf flag on the reduced shard. Random calls cover K in
{1, 2, 4}, every bf16 / fp32 pair, copy and add, sizes off vector and block boundaries, and
NaN / Inf / -0 / denormal / overflow values, also with every entry split into small pieces.
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
    reason="The fold kernel needs an SM100+ GPU",
)

kernels = pytest.importorskip(
    "megatron.core.tensor_parallel.gtp_wgrad_fold_kernel",
    reason="The fold kernel needs nvidia-cutlass-dsl",
)


def _reference(shards, dsts, rows, slots, add, flags):
    for x, d, k, s in zip(shards, dsts, rows, slots):
        if k > 1:
            out = torch.sum(x.view(k, -1), dim=0, dtype=torch.float32)
            out = torch.empty_like(out).copy_(out)  # the reduce-scatter output buffer
        else:
            out = x.view(-1)
        if s >= 0 and not bool(torch.isfinite(out).all()):
            flags[s] = 1
        if add:
            d.view(-1).add_(out)
        else:
            d.view(-1).copy_(out)


def _bits(t):
    return t.view(torch.int16 if t.element_size() == 2 else torch.int32)


def _same(a, b):
    """Bit-identical, except that any NaN equals any NaN (payloads are not compared)."""
    differ = _bits(a) != _bits(b)
    return not bool((differ & ~(torch.isnan(a) & torch.isnan(b))).any())


def _shard_data(k, n, dtype, gen, special):
    x = torch.randn(k * n, generator=gen, dtype=torch.float32)
    # Cancellation-prone mixtures of magnitudes make the summation order visible.
    x *= torch.pow(10.0, torch.randint(-6, 6, (k * n,), generator=gen).to(torch.float32))
    if special:
        v = x.view(k, n)
        v[:, 0] = -0.0  # all -0: 0 + (-0) = +0 in the K > 1 sum
        v[0, 1] = -0.0
        v[:, 2] = 1.0e-39  # fp32 / bf16 denormals must not be flushed
        v[:, 3] = -3.0e-39
        v[:, 4] = 3.0e38  # finite shards whose sum overflows to +Inf (K > 1)
    return x.to(dtype)


@pytest.mark.parametrize("small_pieces", [False, True])
def test_fold_is_bitwise_the_aten_chain(monkeypatch, small_pieces):
    if small_pieces:
        monkeypatch.setattr(kernels, "PIECE", kernels.VEC * kernels.THREADS * 3 + kernels.VEC)
    dev = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(0)
    dts = (torch.bfloat16, torch.float32)
    bads = (float("nan"), float("inf"), float("-inf"))
    for trial in range(48):
        k = (1, 2, 4)[trial % 3]
        src_dt, dst_dt = dts[(trial // 3) % 2], dts[(trial // 6) % 2]
        add = bool((trial // 12) % 2)
        t = int(torch.randint(1, 11, (1,), generator=gen))  # > MAXT exercises the split
        shards, d_ours, d_ref, rows, slots = [], [], [], [], []
        for i in range(t):
            n = int(torch.randint(1, 3 * kernels.THREADS * 4, (1,), generator=gen)) * kernels.VEC
            x = _shard_data(k, n, src_dt, gen, special=(trial + i) % 4 == 0).to(dev)
            if (trial + i) % 5 == 0:
                x[int(torch.randint(0, x.numel(), (1,), generator=gen))] = bads[(trial + i) % 3]
            base = _shard_data(1, n, dst_dt, gen, special=False).to(dev)
            assert kernels.supported(x, k, base)
            shards.append(x)
            d_ours.append(base.clone())
            d_ref.append(base.clone())
            rows.append(k)
            slots.append(i if (trial + i) % 7 else -1)
        f_ours = torch.zeros(16, dtype=torch.int32, device=dev)
        f_ref = torch.zeros(16, dtype=torch.int32, device=dev)
        kernels.fold_(shards, d_ours, rows, slots, add, f_ours)
        _reference(shards, d_ref, rows, slots, add, f_ref)
        assert torch.equal(f_ours, f_ref), (trial, f_ours.tolist(), f_ref.tolist())
        for i, (a, b) in enumerate(zip(d_ours, d_ref)):
            assert _same(a, b), f"trial {trial} K={k} {src_dt}->{dst_dt} add={add} entry {i}"


def test_a_set_flag_stays_set():
    dev = torch.device("cuda")
    flags = torch.zeros(4, dtype=torch.int32, device=dev)
    x = torch.randn(4 * 4096, device=dev).to(torch.bfloat16)
    x[17] = float("nan")
    kernels.fold_([x], [torch.empty(4096, device=dev)], [4], [2], False, flags)
    kernels.fold_([torch.ones_like(x)], [torch.empty(4096, device=dev)], [4], [2], False, flags)
    assert flags.tolist() == [0, 0, 1, 0]


def test_unsupported_calls():
    dev = torch.device("cuda")
    dst = torch.empty(4096, device=dev)
    assert not kernels.supported(torch.empty(8 * 4096, device=dev), 8, dst), "K > 4"
    assert not kernels.supported(
        torch.empty(4 * 4100, device=dev), 4, torch.empty(4100, device=dev)
    )
    assert not kernels.supported(torch.empty(4 * 4096, dtype=torch.float16, device=dev), 4, dst)
