# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import numpy as np
import pytest
import torch

from megatron.core.optimizer import cute_dsl_multi_tensor

CHUNK = 65536


def _sm100_with_cute_dsl():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
        return False
    try:
        import cutlass.cute  # noqa: F401
    except ImportError:
        return False
    return True


requires_kernels = pytest.mark.skipif(
    not _sm100_with_cute_dsl(), reason="needs an SM100+ GPU and nvidia-cutlass-dsl"
)


class _Recorder:
    def __init__(self, ret=None):
        self.calls = 0
        self.ret = ret

    def __call__(self, *args):
        self.calls += 1
        return self.ret


@pytest.fixture
def disabled(monkeypatch):
    monkeypatch.setattr(cute_dsl_multi_tensor, "_kernels", None)


def test_count_zeros_falls_through_when_disabled(disabled):
    assert cute_dsl_multi_tensor.count_zeros(3, [torch.zeros(3)]) is None


def test_wrappers_fall_through_when_disabled(disabled):
    te_adam, te_l2norm = _Recorder(), _Recorder(ret=("norm", "per_tensor"))
    adam = cute_dsl_multi_tensor.adam_impl(te_adam)
    l2norm = cute_dsl_multi_tensor.l2norm_impl(te_l2norm)
    lists = [[torch.zeros(4)] for _ in range(4)]
    adam(CHUNK, None, lists, 1e-3, 0.9, 0.95, 1e-8, 1, 1, 1, 0.0)
    assert te_adam.calls == 1
    assert l2norm(CHUNK, None, lists[:1], False) == ("norm", "per_tensor")
    assert te_l2norm.calls == 1


def _sizes(total_chunks, seed=0):
    """Many small tensors, some spanning several chunks."""
    rng = np.random.default_rng(seed)
    sizes, chunks = [], 0
    while chunks < total_chunks:
        kind = rng.random()
        if kind < 0.4:
            n = int(rng.integers(1, 20000))
        elif kind < 0.8:
            n = int(rng.integers(20000, 3 * CHUNK))
        else:
            n = int(rng.integers(3 * CHUNK, 30 * CHUNK))
        sizes.append(n)
        chunks += (n + CHUNK - 1) // CHUNK
    return sizes


@pytest.fixture
def kernels():
    assert cute_dsl_multi_tensor.enable()
    from megatron.core.optimizer import cute_dsl_multi_tensor_kernels

    return cute_dsl_multi_tensor_kernels


@requires_kernels
def test_adam_matches_te(kernels):
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.optimizers import multi_tensor_applier

    torch.manual_seed(0)
    sizes = _sizes(1000)
    g = [torch.randn(n, device="cuda") * 1e-3 for n in sizes]
    p = [torch.randn(n, device="cuda") * 0.02 for n in sizes]
    m = [torch.randn(n, device="cuda") * 1e-4 for n in sizes]
    v = [torch.rand(n, device="cuda") * 1e-7 for n in sizes]
    p_ref, m_ref, v_ref = [[t.clone() for t in lst] for lst in (p, m, v)]
    noop = torch.zeros(1, dtype=torch.int32, device="cuda")
    args = (8e-4, 0.9, 0.95, 1e-8)
    adam = cute_dsl_multi_tensor.adam_impl(tex.multi_tensor_adam)
    for step in range(1, 4):
        # Fresh grad objects every step, the same moment objects: the cached table must
        # re-read the grads.
        gs = [t * step for t in g]
        multi_tensor_applier(adam, noop, [gs, p, m, v], *args, step, 1, 1, 0.1)
        multi_tensor_applier(
            tex.multi_tensor_adam, noop, [gs, p_ref, m_ref, v_ref], *args, step, 1, 1, 0.1
        )
    # New moment objects (a reloaded optimizer state) must miss the cached table.
    m, v = [t.clone() for t in m], [t.clone() for t in v]
    multi_tensor_applier(adam, noop, [g, p, m, v], *args, 4, 1, 1, 0.1)
    multi_tensor_applier(tex.multi_tensor_adam, noop, [g, p_ref, m_ref, v_ref], *args, 4, 1, 1, 0.1)
    # Swapped storage under the same moment objects must be detected.
    m[0].data = m[0].data.clone()
    multi_tensor_applier(adam, noop, [g, p, m, v], *args, 5, 1, 1, 0.1)
    multi_tensor_applier(tex.multi_tensor_adam, noop, [g, p_ref, m_ref, v_ref], *args, 5, 1, 1, 0.1)
    # Same fp32 terms as TE; only rounding of the fused operations may differ, so compare each
    # tensor relative to its largest magnitude.
    for ours, ref in ((p, p_ref), (m, m_ref), (v, v_ref)):
        for a, b in zip(ours, ref):
            torch.testing.assert_close(a, b, rtol=0, atol=1e-5 * b.abs().max().item())


@requires_kernels
def test_l2norm_matches_te(kernels):
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.optimizers import multi_tensor_applier

    torch.manual_seed(0)
    g = [torch.randn(n, device="cuda") for n in _sizes(1000)]
    p = [t * 2 for t in g]
    misaligned = [t[1:] for t in g[:50] if t.numel() > 1]
    noop = torch.zeros(1, dtype=torch.int32, device="cuda")
    l2norm = cute_dsl_multi_tensor.l2norm_impl(tex.multi_tensor_l2norm)
    # g and p share one numel-keyed table; back-to-back calls must each see their own
    # addresses.
    outs = [multi_tensor_applier(l2norm, noop, [lst], False)[0] for lst in (g, p, misaligned)]
    for lst, ours in zip((g, p, misaligned), outs):
        ref, _ = multi_tensor_applier(tex.multi_tensor_l2norm, noop, [lst], False)
        torch.testing.assert_close(ours, ref, rtol=1e-5, atol=0)
    assert noop.item() == 0
    # Repeated launches are deterministic.
    first = multi_tensor_applier(l2norm, noop, [g], False)[0].item()
    for _ in range(3):
        assert multi_tensor_applier(l2norm, noop, [g], False)[0].item() == first


@requires_kernels
def test_l2norm_non_finite_sets_noop_and_fp16_falls_back(kernels):
    noop = torch.zeros(1, dtype=torch.int32, device="cuda")
    bad = [torch.randn(1000, device="cuda") for _ in range(5)]
    bad[3][7] = float("inf")
    kernels.multi_tensor_l2norm(bad, noop)
    assert noop.item() == 1
    assert kernels.multi_tensor_l2norm([bad[0].half()], noop) is None


@requires_kernels
def test_count_zeros_matches_count_nonzero(kernels):
    torch.manual_seed(0)
    buf = torch.randn(20_000_000, device="cuda").bfloat16()
    buf[torch.rand(buf.numel(), device="cuda") < 0.33] = 0
    buf[5], buf[7], buf[11] = -0.0, float("nan"), float("inf")
    cuts = [0, 64 * 1000, 64 * 70_001, 64 * 200_000, buf.numel()]
    regions = [buf[a:b] for a, b in zip(cuts[:-1], cuts[1:])]
    f32 = [torch.randn(n, device="cuda") for n in (1, 777, CHUNK * 3 + 5)]
    for t in f32:
        t[torch.rand(t.numel(), device="cuda") < 0.5] = 0
    f16 = [torch.randn(100_003, device="cuda").half()]
    f16[0][::3] = 0
    cases = (regions, regions + f32, regions + f32 + f16, [buf[1:1_000_001], buf[3:4_000_003]])
    for tensors in cases:
        base = sum(t.numel() for t in tensors) + 7
        ours = cute_dsl_multi_tensor.count_zeros(base, tensors)
        assert ours.dtype is torch.int64 and ours.dim() == 0
        assert ours.item() == base - sum(torch.count_nonzero(t).item() for t in tensors)
    # Same numels, other storage: the cached table must re-read the addresses.
    other = buf.clone()
    other[: buf.numel() // 2] = 0
    regions2 = [other[a:b] for a, b in zip(cuts[:-1], cuts[1:])]
    base = buf.numel()
    first = cute_dsl_multi_tensor.count_zeros(base, regions)
    second = cute_dsl_multi_tensor.count_zeros(base, regions2)
    assert first.item() == base - torch.count_nonzero(buf).item()
    assert second.item() == base - torch.count_nonzero(other).item()
    # Unsupported inputs fall back; empty tensors count nothing.
    assert cute_dsl_multi_tensor.count_zeros(0, [buf[:10].to(torch.int32)]) is None
    assert cute_dsl_multi_tensor.count_zeros(0, [buf[:20:2]]) is None
    assert cute_dsl_multi_tensor.count_zeros(9, [buf[:0]]).item() == 9


@requires_kernels
def test_fused_adam_matches_cast_scale_adam_and_staging(kernels):
    """The fused Adam against a grad cast, TE's scale pass, the fp32 Adam, the staging copy and
    the L2 norm of the params; its zero count against ``torch.count_nonzero``."""
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.optimizers import multi_tensor_applier

    torch.manual_seed(0)
    dev = torch.device("cuda")
    noop = torch.zeros(1, dtype=torch.int32, device=dev)
    args = (8e-4, 0.9, 0.95, 1e-8)
    sizes = _sizes(120)
    g = [torch.randn(n, device=dev) * 1e-3 for n in sizes]
    p = [torch.randn(n, device=dev) * 0.02 for n in sizes]
    m = [torch.randn(n, device=dev) * 1e-4 for n in sizes]
    v = [torch.rand(n, device=dev) * 1e-7 for n in sizes]
    half = len(g) // 2
    # bf16 grads as 8-byte aligned views of one grad buffer, as the distributed optimizer
    # reads them in place, and fp32 grads for the rest; a bf16 staging view per bf16 grad.
    starts = np.cumsum([0] + [-(-n // 4) * 4 for n in sizes[:half]])
    gbuf = torch.zeros(int(starts[-1]), dtype=torch.bfloat16, device=dev)
    gb = [gbuf[a : a + n] for a, n in zip(starts, sizes[:half])]
    for view, src in zip(gb, g[:half]):
        view.copy_(src)
    gbuf[::7] = 0
    grads = gb + [t.clone() for t in g[half:]]
    sbuf = torch.zeros(int(starts[-1]), dtype=torch.bfloat16, device=dev)
    staging = [sbuf[a : a + n] for a, n in zip(starts, sizes[:half])] + [None] * (len(g) - half)
    scale = torch.tensor([0.37 / 524288], device=dev)
    fp, fm, fv = [[t.clone() for t in lst] for lst in (p, m, v)]
    rp, rm, rv = [[t.clone() for t in lst] for lst in (p, m, v)]
    adam = cute_dsl_multi_tensor.prepare_fused_adam(grads, fp, fm, fv, staging, sizes)
    assert adam is not None and adam.vec == 4
    partial = torch.full((adam.num_chunks + 3,), float("nan"), device=dev)
    grads_before = [t.clone() for t in grads]
    adam(*args, 5, 1, 0.1, scale, partial, 3, True)
    pre = [t.to(torch.float32, copy=True) for t in grads]
    multi_tensor_applier(tex.multi_tensor_scale_tensor, noop, [pre, pre], scale)
    assert kernels.multi_tensor_adam(pre, rp, rm, rv, *args, 5, 1, 1, 0.1)
    assert all(torch.equal(a, b) for a, b in zip(grads, grads_before))
    # fp32 grads: the bits of the table Adam. bf16 grads: the same terms on the exact fp32
    # values, which the compiler may contract into FMAs differently (a last-bit difference).
    for ours, ref in ((fp, rp), (fm, rm), (fv, rv)):
        assert all(torch.equal(a, b) for a, b in zip(ours[half:], ref[half:]))
        for a, b in zip(ours[:half], ref[:half]):
            torch.testing.assert_close(a, b, rtol=0, atol=1e-5 * b.abs().max().item())
    for view, ours in zip(staging[:half], fp[:half]):
        assert torch.equal(view.view(torch.int16), ours.bfloat16().view(torch.int16))
    # Partials gathered per list (any split of the params, in table order) give the L2 norm
    # kernel's value over those params bit for bit.
    base = partial.data_ptr() + 4 * 3
    chunks = np.arange(adam.num_chunks)
    lists = (list(range(0, len(g), 2)), list(range(1, len(g), 2)), list(range(len(g))))
    addrs = np.concatenate([base + 4 * chunks[np.isin(adam.chunk_tensors, ids)] for ids in lists])
    seg = np.cumsum([0] + [int(np.isin(adam.chunk_tensors, ids).sum()) for ids in lists])
    norms = cute_dsl_multi_tensor.gather_norms(
        torch.from_numpy(addrs.astype(np.int64)).to(dev), torch.from_numpy(seg).to(dev)
    )
    for k, ids in enumerate(lists):
        assert torch.equal(
            norms[k : k + 1], kernels.multi_tensor_l2norm([fp[i] for i in ids], noop)
        )
    # Norm limits: only the elements below each tensor's limit count; stage=False stages nothing.
    limits = [max(0, n - 37 * (i % 3)) for i, n in enumerate(sizes)]
    sp2, sm2, sv2 = [[t.clone() for t in lst] for lst in (p, m, v)]
    adam2 = cute_dsl_multi_tensor.prepare_fused_adam(grads, sp2, sm2, sv2, staging, limits)
    sbuf_before = sbuf.clone()
    adam2(*args, 5, 1, 0.1, scale, partial, 0, False)
    assert torch.equal(sbuf, sbuf_before)
    addrs2 = torch.arange(adam2.num_chunks, device=dev, dtype=torch.int64) * 4 + partial.data_ptr()
    got = cute_dsl_multi_tensor.gather_norms(
        addrs2, torch.tensor([0, adam2.num_chunks], device=dev)
    )
    exact = torch.sqrt(sum((t[:lim].double() ** 2).sum() for t, lim in zip(sp2, limits)))
    torch.testing.assert_close(got.double(), exact.reshape(1), rtol=1e-5, atol=0)
    # A misaligned grad view takes the scalar path.
    mis = [gbuf[1 : 1 + sizes[0]]]
    mp1, mm1, mv1 = p[0].clone(), m[0].clone(), v[0].clone()
    ap1, am1, av1 = p[0].clone(), m[0].clone(), v[0].clone()
    adam3 = cute_dsl_multi_tensor.prepare_fused_adam(mis, [mp1], [mm1], [mv1], [None], sizes[:1])
    assert adam3.vec == 1
    adam3(*args, 5, 1, 0.1, scale, partial, 0, True)
    pre = [mis[0].float()]
    multi_tensor_applier(tex.multi_tensor_scale_tensor, noop, [pre, pre], scale)
    assert kernels.multi_tensor_adam(pre, [ap1], [am1], [av1], *args, 5, 1, 1, 0.1)
    for x, y in ((mp1, ap1), (mm1, am1), (mv1, av1)):
        torch.testing.assert_close(x, y, rtol=0, atol=1e-5 * y.abs().max().item())
    half_v = [t.half() for t in fv]
    assert cute_dsl_multi_tensor.prepare_fused_adam(grads, fp, fm, half_v, staging, sizes) is None
    # The clip norm's zero count, from the same read.
    nan = [t.clone() for t in gb[:3]]
    nan[1][5] = float("nan")
    nan[2][0] = -0.0
    for lst in (gb + g[half:], [gbuf[1:70001]], nan):
        norm, nonzeros = cute_dsl_multi_tensor.l2norm_nonzeros(lst, noop)
        if lst is not nan:
            assert torch.equal(norm, kernels.multi_tensor_l2norm(lst, noop))
        assert nonzeros.dtype is torch.int64
        assert nonzeros.item() == sum(int(torch.count_nonzero(t)) for t in lst)
    # The same read flags any NaN / +Inf / -Inf (bf16 or fp32, vector body or scalar tail) and
    # re-arms its counters after each launch.
    assert kernels.multi_tensor_l2norm_nonzeros(gb + g[half:], noop)[2].item() == 0
    for lst, (i, j), val in (
        ([t.clone() for t in gb], (0, 1000), float("inf")),
        ([t.clone() for t in gb], (-1, -1), float("-inf")),
        ([t.clone() for t in g[half:]], (2, 77), float("nan")),
        ([gbuf[1:70001].clone()], (0, 69998), float("inf")),
    ):
        lst[i].view(-1)[j] = val
        nonfinite = kernels.multi_tensor_l2norm_nonzeros(lst, noop)[2]
        assert nonfinite.dtype is torch.int32 and nonfinite.item() == 1
        assert kernels.multi_tensor_l2norm_nonzeros(gb + g[half:], noop)[2].item() == 0
    ws = kernels._workspace(dev, torch.cuda.current_stream(dev).cuda_stream)
    assert ws.tolist() == [0, 0, 0]
    # A withheld fused Adam writes nothing: params, moments, staging and partials keep their bits.
    skip = torch.ones(1, dtype=torch.int32, device=dev)
    before = [t.clone() for t in fp + fm + fv] + [sbuf.clone(), partial.clone()]
    adam(*args, 6, 1, 0.1, scale, partial, 3, True, skip)
    after = fp + fm + fv + [sbuf, partial]
    assert all(torch.equal(a.view(torch.int8), b.view(torch.int8)) for a, b in zip(before, after))
    assert ws.tolist() == [0, 0, 0]


@requires_kernels
def test_l2norm_reads_bf16_in_place(kernels):
    """bf16 lists (alone or mixed with fp32) give the fp32 kernel's norm of their fp32 copies."""
    torch.manual_seed(0)
    noop = torch.zeros(1, dtype=torch.int32, device="cuda")
    g = [torch.randn(n, device="cuda") for n in _sizes(300)]
    gb = [t.bfloat16() for t in g]
    half = len(g) // 2
    flat = torch.cat([t.view(-1) for t in gb])
    views = list(flat.split([t.numel() for t in gb]))
    cases = (
        (gb, [t.float() for t in gb], True),
        (gb[:half] + g[half:], [t.float() for t in gb[:half]] + g[half:], True),
        # Views of one buffer are not all 16-byte aligned like their fp32 copies, so the vector
        # widths and with them the fp32 summation order differ.
        (views, list(flat.float().split([t.numel() for t in gb])), False),
        ([flat[1 : 1 + 70001], flat[3 : 3 + 3 * CHUNK + 5]] + g[:3], None, False),
    )
    for lst, ref_lst, bitwise in cases:
        ours = kernels.multi_tensor_l2norm(lst, noop)
        exact = torch.sqrt(sum((t.double() ** 2).sum() for t in lst))
        torch.testing.assert_close(ours.double(), exact.reshape(1), rtol=1e-5, atol=0)
        if bitwise:
            assert torch.equal(ours, kernels.multi_tensor_l2norm(ref_lst, noop))
    assert noop.item() == 0
    mixed = gb[:half] + g[half:]
    first = kernels.multi_tensor_l2norm(mixed, noop)
    for _ in range(3):
        assert torch.equal(kernels.multi_tensor_l2norm(mixed, noop), first)
    bad = [t.clone() for t in gb[:5]]
    bad[2][9] = float("inf")
    kernels.multi_tensor_l2norm(bad + g[:2], noop)
    assert noop.item() == 1
    assert kernels.multi_tensor_l2norm([g[0].half()], noop) is None
