# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""The table launches of ``cute_dsl_multi_tensor_cast`` are bitwise the per-tensor ops they
replace. Needs an SM100+ GPU and ``nvidia-cutlass-dsl``."""

import logging
from collections import Counter

import numpy as np
import pytest
import torch

from megatron.core import cute_dsl_multi_tensor_cast as mtc


def _sm100_with_cute_dsl() -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
        return False
    try:
        import cutlass.cute  # noqa: F401
    except ImportError:
        return False
    return True


pytestmark = pytest.mark.skipif(
    not _sm100_with_cute_dsl(), reason="needs an SM100+ GPU and nvidia-cutlass-dsl"
)


@pytest.fixture(autouse=True)
def kernels():
    assert mtc.enable()
    return mtc._KERNELS


def _mx_buffers(t):
    return [
        getattr(t, name)
        for name in (
            "_rowwise_data",
            "_rowwise_scale_inv",
            "_columnwise_data",
            "_columnwise_scale_inv",
        )
    ]


def _assert_mxfp8_equal(ref, ours, shape, swizzled: bool) -> None:
    """Data bitwise; scales bitwise over the whole buffer when swizzled (TE zero-fills its
    padding), over the valid blocks when compact, whose padding must be zero in ``ours``."""
    m, n = int(np.prod(shape[:-1])), shape[-1]
    valid = {1: (m, n // 32), 3: (m // 32, n)}
    for k, (x, y) in enumerate(zip(_mx_buffers(ref), _mx_buffers(ours))):
        assert (x is None) == (y is None), k
        if x is None:
            continue
        x, y = x.view(torch.uint8), y.view(torch.uint8)
        if k in valid and not swizzled:
            r, c = valid[k]
            assert torch.equal(x[:r, :c], y[:r, :c]), (shape, k)
            pad = torch.ones_like(y, dtype=torch.bool)
            pad[:r, :c] = False
            assert not y[pad].any(), (shape, k, "nonzero padding")
        else:
            assert torch.equal(x, y), (shape, k, int((x != y).sum()))


SHAPES = [(128, 10240), (3072, 1024), (1024, 3072), (96, 160), (8224, 288), (64, 32)]


def _srcs(seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    out = []
    for m, n in SHAPES:
        x = torch.randn(m, n, device="cuda", generator=g)
        x = x * torch.exp2(torch.randint(-16, 16, (m, 1), device="cuda", generator=g).float())
        x = x.to(torch.bfloat16)
        x[0, :4] = torch.tensor([-0.0, 0.0, 448.0, -1e-30])
        out.append(x)
    return out


@pytest.mark.parametrize("rowwise,colwise", [(True, True), (True, False), (False, True)])
@pytest.mark.parametrize("swizzled", [False, True])
def test_copy_tensors_to_quantized_params_is_one_bitwise_launch(rowwise, colwise, swizzled):
    import transformer_engine.pytorch  # noqa: F401
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer

    from megatron.core.fp8_utils import copy_tensors_to_quantized_params

    q = MXFP8Quantizer(tex.DType.kFloat8E4M3, rowwise=rowwise, columnwise=colwise)
    q.optimize_for_gemm = swizzled
    ref = [q.make_empty(s, dtype=torch.bfloat16, device="cuda") for s in SHAPES]
    ours = [q.make_empty(s, dtype=torch.bfloat16, device="cuda") for s in SHAPES]
    for a, b in zip(ref, ours):
        for x, y in zip(_mx_buffers(a), _mx_buffers(b)):
            if x is not None:
                x.random_(0, 256)
                y.copy_(x)
    # Flat sources, as the bucket's param-buffer slices; the second round reuses the table.
    for seed in (0, 1):
        srcs = [s.view(-1) for s in _srcs(seed)]
        for s, d in zip(srcs, ref):
            q.update_quantized(s.view(d.shape), d)
        before = mtc.CALLS["mxfp8_table"]
        copy_tensors_to_quantized_params(ours, srcs)
        assert mtc.CALLS["mxfp8_table"] == before + 1
        torch.cuda.synchronize()
        for shape, a, b in zip(SHAPES, ref, ours):
            # Data bitwise; scales bitwise (compact layout: the valid blocks, padding zero).
            _assert_mxfp8_equal(a, b, shape, swizzled)


@pytest.mark.parametrize("swizzled", [False, True])
@pytest.mark.parametrize("rowwise,colwise", [(True, True), (True, False), (False, True)])
def test_quantizer_decides_usage_and_layout(rowwise, colwise, swizzled):
    """As TE's convert_and_update_tensor: the quantizer's usages and layout win over the
    tensor's (both usages, opposite layout here); unused buffers are dropped."""
    import transformer_engine.pytorch  # noqa: F401
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer

    from megatron.core.fp8_utils import copy_tensors_to_quantized_params

    made = MXFP8Quantizer(tex.DType.kFloat8E4M3, rowwise=True, columnwise=True)
    made.optimize_for_gemm = not swizzled
    q = MXFP8Quantizer(tex.DType.kFloat8E4M3, rowwise=rowwise, columnwise=colwise)
    q.optimize_for_gemm = swizzled
    ref = [made.make_empty(s, dtype=torch.bfloat16, device="cuda") for s in SHAPES]
    ours = [made.make_empty(s, dtype=torch.bfloat16, device="cuda") for s in SHAPES]
    for a, b in zip(ref, ours):
        a._quantizer = b._quantizer = q
    srcs = _srcs(2)
    for s, d in zip(srcs, ref):
        q.update_quantized(s, d)
    before = mtc.CALLS["mxfp8_table"]
    copy_tensors_to_quantized_params(ours, srcs)
    assert mtc.CALLS["mxfp8_table"] == before + 1
    torch.cuda.synchronize()
    for shape, a, b in zip(SHAPES, ref, ours):
        assert a._with_gemm_swizzled_scales == b._with_gemm_swizzled_scales == swizzled
        _assert_mxfp8_equal(a, b, shape, swizzled)


def test_prepare_copy_matches_foreach_copy():
    torch.manual_seed(0)
    numels = [70000, 4097, 128, 3 * 65536 + 4]
    # Grad cast: bf16 ranges into a fresh fp32 allocation at 16-byte aligned offsets.
    grads = [(torch.randn(n, device="cuda") * 1e3).to(torch.bfloat16) for n in numels]
    offsets, total = [], 0
    for g in grads:
        offsets.append(total)
        total += -(-g.numel() // 4) * 4
    cast = mtc.prepare_copy(grads, dst_offsets=[4 * o for o in offsets], dst_dtype=torch.float32)
    assert cast is not None
    for _ in range(2):
        buf = torch.empty(total, device="cuda")
        ref = torch.empty(total, device="cuda")
        cast(buf.data_ptr())
        torch._foreach_copy_([ref[o : o + g.numel()] for o, g in zip(offsets, grads)], grads)
        for o, g in zip(offsets, grads):
            assert torch.equal(buf[o : o + g.numel()], ref[o : o + g.numel()])
    # Param staging: fp32 main params into bf16 param-buffer shards (round to nearest even).
    mains = [torch.randn(n, device="cuda") * 1e3 for n in numels]
    mains[0][:3] = torch.tensor([float("inf"), float("nan"), 3.4e38])
    shards = [torch.empty(n, device="cuda", dtype=torch.bfloat16) for n in numels]
    stage = mtc.prepare_copy(mains, shards)
    assert stage is not None
    stage()
    for m, s in zip(mains, shards):
        assert torch.equal(s.view(torch.int16), m.to(torch.bfloat16).view(torch.int16))


def test_copy_matches_copy_of_each():
    biases = [torch.randn(128, device="cuda") for _ in range(35)]
    bounds = [torch.randn(2, device="cuda") for _ in range(35)]
    new_bias, new_bounds = torch.randn(35, 128, device="cuda"), torch.randn(35, 2, device="cuda")
    assert mtc.copy_(biases + bounds, [*new_bias, *new_bounds])
    for b, n in zip(biases + bounds, [*new_bias, *new_bounds]):
        assert torch.equal(b, n)


def _params(dtypes):
    named = []
    for i, (n, pdt, gdt) in enumerate(dtypes):
        p = torch.nn.Parameter(torch.zeros(n, device="cuda", dtype=pdt))
        p.main_grad = torch.randn(n, device="cuda").to(gdt)
        named.append((f"decoder.layers.{i // 2}.mod{i}.weight", p))
    return named


def test_deferred_grad_adds_bitwise_per_layer():
    named = _params(
        [
            (128, torch.bfloat16, torch.bfloat16),
            (10240, torch.bfloat16, torch.bfloat16),
            (3072, torch.bfloat16, torch.float32),
            (128, torch.float32, torch.float32),
        ]
    )
    deferred = mtc.deferred_grad_adds(named)
    ref = {id(p): p.main_grad.clone() for _, p in named}
    params = [p for _, p in named]
    # Layer 0: two params of one dtype pair (one launch); layer 1: two dtype pairs (two
    # launches), then a second grad of the last param (one more).
    order = [params[0], params[1], params[2], params[3], params[3]]
    before = mtc.CALLS["grad_add_table"]
    for p in order:
        grad = (torch.randn(p.numel(), device="cuda") * 7).to(p.dtype)
        ref[id(p)].add_(grad)
        assert deferred.covers(p, grad)
        deferred.add(p, grad)
    deferred.flush()
    deferred.flush()
    assert mtc.CALLS["grad_add_table"] - before == 4
    for p in params:
        assert torch.equal(p.main_grad, ref[id(p)])


def test_ddp_hook_batches_1d_grad_adds():
    from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
    from megatron.core.transformer import TransformerConfig
    from tests.unit_tests.test_utilities import Utils

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(64, 64, bias=False)
            self.norm_weight = torch.nn.Parameter(torch.randn(64))
            self.gate = torch.nn.Parameter(torch.randn(128))

        def forward(self, x):
            return self.linear(x) * self.norm_weight + self.gate[:64].sum()

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([Layer() for _ in range(3)])

        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return x

    Utils.initialize_model_parallel()
    try:
        torch.manual_seed(0)
        models = [Model().cuda().bfloat16(), Model().cuda().bfloat16()]
        models[1].load_state_dict(models[0].state_dict())
        config = TransformerConfig(num_attention_heads=1, num_layers=1)
        ddp_config = DistributedDataParallelConfig(
            overlap_grad_reduce=True, bucket_size=4096, use_cute_dsl_multi_tensor_cast=True
        )
        ddps = [DistributedDataParallel(config, ddp_config, module=m) for m in models]
        assert ddps[0].deferred_grad_adds is not None
        ddps[1].deferred_grad_adds = None  # the reference: one add_ per param
        x = torch.randn(8, 64, device="cuda", dtype=torch.bfloat16)
        before = mtc.CALLS["grad_add_table"]
        for ddp in ddps:
            ddp.zero_grad_buffer()
            for _ in range(2):  # two steps: the first records the golden grad-ready counts
                ddp.zero_grad_buffer()
                ddp(x).float().square().sum().backward()
                ddp.finish_grad_sync()
        assert mtc.CALLS["grad_add_table"] > before
        for (name, a), b in zip(models[0].named_parameters(), models[1].parameters()):
            assert torch.equal(a.main_grad, b.main_grad), name
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("num_tensors", [7, 14])  # the slot path, then the table path
@pytest.mark.parametrize("add", [False, True])
@pytest.mark.parametrize("src_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("dst_dtype", [torch.float32, torch.bfloat16])
def test_copy_and_add_match_aten_bitwise(num_tensors, add, src_dtype, dst_dtype):
    torch.manual_seed(0)
    numels = ([128, 3072, 10240, 1, 7, 65536 * 3 + 5, 1_000_003] * 2)[:num_tensors]
    srcs = [(torch.randn(n, device="cuda") * 1e3).to(src_dtype) for n in numels]
    srcs[0][:4] = torch.tensor([float("inf"), float("nan"), -0.0, 3.3e38])
    dsts = [torch.randn(n, device="cuda").to(dst_dtype) for n in numels]
    ref = [d.clone() for d in dsts]
    for r, s in zip(ref, srcs):
        r.add_(s) if add else r.copy_(s)
    assert mtc._KERNELS.copy_(dsts, srcs, add=add)
    bits = torch.int16 if dst_dtype is torch.bfloat16 else torch.int32
    for r, d in zip(ref, dsts):
        assert torch.equal(r.view(bits), d.view(bits))


def test_copy_of_misaligned_views():
    base = torch.randn(1000, device="cuda")
    dst = torch.zeros(1000, device="cuda", dtype=torch.bfloat16)
    assert mtc.copy_([dst[1:998]], [base[3:1000]])
    assert torch.equal(dst[1:998], base[3:1000].to(torch.bfloat16))


def test_disabled_paths_do_nothing(monkeypatch):
    monkeypatch.setattr(mtc, "_KERNELS", None)
    x = [torch.zeros(4, device="cuda")]
    assert not mtc.copy_(x, x)
    assert mtc.prepare_copy(x, x) is None
    assert mtc.deferred_grad_adds([]) is None
    assert not mtc.quantize_mxfp8(x, x, [None])


def test_without_sm100_the_flag_warns(monkeypatch, caplog):
    monkeypatch.setattr(mtc, "_KERNELS", None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (9, 0))
    with caplog.at_level(logging.WARNING):
        assert not mtc.enable()
    (record,) = caplog.records
    assert record.getMessage().startswith("--use-cute-dsl-multi-tensor-cast is set but not applied")


def test_uncovered_lists_warn_once_per_reason(monkeypatch, caplog):
    """A list the kernels do not take keeps its per-tensor path and warns, once per reason."""
    monkeypatch.setattr(mtc, "CALLS", Counter())
    src = torch.zeros(64, 64, device="cuda", dtype=torch.bfloat16)
    strided = torch.zeros(64, 2, device="cuda")[:, 0]
    with caplog.at_level(logging.WARNING):
        for _ in range(2):
            assert not mtc.quantize_mxfp8([src], [src], [None])
            assert not mtc.copy_([strided], [strided])
    messages = [record.getMessage() for record in caplog.records]
    assert len(messages) == 2
    assert "re-quantized by Transformer Engine" in messages[0] and "quantizer:" in messages[0]
    assert "left to one copy_ per tensor" in messages[1]
    assert mtc.CALLS["mxfp8_te:quantizer:NoneType"] == 2 and mtc.CALLS["copy_aten"] == 2


def test_mxfp8_cast_table_dies_with_its_buffers():
    """A prepared cast is not reused for new buffers at old addresses: its entry dies with them."""
    import gc

    import transformer_engine.pytorch  # noqa: F401
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer

    from megatron.core.fp8_utils import copy_tensors_to_quantized_params

    q = MXFP8Quantizer(tex.DType.kFloat8E4M3, rowwise=True, columnwise=True)
    q.optimize_for_gemm = True
    srcs = _srcs(3)
    ref = [q.make_empty(s, dtype=torch.bfloat16, device="cuda") for s in SHAPES]
    for s, d in zip(srcs, ref):
        q.update_quantized(s, d)
    for _ in range(3):
        ours = [q.make_empty(s, dtype=torch.bfloat16, device="cuda") for s in SHAPES]
        for buf in (buf for d in ours for buf in _mx_buffers(d)):
            buf.fill_(0x7F)  # stale bytes, padding included
        gc.collect()  # drop the entries of buffers other tests freed in reference cycles
        before = len(mtc._MXFP8_CASTS)
        copy_tensors_to_quantized_params(ours, srcs)
        assert len(mtc._MXFP8_CASTS) == before + 1
        for shape, a, b in zip(SHAPES, ref, ours):
            _assert_mxfp8_equal(a, b, shape, True)
        del ours, a, b, buf
        gc.collect()
        assert len(mtc._MXFP8_CASTS) == before
