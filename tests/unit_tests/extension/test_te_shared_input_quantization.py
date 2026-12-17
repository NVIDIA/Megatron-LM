# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""One MXFP8 quantization of an input shared by two TE Linears (``te_shared_input_quantization``,
``MCORE_DSV4_SHARED_INPUT_QUANT``) against each layer quantizing its own input.

DeepSeek-V4 attention's query down-projection (wq_a) reads h, its KV projection (wkv) reads the
halo rows followed by h's memory (one buffer, ``MCORE_DSV4_CP_HALO_KV_BUFFER``), or h itself
without context parallelism. Checked on one GPU:

* the quantization: x quantized into rows head.. of [head; x] buffers, then the head rows and the
  interleaved column-wise scale tiles, equal TE's own quantization of x and of [head; x] byte for
  byte, all four buffers (row- and column-wise FP8 data and GEMM-swizzled scales), for the proxy
  shape and smaller ones, with -0.0, zero blocks, subnormals, large values and block maxima on
  E8M0 boundaries;
* a pair built like DSv4's (Megatron ``TELinear`` duplicated and ``TEColumnParallelLinear``, fused
  FP32 main_grad accumulation, MXFP8 primary weights or BF16 weights quantized per forward, the
  swizzled weight-scale cache off and on): several microbatches, the first flagged, give
  bit-identical outputs, input gradients and main_grads with sharing off and on, eagerly and
  replayed from one CUDA graph over all microbatches, and with sharing every microbatch quantizes
  x once into the shared buffers and only the head rows for the second layer;
* the activations kept for backward shrink by x's column-wise copy;
* fallbacks, which quantize as before and stay bit-identical: a second input that is a copy of
  [head; x] (``torch.cat``), ``save_original_input``, BF16 execution, no gradients, head rows that
  are not whole 128-row tiles.
"""

import importlib

import pytest
import torch

from megatron.core.enums import Fp8Recipe
from megatron.core.extensions import mxfp8_weight_swizzle_cache as swizzle_cache
from megatron.core.extensions import te_shared_input_quantization as shared_quant
from megatron.core.extensions.transformer_engine import HAVE_TE
from megatron.core.fp8_utils import get_fp8_context
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import init_method_normal
from tests.unit_tests.determinism.kernels.harness import bytes_equal
from tests.unit_tests.test_utilities import Utils

if HAVE_TE:
    from megatron.core.extensions.transformer_engine import TEColumnParallelLinear, TELinear


def _mxfp8_available():
    if not (torch.cuda.is_available() and HAVE_TE and shared_quant.HAVE_TE_MXFP8):
        return False, "needs a GPU and Transformer Engine with MXFP8 tensors"
    import transformer_engine.pytorch as te

    return te.is_mxfp8_available(return_reason=True)


MXFP8_AVAILABLE, MXFP8_REASON = _mxfp8_available()
pytestmark = [
    pytest.mark.internal,
    pytest.mark.launch_on_gb200,
    pytest.mark.skipif(not MXFP8_AVAILABLE, reason=str(MXFP8_REASON)),
]

MICROBATCHES = 3


@pytest.fixture(autouse=True)
def model_parallel(monkeypatch):
    """One rank, deterministic GEMM algorithms, TE's module functions restored afterwards."""
    monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "0")
    linear_module = importlib.import_module(shared_quant._TE_LINEAR_MODULE)
    # Records the current functions, so that teardown removes the wrappers the tests install.
    monkeypatch.setattr(linear_module, "_linear_forward_impl", linear_module._linear_forward_impl)
    for name in swizzle_cache._TE_MODULES:
        module = importlib.import_module(name)
        monkeypatch.setattr(module, "quantize_weight", module.quantize_weight)
    Utils.initialize_model_parallel(1, 1)
    model_parallel_cuda_manual_seed(123)
    yield
    shared_quant._state.armed = None
    Utils.destroy_model_parallel()


@pytest.fixture
def shares(monkeypatch):
    """The shared quantizations that happened: ("first", rows) and ("second", head rows)."""
    calls = []
    first, second = shared_quant._quantize_first, shared_quant._quantize_second

    def spy_first(shared, quantizer, x):
        out = first(shared, quantizer, x)
        if out is not None:
            calls.append(("first", x.numel() // x.shape[-1]))
        return out

    def spy_second(shared, quantizer, t):
        head = shared.head_rows
        out = second(shared, quantizer, t)
        if out is not None:
            calls.append(("second", head))
        return out

    monkeypatch.setattr(shared_quant, "_quantize_first", spy_first)
    monkeypatch.setattr(shared_quant, "_quantize_second", spy_second)
    return calls


def test_switch_is_off_by_default(monkeypatch):
    from megatron.core.env_flags import env_flag

    monkeypatch.delenv("MCORE_DSV4_SHARED_INPUT_QUANT", raising=False)
    assert env_flag("MCORE_DSV4_SHARED_INPUT_QUANT", False) is False
    monkeypatch.setenv("MCORE_DSV4_SHARED_INPUT_QUANT", "1")
    assert env_flag("MCORE_DSV4_SHARED_INPUT_QUANT", False) is True


# ---- the quantization --------------------------------------------------------------------------


def _special(rows, features, seed):
    """BF16 values with per-32x32-block magnitudes 2^-30..2^10, -0.0 and +0.0 elements, zero
    blocks of both signs, a row of -0.0, subnormals, values near the BF16 maximum and block maxima
    on E8M0 boundaries (448 * 2^k)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(rows, features, device="cuda", generator=g)
    mag = torch.randint(-30, 11, (rows // 32, features // 32), device="cuda", generator=g)
    x = x * mag.float().exp2().repeat_interleave(32, 0).repeat_interleave(32, 1)
    x = x.to(torch.bfloat16)
    x = torch.where(torch.rand(x.shape, device="cuda", generator=g) < 0.05, 0.0, x)
    neg = torch.rand(x.shape, device="cuda", generator=g) < 0.05
    x = torch.where(neg, torch.full_like(x, -0.0), x)
    x[0:32, 0:32] = 0.0
    x[32:64, 32:64] = -0.0
    x[5] = -0.0
    x[64:96, 64:96] = 1e-39
    x[96:128, 96:128] = -3.0e38
    x[7, 128:160] = 448.0 * 4
    x[8, 160:192] = -448.0 / 8
    return x.contiguous()


def _te_quantizer():
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer

    quantizer = MXFP8Quantizer(tex.DType.kFloat8E4M3, rowwise=True, columnwise=True)
    # As TE's Linear sets its input quantizer (_get_quantizers).
    quantizer.internal = True
    quantizer.optimize_for_gemm = True
    return quantizer


def _buffers(t):
    return [t._rowwise_data, t._rowwise_scale_inv, t._columnwise_data, t._columnwise_scale_inv]


@pytest.mark.parametrize(
    "head,rows,features",
    [(128, 4096, 5120), (0, 4096, 5120), (128, 512, 256), (128, 256, 256), (256, 384, 512)],
    ids=["proxy-cp", "proxy-cp1", "cp2-test", "cp4-test", "head256"],
)
def test_shared_quantization_matches_te_bytes(head, rows, features):
    """x into rows head.. of the [head; x] buffers, then the head rows: every byte of x's and
    [head; x]'s quantization equals TE's own (row- and column-wise data and swizzled scales)."""
    quantizer = _te_quantizer()
    full = _special(head + rows, features, seed=head + rows + features)
    x = full[head:]
    reference_x = quantizer(x)
    reference_full = quantizer(full)
    shared = shared_quant._Shared(x, head)
    first = shared_quant._quantize_first(shared, quantizer, x)
    assert first is not None and shared.ready
    for name, got, want in zip(
        ("rowwise", "rowwise scales", "columnwise", "columnwise scales"),
        _buffers(first),
        _buffers(reference_x),
    ):
        assert bytes_equal(got, want), f"x {name}"
    assert first._rowwise_data.data_ptr() == shared.rowwise.data_ptr() + head * features
    second = shared_quant._quantize_second(shared, quantizer, full)
    assert second is not None and not shared.ready, "the second call releases the buffers"
    for name, got, want in zip(
        ("rowwise", "rowwise scales", "columnwise", "columnwise scales"),
        _buffers(second),
        _buffers(reference_full),
    ):
        assert bytes_equal(got, want), f"[head; x] {name}"
    assert second._with_gemm_swizzled_scales and first._with_gemm_swizzled_scales
    # x's FP8 data is shared, row- and column-wise; the tensor objects are not.
    assert second._columnwise_data.data_ptr() + head * features == first._columnwise_data.data_ptr()
    assert second._columnwise_data is not first._columnwise_data
    # The case does carry signed zeros into the FP8 data.
    assert int((reference_full._columnwise_data == 0x80).sum()) > 0


def test_second_input_must_cover_x():
    """A [head; x] copy (torch.cat) or an input of another size is not covered: no sharing."""
    quantizer = _te_quantizer()
    full = _special(128 + 256, 256, seed=3)
    x = full[128:]
    for other in (torch.cat((full[:128], x)), full[64:], full[:-128]):
        shared = shared_quant._Shared(x, 128)
        assert shared_quant._quantize_first(shared, quantizer, x) is not None
        assert not shared.covers(other)
        assert shared_quant._quantize_second(shared, quantizer, other) is None
        assert not shared.ready


# ---- a pair of Megatron TE linears as DSv4 attention builds them ---------------------------------

K, Q_RANK, KV_DIM = 1024, 256, 512


def _config(fp8_param=True, fp8=True):
    kwargs = dict(
        num_layers=1,
        hidden_size=K,
        num_attention_heads=8,
        use_cpu_initialization=False,
        bf16=True,
        params_dtype=torch.bfloat16,
        gradient_accumulation_fusion=True,
    )
    if fp8:
        kwargs.update(fp8="e4m3", fp8_recipe=Fp8Recipe.mxfp8, fp8_param=fp8_param)
    return TransformerConfig(**kwargs)


def _build_pair(config):
    """wq_a (``backend.linear()``, duplicated) and wkv (``backend.column_parallel_linear()``)."""
    init_method = init_method_normal(0.02)
    with get_fp8_context(config, 0, is_init=True):
        wq_a = TELinear(
            K,
            Q_RANK,
            parallel_mode="duplicated",
            config=config,
            init_method=init_method,
            bias=False,
            skip_bias_add=False,
            skip_weight_param_allocation=False,
            is_expert=False,
            tp_group=None,
        ).cuda()
        wkv = TEColumnParallelLinear(
            K,
            KV_DIM,
            config=config,
            init_method=init_method,
            gather_output=False,
            bias=False,
            skip_bias_add=False,
            is_expert=False,
        ).cuda()
    for module in (wq_a, wkv):
        module.weight.main_grad = torch.zeros(
            module.weight.shape, dtype=torch.float32, device="cuda"
        )
        module.weight.grad_added_to_main_grad = False
    return wq_a, wkv


class _Switch:
    """head_rows for enable(): ``head`` while ``on``, else None (each layer quantizes)."""

    def __init__(self, head):
        self.head = head
        self.on = False

    def __call__(self, x):
        return self.head if self.on else None


def _data(head, rows, seed=2026):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, device="cuda", generator=g).to(torch.bfloat16)

    return [
        (randn(head + rows, K), randn(rows, 1, Q_RANK), randn(head + rows, KV_DIM))
        for _ in range(MICROBATCHES)
    ]


def _microbatches(config, wq_a, wkv, data, head, *, layout="buffer", sync=True):
    """Forward and backward of every microbatch: wq_a reads x = rows head.. of a [head; x]
    buffer (a leaf), wkv reads the buffer (``layout="buffer"``, as with the halo KV buffer; x
    itself if head is 0) or a torch.cat copy of it (``layout="cat"``). Returns per microbatch
    the two outputs and the buffer's gradient, then both main_grads."""
    for module in (wq_a, wkv):
        module.weight.main_grad.zero_()
        module.weight.grad_added_to_main_grad = False
        module.is_first_microbatch = True
    results = []
    for source, grad_q, grad_kv in data:
        buffer = source.detach().clone().requires_grad_()
        rows = buffer.shape[0] - head
        x = buffer[head:].view(rows, 1, K)
        with get_fp8_context(config):
            q, _ = wq_a(x)
            if layout == "cat":
                kv_input = torch.cat((buffer[:head], buffer[head:]))
            else:
                kv_input = buffer
            kv, _ = wkv(kv_input)
        torch.autograd.backward((q, kv), (grad_q, grad_kv))
        results.append([q.detach().clone(), kv.detach().clone(), buffer.grad.clone()])
    results.append([wq_a.weight.main_grad.clone(), wkv.weight.main_grad.clone()])
    if sync:
        torch.cuda.synchronize()
    return results


def _mismatches(name, got, want):
    bad = []
    for index, (got_tensors, want_tensors) in enumerate(zip(got, want)):
        for slot, (a, b) in enumerate(zip(got_tensors, want_tensors)):
            if not bytes_equal(a, b):
                bad.append(f"{name}: microbatch {index} tensor {slot}")
    return bad


@pytest.mark.parametrize(
    "precision,swizzle,head",
    [
        ("mxfp8-param", True, 128),
        ("mxfp8-param", False, 128),
        ("mxfp8", False, 128),
        ("mxfp8-param", True, 0),
        ("mxfp8", False, 256),
    ],
    ids=["param-swizzle", "param", "bf16-weights", "param-swizzle-head0", "bf16-weights-head256"],
)
def test_pair_bit_identical(monkeypatch, shares, precision, swizzle, head):
    """Off (twice) and on (twice): outputs, input gradients and main_grads bit for bit; on, each
    microbatch quantizes x once into the shared buffers and only the head rows for wkv."""
    monkeypatch.setattr(swizzle_cache, "MXFP8_WEIGHT_SWIZZLE_CACHE", swizzle)
    config = _config(fp8_param=precision == "mxfp8-param")
    wq_a, wkv = _build_pair(config)
    switch = _Switch(head)
    assert shared_quant.enable(wq_a, wkv, switch)
    rows = 512
    data = _data(head, rows)
    results = {}
    for name in ("off", "off again", "on", "on again"):
        switch.on = name.startswith("on")
        shares.clear()
        results[name] = _microbatches(config, wq_a, wkv, data, head)
        expected = [("first", rows), ("second", head)] * MICROBATCHES if switch.on else []
        assert shares == expected, f"{name}: {shares}"
    reference = results.pop("off")
    bad = []
    for name, result in results.items():
        bad += _mismatches(name, result, reference)
    assert not bad, bad


def test_pair_captures_in_one_cuda_graph(monkeypatch, shares):
    """All microbatches' forward and backward with sharing, captured in one CUDA graph (as
    ``--cuda-graph-impl full_iteration`` does), replay the eager run without sharing bit for bit."""
    monkeypatch.setattr(swizzle_cache, "MXFP8_WEIGHT_SWIZZLE_CACHE", True)
    config = _config(fp8_param=True)
    wq_a, wkv = _build_pair(config)
    switch = _Switch(128)
    assert shared_quant.enable(wq_a, wkv, switch)
    data = _data(128, 512)
    reference = _microbatches(config, wq_a, wkv, data, 128)
    switch.on = True
    eager = _microbatches(config, wq_a, wkv, data, 128)  # also the warm-up before the capture
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    shares.clear()
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        captured = _microbatches(config, wq_a, wkv, data, 128, sync=False)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    assert shares == [("first", 512), ("second", 128)] * MICROBATCHES, shares
    bad = _mismatches("eager on", eager, reference)
    for index in range(2):
        graph.replay()
        torch.cuda.synchronize()
        bad += _mismatches(f"replay {index}", [[t.clone() for t in r] for r in captured], reference)
    del graph, captured
    assert not bad, bad


def test_saved_activations_shrink_by_x_columnwise_copy():
    """After the forward, the two layers keep [head; x]'s column-wise data once (wq_a's is a view
    of wkv's): x's column-wise copy, rows x features bytes, less than without sharing."""
    config = _config(fp8_param=True)
    wq_a, wkv = _build_pair(config)
    switch = _Switch(128)
    assert shared_quant.enable(wq_a, wkv, switch)
    head, rows = 128, 4096
    source = torch.randn(head + rows, K, device="cuda").to(torch.bfloat16)
    for module in (wq_a, wkv):
        module.is_first_microbatch = True

    def kept_after_forward():
        buffer = source.clone().requires_grad_()
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        with get_fp8_context(config):
            q, _ = wq_a(buffer[head:].view(rows, 1, K))
            kv, _ = wkv(buffer)
        torch.cuda.synchronize()
        kept = torch.cuda.memory_allocated() - before
        (q.float().sum() + kv.float().sum()).backward()
        torch.cuda.synchronize()
        return kept

    kept_after_forward()  # warm-up (weight workspaces, cuBLAS)
    off = kept_after_forward()
    switch.on = True
    on = kept_after_forward()
    assert abs((off - on) - rows * K) < 64 * 1024, (off, on, rows * K)


@pytest.mark.parametrize("case", ["cat", "save-original-input", "bf16", "no-grad", "head64"])
def test_fallbacks_quantize_separately(monkeypatch, shares, case):
    """Where sharing does not apply, each layer quantizes its own input, bit-identically."""
    config = _config(fp8_param=True, fp8=case != "bf16")
    wq_a, wkv = _build_pair(config)
    head = 64 if case == "head64" else 128
    switch = _Switch(head)
    assert shared_quant.enable(wq_a, wkv, switch)
    if case == "save-original-input":
        from megatron.core.extensions.transformer_engine import set_save_original_input

        set_save_original_input(wkv)
    layout = "cat" if case == "cat" else "buffer"
    data = _data(head, 512)
    if case == "no-grad":
        outputs = {}
        for on in (False, True):
            switch.on = on
            with torch.no_grad(), get_fp8_context(config):
                source = data[0][0]
                q, _ = wq_a(source[head:].view(-1, 1, K))
                kv, _ = wkv(source)
            outputs[on] = (q.clone(), kv.clone())
        assert bytes_equal(outputs[True][0], outputs[False][0])
        assert bytes_equal(outputs[True][1], outputs[False][1])
        assert shares == []
        return
    reference = _microbatches(config, wq_a, wkv, data, head, layout=layout)
    switch.on = True
    shares.clear()
    result = _microbatches(config, wq_a, wkv, data, head, layout=layout)
    if case == "cat":
        # wq_a still quantizes into the shared buffers; wkv's copy is not x's memory.
        assert shares == [("first", 512)] * MICROBATCHES, shares
    elif case == "save-original-input":
        assert shares == [("first", 512)] * MICROBATCHES, shares
    else:
        assert shares == [], shares
    assert shared_quant._state.armed is None
    bad = _mismatches("on", result, reference)
    assert not bad, bad
