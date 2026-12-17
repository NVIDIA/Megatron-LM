# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Output-RoPE reconstruction, replay and shared-storage regression coverage.

Also the opt-in in-place un-rotation in backward (MCORE_OUTPUT_ROPE_DO_INPLACE for the output
gradient, MCORE_OUTPUT_ROPE_O_INPLACE for the saved output): it must hand the sparse-attention
backward the same bits, so that dq, dkv, d_sink and the parameter gradients do not change.
"""

import inspect
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from megatron.core.fusions.fused_mla_yarn_rope_apply import fused_mla_rope_out_of_place
from megatron.core.ops.attention.csa import output_rope
from megatron.core.ops.attention.csa.output_rope import (
    OutputRopeParams,
    undo_output_rope_for_backward,
)
from megatron.core.transformer.experimental_attention_variant import (
    deepseek_v4_hybrid_attention as dsv4_attention,
)
from megatron.core.transformer.experimental_attention_variant.csa_utils import (
    csa2_indexer,
    fused_sparse_attention,
    packed_sparse_attention,
)
from tests.unit_tests.determinism.kernels.harness import (
    assert_replays_bit_exact,
    bytes_equal,
    seeded,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("layout", ["sbhd", "thd", "thd_cp"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("heads", [2, 64])
def test_output_rope_reconstruction(monkeypatch, layout, dtype, heads):
    """Preserve aliases and the NoPE prefix, including B>1 and packed CP positions."""
    seeded()
    # The default, out-of-place reconstruction, whatever the environment selects.
    _set_switches(monkeypatch, False, False)
    cu = None if layout == "sbhd" else torch.tensor([0, 6, 6, 16], device="cuda", dtype=torch.int32)
    positions = (
        torch.tensor([2, 3, 4, 5, 0, 1, 2, 3], device="cuda") if layout == "thd_cp" else None
    )
    rows = 8 if layout == "thd_cp" else 16
    x = torch.randn(rows, heads, 512, device="cuda", dtype=dtype)
    grad = torch.randn_like(x)
    angles = torch.randn(16, 32, device="cuda").repeat(1, 2)
    cos, sin = angles.cos(), angles.sin()
    params = OutputRopeParams(
        cos, sin, 448, 64, cu, position_ids=positions, sbhd_batch_size=2 if cu is None else None
    )
    original, original_grad = x.clone(), grad.clone()

    # Compare with the existing autograd path, including its exact backward arithmetic.
    ref = x.detach().clone().requires_grad_(True)
    ref_view = ref.view(8, 2, heads, 512) if cu is None else ref
    expected = fused_mla_rope_out_of_place(
        ref_view,
        cos,
        sin,
        448,
        64,
        cu,
        0,
        1,
        inverse=True,
        remove_interleaving=True,
        position_ids=positions,
    ).view_as(x)
    expected.backward(grad.clone())

    def run(value, upstream):
        # Exercise the real adapter's padded-head slice before RoPE reconstruction.
        backend_out = value.new_zeros((rows, 64, 512))
        backend_out[:, :heads] = value
        lse = torch.zeros(rows, 64, device=value.device)
        indices = torch.zeros(rows, 1, device=value.device, dtype=torch.int32)
        with (
            patch.object(
                fused_sparse_attention,
                "_flash_mla_sparse_fwd",
                return_value=(backend_out, None, lse),
            ),
            patch.object(fused_sparse_attention, "_get_head_padding", return_value=64),
            patch.object(fused_sparse_attention, "_get_topk_alignment", return_value=1),
        ):
            rotated, _, _ = fused_sparse_attention._csa_fwd_flash_mla(
                value, value.new_empty((rows, 512)), indices, 1.0
            )
        params.apply_(rotated)
        saved = rotated.clone()
        restored, restored_grad = undo_output_rope_for_backward(params, rotated, upstream)
        # Forward output may still be saved by the projection, and upstream can alias another edge.
        torch.testing.assert_close(rotated, saved, rtol=0, atol=0)
        torch.testing.assert_close(upstream, original_grad, rtol=0, atol=0)
        return rotated, restored, restored_grad

    actual, restored, restored_grad = run(x, grad)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(restored_grad, ref.grad, rtol=0, atol=0)
    torch.testing.assert_close(restored[..., :448], original[..., :448], rtol=0, atol=0)
    # Saved BF16 outputs undergo one extra rounding; reconstruction is not bit-exact to the input.
    tolerance = 2e-2 if dtype == torch.bfloat16 else 1e-6
    torch.testing.assert_close(restored, original, rtol=tolerance, atol=tolerance)
    assert_replays_bit_exact(
        run, (x, grad), backward=False, contention=True, what="CSA output RoPE"
    )


def test_output_rope_shared_expanded_gradient():
    """A broadcast upstream gradient must remain unchanged after attention backward preparation."""
    seeded()
    angles = torch.randn(8, 32, device="cuda").repeat(1, 2)
    params = OutputRopeParams(angles.cos(), angles.sin(), 448, 64, sbhd_batch_size=1)
    x = params.apply_(torch.randn(8, 3, 512, device="cuda"))
    upstream = torch.ones(1, 1, 512, device="cuda").expand_as(x)
    saved = x.clone()
    _, grad = undo_output_rope_for_backward(params, x, upstream)
    torch.testing.assert_close(x, saved, rtol=0, atol=0)
    assert torch.equal(upstream, torch.ones_like(upstream))
    assert grad.is_contiguous()


# ----------------------------------------------------------------------------------------------
# In-place un-rotation in backward (MCORE_OUTPUT_ROPE_DO_INPLACE, MCORE_OUTPUT_ROPE_O_INPLACE)
# ----------------------------------------------------------------------------------------------

# Switch settings: (un-rotate the output gradient in place, un-rotate the saved output in place).
_SWITCHES = {"dO": (True, False), "O": (False, True), "dO+O": (True, True)}
_KERNEL_INPUTS = ("q", "kv", "out", "dO", "lse")
_REAL_SPARSE_ATTENTION_BACKWARD = fused_sparse_attention._csa_sparse_attention_backward


def _set_switches(monkeypatch, do_in_place, o_in_place):
    """Toggle the switches, which the module otherwise reads once at import."""
    monkeypatch.setattr(output_rope, "OUTPUT_ROPE_DO_INPLACE", do_in_place)
    monkeypatch.setattr(output_rope, "OUTPUT_ROPE_O_INPLACE", o_in_place)


def _forget_launch_keys(monkeypatch):
    """Start without recorded launch keys, so the first launch of a shape is out of place."""
    monkeypatch.setattr(output_rope, "_TUNED_LAUNCH_KEYS", set())


def _rope_tables(positions):
    """BF16 cos/sin [positions, 64] as DSv4 caches them for the output rotation (mscale 1)."""
    inv_freq = 1.0 / 10000 ** (torch.arange(0, 64, 2, device="cuda").float() / 64)
    angles = torch.outer(torch.arange(positions, device="cuda").float(), inv_freq).repeat(1, 2)
    return angles.cos().bfloat16(), angles.sin().bfloat16()


@pytest.mark.parametrize("switches", list(_SWITCHES))
@pytest.mark.parametrize("layout", ["sbhd", "thd", "thd_cp"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_output_rope_in_place_reconstruction_matches(monkeypatch, switches, layout, dtype):
    """In place, backward gets the out-of-place bits, and only the tensors it may own change.

    The first launch of a shape reconstructs the saved output out of place, which tunes the
    kernel for it; the gradient follows that launch, so it is in place from the first call.
    """
    seeded()
    _forget_launch_keys(monkeypatch)
    cu = None if layout == "sbhd" else torch.tensor([0, 6, 6, 16], device="cuda", dtype=torch.int32)
    positions = (
        torch.tensor([2, 3, 4, 5, 0, 1, 2, 3], device="cuda") if layout == "thd_cp" else None
    )
    rows = 8 if layout == "thd_cp" else 16
    cos, sin = _rope_tables(16)
    params = OutputRopeParams(
        cos,
        sin,
        448,
        64,
        cu,
        position_ids=positions,
        sbhd_batch_size=2 if cu is None else None,
        backward_may_overwrite_output=True,
    )
    rotated = params.apply_(torch.randn(rows, 64, 512, device="cuda", dtype=dtype))
    grad = torch.randn_like(rotated)
    _set_switches(monkeypatch, False, False)
    want_out, want_grad = undo_output_rope_for_backward(params, rotated.clone(), grad.clone())
    do_in_place, o_in_place = _SWITCHES[switches]
    _set_switches(monkeypatch, do_in_place, o_in_place)
    for call in range(2):
        out, upstream = rotated.clone(), grad.clone()
        version = out._version
        got_out, got_grad = undo_output_rope_for_backward(params, out, upstream)
        assert bytes_equal(got_out, want_out) and bytes_equal(got_grad, want_grad), call
        out_in_place = o_in_place and call > 0
        assert (got_out.data_ptr() == out.data_ptr()) == out_in_place
        assert (out._version != version) == out_in_place
        assert (got_grad.data_ptr() == upstream.data_ptr()) == do_in_place
        assert out_in_place or bytes_equal(out, rotated)
        assert do_in_place or bytes_equal(upstream, grad)


def _attention_inputs(function, heads, segment, valid, window, groups, rank, scale):
    """Leaves, indices and output RoPE for one attention step and its grouped projection.

    THD packs two sequences of ``segment`` physical rows holding ``valid`` tokens each; the
    other rows are padding. SBHD has ``segment`` positions and a batch of two.
    """
    thd = function != "sbhd"
    seq, batch = (2 * segment, 1) if thd else (segment, 2)
    rows = seq * batch
    row = torch.arange(rows, device="cuda")
    offset = row % segment
    padding = torch.zeros(rows, dtype=torch.bool, device="cuda")
    if thd:
        padding = offset >= torch.tensor(valid, device="cuda").repeat_interleave(segment)
    # Compact causal windows: row r attends to r, r - 1, ... within its sequence.
    keys = row[:, None] - torch.arange(window, device="cuda")
    usable = (keys >= (row - offset)[:, None]) & ~padding[:, None]
    cos, sin = _rope_tables(segment)
    params = OutputRopeParams(
        cos,
        sin,
        448,
        64,
        torch.tensor([0, segment, 2 * segment], device="cuda", dtype=torch.int32) if thd else None,
        position_ids=offset.masked_fill(padding, 0) if thd else None,
        sbhd_batch_size=None if thd else batch,
        backward_may_overwrite_output=True,
    )
    width = heads * 512 // groups
    return dict(
        function=function,
        seq=seq,
        batch=batch,
        groups=groups,
        scale=scale,
        padding=padding,
        params=params,
        indices=torch.where(usable, keys, -1).int(),
        lengths=usable.sum(-1).int(),
        q=torch.randn(rows, heads, 512, device="cuda").bfloat16(),
        kv=torch.randn(rows, 512, device="cuda").bfloat16(),
        global_kv=torch.randn(64, 1, 512, device="cuda").bfloat16(),
        sink=torch.randn(heads, device="cuda"),
        weight=(torch.randn(groups * rank, width, device="cuda") * width**-0.5).bfloat16(),
        probe=torch.randn(rows, groups, rank, device="cuda"),
        iq=torch.randn(rows, 1, 2, device="cuda"),
        ik=torch.randn(2, 2, device="cuda"),
        weights=torch.randn(rows, 1, device="cuda"),
    )


def _record(calls, q, kv, out, grad, lse):
    """Keep what the sparse-attention backward receives, and where its output and dO live."""
    calls.append((out.data_ptr(), grad.data_ptr(), [t.clone() for t in (q, kv, out, grad, lse)]))


def _spy_attention_kernels(padding, calls):
    """Deterministic stand-ins for FlashMLA's forward and cuDNN's backward.

    Rows without keys get undefined forward outputs, as in the real kernels. The backward
    records what MCore hands the kernel and, like cuDNN's, makes every gradient depend on each
    bit of the output and its gradient through rowsum(dO * O).
    """

    def forward(q, kv, _indices, scale, *, attn_sink, **_kwargs):
        out = (q.float() * scale + kv.float().mean(0) + attn_sink.float()[None, :, None]).tanh()
        lse = q.float().mean(-1)
        out[padding] = float("nan")
        lse[padding] = float("inf")
        return out.to(q.dtype), lse, None

    def backward(q, kv, out, grad, lse, *_args, **_kwargs):
        _record(calls, q, kv, out, grad, lse)
        ds = torch.exp(q.float().mean(-1) - lse) * (grad.float() * out.float()).sum(-1)
        dq = (ds[..., None] * q.float() + grad.float()).to(q.dtype)
        dkv = (kv.float() * ds.sum() + grad.float().mean((0, 1))).to(kv.dtype)
        return dq, dkv, ds.sum(0)

    return forward, backward


def _recording_backward(calls):
    """cuDNN's sparse-attention backward, recording its inputs."""

    def backward(q, kv, out, grad, lse, *args, **kwargs):
        _record(calls, q, kv, out, grad, lse)
        return _REAL_SPARSE_ATTENTION_BACKWARD(q, kv, out, grad, lse, *args, **kwargs)

    return backward


def _fake_indexer_loss(iq, ik, weights, *_args, **_kwargs):
    """Indexer objective stand-in: the joint Function only saves and scales its gradients."""
    loss = iq.sum() + ik.sum() + weights.sum()
    return loss, (torch.ones_like(iq), torch.ones_like(ik), torch.ones_like(weights))


def _build_attention(monkeypatch, inputs, do_in_place, o_in_place, real=False):
    """Forward through a CSA attention Function, its output RoPE and the grouped projection.

    ``real`` keeps FlashMLA and cuDNN; otherwise deterministic stand-ins replace them.
    """
    _set_switches(monkeypatch, do_in_place, o_in_place)
    function, padding, params = inputs["function"], inputs["padding"], inputs["params"]
    for module in (packed_sparse_attention, csa2_indexer):
        monkeypatch.setattr(module, "SPARSE_PAD_ZERO", True)
    monkeypatch.setattr(csa2_indexer, "_CUDNN_INDEXER_LOSS", False)
    monkeypatch.setattr(csa2_indexer, "_precompute_indexer_loss", _fake_indexer_loss)
    calls = []
    if real:
        backward = _recording_backward(calls)
    else:
        forward, backward = _spy_attention_kernels(padding, calls)
        for module in (packed_sparse_attention, fused_sparse_attention):
            monkeypatch.setattr(module, "_csa_fwd_flash_mla", forward)
        monkeypatch.setattr(packed_sparse_attention, "_ensure_dsa_namespace", lambda: None)
        monkeypatch.setattr(packed_sparse_attention, "get_flash_mla_topk_alignment", lambda: 1)
    for module in (packed_sparse_attention, fused_sparse_attention):
        monkeypatch.setattr(module, "_csa_sparse_attention_backward", backward)

    names = ["q", "kv", "sink", "weight"]
    if function == "joint":
        names += ["global_kv", "iq", "ik", "weights"]
    leaves = {name: inputs[name].detach().clone().requires_grad_() for name in names}
    rows = padding.numel()
    query = leaves["q"].masked_fill(padding[:, None, None], 0)
    indexer_loss = None
    if function == "packed":
        out, _, _ = packed_sparse_attention.CSASparseAttnFunc.apply(
            query,
            leaves["kv"],
            leaves["sink"],
            inputs["indices"],
            inputs["lengths"],
            inputs["scale"],
            0,
            None,
            padding,
            params,
        )
        output = out.flatten(1)
    elif function == "joint":
        prepared = csa2_indexer.CSA2IndexerInputs(
            leaves["iq"],
            leaves["ik"],
            leaves["weights"],
            1,
            torch.zeros(rows, dtype=torch.int32, device="cuda"),
            torch.full((rows,), 2, device="cuda"),
            ~padding,
            2,
            2,
            (rows,),
            thd_layout=SimpleNamespace(cp_size=1),
        )
        zeros = torch.zeros(rows, 1, dtype=torch.int32, device="cuda")
        output, indexer_loss = csa2_indexer.fused_csa2_indexer_sparse_attn(
            prepared,
            query,
            leaves["kv"],
            leaves["global_kv"],
            leaves["sink"],
            zeros,
            zeros,
            inputs["scale"],
            0.25,
            True,
            attention_indices=inputs["indices"],
            attention_topk_length=inputs["lengths"],
            q_padding_mask=padding,
            out_rope=params,
        )
    else:
        seq, batch = inputs["seq"], inputs["batch"]
        output = fused_sparse_attention.csa_sparse_attn(
            query.view(seq, batch, *query.shape[1:]),
            leaves["kv"].view(seq, batch, -1),
            leaves["sink"],
            inputs["indices"],
            inputs["scale"],
            out_rope=params,
        )
    seen = {}

    def record_projection_input_gradient(grad):
        seen["grad"] = grad.data_ptr()

    # wo_a saves a view of the rotated output for its weight gradient and returns a fresh input
    # gradient, which becomes the attention backward's dO.
    projected = output.view(inputs["seq"], inputs["batch"], inputs["groups"], -1)
    projected.register_hook(record_projection_input_gradient)
    y = dsv4_attention._GroupedProjectionBMM.apply(projected, leaves["weight"])
    objective = (y.float() * inputs["probe"].view_as(y)).sum()
    if indexer_loss is not None:
        objective = objective + indexer_loss
    return SimpleNamespace(
        objective=objective,
        leaves=leaves,
        output=output,
        # The forward output is the saved output's storage, which MCORE_OUTPUT_ROPE_O_INPLACE
        # overwrites in backward: snapshot it now.
        forward_output=output.detach().clone(),
        version=output._version,
        calls=calls,
        seen=seen,
    )


def _run_attention(monkeypatch, inputs, do_in_place, o_in_place, real=False):
    """One forward and backward: the results, and whether the output and dO were reused."""
    step = _build_attention(monkeypatch, inputs, do_in_place, o_in_place, real)
    grads = torch.autograd.grad(step.objective, list(step.leaves.values()))
    ((out_ptr, grad_ptr, kernel_inputs),) = step.calls
    return SimpleNamespace(
        output=step.forward_output,
        output_after_backward=step.output.detach().clone(),
        grads=dict(zip(step.leaves, grads)),
        kernel_inputs=kernel_inputs,
        out_in_place=out_ptr == step.output.data_ptr(),
        grad_in_place=grad_ptr == step.seen["grad"],
        version_bumped=step.output._version != step.version,
    )


def _assert_output_storage(result):
    """After backward, the forward output's storage holds raw values only if un-rotated in place.

    That storage is the attention Function's saved output, and wo_a's saved input is a view of
    it; only a reader after the attention backward would see the raw values.
    """
    raw = result.kernel_inputs[_KERNEL_INPUTS.index("out")]
    after = result.output_after_backward
    if result.out_in_place:
        assert bytes_equal(after.reshape(raw.shape), raw)
    else:
        assert bytes_equal(after, result.output)


def _mismatches(result, reference):
    """Names of what differs in bits: the output, the backward kernel's inputs, the gradients."""
    pairs = [("output", result.output, reference.output)]
    pairs += [
        (f"kernel {name}", got, want)
        for name, got, want in zip(_KERNEL_INPUTS, result.kernel_inputs, reference.kernel_inputs)
    ]
    pairs += [(f"d{name}", result.grads[name], want) for name, want in reference.grads.items()]
    return [name for name, got, want in pairs if not bytes_equal(got, want)]


@pytest.mark.parametrize("switches", list(_SWITCHES))
@pytest.mark.parametrize("function", ["packed", "joint", "sbhd"])
def test_output_rope_in_place_gradients_are_bit_identical(monkeypatch, function, switches):
    """dq, dkv, d_sink and the parameter gradients keep their bits with the switches on.

    Runs CSA2's packed and joint (attention plus indexer loss) Functions with THD padding rows,
    and the SBHD one, through their output RoPE and the grouped output projection wo_a: its
    fresh input gradient is the attention's dO, and its weight gradient reads the saved, rotated
    output. Stand-ins replace FlashMLA and cuDNN and record what MCore hands the backward.
    """
    seeded()
    _forget_launch_keys(monkeypatch)
    inputs = _attention_inputs(
        function, heads=8, segment=12, valid=(10, 11), window=4, groups=4, rank=32, scale=0.125
    )
    reference = _run_attention(monkeypatch, inputs, False, False)
    assert not (reference.out_in_place or reference.grad_in_place or reference.version_bumped)
    _assert_output_storage(reference)
    do_in_place, o_in_place = _SWITCHES[switches]
    for run in range(2):
        result = _run_attention(monkeypatch, inputs, do_in_place, o_in_place)
        assert _mismatches(result, reference) == [], f"run {run}"
        # The first run of a shape tunes the kernel with an out-of-place launch for the output.
        out_in_place = o_in_place and run > 0
        assert result.out_in_place == out_in_place and result.version_bumped == out_in_place
        assert result.grad_in_place == do_in_place
        _assert_output_storage(result)


@pytest.mark.parametrize("switches", ["off", "dO", "O"])
def test_output_rope_in_place_output_rejects_a_second_backward(monkeypatch, switches):
    """A saved reference read after the output was un-rotated raises instead of reading it.

    retain_graph keeps wo_a's saved input, a view of the output, for a second backward.
    """
    seeded()
    _forget_launch_keys(monkeypatch)
    inputs = _attention_inputs(
        "packed", heads=8, segment=12, valid=(10, 11), window=4, groups=4, rank=32, scale=0.125
    )
    do_in_place, o_in_place = _SWITCHES.get(switches, (False, False))
    # The first step of a shape reconstructs the output out of place.
    _run_attention(monkeypatch, inputs, do_in_place, o_in_place)
    step = _build_attention(monkeypatch, inputs, do_in_place, o_in_place)
    leaves = list(step.leaves.values())
    first = torch.autograd.grad(step.objective, leaves, retain_graph=True)
    if o_in_place:
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            torch.autograd.grad(step.objective, leaves)
    else:
        second = torch.autograd.grad(step.objective, leaves)
        assert all(bytes_equal(a, b) for a, b in zip(first, second))


class _DeterministicDSA:
    """cuDNN Frontend's DSA namespace with its bitwise-reproducible sparse-attention backward."""

    def __init__(self, namespace):
        self._namespace = namespace

    def __getattr__(self, name):
        return getattr(self._namespace, name)

    def sparse_attention_backward_wrapper(self, *args, **kwargs):
        return self._namespace.sparse_attention_backward_wrapper(
            *args, **kwargs, deterministic=True
        )


@pytest.mark.parametrize("switches", list(_SWITCHES))
@pytest.mark.parametrize("function", ["packed", "joint"])
def test_output_rope_in_place_real_kernels_are_bit_identical(monkeypatch, function, switches):
    """The same with FlashMLA and cuDNN's deterministic backward, at V4.1's H64 D512 shape."""
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("cuDNN's deterministic sparse-attention backward needs an SM10x GPU")
    if not hasattr(pytest.importorskip("flash_mla"), "flash_mla_sparse_fwd"):
        pytest.skip("FlashMLA has no sparse forward")
    pytest.importorskip("cudnn")
    fused_sparse_attention._ensure_dsa_namespace()
    namespace = fused_sparse_attention._DSA
    wrapper = namespace.sparse_attention_backward_wrapper
    if "deterministic" not in inspect.signature(wrapper).parameters:
        pytest.skip("this cuDNN Frontend has no deterministic sparse-attention backward")
    # The packed Function re-reads the namespace from fused_sparse_attention in backward.
    monkeypatch.setattr(fused_sparse_attention, "_DSA", _DeterministicDSA(namespace))
    monkeypatch.setattr(packed_sparse_attention, "_DSA", packed_sparse_attention._DSA)
    seeded()
    _forget_launch_keys(monkeypatch)
    inputs = _attention_inputs(
        function,
        heads=64,
        segment=128,
        valid=(120, 125),
        window=64,
        groups=8,
        rank=64,
        scale=512**-0.5,
    )
    reference = _run_attention(monkeypatch, inputs, False, False, real=True)
    unstable = _mismatches(_run_attention(monkeypatch, inputs, False, False, real=True), reference)
    if unstable:
        pytest.skip(f"FlashMLA/cuDNN do not reproduce {unstable} here; equality is undecidable")
    do_in_place, o_in_place = _SWITCHES[switches]
    for run in range(2):
        result = _run_attention(monkeypatch, inputs, do_in_place, o_in_place, real=True)
        assert _mismatches(result, reference) == [], f"run {run}"
        assert result.out_in_place == (o_in_place and run > 0)
        assert result.grad_in_place == do_in_place
        _assert_output_storage(result)
