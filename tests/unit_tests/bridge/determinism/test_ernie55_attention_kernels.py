# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact replay of ERNIE 5.5 residual streams, head mixing and chunked vocabulary loss."""

import os
import shutil
from types import SimpleNamespace

import pytest
import torch

from megatron.bridge.models.ernie.modeling_ernie55 import fused_dispatch, fused_mhc, fused_ops
from megatron.bridge.models.ernie.modeling_ernie55.ops import vha_postmix
from megatron.core.models.common.embeddings import RotaryEmbedding
from tests.unit_tests.bridge.ernie.ernie55_vha_utils import make_inputs
from tests.unit_tests.determinism.kernels.harness import (
    CONTENTION_TOKENS,
    assert_replays_bit_exact,
    seeded,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["decoder", "mtp"])
def test_fused_mhc_replay(dtype):
    """Run the three fused stages together, including the reductions into bias and alphas."""
    seeded()
    rows, n, channels = CONTENTION_TOKENS - 3, 4, 512
    width = n * channels
    streams = torch.randn(rows, n, channels, device="cuda", dtype=dtype)
    branch = torch.randn(rows, channels, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(n * n + 2 * n, width, device="cuda") * width**-0.5
    alphas = [torch.tensor([v], device="cuda") for v in (0.6, 0.7, 0.8)]
    bias = torch.randn(weight.size(0), device="cuda")
    inputs = (streams, branch, weight, *alphas, bias)

    def unit(x, y, w, alpha_pre, alpha_post, alpha_res, b):
        pre, post, residual = fused_mhc.fused_mhc_mappings(
            x.flatten(1),
            w,
            alpha_pre,
            alpha_post,
            alpha_res,
            b,
            n,
            norm_eps=1e-6,
            compute_h_eps=1e-6,
            sinkhorn_iterations=20,
            sinkhorn_eps=1e-6,
        )
        aggregated = fused_mhc.fused_mhc_aggregate(x, pre)
        updated = fused_mhc.fused_mhc_post_bda(residual, x, post, y)
        return aggregated, updated, pre.detach(), post.detach(), residual.detach()

    outputs, grads = assert_replays_bit_exact(
        unit,
        tuple(x.requires_grad_() for x in inputs),
        grad_outputs={
            "out[0]": torch.randn(rows, channels, device="cuda"),
            "out[1]": torch.randn_like(streams),
        },
        contention=True,
        what=f"ERNIE fused mHC {dtype}",
    )
    assert outputs["out[0]"].dtype == torch.float32
    assert outputs["out[1]"].dtype == dtype
    for i, value in enumerate(inputs):
        grad = grads[f"in[{i}]"]
        assert grad.shape == value.shape and grad.isfinite().all()
        assert grad.count_nonzero() > 0


@pytest.mark.parametrize("case", ["h", "d"])
def test_batched_vha_replay(case):
    """Exercise token-major H rows and head-major D rows with real ERNIE head widths."""
    seeded()
    x, u, v, grad = make_inputs(case, device=torch.device("cuda"), rows=1025, seed=1234)
    assert x.is_contiguous() == (case == "h")
    outputs, grads = assert_replays_bit_exact(
        lambda x, u, v: vha_postmix(x, u=u, v=v, bf16_mix=True, batched_mix=True),
        (x, u, v),
        grad_outputs={"out": grad},
        contention=True,
        what=f"ERNIE {case} batched VHA",
    )
    assert outputs["out"].shape == x.shape
    for i, value in enumerate((x, u, v)):
        assert grads[f"in[{i}]"].shape == value.shape
        assert grads[f"in[{i}]"].isfinite().all()


@pytest.fixture(params=["triton", "cuda"])
def multimax_forward(request, tmp_path, monkeypatch):
    """Use the real CUDA loader, keeping any temporary build out of the source tree."""
    if request.param == "triton":
        from megatron.bridge.models.ernie.modeling_ernie55 import chunked_multimax_kernels

        yield chunked_multimax_kernels.forward
        return

    from megatron.bridge.models.ernie.modeling_ernie55 import cuda_head

    if "ERNIE55_CUDA_HEAD_LIBRARY" not in os.environ:
        if shutil.which("nvcc") is None:
            pytest.skip("CUDA multimax needs nvcc or an ERNIE55_CUDA_HEAD_LIBRARY build")
        major, minor = torch.cuda.get_device_capability()
        library = tmp_path / "multimax.so"
        cuda_head.build_library(f"sm_{major}{minor}", library)
        monkeypatch.setenv("ERNIE55_CUDA_HEAD_LIBRARY", str(library))
    cuda_head._get_library.cache_clear()
    try:
        yield cuda_head.forward
    finally:
        cuda_head._get_library.cache_clear()


def test_chunked_multimax_replay(multimax_forward):
    """Compare both forward statistics and the explicit Triton VJP used by each backend."""
    from megatron.bridge.models.ernie.modeling_ernie55 import chunked_multimax_kernels

    seeded()
    rows, vocab = 65, 201216  # The final 2048-wide tile is partial.
    raw = (torch.randn(rows, vocab, device="cuda") * 8).bfloat16()
    raw[0].zero_()  # Exact tie across all tiles.
    raw[1, -1] = 96  # Trigger the CUDA max-relative reduction for an outlier row.
    rt = torch.tensor([-6, 7, -2, 3, 0.5, -0.25, 0.01, 0.002], device="cuda")
    labels = torch.randint(vocab, (rows,), device="cuda")
    labels[1] = vocab - 1
    upstream = torch.randn(rows, device="cuda")

    def step(logits, params, targets, grad):
        # The main head omits predictions. The MTP head requests the smallest tied ID.
        main = torch.empty(3, rows, device="cuda", dtype=torch.float32)
        multimax_forward(logits, params, targets, *main.unbind(), None)
        maxima, denom, losses = torch.empty_like(main).unbind()
        predictions = torch.empty_like(targets)
        multimax_forward(logits, params, targets, maxima, denom, losses, predictions)
        draw, dparams = chunked_multimax_kernels.backward(
            logits, params, targets, maxima, denom, grad
        )
        return dict(
            main=main,
            maxima=maxima,
            denom=denom,
            loss=losses,
            ids=predictions,
            dx=draw,
            drt=dparams,
        )

    outputs, _ = assert_replays_bit_exact(
        step,
        (raw, rt, labels, upstream),
        backward=False,
        contention=True,
        what=f"ERNIE multimax {multimax_forward.__module__}",
    )
    assert outputs["out.ids"][:2].tolist() == [0, vocab - 1]
    assert torch.equal(outputs["out.main"][0], outputs["out.maxima"])
    assert outputs["out.denom"][0] == vocab and outputs["out.maxima"][1] > 60
    assert outputs["out.drt"].count_nonzero() == 8
    assert all(t.isfinite().all() for t in outputs.values())


@pytest.mark.parametrize("strict_mtp", [False, True], ids=["main", "strict_mtp"])
def test_chunked_projection_replay(strict_mtp):
    """Recompute or retain logits across a partial final chunk and inspect the FP32 wgrad."""
    pytest.importorskip("fused_weight_gradient_mlp_cuda")
    from megatron.bridge.models.ernie.modeling_ernie55.chunked_head import chunked_training_loss

    seeded()
    tokens, width, vocab = 1056, 128, 8192
    hidden = torch.randn(tokens, 1, width, device="cuda", dtype=torch.bfloat16)
    weight = (torch.randn(vocab, width, device="cuda") * width**-0.5).bfloat16()
    ranges = torch.tensor([-1.0, 1.0, -0.5, 0.5], device="cuda")
    scales = torch.tensor([0.3, -0.2, 0.05, -0.04], device="cuda")
    labels = torch.randint(vocab, (1, tokens), device="cuda")
    upstream = torch.randn(1, tokens, device="cuda")
    config = SimpleNamespace(
        ernie_chunked_head_backend="triton",
        ernie_chunked_head_rows=512,
        ernie_head_save_projection=strict_mtp,
        ernie_mtp_strict_head_backward=strict_mtp,
    )

    def step(x, w, r, t):
        # The Apex wgrad GEMM writes this buffer in place. Recreate it per replay.
        w.main_grad = torch.zeros_like(w, dtype=torch.float32)
        layer = SimpleNamespace(
            config=config,
            training=True,
            sequence_parallel=False,
            output_dtype=torch.bfloat16,
            multimax_ranges=r,
            multimax_ts=t,
        )
        losses, _ = chunked_training_loss(
            layer, x, labels, w, head_kind="mtp" if strict_mtp else "main"
        )
        dx, dr, dt = torch.autograd.grad(losses, (x, r, t), upstream)
        return dict(loss=losses, dx=dx, dr=dr, dt=dt, dw=w.main_grad)

    outputs, _ = assert_replays_bit_exact(
        step,
        tuple(x.requires_grad_() for x in (hidden, weight, ranges, scales)),
        backward=False,
        contention=True,
        what=f"ERNIE chunked projection strict_mtp={strict_mtp}",
    )
    assert outputs["out.loss"].shape == labels.shape
    assert outputs["out.dw"].dtype == torch.float32
    assert all(t.isfinite().all() and t.count_nonzero() > 0 for t in outputs.values())


def test_strict_mtp_logits_gradient_replay():
    """Replay the compiled max-shift, normalization and labelled subtraction before BF16 rounding."""
    from megatron.bridge.models.ernie.modeling_ernie55.strict_mtp_head import (
        _corrected_logits_gradient,
    )

    seeded()
    rows, vocab = 512, 4096
    corrected = torch.randn(rows, vocab, dtype=torch.bfloat16, device="cuda")
    labels = torch.arange(rows, device="cuda") % vocab
    labels[0] = -100
    upstream = torch.ones(rows, device="cuda")
    outputs, _ = assert_replays_bit_exact(
        _corrected_logits_gradient,
        (corrected, labels, upstream),
        backward=False,
        contention=True,
        what="ERNIE strict MTP logits gradient",
    )
    grad = outputs["out"]
    assert grad.dtype == torch.bfloat16 and grad.shape == corrected.shape
    # A short final tile must leave the next full projection unchanged.
    _corrected_logits_gradient(corrected[:32], labels[:32], upstream[:32])
    replay = _corrected_logits_gradient(corrected, labels, upstream)
    torch.testing.assert_close(replay, grad, rtol=0, atol=0)
    assert grad[0].min() >= 0
    assert (grad[1:].gather(1, labels[1:, None]) < 0).all()


@pytest.mark.parametrize("inverse", [False, True])
def test_zigzag_local_rope_replay(inverse):
    """Replay the two non-adjacent chunks owned by rank zero of a CP4 document."""
    seeded()
    rows = CONTENTION_TOKENS
    half = rows // 2
    total = rows * 4
    cu = torch.tensor([0, total], device="cuda", dtype=torch.int32)
    positions = torch.cat(
        (torch.arange(half, device="cuda"), torch.arange(total - half, total, device="cuda"))
    )
    freqs = RotaryEmbedding(64, rotary_percent=1.0, rotary_base=160000)(total, packed_seq=True)
    x = torch.randn(rows, 64, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    output, grads = assert_replays_bit_exact(
        lambda x: fused_dispatch.fused_thd_cp_local_rope(
            x, freqs, 448, 64, cu, None, inverse=inverse, position_ids=positions
        ),
        (x,),
        grad_outputs={"out": torch.randn_like(x)},
        contention=True,
        what=f"zigzag local RoPE inverse={inverse}",
    )
    expected = fused_ops.fused_thd_cp_local_rope(
        x, freqs, 448, 64, cu, None, inverse=inverse, position_ids=positions
    )
    torch.testing.assert_close(output["out"], expected, rtol=0, atol=0)
    assert len(grads) == 1
