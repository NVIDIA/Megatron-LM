# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""``fc2_latent_proj(x) + shared_expert_output`` with the add in the GEMM epilogue against the
unfused path, bf16 and MXFP8.

The forward may differ by the one bf16 rounding the fused path drops; the gradients of the
input, the weight and the addend are bit-identical.
"""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.transformer.moe import latent_proj_add_epilogue as lpa
from megatron.core.transformer.moe.moe_layer import MoELayer

te = pytest.importorskip("transformer_engine")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

SEQ, LATENT, HIDDEN = 512, 256, 1024


class _Proj(te.pytorch.Linear):
    """TE ``Linear`` returning ``(out, None)`` as Megatron's ``TELinear`` does."""

    def forward(self, x):
        return super().forward(x), None


def _recipe(mxfp8: bool):
    if not mxfp8:
        return None
    from transformer_engine.common.recipe import MXFP8BlockScaling
    from transformer_engine.pytorch.fp8 import FP8GlobalStateManager

    available, reason = FP8GlobalStateManager.is_mxfp8_available()
    if not available:
        pytest.skip(reason)
    return MXFP8BlockScaling()


def _run(proj, x, s, grad, fused, recipe):
    x = x.detach().clone().requires_grad_()
    s = s.detach().clone().requires_grad_()
    s_in = s * 1  # the shared expert's output: a non-leaf the fused path overwrites
    with te.pytorch.fp8_autocast(enabled=recipe is not None, fp8_recipe=recipe):
        out = lpa.linear_add(proj, x, s_in) if fused else proj(x)[0] + s_in
    if fused:
        assert out.data_ptr() == s_in.data_ptr(), "the fused path was not taken"
    proj.weight.grad = None
    out.backward(grad)
    return out.detach().clone(), x.grad, s.grad, proj.weight.grad.clone()


@pytest.mark.parametrize("mxfp8", [False, True])
def test_matches_unfused(mxfp8):
    recipe = _recipe(mxfp8)
    torch.manual_seed(0)
    proj = _Proj(LATENT, HIDDEN, bias=False, params_dtype=torch.bfloat16, device="cuda")
    x = torch.randn(SEQ, 1, LATENT, device="cuda", dtype=torch.bfloat16)
    s = torch.randn(SEQ, 1, HIDDEN, device="cuda", dtype=torch.bfloat16)
    grad = torch.randn(SEQ, 1, HIDDEN, device="cuda", dtype=torch.bfloat16)

    out_f, dx_f, ds_f, dw_f = _run(proj, x, s, grad, True, recipe)
    out_u, dx_u, ds_u, dw_u = _run(proj, x, s, grad, False, recipe)

    # One bf16 rounding of the GEMM output dropped: at most one ulp of the GEMM's magnitude
    # plus one of the sum's.
    ulp = 2.0**-7
    gemm = (out_u.float() - s.float()).abs()
    bound = ulp * (gemm + out_u.float().abs()) + 1e-6
    assert ((out_f.float() - out_u.float()).abs() <= bound).all()
    assert torch.equal(dx_f, dx_u)
    assert torch.equal(ds_f, ds_u)
    assert torch.equal(dw_f, dw_u)


def test_falls_back_for_a_non_contiguous_addend():
    torch.manual_seed(0)
    proj = _Proj(LATENT, HIDDEN, bias=False, params_dtype=torch.bfloat16, device="cuda")
    x = torch.randn(SEQ, 1, LATENT, device="cuda", dtype=torch.bfloat16)
    s = torch.randn(SEQ, 1, 2 * HIDDEN, device="cuda", dtype=torch.bfloat16)[..., ::2]
    out = lpa.linear_add(proj, x, s)
    assert out.data_ptr() != s.data_ptr()
    assert torch.equal(out, proj(x)[0] + s)


@pytest.mark.parametrize("flag", [False, True])
def test_postprocess_routes_through_the_epilogue(monkeypatch, flag):
    calls = []
    monkeypatch.setattr(lpa, "linear_add", lambda proj, x, s: calls.append(1) or proj(x)[0] + s)
    proj = _Proj(LATENT, HIDDEN, bias=False, params_dtype=torch.bfloat16, device="cuda")
    layer = SimpleNamespace(
        config=SimpleNamespace(
            moe_latent_size=LATENT,
            moe_use_norm_before_up_proj=False,
            moe_fuse_shared_expert_add_into_latent_proj=flag,
        ),
        token_dispatcher=SimpleNamespace(
            combine_postprocess=lambda t: t, finalize_layer_output=lambda t: t
        ),
        fc2_latent_proj=proj,
    )
    x = torch.randn(SEQ, 1, LATENT, device="cuda", dtype=torch.bfloat16)
    s = torch.randn(SEQ, 1, HIDDEN, device="cuda", dtype=torch.bfloat16)
    out = MoELayer.postprocess(layer, x, s)
    assert torch.equal(out, proj(x)[0] + s)
    assert len(calls) == int(flag)
