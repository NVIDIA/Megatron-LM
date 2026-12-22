# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""MXFP8 tanh-clamped squared-ReLU GEMM epilogues against the unfused path.

The kernels must match cuBLAS + ``clamped_squared_relu(_back)`` + TE's MXFP8 quantize bit for
bit, and an MLP with ``mxfp8_squared_relu_gemm_epilogue`` must match one without it.
"""

import pytest
import torch

from megatron.core.activations import squared_relu
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_with_transformer_engine_submodules,
)
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.mlp import MLP
from megatron.core.transformer.spec_utils import get_submodules
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils

te = pytest.importorskip("transformer_engine")

CLAMP = 16.0


def _sm100() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10


pytestmark = pytest.mark.skipif(not _sm100(), reason="needs an SM100 GPU")


def _mxfp8(t: torch.Tensor, swizzled: bool):
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer

    q = MXFP8Quantizer(fp8_dtype=tex.DType.kFloat8E4M3, rowwise=True, columnwise=True)
    q.optimize_for_gemm = swizzled
    q.internal = False
    return q, q(t)


def _assert_same_mxfp8(a, b) -> None:
    assert torch.equal(a._rowwise_data, b._rowwise_data)
    assert torch.equal(a._columnwise_data, b._columnwise_data)
    assert torch.equal(
        a._rowwise_scale_inv.view(torch.uint8), b._rowwise_scale_inv.view(torch.uint8)
    )
    assert torch.equal(
        a._columnwise_scale_inv.view(torch.uint8), b._columnwise_scale_inv.view(torch.uint8)
    )


@pytest.mark.parametrize("swizzled", [False, True])
@pytest.mark.parametrize("m,n,k", [(512, 512, 256), (768, 256, 384)])
def test_fc1_fwd_matches_cublas_activation_quantize(m, n, k, swizzled):
    from transformer_engine.pytorch.cpp_extensions import general_gemm

    from megatron.core.fusions.fused_weighted_squared_relu import weighted_squared_relu_impl
    from megatron.core.transformer import cute_dsl_squared_relu_gemm as kernels
    from megatron.core.transformer.squared_relu_gemm_epilogue import _gemm_scales

    torch.manual_seed(0)
    _, x = _mxfp8(torch.randn(m, k, device="cuda", dtype=torch.bfloat16), swizzled=False)
    _, w = _mxfp8(torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.1, swizzled=False)
    h_ref = general_gemm(w, x, out_dtype=torch.bfloat16)[0]
    q, act_ref = _mxfp8(weighted_squared_relu_impl(h_ref, None, CLAMP), swizzled)

    h = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    act = q.make_empty((m, n), dtype=torch.bfloat16, device="cuda")
    kernels.fc1_fwd(
        x._rowwise_data,
        _gemm_scales(x, True),
        w._rowwise_data,
        _gemm_scales(w, True),
        CLAMP,
        swizzled,
        h,
        act._rowwise_data,
        act._rowwise_scale_inv,
        act._columnwise_data,
        act._columnwise_scale_inv,
    )
    assert torch.equal(h, h_ref)
    _assert_same_mxfp8(act, act_ref)


@pytest.mark.parametrize("swizzled", [False, True])
@pytest.mark.parametrize("m,n,k", [(512, 512, 256), (768, 256, 384)])
def test_fc2_dgrad_matches_cublas_activation_backward_quantize(m, n, k, swizzled):
    from transformer_engine.pytorch.cpp_extensions import general_gemm

    from megatron.core.fusions.fused_weighted_squared_relu import clamped_squared_relu_back
    from megatron.core.transformer import cute_dsl_squared_relu_gemm as kernels
    from megatron.core.transformer.squared_relu_gemm_epilogue import _gemm_scales

    torch.manual_seed(0)
    # fc2 maps n -> k: its weight is [k, n], its grad_output [m, k], and its dgrad [m, n].
    _, dy = _mxfp8(torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 1e-3, swizzled=False)
    _, w = _mxfp8(torch.randn(k, n, device="cuda", dtype=torch.bfloat16) * 0.1, swizzled=False)
    h = torch.randn(m, n, device="cuda", dtype=torch.bfloat16) * 8
    g = general_gemm(w, dy, out_dtype=torch.bfloat16, layout="NN", grad=True)[0]
    q, dh_ref = _mxfp8(clamped_squared_relu_back(g, h, CLAMP), swizzled)

    dh = q.make_empty((m, n), dtype=torch.bfloat16, device="cuda")
    kernels.fc2_dgrad(
        dy._rowwise_data,
        _gemm_scales(dy, True),
        w._columnwise_data,
        _gemm_scales(w, False),
        h,
        CLAMP,
        swizzled,
        dh._rowwise_data,
        dh._rowwise_scale_inv,
        dh._columnwise_data,
        dh._columnwise_scale_inv,
    )
    _assert_same_mxfp8(dh, dh_ref)


class TestMLP:
    """An MLP with the flag matches one without it, bit for bit, and takes the kernels."""

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @staticmethod
    def _build(flag: bool) -> MLP:
        model_parallel_cuda_manual_seed(123)
        config = TransformerConfig(
            num_layers=1,
            hidden_size=256,
            ffn_hidden_size=512,
            num_attention_heads=4,
            bf16=True,
            params_dtype=torch.bfloat16,
            fp8="e4m3",
            fp8_recipe="mxfp8",
            activation_func=squared_relu,
            gated_linear_unit=False,
            add_bias_linear=False,
            bias_activation_fusion=False,
            activation_func_tanh_clamp_scale=CLAMP,
            use_fused_weighted_squared_relu=True,
            mxfp8_squared_relu_gemm_epilogue=flag,
        )
        submodules = get_submodules(get_gpt_layer_with_transformer_engine_submodules().mlp)
        return MLP(config, submodules).cuda()

    @staticmethod
    def _step(mlp: MLP, x: torch.Tensor, dy: torch.Tensor):
        from transformer_engine.common.recipe import MXFP8BlockScaling

        x = x.detach().clone().requires_grad_()
        mlp.zero_grad(set_to_none=True)
        with te.pytorch.fp8_autocast(enabled=True, fp8_recipe=MXFP8BlockScaling()):
            out, _ = mlp(x)
        out.backward(dy)
        grads = [p.grad.clone() for p in mlp.parameters()]
        return out.detach().clone(), x.grad.clone(), grads

    def test_matches_unfused(self, monkeypatch):
        from megatron.core.transformer import cute_dsl_squared_relu_gemm as kernels

        calls = {"fc1_fwd": 0, "fc2_dgrad": 0}
        for name in calls:
            fn = getattr(kernels, name)

            def counted(*args, _fn=fn, _name=name):
                calls[_name] += 1
                return _fn(*args)

            monkeypatch.setattr(kernels, name, counted)

        fused, unfused = self._build(True), self._build(False)
        unfused.load_state_dict(fused.state_dict())
        torch.manual_seed(0)
        x = torch.randn(512, 1, 256, device="cuda", dtype=torch.bfloat16)
        dy = torch.randn(512, 1, 256, device="cuda", dtype=torch.bfloat16) * 1e-2
        # The first call creates fc2's quantizers; the fused path starts with the second.
        for _ in range(2):
            out_f, dx_f, dw_f = self._step(fused, x, dy)
            out_u, dx_u, dw_u = self._step(unfused, x, dy)
            assert torch.equal(out_f, out_u)
            assert torch.equal(dx_f, dx_u)
            for a, b in zip(dw_f, dw_u):
                assert torch.equal(a, b)
        assert calls == {"fc1_fwd": 1, "fc2_dgrad": 1}
