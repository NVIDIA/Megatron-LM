# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""fuse_attn_residual_grad: a TransformerLayer with a fused input RMSNorm, the option off vs on."""

import pytest
import torch

import megatron.core.extensions.transformer_engine as te_ext
from megatron.core.fp8_utils import get_fp8_context
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_with_transformer_engine_submodules,
)
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import MLATransformerConfig, TransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer
from tests.unit_tests.test_utilities import Utils

HAVE_RETURN_INPUT = te_ext.HAVE_TE and te_ext.te_layernorm_linear_supports_return_input()
_IS_BLACKWELL = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10

pytestmark = pytest.mark.skipif(
    not (HAVE_RETURN_INPUT and torch.cuda.is_available()),
    reason="needs a GPU and a Transformer Engine with LayerNormLinear(return_input=...)",
)

HIDDEN = 256
_COMMON = dict(
    num_layers=1,
    hidden_size=HIDDEN,
    num_attention_heads=4,
    normalization="RMSNorm",
    add_bias_linear=False,
    hidden_dropout=0.0,
    attention_dropout=0.0,
    bf16=True,
    params_dtype=torch.bfloat16,
)
_MLA = dict(
    q_lora_rank=64,
    kv_lora_rank=64,
    qk_head_dim=64,
    v_head_dim=64,
    qk_pos_emb_head_dim=32,
    rope_type="rope",
    rotary_base=10000,
)


def _rel(actual, expected):
    return ((actual.float() - expected.float()).norm() / expected.float().norm()).item()


class _RMSNormBwdAddSpy:
    """Counts the calls of TE's fused RMSNorm backward with the added input gradient."""

    def __init__(self, monkeypatch):
        from transformer_engine.pytorch.module import layernorm_linear

        self.calls = 0
        tex = layernorm_linear.tex
        orig = tex.rmsnorm_bwd_add

        def spy(*args, **kwargs):
            self.calls += 1
            return orig(*args, **kwargs)

        monkeypatch.setattr(tex, "rmsnorm_bwd_add", spy)


class TestFuseAttnResidualGrad:
    @pytest.fixture(scope="function", autouse=True)
    def setup_and_teardown(self):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        yield
        Utils.destroy_model_parallel()

    @staticmethod
    def _build(attention="gpt", **options):
        mla = attention.startswith("mla")
        fusion = attention == "mla_fused"
        if mla:
            config = MLATransformerConfig(**_COMMON, **_MLA, mla_down_proj_fusion=fusion, **options)
        else:
            config = TransformerConfig(**_COMMON, **options)
        submodules = get_gpt_layer_with_transformer_engine_submodules(
            multi_latent_attention=mla, mla_down_proj_fusion=fusion
        )
        return TransformerLayer(config, submodules).cuda()

    @staticmethod
    def _run(layer, x, dy):
        inp = x.clone().requires_grad_()
        mask = torch.ones((1, 1, x.shape[0], x.shape[0]), dtype=bool, device="cuda")
        with get_fp8_context(layer.config):
            out, _ = layer(inp, attention_mask=mask)
        out.backward(dy)
        grads = {
            n: p.grad.float().clone() for n, p in layer.named_parameters() if p.grad is not None
        }
        return out.detach(), inp.grad, grads

    def test_finds_the_fused_norm_linear(self):
        gpt = self._build("gpt", fuse_attn_residual_grad=True)
        assert gpt._attn_residual_grad_linear_name == "linear_qkv"
        mla = self._build("mla_fused", fuse_attn_residual_grad=True)
        assert mla._attn_residual_grad_linear_name == "linear_qkv_down_proj"
        # Without the down-projection fusion the input norm is a separate module.
        mla_unfused = self._build("mla", fuse_attn_residual_grad=True)
        assert mla_unfused._attn_residual_grad_linear_name is None
        assert self._build("gpt")._attn_residual_grad_linear_name is None
        # The option does not add parameters or state.
        assert gpt.state_dict().keys() == self._build("gpt").state_dict().keys()

    @pytest.mark.parametrize("attention", ["gpt", "mla_fused"])
    @pytest.mark.parametrize(
        "precision",
        [
            "bf16",
            pytest.param(
                "mxfp8", marks=pytest.mark.skipif(not _IS_BLACKWELL, reason="MXFP8 needs Blackwell")
            ),
        ],
    )
    def test_matches_default_path(self, monkeypatch, attention, precision):
        quant = dict(fp8="e4m3", fp8_recipe="mxfp8") if precision == "mxfp8" else {}
        reference = self._build(attention, **quant)
        fused = self._build(attention, fuse_attn_residual_grad=True, **quant)
        fused.load_state_dict(reference.state_dict())
        torch.manual_seed(0)
        x = torch.randn(128, 2, HIDDEN, device="cuda", dtype=torch.bfloat16)
        dy = torch.randn_like(x)

        spy = _RMSNormBwdAddSpy(monkeypatch)
        ref_out, ref_dx, ref_grads = self._run(reference, x, dy)
        assert spy.calls == 0
        out, dx, grads = self._run(fused, x, dy)
        assert spy.calls == 1
        linear = getattr(fused.self_attention, fused._attn_residual_grad_linear_name)
        assert linear.returned_input_capture is None

        # The residual is the same tensor, so the forward output does not change.
        assert torch.equal(out, ref_out)
        # The norm backward adds the residual gradient before it rounds to BF16 (one rounding
        # instead of two), so the input gradient can differ in the last bit.
        assert _rel(dx, ref_dx) < 1e-2
        assert grads.keys() == ref_grads.keys()
        for name, ref_grad in ref_grads.items():
            assert _rel(grads[name], ref_grad) < 1e-2, name

    def test_input_gradient_is_one_rounding_from_fp32_sum(self, monkeypatch):
        """The fused input gradient is the FP32 sum of the 2 gradients, rounded one time."""
        layer = self._build("gpt", fuse_attn_residual_grad=True)
        linear = layer.self_attention.linear_qkv
        captured = {}
        from transformer_engine.pytorch.module import layernorm_linear

        tex = layernorm_linear.tex
        orig_add, orig_bwd = tex.rmsnorm_bwd_add, tex.rmsnorm_bwd

        def spy_add(dz, x, add, rsigma, gamma, *args):
            dx, dgamma = orig_add(dz, x, add, rsigma, gamma, *args)
            norm_dx, _ = orig_bwd(dz, x, rsigma, gamma, *args)
            captured.update(dx=dx.clone(), norm_dx=norm_dx.clone(), add=add.clone())
            return dx, dgamma

        monkeypatch.setattr(tex, "rmsnorm_bwd_add", spy_add)
        torch.manual_seed(0)
        x = torch.randn(128, 2, HIDDEN, device="cuda", dtype=torch.bfloat16)
        self._run(layer, x, torch.randn_like(x))
        assert linear.returned_input_capture is None
        # The unfused path rounds the norm gradient to BF16 and then adds in BF16.
        unfused = captured["norm_dx"] + captured["add"]
        diff = (captured["dx"].float() - unfused.float()).abs()
        # At most 2 BF16 ulps of the larger operand (the 2 roundings of the unfused path).
        bound = 2 * 2.0**-7 * torch.maximum(captured["norm_dx"].abs(), captured["add"].abs())
        assert bool((diff <= bound.float() + 1e-30).all())

    def test_not_used_in_eval_or_without_grad(self, monkeypatch):
        layer = self._build("gpt", fuse_attn_residual_grad=True)
        spy = _RMSNormBwdAddSpy(monkeypatch)
        x = torch.randn(16, 2, HIDDEN, device="cuda", dtype=torch.bfloat16)
        mask = torch.ones((1, 1, 16, 16), dtype=bool, device="cuda")
        with torch.no_grad():
            layer(x, attention_mask=mask)
        layer.eval()
        out, _ = layer(x.clone().requires_grad_(), attention_mask=mask)
        out.sum().backward()
        assert spy.calls == 0
        assert layer.self_attention.linear_qkv.returned_input_capture is None

    @pytest.mark.parametrize(
        "options, message",
        [
            ({"normalization": "LayerNorm"}, "normalization='LayerNorm'"),
            ({"transformer_impl": "local"}, "transformer_impl='local'"),
            ({"fp32_residual_connection": True}, "fp32_residual_connection"),
            (
                {
                    "recompute_granularity": "full",
                    "recompute_method": "uniform",
                    "recompute_num_layers": 1,
                },
                "full recompute",
            ),
            (
                {"fine_grained_activation_offloading": True, "offload_modules": ["qkv_linear"]},
                "'qkv_linear' in offload_modules",
            ),
        ],
    )
    def test_config_rejects_unsupported_settings(self, options, message):
        kwargs = dict(num_layers=1, hidden_size=HIDDEN, num_attention_heads=4)
        kwargs["normalization"] = "RMSNorm"
        kwargs.update(options)
        with pytest.raises(ValueError, match="fuse_attn_residual_grad is not supported with") as e:
            TransformerConfig(fuse_attn_residual_grad=True, **kwargs)
        assert message in str(e.value)
        TransformerConfig(**kwargs)  # the same settings are valid without the option

    def test_config_rejects_te_without_return_input(self, monkeypatch):
        monkeypatch.setattr(te_ext, "te_layernorm_linear_supports_return_input", lambda: False)
        with pytest.raises(ValueError, match="LayerNormLinear\\(return_input=...\\)"):
            TransformerConfig(
                num_layers=1,
                hidden_size=HIDDEN,
                num_attention_heads=4,
                normalization="RMSNorm",
                fuse_attn_residual_grad=True,
            )
