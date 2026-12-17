# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""moe_fuse_input_grad: a TransformerLayer with an MoE MLP, the option off vs on."""

import pytest
import torch

from megatron.core.fusions import fused_multi_read_rmsnorm as mrn
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_with_transformer_engine_submodules,
)
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer
from tests.unit_tests.test_utilities import Utils

try:
    import transformer_engine  # noqa: F401

    HAVE_TE = True
except ImportError:
    HAVE_TE = False

pytestmark = pytest.mark.skipif(
    not (HAVE_TE and mrn.HAVE_TRITON and torch.cuda.is_available()),
    reason="needs Transformer Engine, Triton and a GPU",
)


def _rel(actual, expected):
    return ((actual.float() - expected.float()).norm() / expected.float().norm()).item()


class _Spy:
    """Counts multi_read_rmsnorm calls and records num_reads."""

    def __init__(self, monkeypatch):
        self.calls = []
        orig = mrn.multi_read_rmsnorm

        def spy(*args, **kwargs):
            self.calls.append(args[3])
            return orig(*args, **kwargs)

        monkeypatch.setattr(mrn, "multi_read_rmsnorm", spy)


class TestMoEFuseInputGrad:
    @pytest.fixture(scope="function", autouse=True)
    def setup_and_teardown(self):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        yield
        Utils.destroy_model_parallel()

    @staticmethod
    def _build(**options):
        shared = options.pop("shared", 256)
        config = TransformerConfig(
            num_layers=1,
            hidden_size=256,
            num_attention_heads=4,
            normalization="RMSNorm",
            num_moe_experts=4,
            moe_router_topk=2,
            moe_ffn_hidden_size=256,
            moe_shared_expert_intermediate_size=shared,
            moe_token_dispatcher_type="alltoall",
            moe_router_load_balancing_type="none",
            add_bias_linear=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            bf16=True,
            params_dtype=torch.bfloat16,
            **options,
        )
        submodules = get_gpt_layer_with_transformer_engine_submodules(num_experts=4)
        return TransformerLayer(config, submodules).cuda()

    @staticmethod
    def _run(layer, x, dy):
        inp = x.clone().requires_grad_()
        mask = torch.ones((1, 1, x.shape[0], x.shape[0]), dtype=bool, device="cuda")
        out, _ = layer(inp, attention_mask=mask)
        out.backward(dy)
        grads = {
            n: p.grad.float().clone() for n, p in layer.named_parameters() if p.grad is not None
        }
        return out.detach(), inp.grad, grads

    @pytest.mark.parametrize("fused_residual_rmsnorm", [False, True])
    @pytest.mark.parametrize("shared", [256, None])
    def test_matches_default_path(self, monkeypatch, fused_residual_rmsnorm, shared):
        reference = self._build(fused_residual_rmsnorm=fused_residual_rmsnorm, shared=shared)
        fused = self._build(
            fused_residual_rmsnorm=fused_residual_rmsnorm, shared=shared, moe_fuse_input_grad=True
        )
        fused.load_state_dict(reference.state_dict())
        torch.manual_seed(0)
        x = torch.randn(64, 2, 256, device="cuda", dtype=torch.bfloat16)
        dy = torch.randn_like(x)
        ref_out, ref_dx, ref_grads = self._run(reference, x, dy)
        spy = _Spy(monkeypatch)
        out, dx, grads = self._run(fused, x, dy)
        assert spy.calls == [3 if shared else 2]
        # The Triton norm may round differently from TE's in the last bit.
        assert _rel(out, ref_out) < 1e-2
        assert _rel(dx, ref_dx) < 1e-2
        assert grads.keys() == ref_grads.keys()
        for name, ref_grad in ref_grads.items():
            assert _rel(grads[name], ref_grad) < 2e-2, name

    def test_not_used_in_eval_or_without_grad(self, monkeypatch):
        layer = self._build(moe_fuse_input_grad=True)
        spy = _Spy(monkeypatch)
        x = torch.randn(16, 2, 256, device="cuda", dtype=torch.bfloat16)
        mask = torch.ones((1, 1, 16, 16), dtype=bool, device="cuda")
        with torch.no_grad():
            layer(x, attention_mask=mask)
        layer.eval()
        layer(x.clone().requires_grad_(), attention_mask=mask)
        assert spy.calls == []

    @pytest.mark.parametrize(
        "options, message",
        [
            ({"normalization": "LayerNorm"}, "normalization='LayerNorm'"),
            ({"fp32_residual_connection": True}, "fp32_residual_connection"),
            (
                {"recompute_granularity": "selective", "recompute_modules": ["moe"]},
                "'moe' in recompute_modules",
            ),
            (
                {"recompute_granularity": "selective", "recompute_modules": ["layernorm"]},
                "'layernorm' in recompute_modules",
            ),
            ({"mlp_chunks_for_training": 2}, "mlp_chunks_for_training > 1"),
            (
                {
                    "overlap_moe_expert_parallel_comm": True,
                    "expert_model_parallel_size": 2,
                    "bf16": True,
                },
                "overlap_moe_expert_parallel_comm",
            ),
        ],
    )
    def test_config_rejects_unsupported_settings(self, options, message):
        kwargs = dict(
            num_layers=1,
            hidden_size=256,
            num_attention_heads=4,
            normalization="RMSNorm",
            num_moe_experts=4,
            moe_router_topk=2,
            moe_ffn_hidden_size=256,
            moe_token_dispatcher_type="alltoall",
        )
        kwargs.update(options)
        with pytest.raises(ValueError, match="moe_fuse_input_grad is not supported with") as e:
            TransformerConfig(moe_fuse_input_grad=True, **kwargs)
        assert message in str(e.value)
        TransformerConfig(**kwargs)  # the same settings are valid without the option

    def test_layer_reads(self):
        assert self._build(moe_fuse_input_grad=True)._moe_input_num_reads == 3
        assert self._build(moe_fuse_input_grad=True, shared=None)._moe_input_num_reads == 2
        assert self._build()._moe_input_num_reads == 0

    def test_moe_layer_rejects_reads_with_recompute(self):
        layer = self._build(recompute_granularity="selective", recompute_modules=["moe"])
        x = torch.randn(16, 2, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        with pytest.raises(ValueError, match="router_input and shared_expert_input"):
            layer.mlp(x, router_input=x.view_as(x))
