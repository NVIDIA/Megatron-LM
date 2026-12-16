# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Tests for the gradient fan-in (moe_fuse_input_grad, fused_residual_rmsnorm)."""

import types
import warnings
from unittest import mock

import pytest
import torch

from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_with_transformer_engine_submodules,
)
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.enums import CudaGraphModule
from megatron.core.transformer.grad_fanin import GradFanIn, attach_grad_fanin, grad_fanin_tap
from megatron.core.transformer.moe import moe_utils
from megatron.core.transformer.moe.moe_layer import moe_fuse_input_grad_inactive_reasons
from megatron.core.transformer.moe.moe_utils import router_gating_linear
from megatron.core.transformer.transformer_config import MLATransformerConfig, TransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer
from tests.unit_tests.test_utilities import Utils

try:
    import transformer_engine.pytorch as te

    HAVE_TE = True
    TE_HAS_GRAD_FANIN = getattr(te.Linear, "supports_grad_fanin", False) and getattr(
        te.LayerNormLinear, "supports_grad_fanin", False
    )
except ImportError:
    HAVE_TE = False
    TE_HAS_GRAD_FANIN = False

requires_te = pytest.mark.skipif(not HAVE_TE, reason="Transformer Engine is required.")
requires_te_fanin = pytest.mark.skipif(
    not TE_HAS_GRAD_FANIN,
    reason="Transformer Engine Linear/LayerNormLinear without gradient fan-in support.",
)


def _rel_err(actual, expected):
    return ((actual.float() - expected.float()).norm() / expected.float().norm()).item()


class _FinishSpy:
    """Records (accumulated, returned_sum) for every GradFanIn.finish call."""

    def __init__(self):
        self.calls = []
        self._orig = GradFanIn.finish

    def __enter__(self):
        spy = self

        def finish(fanin, grad, accumulated, owned=False):
            out = spy._orig(fanin, grad, accumulated, owned=owned)
            spy.calls.append((accumulated, out is not None))
            return out

        self._patch = mock.patch.object(GradFanIn, "finish", finish)
        self._patch.__enter__()
        return self

    def __exit__(self, *exc):
        return self._patch.__exit__(*exc)


class TestGradFanIn:
    """Unit tests for the GradFanIn bookkeeping."""

    def test_any_order_sums_and_last_consumer_returns(self):
        x = torch.zeros(8, 4, device="cuda")
        grads = [torch.randn(8, 4, device="cuda") for _ in range(3)]
        fanin = GradFanIn(x)
        for _ in grads:
            fanin.add_consumer()
        assert fanin.finish(grads[2].clone(), accumulated=False) is None
        assert fanin.finish(grads[0].clone(), accumulated=False) is None
        out = fanin.finish(grads[1].clone(), accumulated=False)
        torch.testing.assert_close(out, (grads[2] + grads[0]) + grads[1], rtol=0, atol=0)
        assert not fanin.matches(x)  # backward started: no new consumers

    def test_unowned_contribution_is_never_written(self):
        """A contribution without ``owned`` or ``accumulated`` is only read."""
        x = torch.zeros(8, 4)
        first, second, third = (torch.randn(8, 4) for _ in range(3))
        snapshots = [t.clone() for t in (first, second, third)]
        fanin = GradFanIn(x)
        for _ in range(3):
            fanin.add_consumer()
        assert fanin.finish(first, accumulated=False) is None
        assert fanin.accum_target() is None
        assert fanin.partial_sum() is first
        assert fanin.finish(second, accumulated=False) is None
        out = fanin.finish(third, accumulated=False)
        for t, snapshot in zip((first, second, third), snapshots):
            torch.testing.assert_close(t, snapshot, rtol=0, atol=0)
        assert all(out is not t for t in (first, second, third))
        torch.testing.assert_close(out, (first + second) + third, rtol=0, atol=0)

    def test_owned_contribution_is_written_in_place(self):
        """An owned first contribution becomes the writable running sum."""
        x = torch.zeros(8, 4)
        owned, other = torch.randn(8, 4), torch.randn(8, 4)
        expected, other_snapshot = owned + other, other.clone()
        fanin = GradFanIn(x)
        fanin.add_consumer()
        fanin.add_consumer()
        fanin.finish(owned, accumulated=False, owned=True)
        assert fanin.accum_target() is owned
        out = fanin.finish(other, accumulated=False)
        assert out is owned
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        torch.testing.assert_close(other, other_snapshot, rtol=0, atol=0)

    def test_owned_contribution_absorbs_read_only_sum(self):
        """A read-only sum is added into a later owned contribution, with no new buffer."""
        x = torch.zeros(8, 4)
        shared, owned = torch.randn(8, 4), torch.randn(8, 4)
        expected, shared_snapshot = owned + shared, shared.clone()
        fanin = GradFanIn(x)
        for _ in range(3):
            fanin.add_consumer()
        fanin.finish(shared, accumulated=False)
        fanin.finish(owned, accumulated=False, owned=True)
        assert fanin.accum_target() is owned
        torch.testing.assert_close(owned, expected, rtol=0, atol=0)
        torch.testing.assert_close(shared, shared_snapshot, rtol=0, atol=0)
        out = fanin.finish(None, accumulated=False)
        assert out is owned

    def test_accumulated_contribution_is_writable(self):
        x = torch.zeros(8, 4)
        shared = torch.randn(8, 4)
        fanin = GradFanIn(x)
        for _ in range(3):
            fanin.add_consumer()
        fanin.finish(shared, accumulated=False)
        summed = fanin.partial_sum() + torch.randn(8, 4)  # e.g. rmsnorm_bwd_add output
        fanin.finish(summed, accumulated=True)
        assert fanin.accum_target() is summed

    def test_finish_accepts_positional_and_keyword_accumulated(self):
        """Callers that do not pass ``owned`` (e.g. Transformer Engine) keep working."""
        x = torch.zeros(4)
        fanin = GradFanIn(x)
        fanin.add_consumer()
        fanin.add_consumer()
        a, b = torch.ones(4), torch.ones(4)
        assert fanin.finish(a, False) is None
        assert fanin.accum_target() is None
        out = fanin.finish(b, accumulated=False)
        torch.testing.assert_close(out, torch.full((4,), 2.0), rtol=0, atol=0)
        torch.testing.assert_close(a, torch.ones(4), rtol=0, atol=0)

    def test_matches_requires_same_tensor(self):
        x = torch.zeros(4, device="cuda")
        fanin = GradFanIn(x)
        assert fanin.matches(x)
        assert not fanin.matches(x.view_as(x))
        assert not fanin.matches(x.clone())

    def test_attach_skips_modules_without_support(self):
        module = torch.nn.Linear(4, 4).cuda()
        x = torch.randn(2, 4, device="cuda", requires_grad=True)
        fanin = GradFanIn(x)
        with attach_grad_fanin(module, fanin) as attach:
            module(x)
        assert not attach.joined and fanin.num_consumers == 0

    def test_attach_undoes_unconsumed_registration(self):
        """A supporting module whose forward did not take the fan-in is unregistered."""

        class _Module(torch.nn.Linear):
            supports_grad_fanin = True

        module = _Module(4, 4).cuda()
        x = torch.randn(2, 4, device="cuda", requires_grad=True)
        fanin = GradFanIn(x)
        with attach_grad_fanin(module, fanin) as attach:
            module(x)
        assert not attach.joined and fanin.num_consumers == 0
        assert "_grad_fanin" not in module.__dict__

    def test_attach_skips_other_inputs_and_no_grad(self):
        class _Module(torch.nn.Linear):
            supports_grad_fanin = True

        module = _Module(4, 4).cuda()
        x = torch.randn(2, 4, device="cuda", requires_grad=True)
        fanin = GradFanIn(x)
        with attach_grad_fanin(module, fanin) as attach:
            module(x * 1.0)
        assert not attach.joined
        with attach_grad_fanin(module, fanin) as attach, torch.no_grad():
            module(x)
        assert not attach.joined and fanin.num_consumers == 0


class _AccumulatingLinear(torch.autograd.Function):
    """``x @ w.t()`` whose input gradient joins a fan-in like a GEMM with ``accumulate=True``."""

    @staticmethod
    def forward(ctx, x, w, fanin, log):
        fanin.add_consumer()
        ctx.save_for_backward(w)
        ctx.fanin, ctx.log = fanin, log
        return x @ w.t()

    @staticmethod
    def backward(ctx, grad_out):
        (w,) = ctx.saved_tensors
        fanin = ctx.fanin  # Kept for a backward pass over a retained graph.
        dx = grad_out @ w
        acc = fanin.accum_target()
        ctx.log.append(acc is not None)
        if acc is not None:
            acc.add_(dx)  # In place, like a GEMM epilogue with accumulate=True.
            return fanin.finish(acc, accumulated=True), None, None, None
        return fanin.finish(dx, accumulated=False, owned=True), None, None, None


class TestSharedGradientRegression:
    """Autograd can give the same gradient tensor to a tap and to another branch (CPU test)."""

    @pytest.mark.parametrize("extra_consumer", [False, True])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_fanin_does_not_modify_gradient_of_other_branch(self, dtype, extra_consumer):
        rows, hidden = 4, 8
        x = torch.randn(rows, hidden, dtype=dtype, requires_grad=True)
        z = torch.randn(rows, hidden, dtype=dtype, requires_grad=True)
        weight = torch.full((1, hidden), 2.0, dtype=dtype)
        seen_by_z = []
        z.register_hook(seen_by_z.append)
        accumulated_log = []
        fanin = GradFanIn(x)
        outputs = []
        if extra_consumer:
            # Created first, so it reports last and gets a writable sum: dx = 3 * 4 = 12.
            outputs.append(_AccumulatingLinear.apply(x, weight * 2, fanin, accumulated_log))
        # Router gating GEMM on its torch.mm path (runs on CPU): dx = 3 * 2 = 6.
        with mock.patch.object(moe_utils, "te_general_gemm", None):
            outputs.append(router_gating_linear(x, weight, None, dtype, grad_fanin=fanin))
            # Created last, so the tap reports first. AddBackward gives the same gradient
            # tensor (all 3) to the tap and to z.
            outputs.append(grad_fanin_tap(x, fanin) + z)
            torch.autograd.backward(outputs, [torch.full_like(t, 3.0) for t in outputs])

        torch.testing.assert_close(seen_by_z[0], torch.full_like(z, 3.0), rtol=0, atol=0)
        torch.testing.assert_close(z.grad, torch.full_like(z, 3.0), rtol=0, atol=0)
        expected_dx = 3.0 + 6.0 + (12.0 if extra_consumer else 0.0)
        torch.testing.assert_close(x.grad, torch.full_like(x, expected_dx), rtol=0, atol=0)
        # The router output (owned) made the sum writable for the last consumer.
        assert accumulated_log == ([True] if extra_consumer else [])


class TestRetainedGraph:
    """``backward(retain_graph=True)`` then ``backward()`` (CPU test).

    Each backward pass over the retained graph is a new round of the same fan-in, and the
    gradients match plain autograd after each round.
    """

    @staticmethod
    def _forward(x, z, weights, fanin, log):
        outputs = []
        if fanin is not None:
            outputs.append(_AccumulatingLinear.apply(x, weights[0], fanin, log))
        else:
            outputs.append(x @ weights[0].t())
        outputs.append(router_gating_linear(x, weights[1], None, x.dtype, grad_fanin=fanin))
        branch = grad_fanin_tap(x, fanin) if fanin is not None else x
        outputs.append(branch * 3.0 + z)
        return outputs

    def test_double_backward_matches_autograd(self):
        torch.manual_seed(0)
        rows, hidden, out = 8, 16, 4
        x0 = torch.randn(rows, hidden, dtype=torch.float64)
        z0 = torch.randn(rows, hidden, dtype=torch.float64)
        weights = [torch.randn(out, hidden, dtype=torch.float64) for _ in range(2)]
        grads = [
            torch.randn(rows, out, dtype=torch.float64),
            torch.randn(rows, out, dtype=torch.float64),
            torch.randn(rows, hidden, dtype=torch.float64),
        ]

        def run(fused):
            x = x0.clone().requires_grad_()
            z = z0.clone().requires_grad_()
            fanin = GradFanIn(x) if fused else None
            log = []
            with mock.patch.object(moe_utils, "te_general_gemm", None):
                outputs = self._forward(x, z, weights, fanin, log)
                torch.autograd.backward(outputs, grads, retain_graph=True)
                rounds = [(x.grad.clone(), z.grad.clone())]
                torch.autograd.backward(outputs, grads)
                rounds.append((x.grad.clone(), z.grad.clone()))
            return rounds, fanin, log

        ref, _, _ = run(fused=False)
        got, fanin, log = run(fused=True)
        for (dx, dz), (ref_dx, ref_dz) in zip(got, ref):
            torch.testing.assert_close(dx, ref_dx)
            torch.testing.assert_close(dz, ref_dz, rtol=0, atol=0)
        # Both rounds completed, and in each the accumulating consumer found a writable sum.
        assert fanin.num_finished == 0 and fanin.num_consumers == 3
        assert log == [True, True]

    def test_no_consumer_joins_after_backward(self):
        x = torch.randn(2, 4, requires_grad=True)
        fanin = GradFanIn(x)
        y = grad_fanin_tap(x, fanin)
        y.sum().backward()
        assert not fanin.matches(x)
        with pytest.raises(AssertionError):
            fanin.add_consumer()


class TestPartialBackward:
    """A backward pass that reaches only some consumers must not leave a stale round (CPU test)."""

    @pytest.mark.skipif(
        not hasattr(torch._C, "_current_graph_task_id"), reason="needs autograd graph task ids"
    )
    def test_round_spanning_two_backward_passes_raises(self):
        torch.manual_seed(0)
        x = torch.randn(4, 8, dtype=torch.float64, requires_grad=True)
        w = torch.randn(3, 8, dtype=torch.float64, requires_grad=True)
        fanin = GradFanIn(x)
        gemm_out = _AccumulatingLinear.apply(x, w, fanin, [])
        tap_out = grad_fanin_tap(x, fanin) * 2.0
        # Reaches the GEMM consumer but not the tap: the round stays open.
        torch.autograd.grad(
            gemm_out, [w], torch.ones_like(gemm_out), retain_graph=True, allow_unused=True
        )
        with pytest.raises(RuntimeError, match="spans two backward passes"):
            tap_out.backward(torch.ones_like(tap_out))


def _moe_cfg(**overrides):
    cfg = dict(
        cuda_graph_impl="none",
        cuda_graph_modules=[],
        moe_input_jitter_eps=None,
        moe_virtual_expert_load_balance=False,
        moe_shared_expert_overlap=False,
    )
    cfg.update(overrides)
    return types.SimpleNamespace(**cfg)


def _shared_experts(supports_grad_fanin=True):
    return types.SimpleNamespace(
        linear_fc1=types.SimpleNamespace(supports_grad_fanin=supports_grad_fanin)
    )


class TestMoEFuseInputGradInactiveReasons:
    """When moe_fuse_input_grad saves no add, MoELayer warns with these reasons (CPU test)."""

    def test_no_reason_when_router_and_fc1_join(self):
        assert moe_fuse_input_grad_inactive_reasons(_moe_cfg(), _shared_experts(), False, 1) == []

    @pytest.mark.parametrize(
        "cfg, shared_experts, recompute, tp_size, expected",
        [
            ({}, None, False, 1, "no shared experts"),
            ({"moe_shared_expert_overlap": True}, "fc1", False, 1, "moe_shared_expert_overlap"),
            ({}, "fc1", True, 1, "shared-expert recompute"),
            ({}, "fc1-no-te", False, 1, "no gradient fan-in support"),
            ({}, "fc1", False, 2, "TP > 1"),
            ({"moe_input_jitter_eps": 0.01}, "fc1", False, 1, "moe_input_jitter_eps"),
            (
                {"moe_virtual_expert_load_balance": True},
                "fc1",
                False,
                1,
                "moe_virtual_expert_load_balance",
            ),
            (
                {
                    "cuda_graph_impl": "transformer_engine",
                    "cuda_graph_modules": [CudaGraphModule.moe_router],
                },
                "fc1",
                False,
                1,
                "CUDA graph of moe_router",
            ),
        ],
    )
    def test_reasons(self, cfg, shared_experts, recompute, tp_size, expected):
        experts = {
            None: None,
            "fc1": _shared_experts(),
            "fc1-no-te": _shared_experts(supports_grad_fanin=False),
        }[shared_experts]
        reasons = moe_fuse_input_grad_inactive_reasons(
            _moe_cfg(**cfg), experts, recompute, tp_size
        )
        assert any(expected in reason for reason in reasons), reasons


@requires_te
class TestRouterGatingFanIn:
    """The router gating GEMM reports its input gradient to the fan-in as an owned buffer."""

    S, H, E = 256, 512, 64

    def _run(self, x, weight, dy_branch, dy_logits, router_dtype, fused):
        x = x.detach().requires_grad_()
        fanin = GradFanIn(x) if fused else None
        logits = router_gating_linear(x, weight, None, router_dtype, grad_fanin=fanin)
        branch = grad_fanin_tap(x, fanin) if fused else x
        torch.autograd.backward([branch * 2.0, logits], [dy_branch, dy_logits.to(router_dtype)])
        return x.grad

    @pytest.mark.parametrize("router_dtype", [torch.bfloat16, torch.float32])
    def test_matches_autograd(self, router_dtype):
        torch.manual_seed(0)
        x = torch.randn(self.S, 2, self.H, device="cuda", dtype=torch.bfloat16)
        weight = torch.randn(self.E, self.H, device="cuda", dtype=torch.bfloat16)
        weight.requires_grad_()
        dy_branch = torch.randn_like(x)
        dy_logits = torch.randn(self.S, 2, self.E, device="cuda")
        ref = self._run(x, weight, dy_branch, dy_logits, router_dtype, fused=False)
        ref_wgrad = weight.grad.clone()
        weight.grad = None
        with _FinishSpy() as spy:
            got = self._run(x, weight, dy_branch, dy_logits, router_dtype, fused=True)
        torch.testing.assert_close(weight.grad, ref_wgrad, rtol=0, atol=0)
        # The tap reports first and its gradient is read only; the router GEMM adds it into its
        # own output, the same bf16 add as autograd.
        assert spy.calls == [(False, False), (False, True)]
        torch.testing.assert_close(got, ref, rtol=0, atol=0)

    def test_retained_graph_double_backward(self):
        """The router GEMM keeps its fan-in for a second backward pass over a retained graph."""
        torch.manual_seed(0)
        x = torch.randn(self.S, 2, self.H, device="cuda", dtype=torch.bfloat16)
        weight = torch.randn(self.E, self.H, device="cuda", dtype=torch.bfloat16)
        dy_branch = torch.randn_like(x)
        dy_logits = torch.randn(self.S, 2, self.E, device="cuda", dtype=torch.bfloat16)

        def run(fused):
            inp = x.detach().requires_grad_()
            fanin = GradFanIn(inp) if fused else None
            logits = router_gating_linear(inp, weight, None, torch.bfloat16, grad_fanin=fanin)
            branch = grad_fanin_tap(inp, fanin) if fused else inp
            outputs, grads = [branch * 2.0, logits], [dy_branch, dy_logits]
            torch.autograd.backward(outputs, grads, retain_graph=True)
            first = inp.grad.clone()
            torch.autograd.backward(outputs, grads)
            return first, inp.grad

        ref_first, ref_second = run(fused=False)
        got_first, got_second = run(fused=True)
        torch.testing.assert_close(got_first, ref_first)
        torch.testing.assert_close(got_second, ref_second)

    def test_other_input_does_not_join(self):
        x = torch.randn(16, self.H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        weight = torch.randn(self.E, self.H, device="cuda", dtype=torch.bfloat16)
        fanin = GradFanIn(x)
        router_gating_linear(x * 1.0, weight, None, torch.bfloat16, grad_fanin=fanin)
        assert fanin.num_consumers == 0


def _without_attn_fanin(layer):
    """Turn off the attention-input fan-in of a layer built with fused_residual_rmsnorm.

    fused_residual_rmsnorm also changes the separate pre-MLP norm, so a reference layer for the
    attention fan-in uses the same option and only hides TE support on the input projection.
    """
    layer.self_attention.grad_fanin_input_proj().supports_grad_fanin = False
    return layer


class _LayerHarness:
    """Runs the same layer with a fan-in option off and on and compares the results."""

    @staticmethod
    def run(layers, seq_len=64, batch=2):
        hidden_size = layers[0].config.hidden_size
        torch.manual_seed(0)
        hidden_states = torch.randn(
            seq_len, batch, hidden_size, device="cuda", dtype=torch.bfloat16
        )
        output_grad = torch.randn_like(hidden_states)
        attention_mask = torch.ones((1, 1, seq_len, seq_len), dtype=bool, device="cuda")
        results = []
        for layer in layers:
            layer_input = hidden_states.clone().requires_grad_(True)
            output, _ = layer(layer_input, attention_mask=attention_mask)
            output.backward(output_grad)
            grads = {n: p.grad for n, p in layer.named_parameters() if p.grad is not None}
            results.append((output.detach(), layer_input.grad, grads))
        return results


@requires_te
class TestTransformerLayerFanIn:
    """MLA (fused down projection) + MoE with a shared expert, options off vs on."""

    @pytest.fixture(scope="function", autouse=True)
    def setup_and_teardown(self):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        yield
        Utils.destroy_model_parallel()

    @staticmethod
    def _build_layer(**options):
        config = MLATransformerConfig(
            num_layers=1,
            hidden_size=256,
            num_attention_heads=4,
            q_lora_rank=64,
            kv_lora_rank=64,
            qk_head_dim=128,
            v_head_dim=128,
            qk_pos_emb_head_dim=64,
            rope_type="rope",
            rotary_base=10000,
            original_max_position_embeddings=32,
            normalization="RMSNorm",
            mla_down_proj_fusion=True,
            num_moe_experts=4,
            moe_router_topk=2,
            moe_ffn_hidden_size=256,
            moe_shared_expert_intermediate_size=256,
            moe_router_dtype=None,
            moe_token_dispatcher_type="alltoall",
            add_bias_linear=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            bf16=True,
            params_dtype=torch.bfloat16,
            **options,
        )
        submodules = get_gpt_layer_with_transformer_engine_submodules(
            num_experts=config.num_moe_experts,
            multi_latent_attention=True,
            mla_down_proj_fusion=True,
        )
        return TransformerLayer(config, submodules).cuda()

    def _compare(self, fused_options, expect_unchanged_prefixes, reference_options=None):
        reference = self._build_layer(**(reference_options or {}))
        if (reference_options or {}).get("fused_residual_rmsnorm"):
            _without_attn_fanin(reference)
        fused = self._build_layer(**fused_options)
        fused.load_state_dict(reference.state_dict())
        with _FinishSpy() as spy:
            (ref_out, ref_dx, ref_grads), (out, dx, grads) = _LayerHarness.run([reference, fused])
        # Forward is untouched.
        torch.testing.assert_close(out, ref_out, rtol=0, atol=0)
        assert grads.keys() == ref_grads.keys()
        for name, ref_grad in ref_grads.items():
            if name.startswith(expect_unchanged_prefixes):
                torch.testing.assert_close(grads[name], ref_grad, rtol=0, atol=0, msg=name)
            else:
                # Downstream of a fused sum: equal up to the rounding of that one add.
                assert _rel_err(grads[name], ref_grad) < 1e-2, name
        assert _rel_err(dx, ref_dx) < 1e-2
        return spy.calls

    def test_moe_input_fanin(self):
        calls = self._compare({"moe_fuse_input_grad": True}, ("mlp.",))
        # Dispatch tap + router gating (+ shared-expert fc1 with TE fan-in support).
        expected = 3 if TE_HAS_GRAD_FANIN else 2
        assert len(calls) == expected
        assert sum(returned for _, returned in calls) == 1
        # The tap reports first and is read only, and the router adds it into its own output.
        # Only the shared-expert fc1 (with TE fan-in support) then accumulates into the sum.
        assert any(accumulated for accumulated, _ in calls) == bool(TE_HAS_GRAD_FANIN), calls

    @requires_te_fanin
    def test_attn_residual_fanin(self):
        # Every parameter gradient is computed before the fused add: all bitwise equal.
        calls = self._compare(
            {"fused_residual_rmsnorm": True}, ("",), reference_options={"fused_residual_rmsnorm": True}
        )
        # Residual tap first, then the fused-norm down projection adds it (rmsnorm_bwd_add).
        assert calls == [(False, False), (True, True)]

    def test_attn_residual_fanin_without_te_support_is_noop(self):
        if TE_HAS_GRAD_FANIN:
            pytest.skip("Transformer Engine supports gradient fan-in.")
        reference = _without_attn_fanin(self._build_layer(fused_residual_rmsnorm=True))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fused = self._build_layer(fused_residual_rmsnorm=True)
        assert any("fused_residual_rmsnorm has no effect" in str(w.message) for w in caught)
        fused.load_state_dict(reference.state_dict())
        (ref_out, ref_dx, ref_grads), (out, dx, grads) = _LayerHarness.run([reference, fused])
        torch.testing.assert_close(out, ref_out, rtol=0, atol=0)
        torch.testing.assert_close(dx, ref_dx, rtol=0, atol=0)
        for name, ref_grad in ref_grads.items():
            torch.testing.assert_close(grads[name], ref_grad, rtol=0, atol=0, msg=name)

    def test_grad_fanin_input_proj(self):
        layer = self._build_layer()
        assert layer.self_attention.grad_fanin_input_proj() is (
            layer.self_attention.linear_qkv_down_proj
        )

    def test_moe_two_forwards_same_input_loss_on_first(self):
        """Two MoE forwards on one input before backward do not share a fan-in."""
        reference = self._build_layer()
        fused = self._build_layer(moe_fuse_input_grad=True)
        fused.load_state_dict(reference.state_dict())
        torch.manual_seed(0)
        x = torch.randn(64, 2, 256, device="cuda", dtype=torch.bfloat16)
        dy = torch.randn_like(x)
        results = []
        for layer in (reference, fused):
            inp = x.clone().requires_grad_()
            out_first, _ = layer.mlp(inp)
            out_second, _ = layer.mlp(inp)
            out_first.backward(dy)
            results.append((out_first.detach(), out_second.detach(), inp.grad))
        (ref_first, ref_second, ref_dx), (out_first, out_second, dx) = results
        torch.testing.assert_close(out_first, ref_first, rtol=0, atol=0)
        torch.testing.assert_close(out_second, ref_second, rtol=0, atol=0)
        assert dx is not None
        assert _rel_err(dx, ref_dx) < 1e-2

    @pytest.mark.parametrize("fake_te_support", [False, True])
    def test_hybrid_attention_path_leaves_no_hook(self, fake_te_support):
        """The raw attention path of hybrid stacks (no local bias-dropout-add) does not attach
        the residual fan-in, so no pre-hook stays on the input projection, and grads are those
        of plain autograd."""
        if not fake_te_support and not TE_HAS_GRAD_FANIN:
            pytest.skip("Transformer Engine without gradient fan-in support.")
        reference = _without_attn_fanin(self._build_layer(fused_residual_rmsnorm=True))
        fused = self._build_layer(fused_residual_rmsnorm=True)
        fused.load_state_dict(reference.state_dict())
        down_proj = fused.self_attention.linear_qkv_down_proj
        if fake_te_support:
            # Without TE support the attach is a no-op; advertise support so the hook is made.
            down_proj.supports_grad_fanin = True
        torch.manual_seed(0)
        x = torch.randn(64, 2, 256, device="cuda", dtype=torch.bfloat16)
        dy = torch.randn_like(x)
        mask = torch.ones((1, 1, 64, 64), dtype=bool, device="cuda")
        results = []
        for layer in (reference, fused):
            inp = x.clone().requires_grad_()
            (out, bias), _, residual = layer._forward_self_attention_output_with_bias(
                inp, attention_mask=mask
            )
            if layer is fused:
                assert len(down_proj._forward_pre_hooks) == 0
                assert "_grad_fanin" not in down_proj.__dict__
            hidden = out + residual if bias is None else out + bias + residual
            hidden.backward(dy)
            grads = {n: p.grad for n, p in layer.named_parameters() if p.grad is not None}
            results.append((inp.grad, grads))
        (ref_dx, ref_grads), (dx, grads) = results
        torch.testing.assert_close(dx, ref_dx, rtol=0, atol=0)
        for name, ref_grad in ref_grads.items():
            torch.testing.assert_close(grads[name], ref_grad, rtol=0, atol=0, msg=name)

    def test_no_dangling_hooks_or_state(self):
        layer = self._build_layer(fused_residual_rmsnorm=True, moe_fuse_input_grad=True)
        _LayerHarness.run([layer])
        down_proj = layer.self_attention.linear_qkv_down_proj
        assert len(down_proj._forward_pre_hooks) == 0
        assert "_grad_fanin" not in down_proj.__dict__
        assert "_attn_residual_grad_fanin" not in layer.__dict__
        fc1 = layer.mlp.shared_experts.linear_fc1
        assert len(fc1._forward_pre_hooks) == 0
        assert "_grad_fanin" not in fc1.__dict__

    def test_eval_and_no_grad_skip_fanin(self):
        layer = self._build_layer(fused_residual_rmsnorm=True, moe_fuse_input_grad=True)
        x = torch.randn(16, 2, 256, device="cuda", dtype=torch.bfloat16)
        mask = torch.ones((1, 1, 16, 16), dtype=bool, device="cuda")
        with torch.no_grad():
            layer(x, attention_mask=mask)
        layer.eval()
        layer(x.clone().requires_grad_(), attention_mask=mask)
        assert getattr(layer.mlp, "_input_grad_fanin_cur", None) is None
        assert len(layer.self_attention.linear_qkv_down_proj._forward_pre_hooks) == 0


@requires_te
class TestDenseAttentionResidualFanIn:
    """GPT layer whose linear_qkv has the input norm fused (TELayerNormColumnParallelLinear)."""

    @pytest.fixture(scope="function", autouse=True)
    def setup_and_teardown(self):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        yield
        Utils.destroy_model_parallel()

    @staticmethod
    def _build_layer(**options):
        config = TransformerConfig(
            num_layers=1,
            hidden_size=256,
            num_attention_heads=4,
            ffn_hidden_size=512,
            normalization="RMSNorm",
            add_bias_linear=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            bf16=True,
            params_dtype=torch.bfloat16,
            **options,
        )
        return TransformerLayer(config, get_gpt_layer_with_transformer_engine_submodules()).cuda()

    def test_grad_fanin_input_proj(self):
        layer = self._build_layer()
        assert layer.self_attention.grad_fanin_input_proj() is layer.self_attention.linear_qkv

    @requires_te_fanin
    def test_matches_unfused(self):
        reference = _without_attn_fanin(self._build_layer(fused_residual_rmsnorm=True))
        fused = self._build_layer(fused_residual_rmsnorm=True)
        fused.load_state_dict(reference.state_dict())
        with _FinishSpy() as spy:
            (ref_out, ref_dx, ref_grads), (out, dx, grads) = _LayerHarness.run([reference, fused])
        assert spy.calls == [(False, False), (True, True)]
        torch.testing.assert_close(out, ref_out, rtol=0, atol=0)
        # The fan-in only changes the layer input gradient; every parameter gradient is
        # computed before the fused add.
        for name, ref_grad in ref_grads.items():
            torch.testing.assert_close(grads[name], ref_grad, rtol=0, atol=0, msg=name)
        torch.testing.assert_close(dx.float(), ref_dx.float(), rtol=1.6e-2, atol=1e-2)
        assert _rel_err(dx, ref_dx) < 4e-3
