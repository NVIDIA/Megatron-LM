# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from __future__ import annotations

import builtins
from types import SimpleNamespace

import pytest
import torch

import megatron.core.extensions.transformer_engine_nvfp4_fake_qat as nvfp4_qat
from megatron.core.extensions.transformer_engine import HAVE_TE
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import init_method_normal
from tests.unit_tests.test_utilities import Utils

_INT4_FAKE_QAT_FLAG = "OPEN_TRAINING_INT4_FAKE_QAT_FLAG"


def _config(gradient_accumulation_fusion: bool = False):
    return SimpleNamespace(gradient_accumulation_fusion=gradient_accumulation_fusion)


def _nvfp4_runtime_skip_reason() -> str | None:
    if not torch.cuda.is_available():
        return "requires CUDA"
    cc = torch.cuda.get_device_capability()
    if cc not in ((10, 0), (10, 3), (10, 7)):
        return f"NVFP4 fake QAT requires SM100, SM103, or SM107; found SM{cc[0]}{cc[1]}"
    try:
        nvfp4_qat._resolve_cudnn_nvfp4_qdq_ops()
    except RuntimeError as exc:
        return str(exc)
    return None


_GPU_SKIP_REASON = _nvfp4_runtime_skip_reason()
requires_cudnn_nvfp4 = pytest.mark.skipif(
    _GPU_SKIP_REASON is not None, reason=_GPU_SKIP_REASON or ""
)


def _assert_bit_exact_half(actual: torch.Tensor, expected: torch.Tensor, label: str = "") -> None:
    assert actual.shape == expected.shape, f"{label}: shape mismatch"
    assert actual.dtype == expected.dtype, f"{label}: dtype mismatch"
    assert actual.device == expected.device, f"{label}: device mismatch"
    a_bits = actual.contiguous().view(torch.uint16).reshape(-1)
    e_bits = expected.contiguous().view(torch.uint16).reshape(-1)
    diff = int((a_bits != e_bits).sum().item())
    assert diff == 0, f"{label}: {diff}/{a_bits.numel()} elements differ bit-for-bit"


def _clear_nvfp4_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        nvfp4_qat.NVFP4_FAKE_QAT_FLAG,
        _INT4_FAKE_QAT_FLAG,
        "NVTE_USE_FAST_MATH",
        "NVTE_NVFP4_4OVER6",
        "NVTE_NVFP4_4OVER6_E4M3_USE_256",
        "NVTE_NVFP4_4OVER6_ERR_MODE",
        "NVTE_NVFP4_4OVER6_ERR_USE_FAST_MATH",
    ):
        monkeypatch.delenv(key, raising=False)


class TestTransformerEngineNvfp4FakeQATUnit:
    def test_disabled_flag_returns_weights_without_importing_cudnn(self, monkeypatch):
        _clear_nvfp4_env(monkeypatch)
        weight = torch.nn.Parameter(torch.empty(4, 16))
        orig_import = builtins.__import__

        def _forbid_cudnn(name, *args, **kwargs):
            if name == "cudnn" or name.startswith("cudnn."):
                raise AssertionError("cudnn must not be imported when NVFP4 fake QAT is disabled")
            return orig_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _forbid_cudnn)
        weights = [weight]
        result = nvfp4_qat.maybe_fake_quantize_nvfp4_weight_tensors(_config(), False, weights)
        assert result is weights

    def test_supported_without_fused_or_fsdp_weight_attributes(self, monkeypatch):
        _clear_nvfp4_env(monkeypatch)
        weight = torch.nn.Parameter(torch.empty(4, 16))
        nvfp4_qat._validate_nvfp4_fake_qat_support(_config(), False, [weight])

    def test_rejects_gradient_accumulation_fusion(self, monkeypatch):
        _clear_nvfp4_env(monkeypatch)
        weight = torch.nn.Parameter(torch.empty(4, 16))
        with pytest.raises(RuntimeError, match="gradient_accumulation_fusion"):
            nvfp4_qat._validate_nvfp4_fake_qat_support(
                _config(gradient_accumulation_fusion=True), False, [weight]
            )

    def test_rejects_delayed_wgrad_compute(self, monkeypatch):
        _clear_nvfp4_env(monkeypatch)
        weight = torch.nn.Parameter(torch.empty(4, 16))
        with pytest.raises(RuntimeError, match="delayed wgrad"):
            nvfp4_qat._validate_nvfp4_fake_qat_support(_config(), True, [weight])

    def test_rejects_fsdp_weight_attributes(self, monkeypatch):
        _clear_nvfp4_env(monkeypatch)
        weight = torch.nn.Parameter(torch.empty(4, 16))
        weight.__fsdp_param__ = True
        weight.get_main_grad = lambda: torch.empty_like(weight)
        with pytest.raises(RuntimeError, match="Megatron FSDP"):
            nvfp4_qat._validate_nvfp4_fake_qat_support(_config(), False, [weight])

    def test_rejects_simultaneous_int4_fake_qat_flag(self, monkeypatch):
        _clear_nvfp4_env(monkeypatch)
        monkeypatch.setenv(nvfp4_qat.NVFP4_FAKE_QAT_FLAG, "1")
        monkeypatch.setenv(_INT4_FAKE_QAT_FLAG, "1")
        weight = torch.nn.Parameter(torch.empty(4, 16))
        with pytest.raises(RuntimeError, match=_INT4_FAKE_QAT_FLAG):
            nvfp4_qat.maybe_fake_quantize_nvfp4_weight_tensors(_config(), False, [weight])

    def test_config_parsing_from_te_env_vars(self, monkeypatch):
        _clear_nvfp4_env(monkeypatch)
        assert nvfp4_qat.current_nvfp4_qdq_config() == nvfp4_qat.NVFP4QDQConfig(
            use_4over6=False,
            e4m3_max=448,
            error_mode=nvfp4_qat.NVFP4QDQErrorMode.MAE,
            error_use_fast_math=False,
        )

        # Activations-only 4over6 leaves weights on standard NVFP4.
        monkeypatch.setenv("NVTE_NVFP4_4OVER6", "activations")
        monkeypatch.setenv("NVTE_NVFP4_4OVER6_ERR_USE_FAST_MATH", "1")
        assert nvfp4_qat.current_nvfp4_qdq_config() == nvfp4_qat.NVFP4QDQConfig(
            use_4over6=False,
            e4m3_max=448,
            error_mode=nvfp4_qat.NVFP4QDQErrorMode.MAE,
            error_use_fast_math=False,
        )

        # Weights 4over6 with default E4M3_USE_256="all" picks e4m3_max=256.
        monkeypatch.setenv("NVTE_NVFP4_4OVER6", "weights")
        monkeypatch.setenv("NVTE_NVFP4_4OVER6_ERR_MODE", "MSE")
        monkeypatch.setenv("NVTE_NVFP4_4OVER6_ERR_USE_FAST_MATH", "1")
        assert nvfp4_qat.current_nvfp4_qdq_config() == nvfp4_qat.NVFP4QDQConfig(
            use_4over6=True,
            e4m3_max=256,
            error_mode=nvfp4_qat.NVFP4QDQErrorMode.MSE,
            error_use_fast_math=True,
        )

        # Explicit E4M3_USE_256="none" keeps e4m3_max=448.
        monkeypatch.setenv("NVTE_NVFP4_4OVER6", "all")
        monkeypatch.setenv("NVTE_NVFP4_4OVER6_E4M3_USE_256", "none")
        monkeypatch.setenv("NVTE_NVFP4_4OVER6_ERR_MODE", "MAE")
        monkeypatch.setenv("NVTE_NVFP4_4OVER6_ERR_USE_FAST_MATH", "0")
        assert nvfp4_qat.current_nvfp4_qdq_config() == nvfp4_qat.NVFP4QDQConfig(
            use_4over6=True,
            e4m3_max=448,
            error_mode=nvfp4_qat.NVFP4QDQErrorMode.MAE,
            error_use_fast_math=False,
        )

    def test_config_validation_and_invalid_env_vars(self, monkeypatch):
        _clear_nvfp4_env(monkeypatch)
        monkeypatch.setenv("NVTE_USE_FAST_MATH", "1")
        with pytest.raises(ValueError, match="NVTE_USE_FAST_MATH=0"):
            nvfp4_qat.current_nvfp4_qdq_config()

        monkeypatch.setenv("NVTE_USE_FAST_MATH", "0")
        monkeypatch.setenv("NVTE_NVFP4_4OVER6", "invalid")
        with pytest.raises(ValueError, match="NVTE_NVFP4_4OVER6"):
            nvfp4_qat.current_nvfp4_qdq_config()

        monkeypatch.setenv("NVTE_NVFP4_4OVER6", "weights")
        monkeypatch.setenv("NVTE_NVFP4_4OVER6_ERR_MODE", "L2")
        with pytest.raises(ValueError, match="NVTE_NVFP4_4OVER6_ERR_MODE"):
            nvfp4_qat.current_nvfp4_qdq_config()

        with pytest.raises(TypeError, match="int"):
            nvfp4_qat.NVFP4QDQConfig(use_4over6=True, e4m3_max=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="256 or 448"):
            nvfp4_qat.NVFP4QDQConfig(use_4over6=True, e4m3_max=128)
        with pytest.raises(ValueError, match="use_4over6=True"):
            nvfp4_qat.NVFP4QDQConfig(use_4over6=False, e4m3_max=256)
        with pytest.raises(ValueError, match="use_4over6=True"):
            nvfp4_qat.NVFP4QDQConfig(use_4over6=False, error_use_fast_math=True)

    def test_missing_cudnn_ops_raises_actionable_error(self, monkeypatch):
        _clear_nvfp4_env(monkeypatch)
        monkeypatch.setattr(nvfp4_qat.importlib, "import_module", lambda name: SimpleNamespace())
        with pytest.raises(
            RuntimeError, match="https://github.com/NVIDIA/cudnn-frontend/pull/3313"
        ):
            nvfp4_qat._resolve_cudnn_nvfp4_qdq_ops()


@requires_cudnn_nvfp4
class TestTransformerEngineNvfp4FakeQATGPU:
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
    @pytest.mark.parametrize(
        "env_cfg",
        [
            ("none", "none", "MAE", "0"),
            ("weights", "weights", "MAE", "0"),
            ("weights", "weights", "MSE", "1"),
            ("all", "none", "MSE", "0"),
        ],
        ids=["std_e448", "4o6_e256_mae_exact", "4o6_e256_mse_fp16err", "4o6_e448_mse_exact"],
    )
    def test_bit_exact_against_transformer_engine(self, monkeypatch, dtype, env_cfg):
        te = pytest.importorskip("transformer_engine.pytorch")
        _clear_nvfp4_env(monkeypatch)
        use_4o6, use_256, err_mode, err_fm = env_cfg
        monkeypatch.setenv(nvfp4_qat.NVFP4_FAKE_QAT_FLAG, "1")
        monkeypatch.setenv("NVTE_USE_FAST_MATH", "0")
        monkeypatch.setenv("NVTE_NVFP4_4OVER6", use_4o6)
        monkeypatch.setenv("NVTE_NVFP4_4OVER6_E4M3_USE_256", use_256)
        monkeypatch.setenv("NVTE_NVFP4_4OVER6_ERR_MODE", err_mode)
        monkeypatch.setenv("NVTE_NVFP4_4OVER6_ERR_USE_FAST_MATH", err_fm)

        torch.manual_seed(42)
        weights = [
            torch.randn(32, 128, device="cuda", dtype=dtype, requires_grad=True) for _ in range(4)
        ]
        qdq_cfg = nvfp4_qat.current_nvfp4_qdq_config()
        try:
            te_expected = []
            for w in weights:
                quantizer = te.NVFP4Quantizer(
                    rowwise=True,
                    columnwise=False,
                    with_amax_reduction=False,
                    with_rht=False,
                    with_post_rht_amax=False,
                    with_2d_quantization=False,
                    stochastic_rounding=False,
                    row_scaled_nvfp4=False,
                    nvfp4_use_4over6=qdq_cfg.use_4over6,
                    nvfp4_e4m3_max=qdq_cfg.e4m3_max,
                    nvfp4_4over6_err_mode=qdq_cfg.error_mode.name,
                    with_random_sign_mask=False,
                )
                te_expected.append(quantizer.quantize(w.detach()).dequantize(dtype=dtype))
        except TypeError as exc:
            pytest.skip(f"installed Transformer Engine lacks NVFP4 4over6 arguments: {exc}")
        else:
            got = nvfp4_qat.maybe_fake_quantize_nvfp4_weight_tensors(_config(), False, weights)
            for idx, (actual, expected) in enumerate(zip(got, te_expected, strict=True)):
                _assert_bit_exact_half(actual, expected, f"expert[{idx}]")

    @pytest.mark.parametrize("num_experts", [1, 4, 12])
    def test_ste_gradients_main_grad_and_mixed_requires_grad(self, monkeypatch, num_experts):
        _clear_nvfp4_env(monkeypatch)
        monkeypatch.setenv(nvfp4_qat.NVFP4_FAKE_QAT_FLAG, "1")
        monkeypatch.setenv("NVTE_NVFP4_4OVER6", "weights")
        monkeypatch.setenv("NVTE_NVFP4_4OVER6_ERR_MODE", "MSE")
        monkeypatch.setenv("NVTE_NVFP4_4OVER6_ERR_USE_FAST_MATH", "1")

        torch.manual_seed(123)
        weights = []
        for idx in range(num_experts):
            req_grad = True if num_experts == 1 else (idx % 2 == 0)
            w = torch.randn(32, 128, device="cuda", dtype=torch.bfloat16, requires_grad=req_grad)
            w.main_grad = torch.zeros_like(w)
            weights.append(w)

        outs = nvfp4_qat.maybe_fake_quantize_nvfp4_weight_tensors(_config(), False, weights)
        assert len(outs) == num_experts
        upstreams = [torch.randn_like(o) for o in outs]
        loss = sum((o * g).sum() for o, g in zip(outs, upstreams, strict=True) if o.requires_grad)
        loss.backward()

        for idx, (w, o, g) in enumerate(zip(weights, outs, upstreams, strict=True)):
            assert hasattr(o, "main_grad") and o.main_grad is w.main_grad
            if w.requires_grad:
                assert o.requires_grad
                assert w.grad is not None
                _assert_bit_exact_half(w.grad, g, f"STE grad[{idx}]")
            else:
                assert not o.requires_grad
                assert w.grad is None

        # Under torch.no_grad(), outputs do not require grad and still preserve main_grad.
        with torch.no_grad():
            outs_nograd = nvfp4_qat.maybe_fake_quantize_nvfp4_weight_tensors(
                _config(), False, weights
            )
        for w, o in zip(weights, outs_nograd, strict=True):
            assert not o.requires_grad
            assert hasattr(o, "main_grad") and o.main_grad is w.main_grad

    def test_amax_cache_reuse_ptr_table_and_invalidation(self, monkeypatch):
        _clear_nvfp4_env(monkeypatch)
        monkeypatch.setenv(nvfp4_qat.NVFP4_FAKE_QAT_FLAG, "1")
        monkeypatch.setenv("NVTE_NVFP4_4OVER6", "weights")
        monkeypatch.setenv("NVTE_NVFP4_4OVER6_ERR_MODE", "MSE")
        monkeypatch.setenv("NVTE_NVFP4_4OVER6_ERR_USE_FAST_MATH", "1")

        torch.manual_seed(456)
        weights = [torch.randn(32, 128, device="cuda", dtype=torch.bfloat16) for _ in range(12)]
        amax_calls = 0
        orig_compute = nvfp4_qat._compute_amaxes_torch

        def _counting_compute(xs):
            nonlocal amax_calls
            amax_calls += 1
            return orig_compute(xs)

        monkeypatch.setattr(nvfp4_qat, "_compute_amaxes_torch", _counting_compute)

        expected_initial = nvfp4_qat.maybe_fake_quantize_nvfp4_weight_tensors(
            _config(), False, weights
        )
        assert amax_calls == 0  # Outside cache, cudnn computes amax internally.

        with nvfp4_qat.nvfp4_fake_qat_amax_cache():
            out1 = nvfp4_qat.maybe_fake_quantize_nvfp4_weight_tensors(_config(), False, weights)
            assert amax_calls == 1
            state = nvfp4_qat._AMAX_CACHE_VAR.get()
            assert state is not None
            group_key = tuple(map(id, weights))
            assert state.groups[group_key].ptr_table is None

            # Second call hits cache and materializes ptr_table for E=12 > 8.
            with nvfp4_qat.nvfp4_fake_qat_amax_cache():  # Nested context shares enclosing cache.
                out2 = nvfp4_qat.maybe_fake_quantize_nvfp4_weight_tensors(_config(), False, weights)
            assert amax_calls == 1
            ptr_table = state.groups[group_key].ptr_table
            assert (
                ptr_table is not None and ptr_table.dtype == torch.int64 and ptr_table.numel() == 24
            )

            for idx in range(len(weights)):
                _assert_bit_exact_half(out1[idx], expected_initial[idx], f"cache miss[{idx}]")
                _assert_bit_exact_half(out2[idx], expected_initial[idx], f"cache hit[{idx}]")

            # In-place mutation increments _version and must invalidate cached amax + ptr_table.
            weights[3].mul_(3.5)
            out3 = nvfp4_qat.maybe_fake_quantize_nvfp4_weight_tensors(_config(), False, weights)
            assert amax_calls == 2

        # Cache cleared cleanly on exit.
        assert nvfp4_qat._AMAX_CACHE_VAR.get() is None
        expected_mutated = nvfp4_qat.maybe_fake_quantize_nvfp4_weight_tensors(
            _config(), False, weights
        )
        for idx in range(len(weights)):
            _assert_bit_exact_half(out3[idx], expected_mutated[idx], f"post-mutation[{idx}]")

    @pytest.mark.skipif(not HAVE_TE, reason="requires Transformer Engine")
    def test_te_grouped_linear_forward_and_ste_backward_matches_te_oracle(self, monkeypatch):
        import transformer_engine.pytorch as te

        from megatron.core.extensions.transformer_engine import TEGroupedLinear

        _clear_nvfp4_env(monkeypatch)
        monkeypatch.setenv("NVTE_USE_FAST_MATH", "0")
        monkeypatch.setenv("NVTE_NVFP4_4OVER6", "weights")
        monkeypatch.setenv("NVTE_NVFP4_4OVER6_E4M3_USE_256", "weights")
        monkeypatch.setenv("NVTE_NVFP4_4OVER6_ERR_MODE", "MSE")
        monkeypatch.setenv("NVTE_NVFP4_4OVER6_ERR_USE_FAST_MATH", "1")

        cfg = TransformerConfig(
            num_layers=1,
            hidden_size=128,
            num_attention_heads=4,
            bf16=True,
            params_dtype=torch.bfloat16,
            gradient_accumulation_fusion=False,
        )
        Utils.initialize_model_parallel(1, 1)
        try:
            model_parallel_cuda_manual_seed(789)
            torch.manual_seed(789)
            pg_collection = ProcessGroupCollection.use_mpu_process_groups()
            qat_mod = TEGroupedLinear(
                4,
                128,
                256,
                parallel_mode=None,
                config=cfg,
                init_method=init_method_normal(0.02),
                bias=False,
                skip_bias_add=False,
                is_expert=True,
                pg_collection=pg_collection,
            ).cuda()
            ref_mod = TEGroupedLinear(
                4,
                128,
                256,
                parallel_mode=None,
                config=cfg,
                init_method=init_method_normal(0.02),
                bias=False,
                skip_bias_add=False,
                is_expert=True,
                pg_collection=pg_collection,
            ).cuda()

            # Populate ref_mod with TE-quantized-dequantized weights matching qat_mod's initial weights.
            try:
                with torch.no_grad():
                    for i in range(4):
                        w_src = getattr(qat_mod, f"weight{i}")
                        quantizer = te.NVFP4Quantizer(
                            rowwise=True,
                            columnwise=False,
                            with_amax_reduction=False,
                            with_rht=False,
                            with_post_rht_amax=False,
                            with_2d_quantization=False,
                            stochastic_rounding=False,
                            row_scaled_nvfp4=False,
                            nvfp4_use_4over6=True,
                            nvfp4_e4m3_max=256,
                            nvfp4_4over6_err_mode="MSE",
                            with_random_sign_mask=False,
                        )
                        w_qdq = quantizer.quantize(w_src.detach()).dequantize(dtype=torch.bfloat16)
                        getattr(ref_mod, f"weight{i}").copy_(w_qdq)
            except TypeError as exc:
                pytest.skip(f"installed Transformer Engine lacks NVFP4 4over6 arguments: {exc}")
            else:
                m_splits = [32, 16, 48, 32]
                x_qat = torch.randn(
                    sum(m_splits), 128, device="cuda", dtype=torch.bfloat16, requires_grad=True
                )
                x_ref = x_qat.detach().clone().requires_grad_(True)
                grad_out = torch.randn(sum(m_splits), 256, device="cuda", dtype=torch.bfloat16)

                monkeypatch.setenv(nvfp4_qat.NVFP4_FAKE_QAT_FLAG, "1")
                with nvfp4_qat.nvfp4_fake_qat_amax_cache():
                    y_qat, _ = qat_mod(x_qat, m_splits)
                y_qat.backward(grad_out)

                monkeypatch.setenv(nvfp4_qat.NVFP4_FAKE_QAT_FLAG, "0")
                y_ref, _ = ref_mod(x_ref, m_splits)
                y_ref.backward(grad_out)

                _assert_bit_exact_half(y_qat, y_ref, "TEGroupedLinear forward")
                _assert_bit_exact_half(x_qat.grad, x_ref.grad, "TEGroupedLinear dX")
                for i in range(4):
                    _assert_bit_exact_half(
                        getattr(qat_mod, f"weight{i}").grad,
                        getattr(ref_mod, f"weight{i}").grad,
                        f"TEGroupedLinear dW{i}",
                    )
        finally:
            Utils.destroy_model_parallel()
