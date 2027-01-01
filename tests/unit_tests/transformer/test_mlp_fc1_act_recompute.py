# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit, CUDA, FP8, and distributed tests for selective 'mlp_fc1_act' recomputation."""

from __future__ import annotations

import os
from functools import partial
from types import SimpleNamespace

import pytest
import torch

from megatron.core.activation_policy.recompute.checkpointing import (
    CheckpointWithoutOutput,
    activation_recompute_context,
)
from megatron.core.transformer.mlp import MLP, MLPSubmodules
from megatron.core.transformer.transformer_config import TransformerConfig


def _check_fp8_recipe_support(recipe: str) -> tuple[bool, str]:
    """Query Transformer Engine's runtime FP8 support without hardcoding GPU capabilities."""
    if not torch.cuda.is_available():
        return False, "CUDA required"
    try:
        from transformer_engine.pytorch.fp8 import (
            check_fp8_block_scaling_support,
            check_fp8_support,
        )
    except Exception as exc:  # pragma: no cover - CPU-only / no-TE environments
        return False, f"Transformer Engine FP8 support unavailable: {exc}"
    if recipe == "blockwise":
        return check_fp8_block_scaling_support()
    return check_fp8_support()


def _base_dense_config_kwargs(**overrides):
    kwargs = dict(
        num_layers=2,
        hidden_size=256,
        ffn_hidden_size=512,
        num_attention_heads=4,
        bf16=True,
        params_dtype=torch.bfloat16,
        add_bias_linear=False,
        gated_linear_unit=True,
        activation_func=torch.nn.functional.silu,
        bias_activation_fusion=True,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        cuda_graph_impl="none",
        recompute_granularity="selective",
        recompute_modules=["mlp_fc1_act"],
    )
    kwargs.update(overrides)
    return kwargs


def _assert_tensor_parity(
    rec: torch.Tensor,
    ref: torch.Tensor,
    *,
    name: str,
    rel_l2_tol: float,
    atol: float,
    rtol: float,
    require_nonzero_if_ref_nonzero: bool = True,
) -> None:
    assert rec.shape == ref.shape, f"{name}: shape {rec.shape} != {ref.shape}"
    assert torch.isfinite(ref).all(), f"{name}: non-finite reference"
    assert torch.isfinite(rec).all(), f"{name}: non-finite recomputed"
    ref_f = ref.float()
    rec_f = rec.float()
    ref_norm = ref_f.norm().item()
    rec_norm = rec_f.norm().item()
    if require_nonzero_if_ref_nonzero and ref_norm > 1e-6:
        assert rec_norm > 1e-6, f"{name}: recomputed gradient vanished (ref_norm={ref_norm:.3e})"
    rel_l2 = (rec_f - ref_f).norm().item() / max(ref_norm, 1e-8)
    assert rel_l2 <= rel_l2_tol, (
        f"{name}: rel_l2={rel_l2:.3e} > {rel_l2_tol:.3e} "
        f"(max_abs={(rec_f - ref_f).abs().max().item():.3e}, ref_norm={ref_norm:.3e})"
    )
    assert torch.allclose(rec_f, ref_f, atol=atol, rtol=rtol), (
        f"{name}: allclose failed (max_abs={(rec_f - ref_f).abs().max().item():.3e}, "
        f"rel_l2={rel_l2:.3e})"
    )


def _assert_module_grad_parity(
    mod_ref: torch.nn.Module,
    mod_rec: torch.nn.Module,
    *,
    out_ref: torch.Tensor,
    out_rec: torch.Tensor,
    x_ref: torch.Tensor | None = None,
    x_rec: torch.Tensor | None = None,
    rel_l2_tol: float = 1e-3,
    atol: float = 1e-3,
    rtol: float = 1e-3,
    grad_attr: str = "grad",
    label: str = "",
) -> int:
    _assert_tensor_parity(
        out_rec, out_ref, name=f"{label} output", rel_l2_tol=rel_l2_tol, atol=atol, rtol=rtol
    )
    if x_ref is not None and x_rec is not None and x_ref.requires_grad:
        assert x_ref.grad is not None and x_rec.grad is not None
        _assert_tensor_parity(
            x_rec.grad, x_ref.grad, name=f"{label} dx", rel_l2_tol=rel_l2_tol, atol=atol, rtol=rtol
        )
    checked = 0
    for (n1, p1), (n2, p2) in zip(mod_ref.named_parameters(), mod_rec.named_parameters()):
        assert n1 == n2
        if not p1.requires_grad:
            continue
        g1 = getattr(p1, grad_attr)
        g2 = getattr(p2, grad_attr)
        assert g1 is not None and g2 is not None, f"{label} {n1}: missing {grad_attr}"
        _assert_tensor_parity(
            g2, g1, name=f"{label} {n1}", rel_l2_tol=rel_l2_tol, atol=atol, rtol=rtol
        )
        checked += 1
    assert checked > 0
    return checked


class TestMlpFc1ActRecomputeConfigValidation:
    """CPU-runnable configuration, FSDP, Hybrid, autocast-guard, and routing tests."""

    def test_valid_config_and_layernorm_composition(self):
        cfg = TransformerConfig(**_base_dense_config_kwargs())
        assert cfg.recompute_granularity == "selective"
        assert cfg.recompute_modules == ["mlp_fc1_act"]

        cfg_ln = TransformerConfig(
            **_base_dense_config_kwargs(recompute_modules=["layernorm", "mlp_fc1_act"])
        )
        assert cfg_ln.recompute_modules == ["layernorm", "mlp_fc1_act"]

        cfg_fp8 = TransformerConfig(
            **_base_dense_config_kwargs(fp8="hybrid", fp8_recipe="tensorwise")
        )
        assert cfg_fp8.fp8 == "hybrid"

        cfg_fp8_bw = TransformerConfig(
            **_base_dense_config_kwargs(fp8="hybrid", fp8_recipe="blockwise")
        )
        assert cfg_fp8_bw.fp8_recipe == "blockwise"

    def test_rejects_mutual_exclusion_with_mlp(self):
        with pytest.raises(ValueError, match="mlp_fc1_act.*mlp"):
            TransformerConfig(**_base_dense_config_kwargs(recompute_modules=["mlp", "mlp_fc1_act"]))

    @pytest.mark.parametrize(
        "overrides",
        [
            {"recompute_granularity": None, "recompute_modules": ["mlp_fc1_act"]},
            {
                "recompute_granularity": "full",
                "recompute_method": "block",
                "recompute_num_layers": 1,
                "recompute_modules": ["mlp_fc1_act"],
            },
        ],
    )
    def test_rejects_non_selective_granularity_with_mlp_fc1_act(self, overrides):
        with pytest.raises(ValueError, match="recompute_granularity='selective'"):
            TransformerConfig(**_base_dense_config_kwargs(**overrides))

    @pytest.mark.parametrize(
        "overrides,match",
        [
            ({"mlp_chunks_for_training": 2}, "mlp_chunks_for_training"),
            ({"cuda_graph_impl": "local"}, "cuda_graph_impl"),
            ({"enable_cuda_graph": True}, "enable_cuda_graph"),
            ({"external_cuda_graph": True}, "external_cuda_graph"),
            (
                {"fine_grained_activation_offloading": True, "offload_modules": ["attn_norm"]},
                "fine_grained_activation_offloading",
            ),
            (
                {"cpu_offloading": True, "cpu_offloading_num_layers": 1},
                "CPU offloading|cpu_offloading",
            ),
            ({"delay_wgrad_compute": True}, "delay_wgrad_compute"),
            ({"overlap_moe_expert_parallel_comm": True}, "overlap_moe_expert_parallel_comm"),
            ({"use_transformer_engine_op_fuser": True}, "use_transformer_engine_op_fuser"),
            ({"use_grouped_gemm_for_dense_mlp": True}, "use_grouped_gemm_for_dense_mlp"),
            ({"fp8": "hybrid", "fp8_recipe": "delayed"}, "Delayed scaling"),
            ({"fp8": "hybrid", "fp8_recipe": "mxfp8"}, "tensorwise.*blockwise"),
            ({"fp4": "nvfp4"}, "fp4"),
            ({"enable_mhc_connections": True}, "enable_mhc_connections"),
        ],
    )
    def test_rejects_unsupported_combinations(self, overrides, match):
        with pytest.raises(ValueError, match=match):
            TransformerConfig(**_base_dense_config_kwargs(**overrides))

    def test_rejects_quant_recipe_and_custom_fp8_recipe(self):
        cfg_q = TransformerConfig(**_base_dense_config_kwargs())
        cfg_q.quant_recipe = object()
        with pytest.raises(ValueError, match="quant_recipe"):
            cfg_q._validate_mlp_fc1_act_recompute()

        cfg_c = TransformerConfig(
            **_base_dense_config_kwargs(fp8="hybrid", fp8_recipe="tensorwise")
        )
        cfg_c.fp8_recipe = "custom"
        with pytest.raises(ValueError, match="tensorwise.*blockwise"):
            cfg_c._validate_mlp_fc1_act_recompute()

    def test_rejects_post_init_mutations_including_real_mlp_init(self):
        cfg = TransformerConfig(**_base_dense_config_kwargs())
        cfg.delay_wgrad_compute = True
        with pytest.raises(ValueError, match="delay_wgrad_compute"):
            cfg._validate_mlp_fc1_act_recompute()

        cfg2 = TransformerConfig(**_base_dense_config_kwargs())
        cfg2.cuda_graph_impl = "local"
        with pytest.raises(ValueError, match="cuda_graph_impl"):
            cfg2._validate_mlp_fc1_act_recompute()

        cfg3 = TransformerConfig(**_base_dense_config_kwargs())
        cfg3.cpu_offloading = True
        with pytest.raises(ValueError, match="cpu_offloading"):
            cfg3._validate_mlp_fc1_act_recompute()

        # Real MLP.__init__ must catch post-init mutations and non-TE FP8 linear_fc2.
        class _PlainLinear(torch.nn.Module):
            def __init__(self, *args, **kwargs):
                super().__init__()
                self.w = torch.nn.Parameter(torch.ones(2, 2))

            def forward(self, x):
                return x, None

        submodules = MLPSubmodules(linear_fc1=_PlainLinear, linear_fc2=_PlainLinear)
        cfg_mut = TransformerConfig(**_base_dense_config_kwargs())
        cfg_mut.delay_wgrad_compute = True
        with pytest.raises(ValueError, match="delay_wgrad_compute"):
            MLP(cfg_mut, submodules)

        cfg_gran = TransformerConfig(**_base_dense_config_kwargs())
        cfg_gran.recompute_granularity = None
        with pytest.raises(ValueError, match="recompute_granularity='selective'"):
            MLP(cfg_gran, submodules)

        cfg_fp8 = TransformerConfig(
            **_base_dense_config_kwargs(fp8="hybrid", fp8_recipe="tensorwise")
        )
        with pytest.raises(ValueError, match="save_original_input"):
            MLP(cfg_fp8, submodules)

    def test_fsdp_collector_and_adapters_reject_mlp_fc1_act(self, monkeypatch):
        from megatron.core.distributed import torch_fully_sharded_data_parallel as tfsdp_mod
        from megatron.core.distributed.fsdp import mcore_adapter_v1 as v1_mod
        from megatron.core.distributed.fsdp import mcore_adapter_v2 as v2_mod
        from megatron.core.distributed.fsdp.fsdp_unit_collector import (
            _SELECTIVE_RECOMPUTES,
            FsdpUnitCollector,
        )

        regs = [
            e for e in _SELECTIVE_RECOMPUTES if e.recompute_flag_name == "recompute_mlp_fc1_act"
        ]
        assert len(regs) == 1
        assert regs[0].recomputed_submodule_name is None

        # Verify FsdpUnitCollector marks an MLP fixture with recompute_mlp_fc1_act=True.
        class _DummySub(torch.nn.Module):
            def __init__(self, *args, **kwargs):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(4, 4))

            def forward(self, x):
                return x, None

        mlp_mod = MLP(
            TransformerConfig(**_base_dense_config_kwargs()),
            MLPSubmodules(linear_fc1=_DummySub, linear_fc2=_DummySub),
        )
        collector = FsdpUnitCollector()
        collector.collect(mlp_mod)
        assert collector.is_partially_recomputed(mlp_mod)

        cfg = TransformerConfig(**_base_dense_config_kwargs())
        ddp_cfg = SimpleNamespace(finalize=lambda: None)
        dummy_mod = torch.nn.Linear(4, 4)

        monkeypatch.setattr(v1_mod, "HAVE_MEGATRON_FSDP", True)
        with pytest.raises(ValueError, match="mlp_fc1_act"):
            v1_mod.FullyShardedDataParallelV1(cfg, ddp_cfg, dummy_mod)

        monkeypatch.setattr(v2_mod, "HAVE_MEGATRON_FSDP", True)
        with pytest.raises(ValueError, match="mlp_fc1_act"):
            v2_mod.FullyShardedDataParallelV2(
                cfg, ddp_cfg, dummy_mod, pg_collection=SimpleNamespace(dp_cp=object())
            )

        monkeypatch.setattr(tfsdp_mod, "HAVE_FSDP", True)
        with pytest.raises(ValueError, match="mlp_fc1_act"):
            tfsdp_mod.TorchFullyShardedDataParallel(cfg, ddp_cfg, dummy_mod)

        plain_cfg = TransformerConfig(
            **_base_dense_config_kwargs(recompute_granularity=None, recompute_modules=None)
        )
        dummy_mod.recompute_mlp_fc1_act = True
        with pytest.raises(ValueError, match="mlp_fc1_act"):
            v1_mod.FullyShardedDataParallelV1(plain_cfg, ddp_cfg, dummy_mod)
        with pytest.raises(ValueError, match="mlp_fc1_act"):
            v2_mod.FullyShardedDataParallelV2(
                plain_cfg, ddp_cfg, dummy_mod, pg_collection=SimpleNamespace(dp_cp=object())
            )
        with pytest.raises(ValueError, match="mlp_fc1_act"):
            tfsdp_mod.TorchFullyShardedDataParallel(plain_cfg, ddp_cfg, dummy_mod)

    def test_hybrid_root_vs_local_guards(self):
        from megatron.core.models.hybrid.fine_grained_callables import validate_overlap_schedule
        from megatron.core.models.hybrid.hybrid_block import HybridStack

        # 1. validate_overlap_schedule handles all four isolated branches (including stubs
        # without decoder.layers, matching tests/unit_tests/a2a_overlap/test_hybrid_schedule_plan.py).
        root_ov = TransformerConfig(
            **_base_dense_config_kwargs(
                recompute_granularity=None,
                recompute_modules=None,
                overlap_moe_expert_parallel_comm=True,
                expert_model_parallel_size=2,
                num_moe_experts=4,
                moe_grouped_gemm=True,
                moe_token_dispatcher_type="alltoall",
            )
        )
        local_fc1 = TransformerConfig(**_base_dense_config_kwargs())

        def _make_overlap_stub(cfg, *, layer_configs=(), layers=None):
            dec_fields = dict(
                layer_config_list=list(layer_configs),
                cp_group=SimpleNamespace(size=lambda: 1),
                boundary_layout="contiguous",
                required_cp_layouts=frozenset(("contiguous",)),
                _has_linear_layer_with_chunkwise_cp=False,
            )
            if layers is not None:
                dec_fields["layers"] = list(layers)
            return SimpleNamespace(
                config=cfg, _has_custom_layers=False, decoder=SimpleNamespace(**dec_fields)
            )

        # 1a. Neither root, layer_config_list, nor layers enabled (and no decoder.layers attr).
        validate_overlap_schedule(_make_overlap_stub(root_ov))

        # 1b. Only root config hits (no decoder.layers attr).
        root_only_fc1 = SimpleNamespace(
            cuda_graph_impl="none",
            enable_mhc_connections=False,
            moe_shortcut_connection=False,
            wide_residual=None,
            recompute_granularity="selective",
            recompute_modules=["mlp_fc1_act"],
            dynamic_context_parallel=False,
        )
        with pytest.raises(ValueError, match="mlp_fc1_act"):
            validate_overlap_schedule(_make_overlap_stub(root_only_fc1))

        # 1c. Only layer-local config hits (root None, no decoder.layers attr).
        with pytest.raises(ValueError, match="mlp_fc1_act"):
            validate_overlap_schedule(_make_overlap_stub(root_ov, layer_configs=[local_fc1]))

        # 1d. Only constructed module flag hits (root None, layer_config_list=[]).
        with pytest.raises(ValueError, match="mlp_fc1_act"):
            validate_overlap_schedule(
                _make_overlap_stub(
                    root_ov,
                    layers=[SimpleNamespace(mlp=SimpleNamespace(recompute_mlp_fc1_act=True))],
                )
            )

        # 2. HybridStack._validate_hybrid_mlp_fc1_act_recompute rejects root delayed FP8, mxfp8, mHC, overlap.
        for root_overrides, expected_re in (
            ({"fp8": "hybrid", "fp8_recipe": "delayed"}, "Delayed scaling"),
            ({"fp8": "hybrid", "fp8_recipe": "mxfp8"}, "tensorwise.*blockwise"),
            ({"enable_mhc_connections": True}, "enable_mhc_connections"),
            ({"cuda_graph_impl": "local"}, "cuda_graph_impl"),
            (
                {"fine_grained_activation_offloading": True, "offload_modules": ["attn_norm"]},
                "offloading",
            ),
        ):
            root_cfg = TransformerConfig(
                **_base_dense_config_kwargs(
                    recompute_granularity=None, recompute_modules=None, **root_overrides
                )
            )
            fake_stack = SimpleNamespace(
                config=root_cfg,
                layer_config_list=[local_fc1],
                layers=[SimpleNamespace(mlp=SimpleNamespace(recompute_mlp_fc1_act=True))],
            )
            with pytest.raises(ValueError, match=expected_re):
                HybridStack._validate_hybrid_mlp_fc1_act_recompute(fake_stack)

    def test_grad_parity_helper_catches_zeroed_grad(self):
        # Negative check on parity helper: zeroed gradient must fail loudly.
        a = torch.randn(4, 4)
        with pytest.raises(AssertionError, match="vanished"):
            _assert_tensor_parity(
                torch.zeros_like(a), a, name="zero_grad", rel_l2_tol=1e-3, atol=1e-3, rtol=1e-3
            )

    def test_mlp_forward_cpu_checkpoint_routing_and_bypasses(self, monkeypatch):
        """Exercise standalone vs manager routing and bypasses including active recompute context."""
        from megatron.core import tensor_parallel as tp_mod

        events = []

        class _FakeCkpt:
            def __init__(self, ckpt_manager=None, **kwargs):
                self.ckpt_manager = ckpt_manager
                events.append(("init", ckpt_manager is not None))

            def checkpoint(self, fn, *args):
                events.append(("checkpoint",))
                return fn(*args)

            def discard_output_and_register_recompute(self, out):
                events.append(("discard",))

        monkeypatch.setattr(tp_mod, "CheckpointWithoutOutput", _FakeCkpt)

        class _DummyLinear(torch.nn.Module):
            def __init__(self, fn):
                super().__init__()
                self._fn = fn

            def forward(self, inp):
                return self._fn(inp), None

        mlp = object.__new__(MLP)
        torch.nn.Module.__init__(mlp)
        mlp.config = SimpleNamespace(
            use_te_activation_func=False,
            bias_activation_fusion=False,
            gated_linear_unit=False,
            activation_func=torch.nn.functional.silu,
            activation_func_tanh_clamp_scale=None,
            activation_func_clamp_value=None,
            glu_linear_offset=0.0,
            use_fused_weighted_squared_relu=False,
        )
        mlp.recompute_mlp_fc1_act = True
        mlp._active_ckpt_manager = None
        mlp.activation_func = torch.nn.functional.silu
        mlp.training = True
        mlp.linear_fc1 = _DummyLinear(lambda t: t * 2.0)
        mlp.linear_fc2 = _DummyLinear(lambda t: t + 1.0)

        x = torch.randn(4, 8, requires_grad=True)
        out, bias = mlp(x)
        assert bias is None and out.shape == x.shape
        assert events == [("init", False), ("checkpoint",), ("discard",)]

        # With an active manager, MLP.forward_interface transfers call-local manager ownership
        # before hooks run, whereas a direct mlp(x) call stays standalone.
        from megatron.core.transformer.layer_interface import AuxInputs

        events.clear()
        mlp._active_ckpt_manager = object()
        out2, _ = mlp.forward_interface(x, AuxInputs())
        assert out2.shape == x.shape
        assert mlp._active_ckpt_manager is None
        assert events == [("init", True), ("checkpoint",)]

        # A direct mlp(x) call without ckpt_manager stays standalone (pre-hook re-entry safety).
        events.clear()
        mlp._active_ckpt_manager = object()
        out3, _ = mlp(x)
        assert out3.shape == x.shape
        assert events == [("init", False), ("checkpoint",), ("discard",)]
        mlp._active_ckpt_manager = None

        # Eval mode, no_grad, frozen input, and outer activation_recompute_context must bypass.
        events.clear()
        mlp.training = False
        mlp(x)
        assert events == []

        mlp.training = True
        with torch.no_grad():
            mlp(x)
        assert events == []

        mlp(torch.randn(4, 8, requires_grad=False))
        assert events == []

        with activation_recompute_context():
            mlp(x)
        assert events == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestMlpFc1ActRecomputeCUDAExecution:
    """Single-GPU (world_size=1) CUDA parity, autocast, lifecycle, Hybrid, LoRA, and FP8 tests."""

    @staticmethod
    def _build_layer(
        recompute_modules,
        *,
        unfused_norms: bool = False,
        fp8_recipe: str | None = None,
        local_impl: bool = False,
        seed: int = 123,
        config_overrides: dict | None = None,
        custom_pre_mlp_ln=None,
    ):
        from megatron.core.models.gpt.gpt_layer_specs import (
            get_gpt_layer_local_spec,
            get_gpt_layer_with_transformer_engine_spec,
        )
        from megatron.core.process_groups_config import ProcessGroupCollection
        from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
        from megatron.core.transformer.spec_utils import build_module

        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        model_parallel_cuda_manual_seed(seed)

        extra = {}
        if recompute_modules:
            extra.update(recompute_granularity="selective", recompute_modules=recompute_modules)
        else:
            extra.update(recompute_granularity=None, recompute_modules=None)
        if fp8_recipe is not None:
            extra.update(
                fp8="hybrid",
                fp8_recipe=fp8_recipe,
                fp8_amax_history_len=4,
                fp8_amax_compute_algo="max",
            )
        if local_impl:
            extra.update(transformer_impl="local")
        if config_overrides:
            extra.update(config_overrides)

        cfg = TransformerConfig(**_base_dense_config_kwargs(**extra))
        if local_impl:
            spec = get_gpt_layer_local_spec()
        else:
            spec = get_gpt_layer_with_transformer_engine_spec()
            if unfused_norms:
                from megatron.core.extensions.transformer_engine import (
                    TEColumnParallelLinear,
                    TENorm,
                )

                spec.submodules.pre_mlp_layernorm = TENorm
                orig_mlp_submodules = spec.submodules.mlp.keywords["submodules"]
                spec.submodules.mlp = partial(
                    spec.submodules.mlp.func,
                    submodules=MLPSubmodules(
                        linear_fc1=TEColumnParallelLinear,
                        linear_fc2=orig_mlp_submodules.linear_fc2,
                        activation_func=orig_mlp_submodules.activation_func,
                    ),
                )
                spec.submodules.input_layernorm = TENorm
                spec.submodules.self_attention.submodules.linear_qkv = TEColumnParallelLinear

        if custom_pre_mlp_ln is not None:
            spec.submodules.pre_mlp_layernorm = custom_pre_mlp_ln

        pg = ProcessGroupCollection.use_mpu_process_groups()
        dtype = cfg.params_dtype
        layer = build_module(spec, config=cfg, layer_number=1, pg_collection=pg).cuda().to(dtype)
        return cfg, layer

    @staticmethod
    def _attach_counters(layer):
        counts = {"pre_mlp_ln": 0, "fc1": 0, "fc2": 0}
        order: list[str] = []
        orig_ln = layer.pre_mlp_layernorm.forward
        orig_fc1 = layer.mlp.linear_fc1.forward
        orig_fc2 = layer.mlp.linear_fc2.forward

        def _wrap(fn, key):
            def _wrapped(*a, **kw):
                counts[key] += 1
                order.append(key)
                return fn(*a, **kw)

            return _wrapped

        layer.pre_mlp_layernorm.forward = _wrap(orig_ln, "pre_mlp_ln")
        layer.mlp.linear_fc1.forward = _wrap(orig_fc1, "fc1")
        layer.mlp.linear_fc2.forward = _wrap(orig_fc2, "fc2")
        return counts, order

    def test_bf16_parity_storage_release_and_activation_variants(self):
        """Verify strict parity, genuine storage release (nbytes==0), fused+LN, and non-GLU/bias."""
        from tests.unit_tests.test_utilities import Utils

        Utils.initialize_model_parallel(1, 1)
        try:
            torch.manual_seed(77)
            x = torch.randn(64, 2, 256, device="cuda", dtype=torch.bfloat16) * 0.25
            dy = torch.randn(64, 2, 256, device="cuda", dtype=torch.bfloat16)
            mask = torch.ones((2, 1, 64, 64), dtype=torch.bool, device="cuda").triu(1)

            cases = (
                (False, ["mlp_fc1_act"], 1, {}),
                (False, ["layernorm", "mlp_fc1_act"], 1, {}),
                (True, ["mlp_fc1_act"], 1, {}),
                (True, ["layernorm", "mlp_fc1_act"], 2, {}),
                (
                    False,
                    ["mlp_fc1_act"],
                    1,
                    {
                        "gated_linear_unit": False,
                        "activation_func": torch.nn.functional.gelu,
                        "add_bias_linear": True,
                        "bias_activation_fusion": False,
                    },
                ),
            )
            for unfused, mods, exp_ln, cfg_ov in cases:
                _, lyr_ref = self._build_layer(
                    None, unfused_norms=unfused, seed=202, config_overrides=cfg_ov
                )
                _, lyr_rec = self._build_layer(
                    mods, unfused_norms=unfused, seed=202, config_overrides=cfg_ov
                )
                assert lyr_ref.mlp.recompute_mlp_fc1_act is False
                assert lyr_rec.mlp.recompute_mlp_fc1_act is True
                assert list(lyr_ref.state_dict().keys()) == list(lyr_rec.state_dict().keys())
                # Verify sharded_state_dict keys AND expanded leaf ShardedTensor metadata
                # (expanding SwiGLU ShardedTensorFactory into its real W/V ShardedTensors).
                from megatron.core.dist_checkpointing.mapping import (
                    ShardedTensor,
                    ShardedTensorFactory,
                    apply_factories,
                )

                sd_ref = lyr_ref.mlp.sharded_state_dict()
                sd_rec = lyr_rec.mlp.sharded_state_dict()
                assert set(sd_ref.keys()) == set(sd_rec.keys())
                has_factory = any(isinstance(v, ShardedTensorFactory) for v in sd_ref.values())
                if lyr_ref.config.gated_linear_unit:
                    assert has_factory, "Expected SwiGLU ShardedTensorFactory for gated MLP"
                apply_factories(sd_ref)
                apply_factories(sd_rec)

                def _assert_sharded_tree_equal(a, b, path=""):
                    assert type(a) is type(b), f"type mismatch at {path}: {type(a)} vs {type(b)}"
                    if isinstance(a, dict):
                        assert set(a.keys()) == set(b.keys())
                        for sub_k in a:
                            _assert_sharded_tree_equal(a[sub_k], b[sub_k], f"{path}.{sub_k}")
                    elif isinstance(a, (list, tuple)):
                        assert len(a) == len(b)
                        for idx, (va, vb) in enumerate(zip(a, b)):
                            _assert_sharded_tree_equal(va, vb, f"{path}[{idx}]")
                    elif isinstance(a, ShardedTensor):
                        for attr in ("key", "global_shape", "global_offset", "replica_id", "dtype"):
                            assert getattr(a, attr) == getattr(b, attr), (
                                f"ShardedTensor {path}.{attr} mismatch: "
                                f"{getattr(a, attr)} vs {getattr(b, attr)}"
                            )

                _assert_sharded_tree_equal(sd_ref, sd_rec, "mlp")
                lyr_rec.load_state_dict(lyr_ref.state_dict())

                c_ref, _ = self._attach_counters(lyr_ref)
                c_rec, order_rec = self._attach_counters(lyr_rec)

                # Capture intermediate_parallel storage nbytes during & after forward.
                captured: list[torch.Tensor] = []

                def _capture_fc2_in(_mod, inputs):
                    captured.append(inputs[0].detach())

                h = lyr_rec.mlp.linear_fc2.register_forward_pre_hook(_capture_fc2_in)
                try:
                    x_ref = x.detach().clone().requires_grad_(True)
                    x_rec = x.detach().clone().requires_grad_(True)

                    out_ref, _ = lyr_ref(x_ref, attention_mask=mask)
                    out_ref.backward(dy)

                    out_rec, _ = lyr_rec(x_rec, attention_mask=mask)
                    assert len(captured) == 1
                    # Genuine storage release immediately after forward returns!
                    assert (
                        captured[0].untyped_storage().nbytes() == 0
                    ), f"Expected discarded fc1+act storage after forward for {mods}"
                    out_rec.backward(dy)
                    # Storage restored during backward rebuild!
                    assert captured[0].untyped_storage().nbytes() > 0
                finally:
                    h.remove()

                assert c_ref == {"pre_mlp_ln": 1, "fc1": 1, "fc2": 1}
                assert c_rec == {"pre_mlp_ln": exp_ln, "fc1": 2, "fc2": 1}
                if unfused and "layernorm" in mods:
                    # Forward: pre_mlp_ln, fc1, fc2 -> Backward rebuild: pre_mlp_ln BEFORE fc1!
                    assert order_rec == ["pre_mlp_ln", "fc1", "fc2", "pre_mlp_ln", "fc1"]

                _assert_module_grad_parity(
                    lyr_ref,
                    lyr_rec,
                    out_ref=out_ref,
                    out_rec=out_rec,
                    x_ref=x_ref,
                    x_rec=x_rec,
                    rel_l2_tol=5e-3,
                    atol=5e-3,
                    rtol=5e-3,
                    label=f"bf16({mods}, unfused={unfused})",
                )
        finally:
            Utils.destroy_model_parallel()

    def test_forward_only_cuda_autocast_parity(self):
        """P0-1 regression: FP32 weights, forward inside BF16 autocast, backward outside autocast."""
        from tests.unit_tests.test_utilities import Utils

        Utils.initialize_model_parallel(1, 1)
        try:
            ov = {
                "bf16": False,
                "params_dtype": torch.float32,
                "enable_autocast": True,
                "autocast_dtype": torch.bfloat16,
                "add_bias_linear": False,
                "bias_activation_fusion": False,
                "gated_linear_unit": False,
                "activation_func": torch.nn.functional.relu,
            }
            _, lyr_ref = self._build_layer(None, local_impl=True, seed=511, config_overrides=ov)
            _, lyr_rec = self._build_layer(
                ["layernorm", "mlp_fc1_act"], local_impl=True, seed=511, config_overrides=ov
            )
            lyr_rec.load_state_dict(lyr_ref.state_dict())
            c_rec, _ = self._attach_counters(lyr_rec)

            torch.manual_seed(91)
            x = torch.randn(32, 2, 256, device="cuda", dtype=torch.float32) * 0.25
            mask = torch.ones((2, 1, 32, 32), dtype=torch.bool, device="cuda").triu(1)
            x_ref = x.detach().clone().requires_grad_(True)
            x_rec = x.detach().clone().requires_grad_(True)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                out_ref, _ = lyr_ref(x_ref, attention_mask=mask)
                out_rec, _ = lyr_rec(x_rec, attention_mask=mask)

            # Backward strictly OUTSIDE autocast (mirrors pipeline schedule forward-only autocast).
            assert not torch.is_autocast_enabled("cuda")
            dy = torch.randn_like(out_ref)
            out_ref.backward(dy)
            out_rec.backward(dy)

            assert c_rec == {"pre_mlp_ln": 2, "fc1": 2, "fc2": 1}
            _assert_module_grad_parity(
                lyr_ref,
                lyr_rec,
                out_ref=out_ref,
                out_rec=out_rec,
                x_ref=x_ref,
                x_rec=x_rec,
                rel_l2_tol=5e-3,
                atol=5e-3,
                rtol=5e-3,
                label="forward_only_autocast",
            )

            # Metadata mismatch guard in _RecomputeRegion._share_rebuilt_storages must raise.
            call_idx = [0]

            def _dtype_drifting_fn(inp):
                call_idx[0] += 1
                return inp.to(torch.bfloat16) if call_idx[0] == 1 else inp.to(torch.float32)

            x_m = torch.randn(4, 8, device="cuda", requires_grad=True)
            ckpt = CheckpointWithoutOutput()
            y_m = ckpt.checkpoint(_dtype_drifting_fn, x_m)
            z_m = y_m.float().sum()
            ckpt.discard_output_and_register_recompute(y_m)
            with pytest.raises(RuntimeError, match="metadata does not match"):
                z_m.backward()

            # Atomic validation: Tensor -> None drift in slot 1 must raise AND leave slot 0
            # untouched (not half-repointed before the mismatch is detected).
            pair_call = [0]

            def _pair_drifting_fn(inp):
                pair_call[0] += 1
                a = inp * 2.0
                b = inp + 1.0 if pair_call[0] == 1 else None
                return a, b

            x_p = torch.randn(4, 8, device="cuda", requires_grad=True)
            ckpt_p = CheckpointWithoutOutput()
            y_a, y_b = ckpt_p.checkpoint(_pair_drifting_fn, x_p)
            loss_p = y_a.sum() + y_b.sum()
            ckpt_p.discard_output_and_register_recompute(y_a)
            assert y_a.untyped_storage().nbytes() == 0
            with pytest.raises(RuntimeError, match="was a Tensor during forward"):
                loss_p.backward()
            assert y_a.untyped_storage().nbytes() == 0

            # Shared-storage views (e.g. torch.split): Phase 2 must re-point the shared storage
            # only once while preserving exact gradients across all views.
            from megatron.core.activation_policy.recompute import checkpointing as ckpt_mod

            orig_get_share = ckpt_mod._get_share_storage
            share_calls = [0]

            def _counting_get_share():
                real_share = orig_get_share()

                def _wrapped(dst, src):
                    share_calls[0] += 1
                    return real_share(dst, src)

                return _wrapped

            ckpt_mod._get_share_storage = _counting_get_share
            try:
                x_sp = torch.randn(4, 12, device="cuda", requires_grad=True)
                ckpt_sp = CheckpointWithoutOutput()
                v1, v2, v3 = ckpt_sp.checkpoint(lambda inp: torch.split(inp * 3.0, 4, dim=-1), x_sp)
                loss_sp = (v1 * 1.0).sum() + (v2 * 2.0).sum() + (v3 * 3.0).sum()
                ckpt_sp.discard_output_and_register_recompute(v1)
                loss_sp.backward()
                assert (
                    share_calls[0] == 1
                ), f"Expected shared storage to be re-pointed once, got {share_calls[0]}"
                expected_grad = x_sp.new_tensor([3.0, 6.0, 9.0]).repeat_interleave(4)
                torch.testing.assert_close(x_sp.grad, expected_grad.expand_as(x_sp), rtol=0, atol=0)
            finally:
                ckpt_mod._get_share_storage = orig_get_share
        finally:
            Utils.destroy_model_parallel()

    def test_mixed_training_modes_tuple_residual_frozen_input_nested_and_exception(self):
        """P0-2, P1-1, P1-2, A5, A7 regressions on unfused 'layernorm + mlp_fc1_act'."""
        from tests.unit_tests.test_utilities import Utils

        Utils.initialize_model_parallel(1, 1)
        try:
            torch.manual_seed(77)
            x = torch.randn(32, 2, 256, device="cuda", dtype=torch.bfloat16) * 0.25
            dy = torch.randn(32, 2, 256, device="cuda", dtype=torch.bfloat16)
            mask = torch.ones((2, 1, 32, 32), dtype=torch.bool, device="cuda").triu(1)

            # 1. All 4 (layer.training, mlp.training) combinations, especially (eval, train)!
            for lyr_train, mlp_train, exp_fc1 in (
                (True, True, 2),
                (True, False, 1),
                (False, True, 2),
                (False, False, 1),
            ):
                _, lyr_ref = self._build_layer(None, unfused_norms=True, seed=601)
                _, lyr_rec = self._build_layer(
                    ["layernorm", "mlp_fc1_act"], unfused_norms=True, seed=601
                )
                lyr_rec.load_state_dict(lyr_ref.state_dict())
                for lyr in (lyr_ref, lyr_rec):
                    lyr.train(lyr_train)
                    lyr.mlp.train(mlp_train)
                c_rec, order_rec = self._attach_counters(lyr_rec)

                x_ref = x.detach().clone().requires_grad_(True)
                x_rec = x.detach().clone().requires_grad_(True)
                out_ref, _ = lyr_ref(x_ref, attention_mask=mask)
                out_ref.backward(dy)
                out_rec, _ = lyr_rec(x_rec, attention_mask=mask)
                out_rec.backward(dy)

                assert c_rec == {"pre_mlp_ln": 2, "fc1": exp_fc1, "fc2": 1}
                if exp_fc1 == 2:
                    assert order_rec == ["pre_mlp_ln", "fc1", "fc2", "pre_mlp_ln", "fc1"]
                _assert_module_grad_parity(
                    lyr_ref,
                    lyr_rec,
                    out_ref=out_ref,
                    out_rec=out_rec,
                    x_ref=x_ref,
                    x_rec=x_rec,
                    rel_l2_tol=5e-3,
                    atol=5e-3,
                    rtol=5e-3,
                    label=f"mode({lyr_train},{mlp_train})",
                )

            # 2. Tuple-returning pre_mlp_layernorm: alias & non-alias cloned residual across
            # ALL 4 (layer.training, mlp.training) modes AND both normal & outer replay paths!
            from megatron.core import tensor_parallel

            for clone_residual in (False, True):

                class _TupleNorm(torch.nn.Module):
                    def __init__(self, config, hidden_size, eps=1e-5, **kwargs):
                        super().__init__()
                        self.ln = torch.nn.LayerNorm(hidden_size, eps=eps)
                        self._clone = clone_residual

                    def forward(self, inp):
                        res = inp.clone() if self._clone else inp
                        return self.ln(inp), res

                for lyr_train, mlp_train in (
                    (True, True),
                    (True, False),
                    (False, True),
                    (False, False),
                ):
                    for outer_replay in (False, True):
                        _, lyr_tref = self._build_layer(
                            None, unfused_norms=True, seed=602, custom_pre_mlp_ln=_TupleNorm
                        )
                        _, lyr_trec = self._build_layer(
                            ["layernorm", "mlp_fc1_act"],
                            unfused_norms=True,
                            seed=602,
                            custom_pre_mlp_ln=_TupleNorm,
                        )
                        lyr_tref._pre_mlp_layernorm_returns_residual = True
                        lyr_trec._pre_mlp_layernorm_returns_residual = True
                        lyr_trec.load_state_dict(lyr_tref.state_dict())
                        for lyr in (lyr_tref, lyr_trec):
                            lyr.train(lyr_train)
                            lyr.mlp.train(mlp_train)

                        c_trec, order_trec = self._attach_counters(lyr_trec)

                        # Instrument mlp_bda to verify residual storage is live at BDA read time!
                        bda_residual_nbytes: list[int] = []
                        orig_mlp_bda = lyr_trec.mlp_bda

                        def _checked_mlp_bda(training, fused, _orig=orig_mlp_bda):
                            fn = _orig(training, fused)

                            def _wrapped_bda(x_with_bias, residual, prob):
                                bda_residual_nbytes.append(residual.untyped_storage().nbytes())
                                return fn(x_with_bias, residual, prob)

                            return _wrapped_bda

                        lyr_trec.mlp_bda = _checked_mlp_bda

                        x_ref = x.detach().clone().requires_grad_(True)
                        x_rec = x.detach().clone().requires_grad_(True)
                        if outer_replay:
                            out_ref, _ = tensor_parallel.checkpoint(
                                lambda inp: lyr_tref(inp, attention_mask=mask), False, x_ref
                            )
                            out_rec, _ = tensor_parallel.checkpoint(
                                lambda inp: lyr_trec(inp, attention_mask=mask), False, x_rec
                            )
                        else:
                            out_ref, _ = lyr_tref(x_ref, attention_mask=mask)
                            out_rec, _ = lyr_trec(x_rec, attention_mask=mask)
                        out_ref.backward(dy)
                        out_rec.backward(dy)

                        assert len(bda_residual_nbytes) >= (2 if outer_replay else 1)
                        assert all(nb > 0 for nb in bda_residual_nbytes), (
                            f"Residual storage released before BDA! "
                            f"clone={clone_residual}, mode=({lyr_train},{mlp_train}), "
                            f"outer_replay={outer_replay}, nbytes={bda_residual_nbytes}"
                        )
                        if outer_replay:
                            # Outer whole-layer checkpoint must not trigger inner FC1 replay (fc1=2).
                            assert c_trec["fc1"] == 2 and c_trec["fc2"] == 2
                        else:
                            exp_fc1 = 2 if mlp_train else 1
                            assert c_trec == {"pre_mlp_ln": 2, "fc1": exp_fc1, "fc2": 1}
                            if exp_fc1 == 2:
                                assert order_trec == [
                                    "pre_mlp_ln",
                                    "fc1",
                                    "fc2",
                                    "pre_mlp_ln",
                                    "fc1",
                                ]
                        _assert_module_grad_parity(
                            lyr_tref,
                            lyr_trec,
                            out_ref=out_ref,
                            out_rec=out_rec,
                            x_ref=x_ref,
                            x_rec=x_rec,
                            rel_l2_tol=5e-3,
                            atol=5e-3,
                            rtol=5e-3,
                            label=(
                                f"tuple_ln(clone={clone_residual},"
                                f"mode=({lyr_train},{mlp_train}),replay={outer_replay})"
                            ),
                        )

            # 3. Frozen input with trainable pre_mlp_layernorm + MLP AND frozen pre_mlp_layernorm + MLP.
            for train_pre_ln in (True, False):
                _, lyr_fref = self._build_layer(None, unfused_norms=True, seed=603)
                _, lyr_frec = self._build_layer(
                    ["layernorm", "mlp_fc1_act"], unfused_norms=True, seed=603
                )
                lyr_frec.load_state_dict(lyr_fref.state_dict())
                for lyr in (lyr_fref, lyr_frec):
                    for n, p in lyr.named_parameters():
                        is_target = n.startswith("mlp.") or (
                            train_pre_ln and n.startswith("pre_mlp_layernorm.")
                        )
                        p.requires_grad_(is_target)
                x_frozen = x.detach().clone().requires_grad_(False)
                out_ref, _ = lyr_fref(x_frozen, attention_mask=mask)
                out_ref.backward(dy)
                out_rec, _ = lyr_frec(x_frozen, attention_mask=mask)
                out_rec.backward(dy)
                _assert_module_grad_parity(
                    lyr_fref,
                    lyr_frec,
                    out_ref=out_ref,
                    out_rec=out_rec,
                    rel_l2_tol=5e-3,
                    atol=5e-3,
                    rtol=5e-3,
                    label=f"frozen_in(train_ln={train_pre_ln})",
                )

            # 4a. Nested re-entrant whole-layer forward (grad-enabled) & caught inner exception!
            _, lyr_ex_ref = self._build_layer(None, unfused_norms=True, seed=604)
            _, lyr_ex = self._build_layer(
                ["layernorm", "mlp_fc1_act"], unfused_norms=True, seed=604
            )
            lyr_ex.load_state_dict(lyr_ex_ref.state_dict())
            nested_ran = [False]

            def _nested_layer_hook(_mod, inputs):
                if not nested_ran[0]:
                    nested_ran[0] = True
                    # Re-enter full layer (creating an inner manager while outer manager is active).
                    inner_out, _ = lyr_ex(
                        x.detach().clone().requires_grad_(True), attention_mask=mask
                    )
                    inner_out.sum().backward()

            h_nest = lyr_ex.mlp.register_forward_pre_hook(_nested_layer_hook)
            try:
                out_n, _ = lyr_ex(x.detach().clone().requires_grad_(True), attention_mask=mask)
                out_n.backward(dy)
            finally:
                h_nest.remove()
            assert nested_ran[0]
            assert lyr_ex._active_mlp_recompute_manager is None
            assert lyr_ex.mlp._active_ckpt_manager is None
            assert lyr_ex.pre_mlp_norm_checkpoint is None

            # 4b. Caught inner exception during re-entrant layer call must NOT clobber outer
            # pre_mlp_norm_checkpoint; outer forward + backward must match eager baseline!
            lyr_ex.zero_grad(set_to_none=True)
            lyr_ex_ref.zero_grad(set_to_none=True)
            orig_fc2 = lyr_ex.mlp.linear_fc2.forward
            caught_inner = [False]

            def _inner_boom_hook(_mod, inputs):
                if not caught_inner[0]:
                    caught_inner[0] = True

                    def _inner_boom(*a, **kw):
                        raise RuntimeError("injected inner fc2 failure")

                    lyr_ex.mlp.linear_fc2.forward = _inner_boom
                    try:
                        with pytest.raises(RuntimeError, match="injected inner fc2 failure"):
                            lyr_ex(x.detach().clone().requires_grad_(True), attention_mask=mask)
                    finally:
                        lyr_ex.mlp.linear_fc2.forward = orig_fc2

            h_inner_boom = lyr_ex.mlp.register_forward_pre_hook(_inner_boom_hook)
            try:
                x_ref_c = x.detach().clone().requires_grad_(True)
                x_rec_c = x.detach().clone().requires_grad_(True)
                out_ref_c, _ = lyr_ex_ref(x_ref_c, attention_mask=mask)
                out_ref_c.backward(dy)
                out_rec_c, _ = lyr_ex(x_rec_c, attention_mask=mask)
                out_rec_c.backward(dy)
            finally:
                h_inner_boom.remove()
            assert caught_inner[0]
            assert lyr_ex._active_mlp_recompute_manager is None
            assert lyr_ex.mlp._active_ckpt_manager is None
            assert lyr_ex.pre_mlp_norm_checkpoint is None
            _assert_module_grad_parity(
                lyr_ex_ref,
                lyr_ex,
                out_ref=out_ref_c,
                out_rec=out_rec_c,
                x_ref=x_ref_c,
                x_rec=x_rec_c,
                rel_l2_tol=5e-3,
                atol=5e-3,
                rtol=5e-3,
                label="reentrant_caught_inner_exception",
            )

            # 4c. Direct standalone MLP re-entry inside MLP forward pre-hook, testing BOTH
            # independent backward orders (inner-first and outer-first)!
            for inner_backward_first in (True, False):
                lyr_ex.zero_grad(set_to_none=True)
                lyr_ex_ref.zero_grad(set_to_none=True)
                torch.manual_seed(700 + int(inner_backward_first))
                x_inner_base = torch.randn(32, 2, 256, device="cuda", dtype=torch.bfloat16) * 0.25
                dy_inner = torch.randn(32, 2, 256, device="cuda", dtype=torch.bfloat16)
                x_inner_rec = x_inner_base.detach().clone().requires_grad_(True)
                x_outer_rec = x.detach().clone().requires_grad_(True)
                inner_results: list[torch.Tensor] = []
                direct_entered = [False]

                def _direct_mlp_reentry_hook(_mod, inputs):
                    if not direct_entered[0]:
                        direct_entered[0] = True
                        # Directly invoke self.mlp(...) while outer TransformerLayer is active!
                        in_out, _ = lyr_ex.mlp(x_inner_rec)
                        inner_results.append(in_out)

                h_direct = lyr_ex.mlp.register_forward_pre_hook(_direct_mlp_reentry_hook)
                try:
                    out_outer_rec, _ = lyr_ex(x_outer_rec, attention_mask=mask)
                finally:
                    h_direct.remove()
                assert len(inner_results) == 1
                assert lyr_ex._active_mlp_recompute_manager is None
                assert lyr_ex.mlp._active_ckpt_manager is None

                if inner_backward_first:
                    inner_results[0].backward(dy_inner)
                    out_outer_rec.backward(dy)
                else:
                    out_outer_rec.backward(dy)
                    inner_results[0].backward(dy_inner)

                # Reference: run standalone MLP and full layer independently on eager lyr_ex_ref.
                x_inner_ref = x_inner_base.detach().clone().requires_grad_(True)
                x_outer_ref = x.detach().clone().requires_grad_(True)
                in_out_ref, _ = lyr_ex_ref.mlp(x_inner_ref)
                out_outer_ref, _ = lyr_ex_ref(x_outer_ref, attention_mask=mask)
                in_out_ref.backward(dy_inner)
                out_outer_ref.backward(dy)

                _assert_tensor_parity(
                    inner_results[0],
                    in_out_ref,
                    name=f"direct_mlp_reentry_inner_out(inner_first={inner_backward_first})",
                    rel_l2_tol=5e-3,
                    atol=5e-3,
                    rtol=5e-3,
                )
                _assert_tensor_parity(
                    x_inner_rec.grad,
                    x_inner_ref.grad,
                    name=f"direct_mlp_reentry_inner_dx(inner_first={inner_backward_first})",
                    rel_l2_tol=5e-3,
                    atol=5e-3,
                    rtol=5e-3,
                )
                _assert_module_grad_parity(
                    lyr_ex_ref,
                    lyr_ex,
                    out_ref=out_outer_ref,
                    out_rec=out_outer_rec,
                    x_ref=x_outer_ref,
                    x_rec=x_outer_rec,
                    rel_l2_tol=5e-3,
                    atol=5e-3,
                    rtol=5e-3,
                    label=f"direct_mlp_reentry(inner_first={inner_backward_first})",
                )

            # 4d. Top-level fault injection inside linear_fc2: cleanup leaves no dangling refs.
            def _boom(*a, **kw):
                raise RuntimeError("injected fc2 failure")

            lyr_ex.mlp.linear_fc2.forward = _boom
            with pytest.raises(RuntimeError, match="injected fc2 failure"):
                lyr_ex(x.detach().clone().requires_grad_(True), attention_mask=mask)
            lyr_ex.mlp.linear_fc2.forward = orig_fc2
            assert lyr_ex._active_mlp_recompute_manager is None
            assert lyr_ex.mlp._active_ckpt_manager is None
            assert lyr_ex.pre_mlp_norm_checkpoint is None
            # Next forward + backward must work cleanly.
            lyr_ex.zero_grad(set_to_none=True)
            out_ok, _ = lyr_ex(x.detach().clone().requires_grad_(True), attention_mask=mask)
            out_ok.backward(dy)
        finally:
            Utils.destroy_model_parallel()

    def test_real_lora_adapters_on_fc1_and_fc2_parity(self):
        """A6: Real apply_lora() adapters on linear_fc1 and linear_fc2 with frozen base weights."""
        from megatron.core.models.gpt.gpt_layer_specs import (
            get_gpt_layer_with_transformer_engine_spec,
        )
        from megatron.core.process_groups_config import ProcessGroupCollection
        from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
        from megatron.core.transformer.peft.wrappers import AdapterWrapper
        from megatron.core.transformer.transformer_block import TransformerBlock
        from megatron.training.peft import LoRAConfig
        from megatron.training.peft.transform import apply_lora
        from tests.unit_tests.test_utilities import Utils

        Utils.initialize_model_parallel(1, 1)
        try:
            pg = ProcessGroupCollection.use_mpu_process_groups()

            def _build_blk(mods):
                torch.manual_seed(707)
                torch.cuda.manual_seed(707)
                model_parallel_cuda_manual_seed(707)
                extra = (
                    dict(recompute_granularity="selective", recompute_modules=mods)
                    if mods
                    else dict(recompute_granularity=None, recompute_modules=None)
                )
                cfg = TransformerConfig(**_base_dense_config_kwargs(num_layers=1, **extra))
                spec = get_gpt_layer_with_transformer_engine_spec()
                return TransformerBlock(cfg, spec, pg_collection=pg).cuda().to(torch.bfloat16)

            blk_ref = _build_blk(None)
            blk_rec = _build_blk(["mlp_fc1_act"])
            lora_cfg = LoRAConfig(
                dim=4,
                lora_B_init_method="normal",
                target_modules=["layers.0.mlp.linear_fc1", "layers.0.mlp.linear_fc2"],
                canonical_mlp_projections=False,
            )
            apply_lora(blk_ref, lora_cfg, pg_collection=pg)
            apply_lora(blk_rec, lora_cfg, pg_collection=pg)
            blk_ref.cuda().to(torch.bfloat16)
            blk_rec.cuda().to(torch.bfloat16)
            blk_rec.load_state_dict(blk_ref.state_dict())

            assert isinstance(blk_rec.layers[0].mlp.linear_fc1, AdapterWrapper)
            assert isinstance(blk_rec.layers[0].mlp.linear_fc2, AdapterWrapper)
            c_rec, _ = self._attach_counters(blk_rec.layers[0])

            torch.manual_seed(808)
            x = torch.randn(32, 2, 256, device="cuda", dtype=torch.bfloat16) * 0.25
            dy = torch.randn(32, 2, 256, device="cuda", dtype=torch.bfloat16)
            mask = torch.ones((2, 1, 32, 32), dtype=torch.bool, device="cuda").triu(1)

            out_ref = blk_ref(x.detach().clone().requires_grad_(False), attention_mask=mask)
            out_ref.backward(dy)
            out_rec = blk_rec(x.detach().clone().requires_grad_(False), attention_mask=mask)
            out_rec.backward(dy)

            assert c_rec == {"pre_mlp_ln": 1, "fc1": 2, "fc2": 1}
            checked = _assert_module_grad_parity(
                blk_ref,
                blk_rec,
                out_ref=out_ref,
                out_rec=out_rec,
                rel_l2_tol=5e-3,
                atol=5e-3,
                rtol=5e-3,
                label="lora_fc1_fc2",
            )
            assert checked >= 4
        finally:
            Utils.destroy_model_parallel()

    def test_hybrid_stack_full_prefix_avoids_nested_fc1_replay(self):
        """P1-4 / B5: HybridStack root full prefix + local mlp_fc1_act gives fc1=2/fc2=2 inside full and fc1=2/fc2=1 outside."""
        import copy

        from megatron.core.models.hybrid.hybrid_block import HybridStack
        from megatron.core.models.hybrid.hybrid_layer_allocation import validate_segment_layers
        from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec
        from megatron.core.process_groups_config import ProcessGroupCollection
        from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
        from tests.unit_tests.test_utilities import Utils

        Utils.initialize_model_parallel(1, 1)
        try:
            pg = ProcessGroupCollection.use_mpu_process_groups()

            def _build_stack(enable_recompute: bool):
                torch.manual_seed(909)
                torch.cuda.manual_seed(909)
                model_parallel_cuda_manual_seed(909)
                root_extra = (
                    dict(
                        recompute_granularity="full",
                        recompute_method="block",
                        recompute_num_layers=1,
                        recompute_modules=None,
                    )
                    if enable_recompute
                    else dict(recompute_granularity=None, recompute_modules=None)
                )
                root_cfg = TransformerConfig(
                    **_base_dense_config_kwargs(num_layers=2, **root_extra)
                )
                layer_cfgs = validate_segment_layers("--", root_cfg)
                if enable_recompute:
                    layer_cfgs = [copy.copy(lc) for lc in layer_cfgs]
                    for lc in layer_cfgs:
                        lc.recompute_granularity = "selective"
                        lc.recompute_method = None
                        lc.recompute_num_layers = None
                        lc.recompute_modules = ["mlp_fc1_act"]
                return (
                    HybridStack(
                        config=root_cfg,
                        submodules=hybrid_stack_spec.submodules,
                        layer_config_list=layer_cfgs,
                        post_layer_norm=False,
                        post_process=False,
                        pg_collection=pg,
                    )
                    .cuda()
                    .to(torch.bfloat16)
                )

            stk_ref = _build_stack(False)
            stk_rec = _build_stack(True)
            stk_rec.load_state_dict(stk_ref.state_dict())

            c0, _ = self._attach_counters(stk_rec.layers[0])
            c1, _ = self._attach_counters(stk_rec.layers[1])

            torch.manual_seed(910)
            x = torch.randn(32, 2, 256, device="cuda", dtype=torch.bfloat16) * 0.25
            dy = torch.randn(32, 2, 256, device="cuda", dtype=torch.bfloat16)
            mask = torch.ones((2, 1, 32, 32), dtype=torch.bool, device="cuda").triu(1)

            x_ref = x.detach().clone().requires_grad_(True)
            x_rec = x.detach().clone().requires_grad_(True)
            out_ref = stk_ref(x_ref, attention_mask=mask)
            out_ref.backward(dy)
            out_rec = stk_rec(x_rec, attention_mask=mask)
            out_rec.backward(dy)

            # Layer 0 is covered by full prefix -> NO nested fc1=3 replay!
            assert c0["fc1"] == 2 and c0["fc2"] == 2
            # Layer 1 is outside full prefix -> selective mlp_fc1_act runs (fc1=2, fc2=1)!
            assert c1["fc1"] == 2 and c1["fc2"] == 1
            _assert_module_grad_parity(
                stk_ref,
                stk_rec,
                out_ref=out_ref,
                out_rec=out_rec,
                x_ref=x_ref,
                x_rec=x_rec,
                rel_l2_tol=5e-3,
                atol=5e-3,
                rtol=5e-3,
                label="hybrid_full_prefix_plus_fc1",
            )
        finally:
            Utils.destroy_model_parallel()

    @pytest.mark.parametrize("fp8_recipe", ["tensorwise", "blockwise"])
    @pytest.mark.parametrize("unfused_with_ln", [False, True])
    def test_fp8_multistep_training_parity_single_gpu(self, fp8_recipe, unfused_with_ln):
        """C1/C2: 3-step x 2-microbatch FP8 training verifying cache refresh & updated weights."""
        supported, reason = _check_fp8_recipe_support(fp8_recipe)
        if not supported:
            pytest.skip(f"FP8 {fp8_recipe} unsupported on this device: {reason}")

        from megatron.core.fp8_utils import get_fp8_context
        from tests.unit_tests.test_utilities import Utils

        Utils.initialize_model_parallel(1, 1)
        try:
            mods = ["layernorm", "mlp_fc1_act"] if unfused_with_ln else ["mlp_fc1_act"]
            cfg_n, lyr_n = self._build_layer(
                None, unfused_norms=unfused_with_ln, fp8_recipe=fp8_recipe, seed=404
            )
            cfg_r, lyr_r = self._build_layer(
                mods, unfused_norms=unfused_with_ln, fp8_recipe=fp8_recipe, seed=404
            )
            # Independent uncached reference: always re-quantizes fresh weights on every forward.
            cfg_nc, lyr_nc = self._build_layer(
                None,
                unfused_norms=unfused_with_ln,
                fp8_recipe=fp8_recipe,
                seed=404,
                config_overrides={"disable_parameter_transpose_cache": True},
            )
            assert lyr_n.mlp.recompute_mlp_fc1_act is False
            assert lyr_r.mlp.recompute_mlp_fc1_act is True
            assert getattr(lyr_r.mlp.linear_fc2, "save_original_input", False) is True
            lyr_r.load_state_dict(lyr_n.state_dict())
            lyr_nc.load_state_dict(lyr_n.state_dict())

            init_fc1_w = lyr_r.mlp.linear_fc1.weight.detach().clone()
            opt_n = torch.optim.SGD(lyr_n.parameters(), lr=5e-2)
            opt_r = torch.optim.SGD(lyr_r.parameters(), lr=5e-2)
            opt_nc = torch.optim.SGD(lyr_nc.parameters(), lr=5e-2)
            c_n, _ = self._attach_counters(lyr_n)
            c_r, _ = self._attach_counters(lyr_r)

            mask = torch.ones((2, 1, 64, 64), dtype=torch.bool, device="cuda").triu(1)
            exp_ln = 2 if unfused_with_ln else 1
            x_probe0 = None
            y_step0_r = None

            for step, scale in enumerate((0.2, 0.6, 0.35)):
                for k in c_n:
                    c_n[k] = 0
                    c_r[k] = 0
                opt_n.zero_grad(set_to_none=True)
                opt_r.zero_grad(set_to_none=True)
                opt_nc.zero_grad(set_to_none=True)

                # Mirror Megatron's training loop: refresh FP8 weight cache at step start.
                lyr_n.set_is_first_microbatch()
                lyr_r.set_is_first_microbatch()
                assert lyr_r.mlp.linear_fc1.is_first_microbatch is True
                assert lyr_r.mlp.linear_fc2.is_first_microbatch is True

                # Two microbatches per step: mb=0 refreshes cache; mb=1 reuses refreshed cache.
                for mb in range(2):
                    torch.manual_seed(88 + step * 10 + mb)
                    x = torch.randn(64, 2, 256, device="cuda", dtype=torch.bfloat16) * scale
                    dy = torch.randn(64, 2, 256, device="cuda", dtype=torch.bfloat16)
                    if step == 0 and mb == 0:
                        x_probe0 = x.detach().clone()

                    x_n = x.detach().clone().requires_grad_(True)
                    x_r = x.detach().clone().requires_grad_(True)
                    x_nc = x.detach().clone().requires_grad_(True)

                    with get_fp8_context(cfg_n, layer_no=0):
                        y_n, _ = lyr_n(x_n, attention_mask=mask)
                    y_n.backward(dy)

                    with get_fp8_context(cfg_r, layer_no=0):
                        y_r, _ = lyr_r(x_r, attention_mask=mask)
                    y_r.backward(dy)

                    with get_fp8_context(cfg_nc, layer_no=0):
                        y_nc, _ = lyr_nc(x_nc, attention_mask=mask)
                    y_nc.backward(dy)

                    if step == 0 and mb == 0:
                        y_step0_r = y_r.detach().clone()
                    # TE must consume is_first_microbatch on mb=0 so mb=1 uses cached FP8 weights.
                    assert lyr_r.mlp.linear_fc1.is_first_microbatch is False
                    assert lyr_r.mlp.linear_fc2.is_first_microbatch is False

                    _assert_tensor_parity(
                        y_r,
                        y_n,
                        name=f"fp8 out vs cached ({fp8_recipe}, step={step}, mb={mb})",
                        rel_l2_tol=1e-2,
                        atol=1e-2,
                        rtol=1e-2,
                    )
                    _assert_tensor_parity(
                        y_r,
                        y_nc,
                        name=f"fp8 out vs uncached ({fp8_recipe}, step={step}, mb={mb})",
                        rel_l2_tol=1e-2,
                        atol=1e-2,
                        rtol=1e-2,
                    )
                    _assert_tensor_parity(
                        x_r.grad,
                        x_nc.grad,
                        name=f"fp8 dx vs uncached ({fp8_recipe}, step={step}, mb={mb})",
                        rel_l2_tol=1e-2,
                        atol=1e-2,
                        rtol=1e-2,
                    )

                assert c_n == {"pre_mlp_ln": 2, "fc1": 2, "fc2": 2}
                assert c_r == {"pre_mlp_ln": 2 * exp_ln, "fc1": 4, "fc2": 2}
                _assert_module_grad_parity(
                    lyr_n,
                    lyr_r,
                    out_ref=y_n,
                    out_rec=y_r,
                    x_ref=x_n,
                    x_rec=x_r,
                    rel_l2_tol=1e-2,
                    atol=1e-2,
                    rtol=1e-2,
                    label=f"fp8_vs_cached({fp8_recipe}, unfused={unfused_with_ln}, step={step})",
                )
                _assert_module_grad_parity(
                    lyr_nc,
                    lyr_r,
                    out_ref=y_nc,
                    out_rec=y_r,
                    x_ref=x_nc,
                    x_rec=x_r,
                    rel_l2_tol=1e-2,
                    atol=1e-2,
                    rtol=1e-2,
                    label=f"fp8_vs_uncached({fp8_recipe}, unfused={unfused_with_ln}, step={step})",
                )
                opt_n.step()
                opt_r.step()
                opt_nc.step()
                for (n1, p1), (n2, p2), (n3, p3) in zip(
                    lyr_n.named_parameters(), lyr_r.named_parameters(), lyr_nc.named_parameters()
                ):
                    assert n1 == n2 == n3
                    _assert_tensor_parity(
                        p2.data,
                        p1.data,
                        name=f"fp8 weight vs cached {n1} step={step}",
                        rel_l2_tol=1e-2,
                        atol=1e-2,
                        rtol=1e-2,
                        require_nonzero_if_ref_nonzero=False,
                    )
                    _assert_tensor_parity(
                        p2.data,
                        p3.data,
                        name=f"fp8 weight vs uncached {n1} step={step}",
                        rel_l2_tol=1e-2,
                        atol=1e-2,
                        rtol=1e-2,
                        require_nonzero_if_ref_nonzero=False,
                    )

            # Prove weights actually updated and feed fresh FP8 quantization after set_is_first_microbatch().
            assert (lyr_r.mlp.linear_fc1.weight.detach() - init_fc1_w).float().norm().item() > 1e-3
            lyr_r.set_is_first_microbatch()
            with torch.no_grad():
                with get_fp8_context(cfg_r, layer_no=0):
                    y_probe_r, _ = lyr_r(x_probe0, attention_mask=mask)
                with get_fp8_context(cfg_nc, layer_no=0):
                    y_probe_nc, _ = lyr_nc(x_probe0, attention_mask=mask)
            assert (
                y_probe_r - y_step0_r
            ).float().norm().item() > 1e-3, (
                "FP8 output did not reflect updated weights after optimizer step"
            )
            _assert_tensor_parity(
                y_probe_r,
                y_probe_nc,
                name=f"fp8 post-update probe vs uncached ({fp8_recipe})",
                rel_l2_tol=1e-2,
                atol=1e-2,
                rtol=1e-2,
            )
        finally:
            Utils.destroy_model_parallel()

    def test_shared_expert_mlp_unaffected_and_non_mlp_dense_rejected(self):
        """SharedExpertMLP stays unaffected; non-MLP dense backend fails fast in TransformerLayer."""
        from megatron.core.models.gpt.gpt_layer_specs import (
            get_gpt_layer_with_transformer_engine_spec,
        )
        from megatron.core.process_groups_config import ProcessGroupCollection
        from megatron.core.transformer.spec_utils import build_module
        from tests.unit_tests.test_utilities import Utils

        Utils.initialize_model_parallel(1, 1)
        try:
            cfg = TransformerConfig(
                **_base_dense_config_kwargs(
                    num_moe_experts=4,
                    moe_ffn_hidden_size=256,
                    moe_shared_expert_intermediate_size=256,
                    moe_grouped_gemm=True,
                )
            )
            spec = get_gpt_layer_with_transformer_engine_spec(num_experts=4, moe_grouped_gemm=True)
            pg = ProcessGroupCollection.use_mpu_process_groups()
            moe = spec.submodules.mlp(config=cfg, layer_number=1, pg_collection=pg).cuda()
            assert moe.shared_experts.recompute_mlp_fc1_act is False

            # Non-MLP dense submodule must fail fast instead of silently skipping mlp_fc1_act.
            class _CustomDenseMLP(torch.nn.Module):
                def __init__(self, config, **kwargs):
                    super().__init__()
                    self.config = config
                    self.lin = torch.nn.Linear(config.hidden_size, config.hidden_size)

                def forward(self, x):
                    return self.lin(x), None

            dense_cfg = TransformerConfig(**_base_dense_config_kwargs())
            dense_spec = get_gpt_layer_with_transformer_engine_spec()
            dense_spec.submodules.mlp = _CustomDenseMLP
            with pytest.raises(ValueError, match="dense MLP modules"):
                build_module(dense_spec, config=dense_cfg, layer_number=1, pg_collection=pg)
        finally:
            Utils.destroy_model_parallel()


@pytest.mark.skipif(
    not torch.cuda.is_available() or int(os.environ.get("WORLD_SIZE", "1")) < 2,
    reason="Requires torchrun with WORLD_SIZE>=2 on CUDA",
)
class TestMlpFc1ActRecomputeDistributedExecution:
    """2-GPU distributed TP=2 (SP=True/False) and DDP overlap_grad_reduce parity tests."""

    @pytest.mark.parametrize("sequence_parallel", [False, True])
    @pytest.mark.parametrize("unfused_with_ln", [False, True])
    def test_tp2_parity_and_storage_release(self, sequence_parallel, unfused_with_ln):
        """B1/B2: TP=2 (SP=False and SP=True) parity, call counts, and storage release."""
        from megatron.core.models.gpt.gpt_layer_specs import (
            get_gpt_layer_with_transformer_engine_spec,
        )
        from megatron.core.process_groups_config import ProcessGroupCollection
        from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
        from megatron.core.transformer.spec_utils import build_module
        from tests.unit_tests.test_utilities import Utils

        Utils.initialize_model_parallel(
            tensor_model_parallel_size=2, pipeline_model_parallel_size=1
        )
        try:
            rank = torch.distributed.get_rank()
            pg = ProcessGroupCollection.use_mpu_process_groups()

            def _make(mods):
                torch.manual_seed(321 + rank)
                torch.cuda.manual_seed(321 + rank)
                model_parallel_cuda_manual_seed(321)
                extra = (
                    dict(recompute_granularity="selective", recompute_modules=mods)
                    if mods
                    else dict(recompute_granularity=None, recompute_modules=None)
                )
                cfg = TransformerConfig(
                    **_base_dense_config_kwargs(
                        tensor_model_parallel_size=2, sequence_parallel=sequence_parallel, **extra
                    )
                )
                spec = get_gpt_layer_with_transformer_engine_spec()
                if unfused_with_ln:
                    from megatron.core.extensions.transformer_engine import (
                        TEColumnParallelLinear,
                        TENorm,
                    )

                    spec.submodules.pre_mlp_layernorm = TENorm
                    orig_sub = spec.submodules.mlp.keywords["submodules"]
                    spec.submodules.mlp = partial(
                        spec.submodules.mlp.func,
                        submodules=MLPSubmodules(
                            linear_fc1=TEColumnParallelLinear,
                            linear_fc2=orig_sub.linear_fc2,
                            activation_func=orig_sub.activation_func,
                        ),
                    )
                    spec.submodules.input_layernorm = TENorm
                    spec.submodules.self_attention.submodules.linear_qkv = TEColumnParallelLinear
                return (
                    build_module(spec, config=cfg, layer_number=1, pg_collection=pg)
                    .cuda()
                    .to(torch.bfloat16)
                )

            mods = ["layernorm", "mlp_fc1_act"] if unfused_with_ln else ["mlp_fc1_act"]
            lyr_ref = _make(None)
            lyr_rec = _make(mods)
            lyr_rec.load_state_dict(lyr_ref.state_dict())

            c_rec, _ = TestMlpFc1ActRecomputeCUDAExecution._attach_counters(lyr_rec)
            captured: list[torch.Tensor] = []
            h = lyr_rec.mlp.linear_fc2.register_forward_pre_hook(
                lambda _m, inp: captured.append(inp[0].detach())
            )
            try:
                seq_len = 32 if sequence_parallel else 64
                torch.manual_seed(555 + (rank if sequence_parallel else 0))
                x = torch.randn(seq_len, 2, 256, device="cuda", dtype=torch.bfloat16) * 0.25
                dy = torch.randn(seq_len, 2, 256, device="cuda", dtype=torch.bfloat16)
                mask = torch.ones((2, 1, 64, 64), dtype=torch.bool, device="cuda").triu(1)

                x_ref = x.detach().clone().requires_grad_(True)
                x_rec = x.detach().clone().requires_grad_(True)
                out_ref, _ = lyr_ref(x_ref, attention_mask=mask)
                out_ref.backward(dy)

                out_rec, _ = lyr_rec(x_rec, attention_mask=mask)
                assert len(captured) == 1 and captured[0].untyped_storage().nbytes() == 0
                out_rec.backward(dy)
                assert captured[0].untyped_storage().nbytes() > 0
            finally:
                h.remove()

            exp_ln = 2 if unfused_with_ln else 1
            assert c_rec == {"pre_mlp_ln": exp_ln, "fc1": 2, "fc2": 1}
            _assert_module_grad_parity(
                lyr_ref,
                lyr_rec,
                out_ref=out_ref,
                out_rec=out_rec,
                x_ref=x_ref,
                x_rec=x_rec,
                rel_l2_tol=5e-3,
                atol=5e-3,
                rtol=5e-3,
                label=f"tp2(sp={sequence_parallel}, unfused={unfused_with_ln}, r={rank})",
            )
        finally:
            Utils.destroy_model_parallel()

    def test_dp2_ddp_overlap_grad_reduce_parity(self):
        """C7: Multi-batch DDP overlap_grad_reduce=True confirming backward-launched sync."""
        from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
        from tests.unit_tests.test_utilities import Utils

        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )
        try:
            rank = torch.distributed.get_rank()
            cfg_ref, lyr_ref = TestMlpFc1ActRecomputeCUDAExecution._build_layer(
                None, unfused_norms=True, seed=818
            )
            cfg_rec, lyr_rec = TestMlpFc1ActRecomputeCUDAExecution._build_layer(
                ["layernorm", "mlp_fc1_act"], unfused_norms=True, seed=818
            )
            lyr_rec.load_state_dict(lyr_ref.state_dict())
            c_rec, _ = TestMlpFc1ActRecomputeCUDAExecution._attach_counters(lyr_rec)

            ddp_cfg = DistributedDataParallelConfig(
                use_distributed_optimizer=False, overlap_grad_reduce=True, grad_reduce_in_fp32=True
            )
            ddp_ref = DistributedDataParallel(cfg_ref, ddp_cfg, lyr_ref)
            ddp_rec = DistributedDataParallel(cfg_rec, ddp_cfg, lyr_rec)
            mask = torch.ones((2, 1, 32, 32), dtype=torch.bool, device="cuda").triu(1)

            # Run 2 full batches x 2 microbatches:
            # - Batch 0 establishes golden_per_param_grad_ready_counts.
            # - Batch 1 runs with is_first_batch=False, proving async grad-reduce launches
            #   inside backward on the final microbatch BEFORE finish_grad_sync().
            for batch_idx in range(2):
                for k in c_rec:
                    c_rec[k] = 0
                ddp_ref.zero_grad_buffer()
                ddp_rec.zero_grad_buffer()

                if batch_idx == 0:
                    assert all(bg.is_first_batch for bg in ddp_rec.bucket_groups)
                else:
                    assert all(
                        (not bg.is_first_batch)
                        and len(bg.golden_per_param_grad_ready_counts) == len(bg.params)
                        for bg in ddp_rec.bucket_groups
                    )

                for mb in range(2):
                    torch.manual_seed(900 + batch_idx * 100 + mb * 10 + rank)
                    x = torch.randn(32, 2, 256, device="cuda", dtype=torch.bfloat16) * 0.25
                    dy = torch.randn(32, 2, 256, device="cuda", dtype=torch.bfloat16)
                    x_ref = x.detach().clone().requires_grad_(True)
                    x_rec = x.detach().clone().requires_grad_(True)

                    if mb == 0:
                        with ddp_ref.no_sync():
                            out_ref, _ = ddp_ref(x_ref, attention_mask=mask)
                            out_ref.backward(dy)
                        with ddp_rec.no_sync():
                            out_rec, _ = ddp_rec(x_rec, attention_mask=mask)
                            out_rec.backward(dy)
                        # Non-final microbatch must not launch grad sync early.
                        assert all(bg.grad_reduce_handle is None for bg in ddp_rec.bucket_groups)
                    else:
                        out_ref, _ = ddp_ref(x_ref, attention_mask=mask)
                        out_ref.backward(dy)
                        out_rec, _ = ddp_rec(x_rec, attention_mask=mask)
                        out_rec.backward(dy)
                        if batch_idx >= 1:
                            # Async communication MUST already be launched inside backward!
                            assert all(
                                bg.grad_reduce_handle is not None for bg in ddp_rec.bucket_groups
                            ), "Expected backward-overlapped grad_reduce_handle on batch >= 1"
                            assert all(
                                bg.per_param_grad_ready_counts
                                == bg.golden_per_param_grad_ready_counts
                                for bg in ddp_rec.bucket_groups
                            )

                ddp_ref.finish_grad_sync()
                ddp_rec.finish_grad_sync()
                assert c_rec == {"pre_mlp_ln": 4, "fc1": 4, "fc2": 2}
                _assert_module_grad_parity(
                    ddp_ref.module,
                    ddp_rec.module,
                    out_ref=out_ref,
                    out_rec=out_rec,
                    x_ref=x_ref,
                    x_rec=x_rec,
                    rel_l2_tol=5e-3,
                    atol=5e-3,
                    rtol=5e-3,
                    grad_attr="main_grad",
                    label=f"ddp_overlap(batch={batch_idx}, r={rank})",
                )
        finally:
            Utils.destroy_model_parallel()
