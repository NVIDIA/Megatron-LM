# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.

import inspect
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import megatron.core.extensions.transformer_engine as te_ext
from megatron.core.extensions.transformer_engine import (
    HAVE_TE,
    TEFusedMLP,
    TEFusedMLPWithGroupedLinear,
    TELayerNormColumnParallelLinear,
    TEQuantizationParams,
    TEQuantizationRecipe,
    TERowParallelLinear,
)
from megatron.core.fp4_utils import get_fp4_context, is_nvfp4tensor
from megatron.core.fp8_utils import get_fp8_context, is_mxfp8tensor
from megatron.core.models.backends import get_backend
from megatron.core.models.gpt import gpt_layer_specs
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.mlp import MLP, MLPSubmodules
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import is_te_min_version
from tests.unit_tests.grouped_mlp_test_utils import _assert_bf16_close
from tests.unit_tests.test_utilities import Utils, require_canonical_grouped_glu

if HAVE_TE:
    import transformer_engine.pytorch as te

pytestmark = pytest.mark.single_rank

_SKIP_REASON = "TEFusedMLPWithGroupedLinear requires Transformer Engine >= 2.14.0"
_SKIP = not HAVE_TE or not is_te_min_version("2.14.0")
_SKIP_NO_GROUPED_CLASS = TEFusedMLPWithGroupedLinear is None


def _make_submodules():
    return MLPSubmodules(linear_fc1=TELayerNormColumnParallelLinear, linear_fc2=TERowParallelLinear)


def _make_config(**overrides):
    defaults = dict(
        num_layers=1,
        hidden_size=64,
        num_attention_heads=4,
        activation_func=F.silu,
        gated_linear_unit=True,
        add_bias_linear=False,
        use_cpu_initialization=True,
    )
    defaults.update(overrides)
    return TransformerConfig(**defaults)


def _patch_fake_te_ops(monkeypatch):
    class FakeSequential(list):
        pass

    class FakeLayerNormLinear(torch.nn.Module):

        def __init__(self):
            super().__init__()

    class FakeLinear(torch.nn.Module):

        def __init__(self):
            super().__init__()

    class FakeNorm:

        def __init__(self, norm_shape, **kwargs):
            self.norm_shape = norm_shape
            self.kwargs = kwargs

    class FakeGroupedLinear:
        instances = []

        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.__class__.instances.append(self)

    class FakeScaledSwiGLU:

        def __init__(self, **kwargs):
            self.kwargs = kwargs

    fake_ops = SimpleNamespace(
        Sequential=FakeSequential,
        LayerNorm=FakeNorm,
        RMSNorm=FakeNorm,
        GroupedLinear=FakeGroupedLinear,
        ScaledSwiGLU=FakeScaledSwiGLU,
    )
    monkeypatch.setattr(te_ext.te.pytorch, "LayerNormLinear", FakeLayerNormLinear, raising=False)
    monkeypatch.setattr(te_ext.te.pytorch, "Linear", FakeLinear, raising=False)
    monkeypatch.setattr(te_ext.te.pytorch, "ops", fake_ops, raising=False)
    monkeypatch.setattr(
        te_ext, "get_cuda_rng_tracker", lambda: SimpleNamespace(is_initialized=lambda: True)
    )
    return SimpleNamespace(
        te_ext=te_ext,
        Sequential=FakeSequential,
        LayerNormLinear=FakeLayerNormLinear,
        Linear=FakeLinear,
        GroupedLinear=FakeGroupedLinear,
        ScaledSwiGLU=FakeScaledSwiGLU,
    )


def _set_tp_size(monkeypatch, module, tp_size):
    """Give `module` a TP group that reports `tp_size` ranks."""
    import megatron.core.extensions.transformer_engine as te_ext

    tp_group = object()
    module.tp_group = tp_group
    monkeypatch.setattr(te_ext, "get_pg_size", lambda group: tp_size if group is tp_group else 1)


def _make_fake_grouped_mlp(fake_te, normalization="LayerNorm"):
    module = TEFusedMLPWithGroupedLinear.__new__(TEFusedMLPWithGroupedLinear)
    torch.nn.Module.__init__(module)
    module.tp_group = None

    fc1 = fake_te.LayerNormLinear()
    fc1.normalization = normalization
    fc1.weight = torch.ones(8, 4)
    fc1.layer_norm_weight = torch.ones(4)
    fc1.layer_norm_bias = torch.zeros(4)
    fc1.eps = 1e-5
    fc1.zero_centered_gamma = False
    fc1.fuse_wgrad_accumulation = True

    fc2 = fake_te.Linear()
    fc2.weight = torch.ones(4, 4)
    fc2.fuse_wgrad_accumulation = False
    fc2.sequence_parallel = False

    module.config = _make_config()
    module.linear_fc1 = fc1
    module.linear_fc2 = fc2
    module._grouped_linear_kwargs = {"split_alignment": 256}

    return module


@pytest.mark.skipif(_SKIP_NO_GROUPED_CLASS, reason="TEFusedMLPWithGroupedLinear is unavailable")
class TestTEFusedMLPWithGroupedLinearControlFlow:

    def test_init_requires_te_214(self, monkeypatch):
        def fake_base_init(self, config, submodules):
            self.config = config

        def fake_is_te_min_version(version, *args, **kwargs):
            return False if version == "2.14.0" else True

        monkeypatch.setattr(te_ext.TEFusedMLP, "__init__", fake_base_init)
        monkeypatch.setattr(te_ext, "is_te_min_version", fake_is_te_min_version)

        with pytest.raises(RuntimeError, match="Transformer Engine >= 2.14.0"):
            TEFusedMLPWithGroupedLinear(_make_config(), _make_submodules())

    @pytest.mark.parametrize(
        ("config_overrides", "match"),
        [
            ({"add_bias_linear": True}, "add_bias_linear"),
            ({"activation_func": F.gelu}, "SwiGLU activation"),
            ({"gated_linear_unit": False}, "SwiGLU activation"),
        ],
    )
    def test_init_validates_supported_dense_swiglu_config(
        self, monkeypatch, config_overrides, match
    ):
        def fake_base_init(self, config, submodules):
            self.config = config

        monkeypatch.setattr(te_ext.TEFusedMLP, "__init__", fake_base_init)
        monkeypatch.setattr(te_ext, "is_te_min_version", lambda *args, **kwargs: True)

        with pytest.raises(ValueError, match=match):
            TEFusedMLPWithGroupedLinear(_make_config(**config_overrides), _make_submodules())

    def test_make_fused_impl_falls_back_to_base_for_tensor_parallel(self, monkeypatch):
        sentinel = object()
        module = TEFusedMLPWithGroupedLinear.__new__(TEFusedMLPWithGroupedLinear)

        _set_tp_size(monkeypatch, module, 2)
        monkeypatch.setattr(te_ext.TEFusedMLP, "_make_fused_impl", lambda self: sentinel)

        assert TEFusedMLPWithGroupedLinear._make_fused_impl(module) is sentinel

    @pytest.mark.parametrize("normalization", ["LayerNorm", "RMSNorm"])
    def test_make_fused_impl_builds_grouped_linear_pipeline(self, monkeypatch, normalization):
        fake_te = _patch_fake_te_ops(monkeypatch)
        module = _make_fake_grouped_mlp(fake_te, normalization=normalization)

        fused_impl = TEFusedMLPWithGroupedLinear._make_fused_impl(module)

        def fake_register_main(self, hook_target, *, pre_forward_submodules=None):
            self._hooked_fused_impl = hook_target
            self._main_pre_forward_submodules = tuple(pre_forward_submodules or ())

        def fake_register_norm(hook_target, source_submodules):
            module._hooked_norm_seq = hook_target
            module._norm_pre_forward_submodules = tuple(source_submodules)

        monkeypatch.setattr(TEFusedMLP, "_register_hooks_on_fused_impl", fake_register_main)
        object.__setattr__(module, "_register_forward_pre_hooks_on_fused_impl", fake_register_norm)

        norm = module._norm_seq[0][0]
        fc1_op, fc2_op = fake_te.GroupedLinear.instances
        assert isinstance(fused_impl, fake_te.Sequential)
        TEFusedMLPWithGroupedLinear._register_hooks_on_fused_impl(module, fused_impl)
        assert module._hooked_fused_impl is fused_impl
        assert module._hooked_norm_seq is module._norm_seq[0]
        assert module._norm_pre_forward_submodules == tuple(module.linear_fc1.modules())
        assert module._main_pre_forward_submodules == tuple(module.linear_fc2.modules())
        assert norm.norm_shape == 4
        assert norm.weight is module.linear_fc1.layer_norm_weight
        if normalization == "LayerNorm":
            assert norm.bias is module.linear_fc1.layer_norm_bias
        else:
            assert not hasattr(norm, "bias")

        assert fc1_op.kwargs["num_groups"] == 1
        assert fc1_op.kwargs["in_features"] == 4
        assert fc1_op.kwargs["out_features"] == 8
        assert fc1_op.kwargs["accumulate_into_main_grad"] is True
        assert fc1_op.kwargs["split_alignment"] == 256
        assert fc1_op.weight0 is module.linear_fc1.weight
        assert isinstance(fused_impl[1], fake_te.ScaledSwiGLU)
        assert fused_impl[1].kwargs == {"glu_interleave_size": None}
        assert fc2_op.kwargs["num_groups"] == 1
        assert fc2_op.kwargs["in_features"] == 4
        assert fc2_op.kwargs["out_features"] == 4
        assert fc2_op.kwargs["accumulate_into_main_grad"] is False
        assert fc2_op.kwargs["split_alignment"] == 256
        assert fc2_op.weight0 is module.linear_fc2.weight

    @pytest.mark.parametrize(("bad_attr", "match"), [("linear_fc1", "FC1"), ("linear_fc2", "FC2")])
    def test_make_fused_impl_validates_te_linear_types(self, monkeypatch, bad_attr, match):
        fake_te = _patch_fake_te_ops(monkeypatch)
        module = _make_fake_grouped_mlp(fake_te)
        setattr(module, bad_attr, torch.nn.Identity())

        with pytest.raises(ValueError, match=match):
            TEFusedMLPWithGroupedLinear._make_fused_impl(module)

    def test_make_fused_impl_rejects_unsupported_normalization(self, monkeypatch):
        fake_te = _patch_fake_te_ops(monkeypatch)
        module = _make_fake_grouped_mlp(fake_te, normalization="UnsupportedNorm")

        with pytest.raises(ValueError, match="Unsupported normalization"):
            TEFusedMLPWithGroupedLinear._make_fused_impl(module)

    def test_get_fused_impl_registers_grouped_hooks_once(self, monkeypatch):
        fake_te = _patch_fake_te_ops(monkeypatch)
        module = _make_fake_grouped_mlp(fake_te)
        module._fused_impl = None
        module._norm_seq = None
        make_calls = []
        main_registration_calls = []
        norm_registration_calls = []

        original_make_fused_impl = module._make_fused_impl

        def make_fused_impl():
            make_calls.append(None)
            return original_make_fused_impl()

        def fake_register_main(self, hook_target, *, pre_forward_submodules=None):
            main_registration_calls.append((hook_target, tuple(pre_forward_submodules or ())))

        def fake_register_norm(hook_target, source_submodules):
            norm_registration_calls.append((hook_target, tuple(source_submodules)))

        object.__setattr__(module, "_make_fused_impl", make_fused_impl)
        monkeypatch.setattr(TEFusedMLP, "_register_hooks_on_fused_impl", fake_register_main)
        object.__setattr__(module, "_register_forward_pre_hooks_on_fused_impl", fake_register_norm)

        fused_impl = module._get_fused_impl()

        assert module._get_fused_impl() is fused_impl
        assert make_calls == [None]
        assert main_registration_calls == [(fused_impl, tuple(module.linear_fc2.modules()))]
        assert norm_registration_calls == [
            (module._norm_seq[0], tuple(module.linear_fc1.modules()))
        ]

    def test_grouped_forward_runs_fc1_hooks_before_norm(self, monkeypatch):
        fake_te = _patch_fake_te_ops(monkeypatch)
        module = _make_fake_grouped_mlp(fake_te)
        module._fused_impl = None
        module._norm_seq = None
        module._recipe = object()
        module.linear_fc2.te_return_bias = False
        module.linear_fc2.bias = None
        events = []

        class RecordingBoundary(torch.nn.Module):

            def __init__(self, name):
                super().__init__()
                self.name = name

            def forward(self, hidden_states, *args):
                events.append(self.name)
                return hidden_states

        def make_fused_impl():
            module._norm_seq = (RecordingBoundary("norm"),)
            return RecordingBoundary("fused")

        object.__setattr__(module, "_make_fused_impl", make_fused_impl)
        monkeypatch.setattr(
            te_ext.te.pytorch, "autocast", lambda enabled, recipe: nullcontext(), raising=False
        )

        module._get_fused_impl()
        module.linear_fc1.register_forward_pre_hook(
            lambda _module, _inputs: events.append("fc1-pre")
        )
        module.linear_fc2.register_forward_pre_hook(
            lambda _module, _inputs: events.append("fc2-pre")
        )

        with pytest.warns(UserWarning, match="pre-forward hook"):
            output, bias = TEFusedMLPWithGroupedLinear.forward(module, torch.ones(2, 128, 4))

        assert events == ["fc1-pre", "norm", "fc2-pre", "fused"]
        assert output.shape == (2, 128, 4)
        assert bias is None

    def test_grouped_forward_rejects_unaligned_token_count(self, monkeypatch):
        fake_te = _patch_fake_te_ops(monkeypatch)
        module = _make_fake_grouped_mlp(fake_te)

        with pytest.raises(ValueError, match="divisible by 256.*got 384"):
            module(torch.ones(3, 128, 4))

    def test_grouped_hook_registration_rejects_external_phase_selection(self, monkeypatch):
        fake_te = _patch_fake_te_ops(monkeypatch)
        module = _make_fake_grouped_mlp(fake_te)
        module._norm_seq = (torch.nn.Identity(),)

        with pytest.raises(ValueError, match="selected internally"):
            module._register_hooks_on_fused_impl(
                torch.nn.Identity(), pre_forward_submodules=(module.linear_fc2,)
            )

    def test_grouped_hook_registration_requires_norm_sequence(self, monkeypatch):
        fake_te = _patch_fake_te_ops(monkeypatch)
        module = _make_fake_grouped_mlp(fake_te)
        module._norm_seq = None

        with pytest.raises(RuntimeError, match="has not been built"):
            module._register_hooks_on_fused_impl(torch.nn.Identity())

    def test_reset_fused_impl_clears_both_grouped_execution_views(self):
        module = TEFusedMLPWithGroupedLinear.__new__(TEFusedMLPWithGroupedLinear)
        torch.nn.Module.__init__(module)
        module._fused_impl = (torch.nn.Identity(),)
        module._norm_seq = (torch.nn.Identity(),)

        module._reset_fused_impl()

        assert module._fused_impl is None
        assert module._norm_seq is None

    def test_forward_falls_back_to_base_for_tensor_parallel(self, monkeypatch):
        hidden_states = object()
        module = TEFusedMLPWithGroupedLinear.__new__(TEFusedMLPWithGroupedLinear)

        def fake_forward(self, hidden_states, **kwargs):
            return hidden_states, kwargs

        _set_tp_size(monkeypatch, module, 2)
        monkeypatch.setattr(te_ext.TEFusedMLP, "forward", fake_forward)

        assert TEFusedMLPWithGroupedLinear.forward(module, hidden_states, flag=True) == (
            hidden_states,
            {"flag": True},
        )

    @pytest.mark.parametrize(
        ("fp4_recipe", "recipe_name"),
        [
            ("nvfp4", "NVFP4BlockScaling"),
            ("", "MXFP8BlockScaling"),
            ("nvfp4_ue5m3", "CustomRecipe"),
        ],
    )
    def test_forward_uses_recipe_and_drops_empty_bias(self, monkeypatch, fp4_recipe, recipe_name):
        recipe = SimpleNamespace()
        recipe_calls = []
        fused_impl = lambda hidden_states, *args: hidden_states
        module = TEFusedMLPWithGroupedLinear.__new__(TEFusedMLPWithGroupedLinear)
        module.tp_group = None
        module._fused_impl = None
        module.config = _make_config(fp8="e4m3", fp8_recipe="mxfp8")
        module._norm_seq = (lambda hidden_states: hidden_states,)
        module.linear_fc1 = SimpleNamespace(te_quant_params=None, training=True)
        module.linear_fc2 = SimpleNamespace(
            te_return_bias=True, bias=torch.empty(0), te_quant_params=None, training=True
        )
        object.__setattr__(module, "_make_fused_impl", lambda: fused_impl)
        registration_calls = []
        object.__setattr__(
            module,
            "_register_hooks_on_fused_impl",
            lambda hook_target: registration_calls.append(hook_target),
        )

        def make_recipe(name):
            recipe_calls.append(name)
            return recipe

        monkeypatch.setattr(
            te_ext.te.common.recipe,
            "NVFP4BlockScaling",
            lambda: make_recipe("NVFP4BlockScaling"),
            raising=False,
        )
        monkeypatch.setattr(
            te_ext.te.common.recipe,
            "MXFP8BlockScaling",
            lambda **kwargs: make_recipe("MXFP8BlockScaling"),
            raising=False,
        )

        def make_custom_recipe(*, qfactory):
            recipe.qfactory = qfactory
            return make_recipe("CustomRecipe")

        monkeypatch.setattr(te_ext.te.common.recipe, "CustomRecipe", make_custom_recipe)
        monkeypatch.setattr(
            te_ext.te.pytorch, "autocast", lambda enabled, recipe: nullcontext(), raising=False
        )
        if fp4_recipe:
            monkeypatch.setenv("FP4_RECIPE", fp4_recipe)
        else:
            monkeypatch.delenv("FP4_RECIPE", raising=False)

        out, bias = TEFusedMLPWithGroupedLinear.forward(module, torch.ones(2, 128, 4))

        assert out.shape == (2, 128, 4)
        assert bias is None
        assert module._recipe is recipe
        assert recipe_calls == [recipe_name]
        assert registration_calls == [fused_impl]
        if fp4_recipe == "nvfp4_ue5m3":
            assert recipe.enable_cutedsl_fused_grouped_mlp
            monkeypatch.setattr(te_ext.te.pytorch, "NVFP4Quantizer", lambda **kwargs: kwargs)
            for role in ("input", "weight", "grad_output"):
                quantizer = recipe.qfactory(SimpleNamespace(tensor_type=role))
                assert quantizer["scale_dtype"] == te_ext.te.pytorch.DType.kFloat8UE5M3
                assert quantizer["disable_second_level_scale"] == (role == "input")
                assert quantizer["with_rht"] == (role != "weight")
                assert quantizer["with_post_rht_amax"] == (role != "weight")
                assert quantizer["with_2d_quantization"] == (role == "weight")
                assert not quantizer["stochastic_rounding"]
                assert not quantizer["with_random_sign_mask"]

    @pytest.mark.parametrize("matching", [True, False])
    def test_forward_quant_recipe_override(self, monkeypatch, matching):
        """Grouped ops apply matching overrides and reject inconsistent FC1/FC2 recipes."""
        entered = []

        @contextmanager
        def quant_context(recipe):
            entered.append(recipe)
            yield
            entered.pop()

        def fused_impl(hidden, *args):
            assert entered == ["mxfp8"]
            return hidden

        module = TEFusedMLPWithGroupedLinear.__new__(TEFusedMLPWithGroupedLinear)
        module._recipe = None
        module._fused_impl = (fused_impl,)
        module._norm_seq = (lambda hidden: hidden,)
        module.linear_fc1 = SimpleNamespace(te_quant_params="mxfp8", training=True)
        module.linear_fc2 = SimpleNamespace(
            te_quant_params="mxfp8" if matching else None, training=True, te_return_bias=False
        )
        module.tp_group = None
        monkeypatch.setattr(
            te_ext, "_get_fp8_autocast_recipe_for_quant_params", lambda qparams, training: qparams
        )
        monkeypatch.setattr(te_ext, "_get_fp8_autocast_for_quant_recipe", quant_context)
        monkeypatch.setattr(te_ext.te.pytorch, "autocast", lambda **kwargs: nullcontext())
        hidden = torch.ones(2, 128, 4)
        if matching:
            output, bias = TEFusedMLPWithGroupedLinear.forward(module, hidden)
            torch.testing.assert_close(output, hidden)
            assert bias is None
            assert not entered
        else:
            with pytest.raises(ValueError, match="requires the same precision override"):
                TEFusedMLPWithGroupedLinear.forward(module, hidden)

    def test_dense_grouped_spec_selected_only_with_te_op_fuser(self):
        grouped_spec = gpt_layer_specs.get_mlp_module_spec_for_backend(
            backend=get_backend("transformer_engine", use_te_op_fuser=True),
            use_grouped_gemm_for_dense_mlp=True,
        )
        fused_spec = gpt_layer_specs.get_mlp_module_spec_for_backend(
            backend=get_backend("transformer_engine", use_te_op_fuser=True),
            use_grouped_gemm_for_dense_mlp=False,
        )
        unfused_spec = gpt_layer_specs.get_mlp_module_spec_for_backend(
            backend=get_backend("transformer_engine"), use_grouped_gemm_for_dense_mlp=True
        )

        assert grouped_spec.func.__self__ is TEFusedMLPWithGroupedLinear
        assert fused_spec.func.__self__ is TEFusedMLP
        assert unfused_spec.func.__self__ is MLP


@pytest.mark.skipif(_SKIP, reason=_SKIP_REASON)
class TestTEFusedMLPWithGroupedLinearSpec:

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_instantiation(self):
        config = _make_config()
        mlp = TEFusedMLPWithGroupedLinear(config, _make_submodules())
        assert isinstance(mlp, TEFusedMLPWithGroupedLinear)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.internal
    @pytest.mark.launch_on_gb200
    @pytest.mark.parametrize(
        "precision", ["bf16", "mxfp8", "nvfp4", "bf16_override", "mxfp8_native", "nvfp4_native"]
    )
    @pytest.mark.parametrize("glu_interleave_size", [None, 32])
    def test_split_alignment_enables_fusion_without_env(
        self, monkeypatch, precision, glu_interleave_size
    ):
        if "split_alignment" not in inspect.signature(te.ops.GroupedLinear).parameters:
            pytest.skip("Installed TE op fuser GroupedLinear lacks split_alignment")
        monkeypatch.delenv("NVTE_CUTEDSL_FUSED_GROUPED_MLP", raising=False)
        monkeypatch.delenv("FP4_RECIPE", raising=False)
        mxfp8_available, reason = te.is_mxfp8_available(return_reason=True)
        if not mxfp8_available:
            pytest.skip(reason)
        native_params = precision.endswith("_native")
        compute_precision = precision.removesuffix("_native")
        # TODO: Remove this legacy-TE workaround once CI requires TE 3.0+.
        # Older TE omits the probability tensor for unit activation scales, but the
        # NVFP4 RHT-amax wrapper still requires it (fixed in TE #3851). Gate these
        # cases on TE 3.0+, including development builds.
        if (
            glu_interleave_size == 32
            and compute_precision == "nvfp4"
            and not is_te_min_version("3.0.0.dev0")
        ):
            pytest.skip("NVFP4 unit-scale RHT-amax coverage requires TE >= 3.0.0.dev0")
        if glu_interleave_size is None:
            require_canonical_grouped_glu(
                "bf16" if precision == "bf16_override" else compute_precision
            )
        fused_cls = (
            te.ops.fused.GroupedMLP_CuTeGEMMGLUBf16
            if precision in ("bf16", "bf16_override")
            else te.ops.fused.GroupedMLP_CuTeGEMMGLU
        )
        if not fused_cls.is_supported():
            pytest.skip("Fused grouped MLP requires supported GPU and cuDNN frontend kernels")

        config = _make_config(
            hidden_size=128,
            ffn_hidden_size=256,
            bf16=True,
            params_dtype=torch.bfloat16,
            use_cpu_initialization=False,
            use_grouped_gemm_for_dense_mlp=True,
            use_transformer_engine_op_fuser=True,
            mlp_glu_interleave_size=glu_interleave_size,
            fp8="e4m3" if compute_precision in ("mxfp8", "bf16_override") else None,
            fp8_recipe="mxfp8",
            fp4="e2m1" if compute_precision == "nvfp4" else None,
            fp4_recipe="nvfp4",
            fp8_param=native_params and compute_precision == "mxfp8",
            fp4_param=native_params and compute_precision == "nvfp4",
        )
        with get_fp8_context(config, is_init=True), get_fp4_context(config, is_init=True):
            mlp = TEFusedMLPWithGroupedLinear(config, _make_submodules()).cuda()
        weights = (mlp.linear_fc1.weight, mlp.linear_fc2.weight)
        weight_values = [
            weight.dequantize().detach().clone() if native_params else weight.detach().clone()
            for weight in weights
        ]
        for weight in weights:
            assert is_mxfp8tensor(weight) == (native_params and compute_precision == "mxfp8")
            assert is_nvfp4tensor(weight) == (native_params and compute_precision == "nvfp4")
        if precision == "bf16_override":
            override = TEQuantizationParams(
                training_recipe=TEQuantizationRecipe(), evaluation_recipe=None
            )
            mlp.linear_fc1.te_quant_params = override
            mlp.linear_fc2.te_quant_params = override
        hidden = torch.randn(
            (2, 128, config.hidden_size), device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        output, bias = mlp(hidden)
        grad_output = torch.randn_like(output)
        output.backward(grad_output)
        if precision in ("bf16", "bf16_override"):
            ref_input = hidden.detach().clone().requires_grad_()
            ref_fc1 = mlp.linear_fc1.weight.detach().clone().requires_grad_()
            ref_fc2 = mlp.linear_fc2.weight.detach().clone().requires_grad_()
            normed = F.layer_norm(
                ref_input,
                (config.hidden_size,),
                mlp.linear_fc1.layer_norm_weight.detach(),
                mlp.linear_fc1.layer_norm_bias.detach(),
                mlp.linear_fc1.eps,
            )
            reference_fc1 = ref_fc1
            if glu_interleave_size is not None:
                # Undo runtime row ordering independently of the production adapter.
                blocks = ref_fc1.reshape(-1, 2, glu_interleave_size, config.hidden_size)
                reference_fc1 = torch.cat(
                    (blocks[:, 0].flatten(0, 1), blocks[:, 1].flatten(0, 1)), dim=0
                )
            gate, up = F.linear(normed, reference_fc1).chunk(2, dim=-1)
            activated = (F.silu(gate.float()) * up.float()).to(gate.dtype)
            ref_output = F.linear(activated, ref_fc2)
            ref_output.backward(grad_output)
            torch.testing.assert_close(output, ref_output, atol=2e-3, rtol=2e-2)
            for actual, reference in (
                (hidden, ref_input),
                (mlp.linear_fc1.weight, ref_fc1),
                (mlp.linear_fc2.weight, ref_fc2),
            ):
                # Fused FP32 activation derivatives and BF16 GEMM accumulation can differ
                # at cancellation points. Bound RMS and outliers against the signal,
                # using the same BF16 budget as the independent distributed reference.
                _assert_bf16_close(actual.grad, reference.grad, "independent BF16 gradient")

        (sequential,) = mlp._fused_impl
        assert sequential[0].weight0 is weights[0]
        assert sequential[2].weight0 is weights[1]
        for weight, initial_value in zip(weights, weight_values):
            value = weight.dequantize() if native_params else weight
            torch.testing.assert_close(value, initial_value, rtol=0, atol=0)
        assert sequential[1].glu_interleave_size == glu_interleave_size
        assert sequential[0].split_alignment == 256
        assert sequential[2].split_alignment == 256
        (fuser,) = sequential._module_groups
        assert len(fuser._forward_ops) == 1
        assert len(fuser._backward_ops) == 1
        assert isinstance(fuser._forward_ops[0][0], fused_cls)
        assert fuser._backward_ops[0][0] is fuser._forward_ops[0][0]
        assert output.shape == hidden.shape
        assert bias is None
        assert torch.isfinite(output).all()
        for tensor in (hidden, *mlp.parameters()):
            assert tensor.grad is not None
            assert torch.isfinite(tensor.grad).all()

    def test_wrong_activation_raises(self):
        config = _make_config(activation_func=F.gelu, gated_linear_unit=False)
        with pytest.raises(ValueError, match="SwiGLU activation"):
            TEFusedMLPWithGroupedLinear(config, _make_submodules())

    def test_gated_linear_unit_false_raises(self):
        config = _make_config(gated_linear_unit=False)
        with pytest.raises(ValueError, match="SwiGLU activation"):
            TEFusedMLPWithGroupedLinear(config, _make_submodules())

    def test_add_bias_linear_raises(self):
        config = _make_config(add_bias_linear=True)
        with pytest.raises(ValueError, match="add_bias_linear"):
            TEFusedMLPWithGroupedLinear(config, _make_submodules())

    def test_tensor_parallel_falls_back_to_base_fused_mlp(self, monkeypatch):
        calls = {}

        def fake_forward(self, hidden_states, **kwargs):
            calls["hidden_states"] = hidden_states
            calls["kwargs"] = kwargs
            return "output", "bias"

        monkeypatch.setattr(te_ext.TEFusedMLP, "forward", fake_forward)

        config = _make_config()
        mlp = TEFusedMLPWithGroupedLinear(config, _make_submodules())
        _set_tp_size(monkeypatch, mlp, 2)
        hidden_states = object()

        assert mlp.forward(hidden_states, test_kwarg=True) == ("output", "bias")
        assert calls == {"hidden_states": hidden_states, "kwargs": {"test_kwarg": True}}

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.internal
    @pytest.mark.launch_on_gb200
    @pytest.mark.parametrize("glu_interleave_size", [None, 32])
    def test_hf_gate_and_up_weights_load_and_export_through_the_gated_mapping(
        self, glu_interleave_size
    ):
        from megatron.bridge.conversion.param_mapping import GatedMLPMapping

        config = _make_config(
            hidden_size=256,
            ffn_hidden_size=512,
            bf16=True,
            params_dtype=torch.bfloat16,
            use_cpu_initialization=False,
            use_grouped_gemm_for_dense_mlp=True,
            use_transformer_engine_op_fuser=True,
            mlp_glu_interleave_size=glu_interleave_size,
        )
        mapping = GatedMLPMapping(
            "decoder.layers.0.mlp.linear_fc1.weight",
            gate="model.layers.0.mlp.gate_proj.weight",
            up="model.layers.0.mlp.up_proj.weight",
        )
        hf = {
            name: torch.randn(512, 256, device="cuda", dtype=torch.bfloat16) * 0.05
            for name in ("gate", "up")
        }
        down = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16) * 0.05

        def rel(actual, expected):
            return ((actual.float() - expected.float()).norm() / expected.float().norm()).item()

        hidden = torch.randn((2, 128, config.hidden_size), device="cuda", dtype=torch.bfloat16)
        outputs = {}
        with torch.no_grad():
            for cls in (TEFusedMLP, TEFusedMLPWithGroupedLinear):
                mlp = cls(config, _make_submodules()).cuda()
                mlp.linear_fc1.weight.copy_(mapping.hf_to_megatron(hf, mlp.linear_fc1))
                mlp.linear_fc2.weight.copy_(down)
                outputs[cls] = mlp(hidden)[0]
                exported = mapping.megatron_to_hf(mlp.linear_fc1.weight, mlp.linear_fc1)
                for name in ("gate", "up"):
                    torch.testing.assert_close(
                        exported[mapping.hf_param[name]], hf[name], rtol=0, atol=0
                    )
        assert mlp.linear_fc1.glu_interleave_size == glu_interleave_size
        # Both MLPs compute the HF MLP in BF16, whatever FC1 layout the grouped one stores.
        assert rel(outputs[TEFusedMLPWithGroupedLinear], outputs[TEFusedMLP]) < 2e-2

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.internal
    @pytest.mark.launch_on_gb200
    @pytest.mark.parametrize("glu_interleave_size", [None, 32])
    def test_hf_weights_under_lora_adapters(self, glu_interleave_size):
        """PEFT adapters run the unfused MLP, which reads FC1 as [gate; up] halves."""
        from megatron.bridge.conversion.param_mapping import GatedMLPMapping
        from megatron.core.transformer.peft.lora import LoRALinear

        config = _make_config(
            hidden_size=256,
            ffn_hidden_size=512,
            bf16=True,
            params_dtype=torch.bfloat16,
            use_cpu_initialization=False,
            use_grouped_gemm_for_dense_mlp=True,
            use_transformer_engine_op_fuser=True,
            mlp_glu_interleave_size=glu_interleave_size,
        )
        mapping = GatedMLPMapping(
            "decoder.layers.0.mlp.linear_fc1.to_wrap.weight",
            gate="model.layers.0.mlp.gate_proj.weight",
            up="model.layers.0.mlp.up_proj.weight",
        )
        hf = {
            name: torch.randn(512, 256, device="cuda", dtype=torch.bfloat16) * 0.05
            for name in ("gate", "up")
        }
        down = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16) * 0.05
        hidden = torch.randn((2, 128, config.hidden_size), device="cuda", dtype=torch.bfloat16)

        def rel(actual, expected):
            return ((actual.float() - expected.float()).norm() / expected.float().norm()).item()

        with torch.no_grad():
            plain = TEFusedMLP(config, _make_submodules()).cuda()
            plain.linear_fc1.weight.copy_(torch.cat((hf["gate"], hf["up"])))
            plain.linear_fc2.weight.copy_(down)
            expected = plain(hidden)[0]

            mlp = TEFusedMLPWithGroupedLinear(config, _make_submodules()).cuda()
            # A zero-initialized adapter, as LoRA starts, leaves the pretrained MLP unchanged.
            adapter = torch.nn.Linear(256, 1024, bias=False, device="cuda", dtype=torch.bfloat16)
            adapter.weight.zero_()
            mlp.linear_fc1 = LoRALinear(mlp.linear_fc1, adapter)
            fc1 = mlp.linear_fc1.to_wrap
            fc1.weight.copy_(mapping.hf_to_megatron(hf, fc1))
            mlp.linear_fc2.weight.copy_(down)
            for enabled in (True, False):
                if enabled:
                    mlp.linear_fc1.enable_adapter_layers()
                else:
                    mlp.linear_fc1.disable_adapter_layers()
                if glu_interleave_size is None:
                    assert rel(mlp(hidden)[0], expected) < 2e-2
                else:
                    with pytest.raises(ValueError, match="mlp_glu_interleave_size=None"):
                        mlp(hidden)

    def test_norm_seq_not_registered_as_submodule(self):
        # _norm_seq must be stored in a tuple (not directly as nn.Module) to avoid
        # PyTorch registering it as a submodule, which would duplicate norm weights
        # in state_dict/parameters. Verify it starts as None and is never a bare Module.
        import torch.nn as nn

        config = _make_config()
        mlp = TEFusedMLPWithGroupedLinear(config, _make_submodules())
        assert mlp._norm_seq is None
        assert '_norm_seq' not in dict(mlp.named_children())

        # Simulate what _make_fused_impl does and confirm the tuple-wrap holds.
        import transformer_engine.pytorch.ops as te_ops

        fake_seq = te_ops.Sequential()
        mlp._norm_seq = (fake_seq,)
        assert not isinstance(mlp._norm_seq, nn.Module)
        assert '_norm_seq' not in dict(mlp.named_children())
