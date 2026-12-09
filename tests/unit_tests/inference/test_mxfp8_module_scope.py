# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Module scope of inference-optimized MCore MXFP8 under a per-module precision file.

examples/quantization/mxfp8_moe_experts_and_ssm_in_proj.yaml quantizes the MoE routed and
shared experts and the SSM mixer in_proj; with keep_mtp_in_bf16 the MTP layers stay BF16.
These tests build a small hybrid MoE model with MTP, convert it the way inference does, and
check the exact set of MCore MXFP8 weights. The SSM in_proj is sized so that TE cannot store it
in MXFP8 (rows not a multiple of 32), as a tensor-parallel shard of it can be: it must be built
in BF16 and still end up as an MCore MXFP8 weight that runs the MXFP8 GEMM, whether its storage
comes from the global MXFP8 policy or from an explicit per-module ``fp8_param: true``.
"""

import copy
import os
import re
from contextlib import nullcontext

import pytest
import torch
import yaml

from megatron.core.fp8_utils import get_fp8_context
from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor
from megatron.core.inference.quantization.utils import mm_mxfp8
from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_inference_stack_spec
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.quantization.quant_config import RecipeConfig
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from tests.unit_tests.inference.test_moe_dispatching_and_routing import _make_base_config
from tests.unit_tests.test_utilities import Utils

RECIPE = os.path.join(
    os.path.dirname(__file__),
    "..",
    "..",
    "..",
    "examples",
    "quantization",
    "mxfp8_moe_experts_and_ssm_in_proj.yaml",
)

pytestmark = [
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
        reason="MXFP8 parameter storage requires Blackwell",
    ),
    pytest.mark.internal,
    pytest.mark.launch_on_gb200,
]

# Weights the precision file selects: routed experts, shared experts, SSM in_proj (not in MTP).
_SELECTED = re.compile(
    r"\.(mlp\.experts\.linear_fc[12]\.weight\d+|shared_experts\.linear_fc[12]\.weight|mixer\.in_proj\.weight)$"
)


def _in_mtp(name):
    return name.startswith("mtp.") or ".mtp." in name


def _weights(model):
    """Yield (name, tensor) for every parameter and MCore MXFP8 weight attribute."""
    for module_name, module in model.named_modules():
        tensors = dict(module._parameters)
        tensors.update({k: v for k, v in vars(module).items() if isinstance(v, MXFP8Tensor)})
        for key, value in tensors.items():
            if value is not None:
                yield f"{module_name}.{key}" if module_name else key, value


@pytest.fixture(params=[1, 2, 4], ids=lambda tp: f"tp{tp}")
def tp_size(request):
    """Tensor-parallel size; TP4 shards the 4112-row in_proj to 1028 rows (not 16-aligned)."""
    if Utils.world_size < request.param or Utils.world_size % request.param:
        pytest.skip(f"needs a world size divisible by {request.param}")
    Utils.initialize_model_parallel(request.param, 1)
    model_parallel_cuda_manual_seed(123, inference_rng_tracker=True, force_reset_rng=True)
    yield request.param
    Utils.destroy_model_parallel()


@pytest.fixture
def model_tp_size(request):
    """Tensor-parallel size given by indirect parametrization."""
    Utils.initialize_model_parallel(request.param, 1)
    model_parallel_cuda_manual_seed(123, inference_rng_tracker=True, force_reset_rng=True)
    yield request.param
    Utils.destroy_model_parallel()


@pytest.fixture(params=["inherited", "fp8_param"])
def scope_recipe(request):
    """The example precision file, and a copy whose MXFP8 entry sets ``fp8_param: true``.

    The example's MXFP8 entry inherits parameter storage from the global MXFP8 policy; with an
    explicit ``fp8_param: true`` the per-module recipe selects MXFP8 storage itself.
    """
    with open(RECIPE) as f:
        recipe = yaml.safe_load(f)
    if request.param == "fp8_param":
        recipe["configs"]["mxfp8"]["training_recipe"]["fp8_param"] = True
    return RecipeConfig.from_config_dict(recipe)


class TestMXFP8ModuleScope:
    def _build(self, tp_size, scope_recipe):
        from megatron.core.inference.quantization.utils import quantize_model_to_mxfp8

        config = _make_base_config(
            num_layers=3,
            # SSM in_proj rows: 2 * 16 * 64 + 2 * 8 * 128 + 16 = 4112, a multiple of 16
            # (required by the Mamba mixer under FP8) but not of TE's MXFP8 block of 32.
            mamba_num_heads=16,
            mamba_num_groups=8,
            fp8="e4m3",
            fp8_recipe="mxfp8",
            fp8_param=True,
            inference_grouped_gemm_backend="torch",
            quant_recipe=scope_recipe,
            mtp_num_layers=1,
            keep_mtp_in_bf16=True,
            tensor_model_parallel_size=tp_size,
            sequence_parallel=tp_size > 1,
        )
        with torch.no_grad():
            model = HybridModel(
                config=config,
                hybrid_stack_spec=hybrid_inference_stack_spec,
                vocab_size=128,
                max_sequence_length=64,
                hybrid_layer_pattern="M*E/*E",
                pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            )
        model.cuda()
        model.eval()
        quantize_model_to_mxfp8(model, backend="triton")
        return model

    def test_only_experts_and_ssm_in_proj_are_mxfp8(self, tp_size, scope_recipe):
        model = self._build(tp_size, scope_recipe)
        mxfp8, bf16 = set(), set()
        for name, value in _weights(model):
            if not isinstance(value, MXFP8Tensor) and value.dim() < 2:
                continue
            (mxfp8 if isinstance(value, MXFP8Tensor) else bf16).add(name)

        # An explicit fp8_param selects MXFP8 storage regardless of the enclosing context, so
        # like the first/last BF16 layers, keep_mtp_in_bf16 then keeps only the MTP block's
        # unselected linears in BF16 (param_storage_follows_model_init would follow it). This is
        # what a training-built model stores; see test_mtp_storage_matches_training_model.
        explicit = scope_recipe.configs["mxfp8"]["training_recipe"].get("fp8_param", False)
        expected = {n for n in mxfp8 | bf16 if _SELECTED.search(n) and (explicit or not _in_mtp(n))}
        assert mxfp8 == expected
        # Every selected category is present, and the main decoder's other linears and the
        # MTP block's other linears are BF16.
        for pattern in ("mlp.experts.linear_fc1", "shared_experts.linear_fc2", "mixer.in_proj"):
            assert any(pattern in n for n in mxfp8), pattern
        for pattern in (
            "self_attention.linear_qkv",
            "self_attention.linear_proj",
            "mixer.out_proj",
            "output_layer",
            "mtp.",
        ):
            assert any(pattern in n for n in bf16), pattern
        assert any(_in_mtp(n) for n in mxfp8) == explicit

    def test_selected_unaligned_in_proj_runs_mxfp8_gemm(self, tp_size, scope_recipe):
        model = self._build(tp_size, scope_recipe)
        in_proj = next(m for n, m in model.named_modules() if n.endswith("mixer.in_proj"))
        weight = in_proj.weight
        assert isinstance(weight, MXFP8Tensor)
        assert weight.shape[0] == 4112 // tp_size
        # Rows that TE cannot store in MXFP8; at TP4 not even 16-aligned for the GEMM.
        assert weight.shape[0] % 32 != 0
        assert (weight.padded_data is not None) == (weight.shape[0] % 16 != 0)

        # The fused input layer norm and the SP all-gather are bypassed: run the local GEMM.
        x = torch.randn(5, 1, weight.shape[1], device="cuda", dtype=torch.bfloat16)
        out = mm_mxfp8(x, weight)

        assert out.shape == (5, 1, weight.shape[0])
        assert torch.isfinite(out).all()
        if weight.padded_data is not None:
            aligned = MXFP8Tensor(weight.padded_data, weight.scale, backend=weight.backend)
            assert torch.equal(out, mm_mxfp8(x, aligned)[..., : weight.shape[0]])

    @pytest.mark.parametrize("model_tp_size", [1, 2], ids=lambda tp: f"tp{tp}", indirect=True)
    def test_mtp_storage_matches_training_model(self, model_tp_size, scope_recipe):
        """The MTP block stores MXFP8 parameters exactly where a training-built model does.

        Under keep_mtp_in_bf16 the training model's MTP block has no FP8 init context, but the
        TE wrapper's per-module recipe still stores MXFP8 parameters where it sets fp8_param. The
        main decoder can differ under the example recipe: inference inherits the global MXFP8
        storage there, training keeps its BF16 default. The default 64 SSM heads give an in_proj
        that TE can store at TP1/2 (10304 rows), so both models build with the same storage rules.
        """
        from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Tensor as TEMXFP8Tensor

        from megatron.core.inference.quantization.utils import MCORE_MXFP8_DEFERRED_ATTR
        from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec
        from megatron.core.transformer.enums import InferenceCudaGraphScope

        def mxfp8_storage(impl):
            overrides = dict(
                num_layers=3,
                fp8="e4m3",
                fp8_recipe="mxfp8",
                fp8_param=True,
                quant_recipe=scope_recipe,
                mtp_num_layers=1,
                keep_mtp_in_bf16=True,
                tensor_model_parallel_size=model_tp_size,
                sequence_parallel=model_tp_size > 1,
            )
            if impl == "training":
                overrides.update(
                    transformer_impl="transformer_engine",
                    cuda_graph_impl="none",
                    inference_cuda_graph_scope=InferenceCudaGraphScope.none,
                )
            else:
                overrides.update(inference_grouped_gemm_backend="torch")
            spec = hybrid_stack_spec if impl == "training" else hybrid_inference_stack_spec
            with torch.enable_grad() if impl == "training" else torch.no_grad():
                model = HybridModel(
                    config=_make_base_config(**overrides),
                    hybrid_stack_spec=spec,
                    vocab_size=128,
                    max_sequence_length=64,
                    hybrid_layer_pattern="M*E/*E",
                    pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
                )
            return {
                name
                for name, param in model.named_parameters()
                if isinstance(param, TEMXFP8Tensor)
                or isinstance(param.data, TEMXFP8Tensor)
                or getattr(param, MCORE_MXFP8_DEFERRED_ATTR, False)
            }

        training, inference = mxfp8_storage("training"), mxfp8_storage("inference")
        explicit = scope_recipe.configs["mxfp8"]["training_recipe"].get("fp8_param", False)
        assert {n for n in inference if _in_mtp(n)} == {n for n in training if _in_mtp(n)}
        assert any(_in_mtp(n) for n in training) == explicit
        if explicit:
            assert inference == training


# Per-module storage options of an MXFP8 entry, and whether TE stores the module's parameters in
# MXFP8 with the enclosing model-init context storing MXFP8 parameters ("enclosing"), without
# it ("first_last_bf16", as for --first-last-layers-bf16), or in a block whose config has FP8
# cleared ("mtp_bf16", as keep_mtp_in_bf16 does). None means no per-module entry.
_STORAGE_POLICIES = {
    "no_entry": (None, {"enclosing": True, "first_last_bf16": False, "mtp_bf16": False}),
    "inherited": ({}, {"enclosing": True, "first_last_bf16": False, "mtp_bf16": False}),
    "fp8_param": (
        {"fp8_param": True},
        {"enclosing": True, "first_last_bf16": True, "mtp_bf16": True},
    ),
    "fp8_param_follows_model_init": (
        {"fp8_param": True, "param_storage_follows_model_init": True},
        {"enclosing": True, "first_last_bf16": False, "mtp_bf16": False},
    ),
    "fp8_param_false": (
        {"fp8_param": False},
        {"enclosing": False, "first_last_bf16": False, "mtp_bf16": False},
    ),
}


class TestUnalignedShardStoragePolicy:
    """Constructs single inference linears whose local weight TE cannot store in MXFP8.

    Such a weight is built in BF16 whatever the storage policy; it is marked for MCore MXFP8
    quantization exactly when the resolved policy (global or per-module) selects MXFP8 storage.
    """

    in_proj_name = "decoder.layers.1.mixer.in_proj"
    out_proj_name = "decoder.layers.1.mixer.out_proj"

    def _config(self, tp_size, storage):
        options = _STORAGE_POLICIES[storage][0]
        recipe = None
        if options is not None:
            recipe = RecipeConfig.from_config_dict(
                {
                    "configs": {
                        "mxfp8": {
                            "transformer_engine_config_type": "TEQuantizationParams",
                            "training_recipe": {"fp8_quantization_recipe": "mxfp8", **options},
                        }
                    },
                    "matchers": {
                        "mixer": {
                            "type": "glob",
                            "pattern": "*.mixer.*",
                            "config": "mxfp8",
                            "enabled": True,
                        }
                    },
                }
            )
        return _make_base_config(
            num_layers=3,
            fp8="e4m3",
            fp8_recipe="mxfp8",
            fp8_param=True,
            inference_grouped_gemm_backend="torch",
            quant_recipe=recipe,
            tensor_model_parallel_size=tp_size,
            sequence_parallel=tp_size > 1,
        )

    def _build_linears(self, config, enclosing, in_proj_rows):
        from megatron.core.tensor_parallel.inference_layers import (
            InferenceLayerNormColumnParallelLinear,
            InferenceRowParallelLinear,
        )

        common = dict(config=config, init_method=torch.nn.init.normal_, bias=False, is_expert=False)
        init_context = get_fp8_context(config, 1, is_init=True) if enclosing else nullcontext()
        with torch.no_grad(), init_context:
            in_proj = InferenceLayerNormColumnParallelLinear(
                config.hidden_size,
                in_proj_rows,
                gather_output=False,
                skip_bias_add=False,
                name=self.in_proj_name,
                **common,
            )
            # Row-parallel with an unaligned local input dimension: MCore MXFP8 cannot hold it.
            out_proj = InferenceRowParallelLinear(
                4112,
                config.hidden_size,
                input_is_parallel=True,
                skip_bias_add=True,
                name=self.out_proj_name,
                **common,
            )
        return in_proj, out_proj

    @pytest.mark.parametrize("enclosing", ["enclosing", "first_last_bf16", "mtp_bf16"])
    @pytest.mark.parametrize("storage", list(_STORAGE_POLICIES))
    def test_unaligned_shard_builds_in_bf16(self, tp_size, storage, enclosing):
        from megatron.core.extensions.transformer_engine import TEQuantizationParams
        from megatron.core.inference.quantization.utils import (
            MCORE_MXFP8_DEFERRED_ATTR,
            quantize_model_to_mxfp8,
        )
        from megatron.core.quantization.utils import get_quant_config_or_none

        stores_mxfp8 = _STORAGE_POLICIES[storage][1][enclosing]
        config = self._config(tp_size, storage)
        if enclosing == "mtp_bf16":
            config = copy.deepcopy(config)
            config.fp8 = None
        # 4112 rows: not a multiple of 32 at TP1/2/4 (a multiple of 16 only at TP1/2).
        in_proj, out_proj = self._build_linears(config, enclosing == "enclosing", 4112)

        for layer in (in_proj, out_proj):
            assert type(layer.weight) is torch.nn.Parameter
            assert layer.weight.dtype == torch.bfloat16
        assert getattr(in_proj.weight, MCORE_MXFP8_DEFERRED_ATTR, False) == stores_mxfp8
        assert not getattr(out_proj.weight, MCORE_MXFP8_DEFERRED_ATTR, False)
        # The parsed per-module recipe is kept unchanged after construction.
        quant_config = get_quant_config_or_none(self.in_proj_name, config.quant_recipe)
        expected_qparams = (
            None
            if quant_config is None
            else TEQuantizationParams.parse_from_config(quant_config, model_config=config)
        )
        assert in_proj.te_quant_params == expected_qparams

        model = torch.nn.ModuleDict({"in_proj": in_proj, "out_proj": out_proj}).cuda().eval()
        quantize_model_to_mxfp8(model, backend="triton")
        assert isinstance(in_proj.weight, MXFP8Tensor) == stores_mxfp8
        assert not isinstance(out_proj.weight, MXFP8Tensor)
        if stores_mxfp8:
            assert in_proj.weight.shape == (4112 // tp_size, config.hidden_size)
            x = torch.randn(3, 1, config.hidden_size, device="cuda", dtype=torch.bfloat16)
            assert mm_mxfp8(x, in_proj.weight).shape == (3, 1, 4112 // tp_size)

    @pytest.mark.parametrize("storage", ["inherited", "fp8_param"])
    def test_aligned_shard_keeps_te_mxfp8_storage(self, tp_size, storage):
        """Control: an aligned shard under the same policy is still stored by TE in MXFP8."""
        from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Tensor as TEMXFP8Tensor

        from megatron.core.inference.quantization.utils import MCORE_MXFP8_DEFERRED_ATTR

        config = self._config(tp_size, storage)
        in_proj, _ = self._build_linears(config, True, 4096)
        assert isinstance(in_proj.weight, TEMXFP8Tensor)
        assert not getattr(in_proj.weight, MCORE_MXFP8_DEFERRED_ATTR, False)
