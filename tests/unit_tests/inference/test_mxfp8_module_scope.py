# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Module scope of inference-optimized MCore MXFP8 under a per-module precision file.

examples/quantization/mxfp8_moe_experts_and_ssm_in_proj.yaml quantizes the MoE routed and
shared experts and the SSM mixer in_proj; with keep_mtp_in_bf16 the MTP layers stay BF16.
These tests build a small hybrid MoE model with MTP, convert it the way inference does, and
check the exact set of MCore MXFP8 weights. The SSM in_proj is sized so that TE cannot store it
in MXFP8 (rows not a multiple of 32), as a tensor-parallel shard of it can be: it must be built
in BF16 and still end up as an MCore MXFP8 weight that runs the MXFP8 GEMM.
"""

import os
import re

import pytest
import torch

from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor
from megatron.core.inference.quantization.utils import mm_mxfp8
from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_inference_stack_spec
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.quantization.utils import load_quantization_recipe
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


class TestMXFP8ModuleScope:
    def _build(self, tp_size):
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
            quant_recipe=load_quantization_recipe(RECIPE),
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

    def test_only_experts_and_ssm_in_proj_are_mxfp8(self, tp_size):
        model = self._build(tp_size)
        mxfp8, bf16 = set(), set()
        for name, value in _weights(model):
            if not isinstance(value, MXFP8Tensor) and value.dim() < 2:
                continue
            (mxfp8 if isinstance(value, MXFP8Tensor) else bf16).add(name)

        expected = {n for n in mxfp8 | bf16 if _SELECTED.search(n) and not _in_mtp(n)}
        assert mxfp8 == expected
        # Every selected category is present, and the main decoder's other linears and the
        # whole MTP block (including its experts) are BF16.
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
        assert not any(_in_mtp(n) for n in mxfp8)

    def test_selected_unaligned_in_proj_runs_mxfp8_gemm(self, tp_size):
        model = self._build(tp_size)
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
