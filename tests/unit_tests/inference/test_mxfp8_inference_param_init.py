# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""MXFP8 inference model construction with quantized TE parameters."""

from unittest.mock import Mock

import pytest
import torch

from megatron.core.fp8_utils import get_fp8_context
from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor
from megatron.core.inference.quantization.utils import quantize_model_to_mxfp8
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import init_method_normal, is_te_min_version, unwrap_model
from megatron.training.argument_utils import tokenizer_config_from_args
from tests.unit_tests.test_utilities import Utils

try:
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Tensor as TEMXFP8Tensor

    from megatron.core.tensor_parallel.inference_layers import (
        InferenceLayerNormColumnParallelLinear,
    )

    HAVE_TE = True
except ImportError:
    HAVE_TE = False

_TP = 2

requires_mxfp8_tp2 = [
    pytest.mark.launch_on_gb200,
    pytest.mark.skipif(not HAVE_TE, reason="Transformer Engine is required"),
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
        reason="MXFP8 requires Blackwell",
    ),
    pytest.mark.skipif(Utils.world_size < _TP, reason=f"requires {_TP} GPUs"),
]


def _apply(marks):
    def wrap(fn):
        for mark in reversed(marks):
            fn = mark(fn)
        return fn

    return wrap


@_apply(requires_mxfp8_tp2)
def test_get_model_for_inference_builds_rowwise_only_mxfp8_params(monkeypatch, run_config):
    """Inference never runs backward, so TE quantized params must skip the column-wise copy."""
    from megatron.inference import utils
    from megatron.training.arguments import validate_args
    from tests.unit_tests.test_argument_utils import _minimal_training_args

    Utils.initialize_model_parallel(tensor_model_parallel_size=_TP)
    try:
        args = _minimal_training_args(monkeypatch)
        args.freeze_base_model_for_mtp = False
        args.gradient_accumulation_fusion = False
        args.num_layers = 1
        args.hidden_size = 256
        args.ffn_hidden_size = 1024
        args.num_attention_heads = 4
        args.world_size = Utils.world_size
        args.tensor_model_parallel_size = _TP
        args.sequence_parallel = True
        args.bf16 = True
        args.normalization = "RMSNorm"
        args.add_bias_linear = False
        args.add_qkv_bias = False
        args.transformer_impl = "inference_optimized"
        args.fp8 = "e4m3"
        args.fp8_recipe = "mxfp8"
        args.fp8_param_gather = True
        # Inference entry points validate --fp8-param-gather without an optimizer.
        with torch.no_grad():
            args = validate_args(args)
        args.model_provider = "gpt"
        args.padded_vocab_size = 1024
        args.load = "unused-test-checkpoint"
        run_config.checkpoint.load = args.load
        args.inference_ckpt_non_strict = False
        pg = ProcessGroupCollection.use_mpu_process_groups()
        model_parallel_cuda_manual_seed(123)
        monkeypatch.setattr(utils, "get_args", lambda: args)
        monkeypatch.setattr(utils, "load_checkpoint", Mock())
        run_config.tokenizer = tokenizer_config_from_args(args)

        # Record the TE parameter storage before it is converted to MCore MXFP8.
        te_weights = {}
        quantize = utils.quantize_model_to_mxfp8

        def record_then_quantize(model, *a, **kw):
            for name, param in model.named_parameters():
                if isinstance(param, TEMXFP8Tensor):
                    te_weights[name] = param
            return quantize(model, *a, **kw)

        monkeypatch.setattr(utils, "quantize_model_to_mxfp8", record_then_quantize)

        # Called with autograd enabled, like the serving entry point.
        assert torch.is_grad_enabled()
        model = utils.get_model_for_inference(pg_collection=pg)

        assert te_weights, "expected TE MXFP8 parameters"
        for name, weight in te_weights.items():
            assert weight._rowwise_data is not None, name
            assert weight._columnwise_data is None, f"{name} has an unused column-wise copy"
        fc1 = unwrap_model(model).decoder.layers[0].mlp.linear_fc1
        assert isinstance(fc1.weight, MXFP8Tensor)
    finally:
        Utils.destroy_model_parallel()


@_apply(requires_mxfp8_tp2)
@pytest.mark.skipif(
    HAVE_TE and not is_te_min_version("2.22.0.dev0"),
    reason="MXFP8 tensors with a first dim that is not a multiple of 32 need TE >= 2.22",
)
def test_mxfp8_column_parallel_shard_with_partial_block_boots_at_tp2():
    """A TP shard whose out dim is not a multiple of 32: (18528 / 2, 3072) = (9264, 3072)."""
    hidden, out_features = 3072, 18528
    Utils.initialize_model_parallel(tensor_model_parallel_size=_TP)
    try:
        model_parallel_cuda_manual_seed(123)
        pg = ProcessGroupCollection.use_mpu_process_groups()
        config = TransformerConfig(
            num_layers=1,
            hidden_size=hidden,
            num_attention_heads=24,
            tensor_model_parallel_size=_TP,
            sequence_parallel=True,
            normalization="RMSNorm",
            add_bias_linear=False,
            transformer_impl="inference_optimized",
            fp8="e4m3",
            fp8_recipe="mxfp8",
            fp8_param=True,
            bf16=True,
            params_dtype=torch.bfloat16,
        )
        container = torch.nn.Module()
        with torch.no_grad(), get_fp8_context(config, is_init=True):
            container.fc1 = InferenceLayerNormColumnParallelLinear(
                hidden,
                out_features,
                config=config,
                init_method=init_method_normal(0.02),
                gather_output=False,
                bias=False,
                skip_bias_add=False,
                is_expert=False,
                tp_group=pg.tp,
            )
        fc1 = container.fc1.eval()
        assert isinstance(fc1.weight, TEMXFP8Tensor)
        assert tuple(fc1.weight.shape) == (out_features // _TP, hidden)
        assert fc1.weight._columnwise_data is None
        weight_bf16 = fc1.weight.dequantize()

        quantize_model_to_mxfp8(container, backend="triton")
        assert isinstance(fc1.weight, MXFP8Tensor)
        assert tuple(fc1.weight.shape) == (out_features // _TP, hidden)

        # Sequence-parallel input shard -> full-sequence, column-parallel output shard.
        x = torch.randn(4, 1, hidden, dtype=torch.bfloat16, device="cuda")
        with torch.no_grad():
            out, _ = fc1(x)
            assert out.shape == (4 * _TP, 1, out_features // _TP)
            assert torch.isfinite(out).all()
            x_full = torch.empty(4 * _TP, 1, hidden, dtype=x.dtype, device=x.device)
            torch.distributed.all_gather_into_tensor(x_full, x, group=pg.tp)
            x_norm = torch.nn.functional.rms_norm(
                x_full.float(), (hidden,), fc1.layer_norm_weight.float(), fc1.eps
            )
            ref = x_norm @ weight_bf16.float().t()
        # Both GEMM operands are MXFP8-quantized; compare at quantization-noise level, and check
        # the rows of the partial last 32-row weight block separately.
        tail = slice(out_features // _TP // 32 * 32, None)
        rel = (out.float() - ref).norm() / ref.norm()
        rel_tail = (out[..., tail].float() - ref[..., tail]).norm() / ref[..., tail].norm()
        assert rel < 0.08, f"relative error {rel:.3e}"
        assert rel_tail < 0.08, f"tail relative error {rel_tail:.3e}"
    finally:
        Utils.destroy_model_parallel()
