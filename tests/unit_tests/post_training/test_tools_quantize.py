# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Unit tests for tools/post_training/quantize.py, HybridModelBuilder spec, and state_dict hooks."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from megatron.core.post_training.modelopt.gpt.state_dict_hooks import (
    mcore_gpt_load_te_state_dict_pre_hook,
)
from megatron.training.models.transforms import ModelTransformConfig


def test_state_dict_pre_hook_rewrites_mamba_bias_and_gdn_layernorms():
    state_dict = {
        "decoder.layers.0.mixer.in_proj.layer_norm_weight": "mamba_w",
        "decoder.layers.0.mixer.in_proj.layer_norm_bias": "mamba_b",
        "decoder.layers.1.self_attention.in_proj.layer_norm_weight": "gdn_w",
        "decoder.layers.1.self_attention.in_proj.layer_norm_bias": "gdn_b",
    }
    mcore_gpt_load_te_state_dict_pre_hook(state_dict, "", {}, True, [], [], [])
    assert state_dict == {
        "decoder.layers.0.norm.weight": "mamba_w",
        "decoder.layers.0.norm.bias": "mamba_b",
        "decoder.layers.1.input_layernorm.weight": "gdn_w",
        "decoder.layers.1.input_layernorm.bias": "gdn_b",
    }


@pytest.mark.parametrize(
    "default_te_spec,force_local_attention,moe_grouped_gemm",
    [(False, False, True), (False, True, False), (True, False, True)],
)
def test_hybrid_stack_spec_transformations_aligned_between_builders(
    default_te_spec, force_local_attention, moe_grouped_gemm
):
    from megatron.bridge.models.common.hybrid import hybrid_builder
    from megatron.training.models import hybrid as training_hybrid

    transforms = ModelTransformConfig(
        default_te_spec=default_te_spec,
        force_local_attention=force_local_attention,
        moe_grouped_gemm=moe_grouped_gemm,
    )
    fake_cfg = SimpleNamespace(
        transformer=SimpleNamespace(
            transformer_impl="transformer_engine", rmsnorm_impl="te", wide_residual=None
        ),
        hybrid_stack_spec=None,
        transformations=transforms,
        restore_modelopt_state=False,
    )
    expected_kwargs = {
        "local_core_attention": force_local_attention,
        "remap_te_layernorm": not default_te_spec,
        "use_default_te_spec": default_te_spec,
        "moe_grouped_gemm": moe_grouped_gemm,
    }
    with (
        patch.object(hybrid_builder, "get_hybrid_stack_modelopt_spec") as bridge_spec,
        patch.object(training_hybrid, "get_hybrid_stack_modelopt_spec") as train_spec,
    ):
        hybrid_builder.get_default_hybrid_stack_spec(fake_cfg)
        training_hybrid.resolve_hybrid_stack_spec(fake_cfg)
    bridge_spec.assert_called_once_with(**expected_kwargs)
    train_spec.assert_called_once_with(**expected_kwargs)


def test_validate_ptq_args_and_load_flag_conflicts():
    from tools.post_training import quantize as ptq

    # --quant-cfg populates --export-quant-cfg alias.
    args = ptq.build_bridge_arg_parser().parse_args(
        ["--hf-model", "Qwen/Qwen3-0.6B", "--quant-cfg", "FP8_DEFAULT_CFG"]
    )
    ptq.validate_ptq_args(args)
    assert args.export_quant_cfg == "FP8_DEFAULT_CFG"

    # Mismatched --references length raises.
    bad_ref = ptq.build_bridge_arg_parser().parse_args(
        ["--hf-model", "Qwen/Qwen3-0.6B", "--prompts", "a|b", "--references", "only_one"]
    )
    with pytest.raises(ValueError, match="--references has 1 entries"):
        ptq.validate_ptq_args(bad_ref)

    # CP divisibility check raises when calib_max_sequence_length % (2 * cp) != 0.
    bad_cp = ptq.build_bridge_arg_parser().parse_args(
        [
            "--hf-model",
            "Qwen/Qwen3-0.6B",
            "--export-quant-cfg",
            "FP8_DEFAULT_CFG",
            "--cp-size",
            "4",
            "--calib-max-sequence-length",
            "100",
        ]
    )
    with pytest.raises(ValueError, match="multiple of 2"):
        ptq.validate_ptq_args(bad_cp)

    # --hf-model --load rejects build-only flags that load_megatron_model would ignore.
    conflict = ptq.build_bridge_arg_parser().parse_args(
        [
            "--hf-model",
            "Qwen/Qwen3-0.6B",
            "--load",
            "/tmp/ckpt",
            "--export-default-te-spec",
            "--seq-length",
            "2048",
        ]
    )
    with pytest.raises(ValueError, match="--export-default-te-spec, --seq-length"):
        ptq.validate_ptq_args(conflict)

    # --auto-quantize-bits rejects PP > 1.
    bad_pp = ptq.build_bridge_arg_parser().parse_args(
        ["--hf-model", "Qwen/Qwen3-0.6B", "--auto-quantize-bits", "4.8", "--pp-size", "2"]
    )
    with pytest.raises(ValueError, match="pipeline-model-parallel-size=1"):
        ptq.validate_ptq_args(bad_pp)


def test_build_quantization_config_deepcopy_and_compress_kv_rejection():
    from tools.post_training import quantize as ptq

    base_cfg = {
        "quant_cfg": [{"quantizer_name": "*weight_quantizer", "enable": True}],
        "algorithm": "max",
    }
    with patch.object(ptq, "get_quant_cfg_choices", return_value={"FAKE_CFG": base_cfg}):
        args = ptq.build_bridge_arg_parser().parse_args(
            [
                "--hf-model",
                "Qwen/Qwen3-0.6B",
                "--export-quant-cfg",
                "FAKE_CFG",
                "--disable-qkv-quant",
                "--weight-only",
            ]
        )
        resolved = ptq.build_quantization_config(args)

    # Original config in registry must not be mutated.
    assert len(base_cfg["quant_cfg"]) == 1
    names = [e["quantizer_name"] for e in resolved["quant_cfg"]]
    assert "*linear_qkv*" in names
    assert "*input_quantizer" in names

    # --compress + enabled KV-cache quantizer must raise.
    kv_cfg = {
        "quant_cfg": [
            {"quantizer_name": "*weight_quantizer", "enable": True},
            {"quantizer_name": "*[kv]_bmm_quantizer", "enable": True},
        ],
        "algorithm": "max",
    }
    with patch.object(ptq, "get_quant_cfg_choices", return_value={"FAKE_KV_CFG": kv_cfg}):
        args_kv = ptq.build_bridge_arg_parser().parse_args(
            ["--hf-model", "Qwen/Qwen3-0.6B", "--export-quant-cfg", "FAKE_KV_CFG", "--compress"]
        )
        with pytest.raises(ValueError, match="--compress cannot be combined with KV-cache"):
            ptq.build_quantization_config(args_kv)


def test_load_plugin_modules_imports_and_fails_loudly():
    from tools.post_training import quantize as ptq

    ptq.load_plugin_modules(["json"])
    with pytest.raises(ModuleNotFoundError):
        ptq.load_plugin_modules(["nonexistent_modelopt_plugin_module_xyz"])
