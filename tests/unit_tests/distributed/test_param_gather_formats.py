# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Tests for the formats that say how DDP stores each parameter in param_data."""

from contextlib import ExitStack
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from megatron.core.quantization.param_gather_formats import (
    BlockwiseFP8ParamGatherFormat,
    GroupedPlainParamGatherFormat,
    MXFP8ParamGatherFormat,
    NVFP4ParamGatherFormat,
    PlainParamGatherFormat,
    TensorwiseFP8ParamGatherFormat,
    check_param_formats,
    infer_param_format,
)

_MODULE = "megatron.core.quantization.param_gather_formats"

# Which TE type predicates hold for each kind of parameter.
_KINDS = {
    "bf16": {},
    "grouped_bf16": {"is_grouped_tensor"},
    "fp8": {"is_float8tensor"},
    "grouped_fp8": {"is_grouped_tensor", "is_grouped_tensor_with_quantized_storage"},
    "blockwise_fp8": {"is_float8tensor", "is_blockwise_float8tensor"},
    "grouped_blockwise_fp8": {
        "is_grouped_tensor",
        "is_grouped_tensor_with_quantized_storage",
        "is_grouped_blockwise_float8tensor",
    },
    "mxfp8": {"is_float8tensor", "is_mxfp8tensor"},
    "grouped_mxfp8": {
        "is_grouped_tensor",
        "is_grouped_tensor_with_quantized_storage",
        "is_grouped_mxfp8tensor",
    },
    "nvfp4": {"is_nvfp4tensor"},
    "grouped_nvfp4": {
        "is_grouped_tensor",
        "is_grouped_tensor_with_quantized_storage",
        "is_grouped_nvfp4tensor",
    },
}
_PREDICATES = sorted(set().union(*_KINDS.values()))


def _patch_kinds(stack, kind_of_param):
    """Make the TE type predicates report ``kind_of_param[param]`` for each parameter."""
    for predicate in _PREDICATES:
        stack.enter_context(
            mock.patch(
                f"{_MODULE}.{predicate}",
                side_effect=lambda param, predicate=predicate: predicate
                in _KINDS[kind_of_param[param]],
            )
        )


def _config(reuse_grad_buf=False, fp4_param_gather=False):
    return SimpleNamespace(
        reuse_grad_buf_for_mxfp8_param_ag=reuse_grad_buf, fp4_param_gather=fp4_param_gather
    )


@pytest.mark.parametrize(
    "kind, reuse_grad_buf, fp4_param_gather, expected",
    [
        ("bf16", False, False, PlainParamGatherFormat()),
        ("bf16", True, False, PlainParamGatherFormat()),
        ("grouped_bf16", False, False, GroupedPlainParamGatherFormat()),
        ("fp8", False, False, TensorwiseFP8ParamGatherFormat()),
        ("grouped_fp8", False, False, TensorwiseFP8ParamGatherFormat()),
        ("blockwise_fp8", False, False, BlockwiseFP8ParamGatherFormat()),
        ("grouped_blockwise_fp8", False, False, BlockwiseFP8ParamGatherFormat()),
        ("mxfp8", False, False, MXFP8ParamGatherFormat(reuse_grad_buffer=False)),
        ("mxfp8", True, False, MXFP8ParamGatherFormat(reuse_grad_buffer=True)),
        ("grouped_mxfp8", True, False, MXFP8ParamGatherFormat(reuse_grad_buffer=True)),
        ("nvfp4", False, True, NVFP4ParamGatherFormat()),
        ("grouped_nvfp4", True, True, NVFP4ParamGatherFormat()),
        ("mxfp8", True, True, MXFP8ParamGatherFormat(reuse_grad_buffer=True)),
        # In an MXFP8 model with grad-buffer reuse, other FP8 params also gather a BF16 copy.
        ("fp8", True, False, MXFP8ParamGatherFormat(reuse_grad_buffer=True)),
        ("blockwise_fp8", True, False, MXFP8ParamGatherFormat(reuse_grad_buffer=True)),
        # In an FP4 model they do not; check_param_formats rejects them.
        ("fp8", True, True, TensorwiseFP8ParamGatherFormat()),
    ],
)
def test_infer_param_format(kind, reuse_grad_buf, fp4_param_gather, expected):
    param = torch.nn.Parameter(torch.zeros(4, 4))
    with ExitStack() as stack:
        _patch_kinds(stack, {param: kind})
        param_format = infer_param_format(param, _config(reuse_grad_buf, fp4_param_gather))
    assert param_format == expected
    assert hash(param_format) == hash(expected)


def test_mxfp8_grouping_ignores_reuse_grad_buf():
    param = torch.nn.Parameter(torch.zeros(4, 4))
    with ExitStack() as stack:
        _patch_kinds(stack, {param: "mxfp8"})
        without_config = infer_param_format(param)
        with_config = infer_param_format(param, _config(reuse_grad_buf=True))
    assert (
        without_config.param_storage_dtype(param)
        == with_config.param_storage_dtype(param)
        == torch.uint8
    )
    assert not without_config.packed and not with_config.packed


def test_nvfp4_slot_holds_packed_bytes():
    param = torch.nn.Parameter(torch.zeros(8, 16))
    with mock.patch(
        f"{_MODULE}.get_nvfp4_rowwise_packed_shape",
        side_effect=lambda shape: torch.Size([*shape[:-1], shape[-1] // 2]),
    ):
        assert NVFP4ParamGatherFormat().param_storage_shape(param) == torch.Size([8, 8])
    assert NVFP4ParamGatherFormat().param_storage_numel(param) == 64


def test_plain_attach_moves_values_into_param_data():
    param = torch.nn.Parameter(torch.arange(6, dtype=torch.float32).reshape(2, 3))
    param_data = torch.zeros(10)
    PlainParamGatherFormat().attach(param, param_data[2:8].view(2, 3))
    assert param.data.data_ptr() == param_data[2:].data_ptr()
    assert torch.equal(param_data[2:8], torch.arange(6, dtype=torch.float32))


def test_plain_unpack_copies_into_redirected_storage():
    # Inference packing may point param.data elsewhere; the gathered values still reach it.
    param = torch.nn.Parameter(torch.zeros(2, 2))
    gathered = torch.arange(4, dtype=torch.float32)
    PlainParamGatherFormat().unpack([param], [gathered])
    assert torch.equal(param.data.view(-1), gathered)


def test_mxfp8_unpack_requantizes_gathered_copies():
    params = [torch.nn.Parameter(torch.zeros(2, 2)) for _ in range(2)]
    views = [torch.ones(2, 2), torch.ones(4)]
    with mock.patch(f"{_MODULE}.copy_tensors_to_quantized_params") as copy:
        MXFP8ParamGatherFormat(reuse_grad_buffer=True).unpack(params, views)
    copy.assert_called_once()
    assert copy.call_args.args[0] == params
    assert [view.shape for view in copy.call_args.args[1]] == [torch.Size([4])] * 2


@pytest.mark.parametrize(
    "formats, reuse_grad_buf, error",
    [
        ([NVFP4ParamGatherFormat(), MXFP8ParamGatherFormat(reuse_grad_buffer=True)], True, None),
        ([TensorwiseFP8ParamGatherFormat()], True, "quantized params must be NVFP4 or MXFP8"),
        ([BlockwiseFP8ParamGatherFormat()], True, "quantized params must be NVFP4 or MXFP8"),
        ([MXFP8ParamGatherFormat(reuse_grad_buffer=False)], False, "require reuse_grad_buf"),
    ],
)
def test_fp4_models_reject_formats_their_optimizer_cannot_update(formats, reuse_grad_buf, error):
    params_with_names = [(torch.nn.Parameter(torch.zeros(2)), f"p{i}") for i in range(len(formats))]
    config = _config(reuse_grad_buf=reuse_grad_buf, fp4_param_gather=True)
    if error is None:
        check_param_formats(params_with_names, formats, config)
    else:
        with pytest.raises(ValueError, match=error):
            check_param_formats(params_with_names, formats, config)


def test_check_param_formats_ignores_models_without_fp4_param_gather():
    params_with_names = [(torch.nn.Parameter(torch.zeros(2)), "p0")]
    check_param_formats(params_with_names, [TensorwiseFP8ParamGatherFormat()], _config())


def test_mxfp8_models_reject_nvfp4_params_without_fp4_param_gather():
    # Without fp4_param_gather the optimizer never re-quantizes NVFP4 params, so an NVFP4
    # quant_recipe entry in an MXFP8 model would keep stale weights. BufferKey puts the NVFP4
    # params in their own buffer, so the check must not depend on MXFP8 params sharing it.
    params_with_names = [(torch.nn.Parameter(torch.zeros(2)), "nvfp4_weight")]
    with pytest.raises(ValueError, match="require fp4_param_gather"):
        check_param_formats(
            params_with_names, [NVFP4ParamGatherFormat()], _config(reuse_grad_buf=True)
        )
