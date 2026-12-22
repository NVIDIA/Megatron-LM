# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Transformer Engine formats for DDP's param_data, and the resolver that picks a parameter's.

DDP lays out and all-gathers param_data without knowing what its bytes mean; see
``megatron.core.distributed.param_gather_format``. The formats here attach TE parameters to their
slots in param_data and finish them after the all-gather.
"""

from dataclasses import dataclass
from typing import Iterable, List, Tuple

import torch

from ..distributed.param_gather_format import ParamGatherFormat, PlainParamGather
from ..fp4_utils import (
    get_nvfp4_rowwise_packed_shape,
    is_grouped_nvfp4tensor,
    is_nvfp4tensor,
    modify_grouped_nvfp4_rowwise_storage,
    modify_nvfp4_rowwise_storage,
)
from ..fp8_utils import (
    copy_tensors_to_quantized_params,
    is_float8tensor,
    is_grouped_mxfp8tensor,
    is_grouped_tensor,
    is_grouped_tensor_with_quantized_storage,
    is_mxfp8tensor,
    modify_grouped_tensor_rowwise_storage,
    modify_underlying_storage,
    post_all_gather_processing,
)


def uses_quantized_storage(param: torch.nn.Parameter) -> bool:
    """Return whether the parameter owns TE quantized storage instead of plain tensor storage."""
    # In TE2, is_float8tensor() checks QuantizedTensor, so it includes plain MXFP8Tensor.
    # Grouped quantized params are GroupedTensor wrappers, so check their backing storage.
    return (
        is_float8tensor(param)
        or is_nvfp4tensor(param)
        or is_grouped_tensor_with_quantized_storage(param)
    )


def _check_rowwise_data_remapped(param: torch.nn.Parameter, view: torch.Tensor, kind: str) -> None:
    rowwise_data = getattr(param, "rowwise_data", None)
    if rowwise_data is None or rowwise_data.data_ptr() != view.view(-1).data_ptr():
        raise RuntimeError(f"Failed to remap {kind} storage into DDP param_data.")


class GroupedPlainParamGather(ParamGatherFormat):
    """A high-precision TE GroupedTensor: its rowwise storage is a view of param_data.

    The GroupedTensor wrapper and its metadata are kept; only the backing storage is remapped.
    """

    def attach(self, param: torch.nn.Parameter, view: torch.Tensor) -> None:
        modify_grouped_tensor_rowwise_storage(param, view)
        _check_rowwise_data_remapped(param, view, "high-precision TE GroupedTensor parameter")


class FP8ParamGather(ParamGatherFormat):
    """A TE FP8 tensor whose quantized bytes are gathered in place.

    Covers tensorwise and blockwise FP8. After the all-gather, TE builds the transposed or
    columnwise copy from the gathered rowwise bytes.
    """

    quantized = True

    def param_dtype(self, param: torch.nn.Parameter) -> torch.dtype:
        return torch.uint8

    def attach(self, param: torch.nn.Parameter, view: torch.Tensor) -> None:
        if is_grouped_tensor(param):
            raise RuntimeError("Unsupported single grouped quantized parameter recipe.")
        modify_underlying_storage(param, view)

    def unpack(self, params: List[torch.nn.Parameter], views: List[torch.Tensor]) -> None:
        post_all_gather_processing(params)


class NVFP4ParamGather(ParamGatherFormat):
    """A TE NVFP4 tensor, plain or grouped, whose packed rowwise bytes are gathered in place.

    NVFP4 packs two FP4 values into one byte, so the parameter's slot in param_data holds half as
    many elements as the parameter and its gradient.
    """

    packed = True
    quantized = True

    def param_dtype(self, param: torch.nn.Parameter) -> torch.dtype:
        return torch.uint8

    def param_shape(self, param: torch.nn.Parameter) -> torch.Size:
        assert (
            param.data.nelement() % 2 == 0
        ), f"NVFP4 requires even numel for packing, got {param.data.nelement()}"
        return get_nvfp4_rowwise_packed_shape(param.data.shape)

    def attach(self, param: torch.nn.Parameter, view: torch.Tensor) -> None:
        if is_grouped_tensor(param):
            modify_grouped_nvfp4_rowwise_storage(param, view)
            _check_rowwise_data_remapped(param, view, "grouped NVFP4 rowwise")
        else:
            modify_nvfp4_rowwise_storage(param, view)

    def unpack(self, params: List[torch.nn.Parameter], views: List[torch.Tensor]) -> None:
        post_all_gather_processing(params)


@dataclass(frozen=True)
class MXFP8ParamGather(ParamGatherFormat):
    """A TE MXFP8 tensor, plain or grouped.

    Its param_data lives inside grad_data. With ``reuse_grad_buffer``, param_data holds a BF16
    copy of the weight, which is quantized into TE's own storage after the all-gather; the
    borrowed gradient memory is then zeroed. In an MXFP8 model with that flag, any other FP8
    parameter, e.g., from a quant_recipe entry, travels the same way.
    """

    reuse_grad_buffer: bool

    quantized = True
    shares_grad_memory = True

    @property
    def gathers_high_precision_copy(self) -> bool:
        """With grad-buffer reuse, param_data holds a BF16 copy of the weight."""
        return self.reuse_grad_buffer

    def param_dtype(self, param: torch.nn.Parameter) -> torch.dtype:
        return torch.uint8

    def attach(self, param: torch.nn.Parameter, view: torch.Tensor) -> None:
        # DDP attaches only parameters whose slot holds their own storage, i.e., without
        # grad-buffer reuse.
        if is_grouped_tensor(param):
            raise RuntimeError(
                "Single grouped MXFP8 params require reuse_grad_buf_for_mxfp8_param_ag=True."
            )
        modify_underlying_storage(param, view)

    def unpack(self, params: List[torch.nn.Parameter], views: List[torch.Tensor]) -> None:
        if self.reuse_grad_buffer:
            # Cast all parameters in one call: these casts are small, so the per-param cost of
            # issuing them is worth avoiding.
            copy_tensors_to_quantized_params(params, [view.view(-1) for view in views])
        else:
            post_all_gather_processing(params)


def infer_param_format(param: torch.nn.Parameter, ddp_config=None) -> ParamGatherFormat:
    """Return how DDP stores ``param`` in param_data, from the parameter's type.

    Args:
        param: A parameter that DDP manages.
        ddp_config: The DistributedDataParallelConfig. The format's buffer grouping
            (``param_dtype`` and ``packed``) does not depend on it, so it may be None when only
            those are needed.
    """
    reuse_grad_buffer = bool(getattr(ddp_config, 'reuse_grad_buf_for_mxfp8_param_ag', False))
    fp4_param_gather = bool(getattr(ddp_config, 'fp4_param_gather', False))
    if is_nvfp4tensor(param) or is_grouped_nvfp4tensor(param):
        return NVFP4ParamGather()
    if is_mxfp8tensor(param) or is_grouped_mxfp8tensor(param):
        return MXFP8ParamGather(reuse_grad_buffer=reuse_grad_buffer)
    if uses_quantized_storage(param):
        if reuse_grad_buffer and not fp4_param_gather:
            return MXFP8ParamGather(reuse_grad_buffer=True)
        return FP8ParamGather()
    if is_grouped_tensor(param):
        return GroupedPlainParamGather()
    return PlainParamGather()


def check_param_formats(
    params_with_names: Iterable[Tuple[torch.nn.Parameter, str]],
    param_formats: List[ParamGatherFormat],
    ddp_config,
) -> None:
    """Reject combinations of parameter formats in one buffer that DDP cannot gather.

    Args:
        params_with_names: The buffer's parameters and their names.
        param_formats: The format of each parameter, in the same order.
        ddp_config: The DistributedDataParallelConfig.
    """
    params_with_names = list(params_with_names)
    if ddp_config.fp4_param_gather:
        other_quantized = [
            name
            for (_, name), param_format in zip(params_with_names, param_formats)
            if param_format.quantized
            and not isinstance(param_format, (NVFP4ParamGather, MXFP8ParamGather))
        ]
        if other_quantized:
            # The FP4 optimizer path re-quantizes NVFP4 params from their main params and
            # stages MXFP8 params through the grad buffer; a param in another quantized
            # format (e.g. tensorwise FP8 from a quant_recipe entry) would get its FP32
            # main param copied straight into its uint8 storage.
            raise ValueError(
                "With fp4_param_gather, quantized params must be NVFP4 or MXFP8; found other "
                f"quantized params: {other_quantized[:4]}. Use fp8_quantization_recipe mxfp8 "
                "for quant_recipe entries that set fp8_param in an FP4 model."
            )
        if (
            any(isinstance(param_format, MXFP8ParamGather) for param_format in param_formats)
            and not ddp_config.reuse_grad_buf_for_mxfp8_param_ag
        ):
            # The FP4 optimizer path re-quantizes only the NVFP4 params from their main params,
            # so MXFP8 params would never receive their updated values.
            raise ValueError(
                "MXFP8 params in an FP4 model (a quant_recipe entry with fp8_quantization_recipe "
                "mxfp8 and fp8_param) with fp4_param_gather require "
                "reuse_grad_buf_for_mxfp8_param_ag."
            )
