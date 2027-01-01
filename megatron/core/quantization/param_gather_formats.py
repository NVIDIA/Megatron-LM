# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""How DDP stores a parameter in param_data for the all-gather.

DDP never interprets the bytes in param_data. Each parameter has a format that says what its slot
in param_data holds, how the parameter is attached to that slot, and what has to happen after the
all-gather. ``infer_param_format`` picks the format of a parameter.
"""

from dataclasses import dataclass
from typing import Iterable, List, Tuple

import torch

from ..fp4_utils import (
    get_nvfp4_rowwise_packed_shape,
    is_grouped_nvfp4tensor,
    is_nvfp4tensor,
    modify_grouped_nvfp4_rowwise_storage,
    modify_nvfp4_rowwise_storage,
)
from ..fp8_utils import (
    copy_tensors_to_quantized_params,
    is_blockwise_float8tensor,
    is_float8tensor,
    is_grouped_blockwise_float8tensor,
    is_grouped_mxfp8tensor,
    is_grouped_tensor,
    is_grouped_tensor_with_quantized_storage,
    is_mxfp8tensor,
    modify_grouped_tensor_rowwise_storage,
    modify_underlying_storage,
    post_all_gather_processing,
)


class ParamGatherFormat:
    """How one kind of parameter is stored in DDP's param_data.

    Formats without fields compare equal by type; formats with fields are frozen dataclasses,
    so formats compare and hash by value.
    """

    # Whether this parameter's slot in param_data holds fewer elements than the parameter, e.g.,
    # two FP4 values per byte. Buffers with such parameters lay out param_data separately from
    # grad_data.
    packed: bool = False

    # Whether the parameter keeps quantized storage, so that only the owner's FP32 main param
    # holds its high-precision value.
    quantized: bool = False

    # Whether a buffer holding this parameter allocates param_data inside grad_data.
    shares_grad_memory: bool = False

    # Whether param_data holds a high-precision copy that is quantized into the parameter's own
    # storage after the all-gather, instead of the parameter's storage itself.
    gathers_high_precision_copy: bool = False

    def param_storage_dtype(self, param: torch.nn.Parameter) -> torch.dtype:
        """Dtype of the parameter's storage elements in param_data, not its number format.

        It decides which buffer the parameter joins and the dtype that buffer allocates:
        ``torch.uint8`` for every quantized format and the parameter's own dtype otherwise.
        """
        return param.dtype

    def param_storage_numel(self, param: torch.nn.Parameter) -> int:
        """Number of storage elements the parameter takes in param_data.

        This equals ``param.numel()`` except for packed formats, e.g., NVFP4 stores two values
        per byte and takes half as many elements.
        """
        return param.data.nelement()

    def param_storage_shape(self, param: torch.nn.Parameter) -> torch.Size:
        """Shape of the param_data view that ``attach`` receives.

        This is the logical shape except for packed formats, e.g., NVFP4 halves the last
        dimension. Grouped tensors flatten the view, so only its element count matters for them.
        """
        return param.data.shape

    def attach(self, param: torch.nn.Parameter, view: torch.Tensor) -> None:
        """Store the parameter in ``view``, its slot in param_data.

        ``view`` becomes ``param.data`` for plain parameters and the rowwise data for TE tensors,
        and the parameter's current values are copied into it. The all-gather then writes straight
        into the parameter.
        """
        raise NotImplementedError

    def unpack(self, params: List[torch.nn.Parameter], views: List[torch.Tensor]) -> None:
        """Make ``params`` usable after the all-gather has written their slots, ``views``.

        DDP calls this once per format with all of a bucket group's parameters of that format.
        FP8 and NVFP4 rebuild the transposed or column-wise data TE keeps; MXFP8 with grad-buffer
        reuse quantizes the gathered high-precision copies into the parameters.
        """

    def __eq__(self, other) -> bool:
        return type(self) is type(other)

    def __hash__(self) -> int:
        return hash(type(self))


class PlainParamGatherFormat(ParamGatherFormat):
    """A parameter stored in its own dtype: param.data is a view of param_data."""

    def attach(self, param: torch.nn.Parameter, view: torch.Tensor) -> None:
        old_param_data = param.data
        param.data = view
        assert old_param_data._base is None
        # Copy tensor values (from initialization or checkpoint).
        param.data.detach().copy_(old_param_data)

    def unpack(self, params: List[torch.nn.Parameter], views: List[torch.Tensor]) -> None:
        # Inference packing may redirect parameters into serving buffers. Copy only after the
        # all-gather: each optimizer rank updates just a shard.
        for param, view in zip(params, views):
            gathered_param = view.view_as(param)
            if param.data_ptr() != gathered_param.data_ptr():
                param.data.copy_(gathered_param)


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


class GroupedPlainParamGatherFormat(ParamGatherFormat):
    """A high-precision TE GroupedTensor: its rowwise storage is a view of param_data.

    The GroupedTensor wrapper and its metadata are kept; only the backing storage is remapped.
    """

    def attach(self, param: torch.nn.Parameter, view: torch.Tensor) -> None:
        modify_grouped_tensor_rowwise_storage(param, view)
        _check_rowwise_data_remapped(param, view, "high-precision TE GroupedTensor parameter")


class _FP8BytesParamGatherFormat(ParamGatherFormat):
    """A TE FP8 tensor whose quantized bytes are gathered in place.

    These recipes quantize W and W^T consistently: with one scale per tensor, or per 2D block
    for weights, the quantized W^T is the transpose of the quantized W. So only W's bytes are
    gathered, and TE rebuilds the transposed or columnwise copy from them after the all-gather.
    MXFP8 scales 1D blocks along different axes for W and W^T, so it cannot do this.
    """

    quantized = True

    def param_storage_dtype(self, param: torch.nn.Parameter) -> torch.dtype:
        return torch.uint8

    def attach(self, param: torch.nn.Parameter, view: torch.Tensor) -> None:
        if is_grouped_tensor(param):
            raise RuntimeError("Unsupported single grouped quantized parameter recipe.")
        modify_underlying_storage(param, view)

    def unpack(self, params: List[torch.nn.Parameter], views: List[torch.Tensor]) -> None:
        post_all_gather_processing(params)


class TensorwiseFP8ParamGatherFormat(_FP8BytesParamGatherFormat):
    """A TE ``Float8Tensor``, from the delayed or current per-tensor scaling recipe."""


class BlockwiseFP8ParamGatherFormat(_FP8BytesParamGatherFormat):
    """A TE ``Float8BlockwiseQTensor``, from the blockwise scaling recipe."""


class NVFP4ParamGatherFormat(ParamGatherFormat):
    """A TE NVFP4 tensor, plain or grouped, whose packed rowwise bytes are gathered in place.

    NVFP4 packs two FP4 values into one byte, so the parameter's slot in param_data holds half as
    many elements as the parameter and its gradient.
    """

    packed = True
    quantized = True

    def param_storage_dtype(self, param: torch.nn.Parameter) -> torch.dtype:
        return torch.uint8

    def param_storage_numel(self, param: torch.nn.Parameter) -> int:
        param_numel = param.data.nelement()
        assert param_numel % 2 == 0, f"NVFP4 requires even numel for packing, got {param_numel}"
        return param_numel // 2

    def param_storage_shape(self, param: torch.nn.Parameter) -> torch.Size:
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
class MXFP8ParamGatherFormat(ParamGatherFormat):
    """A TE MXFP8 tensor, plain or grouped.

    Its param_data lives inside grad_data. With ``reuse_grad_buffer``, param_data holds a BF16
    copy of the weight, which is quantized into TE's own storage after the all-gather; the
    borrowed gradient memory is then zeroed. MXFP8 needs this because it scales 1D blocks along
    different axes for W and W^T, so neither quantized copy can be derived from the other.

    The format records how a weight is gathered, which the run's config decides along with the
    tensor's type. In an MXFP8 model with ``reuse_grad_buffer``, the optimizer stages every
    quantized weight as BF16 in the grad buffer, so tensorwise or blockwise FP8 weights, e.g.,
    from a quant_recipe entry, use this format too.
    """

    reuse_grad_buffer: bool

    quantized = True
    shares_grad_memory = True

    @property
    def gathers_high_precision_copy(self) -> bool:
        """With grad-buffer reuse, param_data holds a BF16 copy of the weight."""
        return self.reuse_grad_buffer

    def param_storage_dtype(self, param: torch.nn.Parameter) -> torch.dtype:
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
            (``param_storage_dtype`` and ``packed``) does not depend on it, so it may be
            None when only those are needed.
    """
    reuse_grad_buffer = bool(getattr(ddp_config, 'reuse_grad_buf_for_mxfp8_param_ag', False))
    fp4_param_gather = bool(getattr(ddp_config, 'fp4_param_gather', False))
    if is_nvfp4tensor(param) or is_grouped_nvfp4tensor(param):
        return NVFP4ParamGatherFormat()
    if is_mxfp8tensor(param) or is_grouped_mxfp8tensor(param):
        return MXFP8ParamGatherFormat(reuse_grad_buffer=reuse_grad_buffer)
    if uses_quantized_storage(param):
        # In an MXFP8 model with grad-buffer reuse, other FP8 weights also gather a BF16 copy.
        if reuse_grad_buffer and not fp4_param_gather:
            return MXFP8ParamGatherFormat(reuse_grad_buffer=True)
        if is_blockwise_float8tensor(param) or is_grouped_blockwise_float8tensor(param):
            return BlockwiseFP8ParamGatherFormat()
        return TensorwiseFP8ParamGatherFormat()
    if is_grouped_tensor(param):
        return GroupedPlainParamGatherFormat()
    return PlainParamGatherFormat()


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
            and not isinstance(param_format, (NVFP4ParamGatherFormat, MXFP8ParamGatherFormat))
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
            any(isinstance(param_format, MXFP8ParamGatherFormat) for param_format in param_formats)
            and not ddp_config.reuse_grad_buf_for_mxfp8_param_ag
        ):
            # The FP4 optimizer path re-quantizes only the NVFP4 params from their main params,
            # so MXFP8 params would never receive their updated values.
            raise ValueError(
                "MXFP8 params in an FP4 model (a quant_recipe entry with fp8_quantization_recipe "
                "mxfp8 and fp8_param) with fp4_param_gather require "
                "reuse_grad_buf_for_mxfp8_param_ag."
            )
    elif ddp_config.reuse_grad_buf_for_mxfp8_param_ag:
        nvfp4_params = [
            name
            for (_, name), param_format in zip(params_with_names, param_formats)
            if isinstance(param_format, NVFP4ParamGatherFormat)
        ]
        if nvfp4_params:
            # Without fp4_param_gather the optimizer never re-quantizes NVFP4 params from their
            # main params, so they would keep stale values.
            raise ValueError(
                "NVFP4 params in an MXFP8 model with reuse_grad_buf_for_mxfp8_param_ag require "
                f"fp4_param_gather; found NVFP4 params: {nvfp4_params[:4]}."
            )
