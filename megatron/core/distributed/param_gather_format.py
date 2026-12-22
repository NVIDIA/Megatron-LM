# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""How DDP stores a parameter in param_data for the all-gather.

DDP never interprets the bytes in param_data. Each parameter has a format that says what its slot
in param_data holds, how the parameter is attached to that slot, and what has to happen after the
all-gather. ``megatron.core.quantization.param_gather_formats.infer_param_format`` picks the
format of a parameter; the Transformer Engine formats live there, so this package has no TE code.
"""

from typing import List

import torch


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

    def param_dtype(self, param: torch.nn.Parameter) -> torch.dtype:
        """Dtype that groups this parameter into a buffer."""
        return param.dtype

    def param_shape(self, param: torch.nn.Parameter) -> torch.Size:
        """Shape of this parameter's slot in param_data."""
        return param.data.shape

    def attach(self, param: torch.nn.Parameter, view: torch.Tensor) -> None:
        """Make ``view``, this parameter's slot in param_data, back the parameter."""
        raise NotImplementedError

    def unpack(self, params: List[torch.nn.Parameter], views: List[torch.Tensor]) -> None:
        """Finish the parameters after their slots, ``views``, were all-gathered."""

    def __eq__(self, other) -> bool:
        return type(self) is type(other)

    def __hash__(self) -> int:
        return hash(type(self))


class PlainParamGather(ParamGatherFormat):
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
