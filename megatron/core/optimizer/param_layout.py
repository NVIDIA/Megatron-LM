# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Parameter layout dataclasses for optimizer-driven buffer layout.

These dataclasses describe how parameters are laid out in contiguous buffers.
Each distributed optimizer implementation (e.g., DistributedOptimizer) is
responsible for computing these layouts via a _compute_per_buffer_param_layout method,
applying its own padding, alignment, and bucket splitting rules. DDP and
buffers consume the resulting layouts without any optimizer-specific knowledge.
"""

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch


def pad_to_divisor(value: int, divisor: int) -> int:
    """Round up ``value`` to the nearest multiple of ``divisor``."""
    return int(math.ceil(value / divisor) * divisor)


def pad_param_start(param_start_index: int) -> int:
    """Align parameter start index to a 64-element boundary."""
    return pad_to_divisor(param_start_index, 64)


def bucket_end_divisor(data_parallel_world_size: int, pad_for_high_nccl_busbw: bool) -> int:
    """Divisor used to pad bucket ends for DP-divisibility (and optional NCCL busbw)."""
    if pad_for_high_nccl_busbw:
        return math.lcm(data_parallel_world_size, 128, 2**16)
    return math.lcm(data_parallel_world_size, 128)


def pad_bucket_end(
    bucket_end_index: int, data_parallel_world_size: int, pad_for_high_nccl_busbw: bool
) -> int:
    """Pad bucket end for DP-divisibility (and optionally high NCCL bus bandwidth)."""
    return pad_to_divisor(
        bucket_end_index, bucket_end_divisor(data_parallel_world_size, pad_for_high_nccl_busbw)
    )


@dataclass(frozen=True)
class ParamShard:
    """A LayerWise owner's contiguous, matrix-aligned interval in a model parameter.

    Offsets count elements of the high-precision parameter, including for quantized
    storage. The model parameter remains intact; only masters and optimizer states
    have ``shape``. Ordinary parameters are owned whole, grouped experts may split
    along their leading dimension. ``owner_rank`` is local to the parameter's DP group.
    """

    param: torch.nn.Parameter
    start: int
    end: int
    owner_rank: int

    def __post_init__(self) -> None:
        if not 0 <= self.start < self.end <= self.param.numel():
            raise ValueError("Optimizer shard must be a nonempty interval within its parameter.")
        if getattr(self.param, "is_grouped_expert_weight", False) and self.param.ndim == 3:
            matrix_size = math.prod(self.param.shape[1:])
            if self.start % matrix_size or self.end % matrix_size:
                raise ValueError("Grouped Muon ownership must preserve complete expert matrices.")
        elif self.start != 0 or self.end != self.param.numel():
            raise ValueError("LayerWise ownership must preserve an ordinary parameter whole.")

    @property
    def numel(self) -> int:
        """Number of elements owned by this rank."""
        return self.end - self.start

    @property
    def shape(self) -> tuple:
        """Shape of the local master, gradient, and optimizer state."""
        if self.numel == self.param.numel():
            return tuple(self.param.shape)
        return (self.numel // math.prod(self.param.shape[1:]), *self.param.shape[1:])

    def select(self, tensor: torch.Tensor) -> torch.Tensor:
        """Select this interval from a complete, ordinary high-precision tensor."""
        return tensor.reshape(-1)[self.start : self.end].view(self.shape)


@dataclass(frozen=True)
class BufferKey:
    """Identifies a distinct parameter buffer.

    Each unique combination of these fields corresponds to a separate contiguous
    buffer in DDP. Parameters are grouped into buffers by these dimensions.

    Attributes:
        param_dtype: Storage dtype (torch.uint8 for FP8/NVFP4 parameters, else param.dtype).
        grad_dtype: Gradient reduction dtype.
        is_expert_parallel: Whether the buffer holds expert-parallel parameters,
            which use a separate data-parallel group.
        is_managed_by_layer_wise_optimizer: Whether :class:`LayerWiseDistributedOptimizer`
            assigns matrix-aligned intervals in this buffer to owner ranks. Its sibling
            :class:`DistributedOptimizer` uses a separate buffer with a byte-level layout.
        is_nvfp4: Whether the buffer holds NVFP4 parameters. NVFP4 and other quantized
            parameters (e.g. the MXFP8 non-expert linears of an FP4 model) share the uint8
            param_dtype but need separate buffers: NVFP4 packs two values per byte.
        is_mxfp8: Whether the buffer holds MXFP8 parameters, whose parameter gather uses
            BF16 sources followed by quantization instead of communicating native FP8 bytes.
    """

    param_dtype: torch.dtype
    grad_dtype: torch.dtype
    is_expert_parallel: bool
    is_managed_by_layer_wise_optimizer: bool = False
    is_nvfp4: bool = False
    is_mxfp8: bool = False


@dataclass
class PerBufferParamLayout:
    """Layout for parameters within a single contiguous buffer.

    Describes how parameters should be laid out in the contiguous buffer.

    Attributes:
        param_index_map: Mapping from parameter to (start_index, end_index, bucket_id) in buffer.
        bucket_indices: List of (start_index, end_index) for each bucket.
        per_bucket_numel_unpadded: Number of unpadded elements per bucket.
        param_indices: The index of each param among same-dtype params (using the "fake"
            high-precision dtype for FP8/NVFP4 params). Needed for loading non-native-fp8
            checkpoints in native-fp8 mode. Order matches param_index_map iteration order.
        num_optimizer_shards: Number of equal-size shards in each DDP bucket, or ``None``
            when the buffer has no such partition. Compact LayerWise tracks interval
            ownership separately.
    """

    param_index_map: Dict[torch.nn.Parameter, Tuple[int, int, int]] = field(default_factory=dict)
    bucket_indices: List[Tuple[int, int]] = field(default_factory=list)
    per_bucket_numel_unpadded: List[int] = field(default_factory=list)
    param_indices: List[int] = field(default_factory=list)
    num_optimizer_shards: Optional[int] = None


@dataclass
class FullParamLayout:
    """Layout for all parameters across all buffer groups in a model chunk.

    Maps BufferKey to per-buffer PerBufferParamLayout objects. Each PerBufferParamLayout has its
    own independent index space since different buffer groups are physically
    separate buffers.

    Attributes:
        layouts: Mapping from BufferKey to PerBufferParamLayout.
    """

    layouts: Dict[BufferKey, PerBufferParamLayout] = field(default_factory=dict)
