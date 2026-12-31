# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted from NVIDIA-NeMo/Megatron-Bridge (Apache-2.0).
# Source: https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/
# c031e61d82dafbe4655a2e2d7e742b88f7e81c3a/src/megatron/bridge/peft/utils.py

# Grouped compute backends ported from utils.py at
# 1087066bf78ebd0e771f9ec7031f35a0a296b9e0 (same source URL and license).

"""Per-expert low-rank adapters and their checkpoint layouts."""

import math
from contextlib import nullcontext
from inspect import signature
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from megatron.core import ModelParallelConfig
from megatron.core.dist_checkpointing.mapping import LocalNonpersistentObject, ShardedStateDict
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel import set_tensor_model_parallel_attributes
from megatron.core.transformer.utils import make_sharded_object_for_checkpoint
from megatron.core.utils import get_pg_rank, get_pg_size

from .adapters import ParallelLinearAdapter
from .checkpoint_utils import (
    _apply_grouped_expert_swiglu_sharded_factory,
    _divide_exact,
    _make_grouped_expert_sharded_tensor,
)
from .utils import _require_process_groups, pad_seq_to_mult, unpad_seq_to_mult

try:
    from transformer_engine.pytorch import GroupedLinear as TEPytorchGroupedLinear
    from transformer_engine.pytorch.fp8 import FP8GlobalStateManager as TEFP8GlobalStateManager

    HAVE_TE_PYTORCH_GROUPED_LINEAR = True
    HAVE_TE_FP8_GLOBAL_STATE_MANAGER = True
except ImportError:
    HAVE_TE_PYTORCH_GROUPED_LINEAR = False
    HAVE_TE_FP8_GLOBAL_STATE_MANAGER = False


class _GroupedExpertAdapterWeight(nn.Module):
    """Callable parameter container so DDP forward pre-hooks see grouped LoRA weights."""

    # Overlapped param gather is driven by module forward pre-hooks. Calling this
    # container before reading the weight makes expert-DP LoRA params participate
    # in the normal training-time gather instead of only forced eval/checkpoint sync.

    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight)

    def forward(self, indices: Optional[List[int]] = None) -> torch.Tensor:
        """Return all expert weights or the selected expert weights."""
        if indices is None:
            return self.weight
        return self.weight[indices]


class GroupedExpertLinearAdapter(nn.Module):
    """LoRA adapter with one low-rank pair per local grouped MoE expert."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        dim: int,
        *,
        num_local_experts: int,
        base_linear_name: str,
        activation: str = "swish",
        column_init_method: str = "xavier",
        row_init_method: str = "zero",
        input_is_parallel: bool = False,
        dropout: float = 0.0,
        model_parallel_config: Optional[ModelParallelConfig] = None,
        alpha: Optional[float] = None,
        dropout_position: str = "pre",
        base_linear_is_parallel: bool = True,
        params_device: Optional[torch.device] = None,
        params_dtype: Optional[torch.dtype] = None,
        pg_collection: ProcessGroupCollection | None = None,
    ) -> None:
        """Initialize grouped-expert LoRA weights for one adapter per local expert."""

        super().__init__()

        # Runtime-only helpers must not register a second copy of adapter parameters.
        self._te_grouped_linear_helpers = {}
        self.base_linear_name = base_linear_name
        self.activation = ParallelLinearAdapter._get_activation_fn(self, activation)
        self.dim = dim
        self.alpha = alpha if alpha is not None else self.dim
        self.input_is_parallel = input_is_parallel
        self.dropout_position = dropout_position
        self.base_linear_is_parallel = base_linear_is_parallel
        self.is_expert = True
        self.num_local_experts = num_local_experts
        if model_parallel_config is None:
            model_parallel_config = ModelParallelConfig()
        self.config = model_parallel_config
        self.pg_collection = _require_process_groups(
            pg_collection, required_pgs=["tp", "ep", "expt_tp", "expt_dp"]
        )
        tensor_parallel_group = self.pg_collection.tp
        self.expert_tp_group = self.pg_collection.expt_tp
        self.ep_group = getattr(self.pg_collection, "ep", None)
        self.expert_dp_group = getattr(self.pg_collection, "expt_dp", None)

        expert_tp_size = get_pg_size(self.expert_tp_group)
        if expert_tp_size != 1:
            raise NotImplementedError(
                "Per-expert LoRA currently requires expert tensor parallel size 1"
            )
        tensor_parallel_size = get_pg_size(tensor_parallel_group)
        linear_in_tp_axis = 2 if input_is_parallel else 1
        linear_out_tp_axis = 1

        if input_is_parallel:
            linear_in_shape = (
                num_local_experts,
                dim,
                _divide_exact(in_features, expert_tp_size, "in_features"),
            )
        else:
            linear_in_shape = (
                num_local_experts,
                _divide_exact(dim, expert_tp_size, "dim"),
                in_features,
            )
        linear_out_shape = (
            num_local_experts,
            _divide_exact(out_features, expert_tp_size, "out_features"),
            dim,
        )

        if params_device is None:
            distributed_initialized = (
                torch.distributed.is_available() and torch.distributed.is_initialized()
            )
            params_device = (
                torch.device("cpu")
                if model_parallel_config.use_cpu_initialization
                or not torch.cuda.is_available()
                or not distributed_initialized
                else torch.device("cuda", torch.cuda.current_device())
            )
        dtype = params_dtype or model_parallel_config.params_dtype

        linear_in_weight = torch.empty(linear_in_shape, device=params_device, dtype=dtype)
        linear_out_weight = torch.empty(linear_out_shape, device=params_device, dtype=dtype)
        # The weights are stacked per-expert matrices. Resolve the fan-dependent
        # init methods from the full (unsharded) per-expert dims: a fan read off
        # the 3-D tensor would scale with ``dim * in_features`` and with the
        # number of local experts, so the init would depend on EP/ETP size and
        # start far too small (see ``_get_init_fn``).
        ParallelLinearAdapter._get_init_fn(
            self, column_init_method, fan_in=in_features, fan_out=dim
        )(linear_in_weight)
        ParallelLinearAdapter._get_init_fn(self, row_init_method, fan_in=dim, fan_out=out_features)(
            linear_out_weight
        )

        use_expert_process_groups = (
            get_pg_size(self.ep_group) > 1 or expert_tp_size != tensor_parallel_size
        )
        self._linear_in_tp_axis = linear_in_tp_axis
        self._linear_out_tp_axis = linear_out_tp_axis
        self.linear_in = _GroupedExpertAdapterWeight(linear_in_weight)
        self.linear_out = _GroupedExpertAdapterWeight(linear_out_weight)
        for weight, tp_axis in (
            (self.linear_in.weight, linear_in_tp_axis),
            (self.linear_out.weight, linear_out_tp_axis),
        ):
            setattr(weight, "allreduce", not use_expert_process_groups)
            if tp_axis is not None:
                set_tensor_model_parallel_attributes(weight, True, tp_axis, 1)

        if dropout > 0.0:
            self.dropout = nn.Dropout(dropout)
        else:
            self.dropout = nn.Identity()

    def _apply(self, fn, recurse: bool = True):
        # Device/dtype changes invalidate the helper's FP8 state and weight views.
        self._te_grouped_linear_helpers.clear()
        return super()._apply(fn, recurse=recurse)

    def _extract_expert_splits(self, args: Tuple, kwargs: Dict) -> List[int]:
        """Extract grouped-expert token splits from wrapped-module call arguments."""

        expert_splits = kwargs.get("m_splits")
        if expert_splits is None:
            expert_splits = kwargs.get("tokens_per_expert")
        if expert_splits is None and args:
            expert_splits = args[0]
        if isinstance(expert_splits, torch.Tensor):
            expert_splits = expert_splits.tolist()
        if expert_splits is None:
            raise ValueError(
                f"Per-expert LoRA on {self.base_linear_name} requires grouped expert token splits."
            )
        if len(expert_splits) != self.num_local_experts:
            raise ValueError(
                f"Expected {self.num_local_experts} expert splits for {self.base_linear_name}, "
                f"got {len(expert_splits)}"
            )
        splits = [int(split) for split in expert_splits]
        if any(split < 0 for split in splits):
            raise ValueError(
                f"Expert splits for {self.base_linear_name} must be non-negative, got {splits}"
            )
        return splits

    def get_extra_state(self):
        """Save the FP8 history, without registering duplicate TE parameters."""
        return {
            key[0]: helper.get_extra_state()
            for key, helper in self._te_grouped_linear_helpers.items()
        }

    def set_extra_state(self, state):
        """Restore the two projection helpers before their next forward."""
        self._te_grouped_linear_helpers.clear()
        for projection, extra_state in (state or {}).items():
            weight = getattr(self, projection).weight
            helper = self._get_te_grouped_linear_helper(
                projection=projection,
                num_gemms=self.num_local_experts,
                in_features=weight.shape[-1],
                out_features=weight.shape[-2],
                params_dtype=weight.dtype,
                device=weight.device,
            )
            helper.set_extra_state(extra_state)

    def _gather_along_last_dim(self, tensor: torch.Tensor) -> torch.Tensor:
        """Gather a tensor across expert TP ranks by concatenating its last dimension."""

        expert_tp_size = get_pg_size(self.expert_tp_group)
        if expert_tp_size == 1:
            return tensor
        expert_tp_group = self.expert_tp_group
        if expert_tp_group is None:
            raise ValueError(
                f"{self.base_linear_name} requires initialized expert tensor parallel state "
                f"when expert_tensor_parallel_size={expert_tp_size}."
            )
        gathered = [torch.empty_like(tensor) for _ in range(expert_tp_size)]
        torch.distributed.all_gather(gathered, tensor, group=expert_tp_group)
        return torch.cat(gathered, dim=-1)

    def _can_use_grouped_mm(self, x: torch.Tensor) -> bool:
        """Return whether the grouped GEMM fast path is supported for this input."""

        if getattr(nn.functional, "grouped_mm", None) is None:
            return False
        if not x.is_cuda or x.dtype != torch.bfloat16:
            return False
        if (
            self.linear_in.weight.dtype != torch.bfloat16
            or self.linear_out.weight.dtype != torch.bfloat16
        ):
            return False
        if (
            not x.is_contiguous()
            or not self.linear_in.weight.is_contiguous()
            or not self.linear_out.weight.is_contiguous()
        ):
            return False
        # grouped_mm forward and weight-gradient kernels require matrix strides
        # to be multiples of 16 bytes, so every local matrix dimension in both
        # projections must be divisible by eight for BF16 tensors.
        grouped_mm_dimensions = self.linear_in.weight.shape[-2:] + self.linear_out.weight.shape[-2:]
        if any(dimension % 8 != 0 for dimension in grouped_mm_dimensions):
            return False
        return torch.cuda.get_device_capability(x.device) >= (8, 0)

    def _is_te_fp8_enabled(self) -> bool:
        """Return whether Transformer Engine's FP8 autocast context is active."""

        return HAVE_TE_FP8_GLOBAL_STATE_MANAGER and TEFP8GlobalStateManager.is_fp8_enabled()

    def _can_use_te_grouped_linear_fp8(self, x: torch.Tensor) -> bool:
        """Return whether TE can run the grouped adapter weights through FP8."""

        if not HAVE_TE_PYTORCH_GROUPED_LINEAR:
            return False
        if not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float16):
            return False
        # TE binds FP8 autocast state to the current CUDA device before this
        # module runs. An input on another device must use the safe fallback.
        if x.device.index != torch.cuda.current_device():
            return False
        if self.linear_in.weight.dtype != x.dtype or self.linear_out.weight.dtype != x.dtype:
            return False
        fp8_grouped_dimensions = (
            self.linear_in.weight.shape[-2:] + self.linear_out.weight.shape[-2:]
        )
        # MXFP8 quantizes both orientations in blocks of 32. Token padding
        # cannot fix an unaligned adapter rank or projection width.
        recipe = TEFP8GlobalStateManager.get_fp8_recipe()
        alignment = 32 if recipe.mxfp8() else 16
        return all(dimension % alignment == 0 for dimension in fp8_grouped_dimensions)

    def _get_te_grouped_linear_helper(
        self,
        *,
        projection: str,
        num_gemms: int,
        in_features: int,
        out_features: int,
        params_dtype: torch.dtype,
        device: torch.device,
    ) -> nn.Module:
        """Create or reuse a meta-device TE helper that owns FP8 runtime state."""

        # Each helper owns delayed-scaling state per GEMM slot. Keep one fixed
        # slot per local expert and logical projection so routing changes cannot
        # transfer FP8 history between weights or grow the helper cache.
        key = (projection, num_gemms, in_features, out_features, params_dtype, device)
        helper = self._te_grouped_linear_helpers.get(key)
        if helper is None:
            # Older public TE modules always use individual weights. Newer TE
            # also offers grouped tensors; keep the original packed parameters
            # owned here rather than registering a second optimizer parameter.
            kwargs = {}
            if "use_grouped_tensor" in signature(TEPytorchGroupedLinear).parameters:
                kwargs["use_grouped_tensor"] = False
            helper = TEPytorchGroupedLinear(
                num_gemms=num_gemms,
                in_features=in_features,
                out_features=out_features,
                bias=False,
                params_dtype=params_dtype,
                fuse_wgrad_accumulation=False,
                device="meta",
                **kwargs,
            )
            self._te_grouped_linear_helpers[key] = helper
        helper.train(self.training)
        return helper

    def _forward_te_grouped_linear_fp8(
        self, x: torch.Tensor, *, weight: torch.Tensor, m_splits: List[int], projection: str
    ) -> torch.Tensor:
        """Apply FP8 grouped linear through TE's public module with adapter-owned weights."""

        device_context = torch.cuda.device(x.device) if x.is_cuda else nullcontext()
        with device_context:
            helper = self._get_te_grouped_linear_helper(
                projection=projection,
                num_gemms=self.num_local_experts,
                in_features=weight.shape[-1],
                out_features=weight.shape[-2],
                params_dtype=weight.dtype,
                device=x.device,
            )
            weights = {f"weight{i}": weight[i] for i in range(self.num_local_experts)}
            # Keep split sizes on the host. The split-quantize backend consumes
            # a Python list; a CUDA tensor would require a device-to-host sync.
            return torch.func.functional_call(helper, weights, (x, m_splits), strict=True)

    def _build_grouped_mm_offsets(
        self, m_splits: List[int], *, device: torch.device
    ) -> torch.Tensor:
        """Build inclusive grouped_mm offsets from per-expert split sizes."""

        return torch.tensor(m_splits, device=device, dtype=torch.int32).cumsum(
            dim=0, dtype=torch.int32
        )

    def _forward_grouped_projection(
        self,
        x: torch.Tensor,
        *,
        weight: torch.Tensor,
        m_splits: List[int],
        use_te_fp8: bool,
        projection: str,
        offs: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply one grouped expert projection through the selected grouped backend."""

        if use_te_fp8:
            return self._forward_te_grouped_linear_fp8(
                x, weight=weight, m_splits=m_splits, projection=projection
            )
        if offs is None:
            offs = self._build_grouped_mm_offsets(m_splits, device=x.device)
        return nn.functional.grouped_mm(x, weight.transpose(1, 2), offs=offs)

    def _forward_per_expert(
        self, x: torch.Tensor, *, expert_splits: List[int], expert_tp_size: int
    ) -> torch.Tensor:
        """Apply the adapter using the per-expert fallback path."""

        linear_in_weight = self.linear_in()
        linear_out_weight = self.linear_out()
        outputs = []
        start = 0
        for expert_idx, split_size in enumerate(expert_splits):
            expert_input = x.narrow(0, start, split_size)
            start += split_size

            pad_len = 0
            if expert_input.numel() > 0:
                expert_input, pad_len = pad_seq_to_mult(expert_input, expert_tp_size)
                if self.config.cpu_offloading and self.config.cpu_offloading_activations:
                    expert_input.activation_offloading = True

            hidden = nn.functional.linear(expert_input, linear_in_weight[expert_idx])
            if not self.input_is_parallel:
                hidden = self._gather_along_last_dim(hidden)
            hidden = self.activation(hidden)
            # Scale the rank-sized bottleneck rather than the full-width output. The
            # output projection is bias-free, so this is exact and avoids allocating
            # a second output-sized temporary.
            hidden = hidden * (self.alpha / self.dim)

            if self.config.cpu_offloading and self.config.cpu_offloading_activations:
                hidden.activation_offloading = True
            expert_output = nn.functional.linear(hidden, linear_out_weight[expert_idx])
            if self.input_is_parallel:
                expert_output = self._gather_along_last_dim(expert_output)

            if self.dropout_position == "post":
                expert_output = self.dropout(expert_output)
            if pad_len > 0:
                expert_output = unpad_seq_to_mult(expert_output, pad_len)
            outputs.append(expert_output)

        return torch.cat(outputs, dim=0)

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        """Apply the local expert-specific LoRA update to grouped expert inputs."""

        expert_splits = self._extract_expert_splits(args, kwargs)
        total_tokens = sum(expert_splits)
        if total_tokens != x.shape[0]:
            raise ValueError(
                f"Expert splits for {self.base_linear_name} sum to {total_tokens}, "
                f"but received {x.shape[0]} tokens"
            )
        if self.dropout_position == "pre":
            x = self.dropout(x)

        expert_tp_size = get_pg_size(self.expert_tp_group)
        output_features = self.linear_out.weight.shape[1]
        if self.input_is_parallel:
            output_features *= expert_tp_size
        fp8_enabled = self._is_te_fp8_enabled()
        use_te_fp8 = fp8_enabled and self._can_use_te_grouped_linear_fp8(x)
        # Empty ranks must still run both TE projections: their delayed-scaling
        # metadata participates in the same amax reductions as nonempty peers.
        if x.shape[0] == 0 and not use_te_fp8:
            linear_in_weight = self.linear_in()
            linear_out_weight = self.linear_out()
            grad_anchor = linear_in_weight.reshape(-1)[0] + linear_out_weight.reshape(-1)[0]
            return (x.new_empty((0, output_features)) + grad_anchor * 0.0) * (self.alpha / self.dim)

        use_grouped_mm = not fp8_enabled and self._can_use_grouped_mm(x)
        if not use_te_fp8 and not use_grouped_mm:
            return self._forward_per_expert(
                x, expert_splits=expert_splits, expert_tp_size=expert_tp_size
            )

        active_expert_indices = []
        grouped_inputs = []
        padded_splits = []
        pad_lengths = []
        fp8_alignment = 16
        if use_te_fp8:
            recipe = TEFP8GlobalStateManager.get_fp8_recipe()
            if recipe.mxfp8() or recipe.nvfp4() or recipe.float8_block_scaling():
                fp8_alignment = 128
        grouped_padding_multiple = (
            math.lcm(expert_tp_size, fp8_alignment) if use_te_fp8 else expert_tp_size
        )
        start = 0
        for expert_idx, split_size in enumerate(expert_splits):
            if split_size == 0:
                continue
            expert_input = x.narrow(0, start, split_size)
            start += split_size
            expert_input, pad_len = pad_seq_to_mult(expert_input, grouped_padding_multiple)
            active_expert_indices.append(expert_idx)
            grouped_inputs.append(expert_input)
            padded_splits.append(expert_input.shape[0])
            pad_lengths.append(pad_len)

        if not grouped_inputs:
            grouped_input = x
        else:
            grouped_input = (
                grouped_inputs[0] if len(grouped_inputs) == 1 else torch.cat(grouped_inputs, dim=0)
            )
        if self.config.cpu_offloading and self.config.cpu_offloading_activations:
            grouped_input.activation_offloading = True

        offs = (
            None if use_te_fp8 else self._build_grouped_mm_offsets(padded_splits, device=x.device)
        )

        # Keep every expert in its original TE slot, including zero-token experts,
        # so each expert retains its own FP8 history when routing changes.
        te_splits = [0] * self.num_local_experts
        for expert_idx, split_size in zip(active_expert_indices, padded_splits):
            te_splits[expert_idx] = split_size
        projection_splits = te_splits if use_te_fp8 else padded_splits
        active_linear_in = self.linear_in() if use_te_fp8 else self.linear_in(active_expert_indices)
        hidden = self._forward_grouped_projection(
            grouped_input,
            weight=active_linear_in,
            m_splits=projection_splits,
            use_te_fp8=use_te_fp8,
            projection="linear_in",
            offs=offs,
        )
        if not self.input_is_parallel:
            hidden = self._gather_along_last_dim(hidden)
        hidden = self.activation(hidden)
        # Scale the rank-sized bottleneck rather than the full-width output. The
        # grouped output projection is bias-free, so this is exact and avoids
        # allocating a second output-sized temporary.
        hidden = hidden * (self.alpha / self.dim)

        if self.config.cpu_offloading and self.config.cpu_offloading_activations:
            hidden.activation_offloading = True
        active_linear_out = (
            self.linear_out() if use_te_fp8 else self.linear_out(active_expert_indices)
        )
        expert_output = self._forward_grouped_projection(
            hidden,
            weight=active_linear_out,
            m_splits=projection_splits,
            use_te_fp8=use_te_fp8,
            projection="linear_out",
            offs=offs,
        )
        if self.input_is_parallel:
            expert_output = self._gather_along_last_dim(expert_output)

        if self.dropout_position == "post":
            expert_output = self.dropout(expert_output)

        if all(pad_len == 0 for pad_len in pad_lengths):
            return expert_output

        outputs = []
        start = 0
        for padded_size, pad_len in zip(padded_splits, pad_lengths):
            output_chunk = expert_output.narrow(0, start, padded_size)
            outputs.append(
                unpad_seq_to_mult(output_chunk, pad_len) if pad_len > 0 else output_chunk
            )
            start += padded_size

        return torch.cat(outputs, dim=0)

    def sharded_state_dict(
        self, prefix: str = "", sharded_offsets: Tuple = (), metadata: Optional[Dict] = None
    ) -> ShardedStateDict:
        """Create sharded state dictionary for grouped-expert adapter weights."""

        sharded_state_dict = {}
        linear_in_sd = {
            f"{prefix}linear_in.weight": _make_grouped_expert_sharded_tensor(
                self.linear_in.weight,
                f"{prefix}linear_in.weight",
                tp_axis=self._linear_in_tp_axis,
                sharded_offsets=sharded_offsets,
                pg_collection=self.pg_collection,
            )
        }
        linear_out_sd = {
            f"{prefix}linear_out.weight": _make_grouped_expert_sharded_tensor(
                self.linear_out.weight,
                f"{prefix}linear_out.weight",
                tp_axis=self._linear_out_tp_axis,
                sharded_offsets=sharded_offsets,
                pg_collection=self.pg_collection,
            )
        }

        if "linear_fc1" in self.base_linear_name and getattr(
            self.config, "gated_linear_unit", False
        ):
            singleton_local_shards = (metadata or {}).get("singleton_local_shards", False)
            linear_out_key = f"{prefix}linear_out.weight"
            linear_out_sd[linear_out_key] = _apply_grouped_expert_swiglu_sharded_factory(
                linear_out_sd[linear_out_key], sharded_offsets, singleton_local_shards
            )

        sharded_state_dict.update(linear_in_sd)
        sharded_state_dict.update(linear_out_sd)
        # A helper has one FP8 slot per local expert. Retain this local grouping
        # on resume, just as TE's grouped-linear extra state does.
        key = f"{prefix}_extra_state"
        if hasattr(self.config, "fp8") and (
            self.config.fp8 is None
            or self.config.fp8_recipe in ("tensorwise", "mxfp8", "blockwise")
        ):
            sharded_state_dict[key] = LocalNonpersistentObject(self.get_extra_state())
            return sharded_state_dict
        offsets = (
            *sharded_offsets,
            (len(sharded_offsets), get_pg_rank(self.ep_group), get_pg_size(self.ep_group)),
        )
        sharded_state_dict[key] = make_sharded_object_for_checkpoint(
            self.get_extra_state(),
            key,
            offsets,
            replica_id=(0, get_pg_rank(self.expert_tp_group), get_pg_rank(self.expert_dp_group)),
        )
        return sharded_state_dict
