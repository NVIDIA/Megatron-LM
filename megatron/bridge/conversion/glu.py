# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/e779077354a8b0e3ab57024308fdc6f17231d8a3/src/megatron/bridge/models/conversion/glu.py
# Source license: Apache-2.0.

"""GLU FC1 row layouts for Hugging Face conversion.

Hugging Face checkpoints store gate and up projections separately, which Megatron fuses as
[gate; up] rows. Some Megatron modules instead store FC1 rows in alternating gate and up blocks:
grouped routed experts with ``moe_mlp_glu_interleave_size``, grouped shared experts with
``moe_shared_expert_glu_interleave_size``, and the grouped dense MLP
(``use_grouped_gemm_for_dense_mlp``) with ``mlp_glu_interleave_size`` at tensor-parallel size 1.
Each tensor-parallel shard is interleaved on its own.
"""

import re
from typing import Literal, Optional

import torch
from torch import nn

GLUFC1Kind = Literal["routed_expert", "shared_expert", "dense"]

_FC1_PARAM_RE = re.compile(r"(?:weight|bias)\d*\Z")
_BIAS_PARAM_RE = re.compile(r"bias\d*\Z")


def classify_glu_fc1(param_name: str) -> Optional[GLUFC1Kind]:
    """Classify a Megatron FC1 weight or bias that may use an interleaved GLU layout.

    Sequential experts (``local_experts``) keep [gate; up] rows whatever the routed setting says,
    so they are not classified. Scale metadata, extra state and adapters are not FC1 weights.
    """
    path = param_name.split(".")
    # LoRA wrappers keep the original parameter under ``linear_fc1.to_wrap``.
    fc1_index = -3 if len(path) >= 3 and path[-2] == "to_wrap" else -2
    if (
        len(path) < -fc1_index
        or path[fc1_index] != "linear_fc1"
        or _FC1_PARAM_RE.fullmatch(path[-1]) is None
    ):
        return None
    owners = path[:fc1_index]
    if "local_experts" in owners:
        return None
    if "shared_experts" in owners:
        return "shared_expert"
    if "experts" in owners:
        return "routed_expert"
    return "dense"


def get_glu_interleave_size(
    model_config: object, param_name: str, module: Optional[nn.Module] = None
) -> Optional[int]:
    """Return the interleave block size of a Megatron FC1 parameter, or None for [gate; up].

    Experts follow the model config. A dense FC1 is interleaved only when its module says so:
    ``TEFusedMLPWithGroupedLinear`` marks its ``linear_fc1`` with ``glu_interleave_size``, while
    other MLPs with the same config (vision towers, TP>1 fallbacks) keep [gate; up] rows.
    """
    kind = classify_glu_fc1(param_name)
    if kind is None or getattr(model_config, "gated_linear_unit", False) is not True:
        return None
    if kind == "dense":
        size = getattr(module, "glu_interleave_size", None)
    elif kind == "shared_expert":
        if not getattr(model_config, "use_grouped_gemm_for_shared_expert", False):
            return None
        size = getattr(model_config, "moe_shared_expert_glu_interleave_size", None)
    else:
        size = getattr(model_config, "moe_mlp_glu_interleave_size", None)
    if size is None:
        return None
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise ValueError(f"{param_name}: GLU interleave size must be a positive integer, got {size!r}")
    return size


def glu_row_dim(tensor: torch.Tensor, param_name: str) -> int:
    """FC1 projection-row dimension: [2F, H] weights and [2F] biases, after any expert axis."""
    is_bias = _BIAS_PARAM_RE.fullmatch(param_name.rsplit(".", 1)[-1]) is not None
    return max(tensor.ndim - (1 if is_bias else 2), 0)


def _check_rows(tensor: torch.Tensor, interleave_size: int, row_dim: int) -> int:
    if tensor.ndim == 0:
        raise ValueError("GLU interleaving requires a tensor with at least one dimension")
    row_dim %= tensor.ndim
    if tensor.shape[row_dim] % (2 * interleave_size):
        raise ValueError(
            f"GLU projection rows ({tensor.shape[row_dim]}) must be divisible by "
            f"2 * interleave_size ({2 * interleave_size})"
        )
    return row_dim


def interleave_glu_tensor(
    tensor: torch.Tensor, interleave_size: int, *, row_dim: int = 0
) -> torch.Tensor:
    """[gate; up] rows -> alternating gate and up blocks of ``interleave_size`` rows."""
    row_dim = _check_rows(tensor, interleave_size, row_dim)
    shape = tensor.shape
    blocks = shape[row_dim] // (2 * interleave_size)
    split = tensor.reshape(*shape[:row_dim], 2, blocks, interleave_size, *shape[row_dim + 1 :])
    return split.transpose(row_dim, row_dim + 1).contiguous().reshape(shape)


def deinterleave_glu_tensor(
    tensor: torch.Tensor, interleave_size: int, *, row_dim: int = 0
) -> torch.Tensor:
    """Alternating gate and up blocks of ``interleave_size`` rows -> [gate; up] rows."""
    row_dim = _check_rows(tensor, interleave_size, row_dim)
    shape = tensor.shape
    blocks = shape[row_dim] // (2 * interleave_size)
    split = tensor.reshape(*shape[:row_dim], blocks, 2, interleave_size, *shape[row_dim + 1 :])
    return split.transpose(row_dim, row_dim + 1).contiguous().reshape(shape)
