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

"""Materialize storage shards before Bridge applies model-parallel mappings."""

from collections.abc import Iterable
from typing import TYPE_CHECKING

import torch
from torch.distributed.tensor import DTensor

from megatron.bridge.conversion.gtp import _gather_gtp_weight

if TYPE_CHECKING:
    from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.parameter_group import (
        FsdpParameterGroup,
    )


def _get_v2_parameter_group(param: torch.Tensor | None) -> "FsdpParameterGroup | None":
    """Detect v2 by group ownership, including cached compute-parameter bindings."""
    try:
        from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.parameter_group import (
            get_containing_parameter_group,
        )
    except ImportError:
        return None
    return get_containing_parameter_group(param)


def _megatron_fsdp_version(param: torch.Tensor | None) -> int:
    """Return 0, 1, or 2 without treating every DTensor as Megatron-FSDP."""
    if _get_v2_parameter_group(param) is not None:
        return 2
    if isinstance(param, DTensor) and hasattr(param, "orig_param"):
        return 1
    return 0


def _materialize_full_weight(param: torch.Tensor | None) -> torch.Tensor | None:
    """Gather storage shards; v2 and GTP results retain their TP/EP-local shape.

    All ranks in the parameter's data-parallel mesh must call in the same order.
    Always read v2 main weights so repeated exports observe optimizer updates,
    including when a conversion task captured an unsharded compute parameter.
    """
    group = _get_v2_parameter_group(param)
    if group is not None:
        try:
            from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental import (
                uneven_dtensor_to_full_tensor as v2_full_tensor,
            )
        except ImportError as exc:
            raise ImportError(
                "Exporting HF weights from Megatron-FSDP v2 requires Megatron-Core with "
                "NVIDIA/Megatron-LM#10324."
            ) from exc
        # Resolve by identity, never by a module name that may have been rebound.
        # The Core API accepts only the sharded binding, even for cached tasks.
        for parameter in group.fsdp_parameters:
            if param is parameter.sharded or param is parameter.unsharded:
                full_weight = v2_full_tensor(parameter.sharded)
                break
        else:
            raise ValueError(
                "The cached parameter is no longer owned by its Megatron-FSDP v2 group."
            )
        # Quantized groups use storage dtypes (e.g. uint8 for MXFP8), not a
        # floating compute dtype. Keep main-weight precision for those groups.
        if group.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            full_weight = full_weight.to(group.dtype)
        return full_weight
    if isinstance(param, DTensor):
        from megatron.core.distributed.fsdp.src.megatron_fsdp.uneven_dtensor import (
            uneven_dtensor_to_full_tensor,
        )

        return uneven_dtensor_to_full_tensor(param)
    return _gather_gtp_weight(param)


def _reject_fsdp_v2_import(models: Iterable[torch.nn.Module]) -> None:
    """Reject v1-only import logic before building tasks or reading HF weights."""
    for model in models:
        ddp_config = getattr(model, "ddp_config", None)
        if (
            getattr(ddp_config, "use_megatron_fsdp", False)
            and getattr(ddp_config, "megatron_fsdp_version", 1) == 2
        ) or any(_megatron_fsdp_version(param) == 2 for param in model.parameters()):
            raise NotImplementedError(
                "HF weight import into an already wrapped Megatron-FSDP v2 model is not supported. "
                "Import with DDP, save torch_dist, then use MCore's checkpoint_inspector.py "
                "convert-torch-dist-to-fsdp-dtensor; or import with Megatron-FSDP v1 and "
                "save fsdp_dtensor."
            )
