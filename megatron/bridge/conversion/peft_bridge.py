# Copyright (c) 2025-2026, NVIDIA CORPORATION.  All rights reserved.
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
# f4a629fb9/src/megatron/bridge/models/conversion/peft_bridge.py

"""Export native LoRA adapters to HuggingFace PEFT format."""

from __future__ import annotations

import functools
import itertools
import re
from collections import defaultdict
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from string import digits
from typing import TYPE_CHECKING, Dict, Iterable, List, Optional, Tuple, TypeVar, Union

import torch

from megatron.bridge.conversion.glu import (
    classify_glu_fc1,
    deinterleave_glu_tensor,
    get_glu_interleave_size,
)
from megatron.bridge.conversion.gtp import _gather_gtp_weight
from megatron.bridge.conversion.param_mapping import (
    ColumnParallelMapping,
    ConcatenatedQKVMapping,
    MambaInProjMapping,
    MegatronParamMapping,
    ReplicatedMapping,
    RowParallelMapping,
    _split_gdn_grouped_to_separate,
    split_gdn_linear_weights,
    split_qkv_weights,
)
from megatron.bridge.conversion.utils import (
    extract_sort_key,
    get_module_and_param_from_name,
    persistent_buffers,
)
from megatron.core import parallel_state
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.peft.adapters import LinearAdapter
from megatron.core.transformer.peft.lora import ModuleDict
from megatron.core.transformer.peft.merge import LoRAMerge
from megatron.core.transformer.peft.utils import (
    get_adapter_attributes_from_linear,
    is_expert_linear,
)
from megatron.core.utils import get_pg_rank, unwrap_model

if TYPE_CHECKING:
    from megatron.bridge.conversion.mapping_registry import MegatronMappingRegistry
    from megatron.bridge.conversion.model_bridge import (
        HFWeightTuple,
        MegatronWeightTuple,
        WeightConversionTask,
    )
    from megatron.training.peft.config import LoRAConfig as PEFT


class _AbsentProjectionSentinel:
    """Singleton sentinel returned by ``_split_qkv_linear_out_weight`` to declare that
    a projection key has no counterpart in the HF model and should be skipped during
    adapter export.  Example: ``v_proj`` on Gemma4 global-attention layers that use K=V
    tying (no ``v_proj`` weight exists in HF).

    Bridges that need this behaviour should return this sentinel for the absent key so
    that the generic export code can distinguish an intentional skip from a bug.
    """

    __slots__ = ()

    def __repr__(self) -> str:
        return "ABSENT_PROJECTION"


ABSENT_PROJECTION = _AbsentProjectionSentinel()


MegatronModel = TypeVar("MegatronModel", bound=MegatronModule)


ADAPTER_NAME_MAP = {
    # Map HF base parameter suffixes (keys) to CanonicalLoRA adapter keys (values)
    ".q_proj.weight": "adapter_q",
    ".k_proj.weight": "adapter_k",
    ".v_proj.weight": "adapter_v",
    ".gate_proj.weight": "adapter_gate",
    ".up_proj.weight": "adapter_up",
}
ADAPTER_KEY_TO_SUFFIX = {value: key for key, value in ADAPTER_NAME_MAP.items()}

# Map Megatron adapter suffixes to HuggingFace LoRA parameter suffixes
MEGATRON_TO_HF_LORA_SUFFIX = {
    ".linear_in.weight": ".lora_A.weight",
    ".linear_out.weight": ".lora_B.weight",
}

GDN_IN_PROJ_KEYS = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")


@dataclass(frozen=True)
class AdapterWeightConversionTask:
    """Task describing an adapter's LoRA weights for conversion or merging."""

    global_base_prefix: str
    adapter_key: Optional[str]
    alpha: int
    dim: int
    linear_in_task: "WeightConversionTask"
    linear_out_task: "WeightConversionTask"
    requires_expert_splits: bool = False
    # Interleave block size of the base FC1 rows that LoRA B shares, or None for [gate; up].
    glu_interleave_size: Optional[int] = None


@dataclass(frozen=True)
class AdapterWeight:
    """Materialized adapter weights ready for merge."""

    global_base_prefix: str
    adapter_key: Optional[str]
    alpha: int
    dim: int
    linear_in_weight: "MegatronWeightTuple"
    linear_out_weight: "MegatronWeightTuple"


def _select_hf_base_param_name(
    base_mapping, adapter_key: Optional[str], expected_suffix: str
) -> Optional[str]:
    """Return the HF base parameter name associated with this adapter."""

    hf_param = base_mapping.hf_param
    if isinstance(hf_param, str):
        return (
            hf_param if hf_param.endswith(expected_suffix) or expected_suffix == ".weight" else None
        )

    if isinstance(hf_param, dict):
        if adapter_key:
            target_suffix = ADAPTER_KEY_TO_SUFFIX.get(adapter_key)
            if target_suffix:
                for value in hf_param.values():
                    if value.endswith(target_suffix):
                        return value

        # For fused qkv/gate_up case, we just need a placeholder here
        value = next(iter(hf_param.values()))
        return value if value.endswith(expected_suffix) or expected_suffix == ".weight" else None

    return None


class MegatronPeftBridge:
    """Mixin providing adapter-aware utilities for Megatron model bridges."""

    def _adapter_target_modules(self, adapter_weight_names: Iterable[str]) -> list[str]:
        """Return the exact HF module paths represented in the exported adapter."""
        return infer_target_modules_from_adapter_weights(adapter_weight_names)

    def prepare_hf_adapter(self, adapter_state: dict, adapter_config: dict) -> None:
        """Adapt the serialized PEFT weights and config to the HF model layout, if needed."""

    def _get_lora_unwrapped_name(self, megatron_param: str) -> str:
        """Remove `.to_wrap` from LoRA parameter names."""
        return megatron_param.replace(".to_wrap.", ".")

    def _is_adapter_param_name(self, param_name: str) -> bool:
        """Return True if the parameter only belongs to a PEFT adapter."""
        return ".adapter." in param_name

    def _get_adapter_wrap_module(
        self,
        local_base_prefix: str,
        megatron_model: Union[MegatronModel, List[MegatronModel]],
        vp_stage: int,
    ) -> tuple[Optional[torch.nn.Module], Optional[torch.nn.Module]]:
        """Locate the adapter wrapper and its underlying module."""

        lora_module, _ = get_module_and_param_from_name(megatron_model, local_base_prefix, vp_stage)
        adapter = getattr(lora_module, "adapter", None)
        if adapter is None:
            lora_module, _ = get_module_and_param_from_name(
                megatron_model, local_base_prefix + ".to_wrap", vp_stage
            )
        return getattr(lora_module, "adapter", None), getattr(lora_module, "to_wrap", None)

    def _resolve_hf_adapter_param_name(
        self,
        mapping_registry: "MegatronMappingRegistry",
        global_base_prefix: str,
        megatron_adapter_suffix: str,
        base_suffix: str,
        adapter_key: Optional[str],
    ) -> Optional[str]:
        """
        Resolve the HuggingFace adapter parameter name by translating the base Megatron name.

        Note:
            LoRA adapters never register bias tensors for `linear_in` / `linear_out`, so callers
            only pass weight suffixes here. The bias fallback below is solely for robustness in
            case a future adapter type introduces biased projections.
        """

        hf_suffix = MEGATRON_TO_HF_LORA_SUFFIX.get(megatron_adapter_suffix)
        assert (
            hf_suffix is not None
        ), f"Unsupported adapter suffix '{megatron_adapter_suffix}'. Update MEGATRON_TO_HF_LORA_SUFFIX."

        base_mapping = mapping_registry.megatron_to_hf_lookup(f"{global_base_prefix}{base_suffix}")
        assert (
            base_mapping is not None
        ), f"Expected mapping for adapter base '{global_base_prefix}{base_suffix}' but none found"

        # Strip expert layers numbering
        base_suffix = base_suffix.rstrip(digits)
        hf_base_name = _select_hf_base_param_name(base_mapping, adapter_key, base_suffix)
        if hf_base_name is None:
            return None

        if hf_base_name.endswith(base_suffix):
            return hf_base_name[: -len(base_suffix)] + hf_suffix

        # Some HF base names (e.g., Qwen3.5 MoE expert gate_up_proj / down_proj)
        # don't include a trailing ".weight". Allow LoRA suffix to be appended directly.
        if base_suffix == ".weight":
            return hf_base_name + hf_suffix

    def _get_base_hf_param_names_for_adapter(
        self,
        mapping_registry: "MegatronMappingRegistry",
        global_base_prefix: str,
        adapter_key: Optional[str],
        base_suffix: str,
    ) -> List[str]:
        """Return all HF base parameter names associated with this adapter."""

        base_mapping = mapping_registry.megatron_to_hf_lookup(f"{global_base_prefix}{base_suffix}")
        if base_mapping is None:
            return []

        hf_param = base_mapping.hf_param
        if isinstance(hf_param, str):
            return [hf_param]

        values = list(hf_param.values())
        if adapter_key:
            adapter_suffix = ADAPTER_KEY_TO_SUFFIX.get(adapter_key)
            if adapter_suffix:
                filtered = [value for value in values if value.endswith(adapter_suffix)]
                if filtered:
                    return filtered
        return values

    def _make_lora_param_name(self, base_name: str, megatron_adapter_suffix: str) -> Optional[str]:
        """Translate a base HF weight name into its LoRA-specific counterpart."""

        hf_suffix = MEGATRON_TO_HF_LORA_SUFFIX.get(megatron_adapter_suffix)
        if hf_suffix is None:
            return None

        if base_name.endswith(".weight"):
            return base_name[: -len(".weight")] + hf_suffix

        # Some HF base names (e.g., Qwen3.5 MoE expert gate_up_proj) omit ".weight".
        return base_name + hf_suffix

    def _is_fused_qkv(self, hf_weight_names: Iterable[str]) -> bool:
        """Check whether the provided HF names correspond to a fused QKV weight."""

        names = list(hf_weight_names)
        if len(names) != 3:
            return False

        required = {"q_proj", "k_proj", "v_proj"}
        discovered = {token for name in names for token in required if token in name}
        return discovered == required

    def _is_gdn_in_proj_split(self, hf_weight_names: Iterable[str]) -> bool:
        """Check whether the provided HF names correspond to split GDN in_proj weights."""

        names = list(hf_weight_names)
        if len(names) != 4:
            return False
        required = set(GDN_IN_PROJ_KEYS)
        discovered = {token for name in names for token in required if token in name}
        return discovered == required and all("linear_attn" in name for name in names)

    def _is_fused_fc1_gate_up(
        self,
        base_hf_weight_names: Iterable[str],
        linear_out_tensor: torch.Tensor,
        base_weight_shape: Optional[torch.Size] = None,
    ) -> bool:
        """Detect fused FC1 adapters based on names and tensor shape."""

        names = list(base_hf_weight_names)
        has_gate_up = (
            bool(names)
            and len(names) % 2 == 0
            and all(
                self._is_fused_fc1_gate_proj(name) or self._is_fused_fc1_up_proj(name)
                for name in names
            )
            and any(self._is_fused_fc1_gate_proj(name) for name in names)
            and any(self._is_fused_fc1_up_proj(name) for name in names)
        )
        if not has_gate_up:
            return False

        if linear_out_tensor.ndim != 2 or linear_out_tensor.shape[0] % 2 != 0:
            return False

        if base_weight_shape is not None and linear_out_tensor.shape[0] != 2 * base_weight_shape[0]:
            return False

        return True

    def _infer_qkv_projection_from_name(self, hf_name: str) -> Optional[str]:
        """Return q_proj/k_proj/v_proj identifier based on the HF name."""

        if "q_proj" in hf_name:
            return "q_proj"
        if "k_proj" in hf_name:
            return "k_proj"
        if "v_proj" in hf_name:
            return "v_proj"
        return None

    def _infer_gdn_in_proj_projection_from_name(self, hf_name: str) -> Optional[str]:
        """Return in_proj_qkv/z/b/a identifier based on the HF name."""

        for projection_key in GDN_IN_PROJ_KEYS:
            if projection_key in hf_name:
                return projection_key
        return None

    def _is_fused_fc1_gate_proj(self, hf_name: str) -> bool:
        """Return whether the HF name maps to the gate half of fused FC1."""

        return "gate_proj" in hf_name or ".w1." in hf_name

    def _is_fused_fc1_up_proj(self, hf_name: str) -> bool:
        """Return whether the HF name maps to the up half of fused FC1."""

        return "up_proj" in hf_name or ".w3." in hf_name

    def _infer_hf_expert_idx(self, hf_name: str) -> Optional[int]:
        """Return the expert index embedded in an HF MoE weight name."""

        parts = hf_name.split(".")
        try:
            experts_idx = parts.index("experts")
        except ValueError:
            return None
        if experts_idx + 1 >= len(parts):
            return None
        try:
            return int(parts[experts_idx + 1])
        except ValueError:
            return None

    def _strip_hf_expert_index(self, hf_name: str) -> str:
        """Drop the ``experts.<idx>`` index from an HF MoE weight name.

        A shared-outer adapter's shared side is replicated across experts, so it
        is exported under the expert-agnostic name (``experts.gate_proj`` rather
        than ``experts.0.gate_proj``) that the serving loader keys its 3D-shared
        branch on. Mirrors :meth:`_infer_hf_expert_idx`'s name parsing.
        """

        parts = hf_name.split(".")
        try:
            experts_idx = parts.index("experts")
        except ValueError:
            return hf_name
        if experts_idx + 1 < len(parts) and parts[experts_idx + 1].isdigit():
            del parts[experts_idx + 1]
        return ".".join(parts)

    def _split_qkv_linear_out_weight(
        self,
        megatron_model: Union[MegatronModel, List[MegatronModel]],
        linear_out_weight: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Split a fused LoRA linear_out tensor for QKV adapters."""

        model = megatron_model[0] if isinstance(megatron_model, list) else megatron_model
        # Pass the LoRA rank as feature_dim so split_qkv_weights doesn't
        # mistake it for an FP8 compressed hidden_size.
        feature_dim = linear_out_weight.shape[-1] if linear_out_weight.ndim == 2 else None
        q_out, k_out, v_out = split_qkv_weights(
            model.config, linear_out_weight, feature_dim=feature_dim
        )
        return {"q_proj": q_out, "k_proj": k_out, "v_proj": v_out}

    def _split_gdn_in_proj_linear_out_weight(
        self,
        megatron_model: Union[MegatronModel, List[MegatronModel]],
        linear_out_weight: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Split a fused LoRA linear_out tensor for GDN in_proj adapters."""

        model = megatron_model[0] if isinstance(megatron_model, list) else megatron_model
        tp_size = parallel_state.get_tensor_model_parallel_world_size()
        feature_dim = linear_out_weight.shape[1]
        qkvz, ba = split_gdn_linear_weights(
            model.config, linear_out_weight, tp_size=tp_size, feature_dim=feature_dim
        )
        qkv, z, b, a = _split_gdn_grouped_to_separate(
            model.config, qkvz, ba, feature_dim=feature_dim
        )
        return {"in_proj_qkv": qkv, "in_proj_z": z, "in_proj_b": b, "in_proj_a": a}

    def _build_lora_hf_names(self, base_hf_weight_names: List[str]) -> tuple[List[str], List[str]]:
        """Build LoRA A/B names for a list of HF base parameter names."""

        linear_in_hf_names = [
            self._make_lora_param_name(base_name, ".linear_in.weight")
            for base_name in base_hf_weight_names
        ]
        linear_out_hf_names = [
            self._make_lora_param_name(base_name, ".linear_out.weight")
            for base_name in base_hf_weight_names
        ]
        return linear_in_hf_names, linear_out_hf_names

    def _collect_packed_expert_adapter_tensors(
        self,
        linear_in_tensor: torch.Tensor,
        linear_out_tensor: torch.Tensor,
        expert_linear_in_gathered: Optional[List[torch.Tensor]],
        expert_linear_out_gathered: Optional[List[torch.Tensor]],
        num_moe_experts: int,
    ) -> tuple[List[torch.Tensor], List[torch.Tensor]]:
        """Collect one LoRA A/B tensor per expert for grouped expert exports."""

        per_expert_linear_in: List[torch.Tensor] = []
        per_expert_linear_out: List[torch.Tensor] = []
        for expert_idx in range(num_moe_experts):
            per_expert_linear_in.append(
                self._select_expert_adapter_weight(
                    linear_in_tensor, expert_linear_in_gathered, expert_idx, num_moe_experts
                )
            )
            per_expert_linear_out.append(
                self._select_expert_adapter_weight(
                    linear_out_tensor, expert_linear_out_gathered, expert_idx, num_moe_experts
                )
            )
        return per_expert_linear_in, per_expert_linear_out

    def _build_packed_expert_linear_out_by_base(
        self,
        megatron_model: List[MegatronModel],
        base_hf_weight_names: List[str],
        per_expert_linear_out: List[torch.Tensor],
        is_expert: bool,
    ) -> Dict[str, torch.Tensor]:
        """Build per-base stacked LoRA-B tensors for packed grouped-expert export."""

        if not per_expert_linear_out:
            return {}

        # Handle fused adapters (qkv/gate_up/gdn in_proj) by splitting per-expert then stacking.
        per_base_linear_out = self._get_fused_adapter_linear_out_slices(
            megatron_model, base_hf_weight_names, per_expert_linear_out[0], is_expert=is_expert
        )
        if per_base_linear_out is None:
            stacked = torch.stack(per_expert_linear_out, dim=0)
            return {base_name: stacked for base_name in base_hf_weight_names}

        per_base_stacks: Dict[str, List[torch.Tensor]] = {name: [] for name in base_hf_weight_names}
        for expert_out in per_expert_linear_out:
            per_base = self._get_fused_adapter_linear_out_slices(
                megatron_model, base_hf_weight_names, expert_out, is_expert=is_expert
            )
            assert per_base is not None, "Expected fused adapter split for expert LoRA"
            for base_name in base_hf_weight_names:
                per_base_stacks[base_name].append(per_base[base_name])

        return {
            base_name: torch.stack(parts, dim=0) for base_name, parts in per_base_stacks.items()
        }

    def _split_fused_fc1_linear_out_weight(
        self, linear_out_weight: torch.Tensor, *, is_expert: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Split fused FC1 LoRA linear_out into gate/up with TP-aware ordering."""

        tp_size = 1 if is_expert else parallel_state.get_tensor_model_parallel_world_size()
        if tp_size <= 1:
            return torch.chunk(linear_out_weight, 2, dim=0)

        shard_size = linear_out_weight.shape[0] // tp_size
        if shard_size * tp_size != linear_out_weight.shape[0] or shard_size % 2 != 0:
            return torch.chunk(linear_out_weight, 2, dim=0)

        shards = torch.split(linear_out_weight, shard_size, dim=0)
        gate_parts = []
        up_parts = []
        for shard in shards:
            gate_shard, up_shard = torch.chunk(shard, 2, dim=0)
            gate_parts.append(gate_shard)
            up_parts.append(up_shard)
        gate = torch.cat(gate_parts, dim=0)
        up = torch.cat(up_parts, dim=0)
        return gate, up

    def _gather_expert_adapter_weight(self, weight: torch.Tensor) -> Optional[List[torch.Tensor]]:
        """Gather expert-sharded adapter weights across EP ranks when needed."""
        ep_size = parallel_state.get_expert_model_parallel_world_size()
        if ep_size <= 1:
            return None
        gathered = [torch.empty_like(weight) for _ in range(ep_size)]
        torch.distributed.all_gather(
            gathered, weight, group=parallel_state.get_expert_model_parallel_group()
        )
        return gathered

    def _select_expert_adapter_weight(
        self, weight: torch.Tensor, gathered: List[torch.Tensor], expert_idx: int, num_experts: int
    ) -> torch.Tensor:
        """Select the per-expert adapter weight slice if present."""

        ep_size = parallel_state.get_expert_model_parallel_world_size()
        if ep_size <= 1:
            return weight[expert_idx] if weight.ndim > 2 else weight

        num_experts_per_rank = num_experts // ep_size
        rank = expert_idx // num_experts_per_rank
        if weight.ndim > 2:
            local_expert_idx = expert_idx % num_experts_per_rank
            return gathered[rank][local_expert_idx]
        return gathered[rank]

    def _megatron_global_adapters_info_all_pp_ranks(
        self, megatron_model: Union[MegatronModel, List[MegatronModel]]
    ) -> List[tuple[str, str, bool, bool, bool, int, int, int, int]]:
        """Get all adapters' information tuple:
         (global_base_name, local_base_prefix, input_is_parallel, base_linear_is_parallel,
          requires_expert_splits, alpha, dim, pp_rank, vp_stage)
        across all pipeline parallel ranks."""
        # Cache the result after first call
        if hasattr(self, "_cached_param_objects_adapter"):
            return self._cached_param_objects_adapter

        if not isinstance(megatron_model, list):
            megatron_model = [megatron_model]

        from megatron.bridge.conversion.model_bridge import _megatron_local_name_to_global

        pp_group = parallel_state.get_pipeline_model_parallel_group()
        pp_rank = get_pg_rank(pp_group)
        model_config = unwrap_model(megatron_model)[0].config
        global_param_objects: List[tuple[str, str, bool, bool, bool, int, int, int, int]] = []

        for vp_stage, model in enumerate(megatron_model):
            for local_param_name, _ in itertools.chain(model.named_parameters(), persistent_buffers(model)):  # type: ignore[name-defined]
                if "_extra_state" in local_param_name:
                    continue
                local_param_name = self._unwrap_name(local_param_name)
                global_param_name = _megatron_local_name_to_global(
                    megatron_model, model_config, local_param_name, vp_stage
                )
                # only collect linear_in.weight for deduplication
                if not self._is_adapter_param_name(
                    global_param_name
                ) or not global_param_name.endswith(".linear_in.weight"):
                    continue

                local_base_prefix = local_param_name.partition(".adapter.")[0]
                global_base_name = global_param_name[: -len(".linear_in.weight")]
                adapter, to_wrap = self._get_adapter_wrap_module(
                    local_base_prefix, megatron_model, vp_stage
                )
                if isinstance(adapter, ModuleDict):
                    adapter_name = local_param_name.removeprefix(
                        local_base_prefix + ".adapter."
                    ).split(".")[0]
                    adapter = adapter[adapter_name]
                if (
                    hasattr(adapter, "linear_in")
                    and hasattr(adapter, "input_is_parallel")
                    and hasattr(adapter, "base_linear_is_parallel")
                ):
                    input_is_parallel = adapter.input_is_parallel
                    base_linear_is_parallel = not getattr(adapter, "replicate_adapter", False)
                    requires_expert_splits = adapter.linear_in.weight.ndim > 2
                elif isinstance(adapter, LinearAdapter):
                    # Adapter wrapping a plain nn.Linear: no parallelism layout
                    # and the wrapped module has no Megatron ``config`` to derive one from.
                    input_is_parallel = False
                    base_linear_is_parallel = False
                    requires_expert_splits = False
                else:
                    attrs = get_adapter_attributes_from_linear(
                        to_wrap,
                        is_expert=is_expert_linear(local_base_prefix),
                        pg_collection=adapter.pg_collection,
                    )
                    input_is_parallel = attrs.input_is_parallel
                    base_linear_is_parallel = attrs.base_linear_is_parallel
                    requires_expert_splits = False
                global_param_objects.append(
                    (
                        global_base_name,
                        local_base_prefix,
                        input_is_parallel,
                        base_linear_is_parallel,
                        requires_expert_splits,
                        adapter.alpha,
                        adapter.dim,
                        pp_rank,
                        vp_stage,
                    )
                )

        gathered_global_param_objects = [None] * pp_group.size()
        torch.distributed.all_gather_object(
            gathered_global_param_objects, global_param_objects, group=pp_group
        )

        # flatten the list, sort it and remove duplicates
        # the order matters here, casually re-order will cause a hang.
        flattened_names = list(set(sum(gathered_global_param_objects, [])))

        # the order cannot be changed, this sync for all ranks for conversion
        # change this might cause a hang
        gathered_global_param_objects = sorted(
            flattened_names, key=lambda x: extract_sort_key(x[0])
        )

        self._cached_param_objects_adapter = gathered_global_param_objects

        return gathered_global_param_objects

    def _construct_adapters_names(self, prefix: str, adapter_key: Optional[str]) -> tuple[str, str]:
        """Build linear_in/linear_out parameter names for an adapter.

        Args:
            prefix: Base module prefix without any adapter suffix (global or local, depending on caller).
            adapter_key: Optional adapter identifier used by CanonicalLoRA (e.g. ``adapter_q``). ``None`` for
                standard single-adapter LoRA modules.

        Returns:
            Tuple ``(linear_in_name, linear_out_name)`` containing the parameter names for the adapter's
            input and output projection weights.
        """
        linear_in_name, linear_out_name = prefix + ".adapter", prefix + ".adapter"
        if adapter_key is not None:
            linear_in_name += f".{adapter_key}"
            linear_out_name += f".{adapter_key}"
        linear_in_name += ".linear_in.weight"
        linear_out_name += ".linear_out.weight"
        return linear_in_name, linear_out_name

    def build_adapter_conversion_tasks(
        self,
        megatron_model: Union[MegatronModel, List[MegatronModel]],
        exclude_adapter_base_prefixes: Iterable[str] | None = None,
    ) -> Dict[str, List[AdapterWeightConversionTask]]:
        """Construct adapter merge tasks keyed by their base parameter.

        The returned dict is keyed by the *global* LoRA-wrapped parameter name
        (e.g., ``decoder.layers.0.mlp.linear_fc1.to_wrap.weight``). Each value
        contains the adapter tasks (canonical or regular) that should be
        merged into that base weight.
        """

        if not isinstance(megatron_model, list):
            megatron_model = [megatron_model]

        adapters_info = self._megatron_global_adapters_info_all_pp_ranks(megatron_model)
        tasks_by_base: Dict[str, List[AdapterWeightConversionTask]] = defaultdict(list)  # type: ignore[name-defined]
        excluded_prefixes = tuple(exclude_adapter_base_prefixes or ())

        from megatron.bridge.conversion.model_bridge import WeightConversionTask

        # `MegatronModelBridge` mixes in this class and provides `mapping_registry`.
        assert hasattr(self, "mapping_registry"), "MegatronModelBridge must define mapping_registry"
        mapping_registry = self.mapping_registry()  # type: ignore[attr-defined]

        for (
            global_base_name,
            local_base_prefix,
            input_is_parallel,
            base_linear_is_parallel,
            requires_expert_splits,
            alpha,
            dim,
            pp_rank,
            vp_stage,
        ) in adapters_info:
            # global_base_name example: decoder.layers.0.mlp.linear_fc1.adapter.adapter_q
            global_base_prefix, _, adapter_suffix = global_base_name.partition(".adapter")
            if excluded_prefixes and global_base_prefix.startswith(excluded_prefixes):
                continue
            if (
                ".local_experts." in global_base_prefix
                and parallel_state.get_expert_model_parallel_world_size() > 1
            ):
                raise NotImplementedError(
                    "LoRA export with EP > 1 requires grouped experts; sequential experts are unsupported"
                )

            adapter_key = None
            if adapter_suffix:
                key_token = adapter_suffix.split(".")[-1]
                if key_token.startswith("adapter_"):
                    adapter_key = key_token

            global_linear_in_name, global_linear_out_name = self._construct_adapters_names(
                global_base_prefix, adapter_key
            )
            # In case the adapter doesn't exist locally, we use the global names
            local_linear_in_name, local_linear_out_name = (
                global_linear_in_name,
                global_linear_out_name,
            )

            base_suffix = ".weight"
            if is_expert_linear(global_base_prefix) and ".local_experts." not in global_base_prefix:
                # To get expert layer hf mapping properly
                base_suffix = ".weight0"

            base_mapping = mapping_registry.megatron_to_hf_lookup(
                f"{global_base_prefix}{base_suffix}"
            )
            if base_mapping is not None and adapter_key is not None:
                # A canonical adapter can target a dormant projection (Gemma shared K/V).
                if not self._get_base_hf_param_names_for_adapter(
                    mapping_registry, global_base_prefix, adapter_key, base_suffix
                ):
                    continue
            if isinstance(base_mapping, ConcatenatedQKVMapping) and adapter_key is not None:
                raise ValueError(
                    f"Cannot export canonical Q/K/V adapters for {global_base_prefix} "
                    f"as the single HF projection {base_mapping.hf_param}"
                )

            hf_linear_in_name = self._resolve_hf_adapter_param_name(
                mapping_registry, global_base_prefix, ".linear_in.weight", base_suffix, adapter_key
            )
            hf_linear_out_name = self._resolve_hf_adapter_param_name(
                mapping_registry, global_base_prefix, ".linear_out.weight", base_suffix, adapter_key
            )

            linear_in_module, linear_in_weight = None, None
            linear_out_module, linear_out_weight = None, None
            if parallel_state.get_pipeline_model_parallel_rank() == pp_rank:
                adapter, to_wrap = self._get_adapter_wrap_module(
                    local_base_prefix, megatron_model, vp_stage
                )
                if isinstance(adapter, ModuleDict):
                    adapter = adapter[adapter_key]
                linear_in_module, linear_in_weight = adapter.linear_in, adapter.linear_in.weight
                linear_out_module, linear_out_weight = adapter.linear_out, adapter.linear_out.weight
                local_linear_in_name, local_linear_out_name = self._construct_adapters_names(
                    local_base_prefix, adapter_key
                )

            # Pick mapping strategies based on base layer parallelism
            if base_linear_is_parallel:
                linear_in_mapping_cls = (
                    RowParallelMapping if input_is_parallel else ColumnParallelMapping
                )
                linear_out_mapping_cls = ColumnParallelMapping
                if isinstance(base_mapping, MambaInProjMapping):
                    # LoRA B shares the base projection's per-rank z|x|B|C|dt layout.
                    linear_out_mapping_cls = MambaInProjMapping
            else:
                linear_in_mapping_cls = ReplicatedMapping
                linear_out_mapping_cls = ReplicatedMapping

            if isinstance(base_mapping, ConcatenatedQKVMapping):
                # LoRA B follows the same interleaved Q/K/V rows as the base weight.
                linear_out_mapping_cls = ConcatenatedQKVMapping
                if linear_out_module is not None and not base_linear_is_parallel:
                    # A plain linear adapter has no attention config of its own.
                    linear_out_module = to_wrap

            linear_in_task = WeightConversionTask(
                param_name=local_linear_in_name,
                global_param_name=global_linear_in_name,
                mapping=linear_in_mapping_cls(
                    megatron_param=local_linear_in_name, hf_param=hf_linear_in_name
                ),
                pp_rank=pp_rank,
                vp_stage=vp_stage,
                megatron_module=linear_in_module,
                param_weight=linear_in_weight,
            )

            linear_out_task = WeightConversionTask(
                param_name=local_linear_out_name,
                global_param_name=global_linear_out_name,
                mapping=linear_out_mapping_cls(
                    megatron_param=local_linear_out_name, hf_param=hf_linear_out_name
                ),
                pp_rank=pp_rank,
                vp_stage=vp_stage,
                megatron_module=linear_out_module,
                param_weight=linear_out_weight,
            )

            # LoRA B produces the base FC1's rows, so it shares their interleaved order. The
            # config decides expert layouts on every PP stage; canonical adapters cover one
            # projection each, and only FC1 adapters need the config.
            base_param_name = f"{global_base_prefix}.weight"
            glu_interleave_size = (
                get_glu_interleave_size(unwrap_model(megatron_model)[0].config, base_param_name)
                if adapter_key is None and classify_glu_fc1(base_param_name) is not None
                else None
            )

            tasks_by_base[global_base_prefix].append(
                AdapterWeightConversionTask(
                    global_base_prefix=global_base_prefix,
                    adapter_key=adapter_key,
                    alpha=alpha,
                    dim=dim,
                    requires_expert_splits=requires_expert_splits,
                    linear_in_task=linear_in_task,
                    linear_out_task=linear_out_task,
                    glu_interleave_size=glu_interleave_size,
                )
            )

        return tasks_by_base

    def materialize_adapter_weights(
        self, adapter_tasks: List[AdapterWeightConversionTask]
    ) -> List[AdapterWeight]:
        """Run adapter merge tasks to gather full adapter weights."""

        from megatron.bridge.conversion.model_bridge import MegatronWeightTuple

        materialized: List[AdapterWeight] = []
        for adapter_task in adapter_tasks:
            if adapter_task.requires_expert_splits:
                linear_in_tp_axis = (
                    2 if isinstance(adapter_task.linear_in_task.mapping, RowParallelMapping) else 1
                )
                linear_in_tensor = self._materialize_grouped_expert_adapter_tensor(
                    adapter_task.linear_in_task, tp_axis=linear_in_tp_axis
                )
                linear_out_tensor = self._materialize_grouped_expert_adapter_tensor(
                    adapter_task.linear_out_task, tp_axis=1
                )
            else:
                linear_in_dict = adapter_task.linear_in_task.mapping.megatron_to_hf(
                    _gather_gtp_weight(adapter_task.linear_in_task.param_weight),
                    adapter_task.linear_in_task.megatron_module,
                )
                linear_in_tensor = next(iter(linear_in_dict.values()))

                linear_out_dict = adapter_task.linear_out_task.mapping.megatron_to_hf(
                    _gather_gtp_weight(adapter_task.linear_out_task.param_weight),
                    adapter_task.linear_out_task.megatron_module,
                )
                linear_out_tensor = next(iter(linear_out_dict.values()))

            if adapter_task.glu_interleave_size is not None:
                linear_out_tensor = self._lora_b_to_gate_up_rows(
                    linear_out_tensor,
                    adapter_task.glu_interleave_size,
                    adapter_task.linear_out_task.mapping,
                )

            materialized.append(
                AdapterWeight(
                    global_base_prefix=adapter_task.global_base_prefix,
                    adapter_key=adapter_task.adapter_key,
                    alpha=adapter_task.alpha,
                    dim=adapter_task.dim,
                    linear_in_weight=MegatronWeightTuple(
                        adapter_task.linear_in_task.param_name,
                        linear_in_tensor,
                        adapter_task.linear_in_task.vp_stage,
                    ),
                    linear_out_weight=MegatronWeightTuple(
                        adapter_task.linear_out_task.param_name,
                        linear_out_tensor,
                        adapter_task.linear_out_task.vp_stage,
                    ),
                )
            )

        return materialized

    @staticmethod
    def _lora_b_to_gate_up_rows(
        linear_out: torch.Tensor, interleave_size: int, mapping: "MegatronParamMapping"
    ) -> torch.Tensor:
        """Give each gathered TP shard of LoRA B [gate; up] rows, as the base FC1 export does."""
        row_dim = linear_out.ndim - 2
        tp_size = mapping.tp_size if isinstance(mapping, ColumnParallelMapping) else 1
        shards = torch.chunk(linear_out, tp_size, dim=row_dim)
        return torch.cat(
            [deinterleave_glu_tensor(shard, interleave_size, row_dim=row_dim) for shard in shards],
            dim=row_dim,
        )

    def _materialize_grouped_expert_adapter_tensor(
        self, task: "WeightConversionTask", *, tp_axis: int
    ) -> torch.Tensor:
        """Broadcast and gather grouped-expert adapter weights on their real expert-TP axis."""

        mapping = task.mapping
        tensor = mapping.broadcast_from_pp_rank(
            _gather_gtp_weight(task.param_weight), cache_key=task.global_param_name
        )
        assert tensor is not None, f"Expected adapter tensor for {task.global_param_name}"
        tensor = mapping.maybe_dequantize(tensor)
        if mapping.tp_size > 1:
            tensor = torch.cat(mapping.gather_from_tp_ranks(tensor), dim=tp_axis)
        return tensor

    @staticmethod
    def _make_hf_weight(
        megatron_param_name: Optional[str],
        with_megatron_names: bool,
        hf_name: str,
        tensor: torch.Tensor,
    ) -> "HFWeightTuple":
        """Build the exported tuple, attaching the source Megatron name only when requested.

        Adapter weights always come from exactly one Megatron parameter, so the sourced tuple
        carries a one-element ``megatron_param_names``; a missing source (not expected on any
        current path) is reported as an empty tuple rather than silently dropping the flag.
        """
        from megatron.bridge.conversion.model_bridge import HFSourcedWeightTuple, HFWeightTuple

        if with_megatron_names:
            sources = (megatron_param_name,) if megatron_param_name is not None else ()
            return HFSourcedWeightTuple(hf_name, tensor, sources)
        return HFWeightTuple(hf_name, tensor)

    def stream_adapter_weights_megatron_to_hf(
        self,
        megatron_model: Union[MegatronModel, List[MegatronModel]],
        cpu: bool = True,
        show_progress: bool = True,
        exclude_adapter_base_prefixes: Iterable[str] | None = None,
        expand_shared_outer: bool = False,
        stack_3d_moe: bool = False,
        with_megatron_names: bool = False,
    ) -> Iterable["HFWeightTuple"]:
        """Stream only adapter weights without merging them into base tensors.

        Each adapter is classified into one export topology (default / packed-expert
        / shared-outer) by :meth:`_select_adapter_emitter` and emitted by the
        matching ``_emit_*_adapter`` method. The loop holds no per-topology logic.

        ``stack_3d_moe`` emits shared-outer routed-expert LoRA as the two stacked
        3D tensors vLLM's ``FusedMoE3DWithLoRA`` consumer looks up (``...experts.base_layer``
        for gate_up_proj, bare ``...experts`` for down_proj), instead of the per-expert
        2D ``pack_moe`` layout. It is the vLLM-3D-MoE analogue of ``expand_shared_outer``
        and takes precedence over it for shared-outer adapters.

        ``with_megatron_names`` yields :class:`HFSourcedWeightTuple` values whose
        ``megatron_param_names`` is the one-element tuple holding the adapter's ``linear_in``
        (lora_A) or ``linear_out`` (lora_B) Megatron weight name; the default keeps the
        two-field :class:`HFWeightTuple`.
        """
        if not isinstance(megatron_model, list):
            megatron_model = [megatron_model]

        num_moe_experts = megatron_model[0].config.num_moe_experts
        adapter_tasks_by_base = self.build_adapter_conversion_tasks(
            megatron_model, exclude_adapter_base_prefixes=exclude_adapter_base_prefixes
        )
        adapter_tasks = list(itertools.chain.from_iterable(adapter_tasks_by_base.values()))
        if not adapter_tasks:
            return

        assert hasattr(self, "mapping_registry"), "MegatronModelBridge must define mapping_registry"
        mapping_registry = self.mapping_registry()  # type: ignore[attr-defined]

        for adapter_task in self._with_progress_tracking(
            adapter_tasks, "Streaming adapter weights", show_progress
        ):
            adapter_weight = self.materialize_adapter_weights([adapter_task])[0]

            linear_in_tensor = adapter_weight.linear_in_weight.weight
            linear_out_tensor = adapter_weight.linear_out_weight.weight
            # Megatron weight names behind lora_A / lora_B, surfaced with ``with_megatron_names``.
            source_names = (
                adapter_weight.linear_in_weight.param_name,
                adapter_weight.linear_out_weight.param_name,
            )
            emit_in = functools.partial(self._make_hf_weight, source_names[0], with_megatron_names)
            emit_out = functools.partial(self._make_hf_weight, source_names[1], with_megatron_names)
            is_expert = is_expert_linear(adapter_task.global_base_prefix)
            is_grouped_expert = (
                is_expert and ".local_experts." not in adapter_task.global_base_prefix
            )
            is_shared_outer_lora = (
                is_grouped_expert and linear_in_tensor.ndim != linear_out_tensor.ndim
            )

            base_suffixes = [".weight"]
            if is_grouped_expert:
                base_suffixes = [f".weight{expert_num}" for expert_num in range(num_moe_experts)]

            # If the HF base names don't include experts.N, emit packed expert weights
            # (stacked along dim 0) once per HF name instead of duplicating per expert.
            packed_expert = False
            base_hf_weight_names: List[str] = []
            if is_grouped_expert:
                base_hf_weight_names = self._get_base_hf_param_names_for_adapter(
                    mapping_registry,
                    adapter_task.global_base_prefix,
                    adapter_task.adapter_key,
                    base_suffixes[0],
                )
                if base_hf_weight_names and not any(
                    self._infer_hf_expert_idx(name) is not None for name in base_hf_weight_names
                ):
                    packed_expert = True

            if is_shared_outer_lora and (stack_3d_moe or not packed_expert):
                yield from self._stream_shared_outer_adapter_weights(
                    megatron_model,
                    mapping_registry,
                    adapter_task,
                    linear_in_tensor,
                    linear_out_tensor,
                    num_moe_experts,
                    cpu,
                    expand_shared_outer=expand_shared_outer,
                    stack_3d_moe=stack_3d_moe,
                    source_names=source_names,
                    with_megatron_names=with_megatron_names,
                )
                continue

            expert_linear_in_gathered = None
            expert_linear_out_gathered = None
            if is_grouped_expert:
                expert_linear_in_gathered = self._gather_expert_adapter_weight(linear_in_tensor)
                expert_linear_out_gathered = self._gather_expert_adapter_weight(linear_out_tensor)

            if packed_expert:
                linear_in_hf_names, linear_out_hf_names = self._build_lora_hf_names(
                    base_hf_weight_names
                )
                per_expert_linear_in, per_expert_linear_out = (
                    self._collect_packed_expert_adapter_tensors(
                        linear_in_tensor,
                        linear_out_tensor,
                        expert_linear_in_gathered,
                        expert_linear_out_gathered,
                        num_moe_experts,
                    )
                )

                if not per_expert_linear_in or not per_expert_linear_out:
                    raise ValueError(
                        f"Expected to find per-expert adapter weights for grouped expert "
                        f"linear layer but none found, global_base_prefix={adapter_task.global_base_prefix}"
                    )
                # Serving layouts keep the shared factor once. PEFT packs one slice per expert.
                if is_shared_outer_lora and not expand_shared_outer:
                    if linear_in_tensor.ndim == 2:
                        per_expert_linear_in = per_expert_linear_in[:1]
                    else:
                        per_expert_linear_out = per_expert_linear_out[:1]
                linear_in_stacked = torch.stack(per_expert_linear_in, dim=0)
                if cpu:
                    linear_in_stacked = linear_in_stacked.cpu()

                if adapter_task.adapter_key is None:
                    linear_out_by_base = self._build_packed_expert_linear_out_by_base(
                        megatron_model,
                        base_hf_weight_names,
                        per_expert_linear_out,
                        is_expert=is_expert_linear(adapter_task.global_base_prefix),
                    )
                else:
                    shared_linear_out = torch.stack(per_expert_linear_out, dim=0)
                    linear_out_by_base = {
                        base_name: shared_linear_out for base_name in base_hf_weight_names
                    }

                for index, base_name in enumerate(base_hf_weight_names):
                    linear_out_stacked = linear_out_by_base[base_name]
                    if cpu:
                        linear_out_stacked = linear_out_stacked.cpu()
                    yield emit_in(linear_in_hf_names[index], linear_in_stacked)
                    yield emit_out(linear_out_hf_names[index], linear_out_stacked)

                continue

            for base_suffix in base_suffixes:
                current_linear_in_tensor = linear_in_tensor
                current_linear_out_tensor = linear_out_tensor
                if is_grouped_expert:
                    expert_idx = int(base_suffix[len(".weight") :])
                    current_linear_in_tensor = self._select_expert_adapter_weight(
                        linear_in_tensor, expert_linear_in_gathered, expert_idx, num_moe_experts
                    )
                    current_linear_out_tensor = self._select_expert_adapter_weight(
                        linear_out_tensor, expert_linear_out_gathered, expert_idx, num_moe_experts
                    )

                if cpu:
                    current_linear_in_tensor = current_linear_in_tensor.cpu()
                    current_linear_out_tensor = current_linear_out_tensor.cpu()

                base_hf_weight_names = self._get_base_hf_param_names_for_adapter(
                    mapping_registry,
                    adapter_task.global_base_prefix,
                    adapter_task.adapter_key,
                    base_suffix,
                )
                linear_in_hf_names, linear_out_hf_names = self._build_lora_hf_names(
                    base_hf_weight_names
                )
                if adapter_task.adapter_key is None:
                    # Handle fused adapters (e.g., gate/up or q/k/v) by splitting the fused tensor
                    # into per-base slices keyed by the HF weight names.
                    # Example: base_hf_weight_names = ["...gate_proj.weight", "...up_proj.weight"]
                    per_base_linear_out = self._get_fused_adapter_linear_out_slices(
                        megatron_model,
                        base_hf_weight_names,
                        current_linear_out_tensor,
                        is_expert=is_expert_linear(adapter_task.global_base_prefix),
                    )
                    if per_base_linear_out is not None:
                        for index, base_name in enumerate(base_hf_weight_names):
                            current_linear_out_tensor = per_base_linear_out.get(base_name)
                            if isinstance(current_linear_out_tensor, _AbsentProjectionSentinel):
                                # Bridge explicitly declared this projection absent (e.g.,
                                # v_proj on Gemma4 global-attention K=V layers).  Skip it.
                                continue
                            assert current_linear_out_tensor is not None, (
                                f"No linear_out slice for {base_name!r}. "
                                "Return ABSENT_PROJECTION from _split_qkv_linear_out_weight "
                                "to intentionally skip a projection."
                            )
                            yield emit_in(linear_in_hf_names[index], current_linear_in_tensor)
                            yield emit_out(linear_out_hf_names[index], current_linear_out_tensor)
                        continue

                self._require_single_adapter_target(base_hf_weight_names)
                yield emit_in(linear_in_hf_names[0], current_linear_in_tensor)
                yield emit_out(linear_out_hf_names[0], current_linear_out_tensor)

    def _stream_shared_outer_adapter_weights(
        self,
        megatron_model: List[MegatronModel],
        mapping_registry: "MegatronMappingRegistry",
        adapter_task: AdapterWeightConversionTask,
        linear_in_tensor: torch.Tensor,
        linear_out_tensor: torch.Tensor,
        num_moe_experts: int,
        cpu: bool,
        expand_shared_outer: bool,
        stack_3d_moe: bool = False,
        source_names: Optional[Tuple[str, str]] = None,
        with_megatron_names: bool = False,
    ) -> Iterable["HFWeightTuple"]:
        """Stream a shared-outer grouped-expert LoRA adapter (SGLang PR #21466).

        One side is a 2D LoRA matrix shared across experts; the other is a
        per-expert 3D pack. By default the shared side is emitted once as a
        ``[1, ...]`` tensor under the expert-agnostic HF name. With
        ``expand_shared_outer``, it is replicated under per-expert 2D names
        (vLLM 2D ``pack_moe`` contract); the training-side parameter stays shared.

        With ``stack_3d_moe``, the whole adapter is emitted as the two stacked 3D
        tensors vLLM's 3D-MoE consumer (``FusedMoE3DWithLoRA``) looks up:
        ``...experts.base_layer`` (gate_up_proj) and bare ``...experts`` (down_proj),
        with axis order ``lora_A=(E, r, in)`` and ``lora_B=(out, r, E)``. This is the
        vLLM-3D-MoE analogue of the 2D ``expand_shared_outer`` path and is required
        for 3D-MoE models (``is_3d_moe_weight=True``) that are not using vLLM's 2D
        mixed MoE LoRA format.
        """

        is_expert = is_expert_linear(adapter_task.global_base_prefix)
        in_name, out_name = source_names if source_names is not None else (None, None)

        if stack_3d_moe:
            yield from self._stream_shared_outer_adapter_weights_3d_moe(
                megatron_model,
                mapping_registry,
                adapter_task,
                linear_in_tensor,
                linear_out_tensor,
                num_moe_experts,
                cpu,
                is_expert,
                source_names=source_names,
                with_megatron_names=with_megatron_names,
            )
            return

        for side_tensor, side_suffix, side_source in (
            (linear_in_tensor, ".linear_in.weight", in_name),
            (linear_out_tensor, ".linear_out.weight", out_name),
        ):
            emit = functools.partial(self._make_hf_weight, side_source, with_megatron_names)
            if side_tensor.ndim == 2 and not expand_shared_outer:
                # Shared side: emit one [1, out, in] tensor. A shared linear_in
                # feeding a fused gate/up FC1 maps to two HF names, so the same
                # tensor is emitted for each projection.
                current = side_tensor.cpu() if cpu else side_tensor
                current = current.unsqueeze(0)

                base_hf_weight_names = self._get_base_hf_param_names_for_adapter(
                    mapping_registry,
                    adapter_task.global_base_prefix,
                    adapter_task.adapter_key,
                    ".weight0",
                )
                for base_name in base_hf_weight_names:
                    hf_name = self._make_lora_param_name(
                        self._strip_hf_expert_index(base_name), side_suffix
                    )
                    yield emit(hf_name, current)
                continue

            if side_tensor.ndim == 2 and expand_shared_outer:
                # Expand the shared factor under per-expert 2D names (vLLM pack_moe).
                # The tensor is reused across experts, not cloned.
                shared_current = side_tensor.cpu() if cpu else side_tensor
                for expert_idx in range(num_moe_experts):
                    base_hf_weight_names = self._get_base_hf_param_names_for_adapter(
                        mapping_registry,
                        adapter_task.global_base_prefix,
                        adapter_task.adapter_key,
                        f".weight{expert_idx}",
                    )
                    for base_name in base_hf_weight_names:
                        hf_name = self._make_lora_param_name(base_name, side_suffix)
                        if hf_name is None:
                            continue
                        yield emit(hf_name, shared_current)
                continue

            # Per-expert side: emit one slice per global expert. A fused FC1
            # linear_out (gate+up) is split per HF projection name; otherwise the
            # single projection is emitted directly.
            gathered = self._gather_expert_adapter_weight(side_tensor)
            for expert_idx in range(num_moe_experts):
                current = self._select_expert_adapter_weight(
                    side_tensor, gathered, expert_idx, num_moe_experts
                )
                if cpu:
                    current = current.cpu()

                base_hf_weight_names = self._get_base_hf_param_names_for_adapter(
                    mapping_registry,
                    adapter_task.global_base_prefix,
                    adapter_task.adapter_key,
                    f".weight{expert_idx}",
                )
                side_hf_names = [
                    self._make_lora_param_name(name, side_suffix) for name in base_hf_weight_names
                ]

                per_base = None
                if side_suffix == ".linear_out.weight" and adapter_task.adapter_key is None:
                    per_base = self._get_fused_adapter_linear_out_slices(
                        megatron_model, base_hf_weight_names, current, is_expert=is_expert
                    )
                if per_base is None:
                    yield emit(side_hf_names[0], current)
                    continue
                for index, base_name in enumerate(base_hf_weight_names):
                    chunk = per_base.get(base_name)
                    assert chunk is not None, f"unknown projection name: {base_name!r}"
                    yield emit(side_hf_names[index], chunk)

    def _stream_shared_outer_adapter_weights_3d_moe(
        self,
        megatron_model: List[MegatronModel],
        mapping_registry: "MegatronMappingRegistry",
        adapter_task: AdapterWeightConversionTask,
        linear_in_tensor: torch.Tensor,
        linear_out_tensor: torch.Tensor,
        num_moe_experts: int,
        cpu: bool,
        is_expert: bool,
        source_names: Optional[Tuple[str, str]] = None,
        with_megatron_names: bool = False,
    ) -> Iterable["HFWeightTuple"]:
        """Emit a shared-outer routed-expert LoRA adapter in vLLM 3D-MoE layout.

        vLLM's 3D-MoE LoRA consumer (``FusedMoE3DWithLoRA`` → ``_stack_moe_lora_weights``)
        looks up exactly two stacked 3D tensors per registered ``...experts`` module:

          * ``...experts.base_layer.lora_{A,B}.weight`` — gate_up_proj (gate+up fused)
          * ``...experts.lora_{A,B}.weight``            — down_proj (bare)

        with axis order ``lora_A=(E, r, in)`` and ``lora_B=(out, r, E)``. The
        per-expert 2D names emitted by the ``expand_shared_outer`` path never match,
        so vLLM silently drops the routed-expert LoRA. This stacks the full global
        expert set (``num_moe_experts``) into those two 3D tensors; vLLM EP-slices
        ``[expert_start:expert_end]`` at load time, so the global stack is a no-op for
        non-EP and correct for EP.

        Each adapter task is either FC1 (gate_up → ``base_layer``) or FC2 (down →
        bare), distinguished by the HF base weight names it resolves to. A fused FC1
        ``linear_out`` carries gate+up on its output dim already, matching vLLM's
        ``2*moe_intermediate`` w13 fused stack, so no gate/up re-split is needed.
        """
        in_name, out_name = source_names if source_names is not None else (None, None)

        # Resolve the HF base names for expert 0 to discover this adapter's projection
        # (gate_up vs down) and the expert-agnostic stem (...experts).
        base_hf_weight_names = self._get_base_hf_param_names_for_adapter(
            mapping_registry, adapter_task.global_base_prefix, adapter_task.adapter_key, ".weight0"
        )
        if not base_hf_weight_names:
            return

        is_gate_up = any(
            self._is_fused_fc1_gate_proj(n) or self._is_fused_fc1_up_proj(n)
            for n in base_hf_weight_names
        )
        # stem e.g. "model.layers.0.mlp.experts.gate_proj.weight" -> "...mlp.experts".
        stem = (
            self._strip_hf_expert_index(base_hf_weight_names[0]).split(".experts")[0] + ".experts"
        )

        # --- lora_A: shared linear_in (r, in) -> broadcast to (E, r, in) ---
        # Shared-outer keeps lora_A as a 2D tensor reused across experts; expand it
        # along a leading expert axis. (A per-expert lora_A would be unexpected here,
        # but the selection path handles it uniformly if it ever occurs.)
        if linear_in_tensor.ndim == 2:
            lora_a_3d = linear_in_tensor.unsqueeze(0).expand(num_moe_experts, -1, -1).contiguous()
        else:
            gathered_in = self._gather_expert_adapter_weight(linear_in_tensor)
            lora_a_3d = torch.stack(
                [
                    self._select_expert_adapter_weight(
                        linear_in_tensor, gathered_in, i, num_moe_experts
                    )
                    for i in range(num_moe_experts)
                ],
                dim=0,
            )
        if cpu:
            lora_a_3d = lora_a_3d.cpu()

        # --- lora_B: per-expert linear_out (E, out, r) -> permute to (out, r, E) ---
        # ``_select_expert_adapter_weight`` returns the per-expert slice across EP
        # ranks uniformly (EP>1 gathers, EP=1 indexes the local expert dim); stacking
        # all global experts yields the (E, out, r) tensor vLLM expects, already
        # carrying gate+up fused on the output dim for FC1.
        gathered_out = self._gather_expert_adapter_weight(linear_out_tensor)
        if gathered_out is None and linear_out_tensor.ndim > 2:
            # EP=1: tensor is already (E, out, r), skip the per-expert stack loop.
            linear_out_all = linear_out_tensor
        else:
            linear_out_all = torch.stack(
                [
                    self._select_expert_adapter_weight(
                        linear_out_tensor, gathered_out, i, num_moe_experts
                    )
                    for i in range(num_moe_experts)
                ],
                dim=0,
            )
        lora_b_3d = linear_out_all.permute(1, 2, 0).contiguous()
        if cpu:
            lora_b_3d = lora_b_3d.cpu()

        suffix = "base_layer." if is_gate_up else ""
        yield self._make_hf_weight(
            in_name, with_megatron_names, f"{stem}.{suffix}lora_A.weight", lora_a_3d
        )
        yield self._make_hf_weight(
            out_name, with_megatron_names, f"{stem}.{suffix}lora_B.weight", lora_b_3d
        )

    def _get_fused_adapter_linear_out_slices(
        self,
        megatron_model: List[MegatronModel],
        base_hf_weight_names: List[str],
        linear_out_tensor: torch.Tensor,
        is_expert: bool = False,
    ) -> Optional[Dict[str, torch.Tensor]]:
        """Return per-base-name linear_out slices for fused adapters, else None.

        This supports fused QKV adapters (split into q/k/v) and fused FC1 adapters
        (split into gate/up along dim=0). The returned dict is keyed by the HF
        base weight name (e.g. `...q_proj.weight` or `...gate_proj.weight`).
        """

        if self._is_fused_qkv(base_hf_weight_names):
            qkv_linear_out_weights = self._split_qkv_linear_out_weight(
                megatron_model, linear_out_tensor
            )
            per_base: Dict[str, torch.Tensor] = {}
            for base_name in base_hf_weight_names:
                projection_key = self._infer_qkv_projection_from_name(base_name)
                if projection_key is None:
                    continue
                per_base[base_name] = qkv_linear_out_weights[projection_key]
            return per_base

        if self._is_gdn_in_proj_split(base_hf_weight_names):
            gdn_linear_out_weights = self._split_gdn_in_proj_linear_out_weight(
                megatron_model, linear_out_tensor
            )
            per_base = {}
            for base_name in base_hf_weight_names:
                projection_key = self._infer_gdn_in_proj_projection_from_name(base_name)
                if projection_key is None:
                    raise ValueError(f"Unknown GDN in_proj base weight name: {base_name}")
                per_base[base_name] = gdn_linear_out_weights[projection_key]
            return per_base

        is_fused_fc1 = self._is_fused_fc1_gate_up(base_hf_weight_names, linear_out_tensor)
        if is_fused_fc1:
            gate_weight, up_weight = self._split_fused_fc1_linear_out_weight(
                linear_out_tensor, is_expert=is_expert
            )
            per_base = {}
            for base_name in base_hf_weight_names:
                if self._is_fused_fc1_gate_proj(base_name):
                    per_base[base_name] = gate_weight
                elif self._is_fused_fc1_up_proj(base_name):
                    per_base[base_name] = up_weight
                else:
                    raise ValueError(f"Unknown fused-fc1 base weight name: {base_name}")
            return per_base

        return None

    @staticmethod
    def _require_single_adapter_target(hf_weight_names: Collection[str]) -> None:
        if len(hf_weight_names) != 1:
            raise ValueError(
                f"LoRA export has no projection split for these HF weights: {list(hf_weight_names)}"
            )

    def _merge_lora_adapter_weights(
        self,
        megatron_model: List[MegatronModel],
        converted_weights_dict: Dict[str, torch.Tensor],
        adapter_weights: List[AdapterWeight],
        *,
        hf_state_dict: Mapping[str, torch.Tensor] | None = None,
    ) -> Dict[str, torch.Tensor]:
        """Merge LoRA adapter weights back into the base tensor for HF export."""

        if not converted_weights_dict:
            # Nothing to merge on this rank (e.g., non-owning PP rank or filtered mapping).
            return converted_weights_dict

        if all(w.adapter_key in ADAPTER_NAME_MAP.values() for w in adapter_weights):
            return self._merge_canonical_adapter_from_weights(
                megatron_model, converted_weights_dict, adapter_weights
            )

        assert (
            len(adapter_weights) == 1
        ), "Expected a single adapter weight for standard LoRA merging"

        adapter_weight = adapter_weights[0]
        alpha, dim = adapter_weight.alpha, adapter_weight.dim
        linear_in_weight = adapter_weight.linear_in_weight.weight
        linear_out_weight = adapter_weight.linear_out_weight.weight
        num_moe_experts = megatron_model[0].config.num_moe_experts
        is_expert = is_expert_linear(adapter_weight.global_base_prefix)
        is_grouped_expert = is_expert and ".local_experts." not in adapter_weight.global_base_prefix
        expert_linear_in_gathered = None
        expert_linear_out_gathered = None
        if is_grouped_expert:
            expert_linear_in_gathered = self._gather_expert_adapter_weight(linear_in_weight)
            expert_linear_out_gathered = self._gather_expert_adapter_weight(linear_out_weight)

        base_weight = next(iter(converted_weights_dict.values()))
        base_weight_shape = base_weight.shape
        weight_names = converted_weights_dict.keys()
        if self._is_gdn_in_proj_split(weight_names):
            # GDN in_proj LoRA is defined on the fused Megatron tensor; split it into
            # the four HF tensors (qkv/z/b/a) before merging.
            config = unwrap_model(megatron_model)[0].config
            hidden_size = config.hidden_size
            qk_dim = config.linear_key_head_dim * config.linear_num_key_heads
            v_dim = config.linear_value_head_dim * config.linear_num_value_heads
            num_v_heads = config.linear_num_value_heads
            fused_dim0 = 2 * qk_dim + 2 * v_dim + 2 * num_v_heads

            base_device = base_weight.device
            linear_out_on_base = (
                linear_out_weight
                if linear_out_weight.device == base_device
                else linear_out_weight.to(base_device)
            )
            linear_in_on_base = (
                linear_in_weight
                if linear_in_weight.device == base_device
                else linear_in_weight.to(base_device)
            )
            dummy_base = torch.zeros(
                (fused_dim0, hidden_size), device=base_device, dtype=base_weight.dtype
            )
            lora_weight = LoRAMerge().merge(
                dummy_base, linear_out_on_base, linear_in_on_base, alpha, dim, tp_group=None
            )

            tp_size = parallel_state.get_tensor_model_parallel_world_size()
            qkvz, ba = split_gdn_linear_weights(config, lora_weight, tp_size=tp_size)
            qkv, z, b, a = _split_gdn_grouped_to_separate(config, qkvz, ba)
            gdn_slices = {"in_proj_qkv": qkv, "in_proj_z": z, "in_proj_b": b, "in_proj_a": a}

            for hf_name, base_tensor in list(converted_weights_dict.items()):
                projection_key = self._infer_gdn_in_proj_projection_from_name(hf_name)
                if projection_key is None:
                    raise ValueError(f"Unknown GDN in_proj weight name: {hf_name}")
                converted_weights_dict[hf_name] = base_tensor + gdn_slices[projection_key]

            return converted_weights_dict
        linear_out_weight_shape_view = (
            linear_out_weight[0] if linear_out_weight.ndim > 2 else linear_out_weight
        )
        is_fused_fc1 = self._is_fused_fc1_gate_up(
            weight_names, linear_out_weight_shape_view, base_weight_shape
        )
        is_fused_qkv = self._is_fused_qkv(weight_names) and not is_expert
        if not (is_expert or is_fused_fc1 or is_fused_qkv):
            self._require_single_adapter_target(weight_names)
        qkv_linear_out_weights = (
            self._get_fused_adapter_linear_out_slices(
                megatron_model, list(weight_names), linear_out_weight
            )
            if is_fused_qkv
            else None
        )
        fc1_gate_weight = fc1_up_weight = None
        if is_fused_fc1 and not is_expert:
            fc1_gate_weight, fc1_up_weight = self._split_fused_fc1_linear_out_weight(
                linear_out_weight, is_expert=is_expert
            )

        for hf_name, base_weight in list(converted_weights_dict.items()):
            current_linear_in_weight = linear_in_weight
            current_linear_out_weight = linear_out_weight
            if is_grouped_expert:
                expert_idx = self._infer_hf_expert_idx(hf_name)
                if expert_idx is not None:
                    current_linear_in_weight = self._select_expert_adapter_weight(
                        linear_in_weight, expert_linear_in_gathered, expert_idx, num_moe_experts
                    )
                    current_linear_out_weight = self._select_expert_adapter_weight(
                        linear_out_weight, expert_linear_out_gathered, expert_idx, num_moe_experts
                    )
            if is_fused_fc1:
                if is_expert:
                    fc1_gate_weight, fc1_up_weight = self._split_fused_fc1_linear_out_weight(
                        current_linear_out_weight, is_expert=is_expert
                    )
                if self._is_fused_fc1_gate_proj(hf_name):
                    current_linear_out_weight = fc1_gate_weight
                elif self._is_fused_fc1_up_proj(hf_name):
                    current_linear_out_weight = fc1_up_weight
                else:
                    raise ValueError(f"Unknown weight name: {hf_name}")
            elif is_fused_qkv and qkv_linear_out_weights is not None:
                current_linear_out_weight = qkv_linear_out_weights[hf_name]
                if current_linear_out_weight is ABSENT_PROJECTION:
                    # Some Gemma checkpoints store dormant K/V. Preserve their base values.
                    if not hf_state_dict or hf_name not in hf_state_dict:
                        del converted_weights_dict[hf_name]
                    continue

            merged_weight = self._merge_single_adapter_weight(
                base_weight, alpha, dim, current_linear_in_weight, current_linear_out_weight
            )
            converted_weights_dict[hf_name] = merged_weight

        return converted_weights_dict

    def _merge_grouped_export_adapter_weights(
        self,
        task: "WeightConversionTask",
        base: torch.Tensor,
        adapter_tasks: List[AdapterWeightConversionTask],
    ) -> torch.Tensor:
        """Merge this rank's expert before the HF mapping gathers and permutes its weights."""
        from megatron.bridge.utils.common import extract_expert_number_from_param

        if len(adapter_tasks) != 1 or adapter_tasks[0].adapter_key is not None:
            raise ValueError(f"Expected one grouped expert adapter for {task.global_param_name}")
        adapter = adapter_tasks[0]
        local_index = extract_expert_number_from_param(task.param_name)
        a = _gather_gtp_weight(adapter.linear_in_task.param_weight)
        b = _gather_gtp_weight(adapter.linear_out_task.param_weight)
        return self._merge_single_adapter_weight(
            base,
            adapter.alpha,
            adapter.dim,
            a[local_index] if a.ndim == 3 else a,
            b[local_index] if b.ndim == 3 else b,
            tp_group=task.mapping.tp_group,
        )

    def _merge_single_adapter_weight(
        self,
        base_weight: torch.Tensor,
        alpha: int,
        dim: int,
        linear_in_weight: torch.Tensor,
        linear_out_weight: torch.Tensor,
        *,
        tp_group: torch.distributed.ProcessGroup | None = None,
    ) -> torch.Tensor:
        """Merge a single adapter's weights with base weight.

        The merge is performed in float32 to avoid precision loss from
        bfloat16 matmul (adapter weights are often stored in bf16).
        The result is cast back to the original base weight dtype.
        """

        orig_dtype = base_weight.dtype
        merger = LoRAMerge()
        base_device = base_weight.device
        linear_out_on_base = linear_out_weight.to(device=base_device, dtype=torch.float32)
        linear_in_on_base = linear_in_weight.to(device=base_device, dtype=torch.float32)
        merged = merger.merge(
            base_weight.float(),
            linear_out_on_base,
            linear_in_on_base,
            alpha,
            dim,
            tp_group=tp_group,
        )
        return merged.to(orig_dtype)

    def _merge_canonical_adapter_from_weights(
        self,
        megatron_model: List[MegatronModel],
        converted_weights_dict: Dict[str, torch.Tensor],
        adapter_weights: List[AdapterWeight],
    ) -> Dict[str, torch.Tensor]:
        """Merge CanonicalLoRA adapters using pre-materialized adapter weights."""

        adapter_lookup = {aw.adapter_key: aw for aw in adapter_weights}
        expert_linear_in_gathered: Dict[str, List[torch.Tensor]] = {}
        expert_linear_out_gathered: Dict[str, List[torch.Tensor]] = {}
        base_prefix = adapter_weights[0].global_base_prefix
        num_moe_experts = megatron_model[0].config.num_moe_experts
        is_expert = is_expert_linear(base_prefix)
        is_grouped_expert = is_expert and ".local_experts." not in base_prefix
        if is_grouped_expert:
            for adapter_key, adapter_weight in adapter_lookup.items():
                expert_linear_in_gathered[adapter_key] = self._gather_expert_adapter_weight(
                    adapter_weight.linear_in_weight.weight
                )
                expert_linear_out_gathered[adapter_key] = self._gather_expert_adapter_weight(
                    adapter_weight.linear_out_weight.weight
                )

        for hf_name, base_weight in converted_weights_dict.items():
            target_adapter = None
            target_adapter_key = None
            for suffix, adapter_key in ADAPTER_NAME_MAP.items():
                if hf_name.endswith(suffix):
                    target_adapter = adapter_lookup.get(adapter_key)
                    target_adapter_key = adapter_key
                    break

            if target_adapter_key is None:
                raise ValueError(f"Adapter name mapping not found for {hf_name}")
            if target_adapter is None:
                continue

            linear_in_weight = target_adapter.linear_in_weight.weight
            linear_out_weight = target_adapter.linear_out_weight.weight
            if is_grouped_expert:
                expert_idx = self._infer_hf_expert_idx(hf_name)
                if expert_idx is not None:
                    linear_in_weight = self._select_expert_adapter_weight(
                        linear_in_weight,
                        expert_linear_in_gathered.get(target_adapter_key),
                        expert_idx,
                        num_moe_experts,
                    )
                    linear_out_weight = self._select_expert_adapter_weight(
                        linear_out_weight,
                        expert_linear_out_gathered.get(target_adapter_key),
                        expert_idx,
                        num_moe_experts,
                    )

            merged_weight = self._merge_single_adapter_weight(
                base_weight,
                target_adapter.alpha,
                target_adapter.dim,
                linear_in_weight,
                linear_out_weight,
            )
            converted_weights_dict[hf_name] = merged_weight

        return converted_weights_dict


_HF_LORA_SUFFIXES = (".lora_A.weight", ".lora_B.weight")


# Expert projections on which a shared-outer MoE LoRA shares lora_A (the first expert
# linear: gate/up) or lora_B (the second: down). ``base_layer`` / ``experts`` are the
# expert-agnostic stems the vLLM 3D-MoE layout uses for gate_up / down respectively.
_SHARED_OUTER_LORA_A_PROJECTIONS = frozenset(
    {"gate_proj", "up_proj", "gate_up_proj", "w1", "w3", "linear_fc1", "fc1", "base_layer"}
)
_SHARED_OUTER_LORA_B_PROJECTIONS = frozenset({"down_proj", "w2", "linear_fc2", "fc2", "experts"})


def _is_expert_adapter_base_name(base_name: str) -> bool:
    """Return whether an HF LoRA base name addresses a routed-expert projection."""
    return base_name.endswith(".experts") or ".experts." in base_name


def _expected_shared_outer_side(base_name: str) -> Optional[str]:
    """Return the LoRA suffix a shared-outer adapter shares for this projection, if known."""
    projection = base_name.rsplit(".", 1)[-1]
    if projection in _SHARED_OUTER_LORA_A_PROJECTIONS:
        return ".lora_A.weight"
    if projection in _SHARED_OUTER_LORA_B_PROJECTIONS:
        return ".lora_B.weight"
    return None


def _lora_rank_of(lora_suffix: str, tensor: torch.Tensor) -> int:
    """Rank axis of an exported LoRA factor: ``[.., r, in]`` for lora_A, ``[.., out, r]`` for lora_B."""
    return int(tensor.shape[-2] if lora_suffix == ".lora_A.weight" else tensor.shape[-1])


def _classify_shared_outer_expert_export(
    base_name: str, weights: Dict[str, torch.Tensor], module_weights: Dict[str, torch.Tensor]
) -> Optional[str]:
    """Return the shared LoRA suffix of a shared-outer MoE LoRA export, or ``None`` otherwise.

    Shared-outer expert LoRA shares lora_A on the first expert projection (gate/up) and
    lora_B on the second (down). The shared factor is exported once as a ``[1, ...]``
    tensor under the expert-agnostic HF name; its per-expert partner is either the
    numbered 2D slices of the default layout (``...experts.N.<proj>``) or an
    ``[E, ...]`` stack under the same expert-agnostic name. A regular per-expert export
    (equal expert dims on both sides) returns ``None`` and stays on the PEFT
    ``target_parameters`` packing path.

    Raises:
        ValueError: for layouts that are neither -- unequal expert dims with no side equal
            to 1, the shared factor on the wrong side, a rank mismatch between the two
            sides, or a shared factor without any per-expert partner.
    """
    if not _is_expert_adapter_base_name(base_name):
        return None
    lora_a = weights.get(".lora_A.weight")
    lora_b = weights.get(".lora_B.weight")

    if lora_a is not None and lora_b is not None:
        if lora_a.shape[0] == lora_b.shape[0]:
            return None
        shared_sides = [
            suffix
            for suffix, tensor in ((".lora_A.weight", lora_a), (".lora_B.weight", lora_b))
            if tensor.shape[0] == 1
        ]
        if len(shared_sides) != 1:
            raise ValueError(
                f"Cannot pack the MoE LoRA export for {base_name} into PEFT target_parameters: lora_A has expert "
                f"dim {lora_a.shape[0]} but lora_B has {lora_b.shape[0]}. A per-expert pair has equal expert dims "
                "and a shared-outer pair has exactly one side with expert dim 1."
            )
        shared_suffix = shared_sides[0]
        partner_suffix = ".lora_B.weight" if shared_suffix == ".lora_A.weight" else ".lora_A.weight"
        partner_ranks = {_lora_rank_of(partner_suffix, weights[partner_suffix])}
    else:
        shared_suffix, shared = next(iter(weights.items()))
        if shared.shape[0] != 1:
            # A lone per-expert stack is not shared-outer; the packing path reports it as incomplete.
            return None
        partner_suffix = ".lora_B.weight" if shared_suffix == ".lora_A.weight" else ".lora_A.weight"
        prefix, separator, projection = base_name.partition(".experts.")
        sibling = re.compile(
            rf"^{re.escape(prefix)}\.experts\.\d+\.{re.escape(projection)}{re.escape(partner_suffix)}$"
        )
        partners = [
            tensor for name, tensor in module_weights.items() if separator and sibling.match(name)
        ]
        if not partners:
            raise ValueError(
                f"Shared-outer MoE LoRA export for {base_name} has a shared {shared_suffix[1:-7]} factor of shape "
                f"{tuple(shared.shape)} but no per-expert {partner_suffix[1:-7]} partner (neither numbered "
                f"experts.N.{projection or '<proj>'} slices nor an [E, ...] stack under the same name)."
            )
        partner_ranks = {_lora_rank_of(partner_suffix, tensor) for tensor in partners}

    expected_suffix = _expected_shared_outer_side(base_name)
    if expected_suffix is not None and expected_suffix != shared_suffix:
        raise ValueError(
            f"Shared-outer MoE LoRA export for {base_name} shares {shared_suffix[1:-7]}, but a shared-outer adapter "
            "shares lora_A on the first expert projection (gate/up) and lora_B on the second (down); this looks "
            "like a malformed export."
        )
    shared_rank = _lora_rank_of(shared_suffix, weights[shared_suffix])
    if partner_ranks != {shared_rank}:
        raise ValueError(
            f"Shared-outer MoE LoRA export for {base_name} has rank {shared_rank} on its shared "
            f"{shared_suffix[1:-7]} factor but rank(s) {sorted(partner_ranks)} on the per-expert {partner_suffix[1:-7]} side."
        )
    return shared_suffix


def infer_target_modules_from_adapter_weights(adapter_weight_names: Iterable[str]) -> List[str]:
    """Keep full module paths so loading preserves layer selections and exclusions."""
    return sorted(
        {
            _split_hf_lora_weight_name(name)[0].removeprefix("base_model.model.")
            for name in adapter_weight_names
        }
    )


def _split_hf_lora_weight_name(name: str) -> tuple[str, str]:
    """Split an HF-format LoRA weight name into its base target path and LoRA suffix."""

    for suffix in _HF_LORA_SUFFIXES:
        if name.endswith(suffix):
            return name[: -len(suffix)], suffix
    raise ValueError(f"Unsupported adapter weight name: {name}")


def _order_target_parameters(target_parameters: List[str]) -> List[str]:
    """Return PEFT target parameters in stable per-parent order."""

    grouped: Dict[str, List[str]] = defaultdict(list)
    parent_order: List[str] = []
    for base_name in target_parameters:
        parent_name, _, _ = base_name.rpartition(".")
        if parent_name not in grouped:
            parent_order.append(parent_name)
        grouped[parent_name].append(base_name)

    ordered: List[str] = []
    for parent_name in parent_order:
        ordered.extend(sorted(grouped[parent_name]))
    return ordered


def _build_target_parameter_prefixes(target_parameters: List[str]) -> Dict[str, str]:
    """Map PEFT target parameters to their on-disk ParamWrapper prefixes."""

    parameter_prefixes: Dict[str, str] = {}
    parameter_depth_by_parent: Dict[str, int] = defaultdict(int)
    for base_name in target_parameters:
        parent_name, _, _ = base_name.rpartition(".")
        depth = parameter_depth_by_parent[parent_name]
        parameter_prefixes[base_name] = f"base_model.model.{parent_name}" + ".base_layer" * depth
        parameter_depth_by_parent[parent_name] += 1
    return parameter_prefixes


def _pack_target_parameter_adapter_weights(
    lora_a: torch.Tensor, lora_b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert exported target-parameter LoRA tensors into PEFT's ParamWrapper layout.

    Exported factors are ``lora_A [E, r, in]`` and ``lora_B [E, out, r]``. ParamWrapper
    reads ``lora_A`` as ``(E, r, in)`` and ``lora_B`` as ``(out, r, E)``, so the columns
    of the packed ``lora_B`` must be expert-fastest.
    """

    if lora_a.ndim == 3 and lora_b.ndim == 3:
        num_experts, rank, in_features = lora_a.shape
        out_features = lora_b.shape[1]
        packed_lora_a = lora_a.reshape(num_experts * rank, in_features).contiguous()
        packed_lora_b = (
            lora_b.permute(1, 2, 0).reshape(out_features, rank * num_experts).contiguous()
        )
        return packed_lora_a, packed_lora_b

    return lora_a, lora_b


def convert_adapter_weights_to_peft_state(
    adapter_weights: Iterable["HFWeightTuple"], *, allow_serving_layout: bool = False
) -> tuple[Dict[str, torch.Tensor], List[str], List[str]]:
    """Rewrite exported adapter weights into the PEFT on-disk state-dict layout.

    This follows the original adapter export flow as closely as possible: trust
    the exported HF names, write normal 2D LoRA tensors directly under
    ``base_model.model.*``, and only special-case 3D tensors because PEFT stores
    packed parameter targets through ``ParamWrapper``.

    A shared-outer MoE LoRA (one factor shared across experts, the other per-expert)
    has no ``ParamWrapper`` representation, so ``PeftModel.from_pretrained`` cannot load
    it. By default such an export raises; with ``allow_serving_layout=True`` both sides
    are written exactly as exported (the shared factor once as ``[1, ...]`` under the
    expert-agnostic name, next to its per-expert partner), which is the layout serving
    stacks keyed on the leading expert dim (SGLang ``experts_shared_outer_loras``) read.
    """

    adapter_weights = list(adapter_weights)
    if all(adapter_weight.weight.ndim != 3 for adapter_weight in adapter_weights):
        return (
            {
                f"base_model.model.{adapter_weight.param_name}": adapter_weight.weight
                for adapter_weight in adapter_weights
            },
            [adapter_weight.param_name for adapter_weight in adapter_weights],
            [],
        )

    adapter_state: Dict[str, torch.Tensor] = {}
    module_weight_names: List[str] = []
    module_weights: Dict[str, torch.Tensor] = {}
    target_parameters: List[str] = []
    parameter_weights: Dict[str, Dict[str, torch.Tensor]] = defaultdict(dict)

    for adapter_weight in adapter_weights:
        name = adapter_weight.param_name
        tensor = adapter_weight.weight
        base_name, lora_suffix = _split_hf_lora_weight_name(name)
        if tensor.ndim == 3:
            if base_name not in target_parameters:
                target_parameters.append(base_name)
            parameter_weights[base_name][lora_suffix] = tensor
            continue

        adapter_state[f"base_model.model.{name}"] = tensor
        module_weight_names.append(name)
        module_weights[name] = tensor

    # Shared-outer MoE LoRA has no common expert dim to pack along. Validate the layout
    # (exactly one shared side, on the expected projection, matching ranks) and only
    # write it as exported when the caller explicitly asked for the serving layout.
    shared_outer_targets = [
        base_name
        for base_name in target_parameters
        if _classify_shared_outer_expert_export(
            base_name, parameter_weights[base_name], module_weights
        )
        is not None
    ]
    if shared_outer_targets and not allow_serving_layout:
        raise ValueError(
            f"Shared-outer MoE LoRA export for {shared_outer_targets} (a factor shared across experts next to a "
            "per-expert partner) has no PEFT ParamWrapper representation, so PeftModel.from_pretrained could not "
            "load it. Export with expand_shared_outer=True to replicate the shared factor into the per-expert PEFT "
            "layout, or pass allow_serving_layout=True to write the serving layout (SGLang "
            "experts_shared_outer_loras) as exported."
        )
    for base_name in shared_outer_targets:
        for lora_suffix, tensor in parameter_weights[base_name].items():
            name = f"{base_name}{lora_suffix}"
            adapter_state[f"base_model.model.{name}"] = tensor
            module_weight_names.append(name)
    target_parameters = [
        base_name for base_name in target_parameters if base_name not in shared_outer_targets
    ]

    target_parameters = _order_target_parameters(target_parameters)
    parameter_prefixes = _build_target_parameter_prefixes(target_parameters)

    for base_name in target_parameters:
        target_prefix = parameter_prefixes[base_name]
        if base_name in parameter_weights:
            weights = parameter_weights[base_name]
            if ".lora_A.weight" not in weights or ".lora_B.weight" not in weights:
                raise ValueError(f"Incomplete adapter export for target parameter: {base_name}")
            packed_lora_a, packed_lora_b = _pack_target_parameter_adapter_weights(
                weights[".lora_A.weight"], weights[".lora_B.weight"]
            )
        adapter_state[f"{target_prefix}.lora_A.weight"] = packed_lora_a
        adapter_state[f"{target_prefix}.lora_B.weight"] = packed_lora_b

    return adapter_state, module_weight_names, target_parameters


def infer_rank_pattern_from_adapter_weights(
    adapter_weights: Iterable["HFWeightTuple"], *, default_rank: int
) -> Dict[str, int]:
    """Infer PEFT ``rank_pattern`` entries from exported adapter tensors."""

    rank_by_target: Dict[str, int] = {}

    for adapter_weight in adapter_weights:
        name = adapter_weight.param_name
        tensor = adapter_weight.weight
        base_name, lora_suffix = _split_hf_lora_weight_name(name)
        if lora_suffix != ".lora_A.weight":
            continue

        rank = tensor.shape[1] if tensor.ndim == 3 else tensor.shape[0]
        previous_rank = rank_by_target.get(base_name)
        if previous_rank is not None and previous_rank != rank:
            raise ValueError(
                f"Inconsistent LoRA ranks detected for target {base_name}: saw {previous_rank} and {rank}"
            )
        rank_by_target[base_name] = rank

    return {
        target_name: rank for target_name, rank in rank_by_target.items() if rank != default_rank
    }


def build_adapter_config_dict(
    peft_config: PEFT,
    target_modules: List[str],
    target_parameters: Optional[List[str]] = None,
    base_model_name_or_path: Optional[str] = None,
    rank_pattern: Optional[Dict[str, int]] = None,
) -> Dict[str, object]:
    """Build an HF PEFT-compatible ``adapter_config.json`` dictionary.

    The returned dict can be serialised directly with ``json.dump`` and is
    loadable by ``peft.PeftModel.from_pretrained`` without any runtime
    dependency on the ``peft`` pip package.
    """

    config: Dict[str, object] = {
        "peft_type": "LORA",
        "auto_mapping": None,
        "base_model_name_or_path": base_model_name_or_path or "",
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "lora_alpha": getattr(peft_config, "alpha", 32),
        "lora_dropout": 0.0 if target_parameters else getattr(peft_config, "dropout", 0.0),
        "modules_to_save": None,
        "r": getattr(peft_config, "dim", 32),
        "rank_pattern": rank_pattern or {},
        "alpha_pattern": {},
        "target_modules": target_modules,
        "task_type": "CAUSAL_LM",
        "use_dora": False,  # native LoRA has no DoRA variant
        "use_rslora": False,
    }
    if target_parameters:
        config["target_parameters"] = target_parameters
    return config
