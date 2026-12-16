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

# The packed HF ParamWrapper layout follows NVIDIA-NeMo/Megatron-Bridge (Apache-2.0).
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/cce825743d2c6f0ae46ea9cf3dce1811d90e4d6d/src/megatron/bridge/models/conversion/peft_bridge.py

"""Offline conversion of native LoRA checkpoints to Hugging Face PEFT."""

import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file

from megatron.core import dist_checkpointing
from megatron.training.peft import LoRAConfig

from .checkpoint import load_model_config, resolve_checkpoint_path, temporary_distributed_context
from .param_mapping import (
    AutoMapping,
    FusedExpertMapping,
    FusedGatedExpertMapping,
    GatedMLPMapping,
    GDNLinearMapping,
    GDNLinearMappingSeparate,
    MambaInProjMapping,
    QKVMapping,
    _split_gdn_grouped_to_separate,
    split_gdn_linear_weights,
    split_qkv_weights,
)

_FACTOR = re.compile(
    r"(?P<module>.+)\.adapter\.(?:adapter_(?P<component>q|k|v|gate|up)\.)?"
    r"linear_(?P<side>in|out)\.weight(?:(?:\.(?P<section>query|key|value|z|beta|alpha|x|B|C|dt))|_(?P<half>w|v))?$"
)


def _factor_pairs(tensors):
    pairs = {}
    for key, value in tensors.items():
        match = _FACTOR.fullmatch(key)
        if match is None:
            raise ValueError(f"Unsupported adapter tensor {key}")
        module, component, side, section, half = match.groups()
        # TEGroupedMLP adds an experts namespace to the model-state key on disk.
        module = module.replace(".experts.experts.", ".experts.")
        section = section or half
        if section and side != "out":
            raise ValueError(f"Unexpected split input projection {key}")
        factor = section or side
        if re.search(r"(?:^|\.)layers\.(?!\d+\.)", module):
            if value.ndim not in (3, 4):
                raise ValueError(f"Expected a stacked layer axis on dense LoRA tensor {key}")
            layers = (
                (module.replace("layers.", f"layers.{i}.", 1), v) for i, v in enumerate(value)
            )
        else:
            layers = [(module, value)]
        for path, matrix in layers:
            if matrix.ndim not in (2, 3):
                raise ValueError(f"Unsupported shape {tuple(matrix.shape)} for {key}")
            pair = pairs.setdefault((path, component), {})
            if factor in pair:
                raise ValueError(f"Duplicate adapter factor for {path}")
            pair[factor] = matrix
    return pairs


def _hf_outputs(mapping, component, matrix, transformer):
    if type(mapping) is MambaInProjMapping and component is None:
        return [(mapping.hf_param, matrix)]
    if type(mapping) in (GDNLinearMapping, GDNLinearMappingSeparate) and component is None:
        rank = matrix.shape[1]
        qkvz, ba = split_gdn_linear_weights(transformer, matrix, tp_size=1, feature_dim=rank)
        if type(mapping) is GDNLinearMapping:
            return [(mapping.hf_param["qkvz"], qkvz), (mapping.hf_param["ba"], ba)]
        parts = _split_gdn_grouped_to_separate(transformer, qkvz, ba, feature_dim=rank)
        return [(mapping.hf_param[key], part) for key, part in zip(("qkv", "z", "b", "a"), parts)]
    if type(mapping) is QKVMapping:
        if component is None:
            parts = split_qkv_weights(transformer, matrix, feature_dim=matrix.shape[-1])
            return [(mapping.hf_param[key], part) for key, part in zip(("q", "k", "v"), parts)]
        if component in {"q", "k", "v"}:
            if component == "q" and transformer.attention_output_gate:
                raise ValueError(
                    "Canonical query LoRA with output gating requires a separate layout"
                )
            return [(mapping.hf_param[component], matrix)]
    elif type(mapping) is GatedMLPMapping:
        if component is None and matrix.shape[0] % 2 == 0:
            return list(zip((mapping.hf_param["gate"], mapping.hf_param["up"]), matrix.chunk(2)))
        if component in {"gate", "up"}:
            return [(mapping.hf_param[component], matrix)]
    elif (
        type(mapping) is AutoMapping
        and component is None
        and mapping.permute_dims is None
        and not getattr(mapping, "transpose_on_export", False)
    ):
        return [(mapping.hf_param, matrix)]
    raise ValueError(
        f"Unsupported LoRA conversion for {type(mapping).__name__}, component {component}"
    )


def _convert_adapter_weights(tensors, model_config, registry):
    """Convert full native A/B factors using the family's resolved projection mappings."""
    weights = {}
    targets = []
    packed = {}
    ranks = {}
    for (path, component), pair in _factor_pairs(tensors).items():
        if path.rsplit(".", 1)[-1] == "output_layer":
            raise ValueError(
                "Output heads may share input embeddings or contain padded vocabulary rows"
            )
        grouped = ".experts." in path and ".local_experts." not in path
        mapping = registry.megatron_to_hf_lookup(path + (".weight0" if grouped else ".weight"))
        if set(pair) == {"in", "w", "v"}:
            pair = {"in": pair["in"], "out": torch.cat([pair["w"], pair["v"]], dim=-2)}
        if mapping is None:
            raise ValueError(f"No Hugging Face mapping for {path}")
        if type(mapping) in (QKVMapping, GDNLinearMapping, GDNLinearMappingSeparate) and (
            getattr(model_config, "hybrid_layer_config_list", None) is not None
            or getattr(model_config.transformer, "heterogeneous_block_specs", False)
        ):
            raise ValueError(f"Per-layer geometry is required to split the adapter on {path}")
        if type(mapping) is MambaInProjMapping:
            sections = ("z", "x", "B", "C", "dt")
        elif type(mapping) in (GDNLinearMapping, GDNLinearMappingSeparate):
            sections = ("query", "key", "value", "z", "beta", "alpha")
        else:
            sections = ()
        if sections and set(pair) == {"in", *sections}:
            b = torch.cat([pair[name] for name in sections])
        elif set(pair) == {"in", "out"} and not sections:
            b = pair["out"]
        else:
            raise ValueError(
                f"Incomplete or unsupported adapter factors for {path}: {sorted(pair)}"
            )
        a = pair["in"]
        rank = a.shape[-2]
        if rank != b.shape[-1] or (
            not grouped and (a.ndim != 2 or b.ndim != 2 or rank != model_config.peft.dim)
        ):
            raise ValueError(f"Unexpected LoRA rank for {path}")
        if type(mapping) in (GatedMLPMapping, FusedGatedExpertMapping):
            from megatron.training.ckpt.glu_checkpointing import _interleave_sizes

            sizes = _interleave_sizes(model_config.transformer)
            group = "routed" if grouped else ("shared" if ".shared_experts." in path else "dense")
            if sizes[group] is not None:
                raise ValueError(f"Interleaved gate/up adapter export is unsupported for {path}")
        if grouped:
            experts = model_config.transformer.num_moe_experts
            if not experts or any(t.ndim == 3 and t.shape[0] != experts for t in (a, b)):
                raise ValueError(f"Unexpected expert count for {path}")
            a = a.expand(experts, *a.shape[-2:])
            b = b.expand(experts, *b.shape[-2:])
        if type(mapping) in (FusedExpertMapping, FusedGatedExpertMapping):
            if not grouped or mapping.permute_dims or mapping.transpose_on_export:
                raise ValueError(f"Unsupported packed HF expert layout for {path}")
            if mapping.hf_param in packed:
                raise ValueError(f"Duplicate packed adapter for {mapping.hf_param}")
            packed[mapping.hf_param] = (a, b)
            ranks[mapping.hf_param] = rank
            continue
        for expert in range(experts if grouped else 1):
            expert_mapping = (
                registry.megatron_to_hf_lookup(f"{path}.weight{expert}") if grouped else mapping
            )
            factor_a, factor_b = (a[expert], b[expert]) if grouped else (a, b)
            for hf_name, hf_b in _hf_outputs(
                expert_mapping, component, factor_b, model_config.transformer
            ):
                if not hf_name.endswith(".weight"):
                    raise ValueError(f"Expected a linear weight, got {hf_name}")
                target = hf_name.removesuffix(".weight")
                prefix = f"base_model.model.{target}."
                if prefix + "lora_A.weight" in weights:
                    raise ValueError(f"Multiple adapters map to {target}")
                targets.append(target)
                ranks[target] = rank
                # Fused projections share A. Safetensors requires distinct storage per entry.
                weights[prefix + "lora_A.weight"] = factor_a.contiguous().clone()
                weights[prefix + "lora_B.weight"] = hf_b.contiguous().clone()
    # PEFT nests ParamWrappers for parameters that share a parent. Its B matrix
    # uses the expert as the fastest-varying index; A is expert-major.
    depth_by_parent = {}
    for name, (a, b) in sorted(packed.items()):
        parent, _, _ = name.rpartition(".")
        depth = depth_by_parent.get(parent, 0)
        prefix = f"base_model.model.{parent}" + ".base_layer" * depth
        weights[prefix + ".lora_A.weight"] = a.flatten(0, 1).contiguous().clone()
        weights[prefix + ".lora_B.weight"] = b.permute(1, 2, 0).flatten(1).contiguous().clone()
        depth_by_parent[parent] = depth + 1
    if not weights:
        raise ValueError("Checkpoint contains no native LoRA weights")
    return (
        weights,
        sorted(targets),
        sorted(packed),
        {k: v for k, v in ranks.items() if v != model_config.peft.dim},
    )


def export_adapter_checkpoint(bridge, checkpoint, destination):
    """Save a PEFT directory from a native torch_dist checkpoint on one process."""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    if torch.distributed.is_initialized() and torch.distributed.get_world_size() != 1:
        raise ValueError("Run offline adapter export in a single process")
    checkpoint = resolve_checkpoint_path(checkpoint)
    config, _ = load_model_config(checkpoint)
    if type(config.peft) is not LoRAConfig or config.transformer.fp8 or config.transformer.fp4:
        raise ValueError("Expected a native, unquantized single-LoRA checkpoint")
    with temporary_distributed_context():
        metadata = dist_checkpointing.load_tensors_metadata(str(checkpoint))
        selected = {}
        for key, descriptor in metadata.items():
            if key.startswith(("optimizer.", "distrib_optim.")) or "_extra_state" in key:
                continue
            if _FACTOR.fullmatch(key) is None:
                raise ValueError(f"Cannot represent checkpoint tensor {key} in a PEFT adapter")
            selected[key] = descriptor
        state = dist_checkpointing.load(selected, str(checkpoint), validate_access_integrity=False)
    weights, targets, parameters, rank_pattern = _convert_adapter_weights(
        {k: state[k] for k in selected}, config, bridge._model_bridge.mapping_registry()
    )
    policy = config.peft
    info = dict(
        peft_type="LORA",
        task_type="CAUSAL_LM",
        bias="none",
        inference_mode=True,
        r=policy.dim,
        lora_alpha=policy.alpha,
        lora_dropout=policy.dropout,
        target_modules=targets,
        base_model_name_or_path=str(bridge.hf_pretrained.model_name_or_path),
    )
    if parameters:
        info["target_parameters"] = parameters
        info["lora_dropout"] = 0.0  # ParamWrapper supports inference without dropout.
    if rank_pattern:
        info["rank_pattern"] = rank_pattern
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / "adapter"
        staged.mkdir()
        save_file(weights, str(staged / "adapter_model.safetensors"))
        (staged / "adapter_config.json").write_text(json.dumps(info, indent=2) + "\n")
        staged.rename(destination)


def merge_hf_adapter(base_model, adapter_directory):
    """Attach an exported PEFT adapter and return the standalone Hugging Face model."""
    from peft import PeftModel

    return PeftModel.from_pretrained(base_model, adapter_directory).merge_and_unload(
        safe_merge=True
    )
