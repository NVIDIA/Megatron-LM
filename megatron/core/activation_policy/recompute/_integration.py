# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Internal block- and stack-level integration helpers for static recompute policies."""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from typing import TYPE_CHECKING, Any, Optional

from megatron.core.activation_policy.recompute.policy import (
    LayerMetadata,
    LayerRecomputePolicy,
    apply_layer_recompute_policy_to_config,
    resolve_recompute_policy,
)
from megatron.core.transformer.enums import LayerType

if TYPE_CHECKING:
    from megatron.core.transformer.spec_utils import ModuleSpec
    from megatron.core.transformer.transformer_config import TransformerConfig

_GDP_MODULES = frozenset(("gdp_in_proj", "gdp_qkv"))
_GDN_MODULES = frozenset(("gdn", "gdn_norm_out"))
_DSA_ONLY_MODULES = frozenset(("dsa_simple_routing", "dsa_indexer_k", "dsa_selected_scores"))
_MOE_ONLY_MODULES = frozenset(("moe", "moe_act", "shared_experts"))
_ATTN_ONLY_MODULES = frozenset(("core_attn", "mla_up_proj"))

_ATTN_LIKE_DISALLOWED = frozenset(
    ("mlp", *_MOE_ONLY_MODULES, *_GDN_MODULES, *_GDP_MODULES, *_DSA_ONLY_MODULES)
)
_DSA_DISALLOWED = frozenset(("mlp", *_MOE_ONLY_MODULES, *_GDN_MODULES, *_GDP_MODULES))
_NON_ATTN_BASE_DISALLOWED = frozenset((*_ATTN_ONLY_MODULES, *_GDP_MODULES, *_DSA_ONLY_MODULES))

_HYBRID_DISALLOWED_MODULES: dict[str, frozenset[str]] = {
    "attention": _ATTN_LIKE_DISALLOWED,
    "mla": _ATTN_LIKE_DISALLOWED,
    "dsa": _DSA_DISALLOWED,
    "csa": _ATTN_LIKE_DISALLOWED,
    "mlp": frozenset((*_NON_ATTN_BASE_DISALLOWED, *_MOE_ONLY_MODULES, *_GDN_MODULES)),
    "moe": frozenset((*_NON_ATTN_BASE_DISALLOWED, "mlp", *_GDN_MODULES)),
    "mamba": frozenset((*_NON_ATTN_BASE_DISALLOWED, "mlp", *_MOE_ONLY_MODULES, *_GDN_MODULES)),
    "gdp": frozenset(
        (*_ATTN_ONLY_MODULES, "mlp", *_MOE_ONLY_MODULES, *_GDN_MODULES, *_DSA_ONLY_MODULES)
    ),
    "gdn": frozenset((*_NON_ATTN_BASE_DISALLOWED, "mlp", *_MOE_ONLY_MODULES)),
    "kda": frozenset((*_NON_ATTN_BASE_DISALLOWED, "mlp", *_MOE_ONLY_MODULES)),
}


def validate_block_recompute_policy_runtime_features(config: "TransformerConfig") -> None:
    """Reject unsupported runtime features enabled after TransformerConfig.__post_init__."""
    if (
        config.overlap_moe_expert_parallel_comm
        or config.cpu_offloading
        or config.cuda_graph_impl != "none"
        or config.enable_cuda_graph
        or config.external_cuda_graph
        or config.moe_shortcut_connection
    ):
        raise ValueError(
            "recompute_policy is not supported with overlap_moe_expert_parallel_comm, "
            "cpu_offloading, CUDA graphs, or moe_shortcut_connection (including post-init "
            "mutations)."
        )


def validate_built_layer_recompute_policy(
    module: Any, policy: LayerRecomputePolicy, global_layer_idx: int, *, is_hybrid: bool = False
) -> None:
    """Validate post-construction module backend capabilities for selective policies."""
    if (
        policy.mode == "selective"
        and "moe_act" in policy.modules
        and hasattr(getattr(module, "mlp", None), "experts")
    ):
        from megatron.core.transformer.moe.experts import TEGroupedMLP

        if not isinstance(module.mlp.experts, TEGroupedMLP):
            prefix = "Hybrid layer" if is_hybrid else "layer"
            raise ValueError(
                f"Selective recompute module 'moe_act' on {prefix} {global_layer_idx} "
                f"requires TEGroupedMLP, got {type(module.mlp.experts).__name__}."
            )


def _unwrap_spec_target(spec: Any) -> Any:
    target = getattr(spec, "module", spec)
    while isinstance(target, partial):
        target = target.func
    return target


def _infer_transformer_block_layer_traits(layer_spec: "ModuleSpec") -> tuple[str, bool, bool]:
    """Return ``(mlp_layer_type, is_gdn_attention, is_dsa_attention)`` for a layer spec."""
    from megatron.core.ssm.gated_delta_net import GatedDeltaNet, GatedDeltaNet2
    from megatron.core.transformer.experimental_attention_variant.dsa import DSAttention
    from megatron.core.transformer.experimental_attention_variant.dsa_gqa import (
        DSGQACoreAttention,
        DSGroupedSelfAttention,
    )
    from megatron.core.transformer.moe.moe_layer import BaseMoELayer, MoESubmodules
    from megatron.core.transformer.spec_utils import ModuleSpec

    submodules = getattr(layer_spec, "submodules", None)

    mlp_spec = getattr(submodules, "mlp", None)
    is_moe = False
    if isinstance(mlp_spec, ModuleSpec) and isinstance(mlp_spec.submodules, MoESubmodules):
        is_moe = True
    else:
        mlp_target = mlp_spec.module if isinstance(mlp_spec, ModuleSpec) else mlp_spec
        while isinstance(mlp_target, partial):
            if isinstance(mlp_target.keywords.get("submodules"), MoESubmodules):
                is_moe = True
                break
            mlp_target = mlp_target.func
        if not is_moe and isinstance(mlp_target, type) and issubclass(mlp_target, BaseMoELayer):
            is_moe = True

    attn_spec = getattr(submodules, "self_attention", None)
    attn_target = _unwrap_spec_target(attn_spec)
    core_attn_spec = getattr(getattr(attn_spec, "submodules", None), "core_attention", None)
    core_attn_target = _unwrap_spec_target(core_attn_spec)
    is_gdn = isinstance(attn_target, type) and issubclass(
        attn_target, (GatedDeltaNet, GatedDeltaNet2)
    )
    is_dsa = (
        isinstance(attn_target, type) and issubclass(attn_target, DSGroupedSelfAttention)
    ) or (
        isinstance(core_attn_target, type)
        and issubclass(core_attn_target, (DSAttention, DSGQACoreAttention))
    )
    return ("moe" if is_moe else "dense"), is_gdn, is_dsa


def get_transformer_block_global_layer_ids(
    config: "TransformerConfig",
    num_local_layers: int,
    *,
    pp_rank: int,
    vp_stage: Optional[int],
    layer_offset: int,
    strict: bool = False,
) -> list[int]:
    """Return 0-based global decoder layer indices for a TransformerBlock stage chunk."""
    if config.pipeline_model_parallel_layout is not None:
        layer_ids = list(
            config.pipeline_model_parallel_layout.get_layer_id_list(
                layer_type=LayerType.decoder, vp_stage=vp_stage, pp_rank=pp_rank
            )
        )
        if len(layer_ids) == num_local_layers:
            return layer_ids
        if strict:
            raise ValueError(
                "pipeline_model_parallel_layout returned "
                f"{len(layer_ids)} decoder layer IDs for pp_rank={pp_rank}, "
                f"vp_stage={vp_stage}, expected {num_local_layers}."
            )
    return list(range(layer_offset, layer_offset + num_local_layers))


def resolve_transformer_block_recompute_policies(
    config: "TransformerConfig",
    layer_specs: Sequence["ModuleSpec"],
    *,
    pp_rank: int,
    vp_stage: Optional[int],
    layer_offset: int,
    global_layer_ids: Optional[Sequence[int]] = None,
) -> tuple[tuple[LayerRecomputePolicy, ...], bool]:
    """Resolve and validate per-layer recompute policies for ``TransformerBlock``."""
    validate_block_recompute_policy_runtime_features(config)
    assert config.recompute_policy is not None

    global_ids = (
        list(global_layer_ids)
        if global_layer_ids is not None
        else get_transformer_block_global_layer_ids(
            config,
            len(layer_specs),
            pp_rank=pp_rank,
            vp_stage=vp_stage,
            layer_offset=layer_offset,
            strict=True,
        )
    )
    if len(global_ids) != len(layer_specs):
        raise ValueError(
            f"global_layer_ids length ({len(global_ids)}) does not match "
            f"layer_specs length ({len(layer_specs)})."
        )
    traits = [_infer_transformer_block_layer_traits(spec) for spec in layer_specs]
    layer_metas = [
        LayerMetadata(
            global_layer_idx=global_ids[idx],
            local_layer_idx=idx,
            pp_rank=pp_rank,
            vp_stage=0 if vp_stage is None else vp_stage,
            layer_type=layer_type,
        )
        for idx, (layer_type, _is_gdn, _is_dsa) in enumerate(traits)
    ]
    policies = resolve_recompute_policy(
        config.recompute_policy,
        layer_metas,
        total_num_layers=config.num_layers,
        pp_size=config.pipeline_model_parallel_size,
        vp_size=config.virtual_pipeline_model_parallel_size or 1,
    )

    for (layer_type, is_gdn, is_dsa), meta, policy in zip(traits, layer_metas, policies):
        if policy.mode != "selective":
            continue
        selected = set(policy.modules)
        gdp_invalid = selected & _GDP_MODULES
        if gdp_invalid:
            raise ValueError(
                f"Selective recompute modules {sorted(gdp_invalid)} are not valid "
                f"for GPT {layer_type!r} layer {meta.global_layer_idx} "
                "(GDP modules require a GatedDeltaProductMixer layer)."
            )
        gdn_invalid = selected & _GDN_MODULES
        if gdn_invalid and not is_gdn:
            raise ValueError(
                f"Selective recompute modules {sorted(gdn_invalid)} are not valid "
                f"for non-GDN GPT {layer_type!r} layer {meta.global_layer_idx}."
            )
        if "core_attn" in selected and is_gdn:
            raise ValueError(
                f"Selective recompute module 'core_attn' is not valid for GDN GPT "
                f"{layer_type!r} layer {meta.global_layer_idx}; use 'gdn' or 'gdn_norm_out'."
            )
        dsa_invalid = selected & _DSA_ONLY_MODULES
        if dsa_invalid and not is_dsa:
            raise ValueError(
                f"Selective recompute modules {sorted(dsa_invalid)} are not valid "
                f"for non-DSA GPT {layer_type!r} layer {meta.global_layer_idx}."
            )
        if layer_type == "dense":
            invalid = selected & _MOE_ONLY_MODULES
            if invalid:
                raise ValueError(
                    f"Selective recompute modules {sorted(invalid)} are not valid "
                    f"for dense layer {meta.global_layer_idx}."
                )
        elif layer_type == "moe":
            if "mlp" in selected:
                raise ValueError(
                    f"Selective recompute module 'mlp' is not valid for MoE layer "
                    f"{meta.global_layer_idx}; use 'moe', 'moe_act', or 'shared_experts'."
                )
            if "shared_experts" in selected and config.moe_shared_expert_intermediate_size is None:
                raise ValueError(
                    f"Selective recompute module 'shared_experts' is not valid for MoE "
                    f"layer {meta.global_layer_idx} when "
                    "moe_shared_expert_intermediate_size is None."
                )

    has_full = any(policy.mode == "full" for policy in policies)
    return policies, has_full


def _mamba_spec_is_gdp(mamba_spec: Any) -> bool:
    from megatron.core.ssm.gated_delta_product import GatedDeltaProductMixer

    mixer_spec = getattr(getattr(mamba_spec, "submodules", None), "mixer", None)
    mixer_target = _unwrap_spec_target(mixer_spec)
    return isinstance(mixer_target, type) and issubclass(mixer_target, GatedDeltaProductMixer)


def resolve_and_project_hybrid_recompute_policies(
    config: "TransformerConfig",
    layer_config_list: Sequence["TransformerConfig"],
    submodules: Any,
    custom_layer_types: Sequence[Any],
    *,
    pp_rank: int,
    vp_stage: Optional[int],
    pp_layer_offset: int,
) -> tuple[tuple[LayerRecomputePolicy, ...], bool, list["TransformerConfig"]]:
    """Validate, resolve, and project per-layer recompute policies for ``HybridStack``."""
    from megatron.core.models.hybrid.layers import utils as layer_utils

    validate_block_recompute_policy_runtime_features(config)
    assert config.recompute_policy is not None

    for idx, lc in enumerate(layer_config_list):
        sub_conflicts = [
            field
            for field, active in (
                ("recompute_granularity", lc.recompute_granularity is not None),
                ("recompute_method", lc.recompute_method is not None),
                ("recompute_num_layers", lc.recompute_num_layers is not None),
                ("moe_layer_recompute", bool(lc.moe_layer_recompute)),
                ("distribute_saved_activations", bool(lc.distribute_saved_activations)),
                (
                    "recompute_policy",
                    lc.recompute_policy is not None
                    and lc.recompute_policy != config.recompute_policy,
                ),
                (
                    "recompute_modules",
                    bool(lc.recompute_modules) and lc.recompute_modules != ["core_attn"],
                ),
            )
            if active
        ]
        if sub_conflicts:
            raise ValueError(
                f"Hybrid layer {pp_layer_offset + idx} cannot specify layer-local "
                f"recompute settings ({', '.join(sub_conflicts)}) together with "
                "top-level recompute_policy."
            )
        sub_unsupported = [
            field
            for field, active in (
                ("cpu_offloading", bool(lc.cpu_offloading)),
                (f"cuda_graph_impl={lc.cuda_graph_impl!r}", lc.cuda_graph_impl != "none"),
                ("enable_cuda_graph", bool(lc.enable_cuda_graph)),
                ("external_cuda_graph", bool(lc.external_cuda_graph)),
                ("overlap_moe_expert_parallel_comm", bool(lc.overlap_moe_expert_parallel_comm)),
                ("enable_mhc_connections", bool(lc.enable_mhc_connections)),
                ("wide_residual", lc.wide_residual is not None),
                ("moe_shortcut_connection", bool(lc.moe_shortcut_connection)),
            )
            if active
        ]
        if sub_unsupported:
            raise ValueError(
                f"Hybrid layer {pp_layer_offset + idx} enables features unsupported "
                f"with recompute_policy: {', '.join(sub_unsupported)}."
            )
        if (
            isinstance(lc, layer_utils.DSALayerConfig)
            or getattr(lc, "experimental_attention_variant", None) == "dsa"
        ) and (getattr(lc, "dsa_indexer_topk_freq", 1) or 1) > 1:
            raise ValueError(
                "recompute_policy is not yet supported with DSA index sharing "
                "(dsa_indexer_topk_freq > 1)."
            )

    mamba_is_gdp = _mamba_spec_is_gdp(getattr(submodules, "mamba_layer", None))
    hybrid_type_map = {
        layer_utils.AttentionLayerConfig: "attention",
        layer_utils.MLALayerConfig: "mla",
        layer_utils.DSALayerConfig: "dsa",
        layer_utils.CSALayerConfig: "csa",
        layer_utils.MLPLayerConfig: "mlp",
        layer_utils.MoELayerConfig: "moe",
        layer_utils.MambaLayerConfig: "gdp" if mamba_is_gdp else "mamba",
        layer_utils.GDNLayerConfig: "gdn",
        layer_utils.KDALayerConfig: "kda",
    }
    layer_metas = [
        LayerMetadata(
            global_layer_idx=pp_layer_offset + idx,
            local_layer_idx=idx,
            pp_rank=pp_rank,
            vp_stage=0 if vp_stage is None else vp_stage,
            layer_type=(
                custom_layer_types[idx].__name__.lower()
                if custom_layer_types[idx] is not None
                else hybrid_type_map.get(type(lc), type(lc).__name__.lower())
            ),
        )
        for idx, lc in enumerate(layer_config_list)
    ]
    policies = resolve_recompute_policy(
        config.recompute_policy,
        layer_metas,
        total_num_layers=config.num_layers,
        pp_size=config.pipeline_model_parallel_size,
        vp_size=config.virtual_pipeline_model_parallel_size or 1,
    )

    for idx, (lc, meta, policy) in enumerate(zip(layer_config_list, layer_metas, policies)):
        if policy.mode != "selective" or custom_layer_types[idx] is not None:
            continue
        disallowed = _HYBRID_DISALLOWED_MODULES.get(meta.layer_type, frozenset())
        invalid = set(policy.modules) & disallowed
        if invalid:
            raise ValueError(
                f"Selective recompute modules {sorted(invalid)} are not valid for "
                f"Hybrid {meta.layer_type!r} layer {meta.global_layer_idx}."
            )
        if (
            meta.layer_type == "moe"
            and "shared_experts" in policy.modules
            and lc.moe_shared_expert_intermediate_size is None
        ):
            raise ValueError(
                f"Selective recompute module 'shared_experts' is not valid for Hybrid "
                f"MoE layer {meta.global_layer_idx} when "
                "moe_shared_expert_intermediate_size is None."
            )

    has_full = any(policy.mode == "full" for policy in policies)
    projected = [
        apply_layer_recompute_policy_to_config(lc, policy, clone=True)
        for lc, policy in zip(layer_config_list, policies)
    ]
    return policies, has_full, projected
