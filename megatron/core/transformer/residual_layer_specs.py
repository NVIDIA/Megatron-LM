# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Transitional glue for specs whose layers still own part of the residual path."""

from dataclasses import fields, replace

from megatron.core.models.hybrid.layers.hybrid_layer import HybridLayer
from megatron.core.ssm.mamba_layer import MambaLayer, MambaLayerCore
from megatron.core.ssm.mlp_layer import MLPLayer
from megatron.core.ssm.wide_residual_mamba_layer import (
    WideResidualMambaLayer,
    WideResidualMambaLayerSubmodules,
)
from megatron.core.transformer.hyper_connection import HyperConnectionResidual
from megatron.core.transformer.residual_block import PlainResidual, resolve_residual_spec
from megatron.core.transformer.spec_utils import ModuleSpec, build_module, get_module
from megatron.core.transformer.transformer_layer import MoETransformerLayer, TransformerLayer
from megatron.core.transformer.wide_residual import (
    WideResidual,
    WideResidualSubmodules,
    build_wide_residual_stack,
)
from megatron.core.transformer.wide_residual_transformer_layer import (
    WideResidualTransformerLayer,
    WideResidualTransformerLayerSubmodules,
)


def _wide_layer_specs(submodules, residual_spec=None):
    """Select built-in adapters and bind the final residual spec at stack construction."""
    # Transitional glue until layer core specs expose the projections that shortcut
    # fusion binds to the residual read and write.
    adapters = {}
    for field in fields(submodules):
        spec = getattr(submodules, field.name)
        if field.name == "kda_layer" or not isinstance(spec, ModuleSpec):
            continue
        # Custom subclasses can own their own endpoints, hooks, and replay boundaries.
        if spec.module not in (WideResidualMambaLayer, WideResidualTransformerLayer):
            if spec.module is MambaLayer:
                module, adapted = WideResidualMambaLayer, WideResidualMambaLayerSubmodules
            elif spec.module in (TransformerLayer, MLPLayer, MoETransformerLayer):
                module, adapted = (
                    WideResidualTransformerLayer,
                    WideResidualTransformerLayerSubmodules,
                )
            else:
                continue
            layer = spec.submodules
            modules = adapted(**{f.name: getattr(layer, f.name) for f in fields(layer)})
            spec = replace(spec, module=module, submodules=modules)
        if residual_spec is not None:
            spec = replace(spec, params={**spec.params, "residual_spec": residual_spec})
        adapters[field.name] = spec
    return replace(submodules, **adapters) if adapters else submodules


def wide_residual_stack_spec(stack_spec: ModuleSpec) -> ModuleSpec:
    """Bind wide decoder adapters and fusion while keeping MTP at ordinary width."""
    submodules = replace(
        stack_spec.submodules,
        residual=ModuleSpec(module=WideResidual, submodules=WideResidualSubmodules()),
        mtp_stack_submodules=stack_spec.submodules.mtp_stack_submodules or stack_spec.submodules,
    )
    return replace(
        stack_spec, build_hook=build_wide_residual_stack, submodules=_wide_layer_specs(submodules)
    )


def resolve_residual_layers(submodules, config, *, is_mtp_layer):
    """Select the residual spec and adapt legacy layers before constructing the stack."""
    spec = resolve_residual_spec(submodules.residual, config, is_mtp_layer=is_mtp_layer)
    stream = build_module(spec, config=config)
    if isinstance(stream, WideResidual):
        submodules = _wide_layer_specs(submodules, spec)
    elif type(stream) is not PlainResidual:
        # Transitional glue until specs select the mixer directly. MambaLayer would
        # add its own residual before HybridLayer could apply the selected one.
        mamba = submodules.mamba_layer
        if isinstance(mamba, ModuleSpec) and mamba.module is MambaLayer:
            submodules = replace(submodules, mamba_layer=replace(mamba, module=MambaLayerCore))
    return replace(submodules, residual=spec), stream


def compose_residual_layer(layer, config, residual_spec):
    """Reuse complete layers or wrap one compute branch until specs name cores directly."""
    residual_type = get_module(residual_spec)
    if residual_type is PlainResidual:
        return layer
    # Transitional glue while wide adapters own the residual. A second wrapper
    # would apply the update twice.
    if getattr(layer, "supports_wide_residual_connections", False):
        return layer
    # Transitional glue for TE capture, which still calls the flat mHC layer API.
    if residual_type is HyperConnectionResidual and config.cuda_graph_impl == "transformer_engine":
        from megatron.core.models.hybrid.layers.hybrid_hyper_connection_cuda_graphs import (
            HyperConnectionHybridLayer,
        )

        return HyperConnectionHybridLayer(config, layer, residual=residual_spec)
    return HybridLayer(config, layer, residual=residual_spec)
