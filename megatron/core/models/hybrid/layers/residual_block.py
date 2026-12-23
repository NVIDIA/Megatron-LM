# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Residual interface for HybridStack and its layers."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import fields, replace

from torch import Tensor

from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.residual_connection import (
    PlainResidualConnection,
    ResidualConnectionState,
)
from megatron.core.transformer.spec_utils import ModuleSpec, build_module, get_module
from megatron.core.typed_torch import apply_module


class ResidualBlock(MegatronModule):
    """Map a residual stream to a layer core input and apply its update.

    Each layer gets its own block. A separate instance owns the stack boundaries
    and recompute policy. State returned by read belongs to one forward call only.
    Per-layer blocks own their reader and writer. Stack blocks have no branch
    parameters.
    """

    overlap_unsupported_feature: str | None = "custom residuals"
    block_size: int | None = None
    finalize_in_layer = False
    keep_for_mtp = False
    branch_input_dtype = None
    execution_context = None

    checkpoint_prefixes: dict[str, str] | None = None
    hidden_dropout = 0.0
    bias_dropout_add_exec_handler = staticmethod(nullcontext)

    def initialize_layer(self, core, *, raw_branch: bool):
        """Initialize per-branch state once, without retaining the compute module."""

    def bind_stack(self, stack):
        """Install stack-only parameters after all local layers have been built."""
        # Transitional glue for callers that inspect the decoder and MTP stacks
        # for a wide readout before running them.
        stack.residual_stream_readout = None
        stack.uses_wide_residual_stream = False

    def initialize_stream(self, hidden_states: Tensor) -> Tensor:
        """Prepare the stream on the first pipeline stage."""
        return hidden_states

    def finalize_stream(self, stack, hidden_states: Tensor) -> Tensor:
        """Produce the model-width activation before the final norm."""
        return hidden_states

    def recompute_enabled(self) -> bool:
        """Whether the stack needs a fresh replay plan for this forward."""
        return False

    def read(self, hidden_states: Tensor, replay=None):
        """Return the layer core input and opaque state for the matching write."""
        return apply_module(self.reader)(
            hidden_states,
            fp32_residual_connection=self.config.fp32_residual_connection,
            branch_input_dtype=self.branch_input_dtype,
            execution_context=self.execution_context,
            recompute_context=replay,
        )

    def write(self, output, state: ResidualConnectionState, replay=None):
        """Keep the last write live for the backward replay hook."""
        if replay is not None and replay.is_block_end:
            replay = None
        with self.bias_dropout_add_exec_handler() if replay is None else nullcontext():
            return apply_module(self.writer)(
                output,
                state=state,
                dropout_probability=self.hidden_dropout,
                training=self.training,
                execution_context=self.execution_context,
                recompute_context=replay,
            )

    def validate_mtp(self, post_process: bool):
        """Validate a pipeline stage that will run prediction layers."""

    def default_mtp_submodules(self, decoder_submodules):
        """Reuse decoder layers unless the residual requires a different MTP stack."""
        return decoder_submodules


class PlainResidual(ResidualBlock):
    """Ordinary-width residuals preserve the existing transformer and Mamba specs."""

    overlap_unsupported_feature = None

    def initialize_layer(self, core, *, raw_branch=True):
        self.hidden_dropout = core.hidden_dropout
        self.bias_dropout_add_exec_handler = core.bias_dropout_add_exec_handler
        self.reader = PlainResidualConnection(self.config.hidden_size, operation="read")
        self.writer = PlainResidualConnection(
            self.config.hidden_size,
            operation="write",
            bda=core.mamba_bda,
            fused=self.config.bias_dropout_fusion,
        )


# Transitional glue for legacy hybrid layer specs.
#
# Some specs still build full layers that apply their own residual. Until specs
# pair each layer core with a residual block directly, adapt those layers here
# so each residual update runs exactly once. Keep imports local because the
# concrete residual implementations depend on ResidualBlock.


def _wide_layer_specs(submodules, residual_spec=None):
    """Select built-in adapters and bind the final residual spec at stack construction."""
    from megatron.core.ssm.mamba_layer import MambaLayer
    from megatron.core.ssm.mlp_layer import MLPLayer
    from megatron.core.ssm.wide_residual_mamba_layer import (
        WideResidualMambaLayer,
        WideResidualMambaLayerSubmodules,
    )
    from megatron.core.transformer.transformer_layer import MoETransformerLayer, TransformerLayer
    from megatron.core.transformer.wide_residual_transformer_layer import (
        WideResidualTransformerLayer,
        WideResidualTransformerLayerSubmodules,
    )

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
    from megatron.core.transformer.wide_residual import (
        WideResidual,
        WideResidualSubmodules,
        build_wide_residual_stack,
    )

    submodules = replace(
        stack_spec.submodules,
        residual=ModuleSpec(module=WideResidual, submodules=WideResidualSubmodules()),
        mtp_stack_submodules=stack_spec.submodules.mtp_stack_submodules or stack_spec.submodules,
    )
    return replace(
        stack_spec, build_hook=build_wide_residual_stack, submodules=_wide_layer_specs(submodules)
    )


def resolve_residual_spec(
    spec: ModuleSpec | type | None, config, *, is_mtp_layer: bool = False
) -> ModuleSpec | type:
    """Keep the stack spec consistent with the config used by MTP and recompute."""
    from megatron.core.transformer.hyper_connection import HyperConnectionResidual
    from megatron.core.transformer.wide_residual import WideResidual

    mhc = getattr(config, "enable_mhc_connections", False)
    wide = config.wide_residual is not None and not is_mtp_layer
    if spec is None:
        if mhc:
            return HyperConnectionResidual
        return WideResidual if wide else PlainResidual

    impl = get_module(spec)
    if issubclass(impl, HyperConnectionResidual) != mhc:
        raise ValueError(
            f"Residual spec {impl.__name__} conflicts with enable_mhc_connections={mhc}."
        )
    if issubclass(impl, WideResidual) != wide:
        if is_mtp_layer:
            raise ValueError("MTP stacks require ordinary-width layers with a wide decoder.")
        raise ValueError(
            f"Residual spec {impl.__name__} conflicts with wide_residual={config.wide_residual}."
        )
    return spec


def resolve_residual_layers(submodules, config, *, is_mtp_layer):
    """Select the residual spec and adapt legacy layers before constructing the stack."""
    from megatron.core.ssm.mamba_layer import MambaLayer, MambaLayerCore
    from megatron.core.transformer.wide_residual import WideResidual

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
    from megatron.core.models.hybrid.layers.hybrid_layer import HybridLayer
    from megatron.core.transformer.hyper_connection import HyperConnectionResidual

    residual_type = get_module(residual_spec)
    if residual_type is PlainResidual:
        return layer
    # Transitional glue while wide adapters own the residual. A second wrapper
    # would apply the update twice.
    if getattr(layer, "supports_wide_residual_connections", False):
        return layer
    # Transitional glue for TE capture, which still calls the flat mHC layer API.
    if residual_type is HyperConnectionResidual and config.cuda_graph_impl == "transformer_engine":
        from megatron.core.models.hybrid.layers.hybrid_hyper_connection import (
            HyperConnectionHybridLayer,
        )

        return HyperConnectionHybridLayer(config, layer, residual=residual_spec)
    return HybridLayer(config, layer, residual=residual_spec)


def validate_residual_overlap(decoder):
    """Overlap bypasses the stream boundaries and the layer's residual write."""
    residual = getattr(decoder, "residual_stream", None)
    if residual is None:
        residual = get_module(resolve_residual_spec(None, decoder.config))
    feature = residual.overlap_unsupported_feature
    # First-class layer configs can select wide residuals independently of the stack.
    if not feature and any(c.wide_residual is not None for c in decoder.layer_config_list):
        feature = "wide_residual"
    if feature:
        raise ValueError(
            f"overlap_moe_expert_parallel_comm with HybridModel does not support {feature}."
        )
