# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Residual operations selected by a stack spec, with independent state for each layer."""

from __future__ import annotations

from contextlib import nullcontext

from torch import Tensor

from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.residual_connection import (
    PlainResidualConnection,
    ResidualConnectionState,
)
from megatron.core.transformer.spec_utils import ModuleSpec, get_module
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

    def recompute_enabled(self, training: bool) -> bool:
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
