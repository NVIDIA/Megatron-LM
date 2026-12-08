# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Mamba layer specialization for streamwise wide-residual connections."""

from contextlib import nullcontext
from dataclasses import dataclass

from torch import Tensor

from megatron.core.dist_checkpointing.mapping import ShardedStateDict
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.ssm.mamba_layer import MambaLayer, MambaLayerSubmodules
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.residual_connection import (
    ResidualBranchInput,
    ResidualConnectionState,
)
from megatron.core.transformer.residual_recompute import ResidualStreamRecomputeContext
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.wide_residual import (
    StreamwiseSigmoidWideResidualConnection,
    WideResidualFusionMixin,
    WriteReadNorm,
    apply_combined_residual_keys,
    load_residual_state,
)
from megatron.core.typed_torch import apply_module


@dataclass
class WideResidualMambaLayerSubmodules(WideResidualFusionMixin, MambaLayerSubmodules):
    """MambaLayerSubmodules plus the mixer's wide-residual connections (a fused spec selects a
    WriteReadNorm read and a DeferredWrite write)."""

    residual_read: ModuleSpec | type = StreamwiseSigmoidWideResidualConnection
    residual_write: ModuleSpec | type = StreamwiseSigmoidWideResidualConnection

    def get_input_layernorm_module(self) -> tuple[str, ...]:
        """Where a spec puts this layer's input RMSNorm, as attribute names from the layer: its
        norm slot, or the mixer's in_proj it is fused into."""
        return ("norm",) if self.norm is not IdentityOp else ("mixer", "in_proj")

    def residual_endpoint_fields(self):
        """Return the mixer's residual read and write field names."""
        return (("residual_read", "residual_write"),)


class WideResidualMambaLayer(MambaLayer):
    """Mamba layer carrying a wide stream around its ordinary-width mixer."""

    supports_wide_residual_connections: bool = True

    def seam_read_consumers(self):
        """Return the mixer projection consuming the fused read."""
        if self.submodules_config.norm is not IdentityOp:
            raise ValueError(
                f"cannot fuse layer {self.layer_number}: mixer input RMSNorm is still in norm"
            )
        return (self.mixer.in_proj,)

    def seam_write_producers(self):
        """Return the projection producing the mixer update, if any."""
        return (getattr(self.mixer, "out_proj", None),)

    def __init__(
        self,
        config: TransformerConfig,
        submodules: WideResidualMambaLayerSubmodules | MambaLayerSubmodules,
        layer_number: int = 1,
        pg_collection: ProcessGroupCollection = None,
        pp_layer_offset: int = 0,
        name: str | None = None,
        is_mtp_layer: bool = False,
        residual_fusion=None,
    ) -> None:
        if residual_fusion is not None:
            submodules = residual_fusion(layer_number)
        elif config.moe_shortcut_wide_residual_norm_fusion:
            raise ValueError("Use a wide-residual stack spec to build fused residuals")
        if is_mtp_layer:
            raise ValueError(
                "MTP auxiliary stacks must use ordinary-width MambaLayer, not "
                "WideResidualMambaLayer."
            )
        super().__init__(
            config=config,
            submodules=submodules,
            layer_number=layer_number,
            pg_collection=pg_collection,
            pp_layer_offset=pp_layer_offset,
            name=name,
            is_mtp_layer=is_mtp_layer,
        )

        if config.wide_residual is None:
            raise ValueError("WideResidualMambaLayer requires wide_residual config.")
        if getattr(self.norm, "returns_residual", False):
            raise ValueError(
                "A Mamba residual connection cannot be combined with a layer norm that "
                "returns its own residual."
            )

        # Direct layer construction also accepts ordinary MambaLayerSubmodules.
        connections = (
            submodules
            if isinstance(submodules, WideResidualMambaLayerSubmodules)
            else WideResidualMambaLayerSubmodules
        )
        self.residual_read = build_module(
            connections.residual_read, config, self.layer_number, "mamba", operation="read"
        )
        self.fused = isinstance(self.residual_read, WriteReadNorm)
        self.residual_write = build_module(
            connections.residual_write, config, self.layer_number, "mamba", operation="write"
        )
        self.register_load_state_dict_pre_hook(load_residual_state)
        self.residual_stream_hidden_size = (
            config.wide_residual.num_streams * self.config.hidden_size
        )
        if self.residual_read.residual_stream_hidden_size != self.residual_stream_hidden_size:
            raise ValueError(
                "The wide-residual Mamba connection must carry num_streams * hidden_size "
                f"features, expected {self.residual_stream_hidden_size}, got "
                f"{self.residual_read.residual_stream_hidden_size}."
            )
        if self.residual_read.branch_hidden_size != self.config.hidden_size:
            raise ValueError(
                "The wide-residual Mamba connection must produce "
                f"hidden_size={self.config.hidden_size}, got "
                f"{self.residual_read.branch_hidden_size}."
            )

    def sharded_state_dict(
        self, prefix: str = "", sharded_offsets: tuple = (), metadata: dict | None = None
    ) -> ShardedStateDict:
        """Build the sharded state dict, using combined residual keys when loading them."""
        sharded_state_dict = super().sharded_state_dict(prefix, sharded_offsets, metadata)
        apply_combined_residual_keys(sharded_state_dict, prefix, metadata)
        return sharded_state_dict

    def _get_residual_connection(self):
        """Return the connection surrounding the Mamba mixer."""

        return self.residual_read, self.residual_write

    def _prepare_mixer_state(
        self,
        hidden_states: Tensor,
        residual_stream_recompute_context: ResidualStreamRecomputeContext | None = None,
    ) -> tuple[ResidualBranchInput[ResidualConnectionState], ResidualStreamRecomputeContext | None]:
        """Read the wide stream and optionally replay its connected input normalization."""

        recompute_context = residual_stream_recompute_context
        hidden_states, connection_state = apply_module(self.residual_read)(
            hidden_states,
            fp32_residual_connection=self.config.fp32_residual_connection,
            branch_input_dtype=self.config.params_dtype,
            recompute_context=recompute_context,
        )
        # Validate the carried state before normalization can consume a hook-modified read.
        self.residual_read.residual_stream(connection_state)

        if self.fused:
            return ResidualBranchInput(hidden_states, connection_state), recompute_context

        hidden_states = hidden_states.to(dtype=self.config.params_dtype)
        if recompute_context is not None and not isinstance(self.norm, IdentityOp):
            hidden_states = recompute_context.checkpoint(apply_module(self.norm), hidden_states)
        else:
            hidden_states = apply_module(self.norm)(hidden_states)
        return ResidualBranchInput(hidden_states, connection_state), recompute_context

    def _apply_mixer_update(
        self,
        mixer_out_with_bias,
        state: ResidualConnectionState,
        recompute_context: ResidualStreamRecomputeContext | None = None,
    ) -> Tensor:
        """Write the mixer update, replaying only nonterminal residual writes."""

        if state is None:
            raise RuntimeError("Missing state for the Mamba residual connection.")
        # Block finalization discards checkpointed outputs. Keep the final write eager
        # so its output stays live for the next forward operation and backward replay hook.
        write_recompute_context = (
            recompute_context
            if recompute_context is not None and not recompute_context.is_block_end
            else None
        )
        # Preserve the eager grad handler. Checkpointing must see the caller's grad mode
        # so an outer no_grad() still disables replay registration.
        grad_scope = (
            self.bias_dropout_add_exec_handler()
            if write_recompute_context is None
            else nullcontext()
        )
        with grad_scope:
            return apply_module(self.residual_write)(
                mixer_out_with_bias,
                state=state,
                dropout_probability=self.hidden_dropout,
                training=self.training,
                recompute_context=write_recompute_context,
            )

    def _pack_two_stage_output(
        self, ssm_output: Tensor, state: ResidualConnectionState
    ) -> tuple[Tensor, Tensor, ResidualConnectionState]:
        """Keep WR's existing two-stage tuple for ShortcutMoE callers."""

        return ssm_output, state[0], state

    def forward_post_core_attn(
        self,
        ssm_output: Tensor,
        residual: Tensor,
        connection_state: ResidualConnectionState,
        *,
        residual_stream_recompute_context: ResidualStreamRecomputeContext | None = None,
    ) -> Tensor:
        """Project the mixer output and write it to the saved wide-residual stream."""

        mixer_out_with_bias = self.mixer.forward_post_core_attn(ssm_output)
        return self._apply_mixer_update(
            mixer_out_with_bias,
            connection_state,
            recompute_context=residual_stream_recompute_context,
        )
