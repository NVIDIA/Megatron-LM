# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Mamba layer specialization for streamwise wide-residual connections."""

from dataclasses import dataclass

from torch import Tensor

from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.ssm.mamba_layer import MambaLayer, MambaLayerSubmodules
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.residual_connection import ResidualConnectionState
from megatron.core.transformer.residual_recompute import ResidualStreamRecomputeContext
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.wide_residual import (
    WideResidual,
    WideResidualFusionSubmoduleMixin,
    WriteReadNorm,
    build_wide_residual,
)


@dataclass
class WideResidualMambaLayerSubmodules(WideResidualFusionSubmoduleMixin, MambaLayerSubmodules):
    """Mamba layer submodules with a wide-residual read and write around the mixer."""

    residual_read: ModuleSpec | type | None = None
    residual_write: ModuleSpec | type | None = None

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
        residual_spec: ModuleSpec | type = WideResidual,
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

        # Direct layer construction also accepts ordinary MambaLayerSubmodules.
        connections = (
            submodules
            if isinstance(submodules, WideResidualMambaLayerSubmodules)
            else WideResidualMambaLayerSubmodules
        )
        self.residual = build_wide_residual(
            residual_spec, self, "mamba", connections.residual_read, connections.residual_write
        )
        self.fused = isinstance(self.residual.reader, WriteReadNorm)
        self.residual_stream_hidden_size = self.residual.residual_stream_hidden_size
        self._preserve_checkpoint_keys(self.residual.checkpoint_prefixes)

    def _pack_two_stage_output(
        self, ssm_output: Tensor, state: ResidualConnectionState
    ) -> tuple[Tensor, Tensor, ResidualConnectionState]:
        """Pass the saved stream and the full read state to the shortcut's second stage."""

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

        mixer_out_with_bias = self._project_mixer_output(ssm_output)
        return self.residual.write(
            mixer_out_with_bias, connection_state, replay=residual_stream_recompute_context
        )
