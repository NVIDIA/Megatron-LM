# Copyright (c) 2025-2026, NVIDIA CORPORATION. All rights reserved.
"""Transformer adapter for wide-residual read/write connections."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from megatron.core.dist_checkpointing.mapping import ShardedStateDict
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer, TransformerLayerSubmodules
from megatron.core.transformer.wide_residual import (
    StreamwiseSigmoidWideResidualConnection,
    WideResidualFusionMixin,
    apply_combined_residual_keys,
    load_residual_state,
)


@dataclass
class WideResidualTransformerLayerSubmodules(WideResidualFusionMixin, TransformerLayerSubmodules):
    """TransformerLayerSubmodules plus the branches' wide-residual connections (a fused spec
    selects WriteReadNorm reads and DeferredWrite writes)."""

    residual_read_self_attn: ModuleSpec | type = StreamwiseSigmoidWideResidualConnection
    residual_write_self_attn: ModuleSpec | type = StreamwiseSigmoidWideResidualConnection
    residual_read_mlp: ModuleSpec | type = StreamwiseSigmoidWideResidualConnection
    residual_write_mlp: ModuleSpec | type = StreamwiseSigmoidWideResidualConnection

    def is_attention_layer(self) -> bool:
        """Whether a single-branch layer's branch is attention (else its MLP)."""
        attention = self.self_attention is not IdentityOp
        if attention == (self.mlp is not IdentityOp):
            raise ValueError("a fused layer has exactly one of self_attention and mlp")
        return attention

    def get_input_layernorm_module(self) -> tuple[str, ...]:
        """Where a spec puts this single-branch layer's input RMSNorm, as attribute names from
        the layer: fused into attention's linear_qkv (or a GDN mixer's in_proj); fused into the
        MLP's linear_fc1, or held in pre_mlp_layernorm (MoE). Raises elsewhere."""
        if not self.is_attention_layer():
            if self.pre_mlp_layernorm is not IdentityOp:
                return ("pre_mlp_layernorm",)
            return ("mlp", "linear_fc1")
        attention = getattr(self.self_attention, "submodules", None)
        for projection in ("linear_qkv", "in_proj"):
            if self.input_layernorm is IdentityOp and hasattr(attention, projection):
                return ("self_attention", projection)
        raise ValueError(
            "its input RMSNorm must be fused into self_attention's linear_qkv or in_proj"
        )

    def residual_endpoint_fields(self):
        """Return the active branch's residual read and write field names."""
        if self.is_attention_layer():
            return (("residual_read_self_attn", "residual_write_self_attn"),)
        return (("residual_read_mlp", "residual_write_mlp"),)


class WideResidualTransformerLayer(TransformerLayer):
    """Transformer layer carrying a wide stream around ordinary-width branches."""

    supports_wide_residual_connections: bool = True

    def seam_read_consumers(self):
        """Return the modules consuming the fused branch input."""
        from megatron.core.transformer.experimental_attention_variant.dsa_gqa import (
            DSGroupedSelfAttention,
        )
        from megatron.core.transformer.moe.moe_layer import MoELayer

        if isinstance(self.mlp, MoELayer):
            return (self.mlp,)
        if isinstance(self.self_attention, DSGroupedSelfAttention):
            # QKV and the DSA indexer share the same BF16 input.
            return (self.self_attention,)
        location = self.submodules_config.get_input_layernorm_module()
        if len(location) != 2:
            raise ValueError(
                f"cannot fuse layer {self.layer_number}: expected an input projection, got {location[0]}"
            )
        return (self.get_submodule(".".join(location)),)

    def seam_write_producers(self):
        """Return the projection producing the branch update, if any."""
        if self.submodules_config.is_attention_layer():
            projection = getattr(self.self_attention, "linear_proj", None)
            if projection is None:
                projection = getattr(self.self_attention, "out_proj", None)
            return (projection,)
        return (getattr(self.mlp, "linear_fc2", None),)

    def __init__(
        self,
        config: TransformerConfig,
        submodules: WideResidualTransformerLayerSubmodules | TransformerLayerSubmodules,
        layer_number: int = 1,
        hidden_dropout: Optional[float] = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
        vp_stage: Optional[int] = None,
        is_mtp_layer: bool = False,
        add_layer_offset: bool = True,
        pp_layer_offset: Optional[int] = None,
        hash_moe_layer_threshold: Optional[int] = None,
        name: str | None = None,
        residual_fusion=None,
    ) -> None:
        if residual_fusion is not None:
            submodules = residual_fusion(layer_number)
        elif config.moe_shortcut_wide_residual_norm_fusion:
            raise ValueError("Use a wide-residual stack spec to build fused residuals")
        if is_mtp_layer:
            raise ValueError(
                "MTP auxiliary stacks must use ordinary-width TransformerLayer, not "
                "WideResidualTransformerLayer."
            )
        super().__init__(
            config=config,
            submodules=submodules,
            layer_number=layer_number,
            hidden_dropout=hidden_dropout,
            pg_collection=pg_collection,
            vp_stage=vp_stage,
            is_mtp_layer=is_mtp_layer,
            add_layer_offset=add_layer_offset,
            pp_layer_offset=pp_layer_offset,
            hash_moe_layer_threshold=hash_moe_layer_threshold,
            name=name,
        )

        if config.wide_residual is None:
            raise ValueError("WideResidualTransformerLayer requires wide_residual config.")
        has_attention, has_mlp = self._validate_residual_branch_layout()

        # Direct layer construction also accepts ordinary TransformerLayerSubmodules.
        connections = (
            submodules
            if isinstance(submodules, WideResidualTransformerLayerSubmodules)
            else WideResidualTransformerLayerSubmodules
        )
        self.residual_read_self_attn = None
        self.residual_write_self_attn = None
        if has_attention:
            self.residual_read_self_attn = build_module(
                connections.residual_read_self_attn,
                config,
                self.layer_number,
                "self_attention",
                operation="read",
            )
            self.residual_write_self_attn = build_module(
                connections.residual_write_self_attn,
                config,
                self.layer_number,
                "self_attention",
                operation="write",
            )

        self.residual_read_mlp = None
        self.residual_write_mlp = None
        if has_mlp:
            self.residual_read_mlp = build_module(
                connections.residual_read_mlp, config, self.layer_number, "mlp", operation="read"
            )
            self.residual_write_mlp = build_module(
                connections.residual_write_mlp, config, self.layer_number, "mlp", operation="write"
            )

        self.register_load_state_dict_pre_hook(load_residual_state)
        residual_connections = [
            reader
            for reader in (self.residual_read_self_attn, self.residual_read_mlp)
            if reader is not None
        ]

        if self.residual_read_self_attn is not None and self._input_layernorm_returns_residual:
            raise ValueError(
                "A self-attention residual connection cannot be combined with a layer norm "
                "that returns its own residual."
            )
        if self.residual_read_mlp is not None and self._pre_mlp_layernorm_returns_residual:
            raise ValueError(
                "An MLP residual connection cannot be combined with a layer norm that returns "
                "its own residual."
            )
        if residual_connections and self.config.inference_fuse_tp_communication:
            raise NotImplementedError(
                "Wide-residual connections do not support fused tensor-parallel inference."
            )

        self.residual_stream_hidden_size = (
            config.wide_residual.num_streams * self.config.hidden_size
        )
        for connection in residual_connections:
            if connection.residual_stream_hidden_size != self.residual_stream_hidden_size:
                raise ValueError(
                    "All wide-residual connections must carry num_streams * hidden_size "
                    f"features, expected {self.residual_stream_hidden_size}, got "
                    f"{connection.residual_stream_hidden_size}."
                )
            if connection.branch_hidden_size != self.config.hidden_size:
                raise ValueError(
                    "Wide-residual connections around TransformerLayer branches must produce "
                    f"hidden_size={self.config.hidden_size}, got "
                    f"{connection.branch_hidden_size}."
                )

    def sharded_state_dict(
        self, prefix: str = "", sharded_offsets: tuple = (), metadata: Optional[dict] = None
    ) -> ShardedStateDict:
        """Build the sharded state dict, using combined residual keys when loading them."""
        sharded_state_dict = super().sharded_state_dict(prefix, sharded_offsets, metadata)
        apply_combined_residual_keys(sharded_state_dict, prefix, metadata)
        return sharded_state_dict
