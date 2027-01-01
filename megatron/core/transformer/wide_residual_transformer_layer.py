# Copyright (c) 2025-2026, NVIDIA CORPORATION. All rights reserved.
"""Transformer adapter for wide-residual read/write connections."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from torch import Tensor

from megatron.core.models.hybrid.layers.hybrid_layer import (
    HybridLayer,
    LayerExecution,
    resolve_layer_execution,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.layer_interface import (
    AuxInputs,
    LayerAuxOutputs,
    LayerOutput,
    RecomputeInputs,
    RotaryInputs,
)
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer, TransformerLayerSubmodules
from megatron.core.transformer.wide_residual import (
    WideResidual,
    WideResidualFusionSubmoduleMixin,
    build_wide_residual,
)
from megatron.core.utils import deprecate_inference_params


def _branch_inputs_from_flat(
    attention_mask=None,
    context=None,
    context_mask=None,
    rotary_pos_emb=None,
    rotary_pos_cos=None,
    rotary_pos_sin=None,
    rotary_pos_cos_sin=None,
    attention_bias=None,
    inference_context=None,
    packed_seq_params=None,
    sequence_len_offset=None,
    padding_mask=None,
    input_ids=None,
    residual_stream_recompute_context=None,
    *,
    inference_params=None,
) -> AuxInputs:
    """Adapt direct TransformerLayer calls to the same inputs used by HybridStack."""
    # Transitional glue for flat callers. Keep the positional order of _forward_attention.
    return AuxInputs(
        attention_mask=attention_mask,
        context=context,
        context_mask=context_mask,
        rotary=RotaryInputs(
            pos_emb=rotary_pos_emb,
            cos=rotary_pos_cos,
            sin=rotary_pos_sin,
            cos_sin=rotary_pos_cos_sin,
        ),
        attention_bias=attention_bias,
        inference_context=deprecate_inference_params(inference_context, inference_params),
        packed_seq_params=packed_seq_params,
        sequence_len_offset=sequence_len_offset,
        padding_mask=padding_mask,
        input_ids=input_ids,
        recompute=RecomputeInputs(residual_stream_context=residual_stream_recompute_context),
    )


@dataclass
class WideResidualTransformerLayerSubmodules(
    WideResidualFusionSubmoduleMixin, TransformerLayerSubmodules
):
    """Transformer layer submodules with wide-residual reads and writes for each branch."""

    residual_read_self_attn: ModuleSpec | type | None = None
    residual_write_self_attn: ModuleSpec | type | None = None
    residual_read_mlp: ModuleSpec | type | None = None
    residual_write_mlp: ModuleSpec | type | None = None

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


class WideResidualTransformerLayer(TransformerLayer, HybridLayer):
    """Transformer layer carrying a wide stream around ordinary-width branches."""

    supports_wide_residual_connections: bool = True

    # Transitional glue for split TransformerLayer calls and shortcut fusion. Both
    # still look up the active branch by its original endpoint names.
    @property
    def residual_read_self_attn(self):
        """Return the attention reader when this branch is active."""
        return self.residual.reader if self.residual.branch == "self_attention" else None

    @property
    def residual_write_self_attn(self):
        """Return the attention writer when this branch is active."""
        return self.residual.writer if self.residual.branch == "self_attention" else None

    @property
    def residual_read_mlp(self):
        """Return the MLP reader when this branch is active."""
        return self.mlp_residual.reader if self.mlp_residual is not None else None

    @property
    def residual_write_mlp(self):
        """Return the MLP writer when this branch is active."""
        return self.mlp_residual.writer if self.mlp_residual is not None else None

    @property
    def mlp_residual(self):
        """Two-branch layers keep separate residuals for attention and the MLP."""
        return self.residual if self.residual.branch == "mlp" else self.second_residual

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
                f"cannot fuse layer {self.layer_number}: "
                f"expected an input projection, got {location[0]}"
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
        residual_spec: ModuleSpec | type = WideResidual,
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
        self._execution = resolve_layer_execution(self, config)

        # Direct layer construction also accepts ordinary TransformerLayerSubmodules.
        connections = (
            submodules
            if isinstance(submodules, WideResidualTransformerLayerSubmodules)
            else WideResidualTransformerLayerSubmodules
        )

        # An empty legacy layer passes the stream through without any endpoints.
        if not (has_attention or has_mlp):
            self.residual = build_module(residual_spec, config=config)
        elif has_attention:
            self.residual = build_wide_residual(
                residual_spec,
                self,
                "self_attention",
                connections.residual_read_self_attn,
                connections.residual_write_self_attn,
            )
        self.second_residual = None
        if has_mlp:
            mlp = build_wide_residual(
                residual_spec,
                self,
                "mlp",
                connections.residual_read_mlp,
                connections.residual_write_mlp,
            )
            if has_attention:
                self.second_residual = mlp
            else:
                self.residual = mlp
        prefixes = dict(self.residual.checkpoint_prefixes or {})
        if self.second_residual is not None:
            prefixes.update(
                {
                    "second_" + name: saved
                    for name, saved in self.second_residual.checkpoint_prefixes.items()
                }
            )
        self._preserve_checkpoint_keys(prefixes)
        self.residual_stream_hidden_size = self.residual.residual_stream_hidden_size

    def _run_branch(self, hidden_states, inputs):
        return self._forward_branch(hidden_states, inputs), inputs.context

    def forward_interface(self, hidden_states: Tensor, aux_inputs: AuxInputs) -> LayerOutput:
        """Run a single wide branch with the shared residual read and write."""
        if self._execution is not LayerExecution.TRANSFORMER_BRANCH:
            return super().forward_interface(hidden_states, aux_inputs)

        output, _ = self(hidden_states, aux_inputs=aux_inputs)
        return output, LayerAuxOutputs()

    # Legacy TransformerLayer callers pass positional activations and expect context.
    def forward(  # type: ignore[override]
        self, hidden_states: Tensor, /, *args, aux_inputs: AuxInputs | None = None, **kwargs
    ):
        """Run the configured residual path for both flat and bundled inputs."""
        if self._execution is not LayerExecution.TRANSFORMER_BRANCH:
            if aux_inputs is not None:
                return self._call_with_aux_inputs(super().forward, hidden_states, aux_inputs)
            return super().forward(hidden_states, *args, **kwargs)
        if aux_inputs is None:
            aux_inputs = _branch_inputs_from_flat(*args, **kwargs)
        return self._forward_with_residual(hidden_states, aux_inputs)
