# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Compose one hybrid layer core with a residual read and write."""

from __future__ import annotations

from dataclasses import replace
from enum import Enum, auto

from torch import Tensor

from megatron.core.dist_checkpointing.utils import apply_prefix_mapping
from megatron.core.inference.utils import InferenceMode
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.layer_interface import (
    AuxInputs,
    LayerAuxOutputs,
    LayerInterface,
    LayerOutput,
)
from megatron.core.transformer.module import (
    GraphableMegatronModule,
    MegatronModule,
    estimate_layer_flops,
)
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.transformer_layer import TransformerLayer


def _rename_layer_keys(state, prefix, mapping):
    for key in list(state):
        if key.startswith(prefix):
            local = key[len(prefix) :]
            for source, target in mapping.items():
                if local.startswith(source):
                    state[prefix + target + local[len(source) :]] = state.pop(key)
                    break


def _save_layer_keys(layer, state, prefix, metadata):
    _rename_layer_keys(state, prefix, layer._checkpoint_prefixes)


def _load_layer_keys(layer, state, prefix, *args):
    _rename_layer_keys(state, prefix, {v: k for k, v in layer._checkpoint_prefixes.items()})


class LayerExecution(Enum):
    """Calling conventions supported while hybrid specs migrate to layer cores."""

    LAYER_CORE = auto()
    TRANSFORMER_BRANCH = auto()
    COMPLETE_LAYER = auto()
    CUSTOM_LAYER = auto()


def resolve_layer_execution(layer, config) -> LayerExecution:
    """Choose the branch implementation independently of the caller's input format.

    TransformerLayer still prepares MoE inputs (including the separate router and
    shared-expert reads for moe_fuse_input_grad), checkpoints norms, and handles
    activation offload. Its single-branch path keeps those operations while leaving
    the residual update to HybridLayer. ShortcutMoE uses its own split calls.
    """
    from megatron.core.models.hybrid.layers.utils import get_custom_layer_type

    # Custom layers own their forward even when they subclass TransformerLayer.
    if get_custom_layer_type(config) is not None:
        return LayerExecution.CUSTOM_LAYER
    if not isinstance(layer, TransformerLayer):
        # Complete layers also implement forward_interface. Only layer cores
        # return an update that can go straight to the residual write.
        if getattr(layer, "is_layer_core", False):
            return LayerExecution.LAYER_CORE
        return LayerExecution.COMPLETE_LAYER

    # Transitional glue for graph capture. Wide graphs call the full transformer
    # with flat inputs. The mHC graph adapter owns capture around the inner branch.
    if layer.supports_wide_residual_connections and config.cuda_graph_impl != "none":
        return LayerExecution.COMPLETE_LAYER
    if InferenceMode.is_active() and config.inference_fuse_tp_communication:
        return LayerExecution.COMPLETE_LAYER

    # Only a single active branch can defer one residual write to HybridLayer.
    attention = not isinstance(layer.self_attention, IdentityOp)
    mlp = not isinstance(layer.mlp, IdentityOp)
    if attention != mlp and isinstance(layer.cross_attention, IdentityOp):
        return LayerExecution.TRANSFORMER_BRANCH
    return LayerExecution.COMPLETE_LAYER


class HybridLayer(GraphableMegatronModule, LayerInterface):
    """Run one branch at model width while its residual stream stays with the layer.

    The read and write share call-local state. Keeping it off the module allows
    checkpoint replay and overlapping microbatches to use the same layer.
    """

    def __init__(
        self,
        config: TransformerConfig,
        layer_core: MegatronModule | None = None,
        *,
        residual: ModuleSpec | type | None = None,
        vp_stage=None,
    ):
        super().__init__(config, vp_stage=vp_stage)
        # Transitional glue for Mamba and wide transformer specs that register the layer
        # core's parameters directly on the layer.
        if layer_core is None:
            return

        # Register compute parameters before residual parameters for optimizer compatibility.
        self.inner_layer = layer_core
        self.layer_number = layer_core.layer_number
        if hasattr(layer_core, "tp_group"):
            self.tp_group = layer_core.tp_group
        self._execution = resolve_layer_execution(layer_core, config)
        assert residual is not None
        self.residual = build_module(residual, config=config)
        self.residual.initialize_layer(
            layer_core, raw_branch=self._execution is LayerExecution.TRANSFORMER_BRANCH
        )
        self._preserve_checkpoint_keys(self.residual.checkpoint_prefixes)

    def _preserve_checkpoint_keys(self, prefixes):
        """Keep pre-composition checkpoint paths without registering any child twice."""
        # The residual now owns the parameters, but existing checkpoints store them
        # directly under the layer. Apply the same mapping to sharded checkpoints below.
        if prefixes:
            if hasattr(self.residual, "load_legacy_state"):
                self.register_load_state_dict_pre_hook(self.residual.load_legacy_state)
            self._checkpoint_prefixes = prefixes
            self.register_state_dict_post_hook(_save_layer_keys)
            self.register_load_state_dict_pre_hook(_load_layer_keys)

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        """Expose the same layer keys in ordinary and distributed checkpoints."""
        state = super().sharded_state_dict(prefix, sharded_offsets, metadata)
        if hasattr(self, "_checkpoint_prefixes"):
            apply_prefix_mapping(
                state,
                {
                    prefix + current: prefix + saved
                    for current, saved in self._checkpoint_prefixes.items()
                },
            )
            _save_layer_keys(self, state, prefix, metadata)
            if hasattr(self.residual, "map_sharded_keys"):
                self.residual.map_sharded_keys(state, prefix, metadata)
        return state

    def create_mcore_cudagraph_manager(self, config):
        """Local CUDA graphs belong to the layer core."""

    def estimate_flops(
        self,
        *,
        total_real_tokens_in_batch: float,
        seqlen_squared_sum_in_batch: float,
        include_backward: bool = False,
        forward_grad_enabled: bool | None = None,
    ) -> float:
        """Count only the layer core's compute."""
        return estimate_layer_flops(
            self.inner_layer,
            total_real_tokens_in_batch=total_real_tokens_in_batch,
            seqlen_squared_sum_in_batch=seqlen_squared_sum_in_batch,
            include_backward=include_backward,
            forward_grad_enabled=forward_grad_enabled,
        )

    def mamba_state_shapes_per_request(self):
        """Resolve recurrent state from a Mamba or GDN layer core."""
        core = getattr(self, "inner_layer", self)
        mixer = getattr(core, "self_attention", None)
        if core is not self and hasattr(core, "mamba_state_shapes_per_request"):
            return core.mamba_state_shapes_per_request()
        if hasattr(mixer, "mamba_state_shapes_per_request"):
            return mixer.mamba_state_shapes_per_request()
        return None

    def _call_inner_layer(
        self, hidden_states: Tensor, inputs: AuxInputs
    ) -> tuple[Tensor, Tensor | None]:
        # Transitional glue for custom and legacy layers that apply their own residual.
        # Remove this fallback once their layer cores return the update directly.
        if self._execution is LayerExecution.CUSTOM_LAYER:
            from megatron.core.models.hybrid.layers import utils as layer_utils

            return layer_utils.invoke_custom_layer(self.inner_layer, hidden_states, inputs), None

        from megatron.core.transformer.cuda_graphs import is_graph_capturing

        inner = self.inner_layer.forward if is_graph_capturing() else self.inner_layer
        extra_kwargs: dict[str, object] = {}
        if isinstance(self.inner_layer, TransformerLayer):
            extra_kwargs.update(
                rotary_pos_emb=inputs.rotary.pos_emb,
                sequence_len_offset=inputs.sequence_len_offset,
                padding_mask=inputs.padding_mask,
                input_ids=inputs.input_ids,
            )
        elif inputs.packed_sequence_cp_metadata is not None:
            extra_kwargs["packed_sequence_cp_metadata"] = inputs.packed_sequence_cp_metadata

        output = inner(
            hidden_states,
            attention_mask=inputs.attention_mask,
            inference_context=inputs.inference_context,
            packed_seq_params=inputs.packed_seq_params,
            **extra_kwargs,
        )
        if isinstance(output, tuple):
            context = output[1] if len(output) > 1 else None
            return output[0], context
        return output, None

    def _run_branch(self, hidden_states, inputs):
        """Return the branch update and deferred bias, preserving any legacy context."""
        if self._execution is LayerExecution.TRANSFORMER_BRANCH:
            return self.inner_layer._forward_branch(hidden_states, inputs), None
        if self._execution is LayerExecution.LAYER_CORE:
            return self.inner_layer.forward_interface(hidden_states, inputs), None

        output, context = self._call_inner_layer(hidden_states, inputs)
        if output.shape != hidden_states.shape:
            raise RuntimeError(
                f"{type(self.inner_layer).__name__} must preserve the aggregate shape. "
                f"Got {tuple(output.shape)} for input {tuple(hidden_states.shape)}."
            )
        # A complete layer already applied its residual. Mix only the delta.
        return (output - hidden_states, LayerAuxOutputs()), context

    def _branch_inputs(self, inputs: AuxInputs) -> AuxInputs:
        # Transitional glue until MoE filters token IDs for non-hash routers.
        # Custom layers may need IDs in both eager execution and TE replay.
        if inputs.input_ids is not None and self._execution is not LayerExecution.CUSTOM_LAYER:
            router = getattr(getattr(self.inner_layer, "mlp", None), "router", None)
            if not getattr(router, "is_hash_layer", False):
                return replace(inputs, input_ids=None)
        return inputs

    def forward(self, hidden_states: Tensor, aux_inputs: AuxInputs) -> LayerOutput:
        """Apply the branch bias in the residual write and return the updated stream."""
        output, _ = self._forward_with_residual(hidden_states, self._branch_inputs(aux_inputs))
        return output, LayerAuxOutputs()

    def _forward_with_residual(
        self, hidden_states: Tensor, aux_inputs: AuxInputs
    ) -> tuple[Tensor, Tensor | None]:
        """Read the stream, run one branch and write its update exactly once."""
        # Transitional glue for adapters that still return TransformerLayer's context.
        # HybridLayer.forward only needs the updated stream.
        replay = aux_inputs.recompute.residual_stream_context
        x, state = self.residual.read(hidden_states, replay)
        (output, aux), context = self._run_branch(x, aux_inputs)
        if isinstance(output, list):
            raise RuntimeError("Resume the partial MoE graph before writing the residual.")
        output = self.residual.write((output, aux.bias), state, replay)
        if replay is not None and self.residual.finalize_in_layer:
            replay.finalize(output)
        return output, context
