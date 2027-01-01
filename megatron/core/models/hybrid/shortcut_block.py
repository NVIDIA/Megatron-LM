# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Implement shortcut-connected MoE blocks based on the ScMoE architecture introduced in
`Shortcut-connected Expert Parallelism for Accelerating Mixture of Experts
<https://arxiv.org/abs/2404.05019>`_.

ScMoE routes the preceding layer's representation through sparse experts while the paired layer
computes attention and the shared expert, breaking the usual sequential dependency so
expert-parallel All-to-All communication can overlap with computation.
Our variant adds two LayerNorms to the paper's design: `shortcut_pre_mlp_layernorm` normalizes
the shortcut representation before routing and expert dispatch, while `shortcut_post_norm`
normalizes the merged routed- and shared-expert result before the MoE residual/BDA step.
Also supports selective activation recomputation and activation offloading on
shortcut_pre_mlp_layernorm and shortcut_post_norm, respectively, to reduce the additional
device-memory pressure from enabling Shortcut-MoE.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import replace
from typing import Iterator, Sequence

import torch

from megatron.core.dist_checkpointing.utils import apply_prefix_mapping
from megatron.core.extensions.transformer_engine import TENorm
from megatron.core.inference.utils import InferenceMode
from megatron.core.models.hybrid.hybrid_layer_allocation import Symbols as LayerSymbols
from megatron.core.ssm.gdn_layer_config import GDNLayerConfig
from megatron.core.ssm.mamba_layer import MambaLayer
from megatron.core.ssm.mamba_layer_config import MambaLayerConfig
from megatron.core.tensor_parallel.random import CheckpointWithoutOutput
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.layer_interface import (
    AuxInputs,
    LayerAuxOutputs,
    LayerInterface,
    LayerOutput,
)
from megatron.core.transformer.module import MegatronModule, TwoStageAttentionLayer
from megatron.core.transformer.moe.experts import InferenceGroupedMLP
from megatron.core.transformer.moe.moe_layer_config import MoELayerConfig
from megatron.core.transformer.moe.shared_experts import set_tensor_grad_fn_sequence_sr
from megatron.core.transformer.moe.token_dispatcher_inference import NVLSAllGatherVDispatcher
from megatron.core.transformer.residual_recompute import ResidualStreamRecomputeContext
from megatron.core.transformer.spec_utils import build_module
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer
from megatron.core.transformer.wide_residual import (
    DeferredWrite,
    WriteReadNorm,
    build_shortcut_residual_read,
    load_residual_state,
)
from megatron.core.typed_torch import apply_module
from megatron.core.utils import get_pg_size

# Built-in config types that may precede a shortcut MoE.
SUPPORTED_SHORTCUT_PREDECESSOR_CONFIGS = frozenset(
    {MambaLayerConfig, GDNLayerConfig} | LayerSymbols.ATTENTION_LAYER_CONFIGS
)


def _get_offloading_interface():
    """Get the fine-grained activation offloading interface lazily."""
    from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
        FineGrainedActivationOffloadingInterface,
    )

    return FineGrainedActivationOffloadingInterface


def shortcut_layer_groups(
    layer_config_list: Sequence[TransformerConfig],
) -> Iterator[tuple[int, bool]]:
    """Yield each logical layer's physical start and whether it includes a following MoE."""
    physical_index = 0
    while physical_index < len(layer_config_list):
        next_is_moe = (
            physical_index + 1 < len(layer_config_list)
            and type(layer_config_list[physical_index + 1]) is MoELayerConfig
        )
        yield physical_index, next_is_moe
        physical_index += 2 if next_is_moe else 1


def group_layers_into_shortcut_blocks(
    layers: torch.nn.ModuleList,
    layer_config_list: Sequence[TransformerConfig],
    config: TransformerConfig,
    pp_layer_offset: int = 0,
) -> torch.nn.ModuleList:
    """Group physical layers into their registered shortcut-block hierarchy.

    Grouping updates the layer names through the returned `ModuleList` hierarchy. Layers not
    followed by an MoE remain direct children of the returned `ModuleList`.

    Args:
        layers: Physical layers in execution order.
        layer_config_list: Physical layer configs in execution order.
        config: Transformer configuration controlling shortcut scheduling.
        pp_layer_offset: Global offset of this pipeline stage's first physical layer.

    Returns:
        The registered logical layers.

    Raises:
        ValueError: If an MoE has an unsupported predecessor or its shortcut pair crosses a
            pipeline-stage boundary.
    """

    if pp_layer_offset > 0 and layer_config_list and type(layer_config_list[0]) is MoELayerConfig:
        raise ValueError(
            "Shortcut MoE pairs cannot cross pipeline-stage boundaries; this pipeline stage "
            f"begins with an MoE layer (global layer {pp_layer_offset + 1}). Move the stage "
            "boundary so each MoE layer stays on the same stage as the layer before it."
        )

    grouped_layers = torch.nn.ModuleList()
    for physical_index, paired in shortcut_layer_groups(layer_config_list):
        if not paired:
            grouped_layers.append(layers[physical_index])
            continue

        compute_layer = layers[physical_index]
        paired_type = type(layer_config_list[physical_index])
        if paired_type not in SUPPORTED_SHORTCUT_PREDECESSOR_CONFIGS:
            raise ValueError(
                "Shortcut MoE must be preceded by a Mamba, GDN, or supported attention layer"
            )

        supports_two_stage = (
            isinstance(compute_layer, TwoStageAttentionLayer)
            and compute_layer.supports_two_stage_attention()
        )
        if not supports_two_stage:
            raise ValueError(
                f"Shortcut layer {paired_type.__name__} does not support two-stage attention"
            )
        moe_layer = layers[physical_index + 1]
        grouped_layers.append(
            ShortcutMoEBlock(
                compute_layer,
                moe_layer,
                overlap_a2a=config.moe_shortcut_parallel,
                attn_local_idx=physical_index,
                moe_local_idx=physical_index + 1,
            )
        )

    return grouped_layers


class ShortcutMoEBlock(MegatronModule, LayerInterface):
    """Own and execute one attention-layer/shortcut-MoE pair."""

    _parallel_stream: torch.cuda.Stream | None = None

    @classmethod
    def _get_a2a_overlap_stream(cls) -> torch.cuda.Stream:
        """Return the process-wide high-priority shortcut stream."""
        if cls._parallel_stream is None:
            cls._parallel_stream = torch.cuda.Stream(priority=-1)
        return cls._parallel_stream

    # Inference reuses this stream only for routed expert compute; its collectives stay on
    # the calling stream.
    _get_moe_overlap_stream = _get_a2a_overlap_stream

    def __init__(
        self,
        compute_layer,
        moe_layer,
        overlap_a2a: bool,
        attn_local_idx: int | None = None,
        moe_local_idx: int | None = None,
    ):
        super().__init__(compute_layer.config)

        self.overlap_mode = overlap_a2a
        self.layer_number = compute_layer.layer_number
        self.attn_layer_idx = compute_layer.layer_number - 1
        self.attn_local_idx = attn_local_idx
        self.moe_layer_idx = moe_layer.layer_number - 1
        self.moe_local_idx = moe_local_idx

        self.is_first_layer = getattr(compute_layer, "is_first_layer", False)
        self.is_last_layer = getattr(moe_layer, "is_last_layer", False)
        self.tp_group = moe_layer.mlp.tp_group
        self.compute_layer = compute_layer
        self.moe_layer = moe_layer
        self.recompute_shortcut_pre_mlp_layernorm = (
            self.config.recompute_granularity == "selective"
            and "shortcut_pre_mlp_layernorm" in (self.config.recompute_modules or [])
        )
        self.offload_shortcut_post_norm = (
            self.config.fine_grained_activation_offloading
            and "shortcut_post_norm" in (self.config.offload_modules or [])
        )
        self.off_interface = _get_offloading_interface()
        self.shortcut_pre_mlp_layernorm_checkpoint = None

        compute_is_mtp = bool(getattr(compute_layer, "is_mtp_layer", False))
        moe_is_mtp = bool(getattr(moe_layer, "is_mtp_layer", False))
        if compute_is_mtp != moe_is_mtp:
            raise ValueError("A ShortcutMoE pair must agree on whether it belongs to MTP.")
        self.is_mtp_layer = moe_is_mtp
        if not self.is_mtp_layer and (
            (compute_layer.config.wide_residual is None) != (moe_layer.config.wide_residual is None)
        ):
            raise ValueError(
                "A ShortcutMoE pair must agree on whether it carries a wide residual stream."
            )

        self.fuses_residual_seams = False
        self.fused_shortcut_read = False
        self.shortcut_residual_read = None
        shortcut_norm_spec = TENorm
        if moe_layer.config.wide_residual is not None and not self.is_mtp_layer:
            outer_read = moe_layer._get_residual_connection_for_mlp(operation="read")
            if outer_read is None:
                raise ValueError(
                    "A wide-residual shortcut read requires an outer MoE residual connection."
                )
            self.fuses_residual_seams = isinstance(outer_read, WriteReadNorm)
            self.shortcut_residual_read = build_shortcut_residual_read(
                compute_layer, moe_layer, self.fuses_residual_seams, shortcut_norm_spec
            )
            self.fused_shortcut_read = isinstance(self.shortcut_residual_read, WriteReadNorm)
            if self.fused_shortcut_read:
                self.sharded_state_dict_keys_map = {
                    "shortcut_residual_read.norm.": "shortcut_pre_mlp_layernorm."
                }
                self.register_load_state_dict_pre_hook(load_residual_state)
            if (
                self.shortcut_residual_read.residual_stream_hidden_size
                != outer_read.residual_stream_hidden_size
            ):
                raise ValueError(
                    "The shortcut read and outer MoE residual connection must consume the "
                    "same residual-stream width."
                )
            predecessor_stream_width = getattr(compute_layer, "residual_stream_hidden_size", None)
            if predecessor_stream_width != self.shortcut_residual_read.residual_stream_hidden_size:
                raise ValueError(
                    "The shortcut predecessor and routed read must carry the same "
                    "residual-stream width."
                )

        self.shortcut_pre_mlp_layernorm = build_module(
            IdentityOp if self.fused_shortcut_read else shortcut_norm_spec,
            config=self.config,
            hidden_size=self.config.hidden_size,
            eps=self.config.layernorm_epsilon,
            has_residual=False,
        )
        self.shortcut_post_norm = (
            build_module(
                shortcut_norm_spec,
                config=self.config,
                hidden_size=self.config.hidden_size,
                eps=self.config.layernorm_epsilon,
                has_residual=False,
            )
            if self.config.moe_shortcut_post_norm
            else IdentityOp()
        )
        self.route_ready_event = torch.cuda.Event() if self.overlap_mode else None

    def setup_inference_overlap(self) -> None:
        """Create synchronization state and check stream ownership before graph capture.

        The shortcut stream must not issue any collective (see `_forward_inference_overlap`).
        It runs only the routed experts. At TP>1 require the inference grouped experts, which
        communicate only through the NVLS dispatcher on the main stream, rather than trusting
        a custom spec.
        """
        if self.route_ready_event is None:
            self.route_ready_event = torch.cuda.Event()
        if get_pg_size(self.tp_group) > 1 and not isinstance(
            getattr(self.moe_layer.mlp, "experts", None), InferenceGroupedMLP
        ):
            raise RuntimeError(
                "Shortcut MoE inference overlap at TP>1 requires InferenceGroupedMLP experts, "
                "which issue no TP-group collectives"
            )

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        state = super().sharded_state_dict(prefix, sharded_offsets, metadata)
        if self.fused_shortcut_read:
            apply_prefix_mapping(
                state, {prefix + k: prefix + v for k, v in self.sharded_state_dict_keys_map.items()}
            )
        return state

    def _read_shortcut_hidden(
        self,
        hidden_states: torch.Tensor,
        *,
        recompute_context: ResidualStreamRecomputeContext | None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Read the shortcut input, including the dispatcher operand when fused."""

        if self.shortcut_residual_read is None:
            return hidden_states
        if recompute_context is not None and not self.fused_shortcut_read:
            return recompute_context.checkpoint(
                apply_module(self.shortcut_residual_read), hidden_states
            )
        return apply_module(self.shortcut_residual_read)(hidden_states)

    def _moe_router_preprocess(
        self,
        shortcut_hidden: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        aux_inputs: AuxInputs,
    ):
        """Run shortcut normalization, routing, and dispatch preprocessing."""
        recompute_context = aux_inputs.recompute.residual_stream_context
        preprocess_input = None
        if self.fused_shortcut_read:
            shortcut_input, preprocess_input = shortcut_hidden
        elif recompute_context is not None:
            shortcut_input = recompute_context.checkpoint(
                apply_module(self.shortcut_pre_mlp_layernorm), shortcut_hidden
            )
        elif self.recompute_shortcut_pre_mlp_layernorm and not InferenceMode.is_active():
            self.shortcut_pre_mlp_layernorm_checkpoint = CheckpointWithoutOutput()
            shortcut_input = self.shortcut_pre_mlp_layernorm_checkpoint.checkpoint(
                apply_module(self.shortcut_pre_mlp_layernorm), shortcut_hidden
            )
        else:
            shortcut_input = apply_module(self.shortcut_pre_mlp_layernorm)(shortcut_hidden)
        if recompute_context is not None and self.config.fine_grained_activation_offloading:
            # Replay reconstructs this norm output; exclude it from saved-tensor offloading.
            self.off_interface.mark_not_offload(shortcut_input)
        packed_seq_params = aux_inputs.packed_seq_params
        padding_mask = aux_inputs.padding_mask
        # Transitional glue while TransformerLayer owns the packed layout conversion.
        # Its router needs the sample dimension restored before the shortcut dispatch.
        router_input, router_mask, _, mbs = self.moe_layer._maybe_unflatten_for_moe(
            shortcut_input, padding_mask, input_ids=None, packed_seq_params=packed_seq_params
        )
        probs, routing_map = self.moe_layer.mlp.route(
            router_input, router_mask, packed_seq_params=packed_seq_params
        )
        if mbs is not None and self.fuses_residual_seams:
            # Fused residual returns outputs in packed format when mbs > 1
            # Reorder the router's [seq, batch] outputs to match the packed expert input.
            # Keeping activations packed avoids transposing full-width gradients and replaying
            # MXFP8 columns separately for the latent projection's weight gradient.
            seq = router_input.size(0)
            probs = probs.reshape(seq, mbs, -1).transpose(0, 1).reshape_as(probs)
            routing_map = routing_map.reshape(seq, mbs, -1).transpose(0, 1).reshape_as(routing_map)
            if padding_mask is not None:
                padding_mask = padding_mask.reshape(1, -1)
        else:
            shortcut_input, padding_mask = router_input, router_mask

        if preprocess_input is not None:
            shortcut_input = preprocess_input
        return self.moe_layer.mlp.preprocess(
            shortcut_input, probs, routing_map, padding_mask, packed_seq_params=packed_seq_params
        )

    def _moe_shared_experts(self, hidden_states: torch.Tensor, aux_inputs: AuxInputs):
        """Run the paired MoE layer's pre-MLP norm and shared experts.

        Returns:
            `(shared_expert_output, moe_unflatten_mbs, residual, mlp_state)`.
        """
        # Until the shortcut owns the residual update, carry TransformerLayer's norm
        # and residual state across the shared and routed expert computations.
        recompute_context = aux_inputs.recompute.residual_stream_context
        if recompute_context is None:
            pre_mlp_output, residual, mlp_state = self.moe_layer._pre_mlp_layernorm_and_residual(
                hidden_states
            )
        else:
            pre_mlp_output, residual, mlp_state = self.moe_layer._pre_mlp_layernorm_and_residual(
                hidden_states, residual_stream_recompute_context=recompute_context
            )
        moe_unflatten_mbs = None
        if not self.fuses_residual_seams:
            # The shared expert preserves token order in either layout. Use the routed branch's
            # [seq, batch] order here so mlp.postprocess adds outputs for the same token.
            pre_mlp_output, _, _, moe_unflatten_mbs = self.moe_layer._maybe_unflatten_for_moe(
                pre_mlp_output,
                aux_inputs.padding_mask,
                input_ids=None,
                packed_seq_params=aux_inputs.packed_seq_params,
            )
        shared_expert_output = self.moe_layer.mlp.shared_experts_compute(pre_mlp_output)
        return shared_expert_output, moe_unflatten_mbs, residual, mlp_state

    def _postprocess(
        self,
        residual,
        combined_output,
        shared_expert_output,
        aux_inputs: AuxInputs,
        moe_unflatten_mbs=None,
        mlp_state=(),
    ):
        """Join routed/shared output, apply shortcut post-norm, and finish residual/BDA."""
        if self.fuses_residual_seams and isinstance(
            self.moe_layer.residual_write_mlp, DeferredWrite
        ):
            routed = self.moe_layer.mlp.postprocess(combined_output, None)
            return self.moe_layer.residual_write_mlp(
                (routed, None),
                state=mlp_state,
                shared=shared_expert_output,
                dropout_probability=0.0,
                training=self.training,
            )
        recompute_context = aux_inputs.recompute.residual_stream_context
        output = self.moe_layer.mlp.postprocess(combined_output, shared_expert_output)
        post_norm_input = output
        post_norm_manager = self.off_interface(
            self.offload_shortcut_post_norm
            and recompute_context is None
            and not InferenceMode.is_active(),
            post_norm_input,
            "shortcut_post_norm",
        )
        with post_norm_manager as post_norm_input:
            if recompute_context is not None and not isinstance(
                self.shortcut_post_norm, IdentityOp
            ):
                output = recompute_context.checkpoint(
                    apply_module(self.shortcut_post_norm), post_norm_input
                )
            else:
                output = apply_module(self.shortcut_post_norm)(post_norm_input)
        output = post_norm_manager.group_offload(output, forced_released_tensors=[post_norm_input])
        if recompute_context is not None and self.config.fine_grained_activation_offloading:
            # Residual replay manages this write input; exclude it from saved-tensor offloading.
            self.off_interface.mark_not_offload(output)
        # Finish the wrapper's residual update in its original layout. The temporary
        # (output, None) pair satisfies its BDA API after the experts have been combined.
        output = self.moe_layer._maybe_reflatten_from_moe(
            output, aux_inputs.packed_seq_params, moe_unflatten_mbs
        )
        if recompute_context is None:
            output = self.moe_layer._apply_mlp_bda_step((output, None), residual, mlp_state)
        else:
            output = self.moe_layer._apply_mlp_bda_step(
                (output, None),
                residual,
                mlp_state,
                residual_stream_recompute_context=recompute_context,
            )
        return output[0] if isinstance(output, tuple) else output

    def _launch_dispatch(
        self, hidden_states: torch.Tensor, probs: torch.Tensor, async_op: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Launch dispatch on the current stream or the shortcut side stream."""
        if not async_op:
            return self.moe_layer.mlp.dispatch(hidden_states, probs)

        assert self.route_ready_event is not None
        dispatch_stream = self._get_a2a_overlap_stream()
        dispatch_stream.wait_event(self.route_ready_event)
        hidden_states.record_stream(dispatch_stream)
        probs.record_stream(dispatch_stream)

        with torch.cuda.stream(dispatch_stream):
            return self.moe_layer.mlp.dispatch(hidden_states, probs)

    def _wait_dispatch(
        self, dispatched_input: torch.Tensor, dispatched_probs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Wait for dispatch and return its outputs on the main stream."""
        assert self.overlap_mode

        torch.cuda.current_stream().wait_stream(self._get_a2a_overlap_stream())
        # The dispatch outputs are allocated on the side stream and read on the main stream,
        # and the side stream starts the next dispatch after waiting only for that layer's
        # route_ready_event, not for the whole main stream. The join above therefore does not
        # order a later reuse of this memory after the main stream's reads; the mark does.
        # During a full-iteration CUDA graph capture the allocator holds marked blocks until
        # the capture ends unless it runs with graph_capture_record_stream_reuse:True
        # (PYTORCH_CUDA_ALLOC_CONF), which that mode needs anyway for the marks autograd adds
        # in the backward pass.
        dispatched_input.record_stream(torch.cuda.current_stream())
        dispatched_probs.record_stream(torch.cuda.current_stream())
        return dispatched_input, dispatched_probs

    def _dispatch_and_compute_routed_experts(
        self, route_input: torch.Tensor, route_probs: torch.Tensor, overlap: bool
    ) -> torch.Tensor:
        """Dispatch tokens and compute local experts within one ownership scope."""
        dispatched_input, dispatched_probs = self._launch_dispatch(
            route_input, route_probs, async_op=overlap
        )
        if overlap:
            dispatched_input, dispatched_probs = self._wait_dispatch(
                dispatched_input, dispatched_probs
            )
        output, _ = self.moe_layer.mlp.routed_experts_compute(dispatched_input, dispatched_probs)
        return output

    def _launch_combine(self, output: torch.Tensor, async_op: bool = False) -> torch.Tensor:
        """Launch combine on the current stream or the shortcut side stream."""
        if not async_op:
            return self.moe_layer.mlp.combine(output)

        combine_stream = self._get_a2a_overlap_stream()
        combine_stream.wait_stream(torch.cuda.current_stream())
        # No ``output.record_stream(combine_stream)``: the caller keeps ``output`` referenced
        # until _wait_combine has joined the side stream (see forward).
        with torch.cuda.stream(combine_stream):
            return self.moe_layer.mlp.combine(output)

    def _wait_combine(self, combined_output: torch.Tensor) -> torch.Tensor:
        """Wait for the asynchronous combine and return its output on the main stream."""
        torch.cuda.current_stream().wait_stream(self._get_a2a_overlap_stream())
        combined_output.record_stream(torch.cuda.current_stream())
        return combined_output

    def _forward_inference_overlap(
        self,
        hidden_states: torch.Tensor,
        aux_inputs: AuxInputs,
        *,
        quant_context_factory: Callable[[TransformerConfig, int], AbstractContextManager],
    ) -> torch.Tensor:
        """Run the routed experts on a side stream while the mixer runs on the main stream.

        Every collective stays on the main stream, in the same program order on every rank:
        the predecessor's and the shared expert's TP / sequence-parallel collectives, and the
        NVLS dispatcher's metadata exchange, AllGather-V and ReduceScatter-V. These kernels
        spin-wait on their peers, so if two streams could each have one in flight, two GPUs
        that schedule them in different orders would wait on each other forever. Only local
        compute forks to the shortcut stream: the routed experts' grouped GEMMs.

        Main stream: shortcut read, norm, router and latent projection, then dispatch. Fork the
        experts, then run the mixer and the shared expert. Join, combine, residual write.
        The experts read the AllGather-V buffers and may write the ReduceScatter-V buffer; no
        main-stream work between fork and join touches either, and the next dispatch or
        combine on them runs after the join.
        """
        inference_context = aux_inputs.inference_context
        if inference_context is None or not inference_context.is_dynamic_batching():
            raise RuntimeError("Shortcut MoE inference overlap requires dynamic batching")
        if not isinstance(self.compute_layer, (MambaLayer, TransformerLayer)):
            raise RuntimeError(
                "Shortcut MoE inference overlap requires a Mamba or Transformer layer"
            )
        if not isinstance(self.moe_layer.mlp.token_dispatcher, NVLSAllGatherVDispatcher):
            raise RuntimeError("Shortcut MoE inference overlap requires the active NVLS dispatcher")

        main_stream = torch.cuda.current_stream()
        shortcut_stream = self._get_moe_overlap_stream()
        with quant_context_factory(self.moe_layer.config, self.moe_layer_idx):
            shortcut_hidden = self._read_shortcut_hidden(hidden_states, recompute_context=None)
            route_input, route_probs = self._moe_router_preprocess(shortcut_hidden, aux_inputs)
            # Dispatch runs on the calling (main) stream, like every other collective.
            dispatched_input, dispatched_probs = self.moe_layer.mlp.dispatch(
                route_input, route_probs
            )

        # Fork after the dispatch: only the experts' local compute runs on the shortcut stream.
        self.route_ready_event.record(main_stream)
        shortcut_stream.wait_event(self.route_ready_event)
        dispatched_input.record_stream(shortcut_stream)
        dispatched_probs.record_stream(shortcut_stream)
        with torch.cuda.stream(shortcut_stream):
            with quant_context_factory(self.moe_layer.config, self.moe_layer_idx):
                routed_output, _ = self.moe_layer.mlp.routed_experts_compute(
                    dispatched_input, dispatched_probs
                )

        with quant_context_factory(self.compute_layer.config, self.attn_layer_idx):
            compute_output, aux_outputs = self.compute_layer.forward_interface(
                hidden_states, aux_inputs
            )
            assert aux_outputs.bias is None, "ShortcutMoE requires a complete residual layer"

        with quant_context_factory(self.moe_layer.config, self.moe_layer_idx):
            shared_expert_output, moe_unflatten_mbs, residual, mlp_state = self._moe_shared_experts(
                compute_output, aux_inputs
            )
            # Join the routed experts' compute back onto the main stream, then combine there.
            main_stream.wait_stream(shortcut_stream)
            routed_output.record_stream(main_stream)
            combined_output = self.moe_layer.mlp.combine(routed_output)
            return self._postprocess(
                residual=residual,
                combined_output=combined_output,
                shared_expert_output=shared_expert_output,
                mlp_state=mlp_state,
                aux_inputs=aux_inputs,
                moe_unflatten_mbs=moe_unflatten_mbs,
            )

    def forward_interface(self, hidden_states: torch.Tensor, aux_inputs: AuxInputs) -> LayerOutput:
        """Run the shortcut pair as a single layer in HybridStack.

        The block coordinates replay and quantization for both layers. Pass their
        replay contexts and the quantization context factory directly to ``forward``,
        leaving the shared plan and factory out of the children's ``AuxInputs``.
        """
        quant_context_factory = aux_inputs.quant_context_factory
        if quant_context_factory is None:
            raise ValueError("ShortcutMoEBlock requires a quantization context factory")
        plan = aux_inputs.recompute.residual_stream_plan
        if plan:
            if self.attn_local_idx is None or self.moe_local_idx is None:
                raise ValueError("Shortcut replay requires both physical layer indices.")
            attn_recompute_context = plan[self.attn_local_idx]
            moe_recompute_context = plan[self.moe_local_idx]
        else:
            attn_recompute_context = moe_recompute_context = None

        child_layer_inputs = replace(
            aux_inputs,
            recompute=replace(
                aux_inputs.recompute,
                residual_stream_context=attn_recompute_context,
                residual_stream_plan=(),
            ),
            quant_context_factory=None,
        )
        return self(
            hidden_states,
            child_layer_inputs,
            attn_recompute_context=attn_recompute_context,
            moe_recompute_context=moe_recompute_context,
            quant_context_factory=quant_context_factory,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        aux_inputs: AuxInputs,
        *,
        attn_recompute_context: ResidualStreamRecomputeContext | None,
        moe_recompute_context: ResidualStreamRecomputeContext | None,
        quant_context_factory: Callable[[TransformerConfig, int], AbstractContextManager],
    ) -> LayerOutput:
        """Run the shortcut schedule with each physical layer's quantization context.

        During training, route tokens first and run the routed experts between the
        paired layer's two stages so MoE communication can overlap with computation.

        During inference, run the paired layer's full forward so it updates the KV
        cache or recurrent state. Communication stays on the current stream even
        when routed experts run on a separate stream.
        """
        select_token_dispatcher = getattr(self.moe_layer.mlp, "select_token_dispatcher", None)
        if select_token_dispatcher is not None:
            select_token_dispatcher()
        inference = InferenceMode.is_active()
        if not inference:
            assert aux_inputs.inference_context is None, (
                "Shortcut-MoE received an inference context outside inference mode; the two-stage "
                "schedule does not update KV-cache or recurrent inference state."
            )
        overlap = self.overlap_mode and not inference

        if (attn_recompute_context is None) != (moe_recompute_context is None):
            raise ValueError("Shortcut replay requires contexts for both layers in the pair.")
        if attn_recompute_context is not None:
            assert moe_recompute_context is not None
            if attn_recompute_context.manager is not moe_recompute_context.manager:
                raise ValueError("A shortcut pair must share one residual replay manager.")
            if attn_recompute_context.is_block_end:
                raise ValueError("A residual replay block cannot end inside a ShortcutMoE pair.")

        if (
            inference
            and aux_inputs.inference_context is not None
            and aux_inputs.inference_context.config.inference_shortcut_moe_overlap
        ):
            if attn_recompute_context is not None:
                raise RuntimeError(
                    "Shortcut MoE inference cannot use residual-stream recomputation"
                )
            output = self._forward_inference_overlap(
                hidden_states, aux_inputs, quant_context_factory=quant_context_factory
            )
            return output, LayerAuxOutputs()

        attn_config = self.compute_layer.config
        moe_config = self.moe_layer.config

        # Launch the moe_router
        with quant_context_factory(moe_config, self.moe_layer_idx):
            moe_hidden_states = self._read_shortcut_hidden(
                hidden_states, recompute_context=attn_recompute_context
            )
            route_input, route_probs = self._moe_router_preprocess(moe_hidden_states, aux_inputs)
            if overlap:
                self.route_ready_event.record(torch.cuda.current_stream())

        # Launch the input and attn of the attention layer
        paired_state = None  # initialize variable early to make pylint happy
        with quant_context_factory(attn_config, self.attn_layer_idx):
            if inference:
                attn_layer_output, aux_outputs = self.compute_layer.forward_interface(
                    hidden_states, aux_inputs
                )
                assert aux_outputs.bias is None, "ShortcutMoE requires a complete residual layer"
            else:
                paired_state = self.compute_layer.core_interface(hidden_states, aux_inputs)

        # Launch the dispatch, experts, and combine
        with quant_context_factory(moe_config, self.moe_layer_idx):
            output = self._dispatch_and_compute_routed_experts(route_input, route_probs, overlap)
            combined_output = self._launch_combine(output, async_op=overlap)
            if self.shortcut_pre_mlp_layernorm_checkpoint is not None:
                self.shortcut_pre_mlp_layernorm_checkpoint.discard_output_and_register_recompute(
                    combined_output
                )
                self.shortcut_pre_mlp_layernorm_checkpoint = None

        # launch the output layer of the attention layer
        if not inference:
            assert paired_state is not None
            with quant_context_factory(attn_config, self.attn_layer_idx):
                if attn_recompute_context is None:
                    attn_layer_output = self.compute_layer.forward_post_core_attn(*paired_state)
                else:
                    attn_layer_output = self.compute_layer.forward_post_core_attn(
                        *paired_state, residual_stream_recompute_context=attn_recompute_context
                    )
                if isinstance(attn_layer_output, tuple):
                    attn_layer_output = attn_layer_output[0]

        moe_inputs = aux_inputs
        if moe_recompute_context is not None:
            moe_inputs = replace(
                aux_inputs,
                recompute=replace(
                    aux_inputs.recompute, residual_stream_context=moe_recompute_context
                ),
            )

        # launch the moe shared experts and combine attn and moe layer outputs
        with quant_context_factory(moe_config, self.moe_layer_idx):
            shared_expert_output, moe_unflatten_mbs, mlp_residual, mlp_state = (
                self._moe_shared_experts(attn_layer_output, moe_inputs)
            )
            if overlap:
                combined_output = self._wait_combine(combined_output)
            # The main stream kept computing while the combine read ``output`` on the side
            # stream. ``output`` belongs to the main stream, so once the join above has run its
            # memory can only be reused by work ordered after the combine; release it only now.
            # A record_stream mark would protect it too, but the allocator would hold the block
            # until the GPU caught up with the free, and during a CUDA graph capture until the
            # capture ends.
            del output

            # Ensure the combine autograd node is scheduled first before shared_experts
            set_tensor_grad_fn_sequence_sr(combined_output, torch.iinfo(torch.int).max)
            output = self._postprocess(
                residual=mlp_residual,
                combined_output=combined_output,
                shared_expert_output=shared_expert_output,
                aux_inputs=moe_inputs,
                moe_unflatten_mbs=moe_unflatten_mbs,
                mlp_state=mlp_state,
            )
        if (
            moe_recompute_context is not None
            and self.config.residual_stream_recompute_num_layers == 1
        ):
            # Finalize both halves inside the block's FSDP backward boundary.
            moe_recompute_context.finalize(output)
        return output, LayerAuxOutputs()
