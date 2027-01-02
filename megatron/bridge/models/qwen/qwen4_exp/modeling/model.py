# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c436ee3a9a484643e40cc6814dcd1e531073ef/src/megatron/bridge/models/qwen/modeling_qwen4_exp/model.py
# Source license: Apache-2.0.

"""Qwen4-Exp integration with the unmodified Megatron-Core Hybrid decoder."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from megatron.bridge.models.qwen.qwen3.modeling.rope import Qwen3VLMultimodalRotaryEmbedding
from megatron.bridge.models.qwen.qwen4_exp.modeling import fused_gdn
from megatron.bridge.models.qwen.qwen4_exp.modeling.context_parallel import (
    context_parallel_layout,
    gather_context_parallel,
)
from megatron.bridge.models.qwen.qwen4_exp.modeling.gated_residual import GatedResidualOutputMixer
from megatron.core import tensor_parallel
from megatron.core.activation_policy.recompute.checkpointing import precision_aware_checkpoint
from megatron.core.inference.contexts import BaseInferenceContext
from megatron.core.models.hybrid.hybrid_block import HybridStack, HybridStackSubmodules
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.packed_seq_params import PackedSeqParams, resolve_cp_group
from megatron.core.ssm.gated_delta_net import GatedDeltaNet
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.module import estimate_layer_flops
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.transformer_layer import (
    HyperConnectionTransformerLayer,
    TransformerLayerSubmodules,
)

if TYPE_CHECKING:
    from megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_config import Qwen4ExpTransformerConfig


@dataclass
class Qwen4ExpLayerSubmodules(TransformerLayerSubmodules):
    """Core layer submodules plus the model-specific lexical embedding."""

    per_layer_embedding: ModuleSpec | type = IdentityOp


class Qwen4ExpTransformerLayer(HyperConnectionTransformerLayer):
    """Inject PLE before reading the gated residual streams."""

    def estimate_flops(self, *, forward_grad_enabled: bool | None = None, **kwargs) -> float:
        """Add PLE and learned residual projections to the attention/MLP work."""
        flops = super().estimate_flops(forward_grad_enabled=forward_grad_enabled, **kwargs)
        for module in (
            self.per_layer_embedding,
            self.self_attention_hyper_connection,
            self.mlp_hyper_connection,
        ):
            if module is not None:
                flops += estimate_layer_flops(
                    module, forward_grad_enabled=forward_grad_enabled, **kwargs
                )
        return flops

    def __init__(
        self,
        config: "Qwen4ExpTransformerConfig",
        submodules: Qwen4ExpLayerSubmodules,
        *args: object,
        **kwargs: object,
    ) -> None:
        super().__init__(config, submodules, *args, **kwargs)
        self.per_layer_embedding = None
        if submodules.per_layer_embedding is not IdentityOp:
            self.per_layer_embedding = build_module(
                submodules.per_layer_embedding,
                config=config,
                layer_number=self.layer_number,
                pg_collection=self.pg_collection,
            )

    def _forward_attention(
        self, hidden_states: torch.Tensor, *args: object, **kwargs: object
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.per_layer_embedding is not None:
            hidden_states = hidden_states + self.per_layer_embedding(hidden_states)
        return super()._forward_attention(hidden_states, *args, **kwargs)


class Qwen4ExpGatedDeltaNet(GatedDeltaNet):
    """Keep the SiLU convolution while using a separate sigmoid output gate."""

    recompute_local_gdn: bool = False

    def forward_pre_attn_and_core_attn(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        inference_context=None,
        packed_seq_params: PackedSeqParams | None = None,
        sequence_len_offset=None,
        *,
        inference_params=None,
        packed_sequence_cp_metadata=None,
        **kwargs,
    ) -> torch.Tensor:
        """Specialize only the two exchanges around Core's packed, fused recurrence."""
        group = resolve_cp_group(self.pg_collection.cp, packed_seq_params)
        if (
            not getattr(self.config, "gdn_fused_headwise_cp", False)
            or inference_context is not None
            or inference_params is not None
            or self.recompute_norm_out
            or packed_sequence_cp_metadata is not None
            or not fused_gdn.supported(self, hidden_states, packed_seq_params, group)
        ):
            if self.recompute_local_gdn and self.training and torch.is_grad_enabled():
                # Core's full GDN checkpoint is disabled for these layers. Falling
                # back silently would retain the entire projection and recurrence.
                raise ValueError(
                    "Local GDN replay requires a supported BF16 packed headwise CP layout."
                )
            return super().forward_pre_attn_and_core_attn(
                hidden_states,
                attention_mask,
                inference_context=inference_context,
                packed_seq_params=packed_seq_params,
                sequence_len_offset=sequence_len_offset,
                inference_params=inference_params,
                packed_sequence_cp_metadata=packed_sequence_cp_metadata,
                **kwargs,
            )

        size = group.size()
        cu, rows, inv = fused_gdn.packed_layout(
            self, packed_seq_params, size, hidden_states.size(0) * size
        )
        projected, _ = self.in_proj(hidden_states)
        projected = fused_gdn.to_head_parallel(projected, group, rows, inv)
        if (
            self.recompute_local_gdn
            and self.training
            and torch.is_grad_enabled()
            and projected.requires_grad
        ):
            # Keep both CP all-to-alls and both projection GEMMs outside the checkpoint.
            # Pass the sequence metadata explicitly so replay never needs the PLE state.
            normalized = precision_aware_checkpoint(
                self._local_recurrence,
                self.config,
                self.tp_group,
                projected,
                cu,
                packed_seq_params.seq_idx,
                group=group,
            )
        else:
            normalized = self._local_recurrence(projected, cu, packed_seq_params.seq_idx, group)
        return fused_gdn.to_context_parallel(normalized, group, rows, inv)

    def _local_recurrence(
        self,
        projected: torch.Tensor,
        cu: torch.Tensor,
        seq_idx: torch.Tensor | None,
        group: torch.distributed.ProcessGroup,
    ) -> torch.Tensor:
        """Apply the head-local convolution, recurrence and output gate."""
        q, k, v, gate, beta, g = self._fused_streamed_pre_gated_delta_rule(
            projected,
            cu_seqlens_q=cu,
            seq_idx=seq_idx,
            cp_size_headwise=group.size(),
            cp_group_headwise=group,
        )
        output, _ = self.gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=False,
            cu_seqlens=cu,
        )

        return self._apply_gated_norm(output, gate, fused=True)

    def _apply_gated_norm(
        self, x: torch.Tensor, gate: torch.Tensor, *, fused: bool = False
    ) -> torch.Tensor:
        x_dtype = x.dtype
        normalized = self.out_norm(x.reshape(-1, x.shape[-1]))
        if (
            fused
            and normalized.is_contiguous()
            and x_dtype == normalized.dtype == gate.dtype == torch.bfloat16
            and normalized.numel() == gate.numel()
            and gate.ndim == 4
            and gate.shape[0] == 1
            and gate.stride(-2) == gate.size(-1)
            and gate.stride(-1) == 1
        ):
            return fused_gdn.SigmoidGate.apply(normalized, gate)
        gate = gate.reshape(-1, gate.shape[-1]).float()
        if self.config.linear_attention_output_gate_activation == "sigmoid":
            gate = torch.sigmoid(gate)
        else:
            gate = self.act_fn(gate)
        return (normalized * gate).to(x_dtype)


class Qwen4ExpHybridStack(HybridStack):
    """Core hybrid execution with Qwen4-Exp's learned output stream mixer."""

    def estimate_flops(self, *, forward_grad_enabled: bool | None = None, **kwargs) -> float:
        """Count the learned output mixer only on the stage that executes it."""
        flops = super().estimate_flops(forward_grad_enabled=forward_grad_enabled, **kwargs)
        if self.post_process and self.post_layer_norm:
            flops += estimate_layer_flops(
                self.final_norm, forward_grad_enabled=forward_grad_enabled, **kwargs
            )
        return flops

    def __init__(
        self,
        config: "Qwen4ExpTransformerConfig",
        submodules: HybridStackSubmodules,
        **kwargs: object,
    ) -> None:
        super().__init__(config, submodules, post_layer_norm=False, **kwargs)
        full = getattr(config, "qwen4_full_gdn_recompute_layers", None)
        if full is not None:
            # PP1 gives the complete, ordered decoder. Count only GDN layers,
            # since sparse-attention layers are interleaved in the schedule.
            gdns = [
                layer.self_attention
                for layer in self.layers
                if isinstance(layer.self_attention, Qwen4ExpGatedDeltaNet)
            ]
            for index, gdn in enumerate(gdns):
                gdn.recompute_gdn = index < full
                gdn.recompute_local_gdn = index >= full
        self.post_layer_norm = True
        if self.post_process:
            self.final_norm = GatedResidualOutputMixer(config)


class _Qwen4ExpMultimodalRotaryEmbedding(Qwen3VLMultimodalRotaryEmbedding):
    """Adapt explicit VLM positions to HybridModel's rotary invocation."""

    position_ids: torch.Tensor | None = None
    packed_seq_params: PackedSeqParams | None = None

    def forward(
        self,
        max_seq_len: int,
        *,
        packed_seq: bool = False,
        cp_group: torch.distributed.ProcessGroup | None = None,
    ) -> torch.Tensor:
        if self.position_ids is None:
            raise ValueError("Qwen4-Exp multimodal rotary embedding requires position_ids.")
        return super().forward(
            self.position_ids, self.mrope_section, self.packed_seq_params, cp_group=cp_group
        )


def _validate_padding_mask(
    padding_mask: torch.Tensor,
    input_ids: torch.Tensor,
    packed_seq_params: PackedSeqParams | None,
    cp_group: torch.distributed.ProcessGroup | None,
) -> None:
    """Check physical document boundaries before SP sharding.

    PLE, GDN and QSA are causal. Trailing padding cannot affect a valid token, but
    they cannot skip a hole or reset the state after left padding. A hole can fall
    between CP shards even when every local mask looks right padded.
    """
    if (
        padding_mask.dtype != torch.bool
        or padding_mask.ndim != 2
        or input_ids is None
        or padding_mask.shape != input_ids.shape
        or padding_mask.device != input_ids.device
    ):
        raise ValueError("Qwen4-Exp requires a boolean padding_mask matching input_ids [B, S].")

    if cp_group is not None and cp_group.size() > 1:
        layout = context_parallel_layout(
            padding_mask.size(1), packed_seq_params, cp_group, padding_mask.device
        )
        padding_mask = gather_context_parallel(padding_mask.T, layout, cp_group).T

    # Each BSHD row is independent. In THD a new document may also start
    # inside the row, immediately after the previous document's padding.
    resumed = padding_mask[:, :-1] & ~padding_mask[:, 1:]
    if packed_seq_params is not None and packed_seq_params.qkv_format == "thd":
        boundaries = packed_seq_params.cu_seqlens_q_padded
        if boundaries is None:
            boundaries = packed_seq_params.cu_seqlens_q
        starts = padding_mask.new_zeros(padding_mask.size(1) + 1)
        starts[boundaries.long()] = True
        resumed &= ~starts[1:-1]
    if resumed.any():
        raise ValueError("Qwen4-Exp supports only right padding within each sequence.")


class Qwen4ExpHybridModel(HybridModel):
    """Prepare lexical inputs and residual streams for the Core Hybrid decoder.

    Every hybrid position keeps the original attention-plus-MLP decoder block,
    including both gated residual connections. PLE layer numbers and checkpoint
    parameter indices therefore remain unchanged.
    """

    def __init__(
        self,
        config: "Qwen4ExpTransformerConfig",
        *,
        rotary_percent: float,
        rotary_base: int,
        mrope_section: list[int] | None = None,
        seq_len_interpolation_factor: float | None = None,
        **kwargs: object,
    ) -> None:
        super().__init__(
            config=config,
            rotary_percent=rotary_percent,
            rotary_base=rotary_base,
            seq_len_interpolation_factor=seq_len_interpolation_factor,
            **kwargs,
        )
        if mrope_section is not None:
            self.rotary_pos_emb = _Qwen4ExpMultimodalRotaryEmbedding(
                kv_channels=self.config.kv_channels,
                rotary_percent=rotary_percent,
                rotary_interleaved=self.config.rotary_interleaved,
                rotary_base=rotary_base,
                seq_len_interpolation_factor=seq_len_interpolation_factor,
                cp_group=self.pg_collection.cp,
            )
            self.rotary_pos_emb.mrope_section = mrope_section

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        decoder_input: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        inference_context: BaseInferenceContext | None = None,
        runtime_gather_output: bool | None = None,
        *,
        packed_seq_params: PackedSeqParams | None = None,
        padding_mask: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor:
        """Execute the language decoder, retaining raw IDs for PLE with VLM embeddings.

        The CP-local boolean ``padding_mask`` marks trailing padding for MoE, per BSHD
        row or THD document. The caller masks the shifted labels in the token loss.
        """
        if inference_context is not None or kwargs.get("inference_params") is not None:
            raise NotImplementedError("Qwen4-Exp does not support cached inference yet.")
        # HybridModel uses the boundary view when supplied. PLE and padding
        # validation need those same offsets before entering the decoder.
        cp_batch = kwargs.get("cp_batch")
        if cp_batch is not None:
            packed_seq_params = cp_batch.get_packed_seq_params()
            if padding_mask is None:
                padding_mask = cp_batch.get_batch().get("padding_mask")
        cp_group = resolve_cp_group(self.pg_collection.cp, packed_seq_params)
        if padding_mask is not None:
            _validate_padding_mask(padding_mask, input_ids, packed_seq_params, cp_group)
        if self.config.ple_layer_ids:
            if input_ids is None:
                raise ValueError(
                    "Qwen4-Exp PLE requires raw input_ids, including with decoder_input."
                )
            cu_seqlens = None
            if packed_seq_params is not None and packed_seq_params.qkv_format == "thd":
                cu_seqlens = packed_seq_params.cu_seqlens_q_padded
                if cu_seqlens is None:
                    cu_seqlens = packed_seq_params.cu_seqlens_q
            # Under context parallelism input_ids are this rank's tokens and cu_seqlens the
            # boundaries of the whole sequence; PLE gathers what it needs across the group.
            for layer in self.decoder.layers:
                if layer.per_layer_embedding is not None:
                    layer.per_layer_embedding.prepare(input_ids, cu_seqlens, cp_group)

        if decoder_input is None:
            decoder_input = self.embedding(input_ids=input_ids, position_ids=position_ids)
            if self.config.sequence_parallel and not self.embedding.scatter_to_sequence_parallel:
                decoder_input = tensor_parallel.scatter_to_sequence_parallel_region(
                    decoder_input, group=self.pg_collection.tp
                )
        decoder_input = decoder_input.repeat(1, 1, self.config.mhc_num_residual_streams)
        multimodal_rope = isinstance(self.rotary_pos_emb, _Qwen4ExpMultimodalRotaryEmbedding)
        if multimodal_rope:
            self.rotary_pos_emb.position_ids = position_ids
            self.rotary_pos_emb.packed_seq_params = packed_seq_params
        try:
            return super().forward(
                input_ids=input_ids,
                position_ids=position_ids,
                attention_mask=attention_mask,
                decoder_input=decoder_input,
                labels=labels,
                runtime_gather_output=runtime_gather_output,
                packed_seq_params=packed_seq_params,
                padding_mask=padding_mask,
                **kwargs,
            )
        finally:
            if multimodal_rope:
                self.rotary_pos_emb.position_ids = None
                self.rotary_pos_emb.packed_seq_params = None
