# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Layer call contract shared by transformer layers, SSM layers, and HybridStack."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from torch import Tensor
from torch.export import register_dataclass

from megatron.core.utils import experimental_api

if TYPE_CHECKING:
    from megatron.core.context_parallel import CPLayout, THDCPLayoutPlan
    from megatron.core.inference.contexts import BaseInferenceContext
    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.ssm.context_parallel.chunkwise import PackedSequenceCPMetadata
    from megatron.core.tensor_parallel.random import CheckpointWithoutOutputManager
    from megatron.core.transformer.residual_recompute import ResidualStreamRecomputeContext
    from megatron.core.transformer.transformer_config import TransformerConfig


@experimental_api
@dataclass(frozen=True, kw_only=True, eq=False)
class RotaryInputs:
    """Rotary embeddings or cached sine and cosine values for inference."""

    pos_emb: Tensor | tuple[Tensor | None, Tensor | None] | None = None
    cos: Tensor | None = None
    sin: Tensor | None = None
    cos_sin: Tensor | None = None


@experimental_api
@dataclass(frozen=True, kw_only=True, eq=False)
class CPLayoutInputs:
    """Keep masks and packed sequence metadata aligned with each context-parallel layout."""

    plan: THDCPLayoutPlan | None = None
    padding_mask_by_layout: dict[CPLayout, Tensor | None] | None = None
    packed_seq_params_by_layout: dict[CPLayout, PackedSeqParams | None] | None = None


@experimental_api
@dataclass(frozen=True, kw_only=True, eq=False)
class RecomputeInputs:
    """Carry HybridStack's replay plan or the recompute state selected for one layer."""

    residual_stream_context: ResidualStreamRecomputeContext | None = None
    mhc_manager: CheckpointWithoutOutputManager | None = None
    residual_stream_plan: Sequence[ResidualStreamRecomputeContext | None] = ()


@experimental_api
@dataclass(frozen=True, kw_only=True, eq=False)
class AuxInputs:
    """Carry shared inputs alongside hidden states through models, blocks, and helpers.

    Different layer cores need different inputs. For example, attention uses rotary
    embeddings while a hash router needs token IDs. Passing one bundle keeps intermediate
    call signatures stable when a layer core needs a new input.

    Pass the same frozen bundle through to the consumer. Each layer core's
    ``forward_interface`` selects the fields its ``forward`` needs. Use ``dataclasses.replace``
    for changes local to one call, such as a chunk's padding mask.
    """

    attention_mask: Tensor | None = None
    inference_context: BaseInferenceContext | None = None
    rotary: RotaryInputs = RotaryInputs()
    cp_layout: CPLayoutInputs = CPLayoutInputs()
    recompute: RecomputeInputs = RecomputeInputs()
    attention_bias: Tensor | None = None
    sequence_len_offset: Tensor | int | None = None
    context: Tensor | None = None
    context_mask: Tensor | None = None
    input_ids: Tensor | None = None
    replay_topk_idx: Tensor | None = None
    router_input: Tensor | None = None
    shared_expert_input: Tensor | None = None
    # The layer's MLP residual, which a MoE layer that supports it adds to its output
    # (moe_hybridep_ep1_fused_residual_add); the caller then skips its bias-dropout-add.
    mlp_residual: Tensor | None = None
    padding_mask: Tensor | None = None
    packed_seq_params: PackedSeqParams | None = None
    packed_sequence_cp_metadata: PackedSequenceCPMetadata | None = None
    quant_context_factory: Callable[[TransformerConfig, int], AbstractContextManager] | None = None


@experimental_api
@dataclass(frozen=True)
class LayerAuxOutputs:
    """Carry optional outputs alongside the hidden states returned by ``forward_interface``.

    This keeps the return signature the same across layer cores and complete residual
    layers. Callers can unpack the pair and read only the fields they need.

    A layer core can return ``bias`` for the caller to fuse with dropout and residual
    addition. Complete residual layers apply any bias themselves and leave it unset.

    With mHC and multi-token prediction enabled, HybridStack returns the contracted
    hidden states as its main output and the original residual streams in
    ``mhc_multistream`` for the prediction layers.
    """

    bias: Tensor | None = None
    mhc_multistream: Tensor | None = None


register_dataclass(RotaryInputs)
register_dataclass(CPLayoutInputs)
register_dataclass(RecomputeInputs)
register_dataclass(AuxInputs)
register_dataclass(LayerAuxOutputs)

# Partial MoE capture returns intermediate tensors in replay order.
LayerOutput = tuple[Tensor | list[Tensor], LayerAuxOutputs]


@experimental_api
@runtime_checkable
class LayerInterface(Protocol):
    """Common entry point for interchangeable layer cores and complete residual layers.

    For example, an MTP depth uses this interface to run either a TransformerLayer
    or a HybridStack. Helpers that only pass AuxInputs along can keep their own signatures.
    """

    def forward_interface(
        self: Callable[[Tensor, AuxInputs], LayerOutput],
        hidden_states: Tensor,
        aux_inputs: AuxInputs,
    ) -> LayerOutput:
        """Use the module's hooks when ``forward`` already matches this interface."""
        return self(hidden_states, aux_inputs)
