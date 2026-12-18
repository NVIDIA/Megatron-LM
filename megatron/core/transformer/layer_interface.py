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
    """Rotary position embeddings and their inference cache representations."""

    pos_emb: Tensor | tuple[Tensor | None, Tensor | None] | None = None
    cos: Tensor | None = None
    sin: Tensor | None = None
    cos_sin: Tensor | None = None


@experimental_api
@dataclass(frozen=True, kw_only=True, eq=False)
class CPLayoutInputs:
    """Per-layout inputs and plan for context-parallel execution."""

    plan: THDCPLayoutPlan | None = None
    padding_mask_by_layout: dict[CPLayout, Tensor | None] | None = None
    packed_seq_params_by_layout: dict[CPLayout, PackedSeqParams | None] | None = None


@experimental_api
@dataclass(frozen=True, kw_only=True, eq=False)
class RecomputeInputs:
    """Residual-stream replay plan and the current layer's recompute state."""

    residual_stream_context: ResidualStreamRecomputeContext | None = None
    mhc_manager: CheckpointWithoutOutputManager | None = None
    residual_stream_plan: Sequence[ResidualStreamRecomputeContext | None] = ()


@experimental_api
@dataclass(frozen=True, kw_only=True, eq=False)
class AuxInputs:
    """Carry shared inputs through models and blocks to the layer cores that use them."""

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
    padding_mask: Tensor | None = None
    packed_seq_params: PackedSeqParams | None = None
    packed_sequence_cp_metadata: PackedSequenceCPMetadata | None = None
    quant_context_factory: Callable[[TransformerConfig, int], AbstractContextManager] | None = None


@experimental_api
@dataclass(frozen=True)
class LayerAuxOutputs:
    """Deferred bias or the decoder residual streams used for multi-token prediction."""

    # Layer cores can defer bias addition to the caller. Complete residual layers
    # apply any bias themselves and leave this field unset.
    bias: Tensor | None = None
    mhc_multistream: Tensor | None = None


register_dataclass(RotaryInputs)
register_dataclass(CPLayoutInputs)
register_dataclass(RecomputeInputs)
register_dataclass(AuxInputs)
register_dataclass(LayerAuxOutputs)

# Partial MoE graph capture returns the ordered tensors needed to resume execution.
LayerOutput = tuple[Tensor | list[Tensor], LayerAuxOutputs]


@experimental_api
@runtime_checkable
class LayerInterface(Protocol):
    """Common entry point for interchangeable layer cores and complete residual layers."""

    def forward_interface(
        self: Callable[[Tensor, AuxInputs], LayerOutput],
        hidden_states: Tensor,
        aux_inputs: AuxInputs,
    ) -> LayerOutput:
        """Preserve module hooks when forward already follows the layer interface."""
        return self(hidden_states, aux_inputs)
