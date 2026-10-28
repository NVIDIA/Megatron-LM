# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Inputs and outputs shared by interchangeable hybrid layers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from torch import Tensor
from torch.export import register_dataclass

from megatron.core.utils import experimental_api

if TYPE_CHECKING:
    from megatron.core.context_parallel import ContextParallelLayoutState, CPLayout, THDCPLayoutPlan
    from megatron.core.inference.contexts import BaseInferenceContext
    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.ssm.context_parallel.chunkwise import PackedSequenceCPMetadata
    from megatron.core.tensor_parallel.random import CheckpointWithoutOutputManager
    from megatron.core.transformer.residual_recompute import ResidualStreamRecomputeContext
    from megatron.core.transformer.transformer_config import TransformerConfig


@experimental_api
@dataclass(frozen=True, kw_only=True, eq=False)
class AuxInputs:
    """Invocation data shared between a model, its blocks and their compute layers."""

    attention_mask: Tensor | None = None
    inference_context: BaseInferenceContext | None = None
    rotary_pos_emb: Tensor | tuple[Tensor | None, Tensor | None] | None = None
    rotary_pos_cos: Tensor | None = None
    rotary_pos_sin: Tensor | None = None
    rotary_pos_cos_sin: Tensor | None = None
    attention_bias: Tensor | None = None
    sequence_len_offset: Tensor | int | None = None
    context: Tensor | None = None
    context_mask: Tensor | None = None
    input_ids: Tensor | None = None
    replay_topk_idx: Tensor | None = None
    padding_mask: Tensor | None = None
    packed_seq_params: PackedSeqParams | None = None
    padding_mask_by_layout: dict[CPLayout, Tensor | None] | None = None
    packed_seq_params_by_layout: dict[CPLayout, PackedSeqParams | None] | None = None
    cp_layout_plan: THDCPLayoutPlan | None = None
    packed_sequence_cp_metadata: PackedSequenceCPMetadata | None = None
    residual_stream_recompute_context: ResidualStreamRecomputeContext | None = None
    mhc_recompute_manager: CheckpointWithoutOutputManager | None = None
    # Shortcut pairs schedule two physical layers inside one stack iteration.
    cp_layout_state: ContextParallelLayoutState | None = None
    quant_context_factory: Callable[[TransformerConfig, int], AbstractContextManager] | None = None
    residual_stream_recompute_plan: Sequence[ResidualStreamRecomputeContext | None] = ()


@experimental_api
@dataclass(frozen=True)
class LayerAuxOutputs:
    """Bias left for the caller's residual update."""

    bias: Tensor | None = None


register_dataclass(AuxInputs)
register_dataclass(LayerAuxOutputs)

LayerOutput = tuple[Tensor, LayerAuxOutputs]


@experimental_api
@runtime_checkable
class LayerInterface(Protocol):
    """Common entry point for both compute cores and complete residual layers."""

    def layer_interface(self, hidden_states: Tensor, aux_inputs: AuxInputs) -> LayerOutput:
        """Run the layer and return its output and any deferred bias."""
        ...
