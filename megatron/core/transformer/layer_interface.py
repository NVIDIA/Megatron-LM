# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Inputs and outputs shared by interchangeable hybrid layers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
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
class RotaryInputs:
    """Rotary position embeddings and their inference cache representations."""

    pos_emb: Tensor | tuple[Tensor | None, Tensor | None] | None = None
    cos: Tensor | None = None
    sin: Tensor | None = None
    cos_sin: Tensor | None = None


@experimental_api
@dataclass(frozen=True, kw_only=True, eq=False)
class CPLayoutInputs:
    """Per-layout inputs and transitions for context-parallel execution."""

    plan: THDCPLayoutPlan | None = None
    state: ContextParallelLayoutState | None = None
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
    """Invocation data shared between a model, its blocks and their compute layers."""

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
    padding_mask: Tensor | None = None
    packed_seq_params: PackedSeqParams | None = None
    packed_sequence_cp_metadata: PackedSequenceCPMetadata | None = None
    quant_context_factory: Callable[[TransformerConfig, int], AbstractContextManager] | None = None


def pack_layer_kwargs(kwargs: dict, default: AuxInputs = AuxInputs()) -> dict:
    """Translate flat forward and checkpoint keywords at the layer boundary."""
    if not kwargs:
        return kwargs
    rest = kwargs.copy()
    missing = object()

    def pack(name, group, **updates):
        supplied = {key: value for key, value in updates.items() if value is not missing}
        if supplied:
            if name in kwargs:
                raise TypeError(f"Pass either {name} or flat {name} arguments.")
            rest[name] = replace(group, **supplied)

    pack(
        "rotary",
        default.rotary,
        pos_emb=rest.pop("rotary_pos_emb", missing),
        cos=rest.pop("rotary_pos_cos", missing),
        sin=rest.pop("rotary_pos_sin", missing),
        cos_sin=rest.pop("rotary_pos_cos_sin", missing),
    )
    pack(
        "cp_layout",
        default.cp_layout,
        plan=rest.pop("cp_layout_plan", missing),
        state=rest.pop("cp_layout_state", missing),
        padding_mask_by_layout=rest.pop("padding_mask_by_layout", missing),
        packed_seq_params_by_layout=rest.pop("packed_seq_params_by_layout", missing),
    )
    pack(
        "recompute",
        default.recompute,
        residual_stream_plan=rest.pop("residual_stream_recompute_plan", missing),
        residual_stream_context=rest.pop("residual_stream_recompute_context", missing),
        mhc_manager=rest.pop("mhc_recompute_manager", missing),
    )
    return rest


@experimental_api
@dataclass(frozen=True)
class LayerAuxOutputs:
    """Bias left for the caller's residual update."""

    bias: Tensor | None = None


register_dataclass(RotaryInputs)
register_dataclass(CPLayoutInputs)
register_dataclass(RecomputeInputs)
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
