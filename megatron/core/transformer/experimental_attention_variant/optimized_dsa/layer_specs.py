# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Opt-in hybrid stack with packed KPool scoring and absorbed MLA projections."""

from dataclasses import replace

from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec

from ..absorbed_mla import AbsorbedMLASelfAttention
from ..dsa import DSAIndexer, DSAttention
from . import dispatch, kpool


class PackedAbsorbedMLASelfAttention(AbsorbedMLASelfAttention):
    """Project and rotate the absorbed query directly in token order."""

    _packed_ops = dispatch


class PackedDSAIndexer(DSAIndexer):
    """Use key-dtype compression and HF scoring when KPool is enabled."""

    _kpool_ops = kpool
    _packed_rope = dispatch


class PackedDSAttention(DSAttention):
    """Reuse MCore's CP gather, index sharing and sparse attention backends."""

    _packed_ops = dispatch


def _packed_dsa_spec(stack):
    # Reuse parameter construction and sharding from the existing MLA and MTP specs.
    layer = stack.submodules.dsa_layer
    mla = layer.submodules.self_attention
    core = mla.submodules.core_attention
    indexer = replace(core.submodules.indexer, module=PackedDSAIndexer)
    core = replace(
        core, module=PackedDSAttention, submodules=replace(core.submodules, indexer=indexer)
    )
    mla = replace(
        mla,
        module=PackedAbsorbedMLASelfAttention,
        submodules=replace(mla.submodules, core_attention=core),
    )
    layer = replace(layer, submodules=replace(layer.submodules, self_attention=mla))
    return replace(stack, submodules=replace(stack.submodules, dsa_layer=layer))


optimized_dsa_stack_spec = _packed_dsa_spec(hybrid_stack_spec)
