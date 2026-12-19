# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""CSA2 projections composed with the existing DeepSeek attention wrapper."""

from functools import partial
from typing import Protocol

from megatron.bridge.models.deepseek.deepseek_v41.modeling.attention.csa2 import (
    CompressedSparseAttention2,
    CSA2Compressor,
    CSA2Indexer,
    CSA2IndexerSubmodules,
)
from megatron.core.extensions.transformer_engine_spec_provider import TESpecProvider
from megatron.core.models.backends import BackendSpecProvider
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.experimental_attention_variant.csa import (
    CompressedSparseAttentionSubmodules,
    CompressorSubmodules,
)
from megatron.core.transformer.experimental_attention_variant.deepseek_v4_hybrid_attention import (
    DSv4HybridSelfAttention,
    DSv4HybridSelfAttentionSubmodules,
)
from megatron.core.transformer.experimental_attention_variant.deepseek_v4_hybrid_attention_module_specs import (
    get_dsv4_o_group_proj_spec,
)
from megatron.core.transformer.spec_utils import ModuleSpec


class CSA2SelfAttention(DSv4HybridSelfAttention):
    """Use compressed YaRN for ratio 1 and retain the learned query normalization."""

    @staticmethod
    def _uses_compressed_yarn(compress_ratio):
        return compress_ratio > 0

    def _normalize_projected_query(self, query):
        return query


class CSA2BackendSpecProvider(BackendSpecProvider, Protocol):
    """Backend builders required by CSA2's duplicated compression/index projections."""

    def linear(self) -> type:
        """Return the backend's duplicated linear projection."""
        ...


def get_csa2_module_spec_for_backend(backend: CSA2BackendSpecProvider) -> ModuleSpec:
    """Compose CSA2 with the caller's projection and normalization implementations."""
    return ModuleSpec(
        module=CSA2SelfAttention,
        metainfo={"fuse_input_layernorm": False},
        params={"attn_mask_type": AttnMaskType.causal},
        submodules=DSv4HybridSelfAttentionSubmodules(
            linear_q_down_proj=backend.linear(),
            linear_q_up_proj=backend.column_parallel_linear(),
            linear_kv_proj=backend.column_parallel_linear(),
            linear_o_group_proj=get_dsv4_o_group_proj_spec(),
            linear_proj=backend.row_parallel_linear(),
            q_layernorm=backend.layer_norm(rms_norm=True, for_qk=True),
            kv_layernorm=backend.layer_norm(rms_norm=True, for_qk=True),
            core_attention=partial(
                CompressedSparseAttention2,
                submodules=CompressedSparseAttentionSubmodules(
                    compressor=partial(
                        CSA2Compressor,
                        submodules=CompressorSubmodules(
                            linear_wkv=backend.linear(),
                            linear_wgate=backend.linear(),
                            norm=backend.layer_norm(rms_norm=True, for_qk=False),
                        ),
                    ),
                    indexer=partial(
                        CSA2Indexer,
                        submodules=CSA2IndexerSubmodules(
                            linear_wq_b=backend.linear(),
                            linear_wk=backend.linear(),
                            k_norm=backend.layer_norm(rms_norm=True, for_qk=True),
                            linear_weights_proj=backend.linear(),
                        ),
                    ),
                ),
            ),
        ),
    )


# Transformer Engine attention for callers that own the per-forward CSA2State.
csa2_attention_spec = get_csa2_module_spec_for_backend(TESpecProvider())
