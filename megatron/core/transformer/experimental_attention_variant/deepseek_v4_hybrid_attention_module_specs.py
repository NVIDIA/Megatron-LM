# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from functools import partial
from typing import Protocol, cast

from megatron.core.extensions.transformer_engine import HAVE_TE
from megatron.core.models.backends import BackendSpecProvider
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.experimental_attention_variant.csa import (
    CompressedSparseAttention,
    CompressedSparseAttentionBuilder,
    CompressedSparseAttentionSubmodules,
    Compressor,
    CompressorBuilder,
    CompressorSubmodules,
    CSAIndexer,
    CSAIndexerBuilder,
    CSAIndexerSubmodules,
)
from megatron.core.transformer.experimental_attention_variant.deepseek_v4_hybrid_attention import (
    DSv4HybridSelfAttention,
    DSv4HybridSelfAttentionSubmodules,
)
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_config import TransformerConfig

if HAVE_TE:
    import transformer_engine as te  # type: ignore[import-untyped]
else:
    te = None  # type: ignore[assignment]


def get_dsv4_o_group_proj_spec() -> type | None:
    """Return the matrix-parameter TE adapter when ``BatchedLinear`` is available.

    ``None`` makes ``DSv4HybridAttention`` fall back to ``torch.einsum``. Shared by the
    config-aware spec below and HybridModel's static stack spec so both select the same op.
    """
    if not HAVE_TE:
        return None
    if getattr(getattr(te.pytorch, "ops", None), "BatchedLinear", None) is None:
        return None
    from megatron.core.extensions.te_batched_linear import TEBatchedLinear

    return TEBatchedLinear


class _DSv4BackendSpecProvider(BackendSpecProvider, Protocol):
    """Backend capabilities required by the native DSv4 attention spec."""

    def linear(self) -> type:
        """Return the duplicated linear implementation used by CSA."""
        ...


def get_dsv4_hybrid_module_spec_for_backend(
    config: TransformerConfig, backend: BackendSpecProvider
) -> ModuleSpec:
    """Build the native SBHD DSv4 HybridModel attention spec."""
    assert config.multi_latent_attention, "Currently only MLA supports sparse attention."
    assert config.qk_l2_norm is False, "qk_l2_norm is not supported with MLA."

    return build_dsv4_attention_spec(
        backend,
        local=config.transformer_impl == "local",
        rms_norm=config.normalization == "RMSNorm",
        qk_layernorm=config.qk_layernorm,
    )


def build_dsv4_attention_spec(
    backend: BackendSpecProvider, *, local: bool, rms_norm: bool, qk_layernorm: bool
) -> ModuleSpec:
    """Construct an attention spec, including for static HybridModel stacks."""
    qk_norm = backend.layer_norm(rms_norm=rms_norm, for_qk=True) if qk_layernorm else IdentityOp
    # DSv4 requires TP=1. The local column-parallel linear therefore owns
    # the complete projection, including the two compressor projections.
    linear = (
        backend.column_parallel_linear()
        if local
        else cast(_DSv4BackendSpecProvider, backend).linear()
    )

    compressor_builder: CompressorBuilder = partial(
        Compressor,
        submodules=CompressorSubmodules(
            linear_wkv=linear,
            linear_wgate=linear,
            norm=backend.layer_norm(rms_norm=True, for_qk=False),
        ),
    )
    indexer_builder: CSAIndexerBuilder = partial(
        CSAIndexer,
        submodules=CSAIndexerSubmodules(
            linear_wq_b=linear, linear_weights_proj=linear, compressor=compressor_builder
        ),
    )
    core_attention: CompressedSparseAttentionBuilder = partial(
        CompressedSparseAttention,
        submodules=CompressedSparseAttentionSubmodules(
            compressor=compressor_builder, indexer=indexer_builder
        ),
    )

    linear_o_group_proj = None if local else get_dsv4_o_group_proj_spec()

    return ModuleSpec(
        module=DSv4HybridSelfAttention,
        params={"attn_mask_type": AttnMaskType.causal},
        submodules=DSv4HybridSelfAttentionSubmodules(
            linear_q_down_proj=linear,
            linear_q_up_proj=backend.column_parallel_linear(),
            linear_kv_proj=backend.column_parallel_linear(),
            core_attention=core_attention,
            linear_o_group_proj=linear_o_group_proj,
            linear_proj=backend.row_parallel_linear(),
            q_layernorm=qk_norm,
            kv_layernorm=qk_norm,
        ),
        metainfo={"fuse_input_layernorm": False},
    )
