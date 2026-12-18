# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Source https://github.com/inclusionAI/megatron-lm/commit/ff74d2a351b1ba02b7144eea28ce92e48d26d5fb
# BSD-3-Clause, see LICENSE.

"""Compare zigzag CP against the same packed sequence on a single CP rank."""

from dataclasses import replace

import pytest
import torch

from megatron.core import parallel_state
from megatron.core.context_parallel_layout import prebuild_thd_cp_partition_routes
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.experimental_attention_variant.optimized_dsa.layer_specs import (
    optimized_dsa_stack_spec,
)
from megatron.core.transformer.spec_utils import build_module
from tests.unit_tests.test_utilities import Utils
from tests.unit_tests.transformer.experimental_attention_variant.test_gated_dsa import _make_config


def _build_layer(cp_size, pool_size):
    config = replace(
        _make_config(
            gate_granularity="elementwise", tp_size=1, cp_size=cp_size, recompute_module=None
        ),
        # Exercise the packed KPool RoPE path on supported GPUs.
        qk_pos_emb_head_dim=64,
        dsa_indexer_head_dim=128,
        dsa_indexer_rope_interleaved=pool_size > 1,
        dsa_indexer_kpool=pool_size,
        dsa_indexer_qk_proj_use_quantization=False,
    )
    return build_module(
        optimized_dsa_stack_spec.submodules.dsa_layer.submodules.self_attention,
        config=config,
        layer_number=1,
        cp_comm_type="allgather",
    ).cuda()


def _run(layer, hidden):
    cu = torch.tensor([0, 160, 256], device="cuda", dtype=torch.int32)
    packed = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu,
        cu_seqlens_kv=cu,
        cu_seqlens_q_padded=cu,
        cu_seqlens_kv_padded=cu,
        max_seqlen_q=160,
        max_seqlen_kv=160,
        cp_partition_mode="zigzag",
        cp_group=parallel_state.get_context_parallel_group(),
    )
    if packed.cp_group.size() > 1:
        prebuild_thd_cp_partition_routes(packed)
    with torch.no_grad():
        result, _ = layer(hidden, attention_mask=None, packed_seq_params=packed)
    assert packed.cp_partition_mode == "zigzag"
    return result


@pytest.mark.parametrize("cp_size", [2, 8])
@pytest.mark.parametrize("pool_size", [1, 4])
def test_indexer_global_token_identity(cp_size, pool_size, monkeypatch):
    if not torch.cuda.is_available() or Utils.world_size % cp_size:
        pytest.skip("requires an even multiple of the requested CP size")
    Utils.initialize_model_parallel(tensor_model_parallel_size=1, context_parallel_size=1)
    try:
        torch.manual_seed(1234)
        model_parallel_cuda_manual_seed(1234)
        reference = _build_layer(1, pool_size)
        generator = torch.Generator(device="cuda").manual_seed(987)
        hidden = torch.randn(
            256,
            1,
            reference.config.hidden_size,
            dtype=torch.bfloat16,
            device="cuda",
            generator=generator,
        )
        state = reference.state_dict()
        expected = _run(reference, hidden)
    finally:
        Utils.destroy_model_parallel()

    Utils.initialize_model_parallel(tensor_model_parallel_size=1, context_parallel_size=cp_size)
    try:
        model_parallel_cuda_manual_seed(1234)
        rank = parallel_state.get_context_parallel_group().rank()
        layer = _build_layer(cp_size, pool_size)
        layer.load_state_dict(state, strict=True)
        indexer = layer.core_attention.indexer
        project = indexer.forward_before_topk
        projections = []

        def record(*args, **kwargs):
            result = project(*args, **kwargs)
            projections.append((*result, indexer._kpool_gate_score))
            return result

        monkeypatch.setattr(indexer, "forward_before_topk", record)
        # Independently reconstruct the two mirrored spans of each document.
        pieces = []
        for start, end in ((0, 160), (160, 256)):
            spans = torch.arange(start, end, device=hidden.device).chunk(2 * cp_size)
            pieces.extend((spans[rank], spans[-rank - 1]))
        positions = torch.cat(pieces)
        actual = _run(layer, hidden[positions])
        # Changing a suffix of the first document cannot influence its prefix
        # or any query in the second document, even through the selection scores.
        changed = hidden.clone()
        changed[96:160] = -changed[96:160]
        perturbed = _run(layer, changed[positions])
        keep = (positions < 96) | (positions >= 160)
        torch.testing.assert_close(perturbed[keep], actual[keep], atol=0, rtol=0)
        torch.testing.assert_close(actual, expected[positions])

        assert len(projections) == 2
        for first, second in zip(*projections):
            if first is not None:
                torch.testing.assert_close(first[keep], second[keep], atol=0, rtol=0)
    finally:
        Utils.destroy_model_parallel()


def test_spec_is_opt_in():
    """Replacing DSA leaves the standard stack and its other layers intact."""
    from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec
    from megatron.core.transformer.experimental_attention_variant.absorbed_mla import (
        AbsorbedMLASelfAttention,
    )
    from megatron.core.transformer.experimental_attention_variant.dsa import DSAIndexer, DSAttention

    base = hybrid_stack_spec.submodules.dsa_layer.submodules.self_attention
    opt = optimized_dsa_stack_spec.submodules.dsa_layer.submodules.self_attention
    assert base.module is AbsorbedMLASelfAttention
    assert base.submodules.core_attention.module is DSAttention
    assert base.submodules.core_attention.submodules.indexer.module is DSAIndexer
    assert opt.module is not base.module
    assert opt.submodules.core_attention.module is not DSAttention
    assert opt.submodules.core_attention.submodules.indexer.module is not DSAIndexer
    assert opt.submodules.linear_q_up_proj is base.submodules.linear_q_up_proj
