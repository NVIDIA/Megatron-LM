# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The contiguous PP4 layout preserves logical DSA/MoE layer identity on both visits."""

from types import SimpleNamespace

import pytest

from megatron.core.transformer.loop.contiguous_layout import (
    contiguous_stages,
    validate_contiguous_config,
)


def config(**changes):
    fields = dict(
        num_layers=156,
        loop_contiguous_checkpoint_stride=8,
        loop_prelude_sublayers=52,
        loop_coda_sublayers=48,
        loop_contiguous_coda_prefix_blocks=4,
        dsa_indexer_topk_freq=4,
        loop_architecture="huginn",
        experimental_attention_variant="dsa",
        loop_iterations=2,
        loop_carrier="gated_residual",
        loop_exit_criterion="fixed",
        loop_reuse_sparse_kv=True,
        loop_reuse_indexer=False,
        pipeline_model_parallel_size=4,
        virtual_pipeline_model_parallel_size=None,
        cuda_graph_impl="none",
        loop_contiguous_recompute_blocks=[26, 28, 32, 20],
        recompute_granularity="full",
        recompute_method="uniform",
    )
    return SimpleNamespace(**(fields | changes))


def test_unique_layers_and_repeated_core():
    cfg = config()
    validate_contiguous_config(cfg)
    result = contiguous_stages(cfg)
    assert [s.size // 2 for s in result] == [26, 28, 32, 20]
    visits = [list(range(s.offset // 2 + 1, (s.offset + s.size) // 2 + 1)) for s in result]
    assert visits[0] + visits[1] + visits[2] + visits[3] == [*range(1, 55), *range(27, 79)]
    assert [(s.core_pass, s.core_size) for s in result] == [(None, 0), (0, 56), (1, 56), (None, 0)]


@pytest.mark.parametrize("counts", ([0, 0, 33, 0], [1, 2, 3], [1, -1, 0, 1]))
def test_checkpoint_limits(counts):
    with pytest.raises(ValueError, match="four valid local decoder-block counts"):
        validate_contiguous_config(config(loop_contiguous_recompute_blocks=counts))


def test_retaining_all_trunk_activations_does_not_require_full_recompute():
    validate_contiguous_config(
        config(
            loop_contiguous_recompute_blocks=[0] * 4,
            recompute_granularity=None,
            recompute_method=None,
        )
    )


def test_coda_cut_respects_selector_groups():
    with pytest.raises(ValueError, match="selector group boundary"):
        contiguous_stages(config(loop_contiguous_coda_prefix_blocks=3))


def test_partial_trunk_recompute_independent_of_mtp():
    validate_contiguous_config(
        config(
            loop_contiguous_recompute_blocks=[0, 5, 8, 0],
            recompute_granularity=None,
            recompute_method=None,
        )
    )
    with pytest.raises(ValueError, match="stride must be positive"):
        validate_contiguous_config(config(loop_contiguous_checkpoint_stride=0))
