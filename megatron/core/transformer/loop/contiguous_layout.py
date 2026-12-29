# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Logical sublayer ownership in a contiguous, fixed two-pass GLM pipeline."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ContiguousGLMStage:
    """All offsets and sizes count sublayers in the unique model."""

    offset: int
    size: int
    core_size: int = 0
    core_pass: int | None = None


def contiguous_stages(config):
    """The PP1 and PP2 core slices refer to the same logical weight keys."""
    pre = config.loop_prelude_sublayers
    coda = config.loop_coda_sublayers
    prefix = 2 * config.loop_contiguous_coda_prefix_blocks
    if pre is None or coda is None or not 0 <= prefix < coda:
        raise ValueError("Contiguous GLM needs a valid coda prefix and a nonempty final coda")
    core = config.num_layers - pre - coda
    if pre <= 0 or core <= 0 or any(n % 2 for n in (pre, core, coda)):
        raise ValueError("Contiguous GLM sections must consist of complete DSA/FFN blocks")
    if (
        config.dsa_indexer_topk_freq < 1
        or config.loop_contiguous_coda_prefix_blocks % config.dsa_indexer_topk_freq
    ):
        raise ValueError("Contiguous PP3 must begin at a coda selector group boundary")
    return (
        ContiguousGLMStage(0, pre),
        ContiguousGLMStage(pre, core, core, 0),
        ContiguousGLMStage(pre, core + prefix, core, 1),
        ContiguousGLMStage(pre + core + prefix, coda - prefix),
    )


def validate_contiguous_config(config):
    """Check the topology and activation policy for contiguous Loop stages."""
    if not (
        config.loop_architecture == "huginn"
        and config.experimental_attention_variant == "dsa"
        and config.loop_iterations == 2
        and config.loop_carrier == "gated_residual"
        and config.loop_exit_criterion == "fixed"
        and config.loop_reuse_sparse_kv
        and config.pipeline_model_parallel_size == 4
        and not config.virtual_pipeline_model_parallel_size
        and config.cuda_graph_impl == "none"
    ):
        raise ValueError(
            "Contiguous GLM requires an eager fixed two-pass "
            "PP4 DSA loop with shared KV and indices"
        )
    stages = contiguous_stages(config)
    counts = config.loop_contiguous_recompute_blocks
    if counts is not None and (
        len(counts) != len(stages)
        or any(
            type(n) is not int or not 0 <= 2 * n <= stage.size for n, stage in zip(counts, stages)
        )
    ):
        raise ValueError("Contiguous recompute expects four valid local decoder-block counts")
    if config.loop_contiguous_checkpoint_stride <= 0:
        raise ValueError("Contiguous checkpoint stride must be positive")
