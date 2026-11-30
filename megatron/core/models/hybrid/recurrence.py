# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Layer-independent parsing and execution order for depth recurrence."""

from typing import Iterator


def parse_recurrence_pattern(pattern: str) -> tuple[str, tuple[tuple[int, int], ...]]:
    """Remove loop boundaries and return half-open physical layer ranges.

    In ``prefix:body1:body2:...:suffix``, each interior section is a separate,
    non-empty recurrent region. Prefix and suffix may be empty. All regions use
    the same loop count. Ranges refer to unique layers, never to expanded depth.
    """
    if ":" not in pattern:
        return pattern, ()
    if "|" in pattern:
        raise ValueError("Hybrid recurrence does not support pipeline ('|') boundaries")
    parts = pattern.split(":")
    if len(parts) < 3 or any(not body for body in parts[1:-1]):
        raise ValueError(
            "Hybrid recurrence requires non-empty interior regions: prefix:body1:...:suffix"
        )
    ranges = []
    offset = len(parts[0])
    for body in parts[1:-1]:
        end = offset + len(body)
        ranges.append((offset, end))
        offset = end
    return "".join(parts), tuple(ranges)


def validate_loop_count(n_loops: int, name: str = "n_loops") -> None:
    """Require a positive loop count, excluding Python's boolean integer subtype."""
    if isinstance(n_loops, bool) or not isinstance(n_loops, int) or n_loops < 1:
        raise ValueError(f"{name} must be a positive integer")


def recurrent_layer_indices(
    num_layers: int, ranges: tuple[tuple[int, int], ...], n_loops: int
) -> Iterator[int]:
    """Repeat each region in order with one shared count and no duplicated modules."""
    validate_loop_count(n_loops)
    previous_end = 0
    for start, end in ranges:
        if not previous_end <= start < end <= num_layers:
            raise ValueError("Recurrent layer ranges must be non-empty, ordered, and in bounds")
        yield from range(previous_end, start)
        for _ in range(n_loops):
            yield from range(start, end)
        previous_end = end
    yield from range(previous_end, num_layers)


def validate_recurrence_config(config) -> None:
    """Reject execution modes that need a recurrence-aware schedule or per-call state.

    These restrictions apply only to marked recurrent stacks. Ordinary HybridModel
    configurations retain their existing behavior.
    """
    unsupported = {
        "pipeline parallelism": config.pipeline_model_parallel_size != 1
        or config.virtual_pipeline_model_parallel_size is not None
        or config.pipeline_model_parallel_layout is not None,
        "context parallelism": config.context_parallel_size != 1 or config.dynamic_context_parallel,
        "activation recomputation": config.recompute_granularity is not None,
        "CUDA graphs": config.cuda_graph_impl != "none",
        "FP8/FP4 quantization": bool(config.fp8 or config.fp4 or config.quant_recipe),
        "shortcut MoE": config.moe_shortcut_connection,
        "expert communication overlap": config.overlap_moe_expert_parallel_comm,
        "activation offloading": config.cpu_offloading
        or config.fine_grained_activation_offloading
        or config.moe_paged_stash,
        "delayed weight gradients": config.delay_wgrad_compute,
        "weight rematerialization": config.gtp_weight_remat_size != 1
        or config.expert_gtp_weight_remat_size != 1,
    }
    for feature, enabled in unsupported.items():
        if enabled:
            raise ValueError(f"Hybrid recurrence does not yet support {feature}")
