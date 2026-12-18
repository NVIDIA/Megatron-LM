# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Model-side initialization for MuonH and MuonHT."""

import math
from collections.abc import Iterable

import torch

from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.utils import (
    get_parameter_shard_groups,
    is_expert_parameter,
    logical_frobenius_norm,
    logical_matrix_rows,
    tp_partition_dim,
)
from megatron.core.utils import get_pg_rank, get_pg_size


def validate_muon_h_radius(eps: float, radius: float | None) -> None:
    """Validate the shared radius and tolerance before initialization or an optimizer step."""
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"hyperball_eps must be finite and positive, got {eps}")
    if radius is None:
        return
    if not math.isfinite(radius) or radius < eps:
        raise ValueError(
            f"hyperball_radius must be finite and at least hyperball_eps={eps}, got {radius}"
        )


def is_muon_parameter(param: torch.Tensor) -> bool:
    """Return whether a parameter is managed by Muon rather than its scalar fallback."""
    return (
        param.requires_grad
        and getattr(param, "use_muon", True)
        and not getattr(param, "is_embedding_or_output_parameter", False)
        and param.ndim == 2
    )


def _initialize_fan_in_normal(param: torch.Tensor, pg_collection: ProcessGroupCollection) -> None:
    """Sample a logical matrix with variance 1/fan_in using Megatron's RNG streams."""
    from megatron.core.tensor_parallel.layers import _initialize_affine_weight_cpu
    from megatron.core.tensor_parallel.random import (
        get_cuda_rng_tracker,
        get_data_parallel_rng_tracker_name,
        get_expert_parallel_rng_tracker_name,
        get_gtp_remat_rng_tracker_name,
    )

    tp_group, gtp_group = get_parameter_shard_groups(param, pg_collection)
    partition_dim = tp_partition_dim(param)
    tp_size = get_pg_size(tp_group)
    fan_in = param.shape[1] * (tp_size if partition_dim == 1 else 1)
    std = fan_in**-0.5
    gtp_size = get_pg_size(gtp_group)

    if param.device.type == "cpu":
        # Reuse master-matrix sampling and strided TP slicing, so CPU initialization is
        # invariant to TP/GTP partitioning. Slice GTP using the existing parameter's
        # padding metadata, not the current global GTP alignment configuration.
        tp_rows = param.shape[0] * gtp_size - getattr(param, "pad_length", 0)
        output_size = tp_rows * (tp_size if partition_dim == 0 else 1)
        dim = partition_dim if partition_dim in (0, 1) else 0
        tp_weight = torch.empty(tp_rows, param.shape[1], dtype=param.dtype, device="cpu")
        _initialize_affine_weight_cpu(
            tp_weight,
            output_size,
            fan_in,
            tp_rows if dim == 0 else param.shape[1],
            dim,
            lambda weight: torch.nn.init.normal_(weight, mean=0.0, std=std),
            stride=getattr(param, "partition_stride", 1),
            params_dtype=param.dtype,
            rank=get_pg_rank(tp_group) if tp_size > 1 else 0,
            world_size=tp_size,
            skip_set_tensor_parallel_attributes=True,
        )
        row_start = get_pg_rank(gtp_group) * param.shape[0]
        rows = logical_matrix_rows(param, pg_collection)
        param.zero_()
        param[:rows].copy_(tp_weight[row_start : row_start + rows])
    else:
        is_expert = is_expert_parameter(param)
        if gtp_size > 1:
            rng_name = get_gtp_remat_rng_tracker_name(is_expert=is_expert)
        elif is_expert:
            rng_name = get_expert_parallel_rng_tracker_name()
        elif partition_dim is not None:
            rng_name = None
        else:
            rng_name = get_data_parallel_rng_tracker_name()
        tracker = get_cuda_rng_tracker()
        rng_context = tracker.fork() if rng_name is None else tracker.fork(rng_name)
        with rng_context:
            torch.nn.init.normal_(param, mean=0.0, std=std)

    param[logical_matrix_rows(param, pg_collection) :].zero_()


@torch.no_grad()  # type: ignore[misc]
def initialize_muon_h_parameters(
    model_chunks: Iterable[torch.nn.Module],
    pg_collection: ProcessGroupCollection,
    *,
    radius: float | None,
    eps: float,
) -> None:
    """Initialize managed matrices with fan-in Gaussian draws or an explicit radius.

    With radius=None, sample N(0, 1/d_in) using the logical (unsharded) fan-in.
    The optimizer discovers each sampled radius lazily from the initialized/restored
    weights, after mixed-precision copies; no radius tensor is attached to parameters.
    An explicit radius rescales the existing initialization.
    """
    if pg_collection is None:
        raise ValueError("Muon Hyperball requires an explicit ProcessGroupCollection")
    validate_muon_h_radius(eps, radius)

    params_and_norms = []
    seen_params = set()
    for model_chunk in model_chunks:
        for param in model_chunk.parameters():
            if id(param) in seen_params or not is_muon_parameter(param):
                continue
            seen_params.add(id(param))
            if radius is None:
                _initialize_fan_in_normal(param, pg_collection)
            norm = logical_frobenius_norm(param, param, pg_collection)
            if bool((~torch.isfinite(norm) | (norm < eps)).item()):
                raise ValueError(
                    "Muon Hyperball requires all parameters to have finite, non-zero norm"
                )
            params_and_norms.append((param, norm))

    for param, norm in params_and_norms:
        if radius is not None:
            param.mul_(radius / norm)
            param[logical_matrix_rows(param, pg_collection) :].zero_()
        # Megatron can seed master weights from this snapshot after model initialization.
        high_precision_init_val = getattr(param, "_high_precision_init_val", None)
        if high_precision_init_val is not None:
            high_precision_init_val.copy_(param)
