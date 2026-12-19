# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Shared-prefix packed batches (docs/developer/shared_prefix.md). The names below are the
public classes and functions of `megatron.core.shared_prefix.plan`."""

from megatron.core.shared_prefix.plan import (
    SharedPrefixFork,
    SharedPrefixForks,
    SharedPrefixPlan,
    SharedPrefixRankMajorRows,
    capturing_cuda_graph,
    check_shared_prefix_model_call,
    check_shared_prefix_rows,
    check_shared_prefix_stack_call,
    check_shared_prefix_support,
    ensure_shared_prefix_support,
    find_shared_prefixes,
    get_rank_major_rows,
    get_shared_prefix_plan,
)

__all__ = [
    "SharedPrefixFork",
    "SharedPrefixForks",
    "SharedPrefixPlan",
    "SharedPrefixRankMajorRows",
    "capturing_cuda_graph",
    "check_shared_prefix_model_call",
    "check_shared_prefix_rows",
    "check_shared_prefix_stack_call",
    "check_shared_prefix_support",
    "ensure_shared_prefix_support",
    "find_shared_prefixes",
    "get_rank_major_rows",
    "get_shared_prefix_plan",
]
