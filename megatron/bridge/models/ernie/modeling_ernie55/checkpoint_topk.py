# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""D-layer selection lifetime for a single ERNIE training forward and its checkpoint replays."""

from copy import copy
from typing import Any

from torch import Tensor, nn

_SELECTIONS = "_ernie55_checkpoint_selections"


def prepare_checkpoint_topk(kwargs: dict[str, Any]) -> None:
    """Attach private replay state to this call's packed metadata.

    HybridStack closes over packed metadata in each checkpoint. The decoder and
    MTP layers share weights but have distinct attention modules. Key by module
    so each replay reads its own selection, including out-of-order backwards.
    Shallow copies retain device tensors, process groups and the prepared CP route.
    The caller can reuse the input metadata for another in-flight microbatch.
    """
    selections: dict[nn.Module, tuple[Tensor, Tensor, Tensor]] = {}
    copies = {}

    def bind(params):
        if params is None or params.qkv_format != "thd":
            return params
        if id(params) not in copies:
            local = copy(params)
            setattr(local, _SELECTIONS, selections)
            copies[id(params)] = local
        return copies[id(params)]

    if kwargs.get("packed_seq_params") is not None:
        kwargs["packed_seq_params"] = bind(kwargs["packed_seq_params"])
    batch = kwargs.get("cp_batch")
    if batch is not None:
        local_batch = copy(batch)
        local_batch.packed_seq_params_by_layout = {
            layout: bind(params) for layout, params in batch.packed_seq_params_by_layout.items()
        }
        kwargs["cp_batch"] = local_batch


def checkpoint_selections(params):
    """Return this forward's D-layer selections, if reuse was enabled."""
    return getattr(params, _SELECTIONS, None)
