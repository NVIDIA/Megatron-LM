# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Full-iteration replay of fixed-size, aligned DeepSeek-V4.1 packs."""

from collections.abc import Iterator
from functools import partial
from typing import Callable

import torch

from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.utils import get_attr_wrapped_model
from megatron.training.forward_steps.llm_step import masked_next_token_loss
from megatron.training.global_vars import get_run_config


def packed_forward_step(
    data_iterator: Iterator, model: torch.nn.Module, return_schedule_plan: bool = False
) -> tuple[torch.Tensor, Callable]:
    """Run one fixed-shape pack from the DP-balanced scheduler under ``pretrain``.

    The generic scheduler batch adapter reads CUDA offsets on the host to
    choose padding and slice sizes. Here PP and TP are one, every CP rank
    receives the same pack, and the input shape determines the slice. Boundaries
    stay on device and may move between replays. The producer must supply the
    same physical token count and offset count on every replay, with starts
    aligned to the compression ratios and candidate blocks.
    """
    config = get_run_config().model.transformer
    if return_schedule_plan or config.sequence_packing_scheduler != "dp_balanced":
        raise ValueError("Use packed_forward_step with the DP-balanced V4.1 packing scheduler.")
    groups = get_attr_wrapped_model(model, "pg_collection", allow_none=False)
    if groups.tp.size() != 1 or groups.pp.size() != 1:
        raise ValueError("DeepSeek-V4.1 packed graph replay needs TP1 and PP1.")

    batch = next(data_iterator)
    bounds, logical = batch["cu_seqlens_padded"], batch["cu_seqlens"]
    length = config.max_seqlen_per_dp_cp_rank
    total = length * groups.cp.size()
    if (
        batch["tokens"].numel() != total
        or bounds.shape != logical.shape
        or bounds.ndim != 1
        or bounds.numel() < 2
    ):
        raise ValueError("V4.1 graph replay requires a complete fixed-size pack.")
    first = groups.cp.rank() * length
    positions = first + torch.arange(length, device=bounds.device)
    documents = torch.bucketize(positions, bounds[1:], right=True)
    ends = bounds[:-1] + logical.diff()
    padding = positions >= ends[documents.clamp_max(ends.numel() - 1)]

    def local(name: str) -> torch.Tensor:
        return batch[name].narrow(0, first, length).masked_fill(padding, 0).unsqueeze(0)

    params = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=logical,
        cu_seqlens_kv=logical,
        cu_seqlens_q_padded=bounds,
        cu_seqlens_kv_padded=bounds,
        max_seqlen_q=total,
        max_seqlen_kv=total,
        cp_partition_mode="contiguous",
        cp_group=groups.cp,
        pad_between_seqs=True,
    )
    mask = local("loss_mask")
    output = model(
        input_ids=local("tokens"),
        position_ids=local("position_ids"),
        attention_mask=None,
        labels=local("labels"),
        loss_mask=mask,
        packed_seq_params=params,
        padding_mask=padding.unsqueeze(0),
    )
    return output, partial(masked_next_token_loss, mask)
