# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.

"""
Linear cross entropy without the logits of every token at once, in plain PyTorch, so it runs on
any GPU. The entry points take and return what fused_linear_cross_entropy's dispatcher expects of
a backend.

A tile of tokens is projected on this rank's shard of the vocabulary at a time; the shards'
statistics are combined over the TP group. The backward projects again a slice of the shard at a
time, over every token: each row of the weight's gradient comes from one GEMM, and the hidden's
gradient is summed in fp32. Besides that fp32 gradient, the largest buffer is one tile of fp32
logits.
"""

import os
import typing

import torch
import torch.distributed as dist

from megatron.core.fusions.linear_cross_entropy import utils
from megatron.core.tensor_parallel.utils import VocabUtility
from megatron.core.utils import is_torch_min_version

# Elements of one tile of fp32 logits: in the forward, tokens x this rank's whole vocabulary
# shard; in the backward, every token x a slice of the shard.
_TILE_ELEMENTS = int(os.environ.get("LCE_GENERIC_TILE_ELEMENTS", 1 << 28))

# From torch 2.8, torch.mm writes the product of bf16 or fp16 operands to fp32 directly.
_MM_HAS_OUT_DTYPE = is_torch_min_version("2.8.0")


def _tiles(length: int, row_elements: int) -> typing.Iterator[slice]:
    rows = max(1, _TILE_ELEMENTS // max(1, row_elements))
    for start in range(0, length, rows):
        yield slice(start, min(start + rows, length))


def _matmul_fp32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if _MM_HAS_OUT_DTYPE and a.dtype in (torch.float16, torch.bfloat16):
        return torch.mm(a, b, out_dtype=torch.float32)
    # Older torch rounds the product to the operands' dtype first.
    return torch.mm(a, b).float()


def _local_labels(
    labels: torch.Tensor, vocab_size: int, tp_rank: int, tp_world_size: int, ignore_index: int
) -> typing.Tuple[torch.Tensor, torch.Tensor]:
    """The label's column in this rank's shard, and whether the shard holds it."""
    vocab_start, vocab_end = VocabUtility.vocab_range_from_per_partition_vocab_size(
        vocab_size, tp_rank, tp_world_size
    )
    owned = (labels != ignore_index) & (labels >= vocab_start) & (labels < vocab_end)
    return (labels - vocab_start).clamp(0, vocab_size - 1), owned


def forward(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    tp_group: typing.Optional[dist.ProcessGroup] = None,
    reduction: typing.Literal["none", "sum", "mean"] = "mean",
    ignore_index: int = -100,
    sequence_parallel: bool = False,
) -> typing.Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int, torch.Tensor]:
    """
    forward host function
    """
    tp_rank = 0 if tp_group is None else dist.get_rank(tp_group)
    tp_world_size = 1 if tp_group is None else dist.get_world_size(tp_group)
    in_tp_mode = (tp_group is not None) and (tp_world_size > 1)
    reduction_kind = utils.str_to_reduction_enum(reduction)

    assert hidden.dim() in (2, 3) and weight.dim() == 2 and labels.dim() == hidden.dim() - 1
    assert hidden.shape[-1] == weight.shape[1]

    global_hidden = hidden
    if in_tp_mode and sequence_parallel:
        global_hidden = torch.empty(
            (hidden.shape[0] * tp_world_size, *hidden.shape[1:]),
            dtype=hidden.dtype,
            device=hidden.device,
        )
        dist.all_gather_into_tensor(global_hidden, hidden.contiguous(), group=tp_group)

    hidden_view = global_hidden.reshape(-1, global_hidden.shape[-1])
    labels_view = labels.reshape(-1)
    num_tokens, vocab_size = hidden_view.shape[0], weight.shape[0]
    assert labels_view.shape[0] == num_tokens

    valid = labels_view != ignore_index
    num_valid_tokens = valid.sum()
    local, owned = _local_labels(labels_view, vocab_size, tp_rank, tp_world_size, ignore_index)

    # log of the summed exponentials over the whole vocabulary, and the label's logit
    log_sum_exp = torch.empty((num_tokens,), device=hidden.device, dtype=torch.float32)
    label_logit = torch.empty_like(log_sum_exp)
    with torch.no_grad():
        for tile in _tiles(num_tokens, vocab_size):
            logits = torch.matmul(hidden_view[tile], weight.t()).float()
            # row 0: this shard's log-sum-exp
            # row 1: the label's logit, on the rank whose shard holds it
            stats = torch.stack(
                [
                    torch.logsumexp(logits, dim=-1),
                    torch.where(
                        owned[tile],
                        logits.gather(-1, local[tile, None])[:, 0],
                        logits.new_zeros(()),
                    ),
                ]
            )
            if in_tp_mode:
                shards = torch.empty(
                    (tp_world_size, *stats.shape), device=stats.device, dtype=stats.dtype
                )
                dist.all_gather_into_tensor(shards, stats, group=tp_group)
                log_sum_exp[tile] = torch.logsumexp(shards[:, 0], dim=0)
                label_logit[tile] = shards[:, 1].sum(dim=0)
            else:
                log_sum_exp[tile], label_logit[tile] = stats[0], stats[1]

    loss = torch.where(valid, log_sum_exp - label_logit, log_sum_exp.new_zeros(()))
    if reduction_kind == utils.EntropyReductionEnum.kSum:
        loss = loss.sum()
    elif reduction_kind == utils.EntropyReductionEnum.kMean:
        loss = loss.sum() / num_valid_tokens.clamp(min=1)

    # The dispatcher hands a backend's running maximum and accumulator to its backward. Here the
    # log-sum-exp stands in for the maximum, and no accumulator is needed.
    return (
        loss,
        log_sum_exp,
        log_sum_exp.new_empty((0,)),
        num_valid_tokens,
        tp_rank,
        tp_world_size,
        global_hidden,
    )


def backward(
    dlogprobs: torch.Tensor,
    global_hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    maximum: torch.Tensor,
    accu: torch.Tensor,
    num_valid_tokens: torch.Tensor,
    reduction: typing.Literal["none", "sum", "mean"] = "mean",
    ignore_index: int = -100,
    tp_group: typing.Optional[dist.ProcessGroup] = None,
    tp_rank: int = 0,
    tp_world_size: int = 1,
    sequence_parallel: bool = False,
) -> typing.Tuple[torch.Tensor, torch.Tensor]:
    """
    backward host function
    """
    in_tp_mode = (tp_group is not None) and (tp_world_size > 1)
    reduction_kind = utils.str_to_reduction_enum(reduction)
    log_sum_exp = maximum

    hidden_view = global_hidden.reshape(-1, global_hidden.shape[-1])
    labels_view = labels.reshape(-1)
    num_tokens, vocab_size = hidden_view.shape[0], weight.shape[0]

    # the loss' gradient of each token
    valid = labels_view != ignore_index
    scale = dlogprobs.reshape(-1).float().expand(num_tokens)
    if reduction_kind == utils.EntropyReductionEnum.kMean:
        scale = scale / num_valid_tokens.clamp(min=1)
    scale = torch.where(valid, scale, scale.new_zeros(()))
    local, owned = _local_labels(labels_view, vocab_size, tp_rank, tp_world_size, ignore_index)

    # A slice of the shard's vocabulary at a time, over every token: the weight's gradient for the
    # slice is one GEMM over all tokens, never a sum of rounded partial ones.
    hidden_size = hidden_view.shape[1]
    d_hidden = torch.zeros(hidden_view.shape, device=hidden_view.device, dtype=torch.float32)
    d_weight = torch.empty(weight.shape, device=weight.device, dtype=weight.dtype)
    for columns in _tiles(vocab_size, num_tokens):
        width = columns.stop - columns.start
        # softmax over the whole vocabulary, less one at the label, times the token's gradient
        d_logits = torch.matmul(hidden_view, weight[columns].t()).float()
        d_logits.sub_(log_sum_exp[:, None]).exp_()
        label = local - columns.start
        in_slice = owned & (label >= 0) & (label < width)
        d_logits.scatter_add_(-1, label.clamp(0, width - 1)[:, None], -in_slice[:, None].float())
        d_logits = d_logits.mul_(scale[:, None]).to(weight.dtype)
        # rows of tokens at a time, so the fp32 product is never larger than one tile
        for rows in _tiles(num_tokens, hidden_size):
            d_hidden[rows].add_(_matmul_fp32(d_logits[rows], weight[columns]))
        torch.mm(d_logits.t(), hidden_view, out=d_weight[columns])
    d_hidden = d_hidden.view_as(global_hidden)

    if in_tp_mode:
        dist.all_reduce(d_hidden, op=dist.ReduceOp.SUM, group=tp_group)
        if sequence_parallel:
            local_tokens = global_hidden.shape[0] // tp_world_size
            d_hidden = d_hidden[tp_rank * local_tokens : (tp_rank + 1) * local_tokens].clone()

    return d_hidden.type_as(global_hidden), d_weight
