# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.

"""
Linear cross entropy without the logits of every token at once, in plain PyTorch, for the GPUs
the Blackwell kernels do not cover. The entry points take and return what the Blackwell ones do.

A tile of tokens is projected on this rank's shard of the vocabulary at a time; the shards'
statistics are combined over the TP group. The backward projects each tile again. The largest
buffer is one tile of fp32 logits.
"""

import os
import typing

import torch
import torch.distributed as dist

# fp32 logits of one tile: tokens x this rank's vocabulary shard.
_TILE_ELEMENTS = int(os.environ.get("LCE_GENERIC_TILE_ELEMENTS", 1 << 28))


def _tiles(num_tokens: int, vocab_size: int) -> typing.Iterator[slice]:
    tile = max(1, _TILE_ELEMENTS // vocab_size)
    for start in range(0, num_tokens, tile):
        yield slice(start, min(start + tile, num_tokens))


def _in_tp_mode(tp_group: typing.Optional[dist.ProcessGroup], tp_world_size: int) -> bool:
    return tp_group is not None and tp_world_size > 1


def _local_labels(
    labels: torch.Tensor, vocab_size: int, tp_rank: int, ignore_index: int
) -> typing.Tuple[torch.Tensor, torch.Tensor]:
    """The label's column in this rank's shard, and whether the shard holds it."""
    local = labels - tp_rank * vocab_size
    owned = (labels != ignore_index) & (local >= 0) & (local < vocab_size)
    return local.clamp(0, vocab_size - 1), owned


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
    in_tp_mode = _in_tp_mode(tp_group, tp_world_size)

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
    local, owned = _local_labels(labels_view, vocab_size, tp_rank, ignore_index)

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
    if reduction == "sum":
        loss = loss.sum()
    elif reduction == "mean":
        loss = loss.sum() / num_valid_tokens.clamp(min=1)

    # The backward reads the log-sum-exp where the Blackwell kernels read their running maximum; the
    # accumulator has no use here.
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
    in_tp_mode = _in_tp_mode(tp_group, tp_world_size)
    log_sum_exp = maximum

    hidden_view = global_hidden.reshape(-1, global_hidden.shape[-1])
    labels_view = labels.reshape(-1)
    num_tokens, vocab_size = hidden_view.shape[0], weight.shape[0]

    # the loss' gradient of each token
    valid = labels_view != ignore_index
    scale = dlogprobs.reshape(-1).float().expand(num_tokens)
    if reduction == "mean":
        scale = scale / num_valid_tokens.clamp(min=1)
    scale = torch.where(valid, scale, scale.new_zeros(()))
    local, owned = _local_labels(labels_view, vocab_size, tp_rank, ignore_index)

    d_hidden = torch.empty(hidden_view.shape, device=hidden_view.device, dtype=torch.float32)
    d_weight = torch.zeros_like(weight)
    for tile in _tiles(num_tokens, vocab_size):
        logits = torch.matmul(hidden_view[tile], weight.t()).float()
        # softmax over the whole vocabulary, less one at the label, times the token's gradient
        d_logits = torch.exp(logits - log_sum_exp[tile, None])
        d_logits.scatter_add_(-1, local[tile, None], -owned[tile, None].float())
        d_logits.mul_(scale[tile, None])
        d_logits = d_logits.to(weight.dtype)
        d_hidden[tile] = torch.matmul(d_logits, weight).float()
        d_weight.addmm_(d_logits.t(), hidden_view[tile].to(weight.dtype))
    d_hidden = d_hidden.view_as(global_hidden)

    if in_tp_mode:
        dist.all_reduce(d_hidden, op=dist.ReduceOp.SUM, group=tp_group)
        if sequence_parallel:
            local_tokens = global_hidden.shape[0] // tp_world_size
            d_hidden = d_hidden[tp_rank * local_tokens : (tp_rank + 1) * local_tokens].clone()

    return d_hidden.type_as(global_hidden), d_weight
