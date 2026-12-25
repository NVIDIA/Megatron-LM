# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.

from typing import TYPE_CHECKING, List, Sequence

import torch

from megatron.core.utils import (
    divide,
    get_pg_rank,
    get_pg_size,
    get_tensor_model_parallel_group_if_none,
    is_torch_min_version,
)

if TYPE_CHECKING:
    from megatron.core.process_groups_config import ProcessGroupCollection

try:
    if is_torch_min_version("1.13.0"):
        dist_all_gather_func = torch.distributed.all_gather_into_tensor
    else:
        dist_all_gather_func = torch.distributed._all_gather_base
except Exception:
    dist_all_gather_func = torch.distributed._all_gather_base


def tp_partition_dim(p: torch.Tensor) -> int | None:
    """Return the dimension split across TP ranks, or None for a replicated parameter.

    Transformer Engine can set ``partition_dim=0`` on replicated weights, so the
    dimension is meaningful only when ``tensor_model_parallel`` is set.
    """
    if not getattr(p, "tensor_model_parallel", False):
        return None
    dim = getattr(p, "partition_dim", None)
    return int(dim) if dim is not None and dim >= 0 else None


def is_expert_parameter(param: torch.Tensor) -> bool:
    """Use the expert topology before and after the optimizer sets the expert_tp tag."""
    return bool(getattr(param, "expert_tp", False) or not getattr(param, "allreduce", True))


def get_parameter_shard_groups(
    param: torch.Tensor, pg_collection: "ProcessGroupCollection"
) -> tuple[torch.distributed.ProcessGroup | None, torch.distributed.ProcessGroup | None]:
    """Return the TP and GTP-remat groups that shard the parameter, None for replicated axes."""
    if pg_collection is None:
        raise ValueError("Parameter sharding requires an explicit ProcessGroupCollection")
    is_expert = is_expert_parameter(param)
    tp_group = gtp_group = None
    if tp_partition_dim(param) is not None:
        tp_group = pg_collection.expt_tp if is_expert else pg_collection.tp
        if tp_group is None:
            raise RuntimeError("Missing TP group for a tensor-parallel parameter")
    if getattr(param, "is_gtp_weight_remat", False):
        gtp_group = pg_collection.expt_gtp_remat if is_expert else pg_collection.gtp_remat
        if gtp_group is None:
            raise RuntimeError("Missing GTP-remat group for a GTP-sharded parameter")
    return tp_group, gtp_group


def logical_matrix_rows(param: torch.Tensor, pg_collection: "ProcessGroupCollection") -> int:
    """Return the number of non-padding rows in this rank's matrix shard."""
    _, gtp_group = get_parameter_shard_groups(param, pg_collection)
    return _unpadded_rows(param, gtp_group)


def _unpadded_rows(param: torch.Tensor, gtp_group: torch.distributed.ProcessGroup | None) -> int:
    rows = param.shape[0]
    if gtp_group is None:
        return rows
    logical_rows = rows * get_pg_size(gtp_group) - getattr(param, "pad_length", 0)
    return max(0, min(rows, logical_rows - get_pg_rank(gtp_group) * rows))


def logical_frobenius_norm(
    tensor: torch.Tensor, param: torch.Tensor, pg_collection: "ProcessGroupCollection"
) -> torch.Tensor:
    """Compute the FP32 Frobenius norm of a tensor with the same shard layout as param."""
    return logical_frobenius_inner_product(tensor, tensor, param, pg_collection).sqrt()


def logical_frobenius_inner_product(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    param: torch.Tensor,
    pg_collection: "ProcessGroupCollection",
) -> torch.Tensor:
    """Sum the FP32 inner product over unique shards of param, excluding GTP padding."""
    tp_group, gtp_group = get_parameter_shard_groups(param, pg_collection)
    rows = _unpadded_rows(param, gtp_group)
    inner_product = (lhs[:rows].float() * rhs[:rows].float()).sum()
    # A group shared by both axes must contribute only once.
    for group in (tp_group, gtp_group if gtp_group is not tp_group else None):
        if get_pg_size(group) <= 1:
            continue
        reduction_input = inner_product
        if inner_product.device.type == "cpu" and torch.distributed.get_backend(group) == "nccl":
            reduction_input = inner_product.to(
                device=torch.device("cuda", torch.cuda.current_device())
            )
        torch.distributed.all_reduce(
            reduction_input, op=torch.distributed.ReduceOp.SUM, group=group
        )
        inner_product = reduction_input.to(device=lhs.device)
    return inner_product


def split_tensor_along_last_dim(
    tensor: torch.Tensor, num_partitions: int, contiguous_split_chunks: bool = False
) -> List[torch.Tensor]:
    """Split a tensor along its last dimension.

    Args:
        tensor: input tensor.
        num_partitions: number of partitions to split the tensor
        contiguous_split_chunks: If True, make each chunk contiguous
                                 in memory.

    Returns:
        A list of Tensors
    """
    # Get the size and dimension.
    last_dim = tensor.dim() - 1
    last_dim_size = divide(tensor.size()[last_dim], num_partitions)
    # Split.
    tensor_list = torch.split(tensor, last_dim_size, dim=last_dim)
    # Note: torch.split does not create contiguous tensors by default.
    if contiguous_split_chunks:
        return tuple(chunk.contiguous() for chunk in tensor_list)

    return tensor_list


def split_tensor_into_1d_equal_chunks(tensor, new_buffer=False, tp_group=None):
    """Break a tensor into equal 1D chunks across tensor parallel ranks.

    Returns a Tensor or View with this rank's portion of the data.

    Args:
        tensor: The tensor to split

    Keyword Args:
        new_buffer (bool): If True, returns a new Tensor.
                           If False, returns a view into the existing Tensor.
                           Default is False

    """
    tp_group = get_tensor_model_parallel_group_if_none(tp_group)
    partition_size = torch.numel(tensor) // tp_group.size()
    start_index = partition_size * tp_group.rank()
    end_index = start_index + partition_size
    if new_buffer:
        data = torch.empty(
            partition_size,
            dtype=tensor.dtype,
            device=torch.cuda.current_device(),
            requires_grad=False,
        )
        data.copy_(tensor.view(-1)[start_index:end_index])
    else:
        data = tensor.view(-1)[start_index:end_index]
    return data


def gather_split_1d_tensor(tensor, tp_group=None):
    """Opposite of split_tensor_into_1d_equal_chunks. Gather values from tensor
    model parallel ranks.

    Returns a new Tensor with the gathered data.

    Args:
        tensor: A Tensor or view of this rank's portion of the data.
    """
    tp_group = get_tensor_model_parallel_group_if_none(tp_group)
    numel_gathered = torch.numel(tensor) * tp_group.size()
    gathered = torch.empty(
        numel_gathered, dtype=tensor.dtype, device=torch.cuda.current_device(), requires_grad=False
    )
    dist_all_gather_func(gathered, tensor, group=tp_group)
    return gathered


class VocabUtility:
    """Split the vocabulary into `world_size` chunks and return the first
    and last index of the vocabulary belonging to the `rank`
    partition: Note that indices in [fist, last)

    """

    @staticmethod
    def vocab_range_from_per_partition_vocab_size(
        per_partition_vocab_size: int, rank, world_size: int
    ) -> Sequence[int]:
        """Vocab range from per partition vocab size."""
        index_f = rank * per_partition_vocab_size
        index_l = index_f + per_partition_vocab_size
        return index_f, index_l

    @staticmethod
    def vocab_range_from_global_vocab_size(
        global_vocab_size: int, rank: int, world_size: int
    ) -> Sequence[int]:
        """Vocab range from global vocab size."""
        per_partition_vocab_size = divide(global_vocab_size, world_size)
        return VocabUtility.vocab_range_from_per_partition_vocab_size(
            per_partition_vocab_size, rank, world_size
        )
