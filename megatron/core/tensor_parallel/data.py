# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.

import torch

from megatron.core.utils import get_tensor_model_parallel_group_if_none

_MAX_DATA_DIM = 5


def _check_data_types(keys, data, target_dtype):
    """Check that all the keys have the same target data type."""
    for key in keys:
        assert (
            data[key].dtype == target_dtype
        ), '{} has data type {} which ' 'is different than {}'.format(
            key, data[key].dtype, target_dtype
        )


def _get_broadcast_device(tp_group):
    """Return the device matching the process group backend."""
    if torch.distributed.get_backend(tp_group) == "gloo":
        return torch.device("cpu")
    return torch.device("cuda", torch.cuda.current_device())


def _build_key_size_numel_dictionaries(keys, data, tp_group=None):
    """Build the size on rank 0 and broadcast."""
    tp_group = get_tensor_model_parallel_group_if_none(tp_group)
    max_dim = _MAX_DATA_DIM
    slot_stride = max_dim + 1
    sizes = [0 for _ in range(slot_stride) for _ in keys]

    # Pack [ndim, d0, d1, ...] per key on rank zero so 0-sized and full-rank shapes
    # are encoded unambiguously without relying on a > 0 sentinel.
    if tp_group.rank() == 0:
        offset = 0
        for key in keys:
            assert data[key].dim() <= max_dim, 'you should increase MAX_DATA_DIM'
            size = data[key].size()
            sizes[offset] = len(size)
            for i, s in enumerate(size):
                sizes[offset + 1 + i] = s
            offset += slot_stride

    # Move to backend device and broadcast.
    device = _get_broadcast_device(tp_group)
    sizes_tensor = torch.tensor(sizes, dtype=torch.long, device=device)
    group_ranks = torch.distributed.get_process_group_ranks(group=tp_group)
    torch.distributed.broadcast(sizes_tensor, group_ranks[0], group=tp_group)

    # Move back to cpu and unpack.
    sizes_cpu = sizes_tensor.cpu()
    key_size = {}
    key_numel = {}
    total_numel = 0
    offset = 0
    for key in keys:
        ndim = int(sizes_cpu[offset].item())
        size = sizes_cpu[offset + 1 : offset + 1 + ndim].tolist()
        numel = 1
        for dim_size in size:
            numel *= dim_size
        key_size[key] = size
        key_numel[key] = numel
        total_numel += numel
        offset += slot_stride

    return key_size, key_numel, total_numel


def broadcast_data(keys, data, datatype, tp_group=None):
    """Broadcast data from rank zero of each model parallel group to the
    members of the same model parallel group.

    Args:
        keys: list of keys in the data disctionary to be broadcasted
        data: data dictionary of string keys and cpu tensor values.
        datatype: torch data type of all tensors in data associated
                  with keys.
        tp_group: the tensor model parallel group to broadcast to.
    """
    tp_group = get_tensor_model_parallel_group_if_none(tp_group)
    if not keys:
        return {}
    device = _get_broadcast_device(tp_group)
    # Build (key, size) and (key, number of elements) dictionaries along
    # with the total number of elements on all ranks. The metadata and payload
    # broadcasts must use the same group and source rank.
    key_size, key_numel, total_numel = _build_key_size_numel_dictionaries(
        keys, data, tp_group=tp_group
    )
    # Pack on rank zero.
    if tp_group.rank() == 0:
        # Check that all keys have the same data type.
        _check_data_types(keys, data, datatype)
        # Flatten the data associated with the keys
        flatten_data = torch.cat(
            [data[key].to(device=device).contiguous().view(-1) for key in keys], dim=0
        )
    else:
        flatten_data = torch.empty(total_numel, device=device, dtype=datatype)

    # Broadcast
    group_ranks = torch.distributed.get_process_group_ranks(group=tp_group)
    if total_numel > 0:
        torch.distributed.broadcast(flatten_data, group_ranks[0], group=tp_group)

    # Unpack
    output = {}
    offset = 0
    for key in keys:
        size = key_size[key]
        numel = key_numel[key]
        output[key] = flatten_data.narrow(0, offset, numel).view(size)
        offset += numel

    return output
