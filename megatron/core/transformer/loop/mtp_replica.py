# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Synchronize the two copies of the repeated MTP layer on corresponding EP/CP lanes."""

import torch
import torch.distributed as dist

from megatron.core.dist_checkpointing.dict_utils import nested_values
from megatron.core.dist_checkpointing.mapping import ShardedBase
from megatron.core.fp8_utils import get_grouped_tensor_members, is_float8tensor, is_grouped_tensor
from megatron.core.transformer.loop.ring_selector_p2p import get_ring_pair


def _weight_storage(tensor):
    if is_grouped_tensor(tensor):
        for member in get_grouped_tensor_members(tensor, create_if_missing=True):
            yield from _weight_storage(member)
    elif is_float8tensor(tensor):
        # Include both quantized directions and their scales.
        yield from (v for v in tensor.get_metadata().values() if isinstance(v, torch.Tensor))
    else:
        yield tensor


class MTPPipelineReplica:
    """A pair of ranks on the same pipeline lane, one producer and one consumer."""

    @torch.no_grad()
    def __init__(self, mtp, pp_group):
        pair = [dist.get_global_rank(pp_group, pp_group.size() - i) for i in (2, 1)]
        self.group = get_ring_pair(pp_group, pp_group.size() - 2)
        self.secondary = pp_group.rank() == pp_group.size() - 1
        device = "cuda" if dist.get_backend(self.group) == "nccl" else "cpu"
        for param in mtp.parameters():
            param.pipeline_shared_mtp = True
            if self.secondary:
                param.shared = True
                param.mtp_pipeline_replica = True
            tensors = list(_weight_storage(param))
            get_master = getattr(param, "get_high_precision_init_val", None)
            master = get_master() if get_master is not None else None
            if master is not None:
                tensors.extend(master if isinstance(master, (tuple, list)) else [master])
            for tensor in tensors:
                block = tensor.detach().to(device).contiguous()
                dist.broadcast(block, src=pair[0], group=self.group)
                if block.data_ptr() != tensor.data_ptr():
                    tensor.copy_(block)

    @torch.no_grad()
    def sum_gradients(self, mtp):
        # Gradients here are native DP all-reduces. The final pairwise sum puts the
        # same bits on both stages, including on different LayerWise Muon owners.
        """Reduce draft gradients over the two physical owners."""
        grads_by_type = {}
        for param in mtp.parameters():
            if param.requires_grad:
                grad = getattr(param, "main_grad", None)
                if grad is None:
                    grad = param.grad
                if grad is None:
                    grad = param.grad = torch.zeros_like(param)
                grads_by_type.setdefault((grad.dtype, grad.device), []).append(grad)
        for grads in grads_by_type.values():
            with dist._coalescing_manager(group=self.group):
                for grad in grads:
                    dist.all_reduce(grad, group=self.group)
        for module in mtp.modules():
            counts = getattr(module, "local_tokens_per_expert", None)
            if counts is not None and getattr(module, "expert_bias", None) is not None:
                dist.all_reduce(counts, group=self.group)


def mark_pipeline_checkpoint_replica(state_dict):
    """Retain serial keys and mark a second pipeline copy as a non-owning replica."""
    for entry in nested_values(state_dict):
        if isinstance(entry, ShardedBase):
            replica = entry.replica_id
            entry.replica_id = (
                (replica[0] + 1, *replica[1:]) if isinstance(replica, tuple) else replica + 1
            )
