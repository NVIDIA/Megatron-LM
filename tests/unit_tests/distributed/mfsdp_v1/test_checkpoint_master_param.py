# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.multiprocessing as mp
from torch.distributed.tensor import init_device_mesh

from megatron.core import parallel_state
from megatron.core.distributed.fsdp.src.megatron_fsdp.utils import FSDPDistributedIndex
from megatron.core.transformer import fsdp_dtensor_checkpoint as checkpoint


def _restore_tp_shard(rank, rendezvous, source_path, layout):
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=2)
    try:
        parallel_state.initialize_model_parallel(tensor_model_parallel_size=2)
        mesh = init_device_mesh("cuda", (1, 2), mesh_dim_names=("dp", "tp"))
        model = torch.nn.Module()
        model.config = SimpleNamespace()
        model.layer = torch.nn.Module()
        projection = torch.nn.Linear(1, 4, bias=False)
        if layout == "swiglu":
            model.layer.mlp = torch.nn.Module()
            model.layer.mlp.linear_fc1 = projection
            key = "layer.mlp.linear_fc1.weight"
            handler = checkpoint.handle_swiglu_in_state_dict
        else:
            model.layer.attention = torch.nn.Module()
            model.layer.attention.linear_qkv_down_proj = projection
            model.layer.attention.config = SimpleNamespace(
                q_lora_rank=4, kv_lora_rank=2, qk_pos_emb_head_dim=2
            )
            key = "layer.attention.linear_qkv_down_proj.weight"
            handler = checkpoint.handle_mla_down_proj_in_state_dict

        param = projection.weight
        param.tensor_model_parallel = True
        param.partition_dim = 0
        param.megatron_fsdp_slice = slice(0, 4)
        param.partition_stride = 1
        dist_index = FSDPDistributedIndex(mesh, dp_shard_dim="dp", tp_dim="tp")
        param.megatron_fsdp_dist_index = dist_index
        master = torch.full((4, 1), -1.0)
        master_dtensor = checkpoint.make_fsdp_dtensor(
            master, param, dist_index, preserve_local_device=True
        )
        _, restore_state = handler(model, {}, {"state": {key: {"master_param": master_dtensor}}})
        dcp.load(restore_state, checkpoint_id=source_path)
        expected = torch.tensor([0, 1, 4, 5], dtype=torch.float32).reshape(4, 1) + 2 * rank
        torch.testing.assert_close(master, expected, rtol=0, atol=0)
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


@pytest.mark.skipif(
    torch.cuda.device_count() < 2 or int(os.getenv("WORLD_SIZE", "1")) > 1,
    reason="Run directly with pytest and two visible GPUs; this test launches its own ranks",
)
@pytest.mark.parametrize("layout", ["swiglu", "mla"])
def test_checkpoint_master_param_tp_reshard(tmp_path, layout):
    source_path = tmp_path / "tp1"
    master = torch.arange(8, dtype=torch.float32).reshape(8, 1)
    if layout == "swiglu":
        keys = ("layer.mlp.linear_fc1.weight_w", "layer.mlp.linear_fc1.weight_v")
    else:
        keys = (
            "layer.attention.linear_q_down_proj.weight",
            "layer.attention.linear_kv_down_proj.weight",
        )
    dcp.save(
        {"state": {key: {"master_param": section} for key, section in zip(keys, master.chunk(2))}},
        checkpoint_id=source_path,
        no_dist=True,
    )
    mp.spawn(
        _restore_tp_shard,
        args=((tmp_path / "gloo").as_uri(), source_path, layout),
        nprocs=2,
    )
