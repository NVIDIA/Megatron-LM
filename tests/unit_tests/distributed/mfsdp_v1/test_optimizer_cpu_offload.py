# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.tensor import DTensor
from torch.testing import assert_close

from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.distributed.fsdp.mcore_adapter_v1 import FullyShardedDataParallelV1
from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
from megatron.core.transformer import TransformerConfig
from megatron.core.utils import to_local_if_dtensor
from megatron.training.checkpointing import preprocess_fsdp_dtensor_state_dict
from tests.unit_tests.test_utilities import Utils


def _build(fraction, overlap, pin_memory, decoupled_grad, seed=293):
    torch.manual_seed(seed)
    model = torch.nn.Sequential(
        torch.nn.Linear(16, 32), torch.nn.Tanh(), torch.nn.Linear(32, 16)
    ).to(device="cuda", dtype=torch.bfloat16)
    config = TransformerConfig(
        num_attention_heads=1,
        num_layers=1,
        hidden_size=16,
        bf16=True,
        params_dtype=torch.bfloat16,
        gradient_accumulation_fusion=False,
    )
    ddp_config = DistributedDataParallelConfig(
        data_parallel_sharding_strategy="optim_grads_params",
        overlap_grad_reduce=True,
        overlap_param_gather=True,
        use_megatron_fsdp=True,
        megatron_fsdp_version=1,
        megatron_fsdp_use_decoupled_grad=decoupled_grad,
        use_distributed_optimizer=True,
    )
    model = FullyShardedDataParallelV1(
        config, ddp_config, model, fsdp_unit_modules=[torch.nn.Linear]
    )
    optimizer = get_megatron_optimizer(
        OptimizerConfig(
            optimizer="adam",
            lr=1e-3,
            bf16=True,
            weight_decay=0.0,
            clip_grad=0.0,
            use_distributed_optimizer=True,
            optimizer_cpu_offload=True,
            optimizer_offload_fraction=fraction,
            overlap_cpu_optimizer_d2h_h2d=overlap,
            pin_cpu_params=pin_memory,
            pin_cpu_grads=pin_memory,
            use_precision_aware_optimizer=True,
        ),
        [model],
    )
    return model, optimizer


def _step(model, optimizer, inputs):
    optimizer.zero_grad()
    model(inputs).float().square().mean().backward()
    model.finish_grad_sync()
    assert optimizer.step()[0]
    torch.cuda.synchronize()


def _snapshot(optimizer):
    hdo = optimizer.optimizer
    return [
        {
            "param": to_local_if_dtensor(param).detach().cpu().clone(),
            **{
                key: to_local_if_dtensor(value).detach().cpu().clone()
                for key, value in hdo.state.get(param, {}).items()
                if key in ("exp_avg", "exp_avg_sq")
            },
        }
        for group in hdo.param_groups
        for param in group["params"]
        if param.to_local().numel()
    ]


def _checkpoint_state(model, optimizer, is_loading=False):
    state = {
        "model": model.state_dict_for_save_checkpoint(),
        "optimizer": optimizer.sharded_state_dict(
            is_loading=is_loading,
            metadata={"distrib_optim_sharding_type": "fsdp_dtensor", "checkpoint_version": 3.1},
        ),
    }
    return preprocess_fsdp_dtensor_state_dict(model.config, state, model)


def _model_snapshot(model):
    return {
        name: to_local_if_dtensor(param).detach().cpu().clone()
        for name, param in model.state_dict_for_save_checkpoint().items()
    }


@pytest.mark.parametrize(
    "overlap,pin_memory,decoupled_grad",
    [(False, True, False), (True, True, True), (True, False, True)],
)
def test_fsdp_v1_cpu_offload_update_and_checkpoint(
    tmp_path: Path, overlap, pin_memory, decoupled_grad
):
    """Update CPU-owned DTensor shards and resume Adam without changing its trajectory."""
    Utils.initialize_model_parallel()
    try:
        ref_model, ref_optimizer = _build(0.0, False, pin_memory, decoupled_grad)
        model, optimizer = _build(1.0, overlap, pin_memory, decoupled_grad)
        hdo = optimizer.optimizer
        assert hdo.gpu_optimizer is None
        for param, local in hdo.gpu_params_map_cpu_copy.items():
            assert isinstance(param, DTensor)
            assert type(local) is torch.Tensor and local.device.type == "cpu"
            assert local.shape == param.to_local().shape
            if local.numel():
                assert local.is_pinned() == pin_memory

        generator = torch.Generator(device="cuda").manual_seed(812 + dist.get_rank())
        inputs = [
            torch.randn(4, 16, device="cuda", dtype=torch.bfloat16, generator=generator)
            for _ in range(3)
        ]
        initial = _snapshot(optimizer)
        for batch in inputs[:2]:
            _step(ref_model, ref_optimizer, batch)
            _step(model, optimizer, batch)
            assert_close(_snapshot(optimizer), _snapshot(ref_optimizer), rtol=2e-3, atol=5e-6)
        trained = _snapshot(optimizer)
        updated = any(
            not torch.equal(before["param"], after["param"])
            for before, after in zip(initial, trained)
        )
        any_rank_updated = torch.tensor(updated, dtype=torch.int32, device="cuda")
        dist.all_reduce(any_rank_updated, op=dist.ReduceOp.MAX)
        assert any_rank_updated.item()

        path = [str(tmp_path / "fsdp_dtensor")]
        dist.broadcast_object_list(path, src=0)
        saved_model = _model_snapshot(model)
        save_state = _checkpoint_state(model, optimizer)
        for values in save_state["optimizer"]["state"].values():
            for name in ("exp_avg", "exp_avg_sq", "master_param"):
                if name in values:
                    assert isinstance(values[name], DTensor)
                    assert values[name].to_local().device.type == "cpu"
        dcp.save(save_state, checkpoint_id=path[0])

        restored_model, restored_optimizer = _build(
            1.0, overlap, pin_memory, decoupled_grad, seed=294
        )
        _step(restored_model, restored_optimizer, inputs[2])
        # The warmup step starts gathering its next forward's weights. Drain
        # that gather before overwriting the destination's checkpoint buffers.
        restored_model.synchronize_param_gather()
        restore_state = _checkpoint_state(restored_model, restored_optimizer, is_loading=True)
        dcp.load(restore_state, checkpoint_id=path[0])
        # DCP fills the DTensor views. The adapter's load hook then installs
        # the restored main weights into the buffers used by the forward pass.
        assert_close(_model_snapshot(restored_model), saved_model, rtol=0, atol=0)
        restored_model.load_state_dict(
            {name.removeprefix("module."): value for name, value in restore_state["model"].items()}
        )
        restored_optimizer.load_state_dict(restore_state["optimizer"])
        assert_close(_snapshot(restored_optimizer), trained, rtol=0, atol=0)

        _step(model, optimizer, inputs[2])
        _step(restored_model, restored_optimizer, inputs[2])
        assert_close(_snapshot(restored_optimizer), _snapshot(optimizer), rtol=0, atol=0)
    finally:
        Utils.destroy_model_parallel()
