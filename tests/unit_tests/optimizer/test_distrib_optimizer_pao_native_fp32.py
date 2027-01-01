# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""CPU and Gloo regression tests for native FP32 parameters under precision-aware DistOpt."""

import datetime
import os
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from megatron.core.dist_checkpointing import load, save
from megatron.core.dist_checkpointing.mapping import ShardedTensor
from megatron.core.optimizer import distrib_optimizer
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer, Range
from megatron.core.optimizer.optimizer_config import OptimizerConfig


class _InPlaceFP32PAOAdam(torch.optim.Optimizer):
    """CPU test double mirroring TE FusedAdam with master_weights=True.

    Allocates ``state[p]["master_param"]`` for every parameter, updates BF16
    parameters through ``master_param`` and copies back, and updates native
    FP32 parameters in place while leaving ``state[p]["master_param"]`` at its
    initial value.
    """

    def __init__(self, params, lr=0.01, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    def get_unscaled_state(self, param, name):
        """Return the unscaled optimizer state tensor for ``param``."""
        return self.state[param][name]

    def set_scaled_state(self, param, name, value):
        """Store the optimizer state tensor for ``param``."""
        self.state[param][name] = value

    @torch.no_grad()
    def step(self, closure=None):
        """Run one Adam update step on decoupled gradients."""
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            for param in group["params"]:
                state = self.state[param]
                if len(state) == 0:
                    state["step"] = torch.tensor(0.0, dtype=torch.float32)
                    state["master_param"] = param.detach().clone().float()
                    state["exp_avg"] = torch.zeros_like(param, dtype=torch.float32)
                    state["exp_avg_sq"] = torch.zeros_like(param, dtype=torch.float32)
                state["step"] += 1.0
                step_num = int(state["step"].item())
                bc1 = 1.0 - beta1**step_num
                bc2 = 1.0 - beta2**step_num
                grad = param.decoupled_grad.float()
                exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
                if param.dtype == torch.float32:
                    param.mul_(1.0 - lr * wd)
                    exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                    denom = (exp_avg_sq.sqrt() / (bc2**0.5)).add_(eps)
                    param.addcdiv_(exp_avg, denom, value=-lr / bc1)
                else:
                    master = state["master_param"]
                    master.mul_(1.0 - lr * wd)
                    exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                    denom = (exp_avg_sq.sqrt() / (bc2**0.5)).add_(eps)
                    master.addcdiv_(exp_avg, denom, value=-lr / bc1)
                    param.copy_(master.to(param.dtype))


def _build_dist_optimizer(pao: bool, group, param_rows: int = 16, param_cols: int = 16):
    total_numel = param_rows * param_cols
    dp_rank = group.rank()
    dp_size = group.size()
    shard_numel = total_numel // dp_size
    start = dp_rank * shard_numel
    end = start + shard_numel
    bucket_numel = 2 * total_numel

    keep = torch.nn.Parameter(torch.full((param_rows, param_cols), 0.125, dtype=torch.float32))
    low = torch.nn.Parameter(torch.full((param_rows, param_cols), -0.125, dtype=torch.bfloat16))
    keep_shard = keep.detach().view(-1)[start:end]
    low_shard = low.detach().view(-1)[start:end]

    cfg = OptimizerConfig(
        optimizer="adam",
        lr=0.01,
        weight_decay=0.0,
        bf16=True,
        use_distributed_optimizer=True,
        use_precision_aware_optimizer=pao,
        store_param_remainders=False,
        clip_grad=0.0,
    )
    opt = DistributedOptimizer.__new__(DistributedOptimizer)
    opt.config = cfg
    opt.ddp_config = SimpleNamespace(use_megatron_fsdp=False)
    opt.grad_scaler = None
    opt.data_parallel_group = group
    opt.data_parallel_group_gloo = group
    opt.data_parallel_group_idx = 0
    opt.distributed_optimizer_instance_id = 0
    opt._checkpoint_version_for_load = None

    if pao:
        opt_params = [keep_shard, low_shard]
        inner = _InPlaceFP32PAOAdam([{"params": opt_params}], lr=0.01)
        for param in opt_params:
            inner.state[param] = {
                "step": torch.tensor(0.0, dtype=torch.float32),
                "master_param": param.detach().clone().float(),
                "exp_avg": torch.zeros_like(param, dtype=torch.float32),
                "exp_avg_sq": torch.zeros_like(param, dtype=torch.float32),
            }
    else:
        opt_params = [keep_shard, low_shard.detach().clone().float()]
        inner = torch.optim.Adam([{"params": opt_params}], lr=0.01)
        for param in opt_params:
            inner.state[param] = {
                "step": torch.tensor(0.0),
                "exp_avg": torch.zeros_like(param, dtype=torch.float32),
                "exp_avg_sq": torch.zeros_like(param, dtype=torch.float32),
            }

    opt.optimizer = inner
    opt.model_param_group_index_map = {keep: (0, 0), low: (0, 1)}
    opt.gbuf_ranges = [
        {
            (torch.float32, torch.float32): [
                {
                    "param_map": {
                        keep: {
                            "param": Range(start, end),
                            "gbuf_local": Range(0, shard_numel),
                            "gbuf_world": Range(start, end),
                        }
                    }
                },
                {
                    "param_map": {
                        low: {
                            "param": Range(start, end),
                            "gbuf_local": Range(0, shard_numel),
                            "gbuf_world": Range(start, end),
                        }
                    }
                },
            ]
        }
    ]
    opt.per_bucket_numel = [{(torch.float32, torch.float32): [total_numel, total_numel]}]
    opt.per_bucket_numel_unpadded = [{(torch.float32, torch.float32): [total_numel, total_numel]}]
    opt.buffers = [
        SimpleNamespace(
            param_index_map={keep: (0, total_numel, 0), low: (total_numel, bucket_numel, 1)},
            numel_unpadded=bucket_numel,
            buckets=[
                SimpleNamespace(numel_unpadded=total_numel, grad_data=torch.empty(total_numel)),
                SimpleNamespace(numel_unpadded=total_numel, grad_data=torch.empty(total_numel)),
            ],
        )
    ]
    opt._get_state_key_dtype = lambda _key: torch.float32
    return keep, low, keep_shard, low_shard, opt


def _model_sharded_state_dict(keep, low, dp_rank: int):
    return {
        "keep": ShardedTensor.from_rank_offsets("model.keep", keep, replica_id=(0, 0, dp_rank)),
        "low": ShardedTensor.from_rank_offsets("model.low", low, replica_id=(0, 0, dp_rank)),
    }


def _sync_model_params(keep, low, keep_shard, low_shard, group) -> None:
    """Mirror DDP finish_param_sync by all-gathering updated shards into full model params."""
    dp_world_size = group.size()
    keep_gathered = [torch.empty_like(keep_shard) for _ in range(dp_world_size)]
    low_gathered = [torch.empty_like(low_shard) for _ in range(dp_world_size)]
    dist.all_gather(keep_gathered, keep_shard.detach(), group=group)
    dist.all_gather(low_gathered, low_shard.detach(), group=group)
    keep.detach().view(-1).copy_(torch.cat(keep_gathered))
    low.detach().view(-1).copy_(torch.cat(low_gathered))


def test_pao_export_and_restore_use_live_native_fp32_shard(monkeypatch):
    """Native FP32 shards export live weights while BF16 and HDO keep master_param."""
    fp32_param = torch.nn.Parameter(torch.full((8,), 0.125, dtype=torch.float32))
    bf16_param = torch.nn.Parameter(torch.full((8,), -0.125, dtype=torch.bfloat16))
    fp32_shard = fp32_param.detach().view(-1)
    bf16_shard = bf16_param.detach().view(-1)

    opt = DistributedOptimizer.__new__(DistributedOptimizer)
    opt.config = OptimizerConfig(
        optimizer="adam",
        lr=0.01,
        bf16=True,
        use_distributed_optimizer=True,
        use_precision_aware_optimizer=True,
        store_param_remainders=False,
    )
    opt.optimizer = _InPlaceFP32PAOAdam([{"params": [fp32_shard, bf16_shard]}], lr=0.01)
    opt.model_param_group_index_map = {fp32_param: (0, 0), bf16_param: (0, 1)}

    fp32_shard.decoupled_grad = torch.full((8,), 0.25, dtype=torch.float32)
    bf16_shard.decoupled_grad = torch.full((8,), -0.25, dtype=torch.bfloat16)
    opt.optimizer.step()

    # Simulate TE leaving native FP32 master_param frozen at its initial value.
    assert torch.equal(opt.optimizer.state[fp32_shard]["master_param"], torch.full((8,), 0.125))
    assert not torch.equal(fp32_shard, torch.full((8,), 0.125))

    fp32_state = opt._get_main_param_and_optimizer_states(fp32_param)
    bf16_state = opt._get_main_param_and_optimizer_states(bf16_param)
    assert "master_param" not in fp32_state
    assert "master_param" not in bf16_state
    assert torch.equal(fp32_state["param"], fp32_shard)
    assert torch.equal(bf16_state["param"], opt.optimizer.state[bf16_shard]["master_param"])

    # Restoring into a fresh PAO optimizer must update the live FP32 shard and
    # keep master_param decoupled from the live shard storage.
    restored_fp32 = torch.nn.Parameter(torch.zeros((8,), dtype=torch.float32))
    restored_shard = restored_fp32.detach().view(-1)
    restored_opt = DistributedOptimizer.__new__(DistributedOptimizer)
    restored_opt.config = opt.config
    restored_opt.optimizer = _InPlaceFP32PAOAdam([{"params": [restored_shard]}], lr=0.01)
    restored_opt.optimizer.state[restored_shard] = {
        "step": torch.tensor(1.0),
        "master_param": torch.full((8,), 0.125, dtype=torch.float32),
        "exp_avg": torch.zeros(8, dtype=torch.float32),
        "exp_avg_sq": torch.zeros(8, dtype=torch.float32),
    }
    restored_opt.model_param_group_index_map = {restored_fp32: (0, 0)}

    # Test both independent tensors (fully_reshardable/dp_zero) and aliasing views
    # (dp_reshardable) passed into _set_main_param_and_optimizer_states.
    restored_opt._set_main_param_and_optimizer_states(
        restored_fp32,
        {
            key: (fp32_shard if key == "param" else value.clone())
            for key, value in fp32_state.items()
        },
    )
    assert torch.equal(restored_shard, fp32_shard)
    assert torch.equal(restored_opt.optimizer.state[restored_shard]["master_param"], fp32_shard)
    assert (
        restored_opt.optimizer.state[restored_shard]["master_param"].data_ptr()
        != restored_shard.data_ptr()
    )

    # HybridDeviceOptimizer still exports its CPU/master_param owner unchanged.
    class _DummyHybrid:
        pass

    monkeypatch.setattr(distrib_optimizer, "HybridDeviceOptimizer", _DummyHybrid)
    hdo_opt = DistributedOptimizer.__new__(DistributedOptimizer)
    hdo_opt.config = opt.config
    hdo_master = torch.full((8,), 0.5, dtype=torch.float32)
    hdo_opt.optimizer = _DummyHybrid()
    hdo_opt.optimizer.param_groups = [{"params": [fp32_shard]}]
    hdo_opt.optimizer.state = {fp32_shard: {"master_param": hdo_master, "exp_avg": torch.zeros(8)}}
    hdo_opt.model_param_group_index_map = {fp32_param: (0, 0)}
    hdo_state = hdo_opt._get_main_param_and_optimizer_states(fp32_param)
    assert hdo_state["param"] is hdo_master


def _gloo_resume_worker(rank: int, world_size: int, root_dir: str) -> None:
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    store = dist.FileStore(os.path.join(root_dir, "filestore"), world_size)
    dist.init_process_group(
        backend="gloo",
        store=store,
        rank=rank,
        world_size=world_size,
        timeout=datetime.timedelta(seconds=60),
    )
    try:
        group = dist.group.WORLD
        shard_numel = 128

        # Uninterrupted 3-step PAO reference.
        _, _, ref_keep_shard, ref_low_shard, ref_opt = _build_dist_optimizer(True, group)
        for step in (1, 2, 3):
            grad_keep = torch.linspace(0.05 * step, 0.15 * step, shard_numel, dtype=torch.float32)
            grad_low = torch.linspace(-0.04 * step, -0.02 * step, shard_numel, dtype=torch.bfloat16)
            ref_keep_shard.decoupled_grad = grad_keep
            ref_low_shard.decoupled_grad = grad_low
            ref_opt.optimizer.step()

        # Save after 2 steps with PAO enabled across checkpoint formats.
        src_keep, src_low, src_keep_shard, src_low_shard, src_opt = _build_dist_optimizer(
            True, group
        )
        for step in (1, 2):
            grad_keep = torch.linspace(0.05 * step, 0.15 * step, shard_numel, dtype=torch.float32)
            grad_low = torch.linspace(-0.04 * step, -0.02 * step, shard_numel, dtype=torch.bfloat16)
            src_keep_shard.decoupled_grad = grad_keep
            src_low_shard.decoupled_grad = grad_low
            src_opt.optimizer.step()

        expected_fp32_shard = src_keep_shard.clone()
        assert not torch.equal(expected_fp32_shard, torch.full((shard_numel,), 0.125))
        _sync_model_params(src_keep, src_low, src_keep_shard, src_low_shard, group)

        dp_zero_state = src_opt.get_parameter_state_dp_zero(
            use_gloo_comm=True, return_on_all_ranks=True
        )
        exported_fp32_shard = dp_zero_state[0][(torch.float32, torch.float32)]["param"][
            rank * shard_numel : (rank + 1) * shard_numel
        ]
        assert torch.equal(exported_fp32_shard, expected_fp32_shard)

        for sharding_type in ("fully_reshardable", "dp_reshardable"):
            ckpt_dir = os.path.join(root_dir, sharding_type)
            if rank == 0:
                os.makedirs(ckpt_dir, exist_ok=True)
            dist.barrier()

            src_model_sd = _model_sharded_state_dict(src_keep, src_low, rank)
            src_opt_sd = src_opt.sharded_state_dict(
                src_model_sd,
                is_loading=False,
                metadata={
                    "distrib_optim_sharding_type": sharding_type,
                    "distrib_optim_fully_reshardable_mem_efficient": True,
                },
            )
            save({"model": src_model_sd, "optimizer": src_opt_sd}, ckpt_dir)

            # Resume with PAO disabled and compare before/after optimizer load + step 3.
            dst_keep, dst_low, dst_keep_shard, dst_low_shard, dst_opt = _build_dist_optimizer(
                False, group
            )
            dst_model_sd = _model_sharded_state_dict(dst_keep, dst_low, rank)
            dst_opt_sd = dst_opt.sharded_state_dict(
                dst_model_sd,
                is_loading=True,
                metadata={
                    "distrib_optim_sharding_type": sharding_type,
                    "distrib_optim_fully_reshardable_mem_efficient": True,
                },
            )
            loaded = load({"model": dst_model_sd, "optimizer": dst_opt_sd}, ckpt_dir)
            assert torch.equal(dst_keep_shard, expected_fp32_shard)
            dst_opt.load_state_dict(loaded["optimizer"])
            assert torch.equal(dst_keep_shard, expected_fp32_shard)

            grad_keep = torch.linspace(0.05 * 3, 0.15 * 3, shard_numel, dtype=torch.float32)
            grad_low = torch.linspace(-0.04 * 3, -0.02 * 3, shard_numel, dtype=torch.bfloat16)
            dst_keep_shard.grad = grad_keep
            dst_low_master = dst_opt.optimizer.param_groups[0]["params"][1]
            dst_low_master.grad = grad_low.float()
            dst_opt.optimizer.step()
            dst_low_shard.copy_(dst_low_master.to(dst_low_shard.dtype))

            torch.testing.assert_close(dst_keep_shard, ref_keep_shard, rtol=1e-6, atol=1e-7)
            torch.testing.assert_close(dst_low_shard, ref_low_shard, rtol=0, atol=0)

            # Also verify restoring into PAO=True updates the live FP32 shard directly.
            pao_keep, pao_low, pao_keep_shard, _, pao_opt = _build_dist_optimizer(True, group)
            pao_opt_sd = pao_opt.sharded_state_dict(
                _model_sharded_state_dict(pao_keep, pao_low, rank),
                is_loading=True,
                metadata={
                    "distrib_optim_sharding_type": sharding_type,
                    "distrib_optim_fully_reshardable_mem_efficient": True,
                },
            )
            loaded_pao = load({"optimizer": pao_opt_sd}, ckpt_dir)["optimizer"]
            pao_opt.load_state_dict(loaded_pao)
            assert torch.equal(pao_keep_shard, expected_fp32_shard)
            assert torch.equal(
                pao_opt.optimizer.state[pao_keep_shard]["master_param"], expected_fp32_shard
            )
            assert (
                pao_opt.optimizer.state[pao_keep_shard]["master_param"].data_ptr()
                != pao_keep_shard.data_ptr()
            )
    finally:
        dist.destroy_process_group()


def test_pao_save_resume_without_pao_preserves_native_fp32(tmp_path):
    """Two-rank Gloo save/load round-trip across fully_reshardable and dp_reshardable."""
    mp.spawn(_gloo_resume_worker, args=(2, str(tmp_path)), nprocs=2, join=True)
