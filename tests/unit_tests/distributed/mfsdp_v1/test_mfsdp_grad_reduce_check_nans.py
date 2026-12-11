# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Tests for Megatron-FSDP GradReducePipeline NaN/Inf checking and nested FSDP units."""

import copy

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

from megatron.core.distributed.distributed_data_parallel_config import DistributedDataParallelConfig
from megatron.core.distributed.fsdp.src.megatron_fsdp.megatron_fsdp import MegatronFSDP
from megatron.core.distributed.fsdp.src.megatron_fsdp.utils import FSDPDistributedIndex
from tests.unit_tests.distributed.mfsdp_v1.test_mfsdp_nonuniform_sharding import destroy_device_mesh
from tests.unit_tests.test_utilities import Utils


class _InnerBlock(torch.nn.Module):
    def __init__(self, dim: int = 16):
        super().__init__()
        self.fc = torch.nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply inner linear layer."""
        return self.fc(x)


class _OuterBlock(torch.nn.Module):
    def __init__(self, dim: int = 16):
        super().__init__()
        self.inner = _InnerBlock(dim)
        self.fc = torch.nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply inner block, ReLU, and outer linear layer."""
        return self.fc(torch.relu(self.inner(x)))


class _NestedTwoLayerModel(torch.nn.Module):
    def __init__(self, dim: int = 16):
        super().__init__()
        self.block0 = _OuterBlock(dim)
        self.block1 = _OuterBlock(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run both nested outer blocks."""
        return self.block1(self.block0(x))


class _ParallelLinearUnit(torch.nn.Module):
    """Module holding one or two projections sharing chunk_size_factor=7 with trailing padding."""

    def __init__(self, num_params: int, world_size: int):
        super().__init__()
        # Every rank owns >= 1 row of every weight while total rows (world_size + 1 or
        # 2 * world_size + 1) is never divisible by world_size >= 2, guaranteeing padding.
        self.fc0 = torch.nn.Linear(7, world_size + 1, bias=False)
        self.fc1 = torch.nn.Linear(7, world_size, bias=False) if num_params == 2 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Sum linear projections over x."""
        out = self.fc0(x).sum()
        if self.fc1 is not None:
            out = out + self.fc1(x).sum()
        return out


class _FusedWgradLinearFn(torch.autograd.Function):
    """Write wgrad directly into MFSDP main_grad, matching fused TE wgrad accumulation."""

    @staticmethod
    def forward(ctx, x, weight):
        """Compute linear forward pass."""
        ctx.save_for_backward(x, weight)
        return torch.nn.functional.linear(x, weight)

    @staticmethod
    def backward(ctx, grad_output):
        """Write wgrad directly into main_grad and return None for weight grad."""
        x, weight = ctx.saved_tensors
        weight.get_main_grad().copy_(grad_output.t() @ x)
        weight.grad_added_to_main_grad = True
        return grad_output @ weight, None


class _FusedWgradLinear(torch.nn.Module):
    def __init__(self, in_features: int = 16, out_features: int = 16):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(out_features, in_features, device="cuda"))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply fused-wgrad linear transform."""
        return _FusedWgradLinearFn.apply(x, self.weight)


def _build_dp_mesh():
    world_size = dist.get_world_size()
    return init_device_mesh("cuda", mesh_shape=(world_size, 1), mesh_dim_names=("dp", "tp"))


def _wrap_mfsdp(
    module: torch.nn.Module,
    device_mesh,
    *,
    sharding_strategy: str = "optim_grads_params",
    check_for_nan_in_grad: bool = True,
    overlap_grad_reduce: bool = True,
    fsdp_unit_modules=None,
) -> MegatronFSDP:
    dist_index = FSDPDistributedIndex(
        device_mesh=device_mesh, dp_shard_dim="dp", tp_dim="tp", hybrid_fsdp_group=None
    )
    ddp_config = DistributedDataParallelConfig(
        data_parallel_sharding_strategy=sharding_strategy,
        overlap_grad_reduce=overlap_grad_reduce,
        check_for_nan_in_grad=check_for_nan_in_grad,
    )
    return MegatronFSDP(
        ddp_config=ddp_config,
        module=module,
        fsdp_unit_modules=fsdp_unit_modules or [],
        dist_index=dist_index,
        calculate_per_token_loss=False,
        init_model_with_meta_device=False,
    )


class TestMFSDPGradReduceCheckNans:
    """Verify GradReducePipeline enforces check_for_nan_in_grad under overlap_grad_reduce."""

    @classmethod
    def setup_class(cls):
        """Initialize distributed process group for the test class."""
        Utils.initialize_distributed()

    def teardown_method(self):
        """Synchronize ranks and reset device mesh between tests."""
        torch.cuda.synchronize()
        dist.barrier()
        destroy_device_mesh(None)

    @pytest.mark.parametrize("check_for_nan_in_grad", [False, True])
    def test_grad_reduce_pipeline_receives_check_nans_flag(self, check_for_nan_in_grad):
        """MegatronFSDP must propagate ddp_config.check_for_nan_in_grad to GradReducePipeline."""
        device_mesh = _build_dp_mesh()
        module = torch.nn.Sequential(torch.nn.Linear(16, 16, bias=False)).cuda()
        fsdp_model = _wrap_mfsdp(
            module,
            device_mesh,
            sharding_strategy="optim_grads_params",
            check_for_nan_in_grad=check_for_nan_in_grad,
            fsdp_unit_modules=[torch.nn.Linear],
        )
        assert fsdp_model.grad_reduce_pipeline.check_nans is check_for_nan_in_grad

    @pytest.mark.parametrize("sharding_strategy", ["optim_grads_params", "optim_grads", "no_shard"])
    @pytest.mark.parametrize("bad_value", [float("nan"), float("inf")])
    def test_overlap_grad_reduce_raises_on_nan_or_inf(self, sharding_strategy, bad_value):
        """GradReducePipeline must raise ValueError before reducing NaN/Inf gradients."""
        device_mesh = _build_dp_mesh()
        torch.manual_seed(42)
        module = torch.nn.Sequential(torch.nn.Linear(16, 16, bias=False)).cuda()
        fsdp_model = _wrap_mfsdp(
            module,
            device_mesh,
            sharding_strategy=sharding_strategy,
            check_for_nan_in_grad=True,
            overlap_grad_reduce=True,
            fsdp_unit_modules=[torch.nn.Linear],
        )

        x = torch.full((4, 16), bad_value, device="cuda", dtype=torch.float32)
        fsdp_model.zero_grad_buffer()
        fsdp_model.is_last_microbatch = True
        with pytest.raises(ValueError, match="Detected NaN or Inf in wgrad"):
            fsdp_model(x).sum().backward()
            fsdp_model.finish_grad_sync()

    def test_overlap_grad_reduce_catches_nan_in_fused_wgrad(self):
        """Fused wgrad writes directly to main_grad (param.grad=None) and must still be checked."""
        device_mesh = _build_dp_mesh()
        torch.manual_seed(42)
        module = _FusedWgradLinear(16, 16)
        fsdp_model = _wrap_mfsdp(
            module,
            device_mesh,
            sharding_strategy="optim_grads_params",
            check_for_nan_in_grad=True,
            overlap_grad_reduce=True,
            fsdp_unit_modules=[_FusedWgradLinear],
        )

        x = torch.full((4, 16), float("nan"), device="cuda", dtype=torch.float32)
        fsdp_model.zero_grad_buffer()
        with pytest.raises(ValueError, match="Detected NaN or Inf in wgrad"):
            fsdp_model(x).sum().backward()
            fsdp_model.finish_grad_sync()

    @pytest.mark.parametrize("num_params", [1, 2])
    def test_overlap_grad_reduce_ignores_uninitialized_sharded_bucket_padding(self, num_params):
        """NaNs in padding slots of an uninitialized sharded bucket must not false-positive."""
        world_size = dist.get_world_size()
        if world_size < 2:
            pytest.skip("Requires at least 2 ranks to exercise sharded bucket padding.")

        device_mesh = _build_dp_mesh()
        torch.manual_seed(42)
        module = _ParallelLinearUnit(num_params=num_params, world_size=world_size).cuda()
        fsdp_model = _wrap_mfsdp(
            module,
            device_mesh,
            sharding_strategy="optim_grads_params",
            check_for_nan_in_grad=True,
            overlap_grad_reduce=True,
            fsdp_unit_modules=[_ParallelLinearUnit],
        )

        gbuf = fsdp_model.param_and_grad_buffer.parameter_groups[0].main_grad_buffer
        assert gbuf.is_data_distributed
        assert len(gbuf.item_index_map) == num_params
        assert gbuf.bucket_index.size > sum(idx.size for idx in gbuf.item_index_map.values())

        # Poison the temporary communication bucket with NaN before backward so padding holds NaN.
        temp_bucket = gbuf.fetch_bucket(dtype=fsdp_model.mp_policy.grad_comm_dtype)
        temp_bucket.data.fill_(float("nan"))

        x = torch.randn(4, 7, device="cuda", dtype=torch.float32)
        fsdp_model.zero_grad_buffer()
        fsdp_model(x).backward()
        fsdp_model.finish_grad_sync()

        local_checked = 0
        for _, param in fsdp_model.named_parameters():
            if param.grad is not None:
                local_grad = param.grad._local_tensor
                assert torch.isfinite(local_grad).all()
                local_checked += local_grad.numel()
        total_checked = torch.tensor(local_checked, device="cuda")
        dist.all_reduce(total_checked, op=dist.ReduceOp.SUM)
        expected_numel = sum(idx.size for idx in gbuf.item_index_map.values())
        assert total_checked.item() == expected_numel

    def test_overlap_grad_reduce_catches_nan_in_padded_multi_param_bucket(self):
        """A NaN in one parameter of a padded multi-param sharded bucket must still raise."""
        world_size = dist.get_world_size()
        if world_size < 2:
            pytest.skip("Requires at least 2 ranks to exercise sharded bucket padding.")

        device_mesh = _build_dp_mesh()
        torch.manual_seed(42)
        module = _ParallelLinearUnit(num_params=2, world_size=world_size).cuda()
        fsdp_model = _wrap_mfsdp(
            module,
            device_mesh,
            sharding_strategy="optim_grads_params",
            check_for_nan_in_grad=True,
            overlap_grad_reduce=True,
            fsdp_unit_modules=[_ParallelLinearUnit],
        )

        gbuf = fsdp_model.param_and_grad_buffer.parameter_groups[0].main_grad_buffer
        assert gbuf.is_data_distributed
        assert len(gbuf.item_index_map) == 2
        assert gbuf.bucket_index.size > sum(idx.size for idx in gbuf.item_index_map.values())

        x = torch.full((4, 7), float("nan"), device="cuda", dtype=torch.float32)
        fsdp_model.zero_grad_buffer()
        with pytest.raises(ValueError, match="Detected NaN or Inf in wgrad"):
            fsdp_model(x).backward()
            fsdp_model.finish_grad_sync()

    def test_nested_fsdp_units_with_check_nans_matches_reference(self):
        """Nested FSDP unit modules with check_for_nan_in_grad=True must match dense reference."""
        device_mesh = _build_dp_mesh()
        torch.manual_seed(123)
        base_model = _NestedTwoLayerModel(dim=16).cuda()
        ref_model = copy.deepcopy(base_model)

        fsdp_model = _wrap_mfsdp(
            base_model,
            device_mesh,
            sharding_strategy="optim_grads_params",
            check_for_nan_in_grad=True,
            overlap_grad_reduce=True,
            fsdp_unit_modules=[_OuterBlock, _InnerBlock],
        )

        unit_ids = [g.fsdp_unit_id for g in fsdp_model.param_and_grad_buffer.parameter_groups]
        assert unit_ids == [0, 1]

        fsdp_opt = torch.optim.SGD(fsdp_model.parameters(), lr=0.1)
        ref_opt = torch.optim.SGD(ref_model.parameters(), lr=0.1)

        rank = dist.get_rank()
        torch.manual_seed(1000 + rank)
        fsdp_losses = []
        ref_losses = []
        for _ in range(3):
            x = torch.randn(4, 16, device="cuda", dtype=torch.float32)

            fsdp_model.zero_grad_buffer()
            fsdp_opt.zero_grad()
            fsdp_loss = fsdp_model(x).pow(2).mean()
            fsdp_loss.backward()
            fsdp_model.finish_grad_sync()
            fsdp_opt.step()
            fsdp_model.install_optimized_model_weights()
            fsdp_losses.append(fsdp_loss.detach().clone())

            ref_opt.zero_grad()
            ref_loss = ref_model(x).pow(2).mean()
            ref_loss.backward()
            for param in ref_model.parameters():
                dist.all_reduce(param.grad, op=dist.ReduceOp.AVG)
            ref_opt.step()
            ref_losses.append(ref_loss.detach().clone())

        torch.testing.assert_close(torch.stack(fsdp_losses), torch.stack(ref_losses))
