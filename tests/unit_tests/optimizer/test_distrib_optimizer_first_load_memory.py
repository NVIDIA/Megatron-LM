# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Regression tests for first-load GPU peak memory in DistributedOptimizer."""

import copy
import gc
import os
import shutil
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

import megatron.core.optimizer.distrib_optimizer as distrib_optimizer
from megatron.core import dist_checkpointing
from megatron.core.dist_checkpointing import ShardedTensor
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
from megatron.core.transformer import TransformerConfig
from tests.unit_tests.test_utilities import Utils


class _StackLinearModel(nn.Module):
    """Minimal BF16 linear stack supporting distributed checkpointing."""

    def __init__(self, hidden_size: int, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList(
            [nn.Linear(hidden_size, hidden_size, bias=False) for _ in range(num_layers)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply stacked linear layers."""
        for layer in self.layers:
            x = layer(x)
        return x

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        """Return replicated ShardedTensors for model weights."""
        del sharded_offsets, metadata
        dp_rank = dist.get_rank()
        return {
            f"{prefix}{name}": ShardedTensor.from_rank_offsets(
                f"{prefix}{name}", param, replica_id=(0, 0, dp_rank)
            )
            for name, param in self.state_dict(keep_vars=True).items()
        }


def _unwrap_dist_opt(optimizer):
    """Return the underlying DistributedOptimizer from a ChainedOptimizer if wrapped."""
    if hasattr(optimizer, "chained_optimizers"):
        return optimizer.chained_optimizers[0]
    return optimizer


def _build_ddp_and_optimizer(
    hidden_size: int,
    num_layers: int,
    *,
    use_precision_aware_optimizer: bool = False,
    store_param_remainders: bool = False,
    exp_avg_dtype: torch.dtype = torch.float32,
    exp_avg_sq_dtype: torch.dtype = torch.float32,
    seed: int = 42,
):
    """Construct a deterministic DDP-wrapped model and DistributedOptimizer."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = _StackLinearModel(hidden_size, num_layers).cuda().bfloat16()
    t_cfg = TransformerConfig(
        num_layers=1, hidden_size=hidden_size, num_attention_heads=1, bf16=True
    )
    ddp_cfg = DistributedDataParallelConfig(use_distributed_optimizer=True)
    ddp_model = DistributedDataParallel(t_cfg, ddp_cfg, model)
    opt_cfg = OptimizerConfig(
        optimizer="adam",
        lr=1e-3,
        weight_decay=0.01,
        bf16=True,
        use_distributed_optimizer=True,
        use_precision_aware_optimizer=use_precision_aware_optimizer,
        store_param_remainders=store_param_remainders,
        exp_avg_dtype=exp_avg_dtype,
        exp_avg_sq_dtype=exp_avg_sq_dtype,
    )
    optimizer = get_megatron_optimizer(opt_cfg, [ddp_model])
    return ddp_model, optimizer


@pytest.fixture
def dist_env():
    """Initialize process group and Megatron model-parallel state for tests."""
    if not dist.is_initialized():
        local_rank = int(os.getenv("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29500")
        os.environ.setdefault("RANK", "0")
        os.environ.setdefault("WORLD_SIZE", "1")
        dist.init_process_group(backend="nccl")
    Utils.initialize_model_parallel(1, 1)
    try:
        yield
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize(
    "pao,store_rem,moment_dtype",
    [
        pytest.param(False, False, torch.float32, id="std-bf16"),
        pytest.param(True, False, torch.float32, id="pao-fp32"),
        pytest.param(True, False, torch.bfloat16, id="pao-bf16"),
        pytest.param(True, False, torch.float16, id="pao-fp16"),
        pytest.param(True, True, torch.float32, id="pao-remainders"),
    ],
)
def test_first_load_stages_placeholders_on_cpu_and_populates_gpu_state(
    dist_env, pao, store_rem, moment_dtype
):
    """Fresh DistributedOptimizer.load_state_dict stages placeholders on CPU."""
    del dist_env
    ddp_model, optimizer = _build_ddp_and_optimizer(
        hidden_size=64,
        num_layers=2,
        use_precision_aware_optimizer=pao,
        store_param_remainders=store_rem,
        exp_avg_dtype=moment_dtype,
        exp_avg_sq_dtype=moment_dtype,
    )
    dist_opt = _unwrap_dist_opt(optimizer)
    inner_opt = dist_opt.optimizer
    assert len(inner_opt.state) == 0

    observed_devices = []
    orig_inner_load = inner_opt.load_state_dict

    def _recording_load(state_dict):
        for param_state in state_dict["state"].values():
            for tensor in param_state.values():
                if isinstance(tensor, torch.Tensor):
                    observed_devices.append(tensor.device.type)
        return orig_inner_load(state_dict)

    inner_opt.load_state_dict = _recording_load
    try:
        dist_opt.load_state_dict(dist_opt.state_dict())
    finally:
        inner_opt.load_state_dict = orig_inner_load

    assert observed_devices, "Expected placeholder tensors to be passed to inner load_state_dict"
    assert set(observed_devices) == {"cpu"}, f"Expected CPU placeholders, got {observed_devices}"
    assert len(inner_opt.state) > 0
    for state in inner_opt.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor) and key != "step":
                assert value.is_cuda, f"Expected CUDA optimizer state for {key}, got {value.device}"
                if not hasattr(value, "_data"):
                    assert value.is_contiguous()
    del ddp_model, optimizer


@pytest.mark.parametrize(
    "pao,store_rem,sharding_type",
    [
        pytest.param(False, False, "dp_reshardable", id="std-bf16-dp"),
        pytest.param(False, False, "fully_reshardable", id="std-bf16-full"),
        pytest.param(True, False, "dp_reshardable", id="pao-fp32-dp"),
        pytest.param(True, True, "dp_reshardable", id="pao-rem-dp"),
    ],
)
def test_first_load_eliminates_placeholder_gpu_memory_spike(
    dist_env, pao, store_rem, sharding_type
):
    """First sharded_state_dict(is_loading=True) must not spike GPU memory above steady state."""
    del dist_env
    # 4 * 4096 * 4096 = 67M params (128 MiB BF16, 256 MiB FP32 per full tensor).
    ddp_model, optimizer = _build_ddp_and_optimizer(
        hidden_size=4096,
        num_layers=4,
        use_precision_aware_optimizer=pao,
        store_param_remainders=store_rem,
    )
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    model_sd = ddp_model.sharded_state_dict()
    opt_sd = optimizer.sharded_state_dict(
        model_sd,
        is_loading=True,
        metadata={"distrib_optim_sharding_type": sharding_type, "checkpoint_version": 3.1},
    )
    torch.cuda.synchronize()
    peak_bytes = torch.cuda.max_memory_allocated()

    del opt_sd, model_sd
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    steady_bytes = torch.cuda.memory_allocated()

    # Before the fix, GPU placeholders + inner load_state_dict spiked by +1x to +2x
    # optimizer state (+512 MiB to +768 MiB on 1 rank). With CPU placeholders,
    # peak GPU allocation stays at steady state (allowing at most 16 MiB slack for
    # small metadata/allocator overhead).
    spike_mib = (peak_bytes - steady_bytes) / (1024**2)
    assert spike_mib <= 16.0, (
        f"Unexpected GPU memory spike during first load: "
        f"peak={peak_bytes / 1024**2:.1f} MiB, steady={steady_bytes / 1024**2:.1f} MiB, "
        f"spike=+{spike_mib:.1f} MiB"
    )
    del ddp_model, optimizer
    gc.collect()
    torch.cuda.empty_cache()


@pytest.mark.parametrize(
    "pao,store_rem,moment_dtype,sharding_type",
    [
        pytest.param(False, False, torch.float32, "dp_reshardable", id="std-bf16-dp"),
        pytest.param(False, False, torch.float32, "fully_reshardable", id="std-bf16-full"),
        pytest.param(True, False, torch.float32, "dp_reshardable", id="pao-fp32-dp"),
        pytest.param(True, False, torch.bfloat16, "dp_reshardable", id="pao-bf16-dp"),
        pytest.param(True, False, torch.float16, "dp_reshardable", id="pao-fp16-dp"),
        pytest.param(True, False, torch.uint8, "dp_reshardable", id="pao-fp8-dp"),
        pytest.param(True, True, torch.float32, "dp_reshardable", id="pao-rem-dp"),
    ],
)
def test_first_load_torch_dist_checkpoint_exact_parity(
    dist_env, pao, store_rem, moment_dtype, sharding_type
):
    """Fresh-optimizer torch_dist load restores bit-exact state and subsequent training steps."""
    del dist_env
    ddp_ref, opt_ref = _build_ddp_and_optimizer(
        hidden_size=128,
        num_layers=2,
        use_precision_aware_optimizer=pao,
        store_param_remainders=store_rem,
        exp_avg_dtype=moment_dtype,
        exp_avg_sq_dtype=moment_dtype,
        seed=101,
    )

    for step_idx in range(3):
        torch.manual_seed(1000 + step_idx + dist.get_rank())
        inp = torch.randn(2, 128, device="cuda", dtype=torch.bfloat16)
        opt_ref.zero_grad()
        ddp_ref.zero_grad_buffer()
        ddp_ref(inp).sum().backward()
        ok, _, _ = opt_ref.step()
        assert ok

    ckpt_dir_holder = [tempfile.mkdtemp() if dist.get_rank() == 0 else None]
    dist.broadcast_object_list(ckpt_dir_holder, src=0)
    ckpt_dir = ckpt_dir_holder[0]
    metadata = {"distrib_optim_sharding_type": sharding_type, "checkpoint_version": 3.1}
    try:
        model_sd = ddp_ref.sharded_state_dict()
        dist_checkpointing.save(
            {
                "model": model_sd,
                "optimizer": opt_ref.sharded_state_dict(model_sd, metadata=metadata),
            },
            ckpt_dir,
        )
        dist.barrier()

        ddp_resumed, opt_resumed = _build_ddp_and_optimizer(
            hidden_size=128,
            num_layers=2,
            use_precision_aware_optimizer=pao,
            store_param_remainders=store_rem,
            exp_avg_dtype=moment_dtype,
            exp_avg_sq_dtype=moment_dtype,
            seed=999,
        )
        assert len(_unwrap_dist_opt(opt_resumed).optimizer.state) == 0

        resumed_model_sd = ddp_resumed.sharded_state_dict()
        resumed_opt_sd = opt_resumed.sharded_state_dict(
            resumed_model_sd, is_loading=True, metadata=metadata
        )
        loaded = dist_checkpointing.load(
            {"model": resumed_model_sd, "optimizer": resumed_opt_sd}, ckpt_dir
        )
        ddp_resumed.load_state_dict(
            {k.removeprefix("module."): v for k, v in loaded["model"].items()}
        )
        opt_resumed.load_state_dict(loaded["optimizer"])

        # Snapshot pre-step comparisons before running collective steps so any
        # per-rank assertion cannot diverge before a collective barrier.
        pre_step_checks = []
        ref_inner = _unwrap_dist_opt(opt_ref).optimizer
        res_inner = _unwrap_dist_opt(opt_resumed).optimizer
        for ref_grp, res_grp in zip(ref_inner.param_groups, res_inner.param_groups):
            pre_step_checks.append(("group_step", ref_grp.get("step"), res_grp.get("step")))
            for ref_p, res_p in zip(ref_grp["params"], res_grp["params"]):
                pre_step_checks.append(
                    ("keys", set(ref_inner.state[ref_p].keys()), set(res_inner.state[res_p].keys()))
                )
                for key in ref_inner.state[ref_p]:
                    ref_val = ref_inner.state[ref_p][key]
                    res_val = res_inner.state[res_p][key]
                    if isinstance(ref_val, torch.Tensor):
                        pre_step_checks.append(
                            (
                                f"state:{key}",
                                ref_val.float().detach().clone(),
                                res_val.float().detach().clone(),
                            )
                        )
                ref_scales = getattr(ref_inner, "_scales", None)
                res_scales = getattr(res_inner, "_scales", None)
                if ref_scales is not None and ref_p in ref_scales:
                    for key, ref_scale in ref_scales[ref_p].items():
                        pre_step_checks.append(
                            (
                                f"scale:{key}",
                                ref_scale.detach().clone(),
                                res_scales[res_p][key].detach().clone(),
                            )
                        )

        # Verify 2 further training steps match bit-for-bit.
        for step_idx in range(3, 5):
            torch.manual_seed(1000 + step_idx + dist.get_rank())
            inp = torch.randn(2, 128, device="cuda", dtype=torch.bfloat16)
            opt_ref.zero_grad()
            ddp_ref.zero_grad_buffer()
            ddp_ref(inp).sum().backward()
            ok_ref, _, _ = opt_ref.step()

            opt_resumed.zero_grad()
            ddp_resumed.zero_grad_buffer()
            ddp_resumed(inp).sum().backward()
            ok_res, _, _ = opt_resumed.step()
            assert ok_ref and ok_res

        for kind, expected, actual in pre_step_checks:
            if kind in ("group_step", "keys"):
                assert actual == expected
            elif kind.startswith("scale:"):
                # Re-quantizing FP8/FP16 moments recomputes absmax/max_range in FP32,
                # which can differ by 1 FP32 ULP while dequantized values stay exact.
                torch.testing.assert_close(actual, expected, rtol=1e-6, atol=0)
            else:
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

        for p_ref, p_res in zip(ddp_ref.parameters(), ddp_resumed.parameters()):
            torch.testing.assert_close(p_res, p_ref, rtol=0, atol=0)
    finally:
        dist.barrier()
        if dist.get_rank() == 0:
            shutil.rmtree(ckpt_dir)


def test_first_load_pytorch_adamw_without_te_or_apex(dist_env, monkeypatch):
    """Fresh DistributedOptimizer.load_state_dict stages CPU placeholders for native PyTorch AdamW."""
    del dist_env
    monkeypatch.setattr(distrib_optimizer, "HAVE_APEX_OR_TE", False)
    monkeypatch.setattr(distrib_optimizer, "USING_TE_OPTIMIZER", False)
    monkeypatch.setattr(distrib_optimizer, "USING_APEX_OPTIMIZER", False)

    param = nn.Parameter(torch.randn(1024, device="cuda", dtype=torch.float32))
    torch_opt = torch.optim.AdamW([param], lr=1e-3, weight_decay=0.01)
    wrapper = object.__new__(distrib_optimizer.DistributedOptimizer)
    wrapper.optimizer = torch_opt
    wrapper.ddp_config = DistributedDataParallelConfig(use_distributed_optimizer=True)
    wrapper.config = OptimizerConfig(optimizer="adam", lr=1e-3, use_distributed_optimizer=True)
    wrapper.grad_scaler = None
    wrapper.model_param_group_index_map = {param: (0, 0)}
    wrapper.gbuf_ranges = [
        {
            torch.float32: [
                {"param_map": {param: {"gbuf_world": distrib_optimizer.Range(0, param.numel())}}}
            ]
        }
    ]
    saved_state = {
        "optimizer": {
            "param_groups": [
                {
                    **{
                        k: v
                        for k, v in copy.deepcopy(torch_opt.param_groups[0]).items()
                        if k != "params"
                    },
                    "step": 7,
                }
            ]
        }
    }

    observed_devices = []
    orig_load = torch_opt.load_state_dict

    def _recording_load(sd):
        for st in sd["state"].values():
            for k, v in st.items():
                if isinstance(v, torch.Tensor) and k != "step":
                    observed_devices.append(v.device.type)
        return orig_load(sd)

    torch_opt.load_state_dict = _recording_load
    try:
        wrapper.load_state_dict(saved_state)
    finally:
        torch_opt.load_state_dict = orig_load

    assert observed_devices == ["cpu", "cpu"]
    assert torch_opt.state[param]["exp_avg"].is_cuda
    assert torch_opt.state[param]["exp_avg"].is_contiguous()
    assert torch_opt.state[param]["exp_avg_sq"].is_cuda
    assert torch_opt.state[param]["exp_avg_sq"].is_contiguous()
    assert torch_opt.state[param]["step"].item() == 7.0
