# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import copy
import gc
import os
import tempfile

import pytest
import torch
import torch.distributed as dist

from megatron.core import parallel_state
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
from megatron.core.optimizer.cpu_offloading.hybrid_optimizer import HybridDeviceOptimizer
from megatron.core.optimizer.optimizer import (
    ChainedOptimizer,
    Float16OptimizerWithFloat16Params,
    FP32Optimizer,
)
from megatron.core.transformer import TransformerConfig


class _ToyMixedModel(torch.nn.Module):
    """Small model with multiple equal-sized low-precision linears and an optional FP32 norm."""

    def __init__(self, *, bf16: bool = True, fp32_norm: bool = False):
        super().__init__()
        weight_dtype = torch.bfloat16 if bf16 else torch.float32
        norm_dtype = torch.float32 if (fp32_norm or not bf16) else torch.bfloat16
        self.fc1 = torch.nn.Linear(256, 256, bias=False, dtype=weight_dtype)
        self.fc2 = torch.nn.Linear(256, 256, bias=False, dtype=weight_dtype)
        self.fc3 = torch.nn.Linear(256, 256, bias=False, dtype=weight_dtype)
        self.norm = torch.nn.LayerNorm(256, dtype=norm_dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc2(self.fc1(x))
        h = self.norm(h.to(self.norm.weight.dtype)).to(self.fc3.weight.dtype)
        return self.fc3(h)


@pytest.fixture(scope="module")
def initialized_mp():
    owns_group = not dist.is_initialized()
    tmp_dir = None
    if owns_group:
        if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
            local_rank = int(os.environ.get("LOCAL_RANK", "0"))
            torch.cuda.set_device(local_rank)
            dist.init_process_group(backend="nccl")
        else:
            torch.cuda.set_device(0)
            tmp_dir = tempfile.TemporaryDirectory()
            dist.init_process_group(
                backend="nccl", init_method=f"file://{tmp_dir.name}/store", rank=0, world_size=1
            )
    else:
        torch.cuda.set_device(dist.get_rank() % torch.cuda.device_count())

    owns_mp = not parallel_state.model_parallel_is_initialized()
    if owns_mp:
        parallel_state.initialize_model_parallel()
    try:
        yield
    finally:
        if owns_mp:
            parallel_state.destroy_model_parallel()
        if owns_group:
            dist.destroy_process_group()
            if tmp_dir is not None:
                tmp_dir.cleanup()


def _unwrap_optimizers(optimizer):
    return list(getattr(optimizer, "chained_optimizers", [optimizer]))


def _model_storage_ranges(model: torch.nn.Module):
    return [
        (p.untyped_storage().data_ptr(), p.untyped_storage().nbytes()) for p in model.parameters()
    ]


def _aliases_model_storage(tensor: torch.Tensor, storage_ranges) -> bool:
    ptr = tensor.untyped_storage().data_ptr()
    return any(base <= ptr < base + nbytes for base, nbytes in storage_ranges)


def _snapshot_optimizer_state(optimizer):
    """Capture CPU copies of optimizer state tensors and step counters for parity comparison."""
    snapshots = []
    for sub in _unwrap_optimizers(optimizer):
        inner = getattr(sub, "optimizer", None)
        if inner is None:
            continue
        sub_snap = []
        if isinstance(inner, HybridDeviceOptimizer):
            for kind, opts in (("cpu", inner.cpu_optimizers), ("gpu", [inner.gpu_optimizer])):
                for child in opts:
                    if child is None:
                        continue
                    for g_idx, g in enumerate(child.param_groups):
                        for p_idx, p in enumerate(g["params"]):
                            st = child.state.get(p, {})
                            sub_snap.append(
                                (
                                    kind,
                                    g_idx,
                                    p_idx,
                                    str(p.device),
                                    p.detach().cpu().clone(),
                                    g.get("step"),
                                    {
                                        k: (str(v.device), v.detach().cpu().clone())
                                        for k, v in st.items()
                                        if isinstance(v, torch.Tensor)
                                    },
                                )
                            )
        else:
            for g_idx, g in enumerate(inner.param_groups):
                for p_idx, p in enumerate(g["params"]):
                    st = inner.state.get(p, {})
                    sub_snap.append(
                        (
                            "inner",
                            g_idx,
                            p_idx,
                            str(p.device),
                            p.detach().cpu().clone(),
                            g.get("step"),
                            {
                                k: (str(v.device), v.detach().cpu().clone())
                                for k, v in st.items()
                                if isinstance(v, torch.Tensor)
                            },
                        )
                    )
        snapshots.append(sub_snap)
    return snapshots


def _assert_state_parity(actual, expected):
    assert len(actual) == len(expected)
    for sub_a, sub_e in zip(actual, expected):
        assert len(sub_a) == len(sub_e)
        for rec_a, rec_e in zip(sub_a, sub_e):
            kind_a, g_a, p_a, dev_a, param_a, step_a, st_a = rec_a
            kind_e, g_e, p_e, dev_e, param_e, step_e, st_e = rec_e
            assert (kind_a, g_a, p_a, dev_a, step_a) == (kind_e, g_e, p_e, dev_e, step_e)
            torch.testing.assert_close(param_a, param_e, rtol=0, atol=0)
            assert set(st_a.keys()) == set(st_e.keys())
            for k in st_e:
                assert st_a[k][0] == st_e[k][0], f"device mismatch for state[{k!r}]"
                torch.testing.assert_close(st_a[k][1], st_e[k][1], rtol=0, atol=0)


def _build_setup(
    *,
    use_distributed_optimizer: bool,
    bf16: bool = True,
    fp32_norm: bool = False,
    grad_reduce_in_fp32: bool = True,
    use_precision_aware_optimizer: bool = False,
    optimizer_cpu_offload: bool = False,
    optimizer_offload_fraction: float = 0.5,
    store_param_remainders: bool = False,
    exp_avg_dtype: torch.dtype = torch.float32,
    exp_avg_sq_dtype: torch.dtype = torch.float32,
):
    torch.manual_seed(7)
    model = _ToyMixedModel(bf16=bf16, fp32_norm=fp32_norm).cuda()
    ddp = DistributedDataParallel(
        TransformerConfig(num_layers=1, num_attention_heads=1),
        DistributedDataParallelConfig(
            grad_reduce_in_fp32=grad_reduce_in_fp32,
            use_distributed_optimizer=use_distributed_optimizer,
        ),
        model,
    )
    opt_cfg = OptimizerConfig(
        optimizer="adam",
        lr=1e-2,
        bf16=bf16,
        use_distributed_optimizer=use_distributed_optimizer,
        use_precision_aware_optimizer=use_precision_aware_optimizer,
        optimizer_cpu_offload=optimizer_cpu_offload,
        optimizer_offload_fraction=optimizer_offload_fraction,
        overlap_cpu_optimizer_d2h_h2d=optimizer_cpu_offload,
        store_param_remainders=store_param_remainders,
        exp_avg_dtype=exp_avg_dtype,
        exp_avg_sq_dtype=exp_avg_sq_dtype,
    )
    optimizer = get_megatron_optimizer(opt_cfg, [ddp])
    return model, ddp, optimizer


def _run_step(model, ddp, optimizer, gen, in_dtype):
    x = torch.randn(16, 256, generator=gen, device="cuda", dtype=in_dtype)
    ddp.zero_grad_buffer()
    optimizer.zero_grad()
    loss = ddp(x).float().square().mean()
    loss.backward()
    ddp.finish_grad_sync()
    ok, _, _ = optimizer.step()
    assert ok
    torch.cuda.synchronize()
    return loss.item()


def _gpu_adamw_step_devices(optimizer):
    """Check the native HDO child and record step devices without retaining GPU tensors."""
    steps = []
    for sub in _unwrap_optimizers(optimizer):
        if sub.optimizer is None or sub.optimizer.gpu_optimizer is None:
            continue
        child = sub.optimizer.gpu_optimizer
        assert isinstance(child, torch.optim.AdamW)
        for group in child.param_groups:
            for p in group["params"]:
                step = child.state[p]["step"]
                assert torch.is_tensor(step) and step.ndim == 0 and step.item() == 1
                steps.append((child, p, step.device))
    # A rank may own only CPU parameters. Require real GPU coverage across the DP group.
    count = torch.tensor(len(steps), device="cuda")
    dist.all_reduce(count, group=parallel_state.get_data_parallel_group())
    assert count.item() > 0
    return steps


@pytest.mark.parametrize(
    "case_name,cfg,expect_mem_freed,expect_outer_aliases_model",
    [
        (
            "standard_bf16_mixed_fp32_norm",
            dict(use_distributed_optimizer=True, bf16=True, fp32_norm=True),
            True,
            False,
        ),
        (
            "precision_aware_gpu",
            dict(
                use_distributed_optimizer=True,
                bf16=True,
                fp32_norm=True,
                use_precision_aware_optimizer=True,
            ),
            True,
            True,
        ),
        (
            "precision_aware_remainders_bf16_moments",
            dict(
                use_distributed_optimizer=True,
                bf16=True,
                use_precision_aware_optimizer=True,
                store_param_remainders=True,
                exp_avg_dtype=torch.bfloat16,
                exp_avg_sq_dtype=torch.bfloat16,
            ),
            True,
            True,
        ),
        (
            "hdo_partial_mixed_bf16_and_fp32",
            dict(
                use_distributed_optimizer=True,
                bf16=True,
                fp32_norm=True,
                use_precision_aware_optimizer=True,
                optimizer_cpu_offload=True,
                optimizer_offload_fraction=0.4,
            ),
            True,
            True,
        ),
        (
            "hdo_partial_torch_adamw",
            dict(
                use_distributed_optimizer=True,
                bf16=True,
                use_precision_aware_optimizer=True,
                optimizer_cpu_offload=True,
                optimizer_offload_fraction=0.4,
            ),
            True,
            True,
        ),
        (
            "hdo_full_cpu",
            dict(
                use_distributed_optimizer=True,
                bf16=True,
                use_precision_aware_optimizer=True,
                optimizer_cpu_offload=True,
                optimizer_offload_fraction=1.0,
            ),
            False,
            True,
        ),
    ],
)
def test_distributed_optimizer_offload_restore_parity(
    initialized_mp, monkeypatch, case_name, cfg, expect_mem_freed, expect_outer_aliases_model
):
    """Offload/restore preserves DDP views, device ownership, and 3-step numerical parity."""
    in_dtype = torch.bfloat16 if cfg.get("bf16", True) else torch.float32
    use_torch_adamw = case_name == "hdo_partial_torch_adamw"
    if use_torch_adamw:
        # The factory reselects Adam after checking use_torch_optimizer_for_cpu_offload.
        # Force both the baseline and the offload run to use the native GPU child.
        monkeypatch.setattr("megatron.core.optimizer.Adam", torch.optim.AdamW)

    # Uninterrupted baseline
    base_model, base_ddp, base_opt = _build_setup(**cfg)
    base_gen = torch.Generator(device="cuda").manual_seed(99)
    base_losses = [_run_step(base_model, base_ddp, base_opt, base_gen, in_dtype) for _ in range(3)]
    base_weights = {k: v.detach().cpu().clone() for k, v in base_model.named_parameters()}
    base_state = _snapshot_optimizer_state(base_opt)
    del base_model, base_ddp, base_opt
    gc.collect()
    torch.cuda.empty_cache()

    # Offload/restore between step 1 and step 2
    model, ddp, opt = _build_setup(**cfg)
    gen = torch.Generator(device="cuda").manual_seed(99)
    losses = [_run_step(model, ddp, opt, gen, in_dtype)]
    weights_after_step1 = {k: v.detach().cpu().clone() for k, v in model.named_parameters()}

    adamw_steps = _gpu_adamw_step_devices(opt) if use_torch_adamw else []

    rank_has_gpu_state = any(
        (
            isinstance(getattr(sub, "optimizer", None), HybridDeviceOptimizer)
            and getattr(sub, "optimizer", None).gpu_optimizer is not None
        )
        or (
            getattr(sub, "optimizer", None) is not None
            and not isinstance(getattr(sub, "optimizer", None), HybridDeviceOptimizer)
            and any(len(g["params"]) > 0 for g in sub.optimizer.param_groups)
        )
        for sub in _unwrap_optimizers(opt)
    )

    torch.cuda.synchronize()
    mem_before = torch.cuda.memory_allocated()
    with torch.no_grad():
        opt.offload_to_cpu()
    torch.cuda.synchronize()
    mem_after_offload = torch.cuda.memory_allocated()

    for child, p, _ in adamw_steps:
        step = child.state[p]["step"]
        assert step.device.type == "cpu" and step.item() == 1

    if expect_mem_freed and rank_has_gpu_state:
        assert mem_after_offload < mem_before, f"{case_name}: expected GPU memory drop on offload"
    elif not expect_mem_freed:
        assert mem_after_offload == mem_before

    # Live model weights must remain on GPU during inference.
    for name, p in model.named_parameters():
        assert p.is_cuda, f"{case_name}: model parameter {name} was moved off CUDA during offload"

    # Check HDO sub-optimizer residency and master_param object identity while offloaded.
    for sub in _unwrap_optimizers(opt):
        inner = getattr(sub, "optimizer", None)
        if isinstance(inner, HybridDeviceOptimizer):
            for cpu_opt in inner.cpu_optimizers:
                for g in cpu_opt.param_groups:
                    for p in g["params"]:
                        assert not p.is_cuda
                        for v in cpu_opt.state[p].values():
                            if isinstance(v, torch.Tensor):
                                assert not v.is_cuda
            if inner.gpu_optimizer is not None:
                found_cloned_gpu_master = False
                found_native_fp32_gpu = False
                for g in inner.gpu_optimizer.param_groups:
                    for p in g["params"]:
                        if p in inner.fp32_param_to_orig_param:
                            found_cloned_gpu_master = True
                            assert not p.is_cuda, f"{case_name}: HDO GPU FP32 master stayed on CUDA"
                            orig_p = inner.fp32_param_to_orig_param[p]
                            assert p.grad is not None and p.grad is orig_p.decoupled_grad
                            assert inner.state[orig_p]["master_param"] is p
                        else:
                            # Native FP32 parameter without a cloned copy aliases DDP buffer.
                            found_native_fp32_gpu = True
                            assert p.is_cuda
                        for k, v in inner.gpu_optimizer.state[p].items():
                            if k != "master_param" and isinstance(v, torch.Tensor):
                                assert not v.is_cuda
                if case_name == "hdo_partial_mixed_bf16_and_fp32" and dist.get_world_size() == 1:
                    assert len(inner.cpu_optimizers) > 0
                    assert found_cloned_gpu_master
                    assert found_native_fp32_gpu

    with torch.no_grad():
        opt.restore_from_cpu()
    torch.cuda.synchronize()
    mem_after_restore = torch.cuda.memory_allocated()
    for child, p, device in adamw_steps:
        step = child.state[p]["step"]
        assert step.device == device and step.item() == 1
    assert (
        mem_after_restore <= mem_before
    ), f"{case_name}: GPU memory grew after restore ({mem_before} -> {mem_after_restore})"

    if expect_outer_aliases_model:
        ranges = _model_storage_ranges(model)
        for sub in _unwrap_optimizers(opt):
            inner = getattr(sub, "optimizer", None)
            if inner is None:
                continue
            for g in inner.param_groups:
                for p in g["params"]:
                    assert _aliases_model_storage(
                        p, ranges
                    ), f"{case_name}: outer param_group tensor lost DDP param_data view alias"

    losses.append(_run_step(model, ddp, opt, gen, in_dtype))
    for child, p, device in adamw_steps:
        step = child.state[p]["step"]
        assert step.device == device and step.item() == 2
    weights_after_step2 = {k: v.detach().cpu().clone() for k, v in model.named_parameters()}
    # Confirm every model weight actually moved on step 2 (not frozen).
    for k in weights_after_step1:
        assert not torch.equal(
            weights_after_step2[k], weights_after_step1[k]
        ), f"{case_name}: model weight {k} froze after restore"

    losses.append(_run_step(model, ddp, opt, gen, in_dtype))
    weights_after_step3 = {k: v.detach().cpu().clone() for k, v in model.named_parameters()}
    actual_state = _snapshot_optimizer_state(opt)

    assert losses == pytest.approx(base_losses, rel=0, abs=0)
    for k in base_weights:
        assert torch.isfinite(weights_after_step3[k]).all()
        torch.testing.assert_close(weights_after_step3[k], base_weights[k], rtol=0, atol=0)
    _assert_state_parity(actual_state, base_state)


@pytest.mark.parametrize(
    "case_name,cfg",
    [
        (
            "float16_optimizer_with_fp32_norm",
            dict(use_distributed_optimizer=False, bf16=True, fp32_norm=True),
        ),
        ("fp32_optimizer", dict(use_distributed_optimizer=False, bf16=False)),
    ],
)
def test_nondistributed_and_fp32_optimizer_offload_restore_parity(initialized_mp, case_name, cfg):
    """Non-distributed and FP32 optimizers must not move live nn.Parameters during offload."""
    in_dtype = torch.bfloat16 if cfg["bf16"] else torch.float32

    base_model, base_ddp, base_opt = _build_setup(**cfg)
    base_gen = torch.Generator(device="cuda").manual_seed(101)
    base_losses = [_run_step(base_model, base_ddp, base_opt, base_gen, in_dtype) for _ in range(3)]
    base_weights = {k: v.detach().cpu().clone() for k, v in base_model.named_parameters()}
    base_state = _snapshot_optimizer_state(base_opt)
    del base_model, base_ddp, base_opt
    gc.collect()
    torch.cuda.empty_cache()

    model, ddp, opt = _build_setup(**cfg)
    gen = torch.Generator(device="cuda").manual_seed(101)
    losses = [_run_step(model, ddp, opt, gen, in_dtype)]

    torch.cuda.synchronize()
    mem_before = torch.cuda.memory_allocated()
    with torch.no_grad():
        opt.offload_to_cpu()
    torch.cuda.synchronize()
    mem_after_offload = torch.cuda.memory_allocated()
    assert mem_after_offload < mem_before

    for name, p in model.named_parameters():
        assert p.is_cuda, f"{case_name}: live model parameter {name} was moved to CPU"

    with torch.no_grad():
        opt.restore_from_cpu()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() == mem_before

    losses.append(_run_step(model, ddp, opt, gen, in_dtype))
    losses.append(_run_step(model, ddp, opt, gen, in_dtype))
    weights_after_step3 = {k: v.detach().cpu().clone() for k, v in model.named_parameters()}
    actual_state = _snapshot_optimizer_state(opt)

    assert losses == pytest.approx(base_losses, rel=0, abs=0)
    for k in base_weights:
        torch.testing.assert_close(weights_after_step3[k], base_weights[k], rtol=0, atol=0)
    _assert_state_parity(actual_state, base_state)


@pytest.mark.parametrize("distributed", [False, True])
@pytest.mark.parametrize("grad_reduce_in_fp32", [False, True])
def test_offload_between_prepare_and_step(initialized_mp, distributed, grad_reduce_in_fp32):
    """Leave both independent FP32 casts and shared DDP gradients untouched."""

    def prepare():
        model, ddp, opt = _build_setup(
            use_distributed_optimizer=distributed, grad_reduce_in_fp32=grad_reduce_in_fp32
        )
        ddp.zero_grad_buffer()
        opt.zero_grad()
        x = torch.randn(16, 256, device="cuda", dtype=torch.bfloat16)
        ddp(x).float().square().mean().backward()
        ddp.finish_grad_sync()
        assert not opt.prepare_grads()
        return model, opt

    baseline, base_opt = prepare()
    assert base_opt.step_with_ready_grads()
    model, opt = prepare()
    grads = [(p, p.grad, p.grad.clone()) for p in opt.get_parameters()]
    assert grads
    with torch.no_grad():
        opt.offload_to_cpu()
        for p, grad, _ in grads:
            assert p.device.type == "cpu" and p.grad is grad and grad.is_cuda
        opt.restore_from_cpu()
    for p, grad, expected in grads:
        assert p.grad is grad
        torch.testing.assert_close(p.grad, expected, rtol=0, atol=0)
    assert opt.step_with_ready_grads()
    for actual, reference in zip(model.parameters(), baseline.parameters()):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    _assert_state_parity(_snapshot_optimizer_state(opt), _snapshot_optimizer_state(base_opt))


@pytest.mark.parametrize(
    "cfg",
    [
        dict(use_distributed_optimizer=True, bf16=True),
        dict(
            use_distributed_optimizer=True,
            bf16=True,
            use_precision_aware_optimizer=True,
            optimizer_cpu_offload=True,
            optimizer_offload_fraction=0.4,
        ),
    ],
)
def test_offload_restore_idempotency_and_before_first_step(initialized_mp, cfg):
    """Repeated offload/restore calls (including before step 1) are safe no-ops."""
    base_model, base_ddp, base_opt = _build_setup(**cfg)
    base_gen = torch.Generator(device="cuda").manual_seed(202)
    base_losses = [
        _run_step(base_model, base_ddp, base_opt, base_gen, torch.bfloat16) for _ in range(3)
    ]
    base_weights = {k: v.detach().cpu().clone() for k, v in base_model.named_parameters()}
    del base_model, base_ddp, base_opt
    gc.collect()
    torch.cuda.empty_cache()

    model, ddp, opt = _build_setup(**cfg)
    gen = torch.Generator(device="cuda").manual_seed(202)

    # Offload/restore before any optimizer.step() (state is still empty) + repeated calls.
    with torch.no_grad():
        opt.restore_from_cpu()
        opt.offload_to_cpu()
        opt.offload_to_cpu()
        opt.restore_from_cpu()
        opt.restore_from_cpu()

    losses = [_run_step(model, ddp, opt, gen, torch.bfloat16)]

    # Repeated offload/restore after state is populated.
    with torch.no_grad():
        opt.offload_to_cpu()
        opt.offload_to_cpu()
        opt.restore_from_cpu()
        opt.restore_from_cpu()

    losses.append(_run_step(model, ddp, opt, gen, torch.bfloat16))
    losses.append(_run_step(model, ddp, opt, gen, torch.bfloat16))

    assert losses == pytest.approx(base_losses, rel=0, abs=0)
    for k, expected in base_weights.items():
        actual = dict(model.named_parameters())[k].detach().cpu()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_reject_adamw_load_while_offloaded(initialized_mp):
    """A checkpoint load must not replace live AdamW moments while masters are on CPU."""
    param = torch.nn.Parameter(torch.ones(8, device="cuda", dtype=torch.bfloat16))
    adam = torch.optim.AdamW([param])
    opt = Float16OptimizerWithFloat16Params(adam, OptimizerConfig(bf16=True), None, None)
    master = opt.get_parameters()[0]
    master.grad = torch.ones_like(master)
    adam.step()
    checkpoint = copy.deepcopy(opt.state_dict())
    moments = adam.state[master]
    opt.offload_to_cpu()
    opt.offload_to_cpu()
    with pytest.raises(RuntimeError, match="restore_from_cpu"):
        opt.load_state_dict(checkpoint)
    with pytest.raises(RuntimeError, match="restore_from_cpu"):
        adam.load_state_dict(checkpoint["optimizer"])
    with pytest.raises(RuntimeError, match="restore_from_cpu"):
        opt.sharded_state_dict({}, is_loading=True)
    assert adam.state[master] is moments and not moments["exp_avg"].is_cuda
    opt.restore_from_cpu()
    assert moments["exp_avg"].is_cuda
    opt.load_state_dict(checkpoint)
    adam.step()
    assert adam.state[master]["step"].item() == 2


def test_chain_preflights_offload_before_loading(initialized_mp):
    """A later offloaded child must not allow writes to an earlier child, even on empty ranks."""
    cfg = OptimizerConfig()

    def new_optimizer():
        p = torch.nn.Parameter(torch.ones(8, device="cuda"))
        return FP32Optimizer(torch.optim.AdamW([p], lr=0.01), cfg, None)

    first, last = new_optimizer(), new_optimizer()
    chain = ChainedOptimizer([first, ChainedOptimizer([last])])
    # The first step materializes state only on rank zero.
    if dist.get_rank() == 0:
        p = last.get_parameters()[0]
        p.grad = torch.ones_like(p)
        last.optimizer.step()
    checkpoint = copy.deepcopy(chain.state_dict())
    checkpoint[0]["param_groups"][0]["lr"] = 0.02
    last.offload_to_cpu()
    with pytest.raises(RuntimeError, match="restore_from_cpu"):
        chain.load_state_dict(checkpoint)
    assert first.param_groups[0]["lr"] == 0.01
    with pytest.raises(RuntimeError, match="restore_from_cpu"):
        chain.sharded_state_dict({}, is_loading=True)
    with pytest.raises(RuntimeError, match="restore_from_cpu"):
        chain.load_parameter_state("unused")
    last.restore_from_cpu()
    chain.load_state_dict(checkpoint)
    assert first.param_groups[0]["lr"] == 0.02


def test_distributed_load_rejected_before_state_initialization(initialized_mp):
    """Even with no GPU tensors to move, reject loads before I/O or collectives."""
    _, _, opt = _build_setup(use_distributed_optimizer=True, use_precision_aware_optimizer=True)
    sub = _unwrap_optimizers(opt)[0]
    opt.offload_to_cpu()
    for load in (
        sub.load_state_dict,
        sub.load_parameter_state,
        sub.load_parameter_state_from_dp_zero,
        sub.load_parameter_state_from_dp_zero_legacy,
        sub.load_parameter_state_from_dp_reshardable,
        sub.load_parameter_state_from_fully_reshardable,
        sub.load_parameter_state_from_fs_model_space,
    ):
        with pytest.raises(RuntimeError, match="restore_from_cpu"):
            load(None)
    with pytest.raises(RuntimeError, match="restore_from_cpu"):
        sub.sharded_state_dict({}, is_loading=True)
    opt.restore_from_cpu()


def test_hdo_repeated_offload_restore_and_state_dict_resume(initialized_mp):
    """Repeated offload/restore followed by state_dict save/resume preserves exact next update."""
    cfg = dict(
        use_distributed_optimizer=True,
        bf16=True,
        use_precision_aware_optimizer=True,
        optimizer_cpu_offload=True,
        optimizer_offload_fraction=0.4,
    )

    base_model, base_ddp, base_opt = _build_setup(**cfg)
    base_gen = torch.Generator(device="cuda").manual_seed(303)
    base_losses = [
        _run_step(base_model, base_ddp, base_opt, base_gen, torch.bfloat16) for _ in range(3)
    ]
    base_weights = {k: v.detach().cpu().clone() for k, v in base_model.named_parameters()}
    base_state = _snapshot_optimizer_state(base_opt)
    del base_model, base_ddp, base_opt
    gc.collect()
    torch.cuda.empty_cache()

    model, ddp, opt = _build_setup(**cfg)
    gen = torch.Generator(device="cuda").manual_seed(303)
    losses = []
    for _ in range(2):
        losses.append(_run_step(model, ddp, opt, gen, torch.bfloat16))
        with torch.no_grad():
            opt.offload_to_cpu()
            opt.restore_from_cpu()

    saved_model = copy.deepcopy(model.state_dict())
    saved_hdo_state = copy.deepcopy(opt.chained_optimizers[0].optimizer.state_dict())

    resumed_model, resumed_ddp, resumed_opt = _build_setup(**cfg)
    resumed_model.load_state_dict(saved_model)
    hdo = resumed_opt.chained_optimizers[0].optimizer
    resumed_opt.offload_to_cpu()
    with pytest.raises(RuntimeError, match="restore_from_cpu"):
        hdo.load_state_dict(saved_hdo_state)
    resumed_opt.restore_from_cpu()
    hdo.load_state_dict(saved_hdo_state)

    losses.append(_run_step(resumed_model, resumed_ddp, resumed_opt, gen, torch.bfloat16))
    resumed_weights = {k: v.detach().cpu().clone() for k, v in resumed_model.named_parameters()}
    resumed_state = _snapshot_optimizer_state(resumed_opt)

    assert losses == pytest.approx(base_losses, rel=0, abs=0)
    for k in base_weights:
        torch.testing.assert_close(resumed_weights[k], base_weights[k], rtol=0, atol=0)
    _assert_state_parity(resumed_state, base_state)
