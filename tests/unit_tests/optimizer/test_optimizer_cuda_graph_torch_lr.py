# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Regression tests for OptimizerCudaGraphWrapper with PyTorch Adam/AdamW (#10336)."""

import pytest
import torch
import torch.nn as nn

import megatron.core.optimizer as optimizer_factory
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.optimizer import OptimizerConfig, clip_grads, get_megatron_optimizer
from megatron.core.optimizer.optimizer import ensure_capturable_lr_tensors
from megatron.core.optimizer.optimizer_cuda_graph import OptimizerCudaGraphWrapper
from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import (
    local_multi_tensor_applier,
    local_multi_tensor_l2_norm,
    local_multi_tensor_scale,
)
from tests.unit_tests.test_utilities import Utils


class _TinyModel(MegatronModule):
    """Minimal two-parameter model for optimizer CUDA graph schedule parity tests."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__(config=config)
        self.ddp_config = DistributedDataParallelConfig()
        self.w_a = nn.Parameter(torch.full((4, 4), 10.0, dtype=torch.float32))
        self.w_b = nn.Parameter(torch.full((4, 4), 10.0, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x * self.w_a).sum() + (x * self.w_b).sum()


@pytest.fixture(autouse=True)
def _reset_optimizer_cuda_graph():
    OptimizerCudaGraphWrapper.reset_cuda_graph()
    yield
    OptimizerCudaGraphWrapper.reset_cuda_graph()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "decoupled_weight_decay, clip_grad", [(True, 0.0), (False, 0.0), (True, 1.0)]
)
def test_torch_adam_cuda_graph_tracks_lr_schedule_parity(
    monkeypatch, decoupled_weight_decay: bool, clip_grad: float
):
    """Verify PyTorch Adam/AdamW under OptimizerCudaGraphWrapper tracks LR warmup & decay."""
    monkeypatch.setattr(optimizer_factory, "USING_PYTORCH_OPTIMIZER", True)

    if clip_grad:
        # Reproduce the full native path when neither Transformer Engine nor Apex is present.
        monkeypatch.setattr(clip_grads, "multi_tensor_applier", local_multi_tensor_applier)
        monkeypatch.setattr(clip_grads, "l2_norm_impl", local_multi_tensor_l2_norm)
        monkeypatch.setattr(clip_grads, "multi_tensor_scale_impl", local_multi_tensor_scale)
        monkeypatch.setattr(clip_grads, "multi_tensor_scale_tensor_impl", None)

    Utils.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
    try:
        tf_cfg = TransformerConfig(
            num_layers=1,
            hidden_size=16,
            num_attention_heads=1,
            bf16=False,
            params_dtype=torch.float32,
        )
        model_cg = _TinyModel(tf_cfg).cuda()
        model_eager = _TinyModel(tf_cfg).cuda()

        opt_cfg_cg = OptimizerConfig(
            optimizer="adam",
            lr=0.4,
            min_lr=0.04,
            weight_decay=0.1,
            decoupled_weight_decay=decoupled_weight_decay,
            use_distributed_optimizer=False,
            optimizer_cuda_graph=True,
            clip_grad=clip_grad,
        )
        opt_cfg_eager = OptimizerConfig(
            optimizer="adam",
            lr=0.4,
            min_lr=0.04,
            weight_decay=0.1,
            decoupled_weight_decay=decoupled_weight_decay,
            use_distributed_optimizer=False,
            optimizer_cuda_graph=False,
            clip_grad=clip_grad,
        )

        # Give w_b a distinct max_lr/min_lr so we also verify per-group tensors are NOT aliased.
        overrides = {optimizer_factory.ParamKey(name="*w_b*"): {"max_lr": 0.1, "min_lr": 0.01}}
        opt_cg = get_megatron_optimizer(opt_cfg_cg, [model_cg], config_overrides=overrides)
        opt_eager = get_megatron_optimizer(opt_cfg_eager, [model_eager], config_overrides=overrides)

        # Verify distinct 0-D FP32 CUDA tensors per param group.
        lrs = [pg["lr"] for pg in opt_cg.param_groups]
        assert len(lrs) == 2
        assert all(isinstance(t, torch.Tensor) and t.ndim == 0 and t.is_cuda for t in lrs)
        assert lrs[0] is not lrs[1]

        sched_cg = OptimizerParamScheduler(
            opt_cg,
            init_lr=0.0,
            max_lr=0.4,
            min_lr=0.04,
            lr_warmup_steps=2,
            lr_decay_steps=6,
            lr_decay_style="linear",
            start_wd=0.1,
            end_wd=0.1,
            wd_incr_steps=6,
            wd_incr_style="constant",
        )
        sched_eager = OptimizerParamScheduler(
            opt_eager,
            init_lr=0.0,
            max_lr=0.4,
            min_lr=0.04,
            lr_warmup_steps=2,
            lr_decay_steps=6,
            lr_decay_style="linear",
            start_wd=0.1,
            end_wd=0.1,
            wd_incr_steps=6,
            wd_incr_style="constant",
        )

        opt_cg.step = OptimizerCudaGraphWrapper(opt_cg.step, cuda_graph_warmup_steps=1)

        # Allocate static grad buffers once so CUDA graph replay reads updated grads in-place.
        for model in (model_cg, model_eager):
            model.w_a.grad = torch.zeros_like(model.w_a)
            model.w_b.grad = torch.zeros_like(model.w_b)

        for step_idx in range(6):
            grad_val = 1.0 + 0.1 * step_idx
            for model in (model_cg, model_eager):
                model.w_a.grad.fill_(grad_val)
                model.w_b.grad.fill_(grad_val)

            opt_cg.step()
            opt_eager.step()
            torch.cuda.synchronize()

            torch.testing.assert_close(model_cg.w_a, model_eager.w_a, rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(model_cg.w_b, model_eager.w_b, rtol=1e-4, atol=1e-4)

            sched_cg.step(1)
            sched_eager.step(1)

        # Parameter must actually move well away from initial 10.0 (proving LR was not frozen at 0).
        assert model_cg.w_a.detach().mean().item() < 9.0
        # w_b had max_lr=0.1 (vs 0.4) so it must move strictly less than w_a (proving no aliasing).
        assert model_cg.w_b.detach().mean().item() > model_cg.w_a.detach().mean().item() + 0.3
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_standalone_optimizer_cuda_graph_wrapper_converts_torch_lr():
    """Direct OptimizerCudaGraphWrapper(AdamW.step) also converts float lr to CUDA tensor."""
    Utils.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
    try:
        p = nn.Parameter(torch.tensor([10.0], device="cuda", dtype=torch.float32))
        p.grad = torch.ones_like(p)
        opt = torch.optim.AdamW(
            [
                {
                    "params": [p],
                    "lr": 0.0,
                    "weight_decay": 0.1,
                    "wd_mult": 1.0,
                    "lr_mult": 1.0,
                    "is_decoupled_lr": False,
                }
            ],
            lr=0.0,
            weight_decay=0.1,
            capturable=True,
        )
        opt.config = OptimizerConfig(
            lr=0.1, min_lr=0.0, weight_decay=0.1, optimizer_cuda_graph=True
        )
        sched = OptimizerParamScheduler(
            opt,
            init_lr=0.0,
            max_lr=0.5,
            min_lr=0.0,
            lr_warmup_steps=2,
            lr_decay_steps=10,
            lr_decay_style="linear",
            start_wd=0.1,
            end_wd=0.1,
            wd_incr_steps=10,
            wd_incr_style="constant",
        )
        step_fn = OptimizerCudaGraphWrapper(opt.step, cuda_graph_warmup_steps=1)

        step_fn()  # iter 0 warmup at lr=0.0
        step_fn()  # iter 1 captures CUDAGraph at lr=0.0
        sched.step(2)  # updates lr -> 0.5 in-place on device tensor
        step_fn()  # iter 2 replays CUDAGraph with updated lr=0.5
        torch.cuda.synchronize()

        assert isinstance(opt.param_groups[0]["lr"], torch.Tensor)
        assert opt.param_groups[0]["lr"].item() == pytest.approx(0.5)
        assert p.item() < 9.5
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_load_state_dict_preserves_capturable_lr_and_cuda_step(monkeypatch):
    """Loading an eager float-LR checkpoint into a CUDA-graphed Torch AdamW keeps LR capturable."""
    monkeypatch.setattr(optimizer_factory, "USING_PYTORCH_OPTIMIZER", True)

    Utils.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
    try:
        tf_cfg = TransformerConfig(
            num_layers=1,
            hidden_size=16,
            num_attention_heads=1,
            bf16=False,
            params_dtype=torch.float32,
        )
        model_src = _TinyModel(tf_cfg).cuda()
        opt_src = get_megatron_optimizer(
            OptimizerConfig(
                optimizer="adam",
                lr=0.05,
                min_lr=0.0,
                weight_decay=0.1,
                use_distributed_optimizer=False,
                optimizer_cuda_graph=False,
                clip_grad=0.0,
            ),
            [model_src],
        )
        model_src.w_a.grad = torch.ones_like(model_src.w_a)
        model_src.w_b.grad = torch.ones_like(model_src.w_b)
        opt_src.step()
        saved_sd = opt_src.state_dict()
        assert isinstance(saved_sd["param_groups"][0]["lr"], float)

        model_dst = _TinyModel(tf_cfg).cuda()
        opt_dst = get_megatron_optimizer(
            OptimizerConfig(
                optimizer="adam",
                lr=0.05,
                min_lr=0.0,
                weight_decay=0.1,
                use_distributed_optimizer=False,
                optimizer_cuda_graph=True,
                clip_grad=0.0,
            ),
            [model_dst],
        )
        opt_dst.load_state_dict(saved_sd)

        for pg in opt_dst.param_groups:
            assert isinstance(pg["lr"], torch.Tensor)
            assert pg["lr"].is_cuda
            assert pg["lr"].ndim == 0
            assert pg["lr"].item() == pytest.approx(0.05)
        for state in opt_dst.optimizer.state.values():
            if "step" in state:
                assert state["step"].is_cuda

        # Verify CUDA graph capture and LR update work cleanly after resume.
        model_dst.w_a.grad = torch.ones_like(model_dst.w_a)
        model_dst.w_b.grad = torch.ones_like(model_dst.w_b)
        opt_dst.step = OptimizerCudaGraphWrapper(opt_dst.step, cuda_graph_warmup_steps=1)
        opt_dst.step()
        opt_dst.step()
        opt_dst.param_groups[0]["lr"].fill_(0.5)
        w_before = model_dst.w_a.mean().item()
        opt_dst.step()
        torch.cuda.synchronize()
        assert w_before - model_dst.w_a.mean().item() > 0.3
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("wd", [0.0, torch.tensor(0.0)])
def test_scheduler_rejects_dynamic_wd_with_optimizer_cuda_graph(wd):
    """Neither a scalar nor a tensor weight decay makes a dynamic schedule capturable."""
    p = nn.Parameter(torch.tensor([1.0]))
    opt = torch.optim.AdamW([{"params": [p], "lr": 0.1, "weight_decay": wd}], lr=0.1)
    opt.config = OptimizerConfig(lr=0.1, min_lr=0.0, weight_decay=0.1, optimizer_cuda_graph=True)

    with pytest.raises(ValueError, match="Non-constant weight decay schedule"):
        OptimizerParamScheduler(
            opt,
            init_lr=0.0,
            max_lr=0.1,
            min_lr=0.0,
            lr_warmup_steps=2,
            lr_decay_steps=10,
            lr_decay_style="linear",
            start_wd=0.0,
            end_wd=0.5,
            wd_incr_steps=2,
            wd_incr_style="linear",
        )


def test_ensure_capturable_lr_tensors_is_idempotent_and_unaliases():
    """ensure_capturable_lr_tensors breaks shared tensor aliasing and is idempotent."""
    p1 = nn.Parameter(torch.tensor([1.0]))
    p2 = nn.Parameter(torch.tensor([2.0]))
    shared_lr = torch.tensor(0.1, dtype=torch.float32)
    opt = torch.optim.AdamW([{"params": [p1]}, {"params": [p2]}], lr=shared_lr)
    assert opt.param_groups[0]["lr"] is opt.param_groups[1]["lr"]

    ensure_capturable_lr_tensors(opt)
    lr0 = opt.param_groups[0]["lr"]
    lr1 = opt.param_groups[1]["lr"]
    assert lr0 is not lr1
    assert lr0.ndim == 0 and lr1.ndim == 0

    ensure_capturable_lr_tensors(opt)
    assert opt.param_groups[0]["lr"] is lr0
    assert opt.param_groups[1]["lr"] is lr1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_distributed_optimizer_torch_cuda_graph_lr_schedule(monkeypatch):
    """Multi-GPU DistributedOptimizer + PyTorch AdamW + OptimizerCudaGraphWrapper parity."""
    world_size = Utils.world_size
    if world_size < 2:
        pytest.skip("requires world_size >= 2 for distributed optimizer test")

    monkeypatch.setattr(optimizer_factory, "USING_PYTORCH_OPTIMIZER", True)
    Utils.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
    try:
        tf_cfg = TransformerConfig(
            num_layers=1,
            hidden_size=16,
            num_attention_heads=1,
            bf16=True,
            params_dtype=torch.bfloat16,
        )
        ddp_cfg = DistributedDataParallelConfig(
            grad_reduce_in_fp32=True, overlap_grad_reduce=False, use_distributed_optimizer=True
        )

        def _build(enable_cg: bool):
            torch.manual_seed(777)
            raw = _TinyModel(tf_cfg).cuda().to(torch.bfloat16)
            ddp = DistributedDataParallel(tf_cfg, ddp_cfg, raw)
            opt = get_megatron_optimizer(
                OptimizerConfig(
                    optimizer="adam",
                    lr=0.3,
                    min_lr=0.03,
                    weight_decay=0.1,
                    bf16=True,
                    params_dtype=torch.bfloat16,
                    use_distributed_optimizer=True,
                    optimizer_cuda_graph=enable_cg,
                    clip_grad=1.0,
                ),
                [ddp],
            )
            sched = OptimizerParamScheduler(
                opt,
                init_lr=0.0,
                max_lr=0.3,
                min_lr=0.03,
                lr_warmup_steps=2,
                lr_decay_steps=6,
                lr_decay_style="linear",
                start_wd=0.1,
                end_wd=0.1,
                wd_incr_steps=6,
                wd_incr_style="constant",
            )
            if enable_cg:
                opt.step = OptimizerCudaGraphWrapper(opt.step, cuda_graph_warmup_steps=1)
            return ddp, opt, sched

        ddp_cg, opt_cg, sched_cg = _build(enable_cg=True)
        ddp_eager, opt_eager, sched_eager = _build(enable_cg=False)

        x = torch.ones(4, 4, device="cuda", dtype=torch.bfloat16)
        for _ in range(5):
            for ddp, opt, sched in (
                (ddp_cg, opt_cg, sched_cg),
                (ddp_eager, opt_eager, sched_eager),
            ):
                opt.zero_grad()
                loss = ddp(x)
                loss.backward()
                ddp.finish_grad_sync()
                opt.step()
                sched.step(1)
        torch.cuda.synchronize()

        for (n, p_cg), (_, p_eg) in zip(ddp_cg.named_parameters(), ddp_eager.named_parameters()):
            torch.testing.assert_close(p_cg, p_eg, rtol=1e-2, atol=1e-2)
            assert p_cg.float().mean().item() < 9.5, f"{n} did not update under CUDA graph"
    finally:
        Utils.destroy_model_parallel()
