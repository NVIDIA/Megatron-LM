# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Deferred param updates (``--overlap-param-update-with-forward``).

The distributed optimizer can run each DDP bucket group's Adam update, grad zeroing and
param-buffer staging on a side stream during the next forward, ahead of that group's param
all-gather. Only the timing changes: a training run with the deferral must match the same run
without it bit for bit.

Launch with 1 or 4 ranks:
  torchrun --nproc-per-node=4 -m pytest \
      tests/unit_tests/optimizer/test_overlap_param_update_with_forward.py
"""

import logging
import re
import types

import numpy as np
import pytest
import torch

from megatron.core import cute_dsl_multi_tensor_cast
from megatron.core.optimizer import OptimizerConfig, cute_dsl_multi_tensor
from megatron.core.optimizer.distrib_optimizer import (
    DistributedOptimizer,
    issue_deferred_param_updates,
)
from megatron.core.utils import is_te_min_version
from megatron.training.utils import get_device_arch_version
from tests.unit_tests.test_fp8_param import TestFP8Param as _Harness
from tests.unit_tests.test_fp8_param import fp8_available, reason_for_no_fp8


def _sm100_with_cute_dsl() -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
        return False
    try:
        import cutlass.cute  # noqa: F401
    except ImportError:
        return False
    return True


requires_kernels = pytest.mark.skipif(
    not _sm100_with_cute_dsl(), reason="needs an SM100+ GPU and nvidia-cutlass-dsl"
)


@requires_kernels
def test_prepared_adam_matches_multi_tensor_adam():
    """A prepared launch, re-pointed at fresh grads every step, equals the per-call kernel."""
    assert cute_dsl_multi_tensor.enable()
    from megatron.core.optimizer import cute_dsl_multi_tensor_kernels as kernels

    torch.manual_seed(0)
    # Multiples of 4 elements, so every view of one allocation stays 16-byte aligned.
    sizes = [4, 776, 65536, 65540, 3 * 65536 + 8, 100_000]
    p = [torch.randn(n, device="cuda") * 0.02 for n in sizes]
    m = [torch.randn(n, device="cuda") * 1e-4 for n in sizes]
    v = [torch.rand(n, device="cuda") * 1e-7 for n in sizes]
    p_ref, m_ref, v_ref = [[t.clone() for t in lst] for lst in (p, m, v)]
    total = sum(sizes)
    # One allocation holds every grad, as the cast grads of a step do; the second step's lives
    # at another address, the third's is misaligned (the vec=1 path).
    grads = [torch.empty(total + 1, device="cuda") for _ in range(3)]
    for buf in grads:
        buf.normal_(std=1e-3)

    def views(buf, offset=0):
        out, start = [], offset
        for n in sizes:
            out.append(buf[start : start + n])
            start += n
        return out

    prepared = cute_dsl_multi_tensor.prepare_adam(views(grads[0]), p, m, v)
    assert prepared is not None
    for step, (buf, offset) in enumerate(zip(grads, (0, 0, 1)), start=1):
        g = views(buf, offset)
        prepared.set_grads(np.array([t.data_ptr() for t in g], dtype=np.int64))
        assert prepared.vec == (1 if offset else 4)
        prepared(1e-3, 0.9, 0.95, 1e-8, step, 1, 0.1)
        assert kernels.multi_tensor_adam(
            g, p_ref, m_ref, v_ref, 1e-3, 0.9, 0.95, 1e-8, step, 1, 1, 0.1
        )
    for ours, ref in ((p, p_ref), (m, m_ref), (v, v_ref)):
        for a, b in zip(ours, ref):
            assert torch.equal(a, b)


def test_prepare_adam_disabled_or_uncovered(monkeypatch):
    monkeypatch.setattr(cute_dsl_multi_tensor, "_kernels", None)
    lists = [[torch.zeros(4)] for _ in range(4)]
    assert cute_dsl_multi_tensor.prepare_adam(*lists) is None


class _DeferredUpdateHarness(_Harness):
    """Issues the deferred updates where train_step does and records what the run deferred."""

    state_dict_at_step = None

    def setup_method(self, method):
        super().setup_method(method)
        self.step = 0
        self.deferred_steps = 0
        self.snapshot = None

    def copy_main_params_to_param_buffer(self, model_chunks, optimizer):
        dist_optimizers = [
            opt for opt in optimizer.chained_optimizers if isinstance(opt, DistributedOptimizer)
        ]
        if self.step == self.state_dict_at_step:
            # A checkpoint read between the step and the next forward completes the updates.
            optimizer.state_dict()
            assert not any(opt._pending_param_updates for opt in dist_optimizers)
        super().copy_main_params_to_param_buffer(model_chunks, optimizer)
        issue_deferred_param_updates(dist_optimizers)

    def _on_forward_complete(self, model_chunks, optimizer, args, step, num_steps):
        self.step = step + 1
        dist_optimizers = [
            opt for opt in optimizer.chained_optimizers if isinstance(opt, DistributedOptimizer)
        ]
        self.deferred_steps += any(opt._param_update_queue is not None for opt in dist_optimizers)
        for opt in dist_optimizers:
            if opt._param_update_plan:
                # Deferred updates follow the order the forward first requested the bucket
                # groups' param all-gathers.
                ranks = [
                    entry.bucket_group.first_param_sync_rank
                    for entry in opt._param_update_plan.entries
                    if not entry.serial
                ]
                assert None not in ranks and ranks == sorted(ranks)
        if step == num_steps - 1:
            for opt in dist_optimizers:
                opt.flush_deferred_param_updates()
            self.snapshot = [
                tensor.detach().clone()
                for opt in dist_optimizers
                for group in opt.optimizer.param_groups
                for param in group["params"]
                for tensor in (
                    param,
                    opt.optimizer.state[param]["exp_avg"],
                    opt.optimizer.state[param]["exp_avg_sq"],
                )
            ]


@pytest.mark.skipif(
    get_device_arch_version() < 10, reason="MXFP8 is supported since Blackwell architecture"
)
@pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
@pytest.mark.skipif(not is_te_min_version("2.3.0.dev0"), reason="TE 2.3.0.dev0 is required")
@requires_kernels
@pytest.mark.parametrize("clip_grad", [0.0, 1.0])
@pytest.mark.parametrize("state_dict_at_step", [None, 3])
def test_deferred_updates_match_serial_step(clip_grad, state_dict_at_step, monkeypatch):
    """Losses, main params and Adam moments match those of the serial step.

    Without clipping they are bitwise identical. With clipping, the deferred path reads the
    clip norm from the bf16 grads in place, whose fp32 summation order can differ from that of
    the serial path's fp32 copies in the last bit of the norm, and so of the clip coefficient;
    MXFP8 rounding of the params amplifies that over the steps. The table-driven cast kernels
    leave the deferred run bitwise unchanged.
    """
    kwargs = dict(
        num_steps=8,
        num_layers=6,
        overlap_param_gather=True,
        overlap_grad_reduce=True,
        use_cute_dsl_multi_tensor=True,
        # bf16 grad buffers: with fp32 ones the reused bf16 param buffer aliases other buckets'
        # grads, so every update would stay at the step end.
        grad_reduce_in_bf16=True,
        clip_grad=clip_grad,
    )
    runs = []
    for deferred, cast_kernels in ((False, False), (True, False), (True, True)):
        # The cast kernels are process-wide once a DDP enables them: start each run without.
        monkeypatch.setattr(cute_dsl_multi_tensor_cast, "_KERNELS", None)
        harness = _DeferredUpdateHarness()
        harness.state_dict_at_step = state_dict_at_step
        harness.setup_method(None)
        try:
            losses = harness._run_test_helper(
                1,
                "mxfp8",
                overlap_param_update_with_forward=deferred,
                use_cute_dsl_multi_tensor_cast=cast_kernels,
                **kwargs,
            )
        finally:
            harness.teardown_method(None)
        runs.append((losses, harness.snapshot, harness.deferred_steps))
    serial, deferred_run, cast_run = runs
    assert serial[2] == 0
    # The first step runs without param-gather hooks, so it updates serially; every later step
    # defers into the next forward, except the one completed by the checkpoint read.
    expected_deferred = kwargs["num_steps"] - 2 - (state_dict_at_step is not None)
    assert deferred_run[2] == cast_run[2] == expected_deferred
    assert len(serial[1]) == len(deferred_run[1]) == len(cast_run[1])
    assert torch.equal(cast_run[0], deferred_run[0])
    for ours, ref in zip(cast_run[1], deferred_run[1]):
        assert torch.equal(ours, ref)
    if clip_grad == 0.0:
        assert torch.equal(deferred_run[0], serial[0])
        for ours, ref in zip(deferred_run[1], serial[1]):
            assert torch.equal(ours, ref)
    else:
        torch.testing.assert_close(deferred_run[0], serial[0], rtol=1e-3, atol=0)
        for ours, ref in zip(deferred_run[1], serial[1]):
            torch.testing.assert_close(ours, ref, rtol=1e-2, atol=1e-5)


def _overlap_optimizer_config(**overrides) -> OptimizerConfig:
    """An optimizer config that meets every requirement of the flag, with ``overrides``."""
    fields = dict(
        overlap_param_update_with_forward=True,
        use_cute_dsl_multi_tensor=True,
        use_distributed_optimizer=True,
        overlap_param_gather=True,
        reuse_grad_buf_for_mxfp8_param_ag=True,
        bf16=True,
    )
    fields.update(overrides)
    return OptimizerConfig(**fields)


@pytest.mark.parametrize(
    "override, requirement",
    [
        (dict(use_cute_dsl_multi_tensor=False), "--use-cute-dsl-multi-tensor"),
        (dict(optimizer="sgd"), "--optimizer adam"),
        (dict(decoupled_weight_decay=False), "decoupled weight decay (AdamW)"),
        (dict(use_distributed_optimizer=False), "--use-distributed-optimizer"),
        (dict(use_layer_wise_distributed_optimizer=True), "--use-distributed-optimizer"),
        (dict(overlap_param_gather=False), "--overlap-param-gather"),
        (dict(reuse_grad_buf_for_mxfp8_param_ag=False), "--reuse-grad-buf-for-mxfp8-param-ag"),
        (dict(bf16=False), "--bf16"),
        (dict(loss_scale=1024.0), "no --loss-scale"),
        (dict(use_precision_aware_optimizer=True), "no --use-precision-aware-optimizer"),
        (dict(optimizer_cuda_graph=True), "no --optimizer-cuda-graph"),
        (dict(embedding_min_norm=1.0), "no --embedding-min-norm"),
    ],
)
def test_optimizer_requirements_fail_at_startup(override, requirement):
    _overlap_optimizer_config().validate()
    with pytest.raises(
        ValueError,
        match=r"--overlap-param-update-with-forward requires .*" + re.escape(requirement),
    ):
        _overlap_optimizer_config(**override).validate()


def _overlap_run_config(run_config):
    """``run_config`` with the flag and everything it requires set."""
    run_config.optimizer = _overlap_optimizer_config()
    run_config.model.transformer.bf16 = True
    run_config.model.transformer.fp8 = "e4m3"
    run_config.ddp.fp8_param_gather = True
    run_config.ddp.overlap_grad_reduce = True
    return run_config


@pytest.mark.parametrize(
    "section, name, value, requirement",
    [
        ("ddp", "grad_reduce_in_fp32", True, "bf16 grads (--grad-reduce-in-bf16)"),
        ("transformer", "cuda_graph_impl", "full_iteration", "no --cuda-graph-impl full_iteration"),
        ("transformer", "mtp_detach_heads", True, "no --mtp-detach-heads"),
    ],
)
def test_requirements_across_sections_fail_at_startup(
    run_config, section, name, value, requirement
):
    cfg = _overlap_run_config(run_config)
    cfg.validate()
    setattr(cfg.model.transformer if section == "transformer" else cfg.ddp, name, value)
    with pytest.raises(
        ValueError,
        match=r"--overlap-param-update-with-forward requires .*" + re.escape(requirement),
    ):
        cfg.validate()


def test_runtime_fallback_warns_once_naming_the_flag_and_why(caplog):
    """A condition only the built optimizer shows keeps the serial step and warns, once."""
    fake = types.SimpleNamespace(
        config=_overlap_optimizer_config(),
        _param_update_plan=None,
        is_stub_optimizer=False,
        defer_grad_cast_to_shares=False,
        grad_scaler=None,
        ddp_config=types.SimpleNamespace(
            use_megatron_fsdp=False,
            overlap_param_gather=True,
            reuse_grad_buf_for_mxfp8_param_ag=True,
        ),
        optimizer=types.SimpleNamespace(),  # not TE's FusedAdam
    )
    with caplog.at_level(logging.WARNING):
        assert DistributedOptimizer._get_param_update_plan(fake) is None
        assert DistributedOptimizer._get_param_update_plan(fake) is None
    assert fake._param_update_plan is False
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
        assert not warnings  # one line, on rank 0
        return
    assert len(warnings) == 1
    assert warnings[0].startswith("--overlap-param-update-with-forward is set but not applied")
    assert "a chained optimizer is not a DistributedOptimizer" in warnings[0]
    assert "no multi_tensor_adam" in warnings[0]


def test_stub_optimizer_falls_back_silently(caplog):
    """A rank without params has nothing to defer: no warning."""
    fake = types.SimpleNamespace(
        config=_overlap_optimizer_config(), _param_update_plan=None, is_stub_optimizer=True
    )
    with caplog.at_level(logging.WARNING):
        assert DistributedOptimizer._get_param_update_plan(fake) is None
    assert fake._param_update_plan is False
    assert not caplog.records
