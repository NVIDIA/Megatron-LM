# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""The consolidated optimizer step tail keeps the values of the passes and reductions it replaces.

* A deferred share's grad-buffer zeroing spares exactly the staging its fused Adam wrote.
* The zero count is taken from the grad-norm read only when the count's regions hold the norm's
  grads and only padding between them.
* The step-tail scalars reduced in one world all-reduce equal the separate reductions, and the
  host grad norm is the float of the device grad norm.
* The params norm from the fused Adam's partials is the L2 norm kernel's over the same params.
* The one-launch quantile update writes the torch chain's biases and bin bounds in place.
* Each flag's requirements fail at startup where the config shows them, and where only the run
  does, the flag warns once, naming itself and the reason, and the step runs as before.

The last three need GPUs (the reduction runs under torchrun); the params norm and the quantile
update also an SM100+ GPU and ``nvidia-cutlass-dsl``.
"""

import importlib
import logging
import re
import types

import numpy as np
import pytest
import torch

from megatron.core.optimizer import OptimizerConfig, cute_dsl_multi_tensor
from megatron.core.optimizer.distrib_optimizer import _grad_ranges_around
from megatron.core.optimizer.optimizer import _element_spans, _spans_fill
from megatron.core.transformer.moe import moe_utils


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


def _bucket(grad_data, param_data):
    return types.SimpleNamespace(grad_data=grad_data, param_data=param_data)


def test_grad_ranges_around_spare_the_staging_only():
    grad = torch.arange(100, dtype=torch.bfloat16)
    staging = [grad[10:20], grad[20:35], grad[60:61]]
    ranges = _grad_ranges_around(_bucket(grad, grad), staging)
    assert [(r.data_ptr() - grad.data_ptr()) // 2 for r in ranges] == [0, 35, 61]
    assert [r.numel() for r in ranges] == [10, 25, 39]
    # Zeroing the ranges then leaves the staging and nothing else.
    for r in ranges:
        r.zero_()
    kept = torch.zeros(100, dtype=torch.bool)
    for s in staging:
        start = (s.data_ptr() - grad.data_ptr()) // 2
        kept[start : start + s.numel()] = True
    assert torch.equal(grad != 0, kept & (torch.arange(100) != 0))


def test_grad_ranges_around_a_separate_param_buffer_zero_everything():
    grad = torch.ones(16, dtype=torch.bfloat16)
    param = torch.ones(16, dtype=torch.bfloat16)
    ranges = _grad_ranges_around(_bucket(grad, param), [param[:8]])
    assert len(ranges) == 1 and ranges[0].data_ptr() == grad.data_ptr() and ranges[0].numel() == 16
    ranges = _grad_ranges_around(_bucket(grad, None), [])
    assert len(ranges) == 1 and ranges[0].numel() == 16


def test_element_spans_merge_adjacent_and_reject_overlaps():
    buf = torch.zeros(64, dtype=torch.bfloat16)
    f32 = torch.zeros(8)
    # Per-param views merge into the region a run covers; order does not matter.
    assert _element_spans([buf[8:16], buf[0:8], f32]) == _element_spans([buf[0:16], f32])
    assert _element_spans([buf[0:8], buf[9:16]]) != _element_spans([buf[0:16]])
    assert _element_spans([buf[0:8], buf[4:12]]) is None
    assert _element_spans([buf[0:0], buf[0:4]]) == _element_spans([buf[0:4]])


def test_zero_count_regions_may_add_only_the_padding_between_norm_grads():
    buf = torch.zeros(64, dtype=torch.bfloat16)
    f32 = torch.zeros(32)
    norm = _element_spans([buf[0:6], buf[8:14], f32[0:5], f32[8:13]])
    # Merged runs over the padded params, and a region spanning the padded fp32 params.
    assert _spans_fill(norm, _element_spans([buf[0:14], f32[0:13]]))
    assert not _spans_fill(norm, _element_spans([buf[0:14]]))  # an fp32 grad not counted
    assert not _spans_fill(norm, _element_spans([buf[0:14], f32[0:13], buf[20:30]]))
    assert not _spans_fill(norm, _element_spans([buf[0:12], f32[0:13]]))  # a grad cut short
    assert not _spans_fill(None, norm)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_host_grad_norm_is_the_device_grad_norm():
    from megatron.training.training import _grad_norm_on_host

    rng = np.random.default_rng(0)
    for _ in range(2000):
        total = float(rng.random() * 10.0 ** rng.integers(-12, 12))
        tokens = int(rng.integers(0, 1 << 22))
        norm = torch.tensor([total], dtype=torch.float64, device="cuda")[0:1].to(torch.float32)
        norm = norm.pow(1.0 / 2)
        num_tokens = torch.tensor(tokens, dtype=torch.int, device="cuda")
        device = norm * (1.0 / torch.clamp(num_tokens, min=1))
        assert device.item() == _grad_norm_on_host(total, tokens), (total, tokens)
        assert norm.item() == _grad_norm_on_host(total, None), total


class _Optimizer:
    """The ChainedOptimizer surface _reduce_step_tail_scalars uses, with set local terms."""

    def __init__(self, norm_term, num_zeros):
        self.norm_term, self.num_zeros = norm_term, num_zeros

    def prepare_grads(self):
        return False

    def local_grad_stats(self):
        return self.norm_term, self.num_zeros

    def set_reduced_grad_stats(self, norm_term, num_zeros):
        self.reduced = (norm_term, num_zeros)
        return norm_term.pow(0.5)


class _Rerun:
    def __init__(self, requested, initial):
        self.rerun_requested, self.initial = requested, initial

    def is_initial_run(self):
        return self.initial

    def set_reduced_rerun_request(self, value):
        self.reduced = value


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPUs")
@pytest.mark.parametrize("initial", [True, False])
def test_step_tail_scalars_equal_the_separate_reductions(initial):
    from megatron.training import training
    from tests.unit_tests.test_utilities import Utils

    Utils.initialize_model_parallel()
    try:
        rank = torch.distributed.get_rank()
        world = torch.distributed.get_world_size()
        norm_term = torch.tensor([0.5 + rank], dtype=torch.float32, device="cuda")
        num_zeros = torch.tensor([10**9 + 7 * rank], dtype=torch.int64, device="cuda")
        num_tokens = torch.tensor(1000 + rank, dtype=torch.int, device="cuda")
        chunk = types.SimpleNamespace(fold_grad_scaling=True, pending_grad_scaling=None)
        expected = {}
        for name, value in (("norm", norm_term), ("zeros", num_zeros), ("tokens", num_tokens)):
            expected[name] = value.clone()
            torch.distributed.all_reduce(expected[name])
        optimizer = _Optimizer(norm_term.clone(), num_zeros.clone())
        rerun = _Rerun(requested=rank == world - 1, initial=initial)
        cfg = types.SimpleNamespace(train=types.SimpleNamespace(exit_duration_in_mins=1e9))
        grad_norm, grad_norm_float = training._reduce_step_tail_scalars(
            cfg, optimizer, rerun, [([chunk], num_tokens)]
        )
        assert optimizer.reduced[0].item() == expected["norm"].item()
        assert optimizer.reduced[1] == expected["zeros"].item()
        assert num_tokens.item() == expected["tokens"].item()
        assert torch.equal(chunk.pending_grad_scaling, 1.0 / torch.clamp(expected["tokens"], min=1))
        assert getattr(rerun, "reduced", None) == (True if initial else None)
        assert training._STEP_TAIL.pop("exit")[0] is False
        assert grad_norm.item() == training._grad_norm_on_host(expected["norm"].item(), None)
        assert grad_norm_float == training._grad_norm_on_host(
            expected["norm"].item(), expected["tokens"].item()
        )
    finally:
        Utils.destroy_model_parallel()


@requires_kernels
def test_params_norm_from_adam_partials_is_the_l2norm_of_the_params():
    from megatron.training.utils.common_utils import _compute_norm_2

    assert cute_dsl_multi_tensor.enable()
    torch.manual_seed(0)
    numels = [70001, 3, 65536 * 2, 4096, 1 << 20]
    grads = [torch.randn(n, device="cuda").bfloat16() for n in numels]
    params = [torch.randn(n, device="cuda") * 0.02 for n in numels]
    moments = [[torch.zeros(n, device="cuda") for n in numels] for _ in range(2)]
    adam = cute_dsl_multi_tensor.prepare_fused_adam(
        grads, params, *moments, [None] * len(numels), numels
    )
    partial = torch.empty(adam.num_chunks, device="cuda")
    adam(1e-3, 0.9, 0.95, 1e-8, 1, 1, 0.1, None, partial, 0, False)
    chunks = np.bincount(adam.chunk_tensors, minlength=len(numels))
    first = np.cumsum(chunks) - chunks
    address = [partial.data_ptr() + 4 * np.arange(f, f + c) for f, c in zip(first, chunks)]
    lists = ([0, 2, 4], [1, 3])
    addrs = torch.from_numpy(np.concatenate([address[i] for ids in lists for i in ids])).cuda()
    seg = torch.tensor([0, sum(chunks[[0, 2, 4]]), adam.num_chunks], device="cuda")
    norms = cute_dsl_multi_tensor.gather_norms(addrs, seg)
    for k, ids in enumerate(lists):
        ref = _compute_norm_2([params[i] for i in ids])
        assert torch.equal(norms[k : k + 1] * norms[k : k + 1], ref), k


@requires_kernels
def test_quantile_update_in_place_follows_the_torch_chain():
    fmg = importlib.import_module("megatron.core.distributed.finalize_model_grads")

    class Router(torch.nn.Module):
        def __init__(self, seed):
            super().__init__()
            g = torch.Generator(device="cuda").manual_seed(seed)
            self.register_buffer("expert_bias", torch.randn(128, device="cuda", generator=g))
            self.register_buffer(
                "qb_histogram",
                torch.randint(0, 50, (128, 1000), device="cuda", generator=g, dtype=torch.int32),
            )
            self.register_buffer("qb_bin_bounds", torch.tensor([-1.5, 2.0], device="cuda"))

    model = torch.nn.Sequential(*[Router(seed) for seed in range(5)])
    model[2].qb_histogram.zero_()  # a router that saw no tokens keeps its bias and bounds
    config = types.SimpleNamespace(moe_router_topk=10, moe_router_quantile_update_cute_dsl=True)
    routers = list(model)
    for step in range(2):
        hist = torch.stack([r.qb_histogram for r in routers])
        ref_bias, ref_bounds = moe_utils.get_updated_expert_bias_with_quantile(
            hist,
            torch.stack([r.qb_bin_bounds for r in routers]),
            torch.stack([r.expert_bias for r in routers]),
            10,
        )
        fmg._update_router_expert_bias_with_quantile([model], config)
        biases = torch.stack([r.expert_bias for r in routers])
        bounds = torch.stack([r.qb_bin_bounds for r in routers])
        torch.testing.assert_close(biases, ref_bias, rtol=0, atol=1e-6)
        torch.testing.assert_close(bounds, ref_bounds, rtol=0, atol=1e-6)
        # The routers now accumulate into views of the one stacked histogram.
        stack = fmg._QB_UPDATE["stack"]
        assert all(r.qb_histogram.data_ptr() == stack[i].data_ptr() for i, r in enumerate(routers))
        for r in routers[:2]:
            r.qb_histogram.add_(3)


def test_rerun_request_reduced_by_the_caller_is_not_reduced_again(monkeypatch):
    from megatron.core.rerun_state_machine import RerunDataIterator, RerunMode, RerunStateMachine

    data = RerunDataIterator(iter([]))
    machine = RerunStateMachine(mode=RerunMode.VALIDATE_RESULTS)
    assert not machine.is_initial_run()
    assert machine.should_run_forward_backward(data)
    assert machine.is_initial_run()
    monkeypatch.setattr(
        machine, "_reduce_any", lambda value: pytest.fail("reduced again over the world")
    )
    machine.set_reduced_rerun_request(False)
    assert not machine.should_run_forward_backward(data)
    assert not machine.is_initial_run()
    disabled = RerunStateMachine(mode=RerunMode.DISABLED)
    assert disabled.should_run_forward_backward(data)
    assert not disabled.is_initial_run()


def _warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


@pytest.mark.parametrize(
    "fields, message",
    [
        (
            dict(coalesce_step_tail_reductions=True, vision_pretraining_type="dino"),
            "--coalesce-step-tail-reductions requires no vision pretraining",
        )
    ],
)
def test_training_section_requirements_fail_at_startup(fields, message):
    from megatron.training.config import TrainingConfig

    TrainingConfig(coalesce_step_tail_reductions=True).validate()
    with pytest.raises(ValueError, match=re.escape(message)):
        TrainingConfig(**fields).validate()


def _step_tail_run_config(run_config):
    """``run_config`` with --coalesce-step-tail-reductions and everything it requires set."""
    run_config.optimizer = OptimizerConfig(use_distributed_optimizer=True)
    run_config.train.coalesce_step_tail_reductions = True
    return run_config


@pytest.mark.parametrize(
    "section, name, value, requirement",
    [
        ("optimizer", "use_distributed_optimizer", False, "--use-distributed-optimizer"),
        ("optimizer", "use_layer_wise_distributed_optimizer", True, "--use-distributed-optimizer"),
        ("transformer", "fp16", True, "no --fp16"),
        ("optimizer", "loss_scale", 1024.0, "no --loss-scale"),
        ("optimizer", "grad_norm_skip_threshold", 10.0, "no --grad-norm-skip-threshold"),
        ("optimizer", "dsa_indexer_clip_grad", 1.0, "no --dsa-indexer-clip-grad"),
        ("transformer", "mtp_detach_heads", True, "no --mtp-detach-heads"),
        (
            "transformer",
            "calculate_per_token_loss",
            True,
            "--fold-per-token-grad-scale with --calculate-per-token-loss",
        ),
    ],
)
def test_coalesce_requirements_fail_at_startup(run_config, section, name, value, requirement):
    cfg = _step_tail_run_config(run_config)
    cfg.validate()
    if name == "fp16":
        cfg.model.transformer.bf16 = False
    setattr(cfg.model.transformer if section == "transformer" else cfg.optimizer, name, value)
    with pytest.raises(
        ValueError, match=r"--coalesce-step-tail-reductions requires .*" + re.escape(requirement)
    ):
        cfg.validate()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPUs")
def test_step_tail_not_supported_warns_why(monkeypatch, caplog):
    from megatron.training import training
    from tests.unit_tests.test_utilities import Utils

    Utils.initialize_model_parallel()
    try:
        monkeypatch.setattr(training, "_STEP_TAIL", {})
        optimizer = types.SimpleNamespace(step_tail_unsupported_reason=lambda: "some reason")
        cfg = types.SimpleNamespace(
            train=types.SimpleNamespace(
                coalesce_step_tail_reductions=True, vision_pretraining_type=None
            )
        )
        with caplog.at_level(logging.WARNING):
            assert not training._step_tail_supported(cfg, optimizer)
            assert not training._step_tail_supported(cfg, optimizer)
        (warning,) = _warnings(caplog)
        assert warning.startswith(
            "--coalesce-step-tail-reductions is set but not applied: some reason"
        )
    finally:
        Utils.destroy_model_parallel()


def test_step_tail_inline_reasons(monkeypatch):
    fmg = importlib.import_module("megatron.core.distributed.finalize_model_grads")

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 8)
    monkeypatch.setattr(fmg, "get_pg_size", lambda group: group)
    folds = [types.SimpleNamespace(fold_grad_scaling=True)]
    tokens = torch.ones(1)
    assert fmg._step_tail_inline_reason(folds, None, 2) is None
    assert fmg._step_tail_inline_reason(folds, tokens, 8) is None
    assert "data-parallel group is not the world" in fmg._step_tail_inline_reason(folds, tokens, 2)
    assert "does not fold" in fmg._step_tail_inline_reason([types.SimpleNamespace()], tokens, 8)


def test_quantile_update_requires_global_batch_quantile_balancing():
    from megatron.core.transformer import TransformerConfig

    with pytest.raises(ValueError, match="--moe-router-quantile-update-cute-dsl requires"):
        TransformerConfig(
            num_layers=2,
            hidden_size=32,
            num_attention_heads=4,
            num_moe_experts=4,
            moe_router_quantile_update_cute_dsl=True,
        )


def test_quantile_update_not_covered_warns_once(monkeypatch, caplog):
    fmg = importlib.import_module("megatron.core.distributed.finalize_model_grads")

    monkeypatch.setattr(fmg, "_QB_UPDATE", {})
    monkeypatch.setattr(fmg, "prepare_quantile_update", lambda *args: None)
    routers = [
        types.SimpleNamespace(
            expert_bias=torch.zeros(4),
            qb_bin_bounds=torch.zeros(2),
            qb_histogram=torch.zeros(4, 10, dtype=torch.int32),
        )
        for _ in range(2)
    ]
    config = types.SimpleNamespace(moe_router_topk=2)
    with caplog.at_level(logging.WARNING):
        assert not fmg._quantile_update_in_place(routers, (), config)
        assert not fmg._quantile_update_in_place(routers, (), config)
    (warning,) = _warnings(caplog)
    assert warning.startswith("--moe-router-quantile-update-cute-dsl is set but not applied")
