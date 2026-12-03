# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""The consolidated optimizer step tail keeps the values of the passes and reductions it replaces.

* A deferred share's grad-buffer zeroing spares exactly the staging its fused Adam wrote.
* The zero count is taken from the grad-norm read only when the count's regions hold the norm's
  grads and only padding between them.
* The step-tail scalars reduced in one world all-reduce equal the separate reductions, eager and
  replayed from the step tail's CUDA graph, and the host grad norm is the float of the device
  grad norm.
* With the device predicate, the replayed step tail withholds the update on every rank (the
  fused Adam's skip flag) when any rank flags a non-finite grad or requests a rerun, and its
  scalars are read after the step, where a withheld update fails.
* The params norm from the fused Adam's partials is the L2 norm kernel's over the same params,
  and an fp32 param of a DistributedOptimizer is read from its shard.
* The one-launch quantile update writes the torch chain's biases and bin bounds in place.
* Each flag's requirements fail at startup where the config shows them, and where only the run
  does, the flag warns once, naming itself and the reason, and the step runs as before.

The GPU tests need GPUs (the reduction runs under torchrun); the norm launches and the quantile
update also an SM100+ GPU and ``nvidia-cutlass-dsl``.
"""

import gc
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
    """The ChainedOptimizer surface _StepTail uses: local terms read from its tensors, and the
    grad norm and Adam grad scale as device ops on the reduced term."""

    def __init__(self, norm_term, num_zeros, nonfinite=None):
        self.norm_term, self.num_zeros, self.nonfinite = norm_term, num_zeros, nonfinite
        self.inner = types.SimpleNamespace(
            grads_cast_in_shares=True,
            adam_grad_scale=None,
            update_skip_flag=None,
            get_parameters=lambda: [None],
        )
        self.chained_optimizers = [self.inner]
        self.prepared = 0

    def prepare_grads(self):
        self.prepared += 1
        self.inner.adam_grad_scale = None
        return False

    def local_grad_stats(self):
        return self.norm_term * 1.0, self.num_zeros + 0

    def local_grad_stats_launcher(self, with_nonfinite=False):
        if not with_nonfinite:
            return self.local_grad_stats
        return lambda: self.local_grad_stats() + (self.nonfinite + 0,)

    def reduced_grad_norm(self, norm_term):
        return norm_term.pow(0.5)

    def prepare_adam_grad_scales(self, grad_norm):
        self.inner.adam_grad_scale = 1.0 / (grad_norm + 1.0e-6)

    def set_reduced_num_zeros(self, num_zeros):
        self.reduced_zeros = num_zeros


class _Rerun:
    def __init__(self, initial):
        self.rerun_requested, self.initial = False, initial

    def is_initial_run(self):
        return self.initial

    def set_reduced_rerun_request(self, value):
        self.reduced = value


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPUs")
@pytest.mark.parametrize("initial", [True, False])
def test_step_tail_equals_the_separate_reductions_eager_captured_and_replayed(initial):
    """Every call, eager (the first two), capturing (the third) and replaying, reduces this
    step's terms, runs this step's deferred tail and sets this step's host state, from inputs
    that change in place (the norm and zero terms) or move (the token count) between steps."""
    from megatron.core.distributed.finalize_model_grads import DeferredStepTail
    from megatron.training import training
    from tests.unit_tests.test_utilities import Utils

    Utils.initialize_model_parallel()
    try:
        rank = torch.distributed.get_rank()
        world = torch.distributed.get_world_size()
        norm_term = torch.zeros(1, dtype=torch.float32, device="cuda")
        num_zeros = torch.zeros(1, dtype=torch.int64, device="cuda")
        optimizer = _Optimizer(norm_term, num_zeros)
        rerun = _Rerun(initial)
        chunk = types.SimpleNamespace(fold_grad_scaling=True, pending_grad_scaling=None)
        tail_runs = torch.zeros(1, dtype=torch.int64, device="cuda")
        runner = training._StepTail()
        cfg = types.SimpleNamespace(
            train=types.SimpleNamespace(
                exit_duration_in_mins=1e9,
                step_tail_cuda_graph=True,
                step_tail_device_predicate=False,
            ),
            logger=types.SimpleNamespace(timing_log_level=0),
        )
        for step in range(6):
            norm_term.fill_(0.5 + rank + step)
            num_zeros.fill_(10**9 + 7 * rank + step)
            num_tokens = torch.tensor(1000 + rank + 3 * step, dtype=torch.int, device="cuda")
            rerun.rerun_requested = rank == world - 1 and step % 2 == 0
            expected = {}
            for name, value in (("norm", norm_term), ("zeros", num_zeros), ("tokens", num_tokens)):
                expected[name] = value.clone()
                torch.distributed.all_reduce(expected[name])
            tail = DeferredStepTail([chunk], num_tokens, lambda tokens: tail_runs.add_(tokens))
            grad_norm, grad_norm_float = runner(cfg, optimizer, rerun, [tail])
            if step == training._StepTail.WARMUP_CALLS:
                assert (runner.graph is not None) == (
                    training.multi_tensor_scale_tensor_impl is not None
                )
            scaling = 1.0 / torch.clamp(expected["tokens"], min=1)
            reference = expected["norm"].pow(0.5)
            assert torch.equal(grad_norm, reference), step
            assert torch.equal(chunk.pending_grad_scaling, scaling), step
            assert torch.equal(optimizer.inner.adam_grad_scale, 1.0 / (reference + 1.0e-6))
            assert optimizer.reduced_zeros == expected["zeros"].item(), step
            assert optimizer.prepared == step + 1
            assert getattr(rerun, "reduced", None) == ((step % 2 == 0) if initial else None)
            rerun.__dict__.pop("reduced", None)
            assert training._STEP_TAIL.pop("exit")[0] is False
            assert grad_norm_float == training._grad_norm_on_host(
                expected["norm"].item(), expected["tokens"].item()
            )
            ran = sum(1000 + rank + 3 * k for k in range(step + 1))
            assert tail_runs.item() == ran, step
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPUs")
def test_step_tail_device_predicate_withholds_the_update_and_reads_after_the_step():
    """Eager calls read their scalars at once and leave the update to the host; from the
    capture on, the graph sets the fused Adam's skip flag on every rank from the world's
    non-finite flags and the rerun request, a replay returns a readback, and reading a withheld
    step fails on every rank."""
    from megatron.core.distributed.finalize_model_grads import DeferredStepTail
    from megatron.training import training
    from tests.unit_tests.test_utilities import Utils

    if training.multi_tensor_scale_tensor_impl is None:
        pytest.skip("the step tail is captured only with TE's multi_tensor_scale_tensor")
    Utils.initialize_model_parallel()
    try:
        rank = torch.distributed.get_rank()
        world = torch.distributed.get_world_size()
        norm_term = torch.zeros(1, dtype=torch.float32, device="cuda")
        num_zeros = torch.zeros(1, dtype=torch.int64, device="cuda")
        nonfinite = torch.zeros(1, dtype=torch.int32, device="cuda")
        optimizer = _Optimizer(norm_term, num_zeros, nonfinite)
        rerun = _Rerun(True)
        chunk = types.SimpleNamespace(fold_grad_scaling=True, pending_grad_scaling=None)
        runner = training._StepTail()
        cfg = types.SimpleNamespace(
            train=types.SimpleNamespace(
                exit_duration_in_mins=1e9,
                step_tail_cuda_graph=True,
                step_tail_device_predicate=True,
            ),
            logger=types.SimpleNamespace(timing_log_level=0),
        )
        # step: (clip read flags on the last rank, rerun on the last rank) -- each withheld
        # once the graph decides.
        faults = {4: (True, False), 8: (False, True)}
        for step in range(10):
            clip, request = faults.get(step, (False, False))
            norm_term.fill_(0.5 + rank + step)
            num_zeros.fill_(10**9 + 7 * rank + step)
            nonfinite.fill_(int(clip and rank == world - 1))
            num_tokens = torch.tensor(1000 + rank + 3 * step, dtype=torch.int, device="cuda")
            rerun.rerun_requested = request and rank == world - 1
            expected = {}
            for name, value in (("norm", norm_term), ("zeros", num_zeros), ("tokens", num_tokens)):
                expected[name] = value.clone()
                torch.distributed.all_reduce(expected[name])
            tail = DeferredStepTail([chunk], num_tokens, lambda tokens: None)
            grad_norm, readback = runner(cfg, optimizer, rerun, [tail])
            reference = expected["norm"].pow(0.5)
            assert torch.equal(grad_norm, reference), step
            host_norm = training._grad_norm_on_host(
                expected["norm"].item(), expected["tokens"].item()
            )
            if step < training._StepTail.WARMUP_CALLS + 1:
                # Eager and capturing calls: read now, update left to the host as at HEAD.
                assert readback == host_norm, step
                assert optimizer.reduced_zeros == expected["zeros"].item(), step
                assert rerun.reduced is False
                del rerun.reduced
                if step < training._StepTail.WARMUP_CALLS:
                    assert optimizer.inner.update_skip_flag is None
                    continue
                assert optimizer.inner.update_skip_flag is runner.skip
                assert runner.skip.item() == 0
                continue
            assert isinstance(readback, training._StepTailReadback), step
            assert optimizer.reduced_zeros is readback
            assert getattr(rerun, "reduced", False) is False
            rerun.__dict__.pop("reduced", None)
            withheld = step in faults
            assert runner.skip.item() == int(withheld), step
            if withheld:
                with pytest.raises(RuntimeError, match="withheld") as raised:
                    readback.for_log(True)
                del raised  # its traceback holds the graph: free it before the teardown
                continue
            zeros = float(np.float32(expected["zeros"].item()))
            assert readback.for_log(True) == (host_norm, zeros), step
            assert training._STEP_TAIL.pop("exit")[0] is False
    finally:
        # The graph holds a captured all-reduce: destroy it before its process group.
        runner = readback = None
        gc.collect()
        torch.cuda.synchronize()
        Utils.destroy_model_parallel()


def test_params_norm_reads_an_fp32_param_from_its_optimizer_shard():
    from megatron.training.utils.common_utils import _get_param_data

    param = torch.nn.Parameter(torch.ones(8))
    assert _get_param_data(param, False, True)[1] is False  # no DistributedOptimizer: HEAD
    param.params_norm_shard = None  # another rank holds its shard
    assert _get_param_data(param, False, True) == (None, True)
    param.params_norm_shard = param.detach().view(-1)[2:6]
    data, sharded = _get_param_data(param, False, True)
    assert sharded and data is param.params_norm_shard


@requires_kernels
def test_prepared_l2norm_nonzeros_replays_the_per_call_launch():
    """The prepared norm-and-nonzeros launch, captured in a CUDA graph and replayed over tensors
    changed in place, gives the per-call launch's values bitwise, and flags a NaN / Inf."""
    assert cute_dsl_multi_tensor.enable()
    torch.manual_seed(0)
    numels = [70001, 3, 65536 * 2, 4096]
    tensors = [torch.randn(n, device="cuda").bfloat16() for n in numels]
    tensors += [torch.randn(1000, device="cuda")]
    noop = torch.zeros(1, dtype=torch.int, device="cuda")
    launch = cute_dsl_multi_tensor.prepare_l2norm_nonzeros(tensors)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        norm, nonzeros, nonfinite = launch()
    # The graph reads the launcher's table: only the launcher keeps it alive.
    gc.collect()
    torch.cuda.empty_cache()
    scratch = [torch.full((1 << 20,), 7, device="cuda") for _ in range(8)]
    for step in range(3):
        for t in tensors:
            t.copy_(torch.randn_like(t, dtype=torch.float32).to(t.dtype))
            t[:: step + 2].zero_()
        graph.replay()
        ref_norm, ref_nonzeros = cute_dsl_multi_tensor.l2norm_nonzeros(tensors, noop)
        assert torch.equal(norm, ref_norm), step
        assert torch.equal(nonzeros, ref_nonzeros), step
        assert nonfinite.item() == 0, step
    # One NaN, then one -Inf, anywhere in the list sets the flag; the next clean read clears it.
    for value, (t, i) in ((float("nan"), (0, 69999)), (float("-inf"), (4, 3)), (None, (0, 0))):
        if value is not None:
            saved = tensors[t][i].clone()
            tensors[t][i] = value
        graph.replay()
        assert nonfinite.item() == (value is not None), value
        if value is not None:
            tensors[t][i] = saved
    del scratch, launch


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
        ),
        (dict(step_tail_cuda_graph=True), "--step-tail-cuda-graph requires --coalesce-step-tail"),
        (
            dict(coalesce_step_tail_reductions=True, step_tail_device_predicate=True),
            "--step-tail-device-predicate requires --step-tail-cuda-graph",
        ),
    ],
)
def test_training_section_requirements_fail_at_startup(fields, message):
    from megatron.training.config import TrainingConfig

    TrainingConfig(
        coalesce_step_tail_reductions=True,
        step_tail_cuda_graph=True,
        step_tail_device_predicate=True,
    ).validate()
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


def test_step_tail_cuda_graph_requirements_fail_at_startup(run_config):
    cfg = _step_tail_run_config(run_config)
    cfg.train.step_tail_cuda_graph = True
    cfg.logger.timing_log_level = 1
    with pytest.raises(ValueError) as raised:
        cfg.validate()
    assert str(raised.value) == (
        "--step-tail-cuda-graph requires --overlap-param-update-with-forward, "
        "--log-num-zeros-in-grad, --timing-log-level 0"
    )


@pytest.mark.parametrize(
    "timing_log_level, scale_impl, cast_in_shares, reason",
    [
        (1, object(), True, "--timing-log-level is above 0"),
        (0, None, True, "Transformer Engine has no multi_tensor_scale_tensor"),
        (0, object(), False, "--overlap-param-update-with-forward did not apply"),
    ],
)
@pytest.mark.parametrize("predicate", [False, True])
def test_step_tail_not_captured_warns_why(
    monkeypatch, caplog, timing_log_level, scale_impl, cast_in_shares, reason, predicate
):
    from megatron.training import training

    monkeypatch.setattr(training, "multi_tensor_scale_tensor_impl", scale_impl)
    runner = training._StepTail()
    runner.cast_in_shares = cast_in_shares
    cfg = types.SimpleNamespace(
        train=types.SimpleNamespace(step_tail_device_predicate=predicate),
        logger=types.SimpleNamespace(timing_log_level=timing_log_level),
    )
    with caplog.at_level(logging.WARNING):
        assert runner._try_capture(cfg, None, None, 0, None, None) is None
    (warning,) = _warnings(caplog)
    assert warning.startswith("--step-tail-cuda-graph")
    assert ("--step-tail-device-predicate" in warning) == predicate
    assert "is set but not applied" in warning and reason in warning


def test_step_tail_without_the_fused_grad_read_runs_eagerly_and_warns(monkeypatch, caplog):
    from megatron.training import training

    monkeypatch.setattr(training, "multi_tensor_scale_tensor_impl", object())
    runner = training._StepTail()
    runner.cast_in_shares = True
    eager = object()
    monkeypatch.setattr(runner, "_device", lambda *args: eager)
    optimizer = types.SimpleNamespace(
        prepare_grads=lambda: False,
        local_grad_stats_launcher=lambda with_nonfinite: None,
        local_grad_stats=None,
    )
    cfg = types.SimpleNamespace(
        train=types.SimpleNamespace(step_tail_device_predicate=True),
        logger=types.SimpleNamespace(timing_log_level=0),
    )
    with caplog.at_level(logging.WARNING):
        assert runner._try_capture(cfg, optimizer, None, 0, None, None) is eager
    (warning,) = _warnings(caplog)
    assert "--step-tail-device-predicate" in warning
    assert "cannot read the grad norm and the zero count" in warning
    assert runner.graph is None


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
