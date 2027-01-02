# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact replay of the optimizer-side kernels: gradient-norm and clipping multi-tensor
kernels (TE / apex / local fallback in ``megatron/core/optimizer/clip_grads.py``) and the fused
Adam update. These run once per step on every parameter, so any drift here changes the
whole trajectory even when the model kernels are deterministic.
"""

import contextlib
import os
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from unittest.mock import Mock

import pytest
import torch

from megatron.core.dist_checkpointing.mapping import DeferredUnscaledTensor
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.optimizer import (
    Adam,
    OptimizerConfig,
    _get_param_groups,
    get_megatron_optimizer,
    get_standard_config_overrides,
)
from megatron.core.optimizer.clip_grads import clip_grad_by_total_norm_fp32, get_grad_norm_fp32
from megatron.core.optimizer.cpu_offloading import HybridDeviceOptimizer
from megatron.core.optimizer.distrib_optimizer import USING_TE_OPTIMIZER, DistributedOptimizer
from megatron.core.optimizer.param_norm_constraints import EmbeddingMinNormRecipe, ParamNormPlan
from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.module import (
    convert_module_to_dtype_except_fp32_marked,
    mark_keep_in_fp32,
)
from megatron.core.utils import is_te_min_version
from megatron.training.tensor_metrics.definitions import L2NormMetric, _fused_l2_norm_impl
from megatron.training.utils.common_utils import _get_param_data
from tests.unit_tests.determinism.kernels.harness import (
    assert_replays_bit_exact,
    bytes_equal,
    seeded,
)
from tests.unit_tests.determinism.utils import RacingStreams
from tests.unit_tests.test_utilities import Utils

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _grads(num=256, seed=7):
    gen = torch.Generator().manual_seed(seed)
    sizes = torch.randint(1000, 400_000, (num,), generator=gen).tolist()
    return [torch.randn(n, device="cuda", dtype=torch.float32) for n in sizes]


@pytest.mark.parametrize("layer_sharded", [False, True])
def test_grouped_muon_replays(layer_sharded):
    """Identical grouped weights, gradients and momentum replay under stream contention."""
    pytest.importorskip("emerging_optimizers")
    from megatron.core.optimizer.emerging_optimizers import TensorParallelMuon
    from megatron.core.optimizer.layer_sharded_muon import LayerShardedMuon

    seeded()
    weight = torch.randn(2, 128, 512, device="cuda")
    gradient = torch.randn_like(weight)

    def run(initial, grad):
        parameter = torch.nn.Parameter(initial.clone())
        parameter.muon_matrix_shape = (256, 512)
        optimizer_type = LayerShardedMuon if layer_sharded else TensorParallelMuon
        kwargs = {"gtp_remat_group": None} if layer_sharded else {}
        optimizer = optimizer_type(
            [parameter],
            lr=0.01,
            momentum=0.95,
            coefficient_type="deepseekv4",
            num_ns_steps=10,
            fp32_matmul_prec="highest",
            **kwargs,
        )
        if layer_sharded:
            optimizer.set_param_ns_homes({})
        # Include an update with nonzero momentum, starting from the same state each replay.
        for _ in range(2):
            parameter.grad = grad.clone()
            optimizer.step()
        return parameter.detach(), optimizer.state[parameter]["momentum_buffer"]

    assert_replays_bit_exact(
        run, (weight, gradient), replays=3, backward=False, contention=True, what="grouped Muon"
    )


class TestGradNormAndClip:
    def setup_method(self, method):
        Utils.initialize_model_parallel()

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize("bf16", [False, True])
    @pytest.mark.parametrize("expert", [False, True])
    @pytest.mark.single_rank
    def test_param_norm_uses_model_precision(self, run_config, bf16, expert):
        """Config-owned precision selects the same weights as the legacy norm path."""
        from megatron.training.utils import common_utils

        run_config.model.transformer.bf16 = bf16
        model = torch.nn.Linear(2, 1, bias=False, device="cuda", dtype=torch.bfloat16)
        model.weight.data.fill_(3)
        model.weight.main_param = torch.full_like(model.weight, 4, dtype=torch.float32)
        model.weight.allreduce = not expert
        expected = (2 * (4 if bf16 else 3) ** 2) ** 0.5
        norms = [common_utils.calc_params_l2_norm(model) for _ in range(3)]
        assert norms == [norms[0]] * 3
        assert norms[0] == pytest.approx(expected)

    @pytest.mark.parametrize("norm_type", [2, float("inf")])
    def test_get_grad_norm_fp32_replays(self, norm_type):
        seeded()
        grads = _grads()

        def fn(*grads):
            return torch.tensor(
                get_grad_norm_fp32(list(grads), norm_type), device="cuda", dtype=torch.float64
            )

        assert_replays_bit_exact(
            fn, tuple(grads), replays=8, backward=False, contention=True, what="get_grad_norm_fp32"
        )

    def test_clip_grad_by_total_norm_replays(self):
        seeded()
        grads = _grads()
        params = []
        for g in grads:
            p = torch.zeros_like(g)
            p.grad = g.clone()
            params.append(p)
        total_norm = get_grad_norm_fp32([p.grad for p in params], 2)

        ref = None
        for i in range(4):
            for p, g in zip(params, grads):
                p.grad.copy_(g)
            with RacingStreams():
                clip_grad_by_total_norm_fp32(params, 1.0, total_norm)
            torch.cuda.synchronize()
            got = [p.grad.clone() for p in params]
            if ref is None:
                ref = got
                continue
            for j, (a, b) in enumerate(zip(ref, got)):
                assert bytes_equal(a, b), f"clipped grad {j} differs on replay {i}"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.single_rank
def test_tensor_metric_l2_replays(monkeypatch, dtype):
    """Replay TE's per-tensor norm outputs through the actual batched metric path."""
    if _fused_l2_norm_impl() is None:
        pytest.skip("TransformerEngine multi-tensor L2 kernel is unavailable")
    seeded()
    # Span many reduction CTAs and include uneven chunk boundaries and small tensors.
    tensors = tuple(
        torch.randn(n, device="cuda", dtype=dtype) for n in (4_194_321, 131_071, 4097, 1)
    )
    metric = L2NormMetric()

    def unexpected_fallback(tensor):
        pytest.fail("Expected the fused multi-tensor L2 path, not the per-tensor fallback")

    monkeypatch.setattr(metric, "contribution", unexpected_fallback)
    assert_replays_bit_exact(
        lambda *values: metric.contribution_batch(values),
        tensors,
        replays=8,
        backward=False,
        contention=True,
        what=f"L2NormMetric.contribution_batch ({dtype})",
    )


@pytest.mark.parametrize("rmsnorm_weight_decay_mult", [None, 0.0, 0.5, 1.0])
@pytest.mark.single_rank
def test_fused_adam_step_replays(monkeypatch, rmsnorm_weight_decay_mult):
    """Replay params and moments with actual RMSNorm grouping and scheduled weight decay."""
    seeded()
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda **_: 1)
    monkeypatch.setattr(
        torch.distributed,
        "all_gather_object",
        lambda output, keys, **_: output.__setitem__(0, keys),
    )
    shapes = [(4096, 4096), (16384, 2048), (2048,), (65536,), (2048,)]
    params0 = [torch.randn(*s, device="cuda", dtype=torch.float32) for s in shapes]
    grads = [torch.randn(*s, device="cuda", dtype=torch.float32) for s in shapes]
    config = OptimizerConfig(
        lr=1e-3, min_lr=0.0, weight_decay=0.1, rmsnorm_weight_decay_mult=rmsnorm_weight_decay_mult
    )

    def run_step():
        params = [torch.nn.Parameter(p.clone()) for p in params0]
        for p, g in zip(params, grads):
            p.grad = g.clone()
        model = torch.nn.Module()
        for name, param in zip(("matrix0", "matrix1", "retention", "vector", "gamma"), params):
            model.register_parameter(name, param)
        model.retention.is_wide_residual_retention_parameter = True
        model.gamma.is_rmsnorm_weight = True
        groups = _get_param_groups([model], config, get_standard_config_overrides(config))
        opt = Adam(
            groups, lr=config.lr, weight_decay=config.weight_decay, betas=(0.9, 0.95), eps=1e-8
        )
        scheduler = OptimizerParamScheduler(
            optimizer=opt,
            init_lr=config.lr,
            max_lr=config.lr,
            min_lr=config.min_lr,
            lr_warmup_steps=0,
            lr_decay_steps=2,
            lr_decay_style="constant",
            start_wd=config.weight_decay,
            end_wd=2 * config.weight_decay,
            wd_incr_steps=2,
            wd_incr_style="linear",
        )
        expected_gamma_mult = rmsnorm_weight_decay_mult or 0.0
        for group in groups:
            for param in group["params"]:
                if param is model.gamma:
                    assert group["weight_decay"] == pytest.approx(0.1 * expected_gamma_mult)
                elif param is model.vector:
                    assert group["weight_decay"] == 0.0
                else:
                    assert group["weight_decay"] == 0.1
        with RacingStreams():
            opt.step()
            scheduler.step(1)
            opt.step()
        torch.cuda.synchronize()
        out = [p.detach().clone() for p in params]
        for p in params:
            state = opt.state[p]
            out += [state[k].clone() for k in sorted(state) if torch.is_tensor(state[k])]
        return out

    ref = run_step()
    for i in range(1, 4):
        got = run_step()
        assert len(got) == len(ref)
        for j, (a, b) in enumerate(zip(ref, got)):
            assert bytes_equal(a, b), f"Adam tensor {j} differs on replay {i}"


@pytest.mark.parametrize(
    "head_split_shapes", [(64,) * 6, (96, 32)], ids=["uniform-heads", "unequal-components"]
)
def test_muon_per_head_orthogonalize_replays(head_split_shapes):
    """Per-head split-QKV Muon: batched Newton-Schulz per head width, replayed under contention."""
    from megatron.core.optimizer import emerging_optimizers

    if not emerging_optimizers.HAVE_EMERGING_OPTIMIZERS:
        pytest.skip("requires emerging-optimizers")
    seeded()
    muon = emerging_optimizers.TensorParallelMuon(
        [torch.nn.Parameter(torch.zeros(1, device="cuda"))],
        split_qkv=True,
        split_qkv_per_head=True,
        is_qkv_fn=lambda p: True,
    )
    num_groups, cols = 8, 1024
    momentum = torch.randn(num_groups * sum(head_split_shapes), cols, device="cuda")
    param = torch.nn.Parameter(torch.empty_like(momentum))
    param.qkv_split_shapes = list(head_split_shapes) * num_groups
    param.qkv_split_heads_are_complete = True

    assert_replays_bit_exact(
        lambda grad: muon.orthogonalize(param, grad),
        (momentum,),
        replays=4,
        backward=False,
        contention=True,
        what=f"per-head Muon {head_split_shapes}",
    )


_FP8_BUFFERS = ("_rowwise_data", "_rowwise_scale_inv", "_columnwise_data", "_columnwise_scale_inv")


def _fp8_buffers(param):
    return [
        getattr(param.data, n) for n in _FP8_BUFFERS if getattr(param.data, n, None) is not None
    ]


def _fp8_param_factory(recipe):
    """Return a builder of empty FP8 params of ``recipe``; skips where the recipe is unsupported."""
    from megatron.training.utils import get_device_arch_version

    try:
        import transformer_engine_torch as tex
        from transformer_engine.pytorch.tensor.float8_blockwise_tensor import Float8BlockQuantizer
        from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer
    except ImportError:
        pytest.skip("requires Transformer Engine quantized tensors")
    arch = get_device_arch_version()
    if recipe == "blockwise" and arch != 9:
        pytest.skip("blockwise FP8 params are supported on Hopper")
    if recipe == "mxfp8" and arch < 10:
        pytest.skip("MXFP8 params need Blackwell")
    quantizer_cls = Float8BlockQuantizer if recipe == "blockwise" else MXFP8Quantizer

    def fp8_param(shape):
        quantizer = quantizer_cls(tex.DType.kFloat8E4M3, rowwise=True, columnwise=True)
        empty = quantizer.make_empty(shape, dtype=torch.bfloat16, device="cuda")
        param = torch.nn.Parameter(empty, requires_grad=False)
        # make_empty leaves the padding of the scale-inverse tensors unset and the quantize
        # kernels do not write it; zero it so that only quantized values are compared.
        for buffer in _fp8_buffers(param):
            buffer.zero_()
        return param

    return fp8_param


@pytest.mark.parametrize("recipe", ["blockwise", "mxfp8"])
def test_whole_param_requantize_replays(recipe):
    """LayerWise whole-param gathers requantize BF16 into FP8 params on every rank."""
    from megatron.core.fp8_utils import requantize_whole_params_from_high_precision

    fp8_param = _fp8_param_factory(recipe)
    seeded()
    shapes = [(1024, 512), (2048, 256), (384, 1024)]
    values = tuple(torch.randn(*shape, device="cuda", dtype=torch.bfloat16) for shape in shapes)

    def requantize(*srcs):
        params = [fp8_param(src.shape) for src in srcs]
        requantize_whole_params_from_high_precision(params, list(srcs))
        return [buffer for param in params for buffer in _fp8_buffers(param)]

    assert_replays_bit_exact(
        requantize,
        values,
        replays=4,
        backward=False,
        contention=True,
        what=f"{recipe} whole-param requantize",
    )


@pytest.mark.parametrize("recipe", ["blockwise", "mxfp8"])
def test_bf16_master_copy_replays(recipe):
    """LayerWise children on the compact layout write FP8 params that no gather
    publishes as Q(bf16(master)); other params take the multi-tensor copy."""
    from megatron.core.fp8_utils import requantize_whole_params_from_high_precision
    from megatron.core.optimizer.optimizer import Float16OptimizerWithFloat16Params

    fp8_param = _fp8_param_factory(recipe)
    seeded()
    shapes = [(1024, 512), (384, 1024), (2048, 256)]
    masters = tuple(torch.randn(*shape, device="cuda") for shape in shapes)

    def copy(quantized_master, gathered_master, plain_master):
        quantized, gathered = fp8_param(quantized_master.shape), fp8_param(gathered_master.shape)
        # The whole-param gather publishes this one; the copy leaves it alone.
        gathered.requantized_by_layer_wise_gather = True
        plain = torch.nn.Parameter(torch.empty_like(plain_master, dtype=torch.bfloat16))
        optimizer = Float16OptimizerWithFloat16Params.__new__(Float16OptimizerWithFloat16Params)
        optimizer.float16_groups = [[quantized, gathered, plain]]
        optimizer.fp32_from_float16_groups = [[quantized_master, gathered_master, plain_master]]
        optimizer._dummy_overflow_buf = torch.zeros(1, dtype=torch.int, device="cuda")
        optimizer._copy_main_params_to_model_params_via_bf16()
        return _fp8_buffers(quantized) + [plain.data]

    got = copy(*masters)
    reference = fp8_param(shapes[0])
    requantize_whole_params_from_high_precision([reference], [masters[0].to(torch.bfloat16)])
    for a, b in zip(got, _fp8_buffers(reference) + [masters[2].to(torch.bfloat16)]):
        assert bytes_equal(a, b), "the copy must write Q(bf16(master))"
    assert_replays_bit_exact(
        copy, masters, replays=4, backward=False, contention=True, what=f"{recipe} master copy"
    )


@pytest.mark.parametrize("gradient_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.single_rank
def test_hybrid_adam_step_replays(gradient_dtype: torch.dtype) -> None:
    """Replay both owners, mixed dtypes and a skipped update with transfer overlap."""
    seeded()
    initial = [
        torch.randn(65536, device="cuda", dtype=dtype)
        for dtype in (torch.bfloat16, torch.bfloat16, torch.bfloat16, torch.float32)
    ]
    gradients = [torch.randn_like(value, dtype=gradient_dtype) for value in initial]

    def run_steps():
        params = [torch.nn.Parameter(value.clone()) for value in initial]
        optimizer = HybridDeviceOptimizer(
            params,
            offload_fraction=0.5,
            cpu_optimizer_cls=torch.optim.AdamW,
            gpu_optimizer_cls=Adam,
            param_update_in_fp32=True,
            overlap_cpu_optimizer_d2h_h2d=True,
            lr=0.01,
        )
        assert len(optimizer.gpu_params_map_cpu_copy) == 2
        assert optimizer.gpu_optimizer is not None
        with RacingStreams():
            for skip in (False, True, False):
                for param, grad in zip(params, gradients):
                    param.decoupled_grad = None if skip else grad.clone()
                optimizer.step()
        torch.cuda.synchronize()
        values = [param.detach().clone() for param in params]
        for param in params:
            state = optimizer.state[param]
            values.extend(
                state[key].clone() for key in sorted(state) if torch.is_tensor(state[key])
            )
        return values

    reference = run_steps()
    for replay in range(1, 4):
        candidate = run_steps()
        assert len(reference) == len(candidate)
        for index, (left, right) in enumerate(zip(reference, candidate)):
            assert bytes_equal(
                left, right
            ), f"Hybrid Adam tensor {index} differs on replay {replay}"


@pytest.mark.parametrize("non_owner_has_main_param", [False, True])
@pytest.mark.single_rank
def test_sharded_param_norm_owner_selection_replays(non_owner_has_main_param):
    """Stale BF16 replicas must not change a norm sourced from owner FP32 masters."""
    owner = torch.nn.Parameter(torch.ones(257, device="cuda", dtype=torch.bfloat16))
    owner.main_param = torch.full((257,), 2.0, device="cuda", dtype=torch.float32)
    owner.main_param_sharded = True
    non_owner = torch.nn.Parameter(torch.ones_like(owner))
    non_owner.main_param_sharded = True
    if non_owner_has_main_param:
        non_owner.main_param = None

    reference = None
    for value in (1.0, 8.0, -16.0, 0.0):
        with torch.no_grad():
            owner.fill_(value)
            non_owner.fill_(-value)
        with RacingStreams():
            owner_data, owner_sharded = _get_param_data(owner, False, True)
            non_owner_data, non_owner_sharded = _get_param_data(non_owner, False, True)
            assert owner_data is owner.main_param
            assert owner_sharded and non_owner_sharded
            assert non_owner_data is None
            norm = torch.linalg.vector_norm(owner_data)
        torch.cuda.synchronize()
        if reference is None:
            reference = norm.clone()
        else:
            assert bytes_equal(reference, norm), "stale model copies changed the owner norm"

    model_data, model_sharded = _get_param_data(non_owner, True, True)
    assert not model_sharded
    assert torch.equal(model_data, non_owner.detach().float())


@pytest.mark.parametrize("end_in_padding", [False, True], ids=["ends_in_row", "ends_in_padding"])
@pytest.mark.single_rank
def test_embedding_min_norm_projection_replays(monkeypatch, end_in_padding):
    """The post-step input-embedding floor is bit-exact on a shard that splits rows.

    The shard starts inside a wide row and ends either inside one or inside two complete GTP
    padding rows. Rows sit exactly at zero, below, at and above the threshold, so both the
    rescaled and the untouched paths are replayed alongside the interval statistics.
    """
    seeded()
    num_rows, padding_rows, row_width, min_norm = 64, 2, 4096, 1.0
    full_master = torch.randn(num_rows + padding_rows, row_width, device="cuda")
    full_master[num_rows:] = 0.0
    full_master[1] = 0.0
    # Single-element rows give exact norms, so the at-threshold row is exactly at it.
    for row, norm in ((2, 0.5 * min_norm), (3, min_norm), (4, 4.0 * min_norm)):
        full_master[row] = 0.0
        full_master[row, row_width // 2] = norm
    full_master[5:num_rows] *= 1e-4  # Below the threshold, so most rows are rescaled.
    valid_numel = num_rows * row_width
    start = row_width // 3
    end = (full_master.numel() if end_in_padding else valid_numel) - row_width // 5
    shard = full_master.flatten()[start:end].clone()

    embedding = torch.nn.Parameter(torch.zeros_like(full_master, dtype=torch.bfloat16))
    # Replay the local shard with an identity reduction across data-parallel ranks.
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *_args, **_kwargs: None)
    embedding.is_word_embedding_parameter = True
    embedding.is_gtp_weight_remat = True
    embedding.group = Mock(spec=torch.distributed.ProcessGroup, rank=lambda: 1, size=lambda: 2)
    embedding.pad_length = padding_rows
    chunk = torch.nn.ParameterList([embedding])
    chunk.config = SimpleNamespace(tensor_model_parallel_size=1, gtp_weight_remat_size=2)
    plan = ParamNormPlan.build(
        EmbeddingMinNormRecipe(min_norm),
        [chunk],
        [embedding],
        local_range=lambda _: (start, end),
        data_parallel_group=Mock(spec=torch.distributed.ProcessGroup, rank=lambda: 0),
        report_metrics=True,
    )
    optimizer = SimpleNamespace(_param_norm_plan=plan)

    def fn(master):
        embedding.main_param = master.clone()
        DistributedOptimizer._post_optimizer_step(optimizer)
        stats = DistributedOptimizer._consume_embedding_min_norm_stats(optimizer)
        return embedding.main_param, stats

    assert_replays_bit_exact(
        fn,
        (shard,),
        replays=8,
        backward=False,
        contention=True,
        what="embedding_min_norm projection",
    )
    projected, stats = fn(shard)
    assert stats[0].item() == num_rows - 4  # Every nonzero row below the threshold.
    # Row 2 has one positive element, so its projected value equals the target norm.
    assert projected[2 * row_width + row_width // 2 - start].item() == 2 * min_norm
    unchanged = torch.zeros(num_rows + padding_rows, dtype=torch.bool, device="cuda")
    unchanged[[0, 1, 3, 4]] = True
    unchanged[num_rows:] = True
    flat_unchanged = unchanged.repeat_interleave(row_width)[start:end]
    assert bytes_equal(projected[flat_unchanged], shard[flat_unchanged])


# Param-group key (overrides, is_expert_parallel, is_dsa_indexer) of the DSA indexer group.
_REMOTE_ONLY_GROUP_KEY = (None, False, True)


@contextlib.contextmanager
def _param_group_populated_on_another_rank():
    """Make the param-group alignment see a group that only another rank populates.

    ``_get_param_groups`` all-gathers the group keys of every rank and gives each rank all
    groups, so a group can be empty on one rank and populated on others, e.g. the DSA indexer
    group on a pipeline stage without indexer layers. This adds that key to this rank's report.
    """
    real_all_gather_object = torch.distributed.all_gather_object
    reports = []

    def all_gather_object(object_list, obj, group=None):
        real_all_gather_object(object_list, obj, group=group)
        report = object_list[0]
        is_group_key_report = (
            isinstance(report, tuple)
            and len(report) == 2
            and isinstance(report[0], list)
            and all(isinstance(key, tuple) for key in report[0])
        )
        if is_group_key_report:
            object_list[0] = (report[0] + [_REMOTE_ONLY_GROUP_KEY], report[1])
            reports.append(object_list[0])

    with mock.patch.object(torch.distributed, "all_gather_object", all_gather_object):
        yield reports
    assert reports, "the param-group alignment did not run"


def _fused_adam_advances_empty_groups() -> bool:
    """Return whether the fused Adam advances ``step`` of a param group without params."""
    probe = torch.nn.Parameter(torch.zeros(1, device="cuda"))
    probe.grad = torch.zeros_like(probe)
    optimizer = Adam([{"params": []}, {"params": [probe]}], lr=0.0)
    optimizer.step()
    return optimizer.param_groups[0].get("step") is not None


def _replay_precision_aware_fp16_chunked_offload() -> None:
    """Replay TE precision-aware FP16 moments + chunked offload across prefetch and restore.

    The optimizer also has a param group without params on this rank. Every group, the empty
    one included, must carry the same ``step`` after each step and after the restore, as TE
    FusedAdam keeps them without chunked offload.
    """
    assert int(os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS", "1")) > 1

    class _MixedDtypeModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # 1536 x 512 x 2 B = 1.5 MiB per FP16/INT16 state tensor (non-power-of-two >= 1 MiB),
            # exercising exact cudaHostAlloc pinned CPU buffers as well as chunked staging.
            self.layers = torch.nn.ModuleList(
                torch.nn.Linear(1536, 512, bias=False) for _ in range(4)
            )
            self.alpha = torch.nn.Parameter(torch.ones(512, dtype=torch.float32))
            mark_keep_in_fp32(self.alpha)

    Utils.initialize_model_parallel(1, 1)
    try:
        # Older TE FusedAdam releases leave the step of empty groups unset; probe the behavior.
        check_empty_group_step = _fused_adam_advances_empty_groups()
        seeded()
        init_weights = [
            torch.randn(512, 1536, device="cuda", dtype=torch.bfloat16) for _ in range(4)
        ]
        init_alpha = torch.randn(512, device="cuda", dtype=torch.float32)
        step_grads = [
            (
                [
                    torch.randn(512, 1536, device="cuda", dtype=torch.float32) * scale
                    for _ in range(4)
                ],
                torch.randn(512, device="cuda", dtype=torch.float32) * scale,
            )
            for scale in (1e-7, 1.0, 1e-3)
        ]

        def build(layer_weights, alpha_weight):
            model = _MixedDtypeModel().cuda()
            convert_module_to_dtype_except_fp32_marked(model, torch.bfloat16)
            with torch.no_grad():
                for layer, weight in zip(model.layers, layer_weights):
                    layer.weight.copy_(weight)
                model.alpha.copy_(alpha_weight)
            ddp_config = DistributedDataParallelConfig(
                use_distributed_optimizer=True, grad_reduce_in_fp32=True
            )
            ddp_model = DistributedDataParallel(
                TransformerConfig(num_attention_heads=1, num_layers=1), ddp_config, model
            )
            opt_config = OptimizerConfig(
                optimizer="adam",
                lr=1e-2,
                bf16=True,
                use_distributed_optimizer=True,
                use_precision_aware_optimizer=True,
                main_params_dtype=torch.float32,
                exp_avg_dtype=torch.float16,
                exp_avg_sq_dtype=torch.float16,
                store_param_remainders=True,
                chunked_optimizer_state_offload=True,
                optimizer_state_offload_chunk_size_mb=1,
            )
            with _param_group_populated_on_another_rank():
                optimizer = get_megatron_optimizer(opt_config, [ddp_model])
            inner = optimizer.chained_optimizers[0].optimizer
            empty_groups = [group for group in inner.param_groups if not group["params"]]
            assert len(empty_groups) == 1 and empty_groups[0]["is_dsa_indexer"]
            return ddp_model, optimizer

        def group_steps(param_groups):
            """Return the step of each checked group, or None where it is unset."""
            return [
                None if group.get("step") is None else int(group["step"])
                for group in param_groups
                if group["params"] or check_empty_group_step
            ]

        def assert_group_steps(param_groups, expected, where):
            steps = group_steps(param_groups)
            assert steps == [expected] * len(steps), (
                f"{where}: param group steps {steps} (params per group "
                f"{[len(group['params']) for group in param_groups]}), expected {expected}"
            )

        def assign_grads(ddp_model, layer_grads, alpha_grad):
            for layer, grad in zip(ddp_model.module.layers, layer_grads):
                layer.weight.main_grad.copy_(grad)
            ddp_model.module.alpha.main_grad.copy_(alpha_grad)

        def run_cycle():
            ddp_a, opt_a = build(init_weights, init_alpha)
            dist_a = opt_a.chained_optimizers[0]
            mgr_a = dist_a._optimizer_state_offloader
            assert mgr_a is not None and len(mgr_a.chunks) >= 2

            with RacingStreams():
                assign_grads(ddp_a, *step_grads[0])
                opt_a.step()
                opt_a.offload_optimizer_state_for_forward()
                assert_group_steps(dist_a.optimizer.param_groups, 1, "first step")

                mgr_a.prefetch_for_step()
                assign_grads(ddp_a, *step_grads[1])
                opt_a.step()
                opt_a.offload_optimizer_state_for_forward()
                assert_group_steps(dist_a.optimizer.param_groups, 2, "second step")

                opt_a.synchronize_optimizer_state_for_checkpoint()

            outer_sd = opt_a.state_dict()
            saved_param_states = []
            for param in dist_a.model_param_group_index_map:
                eager_tensors = dist_a._get_main_param_and_optimizer_states(param)
                deferred_tensors = dist_a._get_main_param_and_optimizer_states(
                    param, defer_unscale=True
                )
                entry = {}
                for key, tensor in eager_tensors.items():
                    if key == "step":
                        continue
                    deferred = deferred_tensors[key]
                    if isinstance(deferred, DeferredUnscaledTensor):
                        assert bytes_equal(deferred.materialize().cpu(), tensor.detach().cpu())
                    entry[key] = tensor.detach().cpu().clone()
                saved_param_states.append(entry)
            raw_inner_sd = mgr_a.optimizer.state_dict()
            inner_sd = {
                "param_groups": raw_inner_sd["param_groups"],
                "state": {
                    idx: {
                        key: value.detach().cpu().clone() if torch.is_tensor(value) else value
                        for key, value in state.items()
                    }
                    for idx, state in raw_inner_sd["state"].items()
                },
            }
            assert_group_steps(inner_sd["param_groups"], 2, "saved inner state dict")

            # Restore into a fresh optimizer via initialize_state_for_loading() (exercising
            # init_state_fn's BF16 vs native FP32 store_param_remainders gating), public
            # load_state_dict(), and load_state_dict_without_device_cast() after prefetch.
            post_w = [layer.weight.detach().clone() for layer in ddp_a.module.layers]
            post_alpha = ddp_a.module.alpha.detach().clone()
            ddp_b, opt_b = build(post_w, post_alpha)
            dist_b = opt_b.chained_optimizers[0]
            mgr_b = dist_b._optimizer_state_offloader
            assert mgr_b is not None

            with RacingStreams():
                mgr_b.initialize_state_for_loading(dist_b.init_state_fn, dist_b.config)
                for model_param, (g_idx, g_ord) in dist_b.model_param_group_index_map.items():
                    shard = dist_b.optimizer.param_groups[g_idx]["params"][g_ord]
                    expected_dtype = (
                        torch.int16 if model_param.dtype == torch.bfloat16 else torch.float32
                    )
                    assert dist_b.optimizer.state[shard]["master_param"].dtype == expected_dtype

                opt_b.load_state_dict(outer_sd)
                for model_param, saved in zip(
                    dist_b.model_param_group_index_map, saved_param_states
                ):
                    dist_b._set_main_param_and_optimizer_states(model_param, saved)

                mgr_b.prefetch_for_step()
                mgr_b.load_state_dict_without_device_cast(inner_sd)
                assert_group_steps(dist_b.optimizer.param_groups, 2, "restore")

                mgr_b.prefetch_for_step()
                assign_grads(ddp_b, *step_grads[2])
                opt_b.step()
                opt_b.offload_optimizer_state_for_forward()
                opt_b.synchronize_optimizer_state_for_checkpoint()
                assert_group_steps(dist_b.optimizer.param_groups, 3, "resumed step")

            torch.cuda.synchronize()
            inner_b = mgr_b.optimizer
            outputs = [param.detach().cpu().clone() for param in ddp_b.parameters()]
            steps = group_steps(inner_b.param_groups)
            outputs.append(torch.tensor([-1 if step is None else step for step in steps]))
            for group in inner_b.param_groups:
                for shard in group["params"]:
                    state = inner_b.state[shard]
                    outputs.extend(
                        state[key].detach().cpu().clone()
                        for key in sorted(state)
                        if torch.is_tensor(state[key])
                    )
                    scales = inner_b._scales.get(shard, {})
                    outputs.extend(
                        scales[key].detach().cpu().clone()
                        for key in sorted(scales)
                        if torch.is_tensor(scales[key])
                    )
            return outputs

        reference = run_cycle()
        for replay in range(1, 4):
            candidate = run_cycle()
            assert len(candidate) == len(reference)
            for idx, (left, right) in enumerate(zip(reference, candidate)):
                assert bytes_equal(
                    left, right
                ), f"Precision-aware FP16 chunked offload tensor {idx} differs on replay {replay}"
    finally:
        Utils.destroy_model_parallel()


def test_precision_aware_fp16_chunked_offload_replays() -> None:
    """Replay TE precision-aware FP16 chunked offload under competing CUDA streams."""
    if not USING_TE_OPTIMIZER or not is_te_min_version("2.1.0.dev0"):
        pytest.skip("Requires Transformer Engine FusedAdam >= 2.1.0.dev0")

    # determinism/__init__.py defaults CUDA_DEVICE_MAX_CONNECTIONS=1 before CUDA starts, which
    # serializes RacingStreams and transfer streams into one hardware queue. Launch a focused
    # subprocess with multiple connections so concurrent H2D/compute/D2H scheduling is exercised.
    if int(os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS", "1")) > 1:
        _replay_precision_aware_fp16_chunked_offload()
        return

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        free_port = sock.getsockname()[1]

    env = os.environ.copy()
    for key in list(env):
        if key.startswith("TORCHELASTIC_") or key in (
            "LOCAL_WORLD_SIZE",
            "GROUP_RANK",
            "ROLE_RANK",
            "ROLE_WORLD_SIZE",
        ):
            env.pop(key)
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        devices = [d.strip() for d in visible.split(",") if d.strip()]
        env["CUDA_VISIBLE_DEVICES"] = devices[local_rank % len(devices)]
    else:
        env["CUDA_VISIBLE_DEVICES"] = str(local_rank % torch.cuda.device_count())
    env["CUDA_DEVICE_MAX_CONNECTIONS"] = "8"
    env["WORLD_SIZE"] = "1"
    env["RANK"] = "0"
    env["LOCAL_RANK"] = "0"
    env["MASTER_ADDR"] = "127.0.0.1"
    env["MASTER_PORT"] = str(free_port)
    root = Path(__file__).resolve().parents[4]
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(root), env.get("PYTHONPATH"))))
    script = (
        "from tests.unit_tests.determinism.kernels.test_optimizer_kernels import "
        "_replay_precision_aware_fp16_chunked_offload; "
        "_replay_precision_aware_fp16_chunked_offload()"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
