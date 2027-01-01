# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact replay of the optimizer-side kernels: gradient-norm and clipping multi-tensor
kernels (TE / apex / local fallback in ``megatron/core/optimizer/clip_grads.py``) and the fused
Adam update. These run once per step on every parameter, so any drift here changes the
whole trajectory even when the model kernels are deterministic.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron.core.distributed import DistributedDataParallelConfig, FullyShardedDataParallel
from megatron.core.optimizer import (
    Adam,
    OptimizerConfig,
    _get_param_groups,
    fully_sharded_optimizer,
    get_megatron_optimizer,
    get_standard_config_overrides,
)
from megatron.core.optimizer.clip_grads import clip_grad_by_total_norm_fp32, get_grad_norm_fp32
from megatron.core.optimizer.cpu_offloading import HybridDeviceOptimizer
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.optimizer.emerging_optimizers import (
    HAVE_EMERGING_OPTIMIZERS,
    TensorParallelMuonH,
    TensorParallelMuonHT,
)
from megatron.core.optimizer.param_norm_constraints import (
    EmbeddingMinNorm,
    ParamNormConstraint,
    ParamNormPlan,
)
from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer import TransformerConfig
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


class TestGradNormAndClip:
    def setup_method(self, method):
        Utils.initialize_model_parallel()

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize("bf16", [False, True])
    @pytest.mark.parametrize("expert", [False, True])
    @pytest.mark.parametrize("duplicate", [False, True])
    @pytest.mark.single_rank
    def test_param_norm_uses_model_precision(self, run_config, bf16, expert, duplicate):
        """Precision selects the weights; replicas contribute only on their owning rank."""
        from megatron.training.utils import common_utils

        run_config.model.transformer.bf16 = bf16
        model = torch.nn.Linear(2, 1, bias=False, device="cuda", dtype=torch.bfloat16)
        model.weight.data.fill_(3)
        model.weight.main_param = torch.full_like(model.weight, 4, dtype=torch.float32)
        model.weight.allreduce = not expert
        model.weight.shared = duplicate
        expected = 0 if duplicate else (2 * (4 if bf16 else 3) ** 2) ** 0.5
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

    @pytest.mark.parametrize(
        "main_grads_dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"]
    )
    def test_fully_sharded_grad_norm_replays(self, main_grads_dtype):
        """Replay the fused Megatron-FSDP v2 gradient norm under side-stream contention."""
        if fully_sharded_optimizer._te_l2_norm is None:
            pytest.skip("Requires Transformer Engine multi-tensor L2")
        seeded()
        config = TransformerConfig(num_layers=1, hidden_size=1024, num_attention_heads=1)
        ddp_config = DistributedDataParallelConfig(
            use_megatron_fsdp=True,
            megatron_fsdp_version=2,
            data_parallel_sharding_strategy="optim_grads_params",
            megatron_fsdp_main_grads_dtype=main_grads_dtype,
        )
        pg_collection = ProcessGroupCollection.use_mpu_process_groups()
        model = FullyShardedDataParallel(
            config=config,
            ddp_config=ddp_config,
            module=torch.nn.Sequential(*(torch.nn.Linear(1024, 1024) for _ in range(4))).cuda(),
            pg_collection=pg_collection,
        )
        optimizer = get_megatron_optimizer(
            OptimizerConfig(optimizer="sgd", lr=0.1), [model], pg_collection=pg_collection
        )
        model(torch.randn(8, 1024, device="cuda")).sum().backward()
        model.finish_grad_sync()

        assert_replays_bit_exact(
            optimizer.get_grad_norm,
            (),
            replays=8,
            backward=False,
            contention=True,
            what="FullyShardedOptimizer.get_grad_norm",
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


@pytest.mark.skipif(
    not HAVE_EMERGING_OPTIMIZERS, reason="emerging_optimizers package is not installed"
)
@pytest.mark.parametrize("optimizer_cls", [TensorParallelMuonH, TensorParallelMuonHT])
@pytest.mark.parametrize("configured_radius", [None, 2.5])
def test_hyperball_muon_update_replays(optimizer_cls, configured_radius):
    """MuonH/HT projection, normalization, update, and retraction are bit-exact."""
    seeded()
    radius = 2.5
    parameter = torch.randn(2048, 1024, device="cuda", dtype=torch.float32)
    parameter.mul_(radius / parameter.norm())
    update = torch.randn_like(parameter)
    pg_collection = ProcessGroupCollection(
        tp=None, expt_tp=None, gtp_remat=None, expt_gtp_remat=None
    )
    optimizer = optimizer_cls(
        params=[torch.nn.Parameter(parameter.clone())],
        lr=0.1,
        momentum=0.0,
        nesterov=False,
        weight_decay=0.0,
        hyperball_radius=configured_radius,
        pg_collection=pg_collection,
        tp_mode="duplicated",
    )

    def hyperball_update(weight, raw_update):
        # Replay starts with fresh weights; exercise lazy radius discovery each time.
        optimizer.reset_parameter_cache()
        if optimizer_cls is TensorParallelMuonHT:
            raw_update = optimizer._project_gradient_to_tangent(weight, raw_update)
        optimizer.pre_weight_update_fn_inplace(weight, raw_update)
        weight.add_(raw_update, alpha=-optimizer.param_groups[0]["lr"])
        optimizer.post_weight_update_fn_inplace(weight)
        return weight, raw_update

    outputs, _ = assert_replays_bit_exact(
        hyperball_update,
        (parameter, update),
        replays=4,
        backward=False,
        contention=True,
        what=optimizer_cls.__name__,
    )
    torch.testing.assert_close(
        outputs["out[0]"].norm(), torch.tensor(radius, device="cuda"), rtol=1e-6, atol=1e-6
    )


@pytest.mark.parametrize("gradient_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("rounding_mode", ["nearest", "stochastic"])
@pytest.mark.single_rank
def test_hybrid_adam_step_replays(gradient_dtype: torch.dtype, rounding_mode: str) -> None:
    """Replay mixed-dtype Adam steps and BF16 writeback with transfer overlap."""
    seeded()
    initial = [
        torch.randn(65536, device="cuda", dtype=dtype)
        for dtype in (torch.bfloat16, torch.bfloat16, torch.bfloat16, torch.float32)
    ]
    gradients = [torch.randn_like(value, dtype=gradient_dtype) for value in initial]

    def run_steps(seed: int = 1234):
        params = [torch.nn.Parameter(value.clone()) for value in initial]
        optimizer = HybridDeviceOptimizer(
            params,
            offload_fraction=0.5,
            cpu_optimizer_cls=torch.optim.AdamW,
            gpu_optimizer_cls=Adam,
            param_update_in_fp32=True,
            overlap_cpu_optimizer_d2h_h2d=True,
            main_params_rounding=rounding_mode,
            main_params_rounding_seed=seed,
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

    if rounding_mode == "stochastic":
        # A different seed must affect BF16 writeback on both owners.
        different_seed = run_steps(seed=1235)
        for index, value in enumerate(initial):
            if value.dtype == torch.bfloat16:
                assert not bytes_equal(
                    reference[index], different_seed[index]
                ), f"BF16 parameter {index} did not change with the rounding seed"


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
        [ParamNormConstraint.rows(embedding, EmbeddingMinNorm(min_norm))],
        [chunk],
        local_range=lambda _: (start, end),
        data_parallel_group=Mock(
            spec=torch.distributed.ProcessGroup, rank=lambda: 0, size=lambda: 2
        ),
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
    param.qkv_split_shapes = list(head_split_shapes)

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


@pytest.mark.single_rank
def test_chained_optimizer_fp16_overflow_step_replays():
    """Two-child FP16 ChainedOptimizer replays bit-exact with lockstep loss scales on overflow."""
    from megatron.core.optimizer.grad_scaler import DynamicGradScaler
    from megatron.core.optimizer.optimizer import (
        ChainedOptimizer,
        Float16OptimizerWithFloat16Params,
    )

    Utils.initialize_model_parallel()
    try:
        seeded()
        shape = (4096,)
        dense_init = torch.randn(shape, device="cuda", dtype=torch.float16)
        expert_init = torch.randn(shape, device="cuda", dtype=torch.float16)
        # Keep finite gradients small enough that multiplying by the 16.0 / 8.0 loss scale
        # stays well within FP16 finite range.
        dense_grad_unscaled = torch.randn(shape, device="cuda", dtype=torch.float16) * 0.25
        expert_grad_step1 = torch.randn(shape, device="cuda", dtype=torch.float16) * 0.25
        expert_grad_step1[0] = float("inf")
        expert_grad_step2 = torch.randn(shape, device="cuda", dtype=torch.float16) * 0.25
        config = OptimizerConfig(optimizer="sgd", lr=0.1, fp16=True, clip_grad=10.0)

        def make_scaler() -> DynamicGradScaler:
            return DynamicGradScaler(
                initial_scale=16.0,
                min_scale=1.0,
                growth_factor=2.0,
                backoff_factor=0.5,
                growth_interval=2,
                hysteresis=1,
            )

        def run_steps(dense0, expert0, dense_grad, expert_overflow_grad, expert_finite_grad):
            dense_param = torch.nn.Parameter(dense0.clone())
            expert_param = torch.nn.Parameter(expert0.clone())
            dense_opt = Float16OptimizerWithFloat16Params(
                torch.optim.SGD([dense_param], lr=0.1),
                config,
                make_scaler(),
                lambda *args, **kwargs: None,
            )
            expert_opt = Float16OptimizerWithFloat16Params(
                torch.optim.SGD([expert_param], lr=0.1),
                config,
                make_scaler(),
                lambda *args, **kwargs: None,
            )
            chained = ChainedOptimizer([dense_opt, expert_opt])

            # Step 1: only the expert child overflows; update is skipped and both scalers back off.
            scale1 = chained.get_loss_scale().half()
            dense_param.grad = dense_grad * scale1
            expert_param.grad = expert_overflow_grad.clone()
            update_successful, grad_norm, num_zeros = chained.step()
            assert update_successful is False
            assert grad_norm is None
            assert num_zeros is None
            assert bytes_equal(dense_param.data, dense0)
            assert bytes_equal(expert_param.data, expert0)
            assert bytes_equal(dense_opt.get_loss_scale(), expert_opt.get_loss_scale())
            assert dense_opt.get_loss_scale().item() == 8.0

            # Step 2: subsequent finite step unscales both children with the synchronized scale.
            chained.zero_grad()
            scale2 = chained.get_loss_scale().half()
            dense_param.grad = dense_grad * scale2
            expert_param.grad = expert_finite_grad * scale2
            update_successful, _, _ = chained.step()
            assert update_successful is True
            assert bytes_equal(dense_opt.get_loss_scale(), expert_opt.get_loss_scale())
            assert dense_opt.get_loss_scale().item() == 8.0

            return {
                "dense_param": dense_param.detach().clone(),
                "expert_param": expert_param.detach().clone(),
                "dense_scale": dense_opt.get_loss_scale().clone(),
                "expert_scale": expert_opt.get_loss_scale().clone(),
            }

        ref_out, _ = assert_replays_bit_exact(
            run_steps,
            (dense_init, expert_init, dense_grad_unscaled, expert_grad_step1, expert_grad_step2),
            replays=4,
            backward=False,
            contention=True,
            what="ChainedOptimizer FP16 one-sided overflow replay",
        )
        assert bytes_equal(ref_out["out.dense_scale"], ref_out["out.expert_scale"])
        assert ref_out["out.dense_scale"].item() == 8.0
        assert not bytes_equal(ref_out["out.dense_param"], dense_init)
        assert not bytes_equal(ref_out["out.expert_param"], expert_init)
    finally:
        Utils.destroy_model_parallel()
