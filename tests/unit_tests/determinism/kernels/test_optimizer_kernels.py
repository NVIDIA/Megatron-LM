# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact replay of the optimizer-side kernels: gradient-norm and clipping multi-tensor
kernels (TE / apex / local fallback in ``megatron/core/optimizer/clip_grads.py``) and the fused
Adam update. These run once per step on every parameter, so any drift here changes the
whole trajectory even when the model kernels are deterministic.
"""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.distributed.fsdp.mcore_fsdp_adapter import FullyShardedDataParallel
from megatron.core.fp8_utils import HAVE_TE
from megatron.core.optimizer import (
    Adam,
    OptimizerConfig,
    _get_param_groups,
    get_megatron_optimizer,
    get_standard_config_overrides,
)
from megatron.core.optimizer.clip_grads import clip_grad_by_total_norm_fp32, get_grad_norm_fp32
from megatron.core.optimizer.cpu_offloading import HybridDeviceOptimizer
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.module import Float16Module
from megatron.core.utils import is_te_min_version, is_torch_min_version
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
    def test_param_norm_uses_model_precision(self, monkeypatch, run_config, bf16, expert):
        """Config-owned precision selects the same weights as the legacy norm path."""
        from megatron.training.utils import common_utils

        # Deliberately disagree with legacy args to exercise config ownership.
        monkeypatch.setattr(common_utils, "get_args", lambda: SimpleNamespace(bf16=not bf16))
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


@pytest.mark.parametrize("gradient_dtype", [torch.float32, torch.bfloat16])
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


@pytest.mark.skipif(
    not is_torch_min_version("2.4.0"), reason="Megatron FSDP requires torch >= 2.4.0"
)
@pytest.mark.skipif(
    not (HAVE_TE and is_te_min_version("2.1.0")), reason="Precision-aware Adam requires TE >= 2.1"
)
class TestFSDPPrecisionAwareAdam:
    def setup_method(self, method):
        Utils.initialize_model_parallel()

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize(
        "model_dtype,master_dtype,store_param_remainders",
        [
            pytest.param(torch.float16, torch.float32, False, id="fp16_fp32_master"),
            pytest.param(torch.bfloat16, torch.float32, False, id="bf16_fp32_master"),
            pytest.param(torch.bfloat16, torch.float32, True, id="bf16_int16_remainder"),
            pytest.param(torch.bfloat16, torch.float16, False, id="scaled_fp16_fallback"),
        ],
    )
    def test_step_replays(self, model_dtype, master_dtype, store_param_remainders):
        """Replay FSDP v1's decoupled Adam updates without an FSDP main buffer."""
        config = TransformerConfig(
            num_layers=1,
            hidden_size=256,
            num_attention_heads=4,
            bf16=model_dtype == torch.bfloat16,
            fp16=model_dtype == torch.float16,
        )
        pg_collection = ProcessGroupCollection.use_mpu_process_groups()

        def run_steps():
            seeded()
            module = torch.nn.Sequential(
                torch.nn.Linear(256, 512, bias=False), torch.nn.Linear(512, 16, bias=False)
            ).cuda()
            model = FullyShardedDataParallel(
                config=config,
                ddp_config=DistributedDataParallelConfig(
                    use_megatron_fsdp=True,
                    data_parallel_sharding_strategy="optim_grads_params",
                    megatron_fsdp_main_params_dtype=None,
                    megatron_fsdp_main_grads_dtype=torch.float32,
                    megatron_fsdp_use_decoupled_grad=True,
                ),
                module=Float16Module(config, module),
                fsdp_unit_modules=[torch.nn.Linear],
                pg_collection=pg_collection,
            )
            try:
                optimizer_config = OptimizerConfig(
                    lr=1e-3,
                    bf16=config.bf16,
                    fp16=config.fp16,
                    loss_scale=1.0 if config.fp16 else None,
                    use_distributed_optimizer=True,
                    use_precision_aware_optimizer=True,
                    main_params_dtype=master_dtype,
                    store_param_remainders=store_param_remainders,
                )

                def build_optimizer():
                    return get_megatron_optimizer(
                        optimizer_config,
                        [model],
                        use_gloo_process_groups=False,
                        pg_collection=pg_collection,
                    )

                if master_dtype == torch.float16:
                    with pytest.warns(UserWarning, match="disables TE master weights"):
                        optimizer = build_optimizer()
                else:
                    optimizer = build_optimizer()
                assert optimizer.optimizer.master_weights == (master_dtype == torch.float32)
                assert optimizer.optimizer.use_decoupled_grad
                snapshots = []
                for step in range(3):
                    optimizer.zero_grad()
                    model(torch.zeros(1, 256, device="cuda", dtype=model_dtype)).sum().backward()
                    model.finish_grad_sync()
                    for group in optimizer.optimizer.param_groups:
                        for param in group["params"]:
                            gradient = param.decoupled_grad
                            local_gradient = (
                                gradient.to_local() if hasattr(gradient, "to_local") else gradient
                            )
                            values = torch.arange(local_gradient.numel(), device="cuda")
                            local_gradient.copy_(
                                ((values % 17 - 8).float() * (step + 1) / 128).view_as(
                                    local_gradient
                                )
                            )
                    success, _, _ = optimizer.step()
                    assert success
                    assert optimizer.state
                    for param, state in optimizer.state.items():
                        assert {"exp_avg", "exp_avg_sq"} <= state.keys()
                        assert ("master_param" in state) == optimizer.optimizer.master_weights
                        for key in ("exp_avg", "exp_avg_sq"):
                            moment = state[key]
                            if hasattr(moment, "to_local"):
                                moment = moment.to_local()
                            assert torch.count_nonzero(moment) > 0
                        tensors = {"param": param, **state}
                        if optimizer.optimizer.master_weights:
                            assert state["master_param"].dtype == (
                                torch.int16 if store_param_remainders else torch.float32
                            )
                            tensors["unscaled_master"] = optimizer.optimizer.get_unscaled_state(
                                param, "master_param"
                            )
                        snapshots.append(
                            {
                                key: (value.to_local() if hasattr(value, "to_local") else value)
                                .detach()
                                .clone()
                                for key, value in tensors.items()
                                if torch.is_tensor(value)
                            }
                        )
                return snapshots
            finally:
                model.stop_communication()

        assert_replays_bit_exact(
            run_steps,
            (),
            replays=4,
            backward=False,
            contention=True,
            what="FSDP precision-aware Adam",
        )


@pytest.mark.parametrize("end_in_padding", [False, True], ids=["ends_in_row", "ends_in_padding"])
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

    embedding = torch.nn.Parameter(
        torch.zeros_like(full_master, dtype=torch.bfloat16), requires_grad=False
    )
    optimizer = SimpleNamespace(
        config=SimpleNamespace(embedding_min_norm=min_norm),
        _word_embedding_params=[embedding],
        _embedding_min_norm_stats=None,
        model_param_gbuf_map={embedding: object()},
        data_parallel_group=SimpleNamespace(rank=lambda: 0),
        distributed_optimizer_instance_id=0,
        _get_model_param_range_map=lambda _: {"param": SimpleNamespace(start=start, end=end)},
    )
    # A single data-parallel rank owns the whole shard, so the row-sum all-reduce is identity.
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        "megatron.core.optimizer.distrib_optimizer.tensor_parallel.gtp_local_pad_zero_count",
        lambda *_: padding_rows * row_width,
    )
    optimizer._embedding_min_norm_states = DistributedOptimizer._build_embedding_min_norm_states(
        optimizer
    )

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
    unchanged = torch.zeros(num_rows + padding_rows, dtype=torch.bool, device="cuda")
    unchanged[[0, 1, 3, 4]] = True
    unchanged[num_rows:] = True
    flat_unchanged = unchanged.repeat_interleave(row_width)[start:end]
    assert bytes_equal(projected[flat_unchanged], shard[flat_unchanged])
