# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Parameter-gather storage, publication, and the next gradient accumulation."""

import os
from unittest import mock

import pytest
import torch
from packaging.version import Version

from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.distributed import param_and_grad_buffer as pgb
from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer import TransformerConfig
from tests.unit_tests.test_layer_wise_optimizer import (
    _assert_params_equal,
    _create,
    _layer_wise,
    _train_step,
)
from tests.unit_tests.test_utilities import Utils


@pytest.fixture
def model_parallel():
    Utils.initialize_model_parallel()
    try:
        if torch.distributed.get_world_size() < 2:
            pytest.skip("Requires multiple optimizer owners")
        yield
    finally:
        Utils.destroy_model_parallel()


def test_receive_storage_prioritizes_live_parameter_storage():
    """A compatible model buffer remains authoritative even when gradients are available."""
    param = torch.arange(16, device="cuda", dtype=torch.bfloat16)
    grad = torch.full((32,), 17, device="cuda", dtype=torch.float32)
    receive, borrowed = pgb._resolve_param_gather_storage(
        param, grad, dtype=torch.bfloat16, numel=16
    )
    assert receive.data_ptr() == param.data_ptr()
    assert borrowed is None
    receive.add_(1)
    torch.testing.assert_close(
        param, torch.arange(1, 17, device="cuda"), rtol=0, atol=0, check_dtype=False
    )
    assert torch.all(grad == 17)


@pytest.mark.parametrize("grad_kind", ["sufficient", "too_small", "noncontiguous", "unavailable"])
def test_staging_storage_borrows_only_usable_gradient_bytes(grad_kind):
    """Capacity/layout failures allocate an independent, fixed receive workspace."""
    backing = torch.full((32,), 17, device="cuda", dtype=torch.float32)
    grad = backing[:2] if grad_kind == "too_small" else backing
    if grad_kind == "noncontiguous":
        grad = backing[::2]
    before = backing.view(torch.uint8).clone()
    receive, borrowed = pgb._resolve_param_gather_storage(
        None, grad, dtype=torch.bfloat16, numel=12, allow_grad_reuse=grad_kind != "unavailable"
    )
    assert receive.dtype == torch.bfloat16 and receive.numel() == 12
    if grad_kind == "sufficient":
        assert receive.data_ptr() == backing.data_ptr()
        assert borrowed.data_ptr() == receive.data_ptr()
        receive.fill_(3)
        borrowed.zero_()
        raw = backing.view(torch.uint8)
        assert torch.count_nonzero(raw[:24]) == 0
        torch.testing.assert_close(raw[24:], before[24:], rtol=0, atol=0)
    else:
        assert borrowed is None
        assert receive.untyped_storage().data_ptr() != backing.untyped_storage().data_ptr()
        receive.fill_(3)
        torch.testing.assert_close(backing.view(torch.uint8), before, rtol=0, atol=0)


def _independent_workspace_resolver(resolve):
    def independent(param_data, grad_data, *, dtype, numel, allow_grad_reuse=True):
        return resolve(param_data, grad_data, dtype=dtype, numel=numel, allow_grad_reuse=False)

    return independent


@pytest.mark.launch_on_gb200
@pytest.mark.skipif(
    Version(os.getenv("NVIDIA_PYTORCH_VERSION", "24.01")) <= Version("25.05"),
    reason="LayerWise optimizer is not supported on LTS",
)
@pytest.mark.parametrize("overlap", [False, True])
def test_compact_auto_storage_matches_independent_workspace(model_parallel, overlap, monkeypatch):
    """Synchronous and overlapped DDP gathers train identically with either receive storage."""
    kwargs = dict(
        param_layout="compact",
        overlap_param_gather=overlap,
        grad_reduce_in_fp32=True,
        bucket_size=4096,
    )
    model, optimizer, _ = _create(**kwargs)
    with mock.patch.object(
        pgb,
        "_resolve_param_gather_storage",
        _independent_workspace_resolver(pgb._resolve_param_gather_storage),
    ):
        reference, reference_optimizer, _ = _create(copy_from=model, **kwargs)

    for candidate, borrowed in ((model, True), (reference, False)):
        compact = [
            bucket
            for group in candidate.bucket_groups
            if group.num_optimizer_shards is None
            for bucket in group.buckets
        ]
        assert compact
        for bucket in compact:
            assert (bucket.borrowed_grad_data is not None) == borrowed
            aliases_grad = (
                bucket.param_gather_data.untyped_storage().data_ptr()
                == bucket.grad_data.untyped_storage().data_ptr()
            )
            assert aliases_grad == borrowed

    def optimizer_owned_gather_is_unexpected():
        pytest.fail("DDP compact gathers must be dispatched by bucket groups")

    for opt in (optimizer, reference_optimizer):
        monkeypatch.setattr(
            _layer_wise(opt), "allgather_params", optimizer_owned_gather_is_unexpected
        )
    receive_pointers = [
        bucket.param_gather_data.data_ptr()
        for group in model.bucket_groups
        for bucket in group.buckets
    ]
    for step in range(3):
        norm = _train_step(model, optimizer, step)
        reference_norm = _train_step(reference, reference_optimizer, step)
        assert norm == reference_norm
        _assert_params_equal(model, reference, msg=f"step {step}")
        for actual, expected in zip(model.parameters(), reference.parameters()):
            assert torch.equal(
                actual.detach().contiguous().view(torch.uint8),
                expected.detach().contiguous().view(torch.uint8),
            )
        assert receive_pointers == [
            bucket.param_gather_data.data_ptr()
            for group in model.bucket_groups
            for bucket in group.buckets
        ]
        for group in model.bucket_groups:
            for bucket in group.buckets:
                if bucket.borrowed_grad_data is not None:
                    assert torch.count_nonzero(bucket.borrowed_grad_data) == 0

    # Checkpoint/eval refresh must reset completed dispatch state before publishing changed
    # masters. A second force-sync, without a new update, must then retain those weights.
    for _ in range(2):
        before = [param.detach().clone() for param in model.parameters()]
        for opt in (optimizer, reference_optimizer):
            with torch.no_grad():
                for group in opt.param_groups:
                    for param in group["params"]:
                        param.add_(0.125)
            opt.quantize_and_sync_model_params_from_main_params()
        model.start_param_sync(force_sync=True)
        _assert_params_equal(model, reference, msg="explicit master refresh")
        assert any(not torch.equal(param, old) for param, old in zip(model.parameters(), before))


def _mxfp8_model(empty_owners):
    import transformer_engine.pytorch as te
    from transformer_engine.common.recipe import MXFP8BlockScaling
    from transformer_engine.pytorch.fp8 import fp8_model_init

    hidden = 128 if empty_owners else 256
    with fp8_model_init(enabled=True, recipe=MXFP8BlockScaling()):
        module = torch.nn.Sequential(
            *[te.Linear(hidden, hidden, bias=False, params_dtype=torch.bfloat16) for _ in range(3)]
        )
    config = DistributedDataParallelConfig(
        use_distributed_optimizer=True,
        grad_reduce_in_fp32=True,
        overlap_grad_reduce=True,
        overlap_param_gather=True,
        fp8_param_gather=True,
        bucket_size=hidden * hidden,
        pad_buckets_for_high_nccl_busbw=empty_owners,
    )
    params = list(module.parameters())
    layout = DistributedOptimizer.compute_full_param_layout(
        params, config.bucket_size, torch.distributed.get_world_size(), config
    )
    return DistributedDataParallel(
        TransformerConfig(num_attention_heads=1, num_layers=1),
        config,
        module,
        full_param_layout=layout,
    )


@pytest.mark.launch_on_gb200
@pytest.mark.skipif(torch.cuda.get_device_capability()[0] < 10, reason="MXFP8 requires Blackwell")
@pytest.mark.parametrize("empty_owners", [False, True], ids=["all-owners", "padding-only-owners"])
def test_mxfp8_multibucket_publication_clears_exact_borrowed_bytes(model_parallel, empty_owners):
    """A BF16 receive span in FP32 gradients cannot clear a neighboring bucket's payload."""
    model = _mxfp8_model(empty_owners)
    with mock.patch.object(
        pgb,
        "_resolve_param_gather_storage",
        _independent_workspace_resolver(pgb._resolve_param_gather_storage),
    ):
        reference = _mxfp8_model(empty_owners)
    optimizers = [
        get_megatron_optimizer(
            OptimizerConfig(
                optimizer="adam",
                lr=0.01,
                bf16=True,
                use_distributed_optimizer=True,
                overlap_param_gather=True,
                fp8_recipe="mxfp8",
            ),
            [candidate],
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            use_gloo_process_groups=False,
        )
        for candidate in (model, reference)
    ]
    (buffer,) = model.buffers
    assert buffer.grad_data.dtype == torch.float32
    assert len(buffer.buckets) >= 3
    size = torch.distributed.get_world_size()
    if empty_owners:
        assert size == 4, "The padding-only-owner regression requires DP4"
        owned = torch.tensor(
            [sum(param.numel() for param in optimizers[0].get_parameters())],
            device="cuda",
            dtype=torch.int64,
        )
        ownership = [torch.empty_like(owned) for _ in range(size)]
        torch.distributed.all_gather(ownership, owned)
        assert [value.item() for value in ownership] == [3 * 128 * 128, 0, 0, 0]
    receive_pointers = [bucket.param_gather_data.data_ptr() for bucket in buffer.buckets]

    for step in range(3):
        for candidate, optimizer in zip((model, reference), optimizers):
            for buf in candidate.buffers:
                buf.grad_data.fill_(17)
                assert all(bucket.requires_param_staging for bucket in buf.buckets)
            for child in getattr(optimizer, "chained_optimizers", [optimizer]):
                for main_group, model_group in zip(
                    child.shard_fp32_from_float16_groups, child.model_float16_groups
                ):
                    for master, param in zip(main_group, model_group):
                        _, _, index = child.model_param_gbuf_map[param]
                        master.data.fill_(step * 4 + index + 1)
            # Empty owners still participate in every gather. In particular, a completed
            # previous gather must be reset on them even though they have no local masters.
            optimizer.prepare_model_params_for_param_sync()
            reset = torch.tensor(
                int(all(not group.param_gather_dispatched for group in candidate.bucket_groups)),
                device="cuda",
            )
            torch.distributed.all_reduce(reset, op=torch.distributed.ReduceOp.MIN)
            assert reset.item(), "Every rank must prepare the next parameter gather"

        for group, ref_group in zip(model.bucket_groups, reference.bucket_groups):
            before = buffer.grad_data.view(torch.uint8).clone()
            untouched = torch.ones_like(before, dtype=torch.bool)
            for bucket in group.buckets:
                borrowed = bucket.borrowed_grad_data
                assert borrowed is not None
                begin = borrowed.data_ptr() - buffer.grad_data.data_ptr()
                end = begin + borrowed.numel() * borrowed.element_size()
                untouched[begin:end] = False
            # First launch asynchronously, then force-sync the outstanding operation. Repeat
            # this on fresh payloads to catch stale dispatch state and leftover receive bytes.
            model._start_bucket_group_param_sync(group, force_sync=False)
            model._start_bucket_group_param_sync(group, force_sync=True)
            reference._start_bucket_group_param_sync(ref_group, force_sync=True)
            # Eval/force-sync may request a completed group again. Its borrowed receive
            # bytes have already been cleared, so it must retain the published weights.
            model._start_bucket_group_param_sync(group, force_sync=True)
            raw = buffer.grad_data.view(torch.uint8)
            torch.testing.assert_close(raw[untouched], before[untouched], rtol=0, atol=0)
            assert torch.count_nonzero(raw[~untouched]) == 0
            for bucket, ref_bucket in zip(group.buckets, ref_group.buckets):
                for param, ref_param in zip(bucket.params_list, ref_bucket.params_list):
                    for field in (
                        "_rowwise_data",
                        "_columnwise_data",
                        "_rowwise_scale_inv",
                        "_columnwise_scale_inv",
                    ):
                        value, expected = getattr(param, field), getattr(ref_param, field)
                        if value is None:
                            assert expected is None
                        else:
                            torch.testing.assert_close(value, expected, rtol=0, atol=0)
                    index = buffer.buckets.index(bucket)
                    torch.testing.assert_close(
                        param.dequantize(dtype=torch.float32),
                        torch.full(param.shape, step * 4 + index + 1, device="cuda"),
                        rtol=0,
                        atol=0,
                        check_dtype=False,
                    )
        assert receive_pointers == [
            bucket.param_gather_data.data_ptr() for bucket in buffer.buckets
        ]
