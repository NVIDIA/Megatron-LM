# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.distributed.dense_owner_grad import DenseOwnerGradients
from megatron.core.distributed.param_and_grad_buffer import _ParamAndGradBuffer
from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.layers import ColumnParallelLinear
from megatron.core.transformer import TransformerConfig
from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact
from tests.unit_tests.test_utilities import Utils


def test_owner_options_leave_subclass_positional_arguments_intact():
    """A positional FSDP argument must not enable dense owner gradients."""
    from dataclasses import fields

    from megatron.core.distributed.torch_fully_sharded_data_parallel_config import (
        TorchFullyShardedDataParallelConfig,
    )

    defaults = DistributedDataParallelConfig()
    options = {"shard_dense_gradients_to_optimizer_owners", "dense_owner_reduce_coalesce_window"}
    args = [
        getattr(defaults, f.name)
        for f in fields(defaults)
        if f.init and not f.kw_only and f.name not in options
    ]
    config = TorchFullyShardedDataParallelConfig(*args, False)
    assert config.reshard_after_forward is False
    assert not config.shard_dense_gradients_to_optimizer_owners
    assert config.dense_owner_reduce_coalesce_window == 0


@pytest.mark.parametrize("impl", ["local", "transformer_engine", "full_iteration", "chunk_wise"])
def test_dense_owner_rejects_cuda_graphs_before_buffer_setup(impl):
    """Graph replay would retain a stale address after the first microbatch."""
    model = TransformerConfig(
        num_layers=1, hidden_size=8, num_attention_heads=1, cuda_graph_impl=impl
    )
    ddp = DistributedDataParallelConfig()
    DistributedDataParallel._validate_config(model, ddp)
    ddp.shard_dense_gradients_to_optimizer_owners = True
    with pytest.raises(ValueError, match="do not support CUDA graphs"):
        DistributedDataParallel._validate_config(model, ddp)


def test_dense_owner_requires_ownership_and_ddp_microbatch_boundaries():
    """Reject unsupported setups before allocating buffers, preserving ordinary DDP."""
    from megatron.core.optimizer.param_layout import FullParamLayout

    model = TransformerConfig(num_layers=1, hidden_size=8, num_attention_heads=1)
    ddp = DistributedDataParallelConfig(
        grad_reduce_in_fp32=True, shard_dense_gradients_to_optimizer_owners=True
    )
    with pytest.raises(ValueError, match="full_param_layout"):
        DistributedDataParallel._validate_config(model, ddp)
    DistributedDataParallel._validate_config(model, ddp, full_param_layout=FullParamLayout())
    ddp.use_distributed_optimizer = True
    DistributedDataParallel._validate_config(model, ddp)

    model.overlap_moe_expert_parallel_comm = True
    with pytest.raises(ValueError, match="overlap_moe_expert_parallel_comm"):
        DistributedDataParallel._validate_config(model, ddp)
    ddp.shard_dense_gradients_to_optimizer_owners = False
    DistributedDataParallel._validate_config(model, ddp)


def test_small_reduces_follow_original_owners_and_reuse_window_storage(monkeypatch):
    reducer = object.__new__(DenseOwnerGradients)
    reducer.world, reducer.rank, reducer.coalesce_window = 8, 1, 5
    reducer.small_reduce_inputs = reducer.small_reduce_calls = 0
    reducer.stream = None
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    # Bucket 2 has a large Reduce, bucket 5 uses ReduceScatter, and bucket 4
    # has no second packet for its owner. Keep all three on the direct path.
    owners = [
        [(0, 3), (1, 8)],
        [(0, 4)],
        [(2, 262145)],
        [(0, 6), (1, 9)],
        [(2, 3)],
        [(r, 2) for r in range(8)],
        [(1, 3)],
        [(1, 4)],
        [(0, 2)],
    ]
    reducer.states = []
    for shards in owners:
        offset = 0
        state = SimpleNamespace(param=torch.empty(0), spans=[], local_gradient=None)
        for owner, size in shards:
            state.spans.append((owner, offset, size))
            if owner == reducer.rank:
                state.local_gradient = torch.zeros(size)
            offset += size
        reducer.states.append(state)
    reducer.buckets = [[i] for i in range(len(owners))]
    reducer._plan_small_reduces()

    assert reducer.small_reduce_inputs == 9
    assert reducer.small_reduce_calls == 5
    assert reducer.coalescing_buffer_bytes == (3 + 4 + 6 + 8 + 9) * 4
    assert [i for i, writes in enumerate(reducer.small_writes) if writes] == [0, 1, 3, 6, 7]
    flush_owners = [[owner for owner, *_ in group] for group in reducer.small_flushes]
    assert flush_owners == [[], [], [], [0, 1], [], [], [], [1], []]

    # Exercise both windows twice. Send tensors may alias the same arena in
    # different windows, but each owner must observe the right input and target.
    for mb in range(2):
        for i, writes in enumerate(reducer.small_writes):
            for owner, views in writes.items():
                for view in views:
                    view.fill_(100 * mb + 10 * i + owner)
            for owner, packed, targets, reduced in reducer.small_flushes[i]:
                packed.mul_(reducer.world)
                if owner == reducer.rank:
                    torch._foreach_add_(targets, reduced)
    for i in (0, 3, 6, 7):
        actual = reducer.states[i].local_gradient
        assert torch.all(actual == reducer.world * (100 + 20 * i + 2 * reducer.rank))


def test_dense_owner_buffer_preserves_padded_fp32_views():
    """A compact model keeps real weights and metadata-only, bucket-relative gradient views."""
    model = torch.nn.Sequential(
        torch.nn.Linear(7, 11, dtype=torch.bfloat16), torch.nn.Linear(11, 3, dtype=torch.bfloat16)
    )
    params = {param: name for name, param in model.named_parameters()}
    pointers = {p: p.data_ptr() for p in params}
    group = dist.ProcessGroup(0, 1)
    ddp = DistributedDataParallelConfig(
        grad_reduce_in_fp32=True, shard_dense_gradients_to_optimizer_owners=True
    )
    kwargs = dict(
        ddp_config=ddp,
        param_dtype=torch.bfloat16,
        grad_dtype=torch.float32,
        params_with_names=list(params.items()),
        data_parallel_group=group,
        bucket_size=64,
        param_to_name=params,
        gradient_scaling_factor=1.0,
        param_indices=list(range(len(params))),
        nccl_ub=False,
        pg_collection=ProcessGroupCollection(tp=group, dp_cp=group),
        owner_sharded_grads=True,
    )
    # Compact gathers borrow the gradient buffer even for ordinary BF16 weights.
    ddp.fp8_param_gather = ddp.reuse_grad_buf_for_mxfp8_param_ag = True
    with pytest.raises(ValueError, match="Compact LayerWise parameter gather"):
        _ParamAndGradBuffer(**kwargs)
    ddp.fp8_param_gather = ddp.reuse_grad_buf_for_mxfp8_param_ag = False
    buffer = _ParamAndGradBuffer(**kwargs)
    # Reverse order, 64-element parameter alignment and unpadded bucket ends.
    assert buffer.bucket_indices == [(0, 97), (97, 269)]
    assert buffer.grad_data.is_meta and buffer.grad_data.dtype == torch.float32
    assert buffer.grad_data.numel() == 269 and buffer.param_data is None
    for p in params:
        assert p.data_ptr() == pointers[p] and not p.is_meta
        start, stop, bucket_id = buffer.param_index_map[p]
        bucket = buffer.buckets[bucket_id]
        assert bucket.grad_data.is_meta and bucket.grad_data.storage_offset() == bucket.offset
        assert bucket.param_to_index[p] == (start - bucket.offset, stop - bucket.offset)
        assert p.main_grad.is_meta and p.main_grad.dtype == torch.float32
        assert p.main_grad.shape == p.shape and p.main_grad.storage_offset() == start


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "separate_bias,checkpointed",
    [(False, False), (True, False), (False, True)],
    ids=["linear", "fused_bda", "nonreentrant_checkpoint"],
)
def test_dense_owner_linear_replays_native_fp32_gradients(separate_bias, checkpointed):
    """Match replicated DDP with two BF16 microbatches and a fresh FP32 workspace per backward."""
    pytest.importorskip("fused_weight_gradient_mlp_cuda")
    Utils.initialize_model_parallel()
    try:
        pg = ProcessGroupCollection.use_mpu_process_groups()
        width = 128
        config = TransformerConfig(
            num_layers=1,
            hidden_size=width,
            num_attention_heads=1,
            use_cpu_initialization=True,
            bf16=True,
            params_dtype=torch.bfloat16,
            calculate_per_token_loss=True,
            gradient_accumulation_fusion=True,
        )

        def wrap(sharded):
            linear = ColumnParallelLinear(
                width,
                width,
                config=config,
                init_method=torch.nn.init.eye_,
                bias=True,
                skip_bias_add=separate_bias,
                tp_group=pg.tp,
            ).cuda()
            if sharded and checkpointed:
                # Recompute the layer inside DDP so each microbatch enters DDP once.
                linear.forward = partial(checkpoint, linear.forward, use_reentrant=False)
            ddp = DistributedDataParallelConfig(
                grad_reduce_in_fp32=True,
                use_distributed_optimizer=sharded,
                overlap_grad_reduce=sharded,
                shard_dense_gradients_to_optimizer_owners=sharded,
            )
            return DistributedDataParallel(config, ddp, linear, pg_collection=pg)

        native, owner = wrap(False), wrap(True)
        reducer = owner.dense_owner_gradients
        (buffer,) = owner.buffers
        assert buffer.grad_data.is_meta and buffer.param_data.is_cuda
        bda = get_bias_dropout_add(training=True, fused=True, gradient_accumulation_fusion=True)
        # All reductions are exact in FP32. Rounding either microbatch's bias sum to BF16
        # would lose the 1/32 contribution, even on one rank.
        rng = torch.Generator(device="cuda").manual_seed(123 + reducer.rank)
        channels = torch.arange(width, device="cuda", dtype=torch.bfloat16)
        batches = []
        for mb in range(2):
            x = torch.randint(-3, 4, (32, 2, width), device="cuda", generator=rng).bfloat16()
            dy = torch.full_like(x, 1 + mb)
            dy[0, 0] += 1 / 32
            # Vary every wgrad row without changing the bias sum.
            dy[1, 0] += channels
            dy[2, 0] -= channels
            batches.append((x, dy))

        def step(wrapped):
            wrapped.zero_grad_buffer()
            traces = []
            for mb, (inputs, dy) in enumerate(batches):
                with wrapped.no_sync() if mb == 0 else nullcontext():
                    x = inputs.detach().requires_grad_()
                    out, bias = wrapped(x)
                    if separate_bias:
                        out = bda((out, bias), torch.zeros_like(out), 0.0)
                    if wrapped is owner:
                        if mb == 1:
                            # The no_sync() microbatch has already published every dense bucket.
                            assert reducer.microbatches == 1
                            assert reducer.launched_buckets == len(reducer.buckets) > 0
                        assert all(p.main_grad.is_meta for p in wrapped.module.parameters())
                        assert all(s.working is None for s in reducer.states)
                    out.backward(dy)
                    traces.extend((out.detach(), x.grad))
            wrapped.finish_grad_sync()
            return traces

        expected = step(native)
        expected_bias = (64 * 3 + 2 / 32) * reducer.world
        assert (native.module.bias.main_grad == expected_bias).all()
        expected_weight = sum(
            dy.flatten(0, 1).float().T @ x.flatten(0, 1).float() for x, dy in batches
        )
        dist.all_reduce(expected_weight, group=pg.dp_cp)
        torch.testing.assert_close(native.module.weight.main_grad, expected_weight, rtol=0, atol=0)

        def replay():
            traces = step(owner)
            for actual, reference in zip(traces, expected, strict=True):
                torch.testing.assert_close(actual, reference, rtol=0, atol=0)
            # Derive the optimizer-owned slice from the DDP layout, independently of
            # the reducer's scheduling and packet construction.
            for p, ref in zip(owner.module.parameters(), native.module.parameters(), strict=True):
                bucket = buffer.param_to_bucket[p]
                start, stop = bucket.param_to_index[p]
                shard = bucket.grad_data.numel() // reducer.world
                left = max(start, reducer.rank * shard)
                right = min(stop, (reducer.rank + 1) * shard)
                if left >= right:
                    assert p.main_grad is None
                    continue
                local = p.main_grad
                assert local.is_cuda and local.dtype == torch.float32
                target = ref.main_grad.flatten()[left - start : right - start]
                torch.testing.assert_close(local, target, rtol=0, atol=0)
                traces.append(local)
            stats = reducer.stats()
            assert stats["microbatches"] == 2 and stats["scratch_live_bytes"] == 0
            return traces

        assert_replays_bit_exact(
            replay, (), backward=False, contention=True, what="dense owner FP32 accumulation"
        )
    finally:
        Utils.destroy_model_parallel()
