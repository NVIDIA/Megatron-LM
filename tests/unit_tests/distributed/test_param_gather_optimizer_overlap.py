# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit tests for overlapping leading non-aliased DDP param all-gather inside optimizer.step()."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from megatron.core.distributed.param_and_grad_buffer import _ParamAndGradBucketGroup
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.optimizer.optimizer import ChainedOptimizer


def _make_stub_bucket_group(
    *,
    overlap_param_gather: bool = True,
    param_gather_in_forward_order: bool = True,
    align_param_gather: bool = False,
    grad_buffer_offload: bool = False,
    uses_mxfp8_grad_buf_ag: bool = False,
    alias_grad_storage: bool = False,
    quantized_param: bool = False,
    layerwise: bool = False,
    is_embedding_or_output: bool = False,
):
    bg = _ParamAndGradBucketGroup.__new__(_ParamAndGradBucketGroup)
    bg.ddp_config = SimpleNamespace(
        overlap_param_gather=overlap_param_gather,
        param_gather_in_forward_order=param_gather_in_forward_order,
        align_param_gather=align_param_gather,
        grad_buffer_offload=grad_buffer_offload,
    )
    param = torch.nn.Parameter(torch.zeros(16, dtype=torch.bfloat16))
    if layerwise:
        param.is_managed_by_layer_wise_optimizer = True
    if quantized_param:
        param._quantized_stub = True
    if is_embedding_or_output:
        param.is_embedding_or_output_parameter = True
    grad_data = torch.zeros(16, dtype=torch.float32)
    param_data = (
        grad_data[:8].view(torch.bfloat16)
        if alias_grad_storage
        else torch.zeros(16, dtype=torch.bfloat16)
    )
    bucket = SimpleNamespace(
        params={param},
        params_list=[param],
        uses_mxfp8_grad_buf_ag=uses_mxfp8_grad_buf_ag,
        param_data=param_data,
        grad_data=grad_data,
    )
    bg.buckets = [bucket]
    bg.params = {param}
    bg.param_gather_dispatched = False
    bg.param_gather_handle = None
    bg.next_param_gather_bucket_group = None
    bg._pre_gathered_in_optimizer = False
    return bg


def test_can_pre_gather_in_optimizer_guards(monkeypatch):
    import megatron.core.distributed.param_and_grad_buffer as pgb

    monkeypatch.setattr(
        pgb, "_param_uses_quantized_storage", lambda p: getattr(p, "_quantized_stub", False)
    )
    assert _make_stub_bucket_group().can_pre_gather_in_optimizer() is True
    assert (
        _make_stub_bucket_group(overlap_param_gather=False).can_pre_gather_in_optimizer() is False
    )
    assert (
        _make_stub_bucket_group(param_gather_in_forward_order=False).can_pre_gather_in_optimizer()
        is False
    )
    assert _make_stub_bucket_group(align_param_gather=True).can_pre_gather_in_optimizer() is False
    assert _make_stub_bucket_group(grad_buffer_offload=True).can_pre_gather_in_optimizer() is False
    # Non-aliased BF16 bucket on MXFP8 (e.g. word_embeddings) is eligible even though
    # uses_mxfp8_grad_buf_ag is True on the buffer.
    assert (
        _make_stub_bucket_group(uses_mxfp8_grad_buf_ag=True).can_pre_gather_in_optimizer() is True
    )
    # Pure-quantized aliased MXFP8 bucket is eligible (post_param_sync copies to TE storage and
    # zeroes the aliased grad_data).
    assert (
        _make_stub_bucket_group(
            uses_mxfp8_grad_buf_ag=True, alias_grad_storage=True, quantized_param=True
        ).can_pre_gather_in_optimizer()
        is True
    )
    # Aliased non-quantized bucket (would be clobbered by zero_grad_buffer) is rejected.
    assert (
        _make_stub_bucket_group(
            uses_mxfp8_grad_buf_ag=True, alias_grad_storage=True, quantized_param=False
        ).can_pre_gather_in_optimizer()
        is False
    )
    assert _make_stub_bucket_group(alias_grad_storage=True).can_pre_gather_in_optimizer() is False
    assert _make_stub_bucket_group(layerwise=True).can_pre_gather_in_optimizer() is False


def test_finish_param_sync_skips_pre_gathered_prefix_and_dispatches_first_remaining():
    bg0 = _make_stub_bucket_group()
    bg1 = _make_stub_bucket_group()
    bg2 = _make_stub_bucket_group()
    bg0.next_param_gather_bucket_group = bg1
    bg1.next_param_gather_bucket_group = bg2
    bg0._pre_gathered_in_optimizer = True
    bg1._pre_gathered_in_optimizer = True

    bg0.start_param_sync = MagicMock()
    bg0._post_param_sync = MagicMock()
    bg1.start_param_sync = MagicMock()
    bg1._post_param_sync = MagicMock()
    bg2.start_param_sync = MagicMock(
        side_effect=lambda: setattr(bg2, "param_gather_dispatched", True)
    )

    # First call in forward: skips bg0 and pre-gathered bg1, kicks off bg2 immediately.
    bg0.finish_param_sync(skip_next_bucket_dispatch=False)
    bg0.start_param_sync.assert_not_called()
    bg0._post_param_sync.assert_not_called()
    bg1.start_param_sync.assert_not_called()
    assert bg0.param_gather_dispatched is True
    bg2.start_param_sync.assert_called_once_with()

    # bg1 later enters finish_param_sync: already pre-gathered, bg2 already dispatched -> no-op.
    bg1.finish_param_sync(skip_next_bucket_dispatch=False)
    bg1.start_param_sync.assert_not_called()
    assert bg1.param_gather_dispatched is True
    bg2.start_param_sync.assert_called_once_with()

    # Second call on bg0 in the same forward pass is a no-op.
    bg0.finish_param_sync(skip_next_bucket_dispatch=False)
    bg2.start_param_sync.assert_called_once_with()


def test_force_sync_clears_pre_gathered_flag():
    bg0 = _make_stub_bucket_group()
    bg0.num_optimizer_shards = 4
    bg0._pre_gathered_in_optimizer = True
    handle = MagicMock()
    bg0.param_gather_handle = handle
    bg0._post_param_sync = MagicMock()

    bg0.start_param_sync(force_sync=True)
    assert bg0._pre_gathered_in_optimizer is False
    handle.wait.assert_called_once_with()
    bg0._post_param_sync.assert_called_once_with()


def test_leading_pre_gather_requires_bucket_ownership():
    bg0_emb = _make_stub_bucket_group(is_embedding_or_output=True)
    bg1_bf16 = _make_stub_bucket_group()
    bg2_aliased = _make_stub_bucket_group(alias_grad_storage=True, quantized_param=False)
    model_chunk = SimpleNamespace(
        param_gather_bucket_groups=lambda: [bg0_emb, bg1_bf16, bg2_aliased]
    )

    def _make_stub_dist_opt(buf_groups):
        opt = DistributedOptimizer.__new__(DistributedOptimizer)
        opt.is_stub_optimizer = False
        opt.ddp_config = SimpleNamespace(
            use_megatron_fsdp=False, overlap_param_gather=True, param_gather_in_forward_order=True
        )
        opt.config = SimpleNamespace(use_precision_aware_optimizer_no_fp8_or_ds_fp8=False)
        opt.model_chunks = [model_chunk]
        opt.buffers = [
            SimpleNamespace(buckets=[b for bg in bgs for b in bg.buckets]) for bgs in buf_groups
        ]
        return opt

    dense_opt = _make_stub_dist_opt([[bg0_emb, bg1_bf16], [bg2_aliased]])
    expert_opt = _make_stub_dist_opt([])
    # Dense opt takes the contiguous eligible prefix [bg0_emb, bg1_bf16] and stops before bg2_aliased.
    assert dense_opt._leading_pre_gather_bucket_groups() == [bg0_emb, bg1_bf16]
    assert expert_opt._leading_pre_gather_bucket_groups() == []


def test_leading_pre_gather_auto_selects_embedding_and_first_bucket_per_buffer():
    """Auto-detection selects leading embedding + first Layer-0 bucket of each buffer and stops
    as soon as any buffer repeats or output_layer is reached."""

    def _make_opt(ordered_bgs, buf_groups):
        opt = DistributedOptimizer.__new__(DistributedOptimizer)
        opt.is_stub_optimizer = False
        opt.ddp_config = SimpleNamespace(
            use_megatron_fsdp=False, overlap_param_gather=True, param_gather_in_forward_order=True
        )
        opt.config = SimpleNamespace(use_precision_aware_optimizer_no_fp8_or_ds_fp8=False)
        opt.model_chunks = [SimpleNamespace(param_gather_bucket_groups=lambda: ordered_bgs)]
        opt.buffers = [
            SimpleNamespace(buckets=[b for bg in bgs for b in bg.buckets]) for bgs in buf_groups
        ]
        return opt

    # 1. Hybrid Mamba+MoE quantized model (bf16 emb + bf16 norms + fp32 A_log + uint8 in_proj).
    emb = _make_stub_bucket_group(is_embedding_or_output=True)
    l0_bf16 = _make_stub_bucket_group()
    l0_fp32 = _make_stub_bucket_group()
    l0_quant = _make_stub_bucket_group()
    l1_quant = _make_stub_bucket_group()
    out_fp32 = _make_stub_bucket_group(is_embedding_or_output=True)
    hybrid_opt = _make_opt(
        [emb, l0_bf16, l0_fp32, l0_quant, l1_quant, out_fp32],
        [[emb, l0_bf16], [l0_fp32, out_fp32], [l0_quant, l1_quant]],
    )
    assert hybrid_opt._leading_pre_gather_bucket_groups() == [emb, l0_bf16, l0_fp32, l0_quant]

    # 2. Standard GPT quantized model with late FP32 output_layer (must not pull output_layer).
    gpt_opt = _make_opt(
        [emb, l0_bf16, l0_quant, l1_quant, out_fp32],
        [[emb, l0_bf16], [l0_quant, l1_quant], [out_fp32]],
    )
    assert gpt_opt._leading_pre_gather_bucket_groups() == [emb, l0_bf16, l0_quant]

    # 3. Single-layer model with separate FP32 output_layer (must stop at output_layer).
    tiny_opt = _make_opt([emb, l0_bf16, out_fp32], [[emb, l0_bf16], [out_fp32]])
    assert tiny_opt._leading_pre_gather_bucket_groups() == [emb, l0_bf16]

    # 4. Pure BF16 model (embedding + Layer 0 only, stops at Layer 1).
    l1_bf16 = _make_stub_bucket_group()
    bf16_opt = _make_opt([emb, l0_bf16, l1_bf16], [[emb, l0_bf16, l1_bf16]])
    assert bf16_opt._leading_pre_gather_bucket_groups() == [emb, l0_bf16]


def test_chained_optimizer_overlaps_leading_ag_across_sub_optimizers():
    events = []
    bg0 = _make_stub_bucket_group()
    bg0.finish_param_sync = MagicMock(
        side_effect=lambda skip_next_bucket_dispatch=False: events.append(
            ("finish_bg0", skip_next_bucket_dispatch)
        )
    )

    dense_opt = SimpleNamespace(
        step_with_ready_grads=lambda: (events.append("dense_step"), True)[1],
        _start_leading_pre_gather_in_optimizer=lambda: (events.append("start_bg0"), [bg0])[1],
    )
    expert_opt = SimpleNamespace(
        step_with_ready_grads=lambda: (events.append("expert_step"), True)[1],
        _start_leading_pre_gather_in_optimizer=lambda: (events.append("unexpected_start"), [])[1],
    )

    chained = ChainedOptimizer.__new__(ChainedOptimizer)
    chained.chained_optimizers = [dense_opt, expert_opt]
    chained.config = SimpleNamespace(overlap_param_gather_with_optimizer_step=False)

    assert chained._step() is True
    assert events == ["dense_step", "start_bg0", "expert_step", ("finish_bg0", True)]
    assert bg0._pre_gathered_in_optimizer is True


def test_chained_optimizer_clears_pre_gathered_flag_on_failed_step():
    bg0 = _make_stub_bucket_group()
    bg0._pre_gathered_in_optimizer = True
    bg0.finish_param_sync = MagicMock()
    cleared = []

    dense_opt = SimpleNamespace(
        step_with_ready_grads=lambda: True,
        _start_leading_pre_gather_in_optimizer=lambda: [bg0],
        _clear_pre_gathered_in_optimizer=lambda: cleared.append("dense"),
    )
    expert_opt = SimpleNamespace(
        step_with_ready_grads=lambda: False,
        _clear_pre_gathered_in_optimizer=lambda: cleared.append("expert"),
    )

    chained = ChainedOptimizer.__new__(ChainedOptimizer)
    chained.chained_optimizers = [dense_opt, expert_opt]
    chained.config = SimpleNamespace(overlap_param_gather_with_optimizer_step=False)

    assert chained._step() is False
    assert cleared == ["dense", "expert"]
    bg0.finish_param_sync.assert_called_once_with(skip_next_bucket_dispatch=True)
    assert bg0._pre_gathered_in_optimizer is False


def test_chained_optimizer_prepare_model_params_clears_pre_gathered_and_stages_mxfp8():
    bg = _make_stub_bucket_group(
        uses_mxfp8_grad_buf_ag=True, alias_grad_storage=True, quantized_param=True
    )
    bg._pre_gathered_in_optimizer = True
    bucket = bg.buckets[0]
    param = bucket.params_list[0]
    bucket.grad_data.fill_(9.0)

    model_chunk = SimpleNamespace(
        bucket_groups=[bg],
        expert_parallel_bucket_groups=[],
        zero_grad_buffer=MagicMock(side_effect=lambda: bucket.grad_data.zero_()),
        reset_param_sync_dispatch_state=MagicMock(),
    )

    dist_opt = DistributedOptimizer.__new__(DistributedOptimizer)
    dist_opt.is_stub_optimizer = False
    dist_opt.config = SimpleNamespace(
        reuse_grad_buf_for_mxfp8_param_ag=True,
        overlap_param_gather=True,
        use_precision_aware_optimizer_no_fp8_or_ds_fp8=False,
    )
    dist_opt.ddp_config = SimpleNamespace(use_megatron_fsdp=False, fp4_param_gather=False)
    dist_opt.model_chunks = [model_chunk]
    dist_opt.buffers = [SimpleNamespace(buckets=[bucket])]
    dist_opt.model_param_gbuf_map = {param: (0, None, 0)}
    dist_opt._get_model_param_range_map = lambda p: {
        "gbuf_world_in_bucket": SimpleNamespace(start=0, end=16)
    }
    dist_opt.model_float16_groups = [[param]]
    dist_opt.shard_fp32_from_float16_groups = [[torch.full((16,), 3.0, dtype=torch.float32)]]

    stub_opt = DistributedOptimizer.__new__(DistributedOptimizer)
    stub_opt.is_stub_optimizer = True

    chained = ChainedOptimizer.__new__(ChainedOptimizer)
    chained.chained_optimizers = [dist_opt, stub_opt]
    chained.config = SimpleNamespace(
        reuse_grad_buf_for_mxfp8_param_ag=True, overlap_param_gather=True
    )

    chained.prepare_model_params_for_param_sync()

    assert bg._pre_gathered_in_optimizer is False
    model_chunk.zero_grad_buffer.assert_called_once_with()
    model_chunk.reset_param_sync_dispatch_state.assert_called_once_with()
    torch.testing.assert_close(
        bucket.param_data.view(-1), torch.full((16,), 3.0, dtype=torch.bfloat16)
    )
