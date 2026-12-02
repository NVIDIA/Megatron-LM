# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Changing GA must not publish an incomplete GTP output-head gradient to DDP."""

from contextlib import nullcontext
from unittest.mock import Mock

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from megatron.core import parallel_state
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.enums import ModelType
from megatron.core.full_cuda_graph import FullCudaGraphWrapper
from megatron.core.pipeline_parallel.schedules import forward_backward_no_pipelining
from megatron.core.tensor_parallel import generalized_tensor_parallelism as gtp
from megatron.core.tensor_parallel.gtp_wgrad_accumulation import WgradAccumulationWindow
from megatron.core.tensor_parallel.layers import (
    linear_with_grad_accumulation_and_async_allreduce as tp_linear,
)
from megatron.core.transformer.transformer_config import TransformerConfig

if not gtp.HAVE_TE:
    pytest.skip("GTP requires TransformerEngine >= 2.19", allow_module_level=True)

from tests.unit_tests.generalized_tensor_parallel.gtp_test_utils import (  # noqa: F401
    _torchrun_dist_init,
    reset_gtp_globals,
)


class _Head(torch.nn.Module):
    """A GTP output head with optionally repeated uses."""

    def __init__(self) -> None:
        super().__init__()
        self.config = TransformerConfig(
            num_layers=1,
            hidden_size=64,
            num_attention_heads=4,
            params_dtype=torch.bfloat16,
            tensor_parallel_num_weight_shards=2,
        )
        self.model_type = ModelType.encoder_or_decoder
        self.heads = 1
        self.output_layer = torch.nn.Linear(64, 64, bias=False, device="cuda", dtype=torch.bfloat16)
        self.tp_group = parallel_state.get_tensor_model_parallel_group()
        gtp.wrap_module_params_gtp(
            self.output_layer, ["weight"], parallel_state.get_gtp_weight_remat_group()
        )

    def set_input_tensor(self, input_tensor):
        """The non-pipeline schedule has no incoming activation."""

    def forward(self, x):
        """Give each head a distinct gradient."""
        return sum(
            tp_linear(
                x * (head + 1),
                self.output_layer.weight,
                None,
                False,
                False,
                False,
                tp_group=self.tp_group,
                gtp_remat_size=2,
            )
            for head in range(self.heads)
        )


@pytest.fixture
def model(monkeypatch):
    """Use GTP2 and at least two DDP ranks."""
    world_size = torch.distributed.get_world_size()
    if world_size < 4 or world_size % 2:
        pytest.skip("Requires an even number of ranks >= 4")
    parallel_state.destroy_model_parallel()
    parallel_state.initialize_model_parallel(gtp_remat_size=2)
    monkeypatch.setattr(gtp.GTP_CONFIG, "async_reduction", False)
    monkeypatch.setattr(gtp.GTP_CONFIG, "weight_prefetch", False)
    head = _Head()
    try:
        yield head
    finally:
        gtp.wait_for_gtp_grad_reduction_on_current_stream()
        parallel_state.destroy_model_parallel()


def _finalize(models, *args, **kwargs):
    """Flush GTP before DDP, as in production finalization."""
    gtp.wait_for_gtp_grad_reduction_on_current_stream()
    for model in models:
        model.finish_grad_sync()


def _forward_step(data_iterator, model):
    """Return the head loss to the standard schedule."""
    return model(next(data_iterator)), lambda value: (value.sum(), {})


@pytest.mark.parametrize(
    "mode, heads, no_sync", [("schedule", 3, True), ("explicit", 1, False), ("fallback", 3, True)]
)
def test_dynamic_ga_ddp_gradient(model, heads, mode, no_sync, monkeypatch):
    """Check exact gradients and one RS across rising/falling GA with overlapping DDP."""
    model.heads = heads
    ddp = DistributedDataParallel(
        model.config,
        DistributedDataParallelConfig(overlap_grad_reduce=True, grad_reduce_in_fp32=True),
        model,
    )
    gtp.classify_gtp_remat_chains(ddp)
    weight = model.output_layer.weight
    rs = Mock(wraps=weight._reduce_scatter)
    monkeypatch.setattr(weight, "_reduce_scatter", rs)
    model.config.no_sync_func = ddp.no_sync if no_sync else None
    model.config.finalize_model_grads_func = _finalize
    for microbatches in (2, 4, 1, 3):
        ddp.zero_grad_buffer()
        rs.reset_mock()
        batches = [
            torch.full(
                (2, 1, 64),
                (torch.distributed.get_rank() + 1) * (i + 1),
                device="cuda",
                dtype=torch.bfloat16,
                requires_grad=True,
            )
            for i in range(microbatches)
        ]
        if mode == "schedule":
            forward_backward_no_pipelining(
                forward_step_func=_forward_step,
                data_iterator=iter(batches),
                model=ddp,
                num_microbatches=microbatches,
                seq_length=2,
                micro_batch_size=1,
            )
        else:
            for i, x in enumerate(batches):
                with ddp.no_sync() if no_sync and i < microbatches - 1 else nullcontext():
                    loss = ddp(x).sum() / microbatches
                    if mode == "explicit" and i == microbatches - 1:
                        gtp.finalize_gtp_forward_counts(ddp)
                    loss.backward()
            before_fence = rs.call_count
            _finalize([ddp])
        # Two tokens times mean rank factor; loss scaling is rounded to BF16.
        expected = (torch.distributed.get_world_size() + 1) * sum(range(1, microbatches + 1))
        expected *= sum(range(1, heads + 1)) * float(
            torch.tensor(1 / microbatches, dtype=torch.bfloat16)
        )
        torch.testing.assert_close(
            weight.main_grad, torch.full_like(weight.main_grad, expected), rtol=0, atol=1e-5
        )
        assert rs.call_count == 1
        if mode != "schedule":
            assert before_fence == (1 if mode == "explicit" else 0)


@pytest.mark.parametrize("trigger", ["checkpoint", "late_forward"])
def test_forward_boundary_fallback_resets(model, trigger):
    """An ambiguous forward selects the fence; the next window can reduce early again."""
    gtp.classify_gtp_remat_chains(model)
    weight = model.output_layer.weight
    weight.main_grad = torch.zeros_like(weight, dtype=torch.float32)
    x = torch.ones(2, 1, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    loss = model(x).sum()
    if trigger == "checkpoint":
        loss = loss + checkpoint(model, x, use_reentrant=True).sum()
    else:
        gtp.finalize_gtp_forward_counts(model)
        loss = loss + model(x).sum()
    # Repeating the boundary must not re-enable reduction with an invalid count.
    gtp.finalize_gtp_forward_counts(model)
    loss.backward()
    assert torch.count_nonzero(weight.main_grad) == 0
    gtp.wait_for_gtp_grad_reduction_on_current_stream()
    # Two uses, two tokens, unit input on every rank.
    torch.testing.assert_close(
        weight.main_grad, torch.full_like(weight.main_grad, 4), rtol=0, atol=0
    )
    weight.main_grad.zero_()
    loss = model(x).sum()
    gtp.finalize_gtp_forward_counts(model)
    loss.backward()
    torch.testing.assert_close(
        weight.main_grad, torch.full_like(weight.main_grad, 2), rtol=0, atol=0
    )


def test_full_iteration_replay_delivers_fence_flushed_gradient(model, monkeypatch):
    """A whole-step graph replays every accumulated use and the fence's one reduce-scatter."""
    model.heads = 3
    # Classification sets the module's full-iteration mode; the patch restores it afterwards.
    monkeypatch.setattr(gtp, "_FULL_ITERATION", True)
    monkeypatch.setattr("megatron.core.full_cuda_graph.get_all_rng_states", lambda: {})
    gtp.classify_gtp_remat_chains(model, cuda_graph_impl="full_iteration")
    weight = model.output_layer.weight
    weight.main_grad = torch.zeros_like(weight, dtype=torch.float32)
    rs = Mock(wraps=weight._reduce_scatter)
    monkeypatch.setattr(weight, "_reduce_scatter", rs)
    source = torch.empty(2, 1, 64, device="cuda", dtype=torch.bfloat16)
    remat_ranks = torch.distributed.get_process_group_ranks(
        parallel_state.get_gtp_weight_remat_group()
    )
    capturing = []

    def forward_backward_func(**_):
        weight.main_grad.zero_()
        model(source.clone().requires_grad_()).sum().backward()
        # No forward-count boundary, so all three uses are still owed to the fence.
        assert rs.call_count == 0
        gtp.wait_for_gtp_grad_reduction_on_current_stream()
        capturing.append(torch.cuda.is_current_stream_capturing())
        return [{"loss": weight.main_grad}]

    wrapper = FullCudaGraphWrapper(forward_backward_func, cuda_graph_warmup_steps=1)
    wrapper.reset_cuda_graph()
    kwargs = dict(
        model=[torch.nn.Identity()],
        data_iterator=None,
        num_microbatches=1,
        seq_length=2,
        forward_only=False,
    )
    try:
        for step in range(1, 6):  # eager warmup, capture, three replays
            source.fill_((torch.distributed.get_rank() + 1) * step)
            rs.reset_mock()
            result = wrapper(**kwargs)
            torch.cuda.synchronize()
            # Two tokens times the mean rank factor of the two ranks sharing the weight (so
            # their sum), over head factors 1 + 2 + 3.
            expected = sum(rank + 1 for rank in remat_ranks) * step * 6
            torch.testing.assert_close(
                result[0]["loss"], torch.full_like(weight.main_grad, expected), rtol=0, atol=0
            )
            # Replays run the captured reduce-scatter; Python issues it at capture only.
            assert rs.call_count == (1 if step <= 2 else 0)
        assert capturing == [False, True]
    finally:
        torch.cuda.synchronize()
        wrapper.reset_cuda_graph()


def test_forward_after_completion_raises():
    """A completed window cannot accept another forward."""
    window = WgradAccumulationWindow()
    window.record_forward(grad_enabled=True)
    window.finish_forward()
    window.record_backward()
    assert window.ready_to_reduce
    with pytest.raises(RuntimeError, match="forward after the accumulated gradient was reduced"):
        window.record_forward(grad_enabled=True)


def test_repeated_backward_exceeds_declared_count():
    """Closing a window does not legitimize excess backward contributions."""
    window = WgradAccumulationWindow()
    window.record_forward(grad_enabled=True)
    window.record_backward()
    window.record_backward()
    window.finish_forward()
    with pytest.raises(RuntimeError, match="backward exceeded the declared forward count"):
        window.record_backward()
