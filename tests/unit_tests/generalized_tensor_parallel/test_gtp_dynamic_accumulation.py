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
from megatron.core.pipeline_parallel.schedules import forward_backward_no_pipelining
from megatron.core.tensor_parallel import generalized_tensor_parallelism as gtp
from megatron.core.tensor_parallel.gtp_wgrad_accumulation import WgradAccumulationWindow
from megatron.core.tensor_parallel.layers import VocabParallelEmbedding
from megatron.core.tensor_parallel.layers import (
    linear_with_grad_accumulation_and_async_allreduce as tp_linear,
)
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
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


_VOCAB, _HIDDEN, _USES = 64, 64, 3


class _Lookups(torch.nn.Module):
    """A GTP embedding looked up several times per forward, as MTP does once per depth."""

    def __init__(self) -> None:
        super().__init__()
        self.config = TransformerConfig(
            num_layers=1,
            hidden_size=_HIDDEN,
            num_attention_heads=4,
            params_dtype=torch.bfloat16,
            tensor_parallel_num_weight_shards=2,
        )
        self.embedding = torch.nn.Module()
        self.embedding.word_embeddings = VocabParallelEmbedding(
            _VOCAB, _HIDDEN, init_method=torch.nn.init.normal_, config=self.config
        )

    def forward(self, ids):
        """Scale each use so their gradients differ."""
        return sum(self.embedding.word_embeddings(ids[u]) * (u + 1) for u in range(_USES))


@pytest.mark.parametrize("main_grad_dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("declare_boundary", [True, False], ids=["boundary", "fence"])
def test_embedding_uses_share_one_reduce_scatter(declare_boundary, main_grad_dtype, monkeypatch):
    """Accumulated embedding uses reduce once, replay bit-exactly, and keep the exact gradient."""
    world_size = torch.distributed.get_world_size()
    if world_size < 2 or world_size % 2:
        pytest.skip("Requires an even number of ranks")
    # The reference below is the GTP mean, which per-token loss would turn into a sum.
    monkeypatch.setattr(gtp.GTP_CONFIG, "calculate_per_token_loss", False)
    parallel_state.destroy_model_parallel()
    parallel_state.initialize_model_parallel(gtp_remat_size=2)
    model_parallel_cuda_manual_seed(42)
    try:
        model = _Lookups()
        gtp.classify_gtp_remat_chains(model)
        weight = model.embedding.word_embeddings.weight
        assert weight._wgrad_accum_enabled
        rs = Mock(wraps=weight._reduce_scatter)
        monkeypatch.setattr(weight, "_reduce_scatter", rs)

        gen = torch.Generator(device="cuda").manual_seed(1234 + torch.distributed.get_rank())
        # 64 tokens per use over 64 rows: rows repeat within and across uses.
        ids = torch.randint(0, _VOCAB, (_USES, 2, 32), device="cuda", generator=gen)
        coeff = torch.randn(2, 32, _HIDDEN, device="cuda", generator=gen)

        def run(accumulate):
            weight._wgrad_accum_enabled = accumulate
            weight.main_grad = torch.zeros(weight.shape, dtype=main_grad_dtype, device="cuda")
            rs.reset_mock()
            out = model(ids)
            if declare_boundary:
                gtp.finalize_gtp_forward_counts(model)
            (out.float() * coeff).sum().backward()
            before_fence = rs.call_count
            gtp.wait_for_gtp_grad_reduction_on_current_stream()
            return weight.main_grad.clone(), before_fence, rs.call_count

        accumulated, before_fence, calls = run(True)
        assert calls == 1 and before_fence == (1 if declare_boundary else 0), (before_fence, calls)
        replay, _, _ = run(True)
        assert torch.equal(replay, accumulated), "accumulated embedding gradient is not bit-exact"
        _, _, per_use_calls = run(False)
        assert per_use_calls == _USES, per_use_calls

        # Exact fp32 reference: each use's bf16 output gradient, summed over uses and averaged
        # over GTP ranks (the reduce-scatter takes the GTP mean). magnitude sums the same
        # contributions' absolute values, which bounds every partial sum the run rounds.
        reference = torch.zeros(_VOCAB, _HIDDEN, dtype=torch.float32, device="cuda")
        magnitude = torch.zeros_like(reference)
        for u in range(_USES):
            grad = (coeff.to(torch.bfloat16) * (u + 1)).float().reshape(-1, _HIDDEN)
            reference.index_add_(0, ids[u].reshape(-1), grad)
            magnitude.index_add_(0, ids[u].reshape(-1), grad.abs())
        gtp_group = parallel_state.get_gtp_weight_remat_group()
        rows = weight.shape[0]
        start = parallel_state.get_gtp_weight_remat_rank() * rows
        for t in (reference, magnitude):
            torch.distributed.all_reduce(t, group=gtp_group)
            t /= gtp_group.size()
        reference, magnitude = reference[start : start + rows], magnitude[start : start + rows]
        if main_grad_dtype is torch.float32:
            torch.testing.assert_close(accumulated, reference, rtol=1e-5, atol=1e-5)
        else:
            # Each use's scatter-add and the reduce-scatter round to bf16, each off by at most
            # 2**-8 of its partial sum: (_USES + 1) * 2**-8 = 1/64 of magnitude, under 2e-2.
            excess = (accumulated.float() - reference).abs() - 2e-2 * magnitude
            assert excess.max() <= 0, f"bf16 gradient exceeds its rounding bound by {excess.max()}"
    finally:
        gtp.wait_for_gtp_grad_reduction_on_current_stream()
        parallel_state.destroy_model_parallel()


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
