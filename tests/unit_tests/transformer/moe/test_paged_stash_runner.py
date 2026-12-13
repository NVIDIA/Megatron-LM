# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.moe.paged_stash import PagedStashManager, PagedStashRunner
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils


def _config(moe_paged_stash):
    return SimpleNamespace(moe_paged_stash=moe_paged_stash, moe_expert_rank_capacity_factor=1.5)


class _FakeTokenDispatcher:

    def __init__(self, config):
        self.config = config
        self._comm_manager = SimpleNamespace(moe_expert_rank_capacity_factor=1.5)
        self.invalidate_count = 0
        self.reset_count = 0

    def check_over_budget(self):
        return None

    def reset_over_budget(self):
        self.reset_count += 1

    def invalidate_ep_bootstrap(self):
        self.invalidate_count += 1


class _FakeMoELayer(torch.nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.token_dispatcher = _FakeTokenDispatcher(config)


class _FakeTransformerLayer(torch.nn.Module):

    def __init__(self, mlp):
        super().__init__()
        self.mlp = mlp


class _FakeStack(torch.nn.Module):

    def __init__(self, layer):
        super().__init__()
        self.layers = torch.nn.ModuleList([layer])


class _FakeMTPPredictionLayer(torch.nn.Module):

    def __init__(self, mtp_model_layer):
        super().__init__()
        self.mtp_model_layer = mtp_model_layer


class _FakeModelChunk(torch.nn.Module):

    def __init__(self, config, decoder_moe, mtp_moe, nested_mtp):
        super().__init__()
        self.config = config
        self.decoder = _FakeStack(_FakeTransformerLayer(decoder_moe))
        mtp_model_layer = _FakeTransformerLayer(mtp_moe)
        if nested_mtp:
            mtp_model_layer = _FakeStack(mtp_model_layer)
        self.mtp = _FakeStack(_FakeMTPPredictionLayer(mtp_model_layer))
        self.mtp_process = True
        # Register the decoder MoE through a second path to verify identity deduplication.
        self.duplicate_decoder_moe = decoder_moe
        self.zero_grad_count = 0

    def zero_grad_buffer(self):
        self.zero_grad_count += 1


def _run_retry(
    monkeypatch,
    training_config,
    model_config,
    decoder_config,
    mtp_config,
    nested_mtp=False,
    megakernel=False,
):
    decoder_moe = _FakeMoELayer(decoder_config)
    mtp_moe = _FakeMoELayer(mtp_config)
    if megakernel:
        for moe_layer in (decoder_moe, mtp_moe):
            moe_layer.megakernel_experts = moe_layer.token_dispatcher
            moe_layer.token_dispatcher = None
    model = _FakeModelChunk(model_config, decoder_moe, mtp_moe, nested_mtp=nested_mtp)

    values_seen_by_forward = []

    def forward_backward_func(**_):
        values_seen_by_forward.append(
            (
                training_config.moe_paged_stash,
                model_config.moe_paged_stash,
                decoder_config.moe_paged_stash,
                mtp_config.moe_paged_stash,
            )
        )
        return len(values_seen_by_forward)

    release_stash_buffer_calls = []
    fake_stash_manager = SimpleNamespace(
        overflow=None,
        host_spill=None,
        release_stash_buffers=lambda: release_stash_buffer_calls.append(None),
    )
    monkeypatch.setattr(PagedStashManager, 'STASH_MGR', fake_stash_manager)
    runner = PagedStashRunner(
        config=training_config,
        copy_main_params=False,
        model=[model],
        optimizer=None,
        forward_backward_func=forward_backward_func,
    )
    overflow_results = iter([(1, 0, 0), (0, 0, 0)])
    runner.check_moe_overflow = lambda: next(overflow_results)

    result = runner(
        model=[model], data_iterator=None, num_microbatches=1, seq_length=1, forward_only=False
    )

    return SimpleNamespace(
        runner=runner,
        result=result,
        model=model,
        decoder_moe=decoder_moe,
        mtp_moe=mtp_moe,
        values_seen_by_forward=values_seen_by_forward,
        release_stash_buffer_calls=release_stash_buffer_calls,
    )


@pytest.mark.parametrize("megakernel", [False, True])
def test_retry_preserves_shared_root_config_behavior(monkeypatch, megakernel):
    """Models whose MoE modules share the root config retain their existing behavior."""
    training_config = _config(True)
    model_config = _config(True)

    run = _run_retry(
        monkeypatch,
        training_config=training_config,
        model_config=model_config,
        decoder_config=model_config,
        mtp_config=model_config,
        megakernel=megakernel,
    )

    assert run.runner.moe_layers == ([] if megakernel else [run.decoder_moe, run.mtp_moe])
    assert run.runner.megakernel_moe_layers == (
        [run.decoder_moe, run.mtp_moe] if megakernel else []
    )
    assert [id(config) for config in run.runner._configs_to_sync_moe_paged_stash] == [
        id(training_config),
        id(model_config),
    ]
    assert run.values_seen_by_forward == [(True, True, True, True), (False, False, False, False)]
    assert run.result == 2
    assert run.model.zero_grad_count == 1
    assert len(run.release_stash_buffer_calls) == 1
    for moe_layer in (run.decoder_moe, run.mtp_moe):
        backend = moe_layer.megakernel_experts if megakernel else moe_layer.token_dispatcher
        assert backend.reset_count == (0 if megakernel else 1)
        assert backend.invalidate_count == 2
        assert backend._comm_manager.moe_expert_rank_capacity_factor == 1.5
    assert training_config.moe_paged_stash is True
    assert model_config.moe_paged_stash is True


def test_retry_disables_and_restores_per_module_configs(monkeypatch):
    """Retry must disable direct and nested-MTP MoE configs, then restore each value."""
    training_config = _config(True)
    model_config = _config(True)
    decoder_moe_config = _config(True)
    mtp_moe_config = _config(False)

    run = _run_retry(
        monkeypatch,
        training_config=training_config,
        model_config=model_config,
        decoder_config=decoder_moe_config,
        mtp_config=mtp_moe_config,
        nested_mtp=True,
    )

    assert run.runner.moe_layers == [run.decoder_moe, run.mtp_moe]
    assert [id(config) for config in run.runner._configs_to_sync_moe_paged_stash] == [
        id(training_config),
        id(model_config),
        id(decoder_moe_config),
        id(mtp_moe_config),
    ]
    assert run.values_seen_by_forward == [(True, True, True, False), (False, False, False, False)]
    assert run.result == 2
    assert run.model.zero_grad_count == 1
    assert len(run.release_stash_buffer_calls) == 1
    assert run.decoder_moe.token_dispatcher.reset_count == 1
    assert run.mtp_moe.token_dispatcher.reset_count == 1
    assert run.decoder_moe.token_dispatcher.invalidate_count == 2
    assert run.mtp_moe.token_dispatcher.invalidate_count == 2
    assert run.decoder_moe.token_dispatcher._comm_manager.moe_expert_rank_capacity_factor == 1.5
    assert run.mtp_moe.token_dispatcher._comm_manager.moe_expert_rank_capacity_factor == 1.5
    assert (
        training_config.moe_paged_stash,
        model_config.moe_paged_stash,
        decoder_moe_config.moe_paged_stash,
        mtp_moe_config.moe_paged_stash,
    ) == (True, True, True, False)


def test_hybrid_mtp_dispatcher_signals_over_budget(monkeypatch):
    # No dispatch kernels run. Exercise real decoder/MTP module and dispatcher construction
    # even in environments without the optional HybridEP kernel.
    monkeypatch.setattr("megatron.core.transformer.moe.token_dispatcher.hybrid_ep_dispatch", Mock())
    monkeypatch.setattr(PagedStashManager, "STASH_MGR", None)
    Utils.initialize_model_parallel()
    try:
        model_parallel_cuda_manual_seed(42)
        config = TransformerConfig(
            num_layers=1,
            hidden_size=64,
            num_attention_heads=4,
            num_moe_experts=4,
            moe_grouped_gemm=True,
            moe_router_topk=2,
            add_bias_linear=False,
            moe_token_dispatcher_type="flex",
            moe_flex_dispatcher_backend="hybridep",
        )
        model = HybridModel(
            config=config,
            hybrid_stack_spec=hybrid_stack_spec,
            vocab_size=32,
            max_sequence_length=16,
            hybrid_layer_pattern="E/*E",
        )
        runner = PagedStashRunner(config, False, [model], None, None)
        mtp_moe = model.mtp.layers[0].mtp_model_layer.layers[1].mlp
        assert runner.moe_layers == [model.decoder.layers[0].mlp, mtp_moe]
        mtp_moe.token_dispatcher.check_over_budget().fill_(torch.distributed.get_rank() == 0)
        assert runner.check_moe_overflow() == (0, 1, 0)
    finally:
        Utils.destroy_model_parallel()


def test_retry_stages_only_overlapped_reused_mxfp8_buffers(monkeypatch):
    class _DistributedOptimizer:

        def __init__(self, *, reuse_grad_buffer, overlap_param_gather):
            self.ddp_config = SimpleNamespace(
                reuse_grad_buf_for_mxfp8_param_ag=reuse_grad_buffer,
                overlap_param_gather=overlap_param_gather,
            )
            self.shard_fp32_from_float16_groups = []
            self._copy_main_params_to_param_buffer = Mock()

    overlapped = _DistributedOptimizer(reuse_grad_buffer=True, overlap_param_gather=True)
    nonoverlapped = _DistributedOptimizer(reuse_grad_buffer=True, overlap_param_gather=False)
    dedicated_buffer = _DistributedOptimizer(reuse_grad_buffer=False, overlap_param_gather=True)
    optimizer = SimpleNamespace(
        zero_grad=Mock(), chained_optimizers=[overlapped, nonoverlapped, dedicated_buffer]
    )
    model_chunk = SimpleNamespace(zero_grad_buffer=Mock())
    stash_manager = SimpleNamespace(overflow=None, host_spill=None, release_stash_buffers=Mock())
    runner = PagedStashRunner.__new__(PagedStashRunner)
    runner.moe_layers = []
    runner.megakernel_moe_layers = []
    runner._required_recv_capacity = None
    runner.stash_manager = stash_manager
    runner.copy_main_params = True
    runner.model = [model_chunk]
    runner.optimizer = optimizer
    runner.forward_backward_func = object()
    runner._set_moe_paged_stash_all = Mock()

    monkeypatch.setattr(
        "megatron.core.transformer.moe.paged_stash.DistributedOptimizer", _DistributedOptimizer
    )
    monkeypatch.setattr(
        "megatron.core.transformer.moe.paged_stash.nccl_ep_release_context", lambda: None
    )

    runner.prepare_for_rerun()

    overlapped._copy_main_params_to_param_buffer.assert_called_once_with()
    nonoverlapped._copy_main_params_to_param_buffer.assert_not_called()
    dedicated_buffer._copy_main_params_to_param_buffer.assert_not_called()


def test_prepare_for_rerun_resets_all_router_accumulators_and_metrics_in_place(monkeypatch):
    """Overflow retry discards all per-step router accumulators and MoE metrics in place."""
    from megatron.core.transformer.moe.moe_logging import get_moe_metrics_tracker

    class _FakeRouter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("qb_histogram", torch.ones((4, 8), dtype=torch.int32))
            self.register_buffer("qb_logit_span", torch.tensor(3.5))
            self.register_buffer("qb_beta_accum", torch.ones(4))
            self.register_buffer("qb_beta_count", torch.tensor(2, dtype=torch.long))
            self.register_buffer("local_tokens_per_expert", torch.tensor([3, 4, 5, 6]))
            self.register_buffer("global_tokens_per_expert", torch.tensor([3.0, 4.0, 5.0, 6.0]))
            self.register_buffer("ga_steps", torch.tensor(2.0))

        def reset_global_aux_loss_tracker(self):
            self.global_tokens_per_expert.zero_()
            self.ga_steps.zero_()

    class _PlainMoELayer(torch.nn.Module):
        """MoE layer whose dispatcher does not expose check_over_budget (e.g. alltoall)."""

        def __init__(self, config):
            super().__init__()
            self.config = config
            self.router = _FakeRouter()
            self.token_dispatcher = SimpleNamespace()

    cfg = _config(True)
    decoder_moe = _FakeMoELayer(cfg)
    decoder_moe.router = _FakeRouter()
    plain_moe = _PlainMoELayer(cfg)
    model = _FakeModelChunk(cfg, decoder_moe, plain_moe, nested_mtp=False)

    fake_stash_manager = SimpleNamespace(
        overflow=None, host_spill=None, release_stash_buffers=Mock()
    )
    monkeypatch.setattr(PagedStashManager, "STASH_MGR", fake_stash_manager)
    monkeypatch.setattr(
        "megatron.core.transformer.moe.paged_stash.nccl_ep_release_context", lambda: None
    )

    runner = PagedStashRunner(
        config=cfg,
        copy_main_params=False,
        model=[model],
        optimizer=None,
        forward_backward_func=object(),
    )

    routers = [decoder_moe.router, plain_moe.router]
    ptrs_before = [
        (
            r.qb_histogram.data_ptr(),
            r.qb_logit_span.data_ptr(),
            r.qb_beta_accum.data_ptr(),
            r.qb_beta_count.data_ptr(),
            r.local_tokens_per_expert.data_ptr(),
            r.global_tokens_per_expert.data_ptr(),
            r.ga_steps.data_ptr(),
        )
        for r in routers
    ]

    tracker = get_moe_metrics_tracker()
    monkeypatch.setattr(tracker, "_metrics", {})
    tracker.record("global_load_balancing_loss", torch.tensor(2.5), layer_number=1, num_layers=2)
    tracker.record("load_balancing_loss", torch.tensor(1.25), layer_number=1, num_layers=2)

    # Eval rerun (is_training=False) must not touch training accumulators or metrics.
    runner.prepare_for_rerun(is_training=False)
    assert decoder_moe.router.ga_steps.item() == 2.0
    assert plain_moe.router.local_tokens_per_expert.sum().item() == 18
    assert tracker.metrics["global_load_balancing_loss"].values[0].item() == pytest.approx(2.5)

    # Training rerun resets every router accumulator in place and clears MoE metrics.
    runner.prepare_for_rerun(is_training=True)
    for r, old_ptrs in zip(routers, ptrs_before):
        assert r.qb_histogram.sum().item() == 0
        assert r.qb_logit_span.item() == 0.0
        assert r.qb_beta_accum.sum().item() == 0.0
        assert r.qb_beta_count.item() == 0
        assert r.local_tokens_per_expert.sum().item() == 0
        assert r.global_tokens_per_expert.sum().item() == 0.0
        assert r.ga_steps.item() == 0.0
        assert (
            r.qb_histogram.data_ptr(),
            r.qb_logit_span.data_ptr(),
            r.qb_beta_accum.data_ptr(),
            r.qb_beta_count.data_ptr(),
            r.local_tokens_per_expert.data_ptr(),
            r.global_tokens_per_expert.data_ptr(),
            r.ga_steps.data_ptr(),
        ) == old_ptrs
    assert tracker.metrics["global_load_balancing_loss"].values.sum().item() == 0.0
    assert tracker.metrics["load_balancing_loss"].values.sum().item() == 0.0


def test_runner_restores_configs_when_retry_raises(monkeypatch):
    """PagedStashRunner restores moe_paged_stash and capacity factor even if retry raises."""
    training_config = _config(True)
    model_config = _config(True)
    decoder_moe = _FakeMoELayer(model_config)
    mtp_moe = _FakeMoELayer(model_config)
    model = _FakeModelChunk(model_config, decoder_moe, mtp_moe, nested_mtp=False)

    fake_stash_manager = SimpleNamespace(
        overflow=None, host_spill=None, release_stash_buffers=lambda: None
    )
    monkeypatch.setattr(PagedStashManager, "STASH_MGR", fake_stash_manager)
    monkeypatch.setattr(
        "megatron.core.transformer.moe.paged_stash.nccl_ep_release_context", lambda: None
    )

    attempts = 0

    def failing_retry(**_):
        nonlocal attempts
        attempts += 1
        if attempts == 2:
            raise RuntimeError("simulated retry failure")
        return None

    runner = PagedStashRunner(
        config=training_config,
        copy_main_params=False,
        model=[model],
        optimizer=None,
        forward_backward_func=failing_retry,
    )
    runner.check_moe_overflow = lambda: (1, 0, 0)

    with pytest.raises(RuntimeError, match="simulated retry failure"):
        runner(
            model=[model], data_iterator=None, num_microbatches=1, seq_length=1, forward_only=False
        )

    assert training_config.moe_paged_stash is True
    assert model_config.moe_paged_stash is True
    assert decoder_moe.token_dispatcher._comm_manager.moe_expert_rank_capacity_factor == 1.5
    assert mtp_moe.token_dispatcher._comm_manager.moe_expert_rank_capacity_factor == 1.5
