# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.experimental_attention_variant.dsa import DSAIndexerLossLoggingHelper
from megatron.core.transformer.moe.moe_logging import MoEMetricsTracker
from megatron.core.transformer.moe.paged_stash import PagedStashManager, PagedStashRunner
from megatron.core.transformer.multi_token_prediction import MTPLossLoggingHelper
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


class _FakeRouter(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.expert_bias = torch.zeros(4)
        self.qb_beta = torch.zeros(4)
        self.qb_bin_bounds = torch.zeros(4)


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


def test_retry_discards_router_updates_and_loss_logs_of_failed_attempt(monkeypatch):
    """A retried step updates router state and adds to the loss logs once."""
    config = _config(True)
    decoder_moe = _FakeMoELayer(config)
    decoder_moe.router = _FakeRouter()
    model = _FakeModelChunk(config, decoder_moe, _FakeMoELayer(config), nested_mtp=False)
    tracker = MoEMetricsTracker()
    monkeypatch.setattr("megatron.core.transformer.moe.moe_logging._MOE_METRICS_TRACKER", tracker)
    mtp_tracker = {"loss_values": torch.zeros(1)}
    monkeypatch.setattr(MTPLossLoggingHelper, 'tracker', mtp_tracker)
    dsa_tracker = {"values": torch.zeros(1)}
    monkeypatch.setattr(DSAIndexerLossLoggingHelper, 'tracker', dsa_tracker)

    def forward_backward_func(**_):
        tracker.record("paged_stash_retry_metric", torch.tensor(1.0), layer_number=1, num_layers=1)
        mtp_tracker["loss_values"].add_(1)
        dsa_tracker["values"].add_(1)
        decoder_moe.router.expert_bias.add_(1)
        decoder_moe.router.qb_beta.add_(1)
        decoder_moe.router.qb_bin_bounds.add_(1)

    monkeypatch.setattr(
        PagedStashManager,
        'STASH_MGR',
        SimpleNamespace(overflow=None, host_spill=None, release_stash_buffers=lambda: None),
    )
    runner = PagedStashRunner(
        config=config,
        copy_main_params=False,
        model=[model],
        optimizer=None,
        forward_backward_func=forward_backward_func,
    )
    overflow_results = iter([(0, 1, 0), (0, 0, 0)])
    runner.check_moe_overflow = lambda: next(overflow_results)

    runner(model=[model], data_iterator=None, num_microbatches=1, seq_length=1, forward_only=False)

    assert torch.equal(decoder_moe.router.expert_bias, torch.ones(4))
    assert torch.equal(decoder_moe.router.qb_beta, torch.ones(4))
    assert torch.equal(decoder_moe.router.qb_bin_bounds, torch.ones(4))
    assert tracker.metrics["paged_stash_retry_metric"].values.tolist() == [1.0]
    assert mtp_tracker["loss_values"].tolist() == [1.0]
    assert dsa_tracker["values"].tolist() == [1.0]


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
