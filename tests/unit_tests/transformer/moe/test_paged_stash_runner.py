# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron.core.transformer.moe.paged_stash import PagedStashManager, PagedStashRunner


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
    monkeypatch.setattr(
        "megatron.core.transformer.multi_token_prediction.MultiTokenPredictionLayer",
        _FakeMTPPredictionLayer,
    )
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

    assert run.runner.moe_layers == [run.decoder_moe]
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
    assert run.mtp_moe.token_dispatcher.reset_count == 0
    assert run.decoder_moe.token_dispatcher.invalidate_count == 2
    assert run.mtp_moe.token_dispatcher.invalidate_count == 0
    assert run.decoder_moe.token_dispatcher._comm_manager.moe_expert_rank_capacity_factor == 1.5
    assert run.mtp_moe.token_dispatcher._comm_manager.moe_expert_rank_capacity_factor == 1.5
    assert (
        training_config.moe_paged_stash,
        model_config.moe_paged_stash,
        decoder_moe_config.moe_paged_stash,
        mtp_moe_config.moe_paged_stash,
    ) == (True, True, True, False)


@pytest.mark.parametrize(
    ("is_training", "hooks_active", "captured"),
    [(True, True, False), (True, False, False), (True, False, True), (False, True, True)],
)
def test_retry_prepares_parameter_sync_only_when_the_next_forward_consumes_it(
    monkeypatch, is_training, hooks_active, captured
):
    """Retry clears gradients first; eval and a discarded graph do not stage new payloads."""
    events = []
    receive = torch.full((4,), 7.0)

    def clear_gradients():
        receive.zero_()
        events.append("clear")

    def prepare_parameters():
        assert torch.count_nonzero(receive) == 0
        receive.fill_(3)
        events.append("stage")

    optimizer = SimpleNamespace(
        zero_grad=Mock(), prepare_model_params_for_param_sync=prepare_parameters
    )
    model_chunk = SimpleNamespace(
        zero_grad_buffer=clear_gradients,
        remove_forward_pre_hook_handles={object(): object()} if hooks_active else {},
    )
    stash_manager = SimpleNamespace(overflow=None, host_spill=None, release_stash_buffers=Mock())
    runner = PagedStashRunner.__new__(PagedStashRunner)
    runner.moe_layers = []
    runner.megakernel_moe_layers = []
    runner._required_recv_capacity = None
    runner.stash_manager = stash_manager
    runner.model = [model_chunk]
    runner.optimizer = optimizer
    runner._set_moe_paged_stash_all = Mock()

    class _GraphWrapper:
        cuda_graph = {"training": object() if captured else None}

        def reset_cuda_graph(self, *, stage):
            self.cuda_graph[stage] = None
            events.append("reset")

    runner.forward_backward_func = _GraphWrapper() if captured else object()
    monkeypatch.setattr(
        "megatron.core.transformer.moe.paged_stash.FullCudaGraphWrapper", _GraphWrapper
    )
    monkeypatch.setattr(
        "megatron.core.transformer.moe.paged_stash.nccl_ep_release_context", lambda: None
    )

    runner.prepare_for_rerun(is_training=is_training)

    expected = ["clear"]
    if is_training and hooks_active:
        expected.append("stage")
        torch.testing.assert_close(receive, torch.full_like(receive, 3), rtol=0, atol=0)
    else:
        assert torch.count_nonzero(receive) == 0
    if captured:
        expected.append("reset")
    assert events == expected
    optimizer.zero_grad.assert_called_once_with()
    assert stash_manager.release_stash_buffers.call_count == int(is_training)
