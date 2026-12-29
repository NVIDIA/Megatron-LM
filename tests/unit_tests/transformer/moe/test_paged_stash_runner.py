# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron.core.transformer.moe.paged_stash import PagedStashManager, PagedStashRunner


def _config(moe_paged_stash):
    return SimpleNamespace(
        moe_paged_stash=moe_paged_stash,
        moe_expert_rank_capacity_factor=1.5,
        cuda_graph_impl="none",
        cuda_graph_modules=[],
    )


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


def _overflow_check_runner(monkeypatch, moe_layers, reduced_over_budget_ranks):
    """A runner whose flag reduction reports ``reduced_over_budget_ranks`` over-budget ranks."""
    runner = PagedStashRunner.__new__(PagedStashRunner)
    runner.moe_layers = moe_layers
    reductions = []

    def all_reduce(tensor, op=None):
        reductions.append(tensor.clone())
        if len(reductions) == 1:
            tensor[1] = reduced_over_budget_ranks

    zero = lambda: torch.zeros(1, dtype=torch.bool)
    monkeypatch.setattr(
        "megatron.core.transformer.moe.paged_stash.check_paged_stash_overflow", zero
    )
    monkeypatch.setattr(
        "megatron.core.transformer.moe.paged_stash.check_paged_stash_host_spill", zero
    )
    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    return runner, reductions


def _reporting_layer(required_rows, tokens_per_rank, topk):
    dispatcher = SimpleNamespace(
        check_over_budget=lambda: torch.tensor([required_rows is not None]),
        check_required_capacity=lambda: (
            None if required_rows is None else torch.tensor([required_rows], dtype=torch.int64)
        ),
        _comm_manager=SimpleNamespace(_max_tokens_per_rank=tokens_per_rank, router_topk=topk),
    )
    return SimpleNamespace(token_dispatcher=dispatcher)


def test_overflow_check_reports_required_capacity_factor(monkeypatch):
    layers = [_reporting_layer(6400, 1024, 4), _reporting_layer(9216, 1024, 4)]
    runner, reductions = _overflow_check_runner(monkeypatch, layers, reduced_over_budget_ranks=1)

    assert runner.check_moe_overflow() == (0, 1, 0)

    assert len(reductions) == 2
    assert reductions[1].tolist() == [9216, 4096]
    assert runner._required_recv_capacity == 9216
    assert runner._required_capacity_factor == 9216 / 4096


def test_overflow_check_joins_reduction_on_rank_without_moe_layers(monkeypatch):
    """Another rank is over budget: a dense pipeline stage still enters the second reduction."""
    runner, reductions = _overflow_check_runner(monkeypatch, [], reduced_over_budget_ranks=3)

    assert runner.check_moe_overflow() == (0, 3, 0)

    assert len(reductions) == 2
    assert reductions[1].tolist() == [0, 0]
    assert runner._required_recv_capacity is None
    assert runner._required_capacity_factor is None


def test_overflow_check_leaves_capacity_unknown_when_backend_reports_only_a_flag(monkeypatch):
    layers = [_reporting_layer(0, 1024, 4)]
    runner, reductions = _overflow_check_runner(monkeypatch, layers, reduced_over_budget_ranks=1)

    runner.check_moe_overflow()

    assert len(reductions) == 2
    assert runner._required_recv_capacity is None
    assert runner._required_capacity_factor is None


def test_overflow_check_keeps_single_reduction_without_overflow(monkeypatch):
    layers = [_reporting_layer(None, 1024, 4)]
    runner, reductions = _overflow_check_runner(monkeypatch, layers, reduced_over_budget_ranks=0)

    assert runner.check_moe_overflow() == (0, 0, 0)
    assert len(reductions) == 1


def test_hybrid_ep_overflow_flag_accumulates_reported_rows_only():
    from megatron.core.transformer.moe.token_dispatcher import _HybridEPManager

    manager = _HybridEPManager.__new__(_HybridEPManager)
    manager.over_budget = torch.zeros(1, dtype=torch.bool)
    manager.required_recv = torch.zeros(1, dtype=torch.int64)

    manager._record_overflow(torch.tensor(0, dtype=torch.int32), 512)
    assert not manager.over_budget.item() and manager.required_recv.item() == 0

    # A build that only signals the overflow: over budget, demand unknown.
    manager._record_overflow(torch.tensor(1, dtype=torch.int32), 512)
    assert manager.over_budget.item() and manager.required_recv.item() == 0

    # A build that reports the padded row count: the peak over dispatches is kept.
    manager._record_overflow(torch.tensor(4800, dtype=torch.int32), 512)
    manager._record_overflow(torch.tensor(4096, dtype=torch.int32), 512)
    manager._record_overflow(torch.tensor(0, dtype=torch.int32), 512)
    assert manager.over_budget.item() and manager.required_recv.item() == 4800
    assert manager._max_tokens_per_rank == 512


# --- Capacity overflow recovery (moe_capacity_overflow_recovery) ---------------------------------


def _recovery_config(**overrides):
    values = dict(
        moe_paged_stash=True,
        moe_expert_rank_capacity_factor=1.5,
        moe_expert_rank_capacity_max_factor=None,
        moe_capacity_overflow_recovery=True,
        moe_capacity_overflow_max_recoveries=2,
        cuda_graph_impl="transformer_engine",
        cuda_graph_modules=[],
        cuda_graph_warmup_steps=2,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _recovery_runner(monkeypatch, config, overflow_results):
    """A real runner over the fake model, with TE graphs marked captured and the overflow
    results of successive attempts scripted. ``events`` records the order of what it does."""
    monkeypatch.setattr(
        "megatron.core.transformer.multi_token_prediction.MultiTokenPredictionLayer",
        _FakeMTPPredictionLayer,
    )
    monkeypatch.setattr(
        "megatron.core.transformer.moe.paged_stash.nccl_ep_release_context", lambda: None
    )
    events = []
    decoder_moe, mtp_moe = _FakeMoELayer(config), _FakeMoELayer(config)
    model = _FakeModelChunk(config, decoder_moe, mtp_moe, nested_mtp=False)
    stash_manager = SimpleNamespace(
        overflow=None,
        host_spill=None,
        release_stash_buffers=lambda: events.append("release_stash"),
        restart_capture=lambda: events.append("restart_stash_capture"),
    )
    monkeypatch.setattr(PagedStashManager, 'STASH_MGR', stash_manager)

    def forward_backward_func(**_):
        factor = decoder_moe.token_dispatcher._comm_manager.moe_expert_rank_capacity_factor
        events.append(("step", factor, config.moe_paged_stash))

    runner = PagedStashRunner(
        config=config,
        copy_main_params=False,
        model=[model],
        optimizer=None,
        forward_backward_func=forward_backward_func,
    )
    runner.set_te_graph_recapture(
        reset=lambda: events.append("delete_graphs"), capture=lambda: events.append("capture")
    )
    runner.mark_te_graph_captured(num_microbatches=1)
    results = iter(overflow_results)

    def check_moe_overflow():
        stash, over_budget, required_factor = next(results)
        runner._required_capacity_factor = required_factor
        return stash, over_budget, 0

    runner.check_moe_overflow = check_moe_overflow

    def step():
        runner(
            model=[model], data_iterator=None, num_microbatches=1, seq_length=1, forward_only=False
        )

    return runner, step, events, decoder_moe


def test_overflow_recovery_reruns_grows_and_captures_again(monkeypatch):
    config = _recovery_config()
    clean = (0, 0, None)
    runner, step, events, moe = _recovery_runner(
        monkeypatch, config, [(0, 3, 2.31), clean, clean, clean, clean]
    )

    step()  # overflows after capture: graphs deleted, rerun without the budget, factor raised

    assert events == [
        ("step", 1.5, True),
        "delete_graphs",
        "release_stash",
        ("step", None, False),
        "restart_stash_capture",
    ]
    # 2.31 needed, plus 10 % headroom, rounded up to two decimals.
    assert config.moe_expert_rank_capacity_factor == 2.55
    assert moe.token_dispatcher._comm_manager.moe_expert_rank_capacity_factor == 2.55
    assert config.moe_paged_stash is True
    assert not runner._te_graph_capture_finished
    assert runner._overflow_recoveries == 1

    del events[:]
    step()
    step()  # the two warmup steps run eagerly with the new budget
    assert events == [("step", 2.55, True), ("step", 2.55, True)]
    assert not runner._te_graph_capture_finished

    del events[:]
    step()  # then the graphs are captured again, before the step
    assert events == ["capture", ("step", 2.55, True)]
    assert runner._te_graph_capture_finished


def test_overflow_recovery_is_bounded(monkeypatch):
    """After moe_capacity_overflow_max_recoveries the next overflow ends the job as before."""
    config = _recovery_config(moe_capacity_overflow_max_recoveries=1, cuda_graph_warmup_steps=0)
    clean = (0, 0, None)
    runner, step, events, _ = _recovery_runner(
        monkeypatch, config, [(0, 1, 1.8), clean, (0, 1, 2.4)]
    )

    step()
    assert runner._overflow_recoveries == 1
    with pytest.raises(RuntimeError, match="already handled 1 overflow"):
        step()


def test_overflow_after_capture_still_fails_without_recovery(monkeypatch):
    config = _recovery_config(moe_capacity_overflow_recovery=False)
    runner, step, events, _ = _recovery_runner(monkeypatch, config, [(0, 1, 1.8)])

    with pytest.raises(RuntimeError, match="Dynamic fallback is not supported"):
        step()
    assert "delete_graphs" not in events


@pytest.mark.parametrize(
    "required, max_factor, expected",
    [
        (2.31, None, 2.55),  # reported need + 10 %, rounded up
        (None, None, 1.88),  # need not reported: one step of 25 %
        (2.31, 2.0, 2.0),  # bounded by moe_expert_rank_capacity_max_factor
        (2.0, None, 2.2),  # exactly 2.2, not 2.21 from floating point
        (1.2, None, 1.5),  # never below the current factor
    ],
)
def test_grown_capacity_factor(required, max_factor, expected):
    runner = PagedStashRunner.__new__(PagedStashRunner)
    runner.config = _recovery_config(moe_expert_rank_capacity_max_factor=max_factor)
    runner._recovery_required_factor = required

    assert runner._grown_capacity_factor() == pytest.approx(expected)


def test_stash_only_overflow_recovers_without_changing_the_factor(monkeypatch):
    config = _recovery_config()
    runner, step, events, moe = _recovery_runner(monkeypatch, config, [(2, 0, None), (0, 0, None)])

    step()

    assert config.moe_expert_rank_capacity_factor == 1.5
    assert moe.token_dispatcher._comm_manager.moe_expert_rank_capacity_factor == 1.5
    assert events[-1] == "restart_stash_capture"
    assert runner._steps_until_recapture == 2


def _rerun_runner(monkeypatch, grows):
    """A runner about to rerun a step whose required capacity was reported."""
    monkeypatch.setattr(
        "megatron.core.transformer.moe.paged_stash.nccl_ep_release_context", lambda: None
    )
    dispatcher = SimpleNamespace(
        _comm_manager=SimpleNamespace(),
        grow_ep_recv_capacity=Mock(return_value=grows),
        reset_over_budget=Mock(),
        invalidate_ep_bootstrap=Mock(),
    )
    runner = PagedStashRunner.__new__(PagedStashRunner)
    runner.moe_layers = [SimpleNamespace(token_dispatcher=dispatcher)]
    runner._required_recv_capacity = 4096
    runner.stash_manager = SimpleNamespace(overflow=None, host_spill=None)
    runner.copy_main_params = False
    runner.model = []
    runner.optimizer = None
    runner.forward_backward_func = object()
    runner._set_moe_paged_stash_all = Mock()
    return runner, dispatcher


def test_rerun_reports_grown_receive_capacity_only_when_a_backend_grew(monkeypatch):
    """HybridEP reports a required capacity but has no receive budget: no NCCL EP message."""
    messages = []
    # log_single_rank writes on rank 0 only; record the calls so the test holds on every rank.
    monkeypatch.setattr(
        "megatron.core.transformer.moe.paged_stash.log_single_rank",
        lambda logger, level, message: messages.append(message),
    )

    runner, dispatcher = _rerun_runner(monkeypatch, grows=False)
    runner.prepare_for_rerun(is_training=False)
    dispatcher.grow_ep_recv_capacity.assert_called_once_with(4096)
    assert not any("NCCL EP: grew" in m for m in messages)

    runner, _ = _rerun_runner(monkeypatch, grows=True)
    runner.prepare_for_rerun(is_training=False)
    assert any("NCCL EP: grew the receive capacity to 4096" in m for m in messages)


def test_overflow_before_recapture_raises_the_factor_without_using_a_recovery(monkeypatch):
    """A HybridEP build that only signals the overflow: the eager step after the recovery
    overflows again. The factor rises again and the eager steps start over; no capture is spent
    on the budget that overflowed, and no second recovery is used."""
    config = _recovery_config()
    clean = (0, 0, None)
    runner, step, events, moe = _recovery_runner(
        monkeypatch, config, [(0, 2, None), clean, (0, 1, None), clean, clean, clean, clean]
    )

    step()  # recovery: 1.5 -> 1.88 (one blind step)
    assert config.moe_expert_rank_capacity_factor == pytest.approx(1.88)
    assert runner._overflow_recoveries == 1

    del events[:]
    step()  # first eager step overflows again: 1.88 -> 2.35, eager steps start over
    assert config.moe_expert_rank_capacity_factor == pytest.approx(2.35)
    assert moe.token_dispatcher._comm_manager.moe_expert_rank_capacity_factor == pytest.approx(2.35)
    assert runner._overflow_recoveries == 1
    assert runner._steps_until_recapture == 2
    assert "delete_graphs" not in events and "capture" not in events
    assert events[-1] == "restart_stash_capture"

    del events[:]
    step()
    step()
    assert "capture" not in events
    del events[:]
    step()
    assert events[0] == "capture"
    assert runner._te_graph_capture_finished


def test_overflow_before_recapture_at_the_ceiling_changes_nothing(monkeypatch):
    config = _recovery_config(moe_expert_rank_capacity_max_factor=1.5)
    clean = (0, 0, None)
    runner, step, events, _ = _recovery_runner(
        monkeypatch, config, [(0, 1, 2.4), clean, (0, 1, 2.4), clean, clean, clean]
    )

    step()  # recovery; the factor is already at the ceiling
    step()  # eager step overflows: rerun as before capture, countdown continues
    assert config.moe_expert_rank_capacity_factor == 1.5
    assert runner._steps_until_recapture == 1

    del events[:]
    step()
    assert "capture" not in events
    del events[:]
    step()
    assert events[0] == "capture"


def test_overflow_recovery_without_a_limit(monkeypatch):
    """moe_capacity_overflow_max_recoveries = 0: every overflow after capture is recovered."""
    config = _recovery_config(
        moe_capacity_overflow_max_recoveries=0,
        moe_expert_rank_capacity_max_factor=1.5,
        cuda_graph_warmup_steps=0,
    )
    clean = (0, 0, None)
    script = []
    for _ in range(12):
        script += [(0, 1, 2.4), clean, clean]  # overflow + rerun, then the step that recaptures
    runner, step, events, _ = _recovery_runner(monkeypatch, config, script)

    for _ in range(24):
        step()
    assert runner._overflow_recoveries == 12
    assert config.moe_expert_rank_capacity_factor == 1.5


def test_te_graph_capture_does_not_leave_an_overflow_behind():
    """The capture runs the MoE layers on sample inputs; what that leaves in the overflow
    accounting must not be read as an overflow of the first graphed training step."""
    dispatcher = SimpleNamespace(reset_over_budget=Mock())
    runner = PagedStashRunner.__new__(PagedStashRunner)
    runner.moe_layers = [SimpleNamespace(token_dispatcher=dispatcher)]
    runner.stash_manager = SimpleNamespace(
        overflow=torch.ones(1, dtype=torch.int32), host_spill=torch.ones(1, dtype=torch.int32)
    )

    runner.mark_te_graph_captured(num_microbatches=4)

    dispatcher.reset_over_budget.assert_called_once_with()
    assert runner.stash_manager.overflow.item() == 0
    assert runner.stash_manager.host_spill.item() == 0
    assert runner._te_graph_capture_finished
    assert runner._te_graph_runtime_num_microbatches == 4
