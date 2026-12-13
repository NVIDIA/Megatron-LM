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


def test_retry_restores_configs_and_capacity_factor_on_exception(monkeypatch):
    training_config = _config(True)
    model_config = _config(True)
    decoder_moe = _FakeMoELayer(model_config)
    mtp_moe = _FakeMoELayer(model_config)
    model = _FakeModelChunk(model_config, decoder_moe, mtp_moe, nested_mtp=False)

    attempts = 0

    def failing_forward_backward(**_):
        nonlocal attempts
        attempts += 1
        if attempts == 2:
            raise RuntimeError("boom on retry")
        return attempts

    fake_stash_manager = SimpleNamespace(
        overflow=None, host_spill=None, release_stash_buffers=lambda: None
    )
    monkeypatch.setattr(PagedStashManager, "STASH_MGR", fake_stash_manager)
    runner = PagedStashRunner(
        config=training_config,
        copy_main_params=False,
        model=[model],
        optimizer=None,
        forward_backward_func=failing_forward_backward,
    )
    runner.check_moe_overflow = lambda: (1, 0, 0)

    with pytest.raises(RuntimeError, match="boom on retry"):
        runner(
            model=[model], data_iterator=None, num_microbatches=1, seq_length=1, forward_only=False
        )

    assert attempts == 2
    assert training_config.moe_paged_stash is True
    assert model_config.moe_paged_stash is True
    assert decoder_moe.token_dispatcher._comm_manager.moe_expert_rank_capacity_factor == 1.5
    assert mtp_moe.token_dispatcher._comm_manager.moe_expert_rank_capacity_factor == 1.5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_retry_resets_router_accumulators_and_metrics_in_place(monkeypatch):
    import torch.nn.functional as F

    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer.moe.moe_logging import get_moe_metrics_tracker
    from megatron.core.transformer.moe.router import TopKRouter

    class _RouterModel(torch.nn.Module):
        def __init__(self, config, pg_collection):
            super().__init__()
            self.config = config
            moe = _FakeMoELayer(config)
            moe.router = TopKRouter(config=config, pg_collection=pg_collection).cuda()
            moe.router.set_layer_number(1)
            self.decoder = _FakeStack(_FakeTransformerLayer(moe))

        def zero_grad_buffer(self):
            for param in self.parameters():
                if param.grad is not None:
                    param.grad.zero_()

    Utils.initialize_model_parallel(1, 1)
    model_parallel_cuda_manual_seed(42)
    try:
        pg = ProcessGroupCollection.use_mpu_process_groups()
        common = dict(
            num_layers=1,
            hidden_size=32,
            ffn_hidden_size=64,
            num_attention_heads=4,
            num_moe_experts=4,
            moe_router_topk=2,
            moe_grouped_gemm=True,
            moe_use_grouped_tensor=True,
            moe_token_dispatcher_type="flex",
            moe_flex_dispatcher_backend="hybridep",
            moe_expert_rank_capacity_factor=1.5,
            moe_paged_stash=True,
            gated_linear_unit=True,
            bias_activation_fusion=True,
            activation_func=F.silu,
            add_bias_linear=False,
        )

        # Case 1: global_aux_loss + aux-loss-free expert_bias + MoEMetricsTracker
        cfg1 = TransformerConfig(
            **common,
            moe_router_load_balancing_type="global_aux_loss",
            moe_aux_loss_coeff=0.1,
            moe_router_enable_expert_bias=True,
            moe_router_score_function="sigmoid",
        )
        m_clean = _RouterModel(cfg1, pg)
        m_rerun = _RouterModel(cfg1, pg)
        m_rerun.load_state_dict(m_clean.state_dict())

        torch.manual_seed(123)
        mb0 = torch.randn(16, 2, 32, device="cuda")
        mb1 = torch.randn(16, 2, 32, device="cuda") * 3.0 + 1.5

        def run_step(model, batches):
            for x in batches:
                probs, _ = model.decoder.layers[0].mlp.router(x)
                (probs.sum() * 0.01).backward()

        get_moe_metrics_tracker().clear()
        run_step(m_clean, [mb0, mb1])
        clean_r = m_clean.decoder.layers[0].mlp.router
        clean_grad = clean_r.weight.grad.detach().clone()
        clean_local = clean_r.local_tokens_per_expert.clone()
        clean_global = clean_r.global_tokens_per_expert.clone()
        clean_ga = clean_r.ga_steps.clone()
        clean_metric = (
            get_moe_metrics_tracker().metrics["global_load_balancing_loss"].values.clone()
        )

        get_moe_metrics_tracker().clear()
        rerun_r = m_rerun.decoder.layers[0].mlp.router
        local_ptr = rerun_r.local_tokens_per_expert.data_ptr()
        global_ptr = rerun_r.global_tokens_per_expert.data_ptr()
        ga_ptr = rerun_r.ga_steps.data_ptr()

        fake_stash_manager = SimpleNamespace(
            overflow=None, host_spill=None, release_stash_buffers=lambda: None
        )
        monkeypatch.setattr(PagedStashManager, "STASH_MGR", fake_stash_manager)
        runner = PagedStashRunner(
            config=cfg1,
            copy_main_params=False,
            model=[m_rerun],
            optimizer=None,
            forward_backward_func=lambda **kw: run_step(m_rerun, list(kw["data_iterator"][0])),
        )
        overflows = iter([(1, 0, 0), (0, 0, 0)])
        runner.check_moe_overflow = lambda: next(overflows)
        runner(
            model=[m_rerun],
            data_iterator=iter([mb0, mb1]),
            num_microbatches=2,
            seq_length=16,
            forward_only=False,
        )

        torch.testing.assert_close(rerun_r.weight.grad, clean_grad, rtol=0, atol=0)
        torch.testing.assert_close(rerun_r.local_tokens_per_expert, clean_local, rtol=0, atol=0)
        torch.testing.assert_close(rerun_r.global_tokens_per_expert, clean_global, rtol=0, atol=0)
        torch.testing.assert_close(rerun_r.ga_steps, clean_ga, rtol=0, atol=0)
        torch.testing.assert_close(
            get_moe_metrics_tracker().metrics["global_load_balancing_loss"].values,
            clean_metric,
            rtol=0,
            atol=0,
        )
        assert rerun_r.local_tokens_per_expert.data_ptr() == local_ptr
        assert rerun_r.global_tokens_per_expert.data_ptr() == global_ptr
        assert rerun_r.ga_steps.data_ptr() == ga_ptr

        # Case 2: micro-batch Quantile Balancing accumulators
        cfg2 = TransformerConfig(
            **common,
            moe_router_load_balancing_type="quantile_balancing",
            moe_aux_loss_coeff=0.0,
            moe_router_score_function="sigmoid",
            moe_router_quantile_balancing_estimation_scope="micro_batch",
        )
        m_qb_clean = _RouterModel(cfg2, pg)
        m_qb_rerun = _RouterModel(cfg2, pg)
        m_qb_rerun.load_state_dict(m_qb_clean.state_dict())

        run_step(m_qb_clean, [mb0, mb1])
        clean_qb_r = m_qb_clean.decoder.layers[0].mlp.router
        rerun_qb_r = m_qb_rerun.decoder.layers[0].mlp.router
        qb_accum_ptr = rerun_qb_r.qb_beta_accum.data_ptr()
        qb_count_ptr = rerun_qb_r.qb_beta_count.data_ptr()

        runner2 = PagedStashRunner(
            config=cfg2,
            copy_main_params=False,
            model=[m_qb_rerun],
            optimizer=None,
            forward_backward_func=lambda **kw: run_step(m_qb_rerun, list(kw["data_iterator"][0])),
        )
        overflows2 = iter([(1, 0, 0), (0, 0, 0)])
        runner2.check_moe_overflow = lambda: next(overflows2)
        runner2(
            model=[m_qb_rerun],
            data_iterator=iter([mb0, mb1]),
            num_microbatches=2,
            seq_length=16,
            forward_only=False,
        )

        torch.testing.assert_close(
            rerun_qb_r.qb_beta_accum, clean_qb_r.qb_beta_accum, rtol=0, atol=0
        )
        assert rerun_qb_r.qb_beta_count.item() == clean_qb_r.qb_beta_count.item() == 2
        assert rerun_qb_r.qb_beta_accum.data_ptr() == qb_accum_ptr
        assert rerun_qb_r.qb_beta_count.data_ptr() == qb_count_ptr
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_retry_restores_router_bias_and_qb_state_with_finalize_model_grads(monkeypatch):
    """Retrying after finalize_model_grads must apply bias/QB updates exactly once, in place."""
    import torch.nn.functional as F

    from megatron.core.distributed.finalize_model_grads import finalize_model_grads
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer.moe.moe_logging import get_moe_metrics_tracker
    from megatron.core.transformer.moe.router import TopKRouter

    class _RouterModel(torch.nn.Module):
        def __init__(self, config, pg_collection):
            super().__init__()
            self.config = config
            self.ddp_config = SimpleNamespace(use_megatron_fsdp=False)
            moe = _FakeMoELayer(config)
            moe.router = TopKRouter(config=config, pg_collection=pg_collection).cuda()
            moe.router.set_layer_number(1)
            self.decoder = _FakeStack(_FakeTransformerLayer(moe))

        def finish_grad_sync(self, force_all_reduce=False):
            pass

        def zero_grad_buffer(self):
            for param in self.parameters():
                if param.grad is not None:
                    param.grad.zero_()

    Utils.initialize_model_parallel(1, 1)
    model_parallel_cuda_manual_seed(42)
    try:
        pg = ProcessGroupCollection.use_mpu_process_groups()
        common = dict(
            num_layers=1,
            hidden_size=32,
            ffn_hidden_size=64,
            num_attention_heads=4,
            num_moe_experts=4,
            moe_router_topk=2,
            moe_grouped_gemm=True,
            moe_use_grouped_tensor=True,
            moe_token_dispatcher_type="flex",
            moe_flex_dispatcher_backend="hybridep",
            moe_expert_rank_capacity_factor=1.5,
            moe_paged_stash=True,
            gated_linear_unit=True,
            bias_activation_fusion=True,
            activation_func=F.silu,
            add_bias_linear=False,
        )

        torch.manual_seed(123)
        mb0 = torch.randn(16, 2, 32, device="cuda") * 2.0 + 1.0
        mb1 = torch.randn(16, 2, 32, device="cuda") * 3.0 + 1.5

        def run_step_with_finalize(model, batches):
            for x in batches:
                probs, _ = model.decoder.layers[0].mlp.router(x)
                (probs.sum() * 0.01).backward()
            finalize_model_grads([model])

        fake_stash_manager = SimpleNamespace(
            overflow=None, host_spill=None, release_stash_buffers=lambda: None
        )
        monkeypatch.setattr(PagedStashManager, "STASH_MGR", fake_stash_manager)

        # Case 1: aux-loss-free expert_bias + global_aux_loss + MoEMetricsTracker
        cfg1 = TransformerConfig(
            **common,
            moe_router_load_balancing_type="global_aux_loss",
            moe_aux_loss_coeff=0.1,
            moe_router_enable_expert_bias=True,
            moe_router_bias_update_rate=1e-3,
            moe_router_score_function="sigmoid",
        )
        m_clean = _RouterModel(cfg1, pg)
        m_rerun = _RouterModel(cfg1, pg)
        m_rerun.load_state_dict(m_clean.state_dict())

        get_moe_metrics_tracker().clear()
        run_step_with_finalize(m_clean, [mb0, mb1])
        clean_r = m_clean.decoder.layers[0].mlp.router
        clean_bias = clean_r.expert_bias.clone()
        clean_grad = clean_r.weight.grad.detach().clone()
        clean_metric = (
            get_moe_metrics_tracker().metrics["global_load_balancing_loss"].values.clone()
        )
        assert torch.count_nonzero(clean_bias) > 0

        get_moe_metrics_tracker().clear()
        rerun_r = m_rerun.decoder.layers[0].mlp.router
        bias_ptr = rerun_r.expert_bias.data_ptr()
        runner1 = PagedStashRunner(
            config=cfg1,
            copy_main_params=False,
            model=[m_rerun],
            optimizer=None,
            forward_backward_func=lambda **kw: run_step_with_finalize(
                m_rerun, list(kw["data_iterator"][0])
            ),
        )
        overflows1 = iter([(1, 0, 0), (0, 0, 0)])
        runner1.check_moe_overflow = lambda: next(overflows1)
        runner1(
            model=[m_rerun],
            data_iterator=iter([mb0, mb1]),
            num_microbatches=2,
            seq_length=16,
            forward_only=False,
        )

        torch.testing.assert_close(rerun_r.expert_bias, clean_bias, rtol=0, atol=0)
        torch.testing.assert_close(rerun_r.weight.grad, clean_grad, rtol=0, atol=0)
        torch.testing.assert_close(
            get_moe_metrics_tracker().metrics["global_load_balancing_loss"].values,
            clean_metric,
            rtol=0,
            atol=0,
        )
        assert rerun_r.expert_bias.data_ptr() == bias_ptr
        assert runner1._saved_router_state == []

        # Case 2: micro-batch Quantile Balancing (qb_beta)
        cfg2 = TransformerConfig(
            **common,
            moe_router_load_balancing_type="quantile_balancing",
            moe_aux_loss_coeff=0.0,
            moe_router_score_function="sigmoid",
            moe_router_quantile_balancing_estimation_scope="micro_batch",
        )
        m_mb_clean = _RouterModel(cfg2, pg)
        m_mb_rerun = _RouterModel(cfg2, pg)
        m_mb_rerun.load_state_dict(m_mb_clean.state_dict())

        run_step_with_finalize(m_mb_clean, [mb0, mb1])
        clean_mb_r = m_mb_clean.decoder.layers[0].mlp.router
        assert torch.count_nonzero(clean_mb_r.qb_beta) > 0

        rerun_mb_r = m_mb_rerun.decoder.layers[0].mlp.router
        qb_beta_ptr = rerun_mb_r.qb_beta.data_ptr()
        runner2 = PagedStashRunner(
            config=cfg2,
            copy_main_params=False,
            model=[m_mb_rerun],
            optimizer=None,
            forward_backward_func=lambda **kw: run_step_with_finalize(
                m_mb_rerun, list(kw["data_iterator"][0])
            ),
        )
        overflows2 = iter([(1, 0, 0), (0, 0, 0)])
        runner2.check_moe_overflow = lambda: next(overflows2)
        runner2(
            model=[m_mb_rerun],
            data_iterator=iter([mb0, mb1]),
            num_microbatches=2,
            seq_length=16,
            forward_only=False,
        )

        torch.testing.assert_close(rerun_mb_r.qb_beta, clean_mb_r.qb_beta, rtol=0, atol=0)
        torch.testing.assert_close(rerun_mb_r.weight.grad, clean_mb_r.weight.grad, rtol=0, atol=0)
        assert rerun_mb_r.qb_beta.data_ptr() == qb_beta_ptr
        assert runner2._saved_router_state == []

        # Case 3: global-batch Quantile Balancing (expert_bias + qb_bin_bounds)
        cfg3 = TransformerConfig(
            **common,
            moe_router_load_balancing_type="quantile_balancing",
            moe_aux_loss_coeff=0.0,
            moe_router_score_function="sigmoid",
            moe_router_quantile_balancing_estimation_scope="global_batch",
            moe_router_qb_bias_space="logit",
        )
        m_gb_clean = _RouterModel(cfg3, pg)
        m_gb_rerun = _RouterModel(cfg3, pg)
        m_gb_rerun.load_state_dict(m_gb_clean.state_dict())

        initial_bounds = m_gb_clean.decoder.layers[0].mlp.router.qb_bin_bounds.clone()
        run_step_with_finalize(m_gb_clean, [mb0, mb1])
        clean_gb_r = m_gb_clean.decoder.layers[0].mlp.router
        assert torch.count_nonzero(clean_gb_r.expert_bias) > 0
        assert not torch.equal(clean_gb_r.qb_bin_bounds, initial_bounds)

        rerun_gb_r = m_gb_rerun.decoder.layers[0].mlp.router
        gb_bias_ptr = rerun_gb_r.expert_bias.data_ptr()
        gb_bounds_ptr = rerun_gb_r.qb_bin_bounds.data_ptr()
        runner3 = PagedStashRunner(
            config=cfg3,
            copy_main_params=False,
            model=[m_gb_rerun],
            optimizer=None,
            forward_backward_func=lambda **kw: run_step_with_finalize(
                m_gb_rerun, list(kw["data_iterator"][0])
            ),
        )
        overflows3 = iter([(1, 0, 0), (0, 0, 0)])
        runner3.check_moe_overflow = lambda: next(overflows3)
        runner3(
            model=[m_gb_rerun],
            data_iterator=iter([mb0, mb1]),
            num_microbatches=2,
            seq_length=16,
            forward_only=False,
        )

        torch.testing.assert_close(rerun_gb_r.expert_bias, clean_gb_r.expert_bias, rtol=0, atol=0)
        torch.testing.assert_close(
            rerun_gb_r.qb_bin_bounds, clean_gb_r.qb_bin_bounds, rtol=0, atol=0
        )
        torch.testing.assert_close(rerun_gb_r.weight.grad, clean_gb_r.weight.grad, rtol=0, atol=0)
        assert rerun_gb_r.expert_bias.data_ptr() == gb_bias_ptr
        assert rerun_gb_r.qb_bin_bounds.data_ptr() == gb_bounds_ptr
        assert runner3._saved_router_state == []
    finally:
        Utils.destroy_model_parallel()
