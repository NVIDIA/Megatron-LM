# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Distributed CUDA regression tests for PagedStashRunner router state reset on overflow rerun."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.moe.moe_logging import get_moe_metrics_tracker
from megatron.core.transformer.moe.moe_utils import get_updated_expert_bias
from megatron.core.transformer.moe.paged_stash import PagedStashManager, PagedStashRunner
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils


class _StubDispatcher:
    """Minimal dispatcher exposing the capacity-factor hooks used by PagedStashRunner."""

    def __init__(self, config):
        self.config = config
        self._comm_manager = SimpleNamespace(
            moe_expert_rank_capacity_factor=config.moe_expert_rank_capacity_factor
        )

    def check_over_budget(self):
        """Return None (overflow is driven deterministically in tests)."""
        return None

    def check_required_capacity(self):
        """Return None (HybridEP-style backend)."""
        return None

    def reset_over_budget(self):
        """No-op reset for stub dispatcher."""

    def invalidate_ep_bootstrap(self):
        """No-op bootstrap invalidation for stub dispatcher."""


class _RouterMoEWrapper(torch.nn.Module):
    """Minimal MoE layer wrapper hosting a real TopKRouter on CUDA."""

    def __init__(self, config, pg_collection):
        super().__init__()
        self.config = config
        self.router = TopKRouter(config=config, pg_collection=pg_collection).cuda()
        self.router.set_layer_number(1)
        self.token_dispatcher = _StubDispatcher(config)


class _DecoderModelWrapper(torch.nn.Module):
    """Minimal model chunk exposing ``decoder`` and ``zero_grad_buffer``."""

    def __init__(self, config, pg_collection):
        super().__init__()
        self.config = config
        self.decoder = torch.nn.Module()
        layer = torch.nn.Module()
        layer.mlp = _RouterMoEWrapper(config, pg_collection)
        self.decoder.layers = torch.nn.ModuleList([layer])

    def zero_grad_buffer(self):
        """Zero all parameter gradients in place."""
        for param in self.parameters():
            if param.grad is not None:
                param.grad.zero_()


def _base_moe_config(**overrides) -> TransformerConfig:
    """Create a valid TransformerConfig with moe_paged_stash enabled."""
    kwargs = dict(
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
    kwargs.update(overrides)
    return TransformerConfig(**kwargs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
class TestPagedStashRerunRouterState:
    """Verify PagedStashRunner overflow reruns match clean single-attempt router state on CUDA."""

    def setup_method(self):
        """Initialize Megatron model-parallel state."""
        Utils.initialize_model_parallel()
        model_parallel_cuda_manual_seed(42)

    def teardown_method(self):
        """Tear down Megatron model-parallel state."""
        get_moe_metrics_tracker().clear()
        Utils.destroy_model_parallel()

    def test_global_aux_loss_and_expert_bias_parity_after_rerun(self, monkeypatch):
        """Rerun must match a clean step for router gradients, bias counts, and logged losses."""
        pg = ProcessGroupCollection.use_mpu_process_groups()
        cfg = _base_moe_config(
            moe_router_load_balancing_type="global_aux_loss",
            moe_aux_loss_coeff=0.1,
            moe_router_enable_expert_bias=True,
            moe_router_score_function="sigmoid",
        )
        clean_model = _DecoderModelWrapper(cfg, pg)
        rerun_model = _DecoderModelWrapper(cfg, pg)
        rerun_model.load_state_dict(clean_model.state_dict())

        rank = torch.distributed.get_rank()
        torch.manual_seed(123 + rank)
        mb0 = torch.randn(16, 2, 32, device="cuda")
        mb1 = torch.randn(16, 2, 32, device="cuda") * 3.0 + 1.5

        def run_step(model, batches):
            router = model.decoder.layers[0].mlp.router
            for batch in batches:
                probs, _ = router(batch)
                (probs.sum() * 0.01).backward()

        # Clean single-attempt reference.
        tracker = get_moe_metrics_tracker()
        tracker.clear()
        run_step(clean_model, [mb0, mb1])
        clean_router = clean_model.decoder.layers[0].mlp.router
        clean_grad = clean_router.weight.grad.detach().clone()
        clean_local = clean_router.local_tokens_per_expert.clone()
        clean_global = clean_router.global_tokens_per_expert.clone()
        clean_ga_steps = clean_router.ga_steps.clone()
        clean_metric = tracker.metrics["global_load_balancing_loss"].values.clone()
        clean_updated_bias = get_updated_expert_bias(
            clean_local.clone(), clean_router.expert_bias, 1e-3, pg.dp
        )

        # Overflow on attempt 1 -> rerun on attempt 2.
        tracker.clear()
        monkeypatch.setattr(
            PagedStashManager,
            "STASH_MGR",
            SimpleNamespace(overflow=None, host_spill=None, release_stash_buffers=lambda: None),
        )
        monkeypatch.setattr(
            "megatron.core.transformer.moe.paged_stash.nccl_ep_release_context", lambda: None
        )
        rerun_router = rerun_model.decoder.layers[0].mlp.router
        ptrs_before = (
            rerun_router.local_tokens_per_expert.data_ptr(),
            rerun_router.global_tokens_per_expert.data_ptr(),
            rerun_router.ga_steps.data_ptr(),
        )

        runner = PagedStashRunner(
            config=cfg,
            copy_main_params=False,
            model=[rerun_model],
            optimizer=None,
            forward_backward_func=lambda **kw: run_step(rerun_model, list(kw["data_iterator"][0])),
        )
        overflows = iter([(1, 0, 0), (0, 0, 0)])
        runner.check_moe_overflow = lambda: next(overflows)
        runner(
            model=[rerun_model],
            data_iterator=iter([mb0, mb1]),
            num_microbatches=2,
            seq_length=16,
            forward_only=False,
        )

        assert (
            rerun_router.local_tokens_per_expert.data_ptr(),
            rerun_router.global_tokens_per_expert.data_ptr(),
            rerun_router.ga_steps.data_ptr(),
        ) == ptrs_before
        torch.testing.assert_close(rerun_router.weight.grad, clean_grad, rtol=0.0, atol=0.0)
        torch.testing.assert_close(rerun_router.local_tokens_per_expert, clean_local)
        torch.testing.assert_close(rerun_router.global_tokens_per_expert, clean_global)
        torch.testing.assert_close(rerun_router.ga_steps, clean_ga_steps)
        torch.testing.assert_close(
            tracker.metrics["global_load_balancing_loss"].values, clean_metric
        )
        rerun_updated_bias = get_updated_expert_bias(
            rerun_router.local_tokens_per_expert, rerun_router.expert_bias, 1e-3, pg.dp
        )
        torch.testing.assert_close(rerun_updated_bias, clean_updated_bias)

    def test_micro_batch_quantile_balancing_parity_after_rerun(self, monkeypatch):
        """Rerun must reset micro-batch Quantile Balancing accumulators in place."""
        pg = ProcessGroupCollection.use_mpu_process_groups()
        cfg = _base_moe_config(
            moe_router_load_balancing_type="quantile_balancing",
            moe_aux_loss_coeff=0.0,
            moe_router_score_function="sigmoid",
            moe_router_quantile_balancing_estimation_scope="micro_batch",
        )
        clean_model = _DecoderModelWrapper(cfg, pg)
        rerun_model = _DecoderModelWrapper(cfg, pg)
        rerun_model.load_state_dict(clean_model.state_dict())

        rank = torch.distributed.get_rank()
        torch.manual_seed(456 + rank)
        mb0 = torch.randn(16, 2, 32, device="cuda")
        mb1 = torch.randn(16, 2, 32, device="cuda") * 2.0 - 0.5

        def run_step(model, batches):
            router = model.decoder.layers[0].mlp.router
            for batch in batches:
                probs, _ = router(batch)
                (probs.sum() * 0.01).backward()

        run_step(clean_model, [mb0, mb1])
        clean_router = clean_model.decoder.layers[0].mlp.router

        monkeypatch.setattr(
            PagedStashManager,
            "STASH_MGR",
            SimpleNamespace(overflow=None, host_spill=None, release_stash_buffers=lambda: None),
        )
        monkeypatch.setattr(
            "megatron.core.transformer.moe.paged_stash.nccl_ep_release_context", lambda: None
        )
        rerun_router = rerun_model.decoder.layers[0].mlp.router
        ptrs_before = (rerun_router.qb_beta_accum.data_ptr(), rerun_router.qb_beta_count.data_ptr())

        runner = PagedStashRunner(
            config=cfg,
            copy_main_params=False,
            model=[rerun_model],
            optimizer=None,
            forward_backward_func=lambda **kw: run_step(rerun_model, list(kw["data_iterator"][0])),
        )
        overflows = iter([(1, 0, 0), (0, 0, 0)])
        runner.check_moe_overflow = lambda: next(overflows)
        runner(
            model=[rerun_model],
            data_iterator=iter([mb0, mb1]),
            num_microbatches=2,
            seq_length=16,
            forward_only=False,
        )

        assert (
            rerun_router.qb_beta_accum.data_ptr(),
            rerun_router.qb_beta_count.data_ptr(),
        ) == ptrs_before
        torch.testing.assert_close(rerun_router.qb_beta_count, clean_router.qb_beta_count)
        torch.testing.assert_close(rerun_router.qb_beta_accum, clean_router.qb_beta_accum)
