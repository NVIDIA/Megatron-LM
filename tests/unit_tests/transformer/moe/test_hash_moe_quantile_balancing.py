# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Regression tests for Hash MoE layers combined with Quantile Balancing routers."""

from typing import List, Optional
from unittest.mock import patch

import pytest
import torch

from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.distributed.finalize_model_grads import (
    _update_router_expert_bias_with_quantile,
    _update_router_qb_beta,
    finalize_model_grads,
    reset_model_temporary_tensors,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.moe.router import InferenceTopKRouter, TopKRouter
from megatron.core.transformer.moe.router_diagnostics import RouterDiagnosticChannel
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils


class _MixedRouterModel(torch.nn.Module):
    """Minimal model wrapper exposing routers to finalize_model_grads."""

    def __init__(self, routers: List[torch.nn.Module], config: TransformerConfig):
        super().__init__()
        self.routers = torch.nn.ModuleList(routers)
        self.config = config
        self.ddp_config = DistributedDataParallelConfig()

    def finish_grad_sync(self, force_all_reduce: bool = False):
        """No-op hook matching DistributedDataParallel's finalize interface."""
        del force_all_reduce


def _qb_hash_config(**overrides) -> TransformerConfig:
    options = dict(
        num_layers=2,
        hidden_size=16,
        num_attention_heads=4,
        num_moe_experts=8,
        moe_router_topk=2,
        moe_router_score_function="sigmoid",
        moe_router_load_balancing_type="quantile_balancing",
        moe_router_quantile_balancing_estimation_scope="global_batch",
        moe_router_qb_bias_space="score",
        moe_aux_loss_coeff=0.0,
        moe_num_hash_layers=1,
        hash_moe_vocab_size=32,
    )
    options.update(overrides)
    return TransformerConfig(**options)


class TestHashMoEQuantileBalancing:
    """Hash MoE layers must skip QB updates while retaining checkpointed global bounds."""

    def setup_method(self):
        """Initialize 1x1 model-parallel process groups."""
        Utils.initialize_model_parallel(1, 1)

    def teardown_method(self):
        """Destroy model-parallel process groups."""
        Utils.destroy_model_parallel()

    def _build_router(
        self,
        config: TransformerConfig,
        layer_number: int,
        *,
        inference: bool = False,
        pg_collection: Optional[ProcessGroupCollection] = None,
    ) -> TopKRouter:
        cls = InferenceTopKRouter if inference else TopKRouter
        router = cls(
            config, pg_collection=pg_collection or ProcessGroupCollection.use_mpu_process_groups()
        ).cuda()
        router.set_layer_number(layer_number)
        return router

    @pytest.mark.parametrize("scope", ["global_batch", "micro_batch"])
    @pytest.mark.parametrize("bias_space", ["score", "logit"])
    @pytest.mark.parametrize("inference", [False, True])
    def test_hash_layer_skips_qb_updates_and_keeps_global_bounds(
        self, scope, bias_space, inference
    ):
        """Hash layers retain global bounds but never accumulate QB updates."""
        if scope == "micro_batch" and bias_space == "logit":
            pytest.skip("Logit bias space is only valid with global_batch QB.")

        config = _qb_hash_config(
            moe_router_quantile_balancing_estimation_scope=scope,
            moe_router_qb_bias_space=bias_space,
        )
        hash_router = self._build_router(config, layer_number=1, inference=inference)
        learned_router = self._build_router(config, layer_number=2, inference=inference)

        assert hash_router.is_hash_layer
        assert not learned_router.is_hash_layer
        for attr in (
            "expert_bias",
            "local_tokens_per_expert",
            "qb_histogram",
            "qb_logit_span",
            "qb_beta",
            "qb_beta_accum",
            "qb_beta_count",
        ):
            assert getattr(hash_router, attr) is None, f"hash router still holds {attr}"

        saved = hash_router.state_dict()
        for forbidden_key in (
            "expert_bias",
            "logit_expert_bias",
            "qb_histogram",
            "qb_logit_span",
            "qb_beta",
            "qb_beta_accum",
            "qb_beta_count",
        ):
            assert forbidden_key not in saved
        bounds_key = "logit_qb_bin_bounds" if bias_space == "logit" else "qb_bin_bounds"
        assert (bounds_key in saved) == (scope == "global_batch")
        assert "tid2eid" in saved
        hash_router.load_state_dict(saved, strict=True)

        if scope == "global_batch":
            assert learned_router.expert_bias is not None
            assert learned_router.qb_histogram is not None
            assert learned_router.qb_bin_bounds is not None
            if bias_space == "logit":
                assert learned_router.qb_logit_span is not None
        else:
            assert learned_router.qb_beta is not None
            assert learned_router.qb_beta_accum is not None
            assert learned_router.qb_beta_count is not None

    @pytest.mark.parametrize(
        "scope,bias_space,key",
        [
            ("micro_batch", "score", "qb_beta"),
            ("global_batch", "score", "qb_bin_bounds"),
            ("global_batch", "logit", "logit_qb_bin_bounds"),
        ],
    )
    def test_strict_load_legacy_hash_qb_state(self, scope, bias_space, key):
        config = _qb_hash_config(
            moe_router_quantile_balancing_estimation_scope=scope,
            moe_router_qb_bias_space=bias_space,
        )
        routers = torch.nn.ModuleList([self._build_router(config, i) for i in (1, 2)])
        state = routers.state_dict()
        learned_key = f"1.{key}"
        state[f"0.{key}"] = torch.ones_like(state[learned_key])
        if scope == "micro_batch":
            for legacy_key in ("qb_bin_bounds", "logit_qb_bin_bounds"):
                state[f"0.{legacy_key}"] = torch.tensor([-1.0, 1.0])
        state[learned_key] = torch.full_like(state[learned_key], 2)
        routers.load_state_dict(state, strict=True)
        saved = routers.state_dict()
        if scope == "global_batch":
            torch.testing.assert_close(saved[f"0.{key}"], state[f"0.{key}"])
        else:
            assert f"0.{key}" not in saved
        torch.testing.assert_close(saved[learned_key], state[learned_key])
        state["0.unexpected"] = torch.zeros(1)
        with pytest.raises(RuntimeError, match="0.unexpected"):
            routers.load_state_dict(state, strict=True)

    @pytest.mark.parametrize("bias_space", ["score", "logit"])
    def test_global_batch_qb_finalize_mixed_and_all_hash_stages(self, bias_space):
        """Mixed hash+learned stages and all-hash PP stages must finalize cleanly."""
        pg_collection = ProcessGroupCollection.use_mpu_process_groups()
        config = _qb_hash_config(
            moe_router_quantile_balancing_estimation_scope="global_batch",
            moe_router_qb_bias_space=bias_space,
        )
        hash_router = self._build_router(config, layer_number=1, pg_collection=pg_collection)
        learned_router = self._build_router(config, layer_number=2, pg_collection=pg_collection)

        # Control learned router with identical weights to verify exact numerical parity.
        control_config = _qb_hash_config(
            moe_router_quantile_balancing_estimation_scope="global_batch",
            moe_router_qb_bias_space=bias_space,
            moe_num_hash_layers=0,
            hash_moe_vocab_size=None,
        )
        control_router = self._build_router(
            control_config, layer_number=2, pg_collection=pg_collection
        )
        control_router.load_state_dict(learned_router.state_dict(), strict=True)

        torch.manual_seed(123)
        hidden = torch.randn(8, 2, 16, device="cuda", requires_grad=True)
        input_ids = torch.randint(0, config.hash_moe_vocab_size, (2, 8), device="cuda")

        probs_h, _ = hash_router(hidden, input_ids=input_ids)
        probs_l, _ = learned_router(hidden)
        probs_c, _ = control_router(hidden.detach().clone().requires_grad_(True))
        (probs_h.sum() + probs_l.sum()).backward()
        probs_c.sum().backward()

        mixed_model = _MixedRouterModel([hash_router, learned_router], config)
        control_model = _MixedRouterModel([control_router], control_config)

        finalize_model_grads([mixed_model], pg_collection=pg_collection)
        finalize_model_grads([control_model], pg_collection=pg_collection)

        assert hash_router.expert_bias is None
        assert hash_router.qb_histogram is None
        assert hash_router.qb_bin_bounds is not None
        assert hash_router.qb_logit_span is None
        torch.testing.assert_close(learned_router.expert_bias, control_router.expert_bias)
        torch.testing.assert_close(learned_router.qb_bin_bounds, control_router.qb_bin_bounds)
        assert learned_router.qb_histogram.sum().item() == 0

        # All-hash pipeline stage (e.g., PP stage 0 containing only hash layers) must be a no-op.
        all_hash_model = _MixedRouterModel([hash_router], config)
        _update_router_expert_bias_with_quantile(
            [all_hash_model], config, reduction_groups=(pg_collection.tp_dp_cp,)
        )
        reset_model_temporary_tensors(config, [all_hash_model])

    def test_micro_batch_qb_skips_hash_layer_and_diagnostics_safe(self):
        """Micro-batch QB must skip hash layers in _update_router_qb_beta and diagnostics."""
        pg_collection = ProcessGroupCollection.use_mpu_process_groups()
        config = _qb_hash_config(
            moe_router_quantile_balancing_estimation_scope="micro_batch",
            moe_router_qb_bias_space="score",
        )
        hash_router = self._build_router(config, layer_number=1, pg_collection=pg_collection)
        learned_router = self._build_router(config, layer_number=2, pg_collection=pg_collection)

        torch.manual_seed(456)
        hidden = torch.randn(8, 2, 16, device="cuda", requires_grad=True)
        input_ids = torch.randint(0, config.hash_moe_vocab_size, (2, 8), device="cuda")

        # Diagnostics observation on a hash layer under micro-batch QB must not raise TypeError.
        target = "megatron.core.transformer.moe.router"
        with (
            patch(target + ".is_observing_tensor", return_value=True),
            patch(target + ".observe_tensor") as observe,
        ):
            probs_h, _ = hash_router(hidden, input_ids=input_ids)
        diagnostics = observe.call_args.args[3]
        assert torch.all(diagnostics[:, RouterDiagnosticChannel.EXPERT_BIAS] == 0)

        probs_l, _ = learned_router(hidden)
        (probs_h.sum() + probs_l.sum()).backward()

        # Verify _update_router_qb_beta reduces ONLY the 1 learned router (shape [1, E]),
        # and does zero collectives on an all-hash stage.
        all_reduce_shapes = []
        orig_all_reduce = torch.distributed.all_reduce

        def _spy_all_reduce(tensor, *args, **kwargs):
            all_reduce_shapes.append(tuple(tensor.shape))
            return orig_all_reduce(tensor, *args, **kwargs)

        mixed_model = _MixedRouterModel([hash_router, learned_router], config)
        all_hash_model = _MixedRouterModel([hash_router], config)
        with patch("torch.distributed.all_reduce", side_effect=_spy_all_reduce):
            _update_router_qb_beta([all_hash_model], config, dp_cp_group=pg_collection.dp_cp)
            assert all_reduce_shapes == []

            _update_router_qb_beta([mixed_model], config, dp_cp_group=pg_collection.dp_cp)
            assert all_reduce_shapes == [(1, config.num_moe_experts)]

        reset_model_temporary_tensors(config, [mixed_model])
        assert learned_router.qb_beta_count.item() == 0
        assert hash_router.qb_beta is None
        assert hash_router.qb_beta_accum is None
        assert hash_router.qb_beta_count is None
