# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
import inspect
import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from megatron.core import parallel_state
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.distributed.finalize_model_grads import (
    _allreduce_non_tensor_model_parallel_grads,
    _allreduce_word_embedding_grads,
    _grad_buffer_of_param,
    _update_router_expert_bias,
    _update_router_qb_beta,
    finalize_model_grads,
    reset_model_temporary_tensors,
)
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_local_submodules,
    get_gpt_layer_with_transformer_engine_spec,
)
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.spec_utils import get_submodules
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training.initialize import _set_random_seed
from tests.unit_tests.test_utilities import Utils


class _RouterExpertBiasModel(torch.nn.Module):
    def __init__(self, config, local_tokens_per_expert):
        super().__init__()
        self.config = config
        self.ddp_config = DistributedDataParallelConfig()
        self.router = torch.nn.Module()
        self.router.register_buffer("local_tokens_per_expert", local_tokens_per_expert)
        self.router.register_buffer("expert_bias", torch.zeros_like(local_tokens_per_expert))
        self.finish_grad_sync_calls = 0

    def finish_grad_sync(self, force_all_reduce=False):
        del force_all_reduce
        self.finish_grad_sync_calls += 1


class _HashRouterWithoutExpertBias(torch.nn.Module):
    """Match hash-router layers, which intentionally do not own expert-bias state."""

    def __init__(self):
        super().__init__()
        self.expert_bias = None
        self.local_tokens_per_expert = None


def test_hash_router_without_expert_bias_is_ignored():
    router = _HashRouterWithoutExpertBias()
    config = SimpleNamespace(
        moe_router_enable_expert_bias=True,
        moe_router_load_balancing_type="none",
        moe_router_bias_update_rate=0.25,
    )

    reset_model_temporary_tensors(config, [router])
    _update_router_expert_bias([router], config)

    assert router.expert_bias is None
    assert router.local_tokens_per_expert is None


def _router_expert_bias_config():
    return TransformerConfig(
        num_layers=1,
        hidden_size=8,
        num_attention_heads=1,
        use_cpu_initialization=True,
        moe_router_enable_expert_bias=True,
        moe_router_score_function="sigmoid",
        moe_router_bias_update_rate=0.25,
        moe_router_load_balancing_type="none",
    )


_NO_TP_DP_CP = object()


def _router_bias_pg_collection(tp_dp_cp=_NO_TP_DP_CP):
    kwargs = {
        'tp': dist.group.WORLD,
        'pp': dist.group.WORLD,
        'embd': None,
        'pos_embd': None,
        'dp_cp': dist.group.WORLD,
    }
    if tp_dp_cp is not _NO_TP_DP_CP:
        kwargs['tp_dp_cp'] = tp_dp_cp
    return ProcessGroupCollection(**kwargs)


class TestFinalizeModelGradsMoEExpertBias:
    def setup_method(self, method):
        os.environ.pop('NVTE_FUSED_ATTN', None)
        os.environ.pop('NVTE_FLASH_ATTN', None)
        os.environ.pop('NVTE_UNFUSED_ATTN', None)
        Utils.destroy_model_parallel()
        Utils.initialize_distributed()
        parallel_state.destroy_model_parallel()

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_finalize_model_grads_updates_router_expert_bias_with_custom_group(self):
        assert not parallel_state.model_parallel_is_initialized()

        config = _router_expert_bias_config()
        device = torch.device("cuda", torch.cuda.current_device())
        local_tokens = torch.tensor(
            [0.0, 2.0] if dist.get_rank() == 0 else [0.0, 0.0], device=device
        )
        model = _RouterExpertBiasModel(config, local_tokens)

        finalize_model_grads(
            [model], pg_collection=_router_bias_pg_collection(tp_dp_cp=dist.group.WORLD)
        )

        expected_bias = torch.tensor([0.25, -0.25], device=device)
        torch.testing.assert_close(model.router.expert_bias, expected_bias)
        torch.testing.assert_close(
            model.router.local_tokens_per_expert, torch.zeros_like(local_tokens)
        )
        assert model.finish_grad_sync_calls == 1

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_finalize_model_grads_requires_custom_group_before_grad_sync(self):
        assert not parallel_state.model_parallel_is_initialized()
        config = _router_expert_bias_config()
        device = torch.device("cuda", torch.cuda.current_device())
        pg_collections = [
            _router_bias_pg_collection(),
            _router_bias_pg_collection(tp_dp_cp=dist.group.WORLD),
        ]
        pg_collections[1].tp_dp_cp = None

        for pg_collection in pg_collections:
            model = _RouterExpertBiasModel(config, torch.tensor([1.0, 0.0], device=device))
            with pytest.raises(AssertionError, match="tp_dp_cp"):
                finalize_model_grads([model], pg_collection=pg_collection)
            assert model.finish_grad_sync_calls == 0


class TestUpdateRouterQBBeta:
    """Exercises the QB bias update in finalize_model_grads against a real MoE router."""

    def setup_method(self, method):
        os.environ.pop('NVTE_FUSED_ATTN', None)
        os.environ.pop('NVTE_FLASH_ATTN', None)
        os.environ.pop('NVTE_UNFUSED_ATTN', None)
        Utils.destroy_model_parallel()
        Utils.initialize_model_parallel(1, 1)
        _set_random_seed(seed_=123, data_parallel_random_init=False)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def _build_moe_layer(self, ema):
        num_experts = 8
        config = TransformerConfig(
            num_layers=2,
            hidden_size=12,
            num_attention_heads=4,
            num_moe_experts=num_experts,
            moe_token_dispatcher_type="alltoall",
            use_cpu_initialization=True,
            moe_router_load_balancing_type="quantile_balancing",
            moe_router_score_function="softmax",
            moe_router_topk=2,
            moe_aux_loss_coeff=0,
            moe_router_quantile_balancing_ema=ema,
            bf16=True,
            params_dtype=torch.bfloat16,
            add_bias_linear=False,
        )
        submodules = get_submodules(
            get_gpt_layer_local_submodules(num_experts=num_experts, moe_grouped_gemm=False).mlp
        )
        return config, MoELayer(config, submodules).cuda()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize("ema", [0.0, 0.9])
    def test_update_router_qb_beta(self, ema):
        config, moe_layer = self._build_moe_layer(ema)
        router = moe_layer.router
        router.train()
        # Non-zero prior bias so the EMA term is actually exercised.
        router.qb_beta.copy_(torch.randn_like(router.qb_beta))

        # The real router forward populates qb_beta_accum / qb_beta_count.
        hidden = torch.randn((32, 2, config.hidden_size)).cuda().bfloat16()
        router(hidden)
        router(hidden)
        assert router.qb_beta_count.item() == 2
        assert router.qb_beta_accum.abs().sum().item() > 0

        # Expected from the real accumulators: DP-avg(accum/count), EMA-blend, re-center.
        local_avg = router.qb_beta_accum / router.qb_beta_count.clamp(min=1).to(torch.float32)
        torch.distributed.all_reduce(
            local_avg, op=torch.distributed.ReduceOp.AVG, group=dist.group.WORLD
        )
        blended = ema * router.qb_beta + (1.0 - ema) * local_avg
        expected = blended - blended.mean(dim=-1, keepdim=True)

        _update_router_qb_beta([moe_layer], config, dp_cp_group=dist.group.WORLD)

        torch.testing.assert_close(router.qb_beta, expected)
        torch.testing.assert_close(
            router.qb_beta.mean(), torch.zeros((), device=router.qb_beta.device)
        )

        # reset_model_temporary_tensors clears the accumulators for the next global batch.
        reset_model_temporary_tensors(config, [moe_layer])
        torch.testing.assert_close(router.qb_beta_accum, torch.zeros_like(router.qb_beta_accum))
        assert router.qb_beta_count.item() == 0

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_update_router_qb_beta_skips_eval(self):
        config, moe_layer = self._build_moe_layer(ema=0.0)
        router = moe_layer.router
        # Non-zero prior + non-uniform accumulator, so a broken eval guard would visibly
        # change qb_beta (a uniform accumulator re-centers to zero and hides the bug).
        router.qb_beta.copy_(torch.ones_like(router.qb_beta))
        router.qb_beta_accum.copy_(
            torch.arange(router.qb_beta.numel(), dtype=torch.float32, device=router.qb_beta.device)
        )
        router.qb_beta_count.fill_(1)
        before = router.qb_beta.clone()
        router.eval()

        _update_router_qb_beta([moe_layer], config, dp_cp_group=dist.group.WORLD)

        # Eval-mode modules are skipped, so qb_beta is unchanged.
        torch.testing.assert_close(router.qb_beta, before)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_update_router_qb_beta_skips_frozen_expert_bias(self):
        config, moe_layer = self._build_moe_layer(ema=0.0)
        router = moe_layer.router
        router.train()
        init_beta = torch.linspace(
            -0.35, 0.35, router.qb_beta.numel(), device=router.qb_beta.device
        )
        router.qb_beta.copy_(init_beta)
        router.frozen_expert_bias = True

        # Even if accumulators are non-zero, _update_router_qb_beta must skip frozen routers.
        router.qb_beta_accum.copy_(
            torch.arange(router.qb_beta.numel(), dtype=torch.float32, device=router.qb_beta.device)
        )
        router.qb_beta_count.fill_(2)
        _update_router_qb_beta([moe_layer], config, dp_cp_group=dist.group.WORLD)
        torch.testing.assert_close(router.qb_beta, init_beta)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize("ema", [0.0, 0.9])
    def test_update_router_qb_beta_preserves_bias_when_no_observations(self, ema):
        config, active_layer = self._build_moe_layer(ema=ema)
        _, skipped_layer = self._build_moe_layer(ema=ema)
        active_router = active_layer.router.train()
        skipped_router = skipped_layer.router.train()

        init_beta = torch.linspace(
            -0.4, 0.4, skipped_router.qb_beta.numel(), device=skipped_router.qb_beta.device
        )
        active_router.qb_beta.copy_(init_beta)
        skipped_router.qb_beta.copy_(init_beta)

        hidden = torch.randn((32, 2, config.hidden_size), device="cuda", dtype=torch.bfloat16)
        # Active layer runs with grad enabled; skipped layer runs under no_grad in train mode.
        active_router(hidden)
        with torch.no_grad():
            skipped_router(hidden)

        assert active_router.qb_beta_count.item() == 1
        assert skipped_router.qb_beta_count.item() == 0

        expected_active_avg = active_router.qb_beta_accum.clone()
        expected_active = ema * init_beta + (1.0 - ema) * expected_active_avg
        expected_active = expected_active - expected_active.mean(dim=-1, keepdim=True)

        _update_router_qb_beta([active_layer, skipped_layer], config, dp_cp_group=dist.group.WORLD)

        # Active layer updates normally; zero-observation layer preserves its previous qb_beta.
        torch.testing.assert_close(active_router.qb_beta, expected_active)
        torch.testing.assert_close(skipped_router.qb_beta, init_beta)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_update_router_qb_beta_count_weighted_dp_average(self, monkeypatch):
        config, moe_layer = self._build_moe_layer(ema=0.0)
        router = moe_layer.router.train()
        device = router.qb_beta.device
        num_experts = router.qb_beta.numel()

        # Simulate uneven DP counts: rank 0 saw 3 micro-batches, peer rank saw 1 micro-batch
        # (plus a second check where peer rank saw 0 micro-batches).
        peer_obs_1 = torch.arange(num_experts, dtype=torch.float32, device=device) * 0.5
        local_obs = torch.arange(num_experts, dtype=torch.float32, device=device) * 1.5

        for peer_count, peer_accum in [(0, torch.zeros_like(local_obs)), (1, peer_obs_1)]:
            router.qb_beta.zero_()
            router.qb_beta_accum.copy_(local_obs * 3.0)
            router.qb_beta_count.fill_(3)

            recorded_ops = []

            def fake_all_reduce(tensor, op=dist.ReduceOp.SUM, group=None):
                recorded_ops.append(op)
                tensor[..., :-1].add_(peer_accum)
                tensor[..., -1:].add_(float(peer_count))

            monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
            _update_router_qb_beta([moe_layer], config, dp_cp_group=dist.group.WORLD)

            assert recorded_ops == [dist.ReduceOp.SUM]
            expected = (local_obs * 3.0 + peer_accum) / float(3 + peer_count)
            expected = expected - expected.mean(dim=-1, keepdim=True)
            torch.testing.assert_close(router.qb_beta, expected)


class TestAllReduceLNGrads:

    def init_model(self, share_embeddings_and_output_weights: bool = False):
        qk_layernorm = True
        self.transformer_config = TransformerConfig(
            num_layers=2,
            hidden_size=12,
            num_attention_heads=4,
            use_cpu_initialization=True,
            tensor_model_parallel_size=self.tp_size,
            pipeline_model_parallel_size=self.pp_size,
            qk_layernorm=qk_layernorm,
            pipeline_dtype=torch.float32,
        )

        self.model = GPTModel(
            config=self.transformer_config,
            transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(
                qk_layernorm=qk_layernorm
            ),
            vocab_size=100,
            max_sequence_length=4,
            share_embeddings_and_output_weights=share_embeddings_and_output_weights,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )

    def setup_method(self, method):
        os.environ.pop('NVTE_FUSED_ATTN', None)
        os.environ.pop('NVTE_FLASH_ATTN', None)
        os.environ.pop('NVTE_UNFUSED_ATTN', None)
        Utils.destroy_model_parallel()

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize("freeze_model,tp_size", [(True, 2), (False, 2)])
    def test_allreduce_layernorm_grads(self, freeze_model, tp_size):
        self.tp_size = tp_size
        self.pp_size = 1
        Utils.initialize_model_parallel(tensor_model_parallel_size=self.tp_size)
        model_parallel_cuda_manual_seed(123)

        self.init_model()
        self.model.cuda()
        self.model.ddp_config = DistributedDataParallelConfig()

        for param in self.model.parameters():
            if freeze_model:
                param.requires_grad = False
            else:
                param.grad = torch.ones_like(param)

        _allreduce_non_tensor_model_parallel_grads(
            [self.model], self.transformer_config, parallel_state.get_tensor_model_parallel_group()
        )

    @pytest.mark.parametrize(
        ("freeze_model", "pp_size", "share_embeddings"),
        [(True, 2, True), (False, 2, True), (True, 2, False), (False, 2, False)],
    )
    def test_allreduce_word_embedding_grads(self, freeze_model, pp_size, share_embeddings):
        self.tp_size = 1
        self.pp_size = pp_size
        Utils.initialize_model_parallel(pipeline_model_parallel_size=self.pp_size)
        model_parallel_cuda_manual_seed(123)

        self.init_model(share_embeddings)
        self.model.cuda()
        self.model.ddp_config = DistributedDataParallelConfig()

        for param in self.model.parameters():
            if freeze_model:
                param.requires_grad = False
            else:
                param.grad = torch.ones_like(param)
        pp_group = parallel_state.get_pipeline_model_parallel_group()
        embd_group = parallel_state.get_embedding_group()

        _allreduce_word_embedding_grads([self.model], self.transformer_config, embd_group, pp_group)


def test_shard_embedding_grad_allreduce_keeps_positional_args():
    """The new field is keyword-only, so positional calls keep their meaning."""
    params = inspect.signature(DistributedDataParallelConfig).parameters
    assert params["shard_embedding_grad_allreduce"].kind is inspect.Parameter.KEYWORD_ONLY
    positional = [n for n, p in params.items() if p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD]
    # Pass every field up to check_for_nan_in_grad by position, as older callers do.
    defaults = DistributedDataParallelConfig()
    n = positional.index("check_for_nan_in_grad")
    config = DistributedDataParallelConfig(*[getattr(defaults, f) for f in positional[:n]], True)
    assert config.check_for_nan_in_grad is True
    assert config.shard_embedding_grad_allreduce is False
    assert DistributedDataParallelConfig(
        shard_embedding_grad_allreduce=True
    ).shard_embedding_grad_allreduce


class TestShardedEmbeddingGradAllReduce:
    """``shard_embedding_grad_allreduce`` gives the distributed optimizer the same embedding
    gradient as reducing the whole tied-embedding gradient across pipeline stages."""

    pp_size = 2
    vocab_size = 1000

    def setup_method(self, method):
        Utils.destroy_model_parallel()

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def _build(self, *, shard, use_distributed_optimizer, bucket_size):
        config = TransformerConfig(
            num_layers=2,
            hidden_size=16,
            num_attention_heads=4,
            use_cpu_initialization=True,
            pipeline_model_parallel_size=self.pp_size,
            pipeline_dtype=torch.float32,
        )
        module = GPTModel(
            config=config,
            transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(),
            vocab_size=self.vocab_size,
            max_sequence_length=4,
            pre_process=parallel_state.is_pipeline_first_stage(),
            post_process=parallel_state.is_pipeline_last_stage(),
            share_embeddings_and_output_weights=True,
        ).cuda()
        ddp_config = DistributedDataParallelConfig(
            use_distributed_optimizer=use_distributed_optimizer,
            bucket_size=bucket_size,
            shard_embedding_grad_allreduce=shard,
        )
        model = DistributedDataParallel(config, ddp_config=ddp_config, module=module)
        # Rank- and parameter-dependent gradients, identical for every model built here.
        generator = torch.Generator(device="cuda").manual_seed(1234 + dist.get_rank())
        for param in model.module.parameters():
            param.main_grad.copy_(
                torch.randn(param.shape, generator=generator, device="cuda", dtype=torch.float32)
            )
        return config, model

    def _reduce(self, config, model, force_all_reduce=False):
        model.finish_grad_sync(force_all_reduce=force_all_reduce)
        _allreduce_word_embedding_grads(
            [model],
            config,
            parallel_state.get_embedding_group(),
            parallel_state.get_pipeline_model_parallel_group(),
            force_all_reduce=force_all_reduce,
        )
        return model.module.shared_embedding_or_output_weight()

    def _skip_unless_dp(self):
        if Utils.world_size < 2 * self.pp_size or Utils.world_size % self.pp_size != 0:
            pytest.skip(f"needs data parallelism with PP={self.pp_size}")

    @pytest.mark.parametrize("bucket_size", [None, 4000])
    def test_shards_match_full_allreduce(self, bucket_size):
        self._skip_unless_dp()
        Utils.initialize_model_parallel(pipeline_model_parallel_size=self.pp_size)
        model_parallel_cuda_manual_seed(123)

        config, ref_model = self._build(
            shard=False, use_distributed_optimizer=True, bucket_size=bucket_size
        )
        ref_weight = self._reduce(config, ref_model)
        _, model = self._build(shard=True, use_distributed_optimizer=True, bucket_size=bucket_size)
        weight = self._reduce(config, model)

        buffer = _grad_buffer_of_param(model, weight)
        lo, hi = buffer.get_grad_shard_range(weight)
        torch.testing.assert_close(
            weight.main_grad.view(-1)[lo:hi], ref_weight.main_grad.view(-1)[lo:hi], rtol=0, atol=0
        )
        # Every other parameter's shard is untouched by the option.
        for p, ref_p in zip(model.module.parameters(), ref_model.module.parameters()):
            p_lo, p_hi = _grad_buffer_of_param(model, p).get_grad_shard_range(p)
            torch.testing.assert_close(
                p.main_grad.view(-1)[p_lo:p_hi], ref_p.main_grad.view(-1)[p_lo:p_hi], rtol=0, atol=0
            )

        # The reduced range covers both stages' shards and is a fraction of the gradient.
        reduced = buffer.get_grad_shard_range_union(
            weight, weight.main_grad, parallel_state.get_embedding_group()
        )
        assert reduced is not None
        if hi > lo:
            assert reduced[0] <= lo and hi <= reduced[1]
        assert reduced[1] - reduced[0] < weight.numel()

        # A second step reuses the cached range and still matches.
        for m in (model, ref_model):
            m.zero_grad_buffer()
            generator = torch.Generator(device="cuda").manual_seed(99 + dist.get_rank())
            for param in m.module.parameters():
                param.main_grad.copy_(
                    torch.randn(
                        param.shape, generator=generator, device="cuda", dtype=torch.float32
                    )
                )
        ref_weight = self._reduce(config, ref_model)
        weight = self._reduce(config, model)
        torch.testing.assert_close(
            weight.main_grad.view(-1)[lo:hi], ref_weight.main_grad.view(-1)[lo:hi], rtol=0, atol=0
        )

    @pytest.mark.parametrize(
        ("use_distributed_optimizer", "force_all_reduce"), [(False, False), (True, True)]
    )
    def test_full_allreduce_fallback(self, use_distributed_optimizer, force_all_reduce):
        """Without a reduce-scatter grad sync the whole gradient is still reduced."""
        self._skip_unless_dp()
        Utils.initialize_model_parallel(pipeline_model_parallel_size=self.pp_size)
        model_parallel_cuda_manual_seed(123)

        config, ref_model = self._build(
            shard=False, use_distributed_optimizer=use_distributed_optimizer, bucket_size=None
        )
        ref_weight = self._reduce(config, ref_model, force_all_reduce=force_all_reduce)
        _, model = self._build(
            shard=True, use_distributed_optimizer=use_distributed_optimizer, bucket_size=None
        )
        weight = self._reduce(config, model, force_all_reduce=force_all_reduce)
        torch.testing.assert_close(weight.main_grad, ref_weight.main_grad, rtol=0, atol=0)

    def test_full_allreduce_without_ddp_grad_buffer(self):
        """A model chunk without DDP grad buffers (as with Megatron-FSDP or torch FSDP2) has no
        distributed-optimizer shard layout, so the whole gradient is reduced."""
        self._skip_unless_dp()
        Utils.initialize_model_parallel(pipeline_model_parallel_size=self.pp_size)
        model_parallel_cuda_manual_seed(123)

        config, ddp_model = self._build(
            shard=True, use_distributed_optimizer=True, bucket_size=None
        )
        module = ddp_model.module
        module.ddp_config = ddp_model.ddp_config
        weight = module.shared_embedding_or_output_weight()
        assert _grad_buffer_of_param(module, weight) is None
        weight.main_grad = torch.full_like(
            weight, float(parallel_state.get_pipeline_model_parallel_rank() + 1)
        )
        _allreduce_word_embedding_grads(
            [module],
            config,
            parallel_state.get_embedding_group(),
            parallel_state.get_pipeline_model_parallel_group(),
        )
        expected = float(sum(range(1, self.pp_size + 1)))
        torch.testing.assert_close(weight.main_grad, torch.full_like(weight, expected))


class _TPGradSumModel(torch.nn.Module):
    """One parameter tagged for a TP gradient sum, plus an untagged control."""

    def __init__(self, mark_sequence_parallel: bool):
        super().__init__()
        device = torch.cuda.current_device()
        self.summed = torch.nn.Parameter(torch.zeros(4, device=device))
        self.untouched = torch.nn.Parameter(torch.zeros(4, device=device))
        setattr(self.summed, "sum_gradients_across_tp_domain", True)
        if mark_sequence_parallel:
            # TENorm tags its parameters like this when SP is on. A parameter carrying
            # both tags must still be summed exactly once.
            setattr(self.summed, "sequence_parallel", True)


class TestSumGradientsAcrossTPDomain:

    def setup_method(self, method):
        Utils.destroy_model_parallel()

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize("sequence_parallel", [False, True])
    def test_tagged_grads_are_summed_exactly_once(self, sequence_parallel):
        tp_size = 2
        Utils.initialize_model_parallel(tensor_model_parallel_size=tp_size)
        config = TransformerConfig(
            num_layers=1,
            hidden_size=8,
            num_attention_heads=2,
            tensor_model_parallel_size=tp_size,
            sequence_parallel=sequence_parallel,
        )
        model = _TPGradSumModel(mark_sequence_parallel=sequence_parallel)
        model.ddp_config = DistributedDataParallelConfig()

        # Rank-dependent gradients, so every wrong behavior gives a different value:
        # left alone -> 1 or 2, averaged -> 1.5, summed once -> 3, summed twice -> 6.
        tp_rank = parallel_state.get_tensor_model_parallel_rank()
        local_value = float(tp_rank + 1)
        model.summed.grad = torch.full_like(model.summed, local_value)
        model.untouched.grad = torch.full_like(model.untouched, local_value)

        _allreduce_non_tensor_model_parallel_grads(
            [model], config, parallel_state.get_tensor_model_parallel_group()
        )

        expected_sum = float(sum(range(1, tp_size + 1)))
        torch.testing.assert_close(model.summed.grad, torch.full_like(model.summed, expected_sum))
        # Untagged parameters must keep their local gradient.
        torch.testing.assert_close(
            model.untouched.grad, torch.full_like(model.untouched, local_value)
        )
