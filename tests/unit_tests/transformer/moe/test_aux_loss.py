# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.

import dataclasses

import pytest
import torch

from megatron.core import parallel_state
from megatron.core.tensor_parallel.mappings import reduce_from_tensor_model_parallel_region
from megatron.core.tensor_parallel.random import (
    get_cuda_rng_tracker,
    model_parallel_cuda_manual_seed,
)
from megatron.core.transformer.moe.fused_a2a import HAVE_DEEP_EP
from megatron.core.transformer.moe.moe_logging import destroy_moe_metrics_tracker
from megatron.core.transformer.moe.moe_utils import (
    clear_aux_losses_tracker,
    get_default_pg_collection,
    get_moe_layer_wise_logging_tracker,
)
from megatron.core.transformer.moe.router import TopKRouter, _GlobalAuxLossInBackward
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.typed_torch import apply_module
from megatron.training.initialize import _set_random_seed
from tests.unit_tests.test_utilities import Utils
from tests.unit_tests.transformer.moe.test_token_dispatcher import MoEModelTestContainer

try:
    # Check availability of TE fused router aux ops
    from megatron.core.extensions.transformer_engine import (
        fused_compute_score_for_moe_aux_loss as _fused_compute_score_for_moe_aux_loss,
    )
    from megatron.core.extensions.transformer_engine import (
        fused_moe_aux_loss as _fused_moe_aux_loss,
    )
    from megatron.core.extensions.transformer_engine import te_supports_deterministic_moe_aux_loss

    HAVE_ROUTER_FUSION = (
        _fused_compute_score_for_moe_aux_loss is not None and _fused_moe_aux_loss is not None
    )
except Exception:  # pragma: no cover - defensive
    HAVE_ROUTER_FUSION = False


class AuxlossTestContainer(MoEModelTestContainer):
    def partition_input(self, input):
        partitioned_input = input.chunk(
            parallel_state.get_tensor_and_context_parallel_world_size(), dim=0
        )[parallel_state.get_tensor_and_context_parallel_rank()]
        output = partitioned_input.clone().detach()
        output.requires_grad = True
        return output

    @pytest.mark.internal
    def aux_loss_test(self, input, baseline_grad, loss_name):
        partitioned_input = self.partition_input(input)
        moe_layer = self.moe_layer
        probs, indices = apply_module(moe_layer.router)(partitioned_input)
        probs.sum().mul_(0).backward()
        aux_loss_grad = partitioned_input.grad
        torch.distributed.barrier()
        ans = self.partition_input(baseline_grad)
        assert torch.allclose(aux_loss_grad, ans), f"Diff: {(aux_loss_grad/ans).mean()}"
        loss = get_moe_layer_wise_logging_tracker()[loss_name]['values']
        assert loss > 0, "Loss should be greater than 0"
        clear_aux_losses_tracker()

        with torch.no_grad():
            probs, indices = apply_module(moe_layer.router)(partitioned_input)
            loss = get_moe_layer_wise_logging_tracker()[loss_name]['values']
            assert loss == 0, "Loss should be 0"
            clear_aux_losses_tracker()


class TestAuxLoss:
    def setup_method(self, method):
        baseline_container = AuxlossTestContainer(
            tp_size=1,
            ep_size=1,
            pp_size=1,
            cp_size=1,
            num_moe_experts=8,
            moe_router_topk=2,
            moe_router_load_balancing_type="aux_loss",
            moe_token_dispatcher_type="alltoall",
            moe_aux_loss_coeff=0.1,
        )
        moe_layer = baseline_container.moe_layer
        self.input = torch.randn((32, 8, moe_layer.config.hidden_size)).cuda()
        self.input.requires_grad = True
        probs, indices = apply_module(moe_layer.router)(self.input)
        probs.sum().mul_(0).backward()  # zero out the main gradients
        self.baseline_grad = self.input.grad
        self.input.grad = None
        clear_aux_losses_tracker()

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize(
        "tp_size,ep_size,cp_size", [(8, 1, 1), (4, 2, 1), (1, 1, 8), (2, 1, 4), (2, 2, 2)]
    )
    def test_allgather_dispatcher(self, tp_size, ep_size, cp_size):
        container = AuxlossTestContainer(
            tp_size=tp_size,
            ep_size=ep_size,
            pp_size=1,
            cp_size=cp_size,
            num_moe_experts=8,
            moe_router_topk=2,
            moe_router_load_balancing_type="aux_loss",
            moe_token_dispatcher_type="allgather",
            moe_aux_loss_coeff=0.1,
        )
        container.aux_loss_test(self.input, self.baseline_grad, "load_balancing_loss")

    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize(
        "tp_size,ep_size,cp_size", [(8, 1, 1), (4, 2, 1), (1, 1, 8), (2, 1, 4), (2, 2, 2)]
    )
    def test_a2a_dispatcher(self, tp_size, ep_size, cp_size):
        container = AuxlossTestContainer(
            tp_size=tp_size,
            ep_size=ep_size,
            pp_size=1,
            cp_size=cp_size,
            num_moe_experts=8,
            moe_router_topk=2,
            moe_router_load_balancing_type="aux_loss",
            moe_token_dispatcher_type="alltoall",
            moe_aux_loss_coeff=0.1,
        )
        container.aux_loss_test(self.input, self.baseline_grad, "load_balancing_loss")


@pytest.mark.internal
def test_z_loss_uses_explicit_hybrid_mtp_depth_for_tracker_slot():
    """Hybrid MTP routers must record z-loss in one of the configured MTP slots."""

    class DummyGroup:
        @staticmethod
        def size():
            return 1

    class DummyConfig:
        moe_z_loss_coeff = 1.0
        mtp_num_layers = 2
        mtp_use_repeated_layer = False
        num_layers = 8

    class DummyRouter:
        config = DummyConfig()
        tp_cp_group = DummyGroup()
        tp_dp_cp_group = DummyGroup()
        training = True
        calculate_per_token_loss = False
        is_mtp_layer = True
        layer_number = 5
        mtp_layer_number = 1
        _get_metric_layer_number = TopKRouter._get_metric_layer_number

    destroy_moe_metrics_tracker()
    try:
        logits = torch.randn(4, 3, requires_grad=True)
        TopKRouter.apply_z_loss(DummyRouter(), logits)

        values = get_moe_layer_wise_logging_tracker()["z_loss"]["values"]
        assert values.shape == (10,)
        assert values[8] > 0
        assert torch.count_nonzero(values) == 1
    finally:
        destroy_moe_metrics_tracker()


class TestSeqAuxLoss:
    def setup_method(self, method):
        baseline_container = AuxlossTestContainer(
            tp_size=1,
            ep_size=1,
            pp_size=1,
            cp_size=1,
            num_moe_experts=8,
            moe_router_topk=2,
            moe_router_load_balancing_type="seq_aux_loss",
            moe_token_dispatcher_type="alltoall",
            moe_aux_loss_coeff=0.1,
        )
        moe_layer = baseline_container.moe_layer
        self.input = torch.randn((32, 8, moe_layer.config.hidden_size)).cuda()
        self.input.requires_grad = True
        probs, indices = apply_module(moe_layer.router)(self.input)
        probs.sum().mul_(0).backward()  # zero out the main gradients
        self.baseline_grad = self.input.grad
        self.input.grad = None
        clear_aux_losses_tracker()

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize(
        "tp_size,ep_size,cp_size", [(8, 1, 1), (4, 2, 1), (1, 1, 8), (2, 1, 4), (2, 2, 2)]
    )
    def test_a2a_dispatcher(self, tp_size, ep_size, cp_size):
        container = AuxlossTestContainer(
            tp_size=tp_size,
            ep_size=ep_size,
            pp_size=1,
            cp_size=cp_size,
            num_moe_experts=8,
            moe_router_topk=2,
            moe_router_load_balancing_type="seq_aux_loss",
            moe_token_dispatcher_type="alltoall",
            moe_aux_loss_coeff=0.1,
        )
        container.aux_loss_test(self.input, self.baseline_grad, "seq_load_balancing_loss")


class TestPerTokenAuxLoss:
    """Regression test for the aux_loss TP/CP scaling fix under
    --calculate-per-token-loss. Computes a baseline aux-loss input
    gradient at (tp=1, cp=1) and asserts that each parametrized
    (tp, ep, cp) config produces a matching gradient on each rank's
    local input slice. Without the fix, the per-rank scale on aux_loss
    would shrink with tp_cp_size and the assertion would fail at any
    config with tp_size > 1 or cp_size > 1.
    """

    def setup_method(self, method):
        baseline_container = AuxlossTestContainer(
            tp_size=1,
            ep_size=1,
            pp_size=1,
            cp_size=1,
            num_moe_experts=8,
            moe_router_topk=2,
            moe_router_load_balancing_type="aux_loss",
            moe_token_dispatcher_type="alltoall",
            moe_aux_loss_coeff=0.1,
            calculate_per_token_loss=True,
        )
        moe_layer = baseline_container.moe_layer
        self.input = torch.randn((32, 8, moe_layer.config.hidden_size)).cuda()
        self.input.requires_grad = True
        probs, indices = apply_module(moe_layer.router)(self.input)
        probs.sum().mul_(0).backward()
        self.baseline_grad = self.input.grad
        self.input.grad = None
        clear_aux_losses_tracker()

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize(
        "tp_size,ep_size,cp_size", [(8, 1, 1), (4, 2, 1), (1, 1, 8), (2, 1, 4), (2, 2, 2)]
    )
    def test_per_token_aux_loss_invariant_to_tp_cp(self, tp_size, ep_size, cp_size):
        container = AuxlossTestContainer(
            tp_size=tp_size,
            ep_size=ep_size,
            pp_size=1,
            cp_size=cp_size,
            num_moe_experts=8,
            moe_router_topk=2,
            moe_router_load_balancing_type="aux_loss",
            moe_token_dispatcher_type="alltoall",
            moe_aux_loss_coeff=0.1,
            calculate_per_token_loss=True,
        )
        container.aux_loss_test(self.input, self.baseline_grad, "load_balancing_loss")


class TestRouterAuxLoss:
    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        _set_random_seed(seed_=123, data_parallel_random_init=False)

        # Default configuration
        self.default_transformer_config = TransformerConfig(
            num_layers=1,
            hidden_size=12,
            num_attention_heads=8,
            num_moe_experts=32,
            use_cpu_initialization=True,
            moe_router_load_balancing_type="aux_loss",
            moe_router_topk=8,
            moe_aux_loss_coeff=0,
            moe_token_dispatcher_type="alltoall",
            bf16=True,
            params_dtype=torch.bfloat16,
            add_bias_linear=False,
        )

    def new_router(self, **kwargs):
        """Create a new router with updated configuration.

        Args:
            **kwargs: Configuration parameters to update in the default config.

        Returns:
            Router: A new router instance with the specified configuration.
        """
        pg_collection = get_default_pg_collection()
        # Create a new config with updated parameters
        new_transformer_config = dataclasses.replace(self.default_transformer_config, **kwargs)

        # Create the router with the updated config
        router = TopKRouter(config=new_transformer_config, pg_collection=pg_collection)
        router.set_layer_number(0)
        return router

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    # Shared reinitialization race: https://github.com/NVIDIA/Megatron-LM/issues/7745
    @pytest.mark.flaky_in_dev
    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize(
        "tp_size,ep_size,cp_size", [(8, 1, 1), (4, 2, 1), (1, 1, 8), (2, 1, 4), (2, 2, 2)]
    )
    def test_seq_aux_loss(self, tp_size, ep_size, cp_size):
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=tp_size,
            expert_tensor_parallel_size=ep_size,
            context_parallel_size=cp_size,
        )
        model_parallel_cuda_manual_seed(42)

        # Test that with batch_size=1, aux_loss and seq_aux_loss should be the same
        aux_loss_router = self.new_router(
            moe_router_load_balancing_type="aux_loss",
            moe_aux_loss_coeff=1.0,
            moe_router_dtype="fp64",
            tensor_model_parallel_size=tp_size,
            expert_tensor_parallel_size=ep_size,
            context_parallel_size=cp_size,
        ).cuda()
        seq_aux_loss_router = self.new_router(
            moe_router_load_balancing_type="seq_aux_loss",
            moe_aux_loss_coeff=1.0,
            moe_router_dtype="fp64",
            tensor_model_parallel_size=tp_size,
            expert_tensor_parallel_size=ep_size,
            context_parallel_size=cp_size,
        ).cuda()

        # Set identical weights for fair comparison
        with torch.no_grad():
            seq_aux_loss_router.weight.copy_(aux_loss_router.weight)

        ### MBS=1 case: results should be identical ###
        clear_aux_losses_tracker()
        seq_len = 32
        batch_size = 1
        with get_cuda_rng_tracker().fork():
            hidden_states = torch.randn(
                (seq_len, batch_size, aux_loss_router.config.hidden_size),
                device=torch.device("cuda"),
                dtype=torch.bfloat16,
            )

        # Forward pass for aux_loss router
        aux_loss_router.weight.grad = None
        scores1, routing_map1 = aux_loss_router(hidden_states)
        loss1 = scores1.sum()
        loss1.backward()
        grad1 = aux_loss_router.weight.grad.clone()

        # Forward pass for seq_aux_loss router
        seq_aux_loss_router.weight.grad = None
        scores2, routing_map2 = seq_aux_loss_router(hidden_states)
        loss2 = scores2.sum()
        loss2.backward()
        grad2 = seq_aux_loss_router.weight.grad.clone()

        # For batch_size=1, they should produce the same results
        tracker = get_moe_layer_wise_logging_tracker()
        aux_loss = tracker["load_balancing_loss"]["values"][0]
        seq_aux_loss = tracker["seq_load_balancing_loss"]["values"][0]

        reduce_from_tensor_model_parallel_region(aux_loss, aux_loss_router.tp_cp_group)
        reduce_from_tensor_model_parallel_region(seq_aux_loss, aux_loss_router.tp_cp_group)

        assert torch.equal(routing_map1, routing_map2)
        assert torch.equal(grad1, grad2)
        assert torch.equal(scores1, scores2)
        assert aux_loss == seq_aux_loss, f"aux_loss: {aux_loss}, seq_aux_loss: {seq_aux_loss}"

        ### MBS=2 case ###
        clear_aux_losses_tracker()
        batch_size = 2
        with get_cuda_rng_tracker().fork():
            hidden_states = torch.randn(
                (seq_len, batch_size, aux_loss_router.config.hidden_size),
                device=torch.device("cuda"),
                dtype=torch.bfloat16,
            )

        # Forward pass for aux_loss router
        aux_loss_router.weight.grad = None
        scores_first_batch, _ = aux_loss_router(hidden_states[:, 0:1, :])
        scores_second_batch, _ = aux_loss_router(hidden_states[:, 1:, :])

        # setting grad to 0 to only backward aux loss
        (scores_first_batch + scores_second_batch).backward(torch.zeros_like(scores_first_batch))

        grad1 = aux_loss_router.weight.grad.clone()

        # Forward pass for seq_aux_loss router
        seq_aux_loss_router.weight.grad = None
        scores2, routing_map2 = seq_aux_loss_router(hidden_states)
        # setting grad to 0 to only backward aux loss
        scores2.backward(torch.zeros_like(scores2))
        grad2 = seq_aux_loss_router.weight.grad.clone() * 2

        aux_loss = tracker["load_balancing_loss"]["values"][0] / 2
        seq_aux_loss = tracker["seq_load_balancing_loss"]["values"][0]
        reduce_from_tensor_model_parallel_region(aux_loss, aux_loss_router.tp_cp_group)
        reduce_from_tensor_model_parallel_region(seq_aux_loss, aux_loss_router.tp_cp_group)

        torch.testing.assert_close(aux_loss, seq_aux_loss)
        torch.testing.assert_close(grad1, grad2)

    # Shared reinitialization race: https://github.com/NVIDIA/Megatron-LM/issues/7745
    @pytest.mark.flaky_in_dev
    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize("with_padding", [False, True])
    @pytest.mark.parametrize(
        "tp_size,ep_size,cp_size", [(8, 1, 1), (4, 2, 1), (1, 1, 8), (2, 1, 4), (2, 2, 2)]
    )
    def test_seq_aux_loss_mbs_invariant_per_token_loss(
        self, tp_size, ep_size, cp_size, with_padding
    ):
        """seq_aux_loss gradient must be invariant to MBS under --calculate-per-token-loss.

        The same global batch is processed as N micro-batches of size 1 (MBS=1) and as one
        micro-batch of size N (MBS=N). Both cover the same tokens, so the finalize-time
        1/total_tokens normalization is an identical constant and the accumulated
        router-weight aux gradients must match. Before the fix (valid_token_count dropped the
        bsz factor), the MBS=N gradient is scaled by 1/N and the assertion fails. The padding
        case additionally checks the correction uses valid (non-padded) token counts.
        """
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=tp_size,
            expert_tensor_parallel_size=ep_size,
            context_parallel_size=cp_size,
        )
        model_parallel_cuda_manual_seed(42)
        clear_aux_losses_tracker()

        router = self.new_router(
            moe_router_load_balancing_type="seq_aux_loss",
            moe_aux_loss_coeff=1.0,
            moe_router_dtype="fp64",
            calculate_per_token_loss=True,
            # fp32 weights so the MBS=1 gradient (accumulated over N backward passes)
            # is not degraded by bf16 rounding relative to the single MBS=N backward.
            params_dtype=torch.float32,
            bf16=False,
            tensor_model_parallel_size=tp_size,
            expert_tensor_parallel_size=ep_size,
            context_parallel_size=cp_size,
        ).cuda()

        seq_len = 32
        num_seqs = 4
        with get_cuda_rng_tracker().fork():
            hidden_states = torch.randn(
                (seq_len, num_seqs, router.config.hidden_size),
                device=torch.device("cuda"),
                dtype=torch.float32,
            )
        padding_mask = None
        if with_padding:
            # True marks padding tokens (second half of each sequence).
            padding_mask = torch.zeros((seq_len, num_seqs), dtype=torch.bool, device="cuda")
            padding_mask[seq_len // 2 :, :] = True

        def run(indices):
            pmask = None if padding_mask is None else padding_mask[:, indices]
            scores, _ = router(hidden_states[:, indices, :].contiguous(), padding_mask=pmask)
            scores.backward(torch.zeros_like(scores))  # isolate the aux-loss gradient
            clear_aux_losses_tracker()

        # MBS=1: N micro-batches of size 1, accumulating the aux-loss gradient.
        router.weight.grad = None
        for b in range(num_seqs):
            run(slice(b, b + 1))
        grad_mbs1 = router.weight.grad.clone()

        # MBS=N: a single micro-batch of size N.
        router.weight.grad = None
        run(slice(0, num_seqs))
        grad_mbsN = router.weight.grad.clone()

        torch.testing.assert_close(grad_mbs1, grad_mbsN)

    @pytest.mark.internal
    @pytest.mark.skipif(
        not torch.cuda.is_available() or not HAVE_ROUTER_FUSION,
        reason="CUDA or TE fused router ops not available",
    )
    @pytest.mark.parametrize("aux_type", ["aux_loss", "seq_aux_loss", "global_aux_loss"])
    @pytest.mark.parametrize("deterministic", [False, True])
    def test_aux_loss_fusion_equivalence(self, aux_type, deterministic):
        if deterministic and not te_supports_deterministic_moe_aux_loss():
            pytest.skip("TE does not support deterministic fused MoE aux loss")

        # FP32 parameters and inputs expose small gradient errors that BF16 can hide.
        router_kwargs = dict(
            moe_router_load_balancing_type=aux_type,
            moe_aux_loss_coeff=1.0,
            moe_router_dtype="fp32",
            deterministic_mode=deterministic,
            bf16=False,
            params_dtype=torch.float32,
        )
        router_ref = self.new_router(
            **router_kwargs, moe_router_fusion=False, moe_router_aux_loss_fusion=False
        ).cuda()
        router_fused = self.new_router(
            **router_kwargs, moe_router_fusion=True, moe_router_aux_loss_fusion=True
        ).cuda()
        # dataclasses.replace would otherwise retain the default config's resolved False
        # for aux fusion, silently testing only fused TopK routing.
        assert router_fused.config.moe_router_fusion
        assert router_fused.config.moe_router_aux_loss_fusion

        with torch.no_grad():
            router_fused.weight.copy_(router_ref.weight)

        hidden_states = torch.randn((4096, 2, router_ref.config.hidden_size), device="cuda")

        # Map aux type to its tracker key
        loss_name_map = {
            "aux_loss": "load_balancing_loss",
            "seq_aux_loss": "seq_load_balancing_loss",
            "global_aux_loss": "global_load_balancing_loss",
        }
        loss_name = loss_name_map[aux_type]

        def run(router):
            clear_aux_losses_tracker()
            if aux_type == "global_aux_loss":
                router.reset_global_aux_loss_tracker()
            router.weight.grad = None
            inputs = hidden_states.detach().clone().requires_grad_(True)
            scores, routing = router(inputs)
            # Backward zeros isolate the aux-loss contribution through fused score backward.
            scores.backward(torch.zeros_like(scores))
            return {
                "scores": scores.detach().clone(),
                "routing": routing.detach().clone(),
                "loss": get_moe_layer_wise_logging_tracker()[loss_name]["values"][0].clone(),
                "input_grad": inputs.grad.clone(),
                "weight_grad": router.weight.grad.clone(),
            }

        try:
            reference = run(router_ref)
            fused = run(router_fused)

            assert torch.equal(reference["routing"], fused["routing"])
            for name in ("scores", "loss", "input_grad", "weight_grad"):
                torch.testing.assert_close(reference[name], fused[name], rtol=1e-4, atol=1e-8)
            assert torch.count_nonzero(fused["input_grad"]) > 0
            assert torch.count_nonzero(fused["weight_grad"]) > 0

            if deterministic:
                # Check the logged scalar too: backward does not consume its numeric value,
                # so replaying only the router output/gradients would miss the atomic race.
                for _ in range(3):
                    replay = run(router_fused)
                    for name, expected in fused.items():
                        assert torch.equal(
                            expected.contiguous().reshape(-1).view(torch.uint8),
                            replay[name].contiguous().reshape(-1).view(torch.uint8),
                        ), f"{aux_type}: {name} changed across deterministic replays"
        finally:
            clear_aux_losses_tracker()

    # Shared reinitialization race: https://github.com/NVIDIA/Megatron-LM/issues/7745
    @pytest.mark.flaky_in_dev
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize(
        "tp_size,ep_size,cp_size", [(8, 1, 1), (4, 2, 1), (1, 1, 8), (2, 1, 4), (2, 2, 2)]
    )
    def test_global_aux_loss(self, tp_size, ep_size, cp_size):
        clear_aux_losses_tracker()
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=tp_size,
            expert_tensor_parallel_size=ep_size,
            context_parallel_size=cp_size,
        )

        router = self.new_router(
            moe_router_load_balancing_type="global_aux_loss",
            moe_aux_loss_coeff=1.0,
            tensor_model_parallel_size=tp_size,
            expert_tensor_parallel_size=ep_size,
            context_parallel_size=cp_size,
        ).cuda()

        seq_len = 32
        # Verify global tokens tracker initialized
        assert router.global_tokens_per_expert is not None
        assert router.ga_steps == 0

        # First microbatch
        with get_cuda_rng_tracker().fork():
            hidden_states = torch.randn((seq_len, 2, router.config.hidden_size)).cuda().bfloat16()
        num_local_tokens = seq_len * 2
        scores, routing_map = router(hidden_states)
        # Check that global tokens were counted
        assert torch.all(router.global_tokens_per_expert >= 0)
        assert (
            router.global_tokens_per_expert.sum()
            == num_local_tokens * router.tp_dp_cp_group.size() * router.ga_steps * router.topk
        )
        global_aux_loss_1 = get_moe_layer_wise_logging_tracker()["global_load_balancing_loss"][
            "values"
        ][0]
        reduce_from_tensor_model_parallel_region(global_aux_loss_1, router.tp_dp_cp_group)
        assert global_aux_loss_1 >= 1

        # When DP size is 1, the global aux loss should match the aux loss
        # for the first microbatch
        if get_default_pg_collection().tp_dp_cp.size() == tp_size:
            ref_router = self.new_router(
                moe_router_load_balancing_type="aux_loss", moe_aux_loss_coeff=1.0
            ).cuda()
            with torch.no_grad():
                ref_router.weight.copy_(router.weight)
            ref_scores, ref_routing_map = ref_router(hidden_states)
            aux_loss = get_moe_layer_wise_logging_tracker()["load_balancing_loss"]["values"][0]
            reduce_from_tensor_model_parallel_region(aux_loss, router.tp_cp_group)

            assert torch.equal(
                aux_loss, global_aux_loss_1
            ), f"aux_loss: {aux_loss}, global_aux_loss_1: {global_aux_loss_1}"

        clear_aux_losses_tracker()

        # Get current tokens count to verify accumulation
        current_per_expert = router.global_tokens_per_expert.clone()

        # Second microbatch - should accumulate
        hidden_states = torch.randn((seq_len, 2, router.config.hidden_size)).cuda().bfloat16()
        scores, routing_map = router(hidden_states)
        global_aux_loss_2 = get_moe_layer_wise_logging_tracker()["global_load_balancing_loss"][
            "values"
        ][0]
        reduce_from_tensor_model_parallel_region(global_aux_loss_2, router.tp_dp_cp_group)
        assert torch.all(global_aux_loss_2 >= 1), f"global_aux_loss_2: {global_aux_loss_2}"

        # Verify tokens were accumulated
        assert router.ga_steps == 2
        assert torch.any(router.global_tokens_per_expert > current_per_expert)
        clear_aux_losses_tracker()

        # Reset global tracker
        router.reset_global_aux_loss_tracker()
        assert router.ga_steps == 0
        assert torch.all(router.global_tokens_per_expert == 0)

    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize("calculate_per_token_loss", [False, True])
    @pytest.mark.parametrize(
        "tp_size,ep_size,cp_size", [(1, 1, 1), (2, 1, 1), (4, 2, 1), (2, 2, 2)]
    )
    def test_global_aux_loss_gradient_scale(
        self, tp_size, ep_size, cp_size, calculate_per_token_loss
    ):
        """global_aux_loss must give the same router gradient as aux_loss when every DP rank
        receives identical input.

        Both losses then describe the same batch statistics, so they must also log the same
        value. Each rank holds only a 1/dp_size share of global_aux_loss, which DDP would
        average over DP once more; without compensation the gradient is dp_size times too
        small. See https://github.com/NVIDIA/Megatron-LM/issues/3672.
        """
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=tp_size,
            expert_tensor_parallel_size=ep_size,
            context_parallel_size=cp_size,
        )
        model_parallel_cuda_manual_seed(42)

        routers = {}
        for aux_loss_type in ["aux_loss", "global_aux_loss"]:
            routers[aux_loss_type] = self.new_router(
                moe_router_load_balancing_type=aux_loss_type,
                moe_aux_loss_coeff=1.0,
                moe_router_dtype="fp64",
                calculate_per_token_loss=calculate_per_token_loss,
                tensor_model_parallel_size=tp_size,
                expert_tensor_parallel_size=ep_size,
                context_parallel_size=cp_size,
            ).cuda()

        # Identical weights and input on every rank.
        generator = torch.Generator().manual_seed(0)
        weight = torch.randn(routers["aux_loss"].weight.shape, generator=generator)
        hidden_states = torch.randn(
            (32, 1, routers["aux_loss"].config.hidden_size), generator=generator
        )
        hidden_states = hidden_states.cuda().bfloat16()

        grads, logged = {}, {}
        for aux_loss_type, loss_name, group in [
            ("aux_loss", "load_balancing_loss", "tp_cp_group"),
            ("global_aux_loss", "global_load_balancing_loss", "tp_dp_cp_group"),
        ]:
            router = routers[aux_loss_type]
            with torch.no_grad():
                router.weight.copy_(weight)
            clear_aux_losses_tracker()
            router.weight.grad = None
            scores, _ = router(hidden_states)
            # Zero output gradient: only the aux loss contributes to the router gradient.
            scores.backward(torch.zeros_like(scores))
            grads[aux_loss_type] = router.weight.grad.clone()
            value = get_moe_layer_wise_logging_tracker()[loss_name]["values"][0].clone()
            logged[aux_loss_type] = reduce_from_tensor_model_parallel_region(
                value, getattr(router, group)
            )
        clear_aux_losses_tracker()

        assert torch.equal(grads["aux_loss"], grads["global_aux_loss"]), (
            "global_aux_loss gradient should match aux_loss gradient with identical input, "
            f"max diff: {(grads['aux_loss'] - grads['global_aux_loss']).abs().max().item()}"
        )
        torch.testing.assert_close(logged["global_aux_loss"], logged["aux_loss"])

    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize("tp_size,ep_size,cp_size", [(1, 1, 1), (2, 1, 1), (2, 2, 2)])
    def test_global_aux_loss_per_token_uneven_padding(self, tp_size, ep_size, cp_size):
        """The per-token global_aux_loss gradient must not depend on how valid tokens are
        split across DP ranks.

        With calculate_per_token_loss, the router gradient summed over all ranks (as DDP and
        the sequence-parallel all-reduce do) must equal the global valid-token count times
        the gradient of the global-batch loss, which depends only on the set of valid tokens.
        Weighting each rank by its DP-local valid-token count makes the sum depend on the
        split instead.
        """
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=tp_size,
            expert_tensor_parallel_size=ep_size,
            context_parallel_size=cp_size,
        )
        model_parallel_cuda_manual_seed(42)
        dp_size = torch.distributed.get_world_size() // (tp_size * cp_size)
        if dp_size < 2 or dp_size % 2 != 0:
            pytest.skip("Needs an even data-parallel size")

        router = self.new_router(
            moe_router_load_balancing_type="global_aux_loss",
            moe_aux_loss_coeff=1.0,
            moe_router_dtype="fp64",
            calculate_per_token_loss=True,
            params_dtype=torch.float32,
            bf16=False,
            tensor_model_parallel_size=tp_size,
            expert_tensor_parallel_size=ep_size,
            context_parallel_size=cp_size,
        ).cuda()

        world_size = torch.distributed.get_world_size()
        rank = torch.distributed.get_rank()
        seq_len = 16
        hidden_size = router.config.hidden_size
        # The global batch: seq_len // 2 valid tokens per rank on average.
        generator = torch.Generator().manual_seed(0)
        valid_tokens = torch.randn((world_size * seq_len // 2, hidden_size), generator=generator)
        with torch.no_grad():
            router.weight.copy_(torch.randn(router.weight.shape, generator=generator))

        def summed_grad(num_valid):
            counts = [torch.zeros(1, dtype=torch.long, device="cuda") for _ in range(world_size)]
            torch.distributed.all_gather(
                counts, torch.tensor([num_valid], dtype=torch.long, device="cuda")
            )
            start = sum(int(count) for count in counts[:rank])
            hidden_states = torch.zeros((seq_len, 1, hidden_size))
            hidden_states[:num_valid, 0] = valid_tokens[start : start + num_valid]
            padding_mask = torch.ones((seq_len, 1), dtype=torch.bool)
            padding_mask[:num_valid] = False

            router.reset_global_aux_loss_tracker()
            router.weight.grad = None
            scores, _ = router(hidden_states.cuda(), padding_mask=padding_mask.cuda())
            scores.backward(torch.zeros_like(scores))
            clear_aux_losses_tracker()
            grad = router.weight.grad.clone()
            torch.distributed.all_reduce(grad, group=router.tp_dp_cp_group)
            return grad

        grad_even = summed_grad(seq_len // 2)
        # The first half of the DP ranks get 3x the valid tokens of the second half.
        dp_rank = parallel_state.get_data_parallel_rank()
        grad_uneven = summed_grad(seq_len * 3 // 4 if dp_rank < dp_size // 2 else seq_len // 4)
        torch.testing.assert_close(grad_uneven, grad_even)

    # Shared reinitialization race: https://github.com/NVIDIA/Megatron-LM/issues/7745
    @pytest.mark.flaky_in_dev
    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize(
        "tp_size,ep_size,cp_size", [(8, 1, 1), (4, 2, 1), (1, 1, 8), (2, 1, 4), (2, 2, 2)]
    )
    def test_combined_aux_loss(self, tp_size, ep_size, cp_size):
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=tp_size,
            expert_tensor_parallel_size=ep_size,
            context_parallel_size=cp_size,
        )
        clear_aux_losses_tracker()

        # Test combined aux loss types
        router = self.new_router(
            moe_router_load_balancing_type=["aux_loss", "seq_aux_loss", "global_aux_loss"],
            moe_aux_loss_coeff=[0.5, 1.0, 2.0],
            tensor_model_parallel_size=tp_size,
            expert_tensor_parallel_size=ep_size,
            context_parallel_size=cp_size,
        ).cuda()

        # Verify all aux loss trackers initialized
        assert router.global_tokens_per_expert is not None
        assert router.ga_steps == 0

        # Execute forward pass
        hidden_states = torch.randn((32, 2, router.config.hidden_size)).cuda().bfloat16()
        router.weight.grad = None
        scores, routing_map = router(hidden_states)
        loss = scores.sum()
        loss.backward()

        aux_loss = get_moe_layer_wise_logging_tracker()["load_balancing_loss"]["values"][0]
        seq_aux_loss = get_moe_layer_wise_logging_tracker()["seq_load_balancing_loss"]["values"][0]
        global_aux_loss = get_moe_layer_wise_logging_tracker()["global_load_balancing_loss"][
            "values"
        ][0]

        reduce_from_tensor_model_parallel_region(aux_loss, router.tp_cp_group)
        reduce_from_tensor_model_parallel_region(seq_aux_loss, router.tp_cp_group)
        reduce_from_tensor_model_parallel_region(global_aux_loss, router.tp_dp_cp_group)

        assert aux_loss >= 1
        assert seq_aux_loss >= 1
        assert global_aux_loss >= 1

        # Verify gradient is non-zero (aux losses are being applied)
        assert router.weight.grad.abs().sum() > 0

        # Verify method to get aux loss coeffs works properly
        assert router.get_aux_loss_coeff("aux_loss") == 0.5
        assert router.get_aux_loss_coeff("seq_aux_loss") == 1.0
        assert router.get_aux_loss_coeff("global_aux_loss") == 2.0
        assert router.get_aux_loss_coeff("non_existent_type") == 0.0

    # Intermittent Gloo timeout: https://github.com/NVIDIA/Megatron-LM/issues/7745
    @pytest.mark.flaky_in_dev
    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize(
        "tp_size,ep_size,cp_size", [(8, 1, 1), (4, 2, 1), (1, 1, 8), (2, 1, 4), (2, 2, 2)]
    )
    def test_force_balanced_aux_loss(self, tp_size, ep_size, cp_size):
        """Test if aux loss is 1.0 when using uniform routing"""
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=tp_size,
            expert_tensor_parallel_size=ep_size,
            context_parallel_size=cp_size,
        )
        clear_aux_losses_tracker()
        seq_len = 32
        batch_size = 2

        # Create router with each aux loss type
        for aux_loss_type in ["aux_loss", "seq_aux_loss", "global_aux_loss"]:
            router = self.new_router(
                moe_router_load_balancing_type=aux_loss_type,
                moe_aux_loss_coeff=1.0,
                moe_router_dtype="fp32",
                tensor_model_parallel_size=tp_size,
                expert_tensor_parallel_size=ep_size,
                context_parallel_size=cp_size,
            ).cuda()
            # create uniform weights
            with torch.no_grad():
                router.weight.copy_(torch.ones_like(router.weight) / router.weight.numel())

            # Create uniform logits (all experts equally likely)
            hidden_size = router.config.hidden_size
            num_experts = router.config.num_moe_experts

            loss_name = {
                "aux_loss": "load_balancing_loss",
                "seq_aux_loss": "seq_load_balancing_loss",
                "global_aux_loss": "global_load_balancing_loss",
            }[aux_loss_type]

            hidden_states = torch.randn(
                (seq_len, batch_size, hidden_size),
                device=torch.device("cuda"),
                dtype=torch.bfloat16,
            )

            # Get routing scores and map
            scores, routing_map = router(hidden_states)
            aux_loss = get_moe_layer_wise_logging_tracker()[loss_name]["values"][0]
            if aux_loss_type == "global_aux_loss":
                reduce_from_tensor_model_parallel_region(aux_loss, router.tp_dp_cp_group)
            else:
                reduce_from_tensor_model_parallel_region(aux_loss, router.tp_cp_group)
            assert aux_loss.item() == 1, f"{aux_loss_type}: {aux_loss.item()}"
            clear_aux_losses_tracker()

    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_seq_aux_loss_flattened_packed_sequences(self):
        """Test that TransformerLayer reshapes flattened packed sequences for MoE.

        When inter-document masking flattens MBS > 1 into [mbs*S, 1, H],
        TransformerLayer._maybe_reshape_for_moe should restore [S, mbs, H] so
        the router computes seq_aux_loss per sample. This test runs a forward
        pass through a real TransformerLayer with an MoE MLP and verifies that passing
        packed_seq_params with the flattened input produces the same
        seq_load_balancing_loss as the un-flattened input.
        """
        from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_submodules
        from megatron.core.packed_seq_params import PackedSeqParams
        from megatron.core.transformer.transformer_layer import TransformerLayer

        seq_len = 128
        batch_size = 4
        hidden_size = 12

        transformer_config = TransformerConfig(
            num_layers=1,
            hidden_size=hidden_size,
            num_attention_heads=4,
            num_moe_experts=32,
            use_cpu_initialization=True,
            moe_router_load_balancing_type="seq_aux_loss",
            moe_router_topk=2,
            moe_aux_loss_coeff=1.0,
            moe_ffn_hidden_size=64,
            moe_token_dispatcher_type="alltoall",
            add_bias_linear=False,
            bf16=True,
            params_dtype=torch.bfloat16,
            hidden_dropout=0.0,
        )
        submodules = get_gpt_layer_local_submodules(num_experts=32, moe_grouped_gemm=False)
        layer = TransformerLayer(transformer_config, submodules).cuda().bfloat16()
        assert layer.is_moe_layer

        hidden_states = torch.randn(
            (seq_len, batch_size, hidden_size), device=torch.device("cuda"), dtype=torch.bfloat16
        )

        def _get_seq_aux_loss(hidden_states, packed_seq_params=None):
            clear_aux_losses_tracker()
            layer._forward_mlp(hidden_states, packed_seq_params=packed_seq_params)
            return get_moe_layer_wise_logging_tracker()["seq_load_balancing_loss"]["values"][0]

        # Baseline: forward with the original [seq_len, mbs, H] shape.
        loss_baseline = _get_seq_aux_loss(hidden_states)

        # Flatten to [mbs*seq_len, 1, H] the same way the dataloader does.
        flattened = hidden_states.transpose(0, 1).reshape(batch_size * seq_len, 1, -1)

        # With packed_seq_params, _maybe_reshape_for_moe restores [S, mbs, H]
        # before the router, recovering the correct per-sample loss.
        packed_seq_params = PackedSeqParams(tokens_per_sample=seq_len)
        loss_with_implicit_reshape = _get_seq_aux_loss(
            flattened, packed_seq_params=packed_seq_params
        )

        torch.testing.assert_close(loss_with_implicit_reshape, loss_baseline)


class TestPaddingMaskAuxLoss:
    """Test padding mask support in various aux loss types."""

    def setup_model_parallel(self, tp_size=1, ep_size=1, cp_size=1, sequence_parallel=False):
        """Initialize model parallel with given configuration.

        Args:
            tp_size: Tensor parallel size.
            ep_size: Expert parallel size.
            cp_size: Context parallel size.
        """
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=tp_size,
            pipeline_model_parallel_size=1,
            context_parallel_size=cp_size,
            expert_model_parallel_size=ep_size,
        )
        _set_random_seed(seed_=123, data_parallel_random_init=False)

        # Store parallel configuration
        self.tp_size = tp_size
        self.ep_size = ep_size
        self.cp_size = cp_size

        # Default configuration
        self.default_transformer_config = TransformerConfig(
            num_layers=1,
            hidden_size=12,
            num_attention_heads=8,
            num_moe_experts=32,
            use_cpu_initialization=True,
            moe_router_load_balancing_type="aux_loss",
            moe_router_topk=8,
            moe_aux_loss_coeff=1.0,
            moe_token_dispatcher_type="alltoall",
            bf16=True,
            params_dtype=torch.bfloat16,
            add_bias_linear=False,
            tensor_model_parallel_size=tp_size,
            expert_model_parallel_size=ep_size,
            context_parallel_size=cp_size,
            sequence_parallel=sequence_parallel and tp_size > 1,
        )

    def new_router(self, **kwargs):
        """Create a new router with updated configuration."""
        pg_collection = get_default_pg_collection()
        new_transformer_config = dataclasses.replace(self.default_transformer_config, **kwargs)
        router = TopKRouter(config=new_transformer_config, pg_collection=pg_collection)
        router.set_layer_number(0)
        return router

    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize("aux_loss_type", ["aux_loss", "seq_aux_loss", "global_aux_loss"])
    @pytest.mark.parametrize(
        "tp_size,ep_size,cp_size", [(8, 1, 1), (4, 2, 1), (1, 1, 8), (2, 1, 4), (2, 2, 2)]
    )
    def test_padding_mask_removes_padding_tokens(self, aux_loss_type, tp_size, ep_size, cp_size):
        """Test that padding tokens are correctly excluded from aux loss calculation."""
        # Initialize model parallel with given configuration
        self.setup_model_parallel(tp_size=tp_size, ep_size=ep_size, cp_size=cp_size)

        try:
            clear_aux_losses_tracker()

            router = self.new_router(
                moe_router_load_balancing_type=aux_loss_type,
                moe_aux_loss_coeff=1.0,
                moe_router_dtype="fp64",
            ).cuda()

            seq_len = 32
            batch_size = 2
            hidden_size = router.config.hidden_size

            # Create input with padding
            hidden_states_full = torch.randn(
                (seq_len, batch_size, hidden_size), dtype=torch.bfloat16, device='cuda'
            )

            # Create padding mask: first half valid, second half padding
            padding_mask = torch.zeros((seq_len, batch_size), dtype=torch.bool, device='cuda')
            padding_mask[seq_len // 2 :, :] = True

            # Test with padding mask
            router.weight.grad = None
            scores_with_mask, routing_map_with_mask = router(
                hidden_states_full, padding_mask=padding_mask
            )
            scores_with_mask.backward(torch.zeros_like(scores_with_mask))

            loss_name = {
                "aux_loss": "load_balancing_loss",
                "seq_aux_loss": "seq_load_balancing_loss",
                "global_aux_loss": "global_load_balancing_loss",
            }[aux_loss_type]

            tracker = get_moe_layer_wise_logging_tracker()
            aux_loss_with_mask = tracker[loss_name]["values"][0].clone()
            grad_with_mask = router.weight.grad.clone()

            # Test without padding (with only half of the tokens)
            clear_aux_losses_tracker()
            router.weight.grad = None
            hidden_states_valid = hidden_states_full[: seq_len // 2, :, :]
            scores_without_mask, routing_map_without_mask = router(hidden_states_valid)
            scores_without_mask.backward(torch.zeros_like(scores_without_mask))

            aux_loss_without_mask = tracker[loss_name]["values"][0].clone()
            grad_without_mask = router.weight.grad.clone()

            # The aux loss with mask should be equal to the aux loss without mask
            assert torch.equal(aux_loss_with_mask, aux_loss_without_mask)
            assert torch.equal(grad_with_mask, grad_without_mask)

            clear_aux_losses_tracker()
        finally:
            # Always cleanup model parallel
            Utils.destroy_model_parallel()

    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize(
        "tp_size,ep_size,cp_size", [(8, 1, 1), (4, 2, 1), (1, 1, 8), (2, 1, 4), (2, 2, 2)]
    )
    def test_padding_mask_with_z_loss(self, tp_size, ep_size, cp_size):
        """Test that padding mask works correctly with z_loss."""
        # Initialize model parallel with given configuration
        self.setup_model_parallel(tp_size=tp_size, ep_size=ep_size, cp_size=cp_size)

        try:
            clear_aux_losses_tracker()

            router = self.new_router(
                moe_router_load_balancing_type="aux_loss",
                moe_aux_loss_coeff=0.0,
                moe_z_loss_coeff=1.0,
                moe_router_dtype="fp32",
            ).cuda()

            seq_len = 32
            batch_size = 2
            hidden_size = router.config.hidden_size

            # Create input
            hidden_states_full = torch.randn(
                (seq_len, batch_size, hidden_size), dtype=torch.bfloat16, device='cuda'
            )

            # Create padding mask: first half valid, second half padding
            padding_mask = torch.zeros((seq_len, batch_size), dtype=torch.bool, device='cuda')
            padding_mask[seq_len // 2 :, :] = True

            # Test with padding mask
            router.weight.grad = None
            scores_with_mask, _ = router(hidden_states_full, padding_mask=padding_mask)
            scores_with_mask.sum().backward()

            tracker = get_moe_layer_wise_logging_tracker()
            z_loss_with_mask = tracker["z_loss"]["values"][0].clone()
            grad_with_mask = router.weight.grad.clone()

            # Test without padding (with only half of the tokens)
            clear_aux_losses_tracker()
            router.weight.grad = None
            hidden_states_valid = hidden_states_full[: seq_len // 2, :, :]
            scores_without_mask, _ = router(hidden_states_valid)
            scores_without_mask.sum().backward()

            z_loss_without_mask = tracker["z_loss"]["values"][0].clone()
            grad_without_mask = router.weight.grad.clone()

            # The z_loss with mask should be close to the z_loss without mask
            assert torch.equal(z_loss_with_mask, z_loss_without_mask)
            assert torch.equal(grad_with_mask, grad_without_mask)

            clear_aux_losses_tracker()
        finally:
            # Always cleanup model parallel
            Utils.destroy_model_parallel()


class TestDeferredGlobalAuxLoss:
    """moe_router_defer_global_aux_loss gives the same loss and gradients as the synchronous
    global aux loss."""

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize("mtp_repeated", [False, True])
    @pytest.mark.parametrize("calculate_per_token_loss", [False, True])
    @pytest.mark.parametrize("with_padding", [False, True])
    @pytest.mark.parametrize(
        "tp_size,ep_size,cp_size", [(1, 1, 1), (1, 8, 1), (8, 1, 1), (2, 2, 2), (1, 2, 4)]
    )
    def test_matches_synchronous(
        self, tp_size, ep_size, cp_size, with_padding, calculate_per_token_loss, mtp_repeated
    ):
        if with_padding and tp_size > 1:
            pytest.skip("the padding mask is per local token only without sequence parallelism")
        container = MoEModelTestContainer(
            tp_size=tp_size,
            ep_size=ep_size,
            pp_size=1,
            cp_size=cp_size,
            num_moe_experts=8,
            moe_router_topk=2,
            moe_router_load_balancing_type="global_aux_loss",
            moe_token_dispatcher_type="alltoall",
            moe_aux_loss_coeff=0.1,
            calculate_per_token_loss=calculate_per_token_loss,
        )
        moe_layer = container.moe_layer
        router = moe_layer.router
        # A repeated MTP layer runs the same router once per MTP depth; each call finishes its own
        # deferred loss. mtp_num_layers stays None so the loss is not rescaled.
        router.is_mtp_layer = mtp_repeated
        moe_layer.config.mtp_use_repeated_layer = mtp_repeated
        assert moe_layer.config is router.config

        seq_len, batch_size = 16, 4
        torch.manual_seed(1000 + torch.distributed.get_rank())
        # Two micro-batches with different routing: the second loss reads the counts
        # accumulated over both.
        micro_batches = [
            torch.randn((seq_len, batch_size, moe_layer.config.hidden_size), device="cuda")
            for _ in range(2)
        ]
        padding_mask = None
        if with_padding:
            padding_mask = torch.zeros((batch_size, seq_len), dtype=torch.bool, device="cuda")
            padding_mask[:, seq_len - 5 :] = True

        # Record whether a deferred loss was pending when MoELayer.forward finished it.
        finish = router.finish_deferred_global_aux_loss
        pending_at_finish = []

        def spy_finish(activation):
            pending_at_finish.append(router._pending_global_aux_loss is not None)
            return finish(activation)

        router.finish_deferred_global_aux_loss = spy_finish

        def run(defer):
            moe_layer.config.moe_router_defer_global_aux_loss = defer
            clear_aux_losses_tracker()
            router.reset_global_aux_loss_tracker()
            moe_layer.zero_grad(set_to_none=True)
            pending_at_finish.clear()
            results = {"outputs": [], "losses": [], "input_grads": []}
            for step, hidden_states in enumerate(micro_batches):
                x = hidden_states.detach().clone().requires_grad_(True)
                output, _ = moe_layer(x, padding_mask=padding_mask)
                assert router._pending_global_aux_loss is None
                # Deferred, the loss and its count accumulation run in backward.
                assert int(router.ga_steps) == (step if defer else step + 1)
                output.float().pow(2).mean().backward()
                assert int(router.ga_steps) == step + 1
                results["outputs"].append(output.detach().clone())
                results["input_grads"].append(x.grad.clone())
                results["losses"].append(
                    get_moe_layer_wise_logging_tracker()["global_load_balancing_loss"]["values"][0]
                    .detach()
                    .clone()
                )
            # MoELayer.forward calls finish_deferred_global_aux_loss only when the flag is set.
            assert pending_at_finish == ([True, True] if defer else [])
            results["router_grad"] = router.weight.grad.clone()
            results["tokens_per_expert"] = router.global_tokens_per_expert.clone()
            return results

        try:
            reference = run(defer=False)
            deferred = run(defer=True)
            assert torch.count_nonzero(reference["router_grad"]) > 0
            assert torch.equal(reference["tokens_per_expert"], deferred["tokens_per_expert"])
            for name in ("outputs", "losses", "input_grads"):
                for ref, out in zip(reference[name], deferred[name]):
                    assert torch.equal(ref, out), name
            assert torch.equal(reference["router_grad"], deferred["router_grad"])

            # No-grad and eval forwards keep the synchronous path.
            pending_at_finish.clear()
            with torch.no_grad():
                moe_layer(micro_batches[0], padding_mask=padding_mask)
            moe_layer.eval()
            moe_layer(micro_batches[0], padding_mask=padding_mask)
            moe_layer.train()
            assert pending_at_finish == [False, False]

            # An exception between route and combine drops the pending loss.
            with pytest.raises(RuntimeError, match="after route"):
                with router.defer_global_aux_loss():
                    router(micro_batches[0].detach().requires_grad_(True))
                    assert router._pending_global_aux_loss is not None
                    raise RuntimeError("after route")
            assert router._pending_global_aux_loss is None
        finally:
            clear_aux_losses_tracker()
            del container

    @staticmethod
    def _compare_deferred_with_synchronous(moe_layer, micro_batches):
        """Run the micro-batches with the flag off and on; outputs, input grads, losses and all
        parameter grads must match bitwise, and the on run must defer every global aux loss."""
        router = moe_layer.router

        def run(defer):
            moe_layer.config.moe_router_defer_global_aux_loss = defer
            clear_aux_losses_tracker()
            router.reset_global_aux_loss_tracker()
            moe_layer.zero_grad(set_to_none=True)
            results = {"outputs": [], "losses": [], "input_grads": []}
            for step, hidden_states in enumerate(micro_batches):
                x = hidden_states.detach().clone().requires_grad_(True)
                output, _ = moe_layer(x)
                # Deferred, the loss and its count accumulation run in backward.
                assert int(router.ga_steps) == (step if defer else step + 1)
                output.float().pow(2).mean().backward()
                results["outputs"].append(output.detach().clone())
                results["input_grads"].append(x.grad.clone())
                results["losses"].append(
                    get_moe_layer_wise_logging_tracker()["global_load_balancing_loss"]["values"][0]
                    .detach()
                    .clone()
                )
            results["param_grads"] = {
                name: param.grad.clone()
                for name, param in moe_layer.named_parameters()
                if param.grad is not None
            }
            return results

        try:
            reference = run(defer=False)
            deferred = run(defer=True)
        finally:
            moe_layer.config.moe_router_defer_global_aux_loss = False
            clear_aux_losses_tracker()
        assert torch.count_nonzero(reference["param_grads"]["router.weight"]) > 0
        for name in ("outputs", "losses", "input_grads"):
            for ref, out in zip(reference[name], deferred[name]):
                assert torch.equal(ref, out), name
        assert reference["param_grads"].keys() == deferred["param_grads"].keys()
        for name, grad in reference["param_grads"].items():
            assert torch.equal(grad, deferred["param_grads"][name]), name

    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize("tp_size,ep_size", [(1, 1), (1, 8)])
    def test_inplace_combine_postprocess(self, tp_size, ep_size):
        """The flex dispatcher's combine_postprocess adds the overlapped shared-expert output in
        place to the combined tokens; the deferred loss must not be attached before that."""
        container = MoEModelTestContainer(
            tp_size=tp_size,
            ep_size=ep_size,
            pp_size=1,
            num_moe_experts=8,
            moe_router_topk=2,
            moe_router_load_balancing_type="global_aux_loss",
            moe_token_dispatcher_type="alltoall",
            moe_aux_loss_coeff=0.1,
        )
        try:
            moe_layer = container.moe_layer
            dispatcher = moe_layer.token_dispatcher
            # Like the flex dispatcher: combine returns a new tensor, and combine_postprocess
            # adds to it in place. (The alltoall combine may return an all-to-all view.)
            combine = moe_layer.combine
            combine_postprocess = dispatcher.combine_postprocess

            def inplace_combine_postprocess(hidden_states):
                hidden_states += 0.5
                return combine_postprocess(hidden_states)

            moe_layer.combine = lambda *args, **kwargs: combine(*args, **kwargs).clone()
            dispatcher.combine_postprocess = inplace_combine_postprocess
            torch.manual_seed(1000 + torch.distributed.get_rank())
            micro_batches = [
                torch.randn((16, 4, moe_layer.config.hidden_size), device="cuda") for _ in range(2)
            ]
            self._compare_deferred_with_synchronous(moe_layer, micro_batches)
        finally:
            del container

    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.skipif(not HAVE_DEEP_EP, reason="Deep EP is not available")
    def test_flex_dispatcher_with_shared_expert_overlap(self):
        container = MoEModelTestContainer(
            tp_size=1,
            ep_size=8,
            pp_size=1,
            num_moe_experts=8,
            moe_router_topk=2,
            moe_router_load_balancing_type="global_aux_loss",
            moe_token_dispatcher_type="flex",
            moe_flex_dispatcher_backend="deepep",
            moe_aux_loss_coeff=0.1,
            hidden_size=1024,
            test_dtype=torch.bfloat16,
        )
        try:
            moe_layer = container.new_moe_layer(
                moe_shared_expert_intermediate_size=1024, moe_shared_expert_overlap=True
            )
            # The flex combine_postprocess adds the shared-expert output in place only if set.
            assert moe_layer.token_dispatcher.shared_experts is not None
            torch.manual_seed(1000 + torch.distributed.get_rank())
            micro_batches = [
                torch.randn((16, 4, 1024), device="cuda", dtype=torch.bfloat16) for _ in range(2)
            ]
            self._compare_deferred_with_synchronous(moe_layer, micro_batches)
        finally:
            del container

    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize("backward_order", ["forward", "reverse", "summed"])
    @pytest.mark.parametrize("calculate_per_token_loss", [False, True])
    @pytest.mark.parametrize("tp_size,ep_size,cp_size", [(1, 1, 1), (1, 8, 1), (2, 2, 2)])
    def test_backward_wait_with_forwards_ahead(
        self, tp_size, ep_size, cp_size, calculate_per_token_loss, backward_order
    ):
        """Every micro-batch's forward runs before the first backward (as in 1F1B), and backward
        visits the micro-batches in forward order, in reverse, or through one summed loss (which
        autograd runs newest first). Waiting in backward must still give micro-batch k the counts
        of micro-batches 1..k."""
        container = MoEModelTestContainer(
            tp_size=tp_size,
            ep_size=ep_size,
            pp_size=1,
            cp_size=cp_size,
            num_moe_experts=8,
            moe_router_topk=2,
            moe_router_load_balancing_type="global_aux_loss",
            moe_token_dispatcher_type="alltoall",
            moe_aux_loss_coeff=1.0,
            calculate_per_token_loss=calculate_per_token_loss,
        )
        moe_layer = container.moe_layer
        router = moe_layer.router
        seq_len, batch_size = 16, 4
        torch.manual_seed(2000 + torch.distributed.get_rank())
        micro_batches = [
            torch.randn((seq_len, batch_size, moe_layer.config.hidden_size), device="cuda")
            for _ in range(3)
        ]

        def run(defer):
            moe_layer.config.moe_router_defer_global_aux_loss = defer
            clear_aux_losses_tracker()
            router.reset_global_aux_loss_tracker()
            moe_layer.zero_grad(set_to_none=True)
            inputs, outputs = [], []
            for hidden_states in micro_batches:
                x = hidden_states.detach().clone().requires_grad_(True)
                output, _ = moe_layer(x)
                inputs.append(x)
                outputs.append(output)
            assert int(router.ga_steps) == (0 if defer else len(micro_batches))
            losses = [output.float().pow(2).mean() for output in outputs]
            if backward_order == "forward":
                for loss in losses:
                    loss.backward()
            elif backward_order == "reverse":
                for loss in reversed(losses):
                    loss.backward()
            else:
                sum(losses).backward()
            assert int(router.ga_steps) == len(micro_batches)
            return {
                "input_grads": [x.grad.clone() for x in inputs],
                "router_grad": router.weight.grad.clone(),
                "tokens_per_expert": router.global_tokens_per_expert.clone(),
                "loss": get_moe_layer_wise_logging_tracker()["global_load_balancing_loss"][
                    "values"
                ][0].clone(),
            }

        backward = _GlobalAuxLossInBackward.backward
        try:
            reference = run(defer=False)
            deferred = run(defer=True)
            assert torch.equal(reference["tokens_per_expert"], deferred["tokens_per_expert"])
            if backward_order == "forward":
                assert torch.equal(reference["loss"], deferred["loss"])
            else:
                # The same per-micro-batch losses, logged (summed) in backward order.
                torch.testing.assert_close(reference["loss"], deferred["loss"], rtol=1e-6, atol=0)
            assert torch.equal(reference["router_grad"], deferred["router_grad"])
            for ref, out in zip(reference["input_grads"], deferred["input_grads"]):
                assert torch.equal(ref, out)

            # Negative control: dropping the aux loss gradient must change the router gradient.
            def without_aux_grad(ctx, grad_output):
                grads = backward(ctx, grad_output)
                return (grads[0], torch.zeros_like(grads[1])) + tuple(grads[2:])

            _GlobalAuxLossInBackward.backward = staticmethod(without_aux_grad)
            cut = run(defer=True)
            assert not torch.allclose(reference["router_grad"], cut["router_grad"])
        finally:
            _GlobalAuxLossInBackward.backward = backward
            clear_aux_losses_tracker()
            del container


def _global_aux_loss_trace(router, routing_maps, defer, monkeypatch, backward_order="forward"):
    """Run the global aux loss of ``router`` on ``routing_maps`` as consecutive micro-batches of
    one step (all forwards, then backward in ``backward_order``: "forward", "reverse" or one
    "summed" loss). ``defer[k]`` launches micro-batch k on the deferred path; otherwise it takes
    the synchronous path.
    Returns the averaged tokens per expert each loss read and each micro-batch's score gradient."""
    from megatron.core.transformer.moe import router as router_module

    # A deferred loss runs in backward, so key the averages by micro-batch (score storage).
    averages = {}
    loss_func = router_module.switch_load_balancing_loss_func

    def spy(*args, **kwargs):
        averages[kwargs["probs"].data_ptr()] = kwargs["tokens_per_expert"].detach().clone()
        return loss_func(*args, **kwargs)

    monkeypatch.setattr(router_module, "switch_load_balancing_loss_func", spy)
    clear_aux_losses_tracker()
    router.reset_global_aux_loss_tracker()
    rank = torch.distributed.get_rank()
    scores, outputs = [], []
    for k, (routing_map, deferred) in enumerate(zip(routing_maps, defer)):
        generator = torch.Generator(device="cuda").manual_seed(100 * k + rank)
        score = torch.rand(routing_map.shape, device="cuda", generator=generator)
        score.requires_grad_(True)
        if deferred:
            with router.defer_global_aux_loss():
                probs = router._apply_global_aux_loss(score * 1.0, score, routing_map)
                output = router.finish_deferred_global_aux_loss(probs)
        else:
            output = router._apply_global_aux_loss(score * 1.0, score, routing_map)
        scores.append(score)
        outputs.append(output)
    if backward_order == "summed":
        sum(output.sum() for output in outputs).backward()
    else:
        for output in outputs if backward_order == "forward" else reversed(outputs):
            output.sum().backward()
    router.reset_global_aux_loss_tracker()
    monkeypatch.undo()
    grads = [score.grad.clone() for score in scores]
    return [averages[score.data_ptr()] for score in scores], grads


class TestDeferredGlobalAuxLossAccumulation:
    """The deferred global aux loss accumulates the global counts exactly as the synchronous path
    does: above the exact-integer range of floating-point count buffers, when synchronous calls
    are mixed into the step, in any backward order, and again in the next step after a reset."""

    def teardown_method(self, method):
        clear_aux_losses_tracker()
        Utils.destroy_model_parallel()

    def _router(self, num_experts):
        container = MoEModelTestContainer(
            tp_size=1,
            ep_size=1,
            pp_size=1,
            cp_size=1,
            num_moe_experts=num_experts,
            moe_router_load_balancing_type="global_aux_loss",
            moe_token_dispatcher_type="alltoall",
            moe_aux_loss_coeff=1.0,
        )
        router = container.moe_layer.router
        router.config.moe_router_defer_global_aux_loss = True
        return container, router

    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize("dtype,exact_bits", [(torch.float32, 24), (torch.bfloat16, 8)])
    def test_matches_synchronous_above_exact_integer_range(self, dtype, exact_bits, monkeypatch):
        """Expert 0 gets 2**exact_bits selections in micro-batch 0 and one more in each of the
        next four. The synchronous running sum in the buffers' dtype stays at 2**exact_bits (each
        +1 rounds away), so the averages the deferred losses read must round the same way, not
        use the exact integer sum. A last micro-batch adds 518 selections to expert 1, which bf16
        rounds before the add on the synchronous path. The buffers are set to ``dtype`` directly
        (bf16 is what Float16Module gives fp32 buffers under --bf16), whatever their registered
        dtype."""
        container, router = self._router(num_experts=2)
        router.global_tokens_per_expert = router.global_tokens_per_expert.to(dtype)
        router.ga_steps = router.ga_steps.to(dtype)
        world = torch.distributed.get_world_size()
        rank = torch.distributed.get_rank()
        if (1 << exact_bits) % world != 0:
            pytest.skip("needs a world size that divides 2**exact_bits")
        big = torch.zeros((1 << exact_bits) // world, 2, dtype=torch.bool, device="cuda")
        big[:, 0] = True
        small = torch.zeros(1, 2, dtype=torch.bool, device="cuda")
        small[0, 0 if rank == 0 else 1] = True
        # 518 is not a bf16 integer (spacing 4 above 512): only rank 0 contributes rows to it.
        inexact = torch.zeros(518 if rank == 0 else 1, 2, dtype=torch.bool, device="cuda")
        inexact[:, 1] = rank == 0
        routing_maps = [big] + [small] * 4 + [inexact]
        try:
            ref_avg, ref_grads = _global_aux_loss_trace(
                router, routing_maps, [False] * 6, monkeypatch
            )
            # Micro-batch 0 alone fills expert 0 up to 2**exact_bits, so every later +1 crosses
            # it and rounds away on the synchronous path.
            assert ref_avg[0][0].item() == float(1 << exact_bits)
            assert ref_avg[4][0].item() * 5 < float((1 << exact_bits) + 4)
            # Two deferred steps on the same router: the second checks the reset.
            for _ in range(2):
                avg, grads = _global_aux_loss_trace(router, routing_maps, [True] * 6, monkeypatch)
                for k, (ref, out) in enumerate(zip(ref_avg, avg)):
                    assert torch.equal(ref, out), (k, ref, out)
                for k, (ref, out) in enumerate(zip(ref_grads, grads)):
                    assert torch.equal(ref, out), k
        finally:
            del container

    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize("defer", [[True, False, True], [True, True, False]])
    @pytest.mark.parametrize("backward_order", ["forward", "reverse", "summed"])
    def test_mixed_synchronous_calls_in_one_step(self, defer, backward_order, monkeypatch):
        """A synchronous call within a step of deferred calls counts toward the averages of the
        later calls and sees the earlier ones, as on the synchronous path, in any backward order,
        in two consecutive steps on the same router."""
        container, router = self._router(num_experts=8)
        torch.manual_seed(3000 + torch.distributed.get_rank())
        routing_maps = []
        for _ in range(3):
            experts = torch.randint(0, 8, (64,), device="cuda")
            routing_maps.append(torch.nn.functional.one_hot(experts, 8).bool())
        try:
            ref_avg, ref_grads = _global_aux_loss_trace(
                router, routing_maps, [False] * 3, monkeypatch
            )
            for _ in range(2):
                avg, grads = _global_aux_loss_trace(
                    router, routing_maps, defer, monkeypatch, backward_order
                )
                for k, (ref, out) in enumerate(zip(ref_avg, avg)):
                    assert torch.equal(ref, out), (k, ref, out)
                for k, (ref, out) in enumerate(zip(ref_grads, grads)):
                    assert torch.equal(ref, out), k
        finally:
            del container

    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_reset_before_backward_raises(self):
        """Resetting the tracker (the end of the step) before a deferred loss's backward ran
        raises in that backward instead of reading counts of the next step."""
        container, router = self._router(num_experts=8)
        experts = torch.randint(0, 8, (64,), device="cuda")
        routing_map = torch.nn.functional.one_hot(experts, 8).bool()
        score = torch.rand(routing_map.shape, device="cuda", requires_grad=True)
        try:
            router.reset_global_aux_loss_tracker()
            with router.defer_global_aux_loss():
                probs = router._apply_global_aux_loss(score * 1.0, score, routing_map)
                output = router.finish_deferred_global_aux_loss(probs)
            router.reset_global_aux_loss_tracker()
            with pytest.raises(RuntimeError, match="reset before a deferred global aux loss"):
                output.sum().backward()
        finally:
            router.reset_global_aux_loss_tracker()
            clear_aux_losses_tracker()
            del container
