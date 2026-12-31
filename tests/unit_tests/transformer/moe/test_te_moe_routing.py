# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Check that compact routing preserves native MoE training and EP fusion."""

from dataclasses import replace

import pytest
import torch

from megatron.core.distributed.finalize_model_grads import (
    _update_router_expert_bias_with_quantile,
    _update_router_qb_beta,
    reset_model_temporary_tensors,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.moe.router_replay import RouterReplay, RouterReplayAction
from tests.unit_tests.transformer.moe.test_te_fused_moe_op import (
    _assert_relative_error,
    _check_ep_precision,
    te_cache_layer,
)

_QB = dict(
    moe_router_load_balancing_type="quantile_balancing",
    moe_router_score_function="sigmoid",
    moe_router_quantile_balancing_estimation_scope="global_batch",
    moe_aux_loss_coeff=0.0,
)


@pytest.fixture(autouse=True)
def _isolate_router_replay(monkeypatch):
    # Each MoE layer registers its replay state globally at construction.
    monkeypatch.setattr(RouterReplay, "global_router_replay_instances", [])


def _finish_qb_step(layers, groups, num_tokens):
    """Apply the actual global-batch update and reset temporary statistics."""
    config = layers[-1].config
    router = layers[-1].router
    if router.qb_estimation_scope == "global_batch":
        assert torch.all(router.qb_histogram.sum(dim=1) == num_tokens)
        _update_router_expert_bias_with_quantile(layers, config, (groups.dp_cp,))
        bias = router.expert_bias
    else:
        assert router.qb_beta_count.item() == 1
        _update_router_qb_beta(layers, config, groups.dp_cp)
        bias = router.qb_beta
    reset_model_temporary_tensors(config, layers)
    return bias


@pytest.mark.launch_on_gb200
@pytest.mark.parametrize(
    "te_cache_layer",
    [
        pytest.param(dict(moe_router_fusion=True), id="fused-topk"),
        pytest.param(dict(moe_router_fusion=False), id="topk"),
        pytest.param(
            dict(moe_router_fusion=False, moe_router_num_groups=2, moe_router_group_topk=1),
            id="group-limited",
        ),
        pytest.param(
            dict(
                _QB,
                moe_router_fusion=False,
                moe_router_quantile_balancing_estimation_scope="micro_batch",
            ),
            id="micro-qb",
        ),
        pytest.param(dict(_QB, moe_router_fusion=True), id="fused-score-qb"),
        pytest.param(dict(_QB, moe_router_fusion=False), id="score-qb"),
        pytest.param(
            dict(
                _QB,
                moe_router_fusion=False,
                moe_router_qb_bias_space="logit",
                num_layers=2,
                moe_num_hash_layers=1,
                hash_moe_vocab_size=32,
            ),
            id="hash-and-logit-qb",
        ),
        pytest.param(
            dict(
                moe_router_fusion=False,
                moe_enable_routing_replay=True,
                recompute_granularity="selective",
                recompute_modules=["moe"],
            ),
            id="replay-recompute",
        ),
    ],
    indirect=True,
)
def test_te_compact_routing_matches_alltoall(te_cache_layer):
    """Compare real routers, EP and their gradients with unfused, full-width routing."""
    fused = pytest.importorskip("transformer_engine.pytorch.ops.fused.moe_overlap").FusedMoE
    if not fused.is_supported():
        pytest.skip("requires TE EP overlap kernels")

    first, hidden = te_cache_layer
    groups = ProcessGroupCollection.use_mpu_process_groups()
    config = first.config
    num_tokens = hidden.shape[0] * hidden.shape[1]
    token_ids = torch.arange(num_tokens, device=hidden.device).view(1, -1)
    reference_config = replace(
        config,
        moe_megakernel_backend=None,
        moe_router_fusion=False,
        moe_router_aux_loss_fusion=False,
        recompute_granularity=None,
        recompute_modules=None,
        use_transformer_engine_op_fuser=True,
    )

    def make_layer(cfg, number):
        return MoELayer(cfg, first.submodules, layer_number=number, pg_collection=groups).cuda()

    first.set_layer_number(1)
    candidates = [first]
    if config.moe_num_hash_layers:
        candidates.append(make_layer(config, 2))
    references = [make_layer(reference_config, i + 1) for i in range(len(candidates))]
    optimizer = torch.optim.SGD(
        torch.nn.ModuleList(candidates).parameters(), lr=1e-3, foreach=False
    )

    replay = first.router.router_replay
    if replay is not None:
        replay.set_router_replay_action(RouterReplayAction.RECORD)
        _, ids = first.route(hidden)
        torch.testing.assert_close(replay.get_recorded_indices(), ids)
        # Force a disjoint route so that ignoring the replay is observable.
        mask = torch.zeros(
            num_tokens, config.num_moe_experts, dtype=torch.bool, device=hidden.device
        ).scatter_(1, ids, True)
        target = (~mask).nonzero()[:, 1].reshape_as(ids)
        for state in (replay, references[0].router.router_replay):
            state.set_target_indices(target)
            state.set_router_replay_action(RouterReplayAction.REPLAY_FORWARD)

    qb = config.moe_router_load_balancing_type == "quantile_balancing"
    for step in range(2 if qb else 1):
        for layer, ref in zip(candidates, references):
            # Feed identical inputs to each pair, isolating routing from upstream BF16 rounding.
            tokens = torch.randn_like(hidden) if step else hidden
            ref.load_state_dict(layer.state_dict())
            routes = []
            inputs = [tokens.clone().requires_grad_() for _ in range(2)]
            outputs = []
            for module, x in zip((ref, layer), inputs):
                module.zero_grad(set_to_none=True)
                with module.router.register_forward_hook(lambda m, args, out: routes.append(out)):
                    out, _ = module(x, input_ids=token_ids)
                    outputs.append(out)
                    if module is layer and replay is not None:
                        replay.set_router_replay_action(RouterReplayAction.REPLAY_BACKWARD)
                    out.backward(tokens)

            full_probs, mask = routes[0]
            assert len(routes) == (3 if replay is not None else 2)
            for probs, indices in routes[1:]:
                assert indices.dtype == torch.int64
                assert indices.shape == probs.shape == (num_tokens, config.moe_router_topk)
                assert torch.equal(torch.zeros_like(mask).scatter_(1, indices, True), mask)
                torch.testing.assert_close(probs, full_probs.gather(1, indices))
                if replay is not None:
                    torch.testing.assert_close(indices, target)
                    assert not replay.replay_backward_list
            _check_ep_precision(layer, mxfp8=False)
            _assert_relative_error(outputs[1], outputs[0], 0.02, "output")
            _assert_relative_error(inputs[1].grad, inputs[0].grad, 0.02, "dinput")
            expected = dict(ref.named_parameters())
            for name, param in layer.named_parameters():
                _assert_relative_error(param.grad, expected[name].grad, 0.02, name)
        if qb:
            bias = _finish_qb_step(candidates, groups, num_tokens)
            torch.testing.assert_close(bias, _finish_qb_step(references, groups, num_tokens))
            assert torch.count_nonzero(bias) > 0
            optimizer.step()
