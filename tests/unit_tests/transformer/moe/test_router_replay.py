# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
import pytest
import torch
from torch.utils.checkpoint import checkpoint

from megatron.core.inference.utils import InferenceMode
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.moe.moe_utils import topk_routing_with_score_function
from megatron.core.transformer.moe.router import InferenceTopKRouter, TopKRouter
from megatron.core.transformer.moe.router_replay import (
    ModelRouterReplay,
    RouterReplay,
    RouterReplayAction,
)
from megatron.core.transformer.transformer_config import TransformerConfig


def setup_function():
    RouterReplay.global_router_replay_instances.clear()


def teardown_function():
    RouterReplay.global_router_replay_instances.clear()


def test_record_mode_with_topk_routing_softmax_post():
    rr = RouterReplay()
    rr.set_router_replay_action(RouterReplayAction.RECORD)
    logits = torch.randn(4, 6)
    probs, routing_map = topk_routing_with_score_function(
        logits=logits, topk=2, use_pre_softmax=False, router_replay=rr, score_function="softmax"
    )
    recorded = rr.get_recorded_indices()
    expected_idx = torch.topk(logits, k=2, dim=1).indices
    assert recorded is not None
    assert torch.equal(recorded, expected_idx)
    assert probs.shape == (4, 6)
    assert routing_map.shape == (4, 6)
    assert routing_map.sum(dim=1).eq(2).all()


def test_replay_forward_with_topk_routing_softmax_pre():
    rr = RouterReplay()
    rr.set_router_replay_action(RouterReplayAction.REPLAY_FORWARD)
    logits = torch.randn(3, 5)
    target = torch.tensor([[1, 2], [0, 3], [2, 4]], dtype=torch.long)
    rr.set_target_indices(target)
    probs, routing_map = topk_routing_with_score_function(
        logits=logits, topk=2, use_pre_softmax=True, router_replay=rr, score_function="softmax"
    )
    assert routing_map.sum(dim=1).eq(2).all()
    scores = torch.softmax(logits, dim=-1)
    assert torch.equal(probs.gather(1, target), scores.gather(1, target))


def test_replay_forward_with_topk_routing_softmax_post():
    rr = RouterReplay()
    rr.set_router_replay_action(RouterReplayAction.REPLAY_FORWARD)
    logits = torch.randn(3, 6)
    target = torch.tensor([[1, 2], [0, 5], [3, 4]], dtype=torch.long)
    rr.set_target_indices(target)
    probs, routing_map = topk_routing_with_score_function(
        logits=logits, topk=2, use_pre_softmax=False, router_replay=rr, score_function="softmax"
    )
    selected = torch.softmax(logits.gather(1, target), dim=-1)
    assert torch.equal(probs.gather(1, target), selected)
    assert routing_map.sum(dim=1).eq(2).all()


def test_global_set_get_clear_indices():
    r1 = RouterReplay()
    r2 = RouterReplay()
    t1 = torch.tensor([[0, 1]], dtype=torch.long)
    t2 = torch.tensor([[1, 0]], dtype=torch.long)
    RouterReplay.set_replay_data([t1, t2])
    assert torch.equal(r1.target_topk_idx, t1)
    assert torch.equal(r2.target_topk_idx, t2)
    r1.record_indices(t1)
    r2.record_indices(t2)
    rec = RouterReplay.get_recorded_data()
    assert len(rec) == 2
    assert torch.equal(rec[0], t1)
    assert torch.equal(rec[1], t2)
    RouterReplay.clear_global_indices()
    assert r1.target_topk_idx is None and r2.target_topk_idx is None
    assert r1.get_recorded_indices() is None and r2.get_recorded_indices() is None


def test_global_action_set_and_clear():
    r1 = RouterReplay()
    r2 = RouterReplay()
    RouterReplay.set_global_router_replay_action(RouterReplayAction.REPLAY_FORWARD)
    assert r1.router_replay_action == RouterReplayAction.REPLAY_FORWARD
    assert r2.router_replay_action == RouterReplayAction.REPLAY_FORWARD
    RouterReplay.clear_global_router_replay_action()
    assert r1.router_replay_action is None and r2.router_replay_action is None


def test_global_operations_can_select_base_model_routers():
    base_1 = RouterReplay()
    mtp = RouterReplay(is_mtp_layer=True)
    base_2 = RouterReplay()
    base_1_indices = torch.tensor([[0, 1]], dtype=torch.long)
    base_2_indices = torch.tensor([[1, 0]], dtype=torch.long)
    base_1.record_indices(base_1_indices)
    base_2.record_indices(base_2_indices)

    assert RouterReplay.get_instances(is_mtp_layer=False) == [base_1, base_2]
    recorded = RouterReplay.get_recorded_data(is_mtp_layer=False)
    assert len(recorded) == 2
    assert torch.equal(recorded[0], base_1_indices)
    assert torch.equal(recorded[1], base_2_indices)

    RouterReplay.set_global_router_replay_action(RouterReplayAction.RECORD, is_mtp_layer=False)
    assert base_1.router_replay_action == RouterReplayAction.RECORD
    assert base_2.router_replay_action == RouterReplayAction.RECORD
    assert mtp.router_replay_action is None

    static_buffer = torch.empty(4, 2, 2)
    RouterReplay.set_global_static_buffers(static_buffer, is_mtp_layer=False)
    assert base_1.static_buffer is not None
    assert base_2.static_buffer is not None
    assert base_1.static_buffer.data_ptr() == static_buffer[:, 0, :].data_ptr()
    assert base_2.static_buffer.data_ptr() == static_buffer[:, 1, :].data_ptr()
    assert mtp.static_buffer is None

    RouterReplay.clear_global_static_buffers(is_mtp_layer=False)
    assert base_1.static_buffer is None and base_2.static_buffer is None


def test_set_replay_data_length_mismatch():
    _ = RouterReplay()
    with pytest.raises(ValueError):
        RouterReplay.set_replay_data(
            [torch.tensor([[0, 1]], dtype=torch.long), torch.tensor([[1, 0]], dtype=torch.long)]
        )


def _router_module(
    layer_number, *, mtp=False, enabled=True, routing_type="aux_loss", router_cls=TopKRouter
):
    config = TransformerConfig(
        num_layers=6,
        hidden_size=16,
        num_attention_heads=2,
        num_moe_experts=4,
        moe_ffn_hidden_size=32,
        moe_router_topk=2,
        moe_enable_routing_replay=enabled,
        moe_router_load_balancing_type=routing_type,
        use_cpu_initialization=True,
        perform_initialization=False,
        cuda_graph_modules=[],
    )
    groups = ProcessGroupCollection(tp=None, expt_tp=None, cp=None, tp_cp=None, tp_dp_cp=None)
    router = router_cls(config, pg_collection=groups, is_mtp_layer=mtp)
    router.set_layer_number(layer_number)
    return router


def test_model_instances_isolate_interleaved_models_and_order_local_chunks():
    late = _router_module(5)
    reference = _router_module(2)
    mtp = _router_module(2, mtp=True)
    early = _router_module(2)
    stage = torch.nn.ModuleList([late, _router_module(4, enabled=False), mtp])
    registered = RouterReplay.get_instances()

    assert RouterReplay.get_model_instances([stage, early]) == [
        early.router_replay,
        late.router_replay,
        mtp.router_replay,
    ]
    assert RouterReplay.get_model_instances(reference) == [reference.router_replay]
    assert RouterReplay.get_instances() == registered


def test_model_instances_follow_module_references_without_registration():
    shared = _router_module(3)
    dense = torch.nn.Module()
    RouterReplay.clear_global_router_replay_instances()
    assert RouterReplay.get_model_instances(dense) == []
    assert RouterReplay.get_model_instances([shared, dense, shared]) == [shared.router_replay]
    assert RouterReplay.get_instances() == []


@pytest.mark.parametrize("number", [None, 0, -1, 1.5, True])
def test_model_instances_require_positive_layer_numbers(number):
    router = _router_module(1)
    router.router_replay.layer_number = number
    with pytest.raises(ValueError, match="positive decoder layer number"):
        RouterReplay.get_model_instances(router)


def test_model_instances_reject_ambiguous_layers():
    model = torch.nn.Sequential(_router_module(3), _router_module(3))
    registered = RouterReplay.get_instances()
    with pytest.raises(ValueError, match="Multiple replay routers for decoder layer 3"):
        RouterReplay.get_model_instances(model)
    assert RouterReplay.get_instances() == registered


def test_model_replay_records_only_this_forward_and_this_decoder():
    late, early = _router_module(5), _router_module(2)
    mtp, reference = _router_module(2, mtp=True), _router_module(2)
    replay = ModelRouterReplay(torch.nn.ModuleList([late, mtp, early]))
    indices = torch.tensor([[1, 2]])
    early.router_replay.set_target_indices(indices)
    replay.set_action(RouterReplayAction.RECORD)
    early.router_replay.record_indices(indices)
    late.router_replay.record_indices(indices.flip(1))
    recorded = replay.get_recorded_data()
    assert list(recorded) == [2, 5]
    assert recorded[2] is indices
    assert torch.equal(recorded[5], indices.flip(1))
    replay.set_action(RouterReplayAction.RECORD)
    early.router_replay.record_indices(indices)
    with pytest.raises(RuntimeError, match="layer 5"):
        replay.get_recorded_data()
    assert early.router_replay.replay_backward_list == [indices]
    replay.clear(preserve_recorded=True)
    assert early.router_replay.router_replay_action is None
    assert early.router_replay.get_recorded_indices() is indices
    assert early.router_replay.target_topk_idx is None
    assert not early.router_replay.replay_backward_list
    assert mtp.router_replay.router_replay_action is None
    assert reference.router_replay.router_replay_action is None


def test_model_replay_validates_before_enqueuing_and_preserves_recompute_order():
    early, late, reference = _router_module(2), _router_module(5), _router_module(2)
    replay = ModelRouterReplay([late, early])
    first, second = torch.tensor([[0, 2]]), torch.tensor([[1, 3]])
    replay.set_replay_data({5: second, 2: first}, num_tokens=1, topk=2)
    for bad in (
        {2: second},
        {2: second, 4: first},
        {2: second, 5: first.float()},
        {2: second, 5: first.expand(2, 2)},
        {2: second, 5: first[:, :1]},
        {2: second, 5: first.to("meta")},
    ):
        with pytest.raises(ValueError, match="layer"):
            replay.set_replay_data(bad, num_tokens=1, topk=2)
        assert early.router_replay.target_topk_idx is first
        assert late.router_replay.target_topk_idx is second
    replay.set_replay_data({2: second, 5: first}, num_tokens=1, topk=2)
    scores = torch.tensor([[0.1, 0.2, 0.3, 0.4]], requires_grad=True)
    assert early.router_replay.router_replay_action is None
    replay.set_action(RouterReplayAction.REPLAY_BACKWARD)
    for router, expected in ((early, [first, second]), (late, [second, first])):
        rr = router.router_replay
        for ids in expected:
            values, actual = rr.get_replay_topk(scores, 2)
            assert torch.equal(actual, ids)
            (grad,) = torch.autograd.grad(values.sum(), scores)
            assert torch.equal(grad.nonzero()[:, 1], ids[0])
        assert not rr.replay_backward_list
    assert reference.router_replay.target_topk_idx is None
    assert not reference.router_replay.replay_backward_list


def test_model_replay_empty_stage():
    replay = ModelRouterReplay(torch.nn.Module())
    replay.set_action(RouterReplayAction.RECORD)
    assert replay.get_recorded_data() == {}
    replay.set_replay_data({}, num_tokens=4, topk=2)
    with pytest.raises(ValueError, match="decoder layers"):
        replay.set_replay_data({1: torch.zeros(4, 2, dtype=torch.long)}, num_tokens=4, topk=2)


@pytest.mark.parametrize(
    "plans", [(set(), {2, 5}), ({2}, {2, 5}), ({2, 5}, {2, 5}), (set(), set())]
)
def test_model_replay_queues_only_recomputed_layers(plans):
    """F0 F1 B0 B1 with different experts and a per-microbatch checkpoint policy."""
    routers = {2: _router_module(2), 5: _router_module(5)}
    if plans[0] != plans[1]:
        for router in routers.values():
            router.config.num_microbatches_with_partial_activation_checkpoints = 1
    replay = ModelRouterReplay(list(routers.values()))
    targets = [torch.tensor([[0, 1]]), torch.tensor([[2, 3]])]
    batches = []

    def route(logits, router):
        probs, mask = router.routing(logits)
        return (probs * torch.arange(4)).sum(), mask

    for ids, layers in zip(targets, plans):
        replay.set_replay_data(
            {layer: ids for layer in routers}, num_tokens=1, topk=2, recompute_layers=layers
        )
        replay.set_action(RouterReplayAction.REPLAY_FORWARD)
        inputs, losses = [], []
        for layer, router in routers.items():
            logits = torch.zeros(1, 1, 4, requires_grad=True)
            if layer in layers:
                loss, mask = checkpoint(route, logits, router, use_reentrant=True)
            else:
                loss, mask = route(logits, router)
            assert torch.equal(mask.nonzero()[:, 1], ids[0])
            inputs.append(logits)
            losses.append(loss)
        batches.append((inputs, sum(losses)))

    for ids, (inputs, loss) in zip(targets, batches):
        replay.set_action(RouterReplayAction.REPLAY_BACKWARD)
        loss.backward()
        for logits in inputs:
            expected = torch.zeros_like(logits)
            expected[0, 0, ids[0]] = torch.tensor([-0.25, 0.25])
            assert torch.equal(logits.grad, expected)
    for router in routers.values():
        assert not router.router_replay.replay_backward_list
    replay.clear()
    for router in routers.values():
        assert router.router_replay.target_topk_idx is None
        assert router.router_replay.router_replay_action is None


def test_model_replay_requires_valid_plan_for_partial_checkpointing():
    early, late = _router_module(2), _router_module(5)
    early.config.num_microbatches_with_partial_activation_checkpoints = 1
    replay = ModelRouterReplay(torch.nn.ModuleList([early, late]))
    ids = torch.tensor([[0, 1]])
    for plan in (None, {2, 4}, {2.0}, {True}):
        with pytest.raises(ValueError, match="recompute_layers"):
            replay.set_replay_data({2: ids, 5: ids}, num_tokens=1, topk=2, recompute_layers=plan)
    for router in (early, late):
        assert router.router_replay.target_topk_idx is None
        assert not router.router_replay.replay_backward_list


def test_sinkhorn_rejects_replay_before_changing_any_layer():
    early = _router_module(2)
    late = _router_module(5, routing_type="sinkhorn")
    replay = ModelRouterReplay([early, late])
    first, last = early.router_replay, late.router_replay
    previous, target = torch.tensor([[0, 1]]), torch.tensor([[2, 3]])
    first.record_indices(previous)
    first.set_target_indices(previous)
    first.set_router_replay_action(RouterReplayAction.REPLAY_FORWARD)

    for action in RouterReplayAction:
        with pytest.raises(ValueError, match="Sinkhorn.*5"):
            replay.set_action(action)
        with pytest.raises(ValueError, match="Sinkhorn.*5"):
            RouterReplay.set_global_router_replay_action(action)
        with pytest.raises(ValueError, match="Sinkhorn.*5"):
            last.set_router_replay_action(action)
    with pytest.raises(ValueError, match="Sinkhorn.*5"):
        replay.set_replay_data({2: target, 5: target}, num_tokens=1, topk=2, recompute_layers={2})
    with pytest.raises(ValueError, match="Sinkhorn.*5"):
        RouterReplay.set_replay_data([target, target])
    with pytest.raises(ValueError, match="Sinkhorn.*5"):
        last.set_target_indices(target)
    with pytest.raises(ValueError, match="Sinkhorn.*5"):
        last.record_indices(target)
    with pytest.raises(ValueError, match="Sinkhorn.*5"):
        with RouterReplay.replay_indices_for_call(last, target):
            pytest.fail("Sinkhorn must reject per-call replay")

    assert first.router_replay_action == RouterReplayAction.REPLAY_FORWARD
    assert first.get_recorded_indices() is previous
    assert first.target_topk_idx is previous
    assert first.replay_backward_list == [previous]
    assert last.router_replay_action is last.target_topk_idx is last.call_topk_idx is None
    assert last.get_recorded_indices() is None
    assert not last.replay_backward_list

    # Restricting the operation to supported layers must still work.
    ModelRouterReplay(early).set_action(RouterReplayAction.RECORD)
    assert first.get_recorded_indices() is None


def test_sinkhorn_native_routing_unchanged_after_rejected_replay():
    native = _router_module(1, routing_type="sinkhorn", enabled=False)
    guarded = _router_module(1, routing_type="sinkhorn")
    replay = ModelRouterReplay(guarded)
    with pytest.raises(ValueError, match="Sinkhorn"):
        replay.set_replay_data({1: torch.tensor([[0, 1], [2, 3]])}, num_tokens=2, topk=2)

    def run(router):
        logits = torch.tensor([[[0.1, 0.2, 0.7, 0.9]], [[0.9, 0.7, 0.2, 0.1]]], requires_grad=True)
        probs, mask = router.routing(logits)
        (grad,) = torch.autograd.grad(probs.sum(), logits)
        return probs, mask, grad

    for expected, actual in zip(run(native), run(guarded)):
        assert torch.equal(expected.view(torch.uint8), actual.view(torch.uint8))


def test_sinkhorn_guard_respects_hash_and_inference_topk():
    router = _router_module(1, routing_type="sinkhorn")
    router.config.moe_num_hash_layers = 1
    router.config.hash_moe_vocab_size = 4
    router.set_layer_number(1)
    ids = torch.tensor([[2, 3]])
    replay = ModelRouterReplay(router)
    replay.set_replay_data({1: ids}, num_tokens=1, topk=2, recompute_layers=set())
    replay.set_action(RouterReplayAction.REPLAY_FORWARD)
    _, mask = router.routing(torch.zeros(1, 1, 4), input_ids=torch.tensor([[0]]))
    assert torch.equal(mask.nonzero()[:, 1], ids[0])
    replay.clear()

    inference = _router_module(2, routing_type="sinkhorn", router_cls=InferenceTopKRouter)
    replay = ModelRouterReplay(inference)
    with InferenceMode.active():
        replay.set_action(RouterReplayAction.RECORD)
    with pytest.raises(ValueError, match="Sinkhorn"):
        inference.routing(torch.zeros(1, 1, 4))
    replay.clear()
    with pytest.raises(ValueError, match="Sinkhorn"):
        replay.set_action(RouterReplayAction.RECORD)
