# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
import pytest
import torch

from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.moe.moe_utils import topk_routing_with_score_function
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.moe.router_replay import RouterReplay, RouterReplayAction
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


def _router_module(layer_number, *, mtp=False, enabled=True):
    config = TransformerConfig(
        num_layers=6,
        hidden_size=16,
        num_attention_heads=2,
        num_moe_experts=4,
        moe_ffn_hidden_size=32,
        moe_router_topk=2,
        moe_enable_routing_replay=enabled,
        use_cpu_initialization=True,
        perform_initialization=False,
        cuda_graph_modules=[],
    )
    groups = ProcessGroupCollection(tp=None, expt_tp=None, cp=None, tp_cp=None, tp_dp_cp=None)
    router = TopKRouter(config, pg_collection=groups, is_mtp_layer=mtp)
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
