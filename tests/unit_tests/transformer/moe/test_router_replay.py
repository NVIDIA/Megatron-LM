# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
import gc

import pytest
import torch

from megatron.core.transformer.moe import router_replay as rr_module
from megatron.core.transformer.moe.moe_utils import topk_routing_with_score_function
from megatron.core.transformer.moe.router_replay import (
    ChunkedRouterReplay,
    RouterReplay,
    RouterReplayAction,
)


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


def test_duplicate_expert_ids_rejected_vs_unique_accepted():
    rr = RouterReplay()
    rr.set_router_replay_action(RouterReplayAction.REPLAY_FORWARD)
    logits = torch.randn(1, 4)

    with pytest.raises(ValueError, match=r"1 row\(s\).*first offending row 0: \[1, 1\]"):
        rr.set_target_indices(torch.tensor([[1, 1]], dtype=torch.long))
    assert rr.target_topk_idx is None
    assert rr.replay_backward_list == []

    # Non-adjacent duplicate for topk > 2 and 3D [runs, tokens, topk] coordinates.
    with pytest.raises(ValueError, match=r"1 row\(s\).*first offending row 1: \[3, 1, 3\]"):
        rr.set_target_indices(torch.tensor([[0, 2, 1], [3, 1, 3]], dtype=torch.long))
    indices_3d = torch.tensor([[[0, 1], [2, 3]], [[1, 0], [2, 2]]], dtype=torch.long)
    with pytest.raises(ValueError, match=r"first offending row \(1, 1\): \[2, 2\]"):
        rr.set_target_indices(indices_3d)

    # Empty, topk=1, valid 3D, and unique [[0, 1]] targets are accepted.
    rr.set_target_indices(torch.empty(0, 2, dtype=torch.long))
    rr.set_target_indices(torch.tensor([[1], [1]], dtype=torch.long))
    rr.set_target_indices(torch.tensor([[[0, 1], [2, 3]], [[1, 0], [3, 2]]], dtype=torch.long))
    rr.set_target_indices(torch.tensor([[0, 1]], dtype=torch.long))
    _, routing_map = topk_routing_with_score_function(
        logits=logits, topk=2, use_pre_softmax=False, router_replay=rr, score_function="softmax"
    )
    assert routing_map.sum(dim=1).eq(2).all()


def test_set_replay_data_is_atomic_on_duplicate():
    r1 = RouterReplay()
    r2 = RouterReplay()
    valid = torch.tensor([[0, 1]], dtype=torch.long)
    dup = torch.tensor([[2, 2]], dtype=torch.long)
    with pytest.raises(ValueError, match="duplicate expert IDs"):
        RouterReplay.set_replay_data([valid, dup])
    assert r1.target_topk_idx is None and r1.replay_backward_list == []
    assert r2.target_topk_idx is None and r2.replay_backward_list == []


def test_replay_call_override_transpose_and_inplace_mutation():
    rr = RouterReplay()
    rr.set_router_replay_action(RouterReplayAction.REPLAY_FORWARD)
    logits = torch.randn(2, 4)

    with pytest.raises(ValueError, match="duplicate expert IDs"):
        with RouterReplay.replay_indices_for_call(rr, torch.tensor([[1, 1], [0, 2]])):
            pass
    assert rr.call_topk_idx is None

    # A transposed view of valid rows becomes invalid and must not reuse the base entry.
    target = torch.tensor([[0, 1], [0, 1]], dtype=torch.long)
    rr.set_target_indices(target)
    with pytest.raises(ValueError, match="duplicate expert IDs"):
        with RouterReplay.replay_indices_for_call(rr, target.t()):
            pass

    # In-place mutation after set_target_indices is caught on forward and backward (without pop).
    target[0, 1] = 0
    with pytest.raises(ValueError, match="duplicate expert IDs"):
        rr.get_replay_topk(logits, 2)
    rr.set_router_replay_action(RouterReplayAction.REPLAY_BACKWARD)
    with pytest.raises(ValueError, match="duplicate expert IDs"):
        rr.get_replay_topk(logits, 2)
    assert len(rr.replay_backward_list) == 1
    with pytest.raises(ValueError, match="duplicate expert IDs"):
        ChunkedRouterReplay(rr, [1, 1])
    assert len(rr.replay_backward_list) == 1


def test_inference_mode_tensor_replayed_and_revalidated():
    rr = RouterReplay()
    rr.set_router_replay_action(RouterReplayAction.REPLAY_FORWARD)
    scores = torch.tensor([[0.1, 0.9, 0.2]])
    with torch.inference_mode():
        target = torch.tensor([[0, 2]], dtype=torch.long)
    rr.set_target_indices(target)
    with torch.no_grad():
        probs, idx = rr.get_replay_topk(scores, 2)
    assert torch.equal(idx, target)
    torch.testing.assert_close(probs, scores.gather(1, target))

    with torch.inference_mode():
        target[0, 1] = 0
        with pytest.raises(ValueError, match="duplicate expert IDs"):
            rr.get_replay_topk(scores, 2)


@pytest.mark.parametrize("pad_tokens", [0, 2])
def test_chunked_sliced_target_validated_once(monkeypatch, pad_tokens):
    calls = 0
    orig = RouterReplay.validate_replay_indices

    def _counting_validate(topk_indices):
        nonlocal calls
        calls += 1
        return orig(topk_indices)

    monkeypatch.setattr(RouterReplay, "validate_replay_indices", staticmethod(_counting_validate))
    rr = RouterReplay()
    rr.set_router_replay_action(RouterReplayAction.REPLAY_FORWARD)
    backing = torch.tensor([[[0, 1], [2, 3]]] * 6, dtype=torch.long)
    target = backing[:, 1, :]  # Non-contiguous slice of a 3D tensor.
    rr.set_target_indices(target)
    assert calls == 1

    chunk_tokens = [2, 2, 2] if pad_tokens == 0 else [2, 2, 2, 2]
    replay = ChunkedRouterReplay(rr, chunk_tokens, pad_tokens=pad_tokens)
    for i, n in enumerate(chunk_tokens):
        chunk = replay.chunk_indices(i)
        with RouterReplay.replay_indices_for_call(rr, chunk):
            rr.get_replay_topk(torch.randn(n, 4), 2)
    rr.set_router_replay_action(RouterReplayAction.REPLAY_BACKWARD)
    bwd_replay = ChunkedRouterReplay(rr, chunk_tokens, pad_tokens=pad_tokens)
    for i, n in enumerate(chunk_tokens):
        chunk = bwd_replay.chunk_indices(i)
        with RouterReplay.replay_indices_for_call(rr, chunk):
            rr.get_replay_topk(torch.randn(n, 4), 2)
    assert calls == 1


def test_cuda_graph_capture_skips_validation_without_caching(monkeypatch):
    rr = RouterReplay()
    rr.set_router_replay_action(RouterReplayAction.REPLAY_FORWARD)
    dup = torch.tensor([[1, 1]], dtype=torch.long)
    monkeypatch.setattr(rr_module, "_is_capturing", lambda _t: True)
    rr.set_target_indices(dup)
    monkeypatch.setattr(rr_module, "_is_capturing", lambda _t: False)
    with pytest.raises(ValueError, match="duplicate expert IDs"):
        rr.get_replay_topk(torch.randn(1, 4), 2)


def test_validation_cache_evicts_collected_tensors():
    rr = RouterReplay()
    t = torch.tensor([[0, 1]], dtype=torch.long)
    rr._ensure_validated(t)
    assert len(rr._validated_tensor_versions) == 1
    del t
    gc.collect()
    assert len(rr._validated_tensor_versions) == 0
