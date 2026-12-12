# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
import pytest
import torch

from megatron.core.transformer.moe.moe_utils import topk_routing_with_score_function
from megatron.core.transformer.moe.router_replay import RouterReplay, RouterReplayAction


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


def test_duplicate_expert_ids_rejected_in_set_target_indices():
    """Regression test for #10436: reject [[1, 1]] while preserving valid [[0, 1]]."""
    rr = RouterReplay()
    rr.set_router_replay_action(RouterReplayAction.REPLAY_FORWARD)

    valid = torch.tensor([[0, 1]], dtype=torch.long)
    rr.set_target_indices(valid)
    logits = torch.randn(1, 4)
    probs, routing_map = topk_routing_with_score_function(
        logits=logits, topk=2, use_pre_softmax=False, router_replay=rr, score_function="softmax"
    )
    assert routing_map.sum(dim=1).eq(2).all()
    assert probs.shape == (1, 4)

    # Duplicate row must raise ValueError without mutating previously stored state.
    dup = torch.tensor([[1, 1]], dtype=torch.long)
    with pytest.raises(ValueError, match=r"duplicate expert IDs.*row 0: \[1, 1\]"):
        rr.set_target_indices(dup)
    assert rr.target_topk_idx is valid
    assert len(rr.replay_backward_list) == 1 and rr.replay_backward_list[0] is valid


def test_duplicate_expert_ids_topk_gt_2_and_3d_and_edge_shapes():
    """Validate non-adjacent duplicates (topk > 2), 3D looped targets, and trivial shapes."""
    rr = RouterReplay()

    # Non-adjacent duplicate for topk=4.
    with pytest.raises(ValueError, match=r"duplicate expert IDs.*row 1: \[0, 2, 3, 2\]"):
        rr.set_target_indices(torch.tensor([[0, 1, 2, 3], [0, 2, 3, 2]], dtype=torch.long))

    # 3D looped replay target [runs, tokens, topk] (e.g. looped MoE layers).
    valid_3d = torch.tensor([[[0, 1], [2, 3]], [[1, 3], [0, 2]]], dtype=torch.long)
    rr.set_target_indices(valid_3d)
    assert rr.target_topk_idx is valid_3d

    dup_3d = torch.tensor([[[0, 1], [2, 3]], [[1, 3], [2, 2]]], dtype=torch.long)
    with pytest.raises(ValueError, match=r"duplicate expert IDs.*row \(1, 1\): \[2, 2\]"):
        rr.set_target_indices(dup_3d)

    # topk=1 and empty [0, topk] are valid and have no duplicates.
    rr.set_target_indices(torch.tensor([[0], [3]], dtype=torch.long))
    rr.set_target_indices(torch.empty((0, 2), dtype=torch.long))


def test_set_replay_data_validation_is_atomic_across_layers():
    """An invalid layer tensor in set_replay_data must not leave earlier layers mutated."""
    r1 = RouterReplay()
    r2 = RouterReplay()
    good = torch.tensor([[0, 1]], dtype=torch.long)
    bad = torch.tensor([[1, 1]], dtype=torch.long)

    with pytest.raises(ValueError, match="duplicate expert IDs"):
        RouterReplay.set_replay_data([good, bad])

    assert r1.target_topk_idx is None
    assert r2.target_topk_idx is None
    assert r1.replay_backward_list == []
    assert r2.replay_backward_list == []


def test_validate_replay_indices_with_replay_mask_allows_unmasked_placeholders():
    """Rows delegated to native routing (replay_mask == False) may hold placeholder IDs."""
    # Row 1 has placeholder [-1, -1] (or [0, 0]) and is not replayed -> allowed.
    indices = torch.tensor([[0, 1], [-1, -1], [2, 3]], dtype=torch.long)
    mask = torch.tensor([True, False, True], dtype=torch.bool)
    RouterReplay.validate_replay_indices(indices, replay_mask=mask)

    # Replayed row with duplicate IDs -> rejected even when another row is unmasked.
    bad_indices = torch.tensor([[1, 1], [-1, -1], [2, 3]], dtype=torch.long)
    with pytest.raises(ValueError, match=r"duplicate expert IDs.*row 0: \[1, 1\]"):
        RouterReplay.validate_replay_indices(bad_indices, replay_mask=mask)

    # Mismatched replay_mask shape -> rejected clearly.
    with pytest.raises(ValueError, match="replay_mask shape"):
        RouterReplay.validate_replay_indices(indices, replay_mask=torch.tensor([True, False]))


def test_duplicate_expert_ids_rejected_via_call_override_and_inplace_mutation():
    """Catch duplicates supplied via replay_indices_for_call or in-place mutation after setter."""
    rr = RouterReplay()
    rr.set_router_replay_action(RouterReplayAction.REPLAY_FORWARD)
    logits = torch.randn(1, 4)

    # 1) External replay_indices_for_call with duplicate row fails before routing.
    dup = torch.tensor([[1, 1]], dtype=torch.long)
    with pytest.raises(ValueError, match="duplicate expert IDs"):
        with RouterReplay.replay_indices_for_call(rr, dup):
            pass
    assert rr.call_topk_idx is None

    # 2) Valid tensor mutated in-place after set_target_indices is caught before gather/scatter.
    target = torch.tensor([[0, 1]], dtype=torch.long)
    rr.set_target_indices(target)
    target[0, 0] = 1  # Now [[1, 1]]; increments target._version.
    with pytest.raises(ValueError, match="duplicate expert IDs"):
        topk_routing_with_score_function(
            logits=logits, topk=2, use_pre_softmax=False, router_replay=rr, score_function="softmax"
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for MoE EP test.")
@pytest.mark.parametrize("permute_fusion", [False, True])
def test_distributed_ep_alltoall_router_replay_valid_vs_duplicate(permute_fusion):
    """Verify dropless all-to-all rejects [[1, 1]] before collectives and passes [[0, 1]]."""
    from megatron.core.models.gpt.moe_module_specs import get_moe_module_spec
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.transformer_config import TransformerConfig
    from tests.unit_tests.test_utilities import Utils

    world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
    ep_size = world_size
    num_experts = max(4, ep_size)

    Utils.initialize_model_parallel(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        expert_model_parallel_size=ep_size,
    )
    model_parallel_cuda_manual_seed(42)
    RouterReplay.clear_global_router_replay_instances()
    try:
        cfg = TransformerConfig(
            num_layers=1,
            hidden_size=64,
            ffn_hidden_size=128,
            num_attention_heads=4,
            num_moe_experts=num_experts,
            moe_router_topk=2,
            moe_router_load_balancing_type="none",
            moe_token_dispatcher_type="alltoall",
            moe_grouped_gemm=False,
            moe_permute_fusion=permute_fusion,
            moe_enable_routing_replay=True,
            expert_model_parallel_size=ep_size,
            bf16=True,
            use_cpu_initialization=True,
        )
        moe = (
            get_moe_module_spec(use_te=True, num_experts=num_experts, moe_grouped_gemm=False)(
                config=cfg, pg_collection=ProcessGroupCollection.use_mpu_process_groups()
            )
            .bfloat16()
            .cuda()
        )
        rr = moe.router.router_replay
        rr.set_router_replay_action(RouterReplayAction.REPLAY_FORWARD)
        x = torch.randn(1, 1, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)

        # Duplicate route [[1, 1]] is rejected cleanly at the replay boundary before any collective.
        dup = torch.tensor([[1, 1]], dtype=torch.long, device="cuda")
        with pytest.raises(ValueError, match=r"duplicate expert IDs.*row 0: \[1, 1\]"):
            rr.set_target_indices(dup)
        with pytest.raises(ValueError, match=r"duplicate expert IDs.*row 0: \[1, 1\]"):
            moe(x, replay_topk_idx=dup)

        # Valid unique route [[0, 1]] executes forward and backward cleanly across all EP ranks.
        valid = torch.tensor([[0, 1]], dtype=torch.long, device="cuda")
        rr.set_target_indices(valid)
        out, _ = moe(x)
        assert out.shape == (1, 1, 64)
        assert torch.isfinite(out).all()
        out.float().sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
    finally:
        RouterReplay.clear_global_router_replay_instances()
        Utils.destroy_model_parallel()
