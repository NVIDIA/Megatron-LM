# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import pytest
import torch

from megatron.core.transformer.moe.moe_utils import apply_router_token_dropping


@pytest.mark.parametrize("pad_to_capacity", [False, True])
def test_position_policy_keeps_earliest_routes_per_expert(pad_to_capacity):
    # Alternate between two experts and leave the third empty to exercise capacity padding.
    routing_map = torch.zeros(64, 3, dtype=torch.bool)
    routing_map[::2, 0] = True
    routing_map[1::2, 1] = True
    routing_probs = routing_map.float()

    probs, final_map = apply_router_token_dropping(
        routing_probs,
        routing_map,
        router_topk=1,
        capacity_factor=0.75,
        drop_policy="position",
        pad_to_capacity=pad_to_capacity,
    )

    expected_map = routing_map.clone()
    expected_map[32:] = False
    torch.testing.assert_close(final_map & routing_map, expected_map)
    torch.testing.assert_close(probs, expected_map.float())
    assert final_map.sum(dim=0).tolist() == [16, 16, 16 if pad_to_capacity else 0]


@pytest.mark.parametrize("pad_to_capacity", [False, True])
def test_position_policy_preserves_late_routes_over_padding(pad_to_capacity):
    # Expert 2 has fewer routes than capacity (16), all placed near the end of the batch.
    # All routed tokens must outrank unrouted padding tokens regardless of position.
    routing_map = torch.zeros(64, 3, dtype=torch.bool)
    routing_map[::2, 0] = True
    routing_map[1::2, 1] = True
    late_indices = [50, 54, 58, 62]
    routing_map[late_indices, 2] = True
    routing_probs = routing_map.float()

    probs, final_map = apply_router_token_dropping(
        routing_probs,
        routing_map,
        router_topk=1,
        capacity_factor=0.75,
        drop_policy="position",
        pad_to_capacity=pad_to_capacity,
    )

    assert final_map[late_indices, 2].all()
    torch.testing.assert_close(probs[:, 2], routing_probs[:, 2])
    assert final_map.sum(dim=0).tolist() == [16, 16, 16 if pad_to_capacity else len(late_indices)]
