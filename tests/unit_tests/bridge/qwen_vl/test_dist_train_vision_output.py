# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit tests for the vision-to-language feature hand-off of Qwen3-VL dist train."""

from types import SimpleNamespace

import pytest
import torch

from megatron.bridge.models.qwen.qwen3.modeling.model import Qwen3VLModel
from megatron.bridge.models.qwen.qwen3.modeling.utils import pack_dist_train_vision_module_output

NUM_TOKENS = 3
HIDDEN_SIZE = 4
NUM_DEEPSTACK = 3


def _features(rank: int) -> list[torch.Tensor]:
    """Final embeddings and deepstack features filled with ``10 * rank + feature index``."""
    return [
        torch.full((NUM_TOKENS, HIDDEN_SIZE), float(10 * rank + index))
        for index in range(NUM_DEEPSTACK + 1)
    ]


@pytest.mark.parametrize("num_vision_ranks", [1, 2])
def test_language_side_recovers_each_vision_feature(num_vision_ranks: int) -> None:
    per_rank = [_features(rank) for rank in range(num_vision_ranks)]
    # The bridge communicator concatenates fan-in tensors along the batch dimension (dim 0).
    received = torch.cat(
        [
            pack_dist_train_vision_module_output(features[0], features[1:])["vision_module"]
            for features in per_rank
        ],
        dim=0,
    )
    model = SimpleNamespace(
        vision_transformer_config=SimpleNamespace(
            deepstack_visual_indexes=list(range(NUM_DEEPSTACK))
        )
    )

    Qwen3VLModel.set_dist_train_input_tensors(model, [{"vision_module": received}])

    actual = [model.vision_embeds, *model.deepstack_feature_lists]
    expected = [torch.cat(features) for features in zip(*per_rank)]
    assert len(actual) == len(expected)
    for actual_feature, expected_feature in zip(actual, expected):
        torch.testing.assert_close(actual_feature, expected_feature)
