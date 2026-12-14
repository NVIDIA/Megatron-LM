# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import pytest

from megatron.core.inference.sampling_params import SamplingParams


@pytest.mark.parametrize("ids", [[True], [-1], [1.5], "123"])
def test_invalid_stop_ids_rejected_on_update_and_deserialization(ids):
    with pytest.raises(ValueError, match="stop_token_ids"):
        SamplingParams.deserialize({"stop_token_ids": ids})
    with pytest.raises(ValueError, match="stop_token_ids"):
        SamplingParams().add_attributes({"stop_token_ids": ids})


def test_deserialized_stop_ids_match_constructor():
    ids = [4, 0, 4, 2]
    restored = SamplingParams.deserialize({"stop_token_ids": ids})
    assert restored.stop_token_ids == SamplingParams(stop_token_ids=ids).stop_token_ids
    assert ids == [4, 0, 4, 2]
