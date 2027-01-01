# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The inference CLI maps standalone model keys to their checkpoint namespace."""

from argparse import ArgumentParser

import pytest
import torch

from megatron.core.dist_checkpointing.mapping import ShardedTensor
from megatron.inference.utils import (
    _checkpoint_tensor_keys,
    _get_checkpoint_model_modifier,
    add_inference_args,
)


def _load_template(argv):
    args = add_inference_args(ArgumentParser()).parse_args(argv)
    requested = []
    modifier = _get_checkpoint_model_modifier(args, requested)
    template = {"weight": ShardedTensor.from_rank_offsets("decoder.weight", torch.zeros(4))}
    if modifier is None:
        assert args.checkpoint_model_prefix == ""
        assert requested == []
    else:
        modifier(template)
        assert requested[0] is template
    return template


@pytest.mark.parametrize("prefix", ["", "language_model."])
def test_checkpoint_model_prefix_selects_storage_key(prefix):
    template = _load_template(["--checkpoint-model-prefix", prefix] if prefix else [])
    storage_key = prefix + "decoder.weight"
    assert list(_checkpoint_tensor_keys(template)) == [storage_key]
    assert template["weight"].key == storage_key


def test_wrong_prefix_does_not_fall_back_to_unprefixed_keys():
    template = _load_template(["--checkpoint-model-prefix", "other."])
    assert list(_checkpoint_tensor_keys(template)) == ["other.decoder.weight"]
