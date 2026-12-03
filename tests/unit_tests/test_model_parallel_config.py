# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import sys

import pytest

from megatron.core.model_parallel_config import ModelParallelConfig
from megatron.training.arguments import parse_args, validate_args


def _te_cross_entropy_training_args(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['test_model_parallel_config.py'])
    args = parse_args()
    args.num_layers = 2
    args.hidden_size = 128
    args.num_attention_heads = 4
    args.max_position_embeddings = 1024
    args.seq_length = 1024
    args.micro_batch_size = 1
    # Let validate_args derive a global batch size that is valid for the
    # active data-parallel size in distributed unit-test jobs.
    args.train_iters = 1
    args.lr = 1e-4
    args.tokenizer_type = 'NullTokenizer'
    args.vocab_size = 1024
    args.cross_entropy_loss_fusion = True
    args.cross_entropy_fusion_impl = 'te'
    return args


def test_te_cross_entropy_loss_fusion_is_allowed_in_model_parallel_config():
    config = ModelParallelConfig(cross_entropy_loss_fusion=True, cross_entropy_fusion_impl='te')

    assert config.cross_entropy_loss_fusion
    assert config.cross_entropy_fusion_impl == 'te'


def test_native_cross_entropy_loss_fusion_is_allowed():
    config = ModelParallelConfig(cross_entropy_loss_fusion=True, cross_entropy_fusion_impl='native')

    assert config.cross_entropy_loss_fusion
    assert config.cross_entropy_fusion_impl == 'native'


def test_te_cross_entropy_loss_fusion_is_allowed_by_training_args(monkeypatch):
    args = _te_cross_entropy_training_args(monkeypatch)
    monkeypatch.setattr(
        'megatron.training.arguments.is_te_cross_entropy_supported', lambda: True
    )  # FlagScale Modify

    validated_args = validate_args(args)

    assert validated_args.cross_entropy_loss_fusion
    assert validated_args.cross_entropy_fusion_impl == 'te'


######## FlagScale Begin ########
def test_te_cross_entropy_loss_fusion_rejects_unfixed_te(monkeypatch):
    args = _te_cross_entropy_training_args(monkeypatch)
    monkeypatch.setattr('megatron.training.arguments.is_te_cross_entropy_supported', lambda: False)

    with pytest.raises(AssertionError, match="requires TE >= 2.19.0 or a backport"):
        validate_args(args)


######## FlagScale End ########
