# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Checkpointing a chained optimizer that holds an empty DistributedOptimizer stub.

With frozen sub-models (expert-only LoRA, for instance) a rank can own a ``DistributedOptimizer``
with no inner optimizer. It is a stub, and every other method already returns early for it, so
checkpoint save and restore must as well. None of this needs a GPU or a process group.
"""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.dist_checkpointing import ShardedTensor
from megatron.core.dist_checkpointing.dict_utils import extract_matching_values
from megatron.core.dist_checkpointing.mapping import ShardedBase
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.optimizer.optimizer import ChainedOptimizer

_METADATA = {'distrib_optim_sharding_type': 'fully_sharded_model_space'}


def _stub_distributed_optimizer():
    # __init__ allocates CUDA tensors, so build the stub directly with the state it would set.
    stub = DistributedOptimizer.__new__(DistributedOptimizer)
    stub.optimizer = None
    stub.is_stub_optimizer = True
    stub.config = None
    stub.grad_scaler = None
    stub.ddp_config = SimpleNamespace(use_megatron_fsdp=False)
    stub._checkpoint_version_for_load = None
    return stub


class _Member:
    """A non-empty chain member that saves one sharded tensor."""

    is_stub_optimizer = False
    config = None
    param_groups = []

    def __init__(self):
        self.loaded = None

    def state_dict(self):
        return {'weight': torch.arange(4.0)}

    def sharded_state_dict(self, model_sharded_state_dict, is_loading=False, **kwargs):
        return {'weight': ShardedTensor.from_rank_offsets('weight', torch.arange(4.0), (0, 0, 1))}

    def load_state_dict(self, state_dict):
        self.loaded = state_dict


def test_stub_has_empty_state_dict():
    assert _stub_distributed_optimizer().state_dict() == {}


@pytest.mark.parametrize('is_loading', [False, True])
def test_stub_has_empty_sharded_state_dict(is_loading):
    stub = _stub_distributed_optimizer()

    assert stub.sharded_state_dict({}, is_loading=is_loading, metadata=_METADATA) == {}


def test_stub_load_state_dict_is_a_noop():
    _stub_distributed_optimizer().load_state_dict({})


def test_chain_with_stub_keeps_member_indices_in_sharded_state_dict():
    chain = ChainedOptimizer([_stub_distributed_optimizer(), _Member()])

    sharded = chain.sharded_state_dict({}, metadata=_METADATA)

    assert sharded[0] == {}
    assert sharded[1]['weight'].key == 'chained_1.weight'


def test_chain_with_stub_round_trips_through_the_checkpoint_split():
    """The empty entry survives the sharded/common split, so the chain still sees every member."""
    member = _Member()
    chain = ChainedOptimizer([_stub_distributed_optimizer(), member])
    template = chain.sharded_state_dict({}, is_loading=True, metadata=_METADATA)

    sharded, common = extract_matching_values(template, lambda v: isinstance(v, ShardedBase))
    assert common == {0: {}}

    chain.load_state_dict({0: common[0], 1: {'weight': torch.arange(4.0)}})

    assert torch.equal(member.loaded['weight'], torch.arange(4.0))


def test_chain_state_dict_with_stub():
    chain = ChainedOptimizer([_stub_distributed_optimizer(), _Member()])

    state = chain.state_dict()

    assert state[0] == {}
    assert torch.equal(state[1]['weight'], torch.arange(4.0))
