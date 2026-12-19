# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""CPU/Gloo regressions for ordinary optimizer fragments in logical model coordinates."""

from dataclasses import replace

import pytest
import torch
import torch.distributed as dist

from megatron.core import dist_checkpointing
from megatron.core.dist_checkpointing import ShardedTensor
from megatron.core.dist_checkpointing.optimizer import make_sharded_optimizer_fragment

pytestmark = pytest.mark.internal


@pytest.mark.parametrize(
    "shape,prepend_axes,start,stop",
    [
        ((), 0, 0, 1),
        ((), 2, 0, 1),
        ((7,), 0, 1, 6),
        ((4, 3), 2, 12, 12),
        ((4, 3), 0, 0, 12),
        ((4, 3), 0, 1, 11),
        ((2, 3, 4), 2, 5, 19),
        ((2, 2, 3, 4), 2, 1, 47),
    ],
)
def test_optimizer_fragments_preserve_coordinates_and_state(shape, prepend_axes, start, stop):
    """Independent tensor indexing checks every emitted rectangle and its global position."""
    values = torch.arange(torch.Size(shape).numel(), dtype=torch.float64).reshape(shape) + 5000
    offsets = tuple((axis, axis + 1, axis + 3) for axis in range(prepend_axes))
    if shape:
        offsets += ((prepend_axes, 1, 2),)
    model = ShardedTensor.from_rank_offsets(
        'weight', values.float(), *offsets, prepend_axis_num=prepend_axes, replica_id=(0, 0, 3)
    )
    expected = values.flatten()[start:stop]
    state = torch.nn.Parameter(expected.clone())
    factory = make_sharded_optimizer_fragment(
        model, state, 'optimizer.state.exp_avg', slice(start, stop), replica_id=(0, 0, 0)
    )
    factory = replace(factory, key='model_0.' + factory.key)
    parts = factory.build()
    assert ('chunks' in parts) == (start < stop)
    logical = values.reshape((1,) * prepend_axes + shape)
    chunks = {}
    for i, part in parts.get('chunks', {}).items():
        assert part.key == factory.key
        assert part.dtype == state.dtype
        assert part.replica_id == (0, 0, 0)
        assert part.global_shape == model.global_shape
        assert part.global_offset[:prepend_axes] == model.global_offset[:prepend_axes]
        assert part.flattened_range is None
        assert not part.data.requires_grad
        index = tuple(
            slice(pos - base, pos - base + size)
            for pos, base, size in zip(part.global_offset, model.global_offset, part.local_shape)
        )
        torch.testing.assert_close(part.data, logical[index], rtol=0, atol=0)
        chunks[i] = part.data.clone()
    state.detach().fill_(-1)
    restored = factory.merge_fn({'layout': parts['layout'].unwrap(), 'chunks': chunks})
    assert restored.is_set_to(state)
    torch.testing.assert_close(restored, expected, rtol=0, atol=0)
    assert state.requires_grad and state.grad is None


@pytest.mark.parametrize(
    'fragment', [slice(None, 3), slice(-1, 3), slice(4, 3), slice(0, 13), slice(0, 12, 2)]
)
def test_optimizer_fragments_reject_invalid_ranges(fragment):
    model = ShardedTensor.from_rank_offsets('weight', torch.zeros(4, 3))
    with pytest.raises(ValueError, match='Invalid optimizer fragment'):
        make_sharded_optimizer_fragment(model, torch.zeros(3), 'state', fragment).build()


def test_optimizer_fragment_checks_size_on_build_and_merge():
    model = ShardedTensor.from_rank_offsets('weight', torch.zeros(4, 3))
    factory = make_sharded_optimizer_fragment(model, torch.zeros(3), 'state', slice(0, 4))
    with pytest.raises(ValueError, match='data size does not match'):
        factory.build()
    parts = replace(factory, data=torch.ones(4)).build()
    with pytest.raises(ValueError, match='missing logical fragment data'):
        factory.merge_fn({'layout': parts['layout'].unwrap()})


@pytest.mark.parametrize("experts", [False, True], ids=["empty_dp_shards", "expert_axis"])
def test_optimizer_fragments_dcp_reshards(cpu_checkpoint_dir, experts):
    """Restore both a dense tensor and reverse-rank fragments, including empty DP shards."""
    rank, world = dist.get_rank(), dist.get_world_size()
    shape = (2, 3, 5, 4) if experts else (2, 3)
    reference = torch.arange(torch.Size(shape).numel(), dtype=torch.float64).reshape(shape) + 5000

    def fragment(tensor, owner, *offsets, loading=False):
        size = tensor.numel()
        span = slice(owner * size // world, (owner + 1) * size // world)
        model = ShardedTensor.from_rank_offsets(
            "weight", tensor.float(), *offsets, prepend_axis_num=len(offsets)
        )
        data = tensor.flatten()[span]
        state = torch.zeros_like(data) if loading else data.clone()
        return make_sharded_optimizer_fragment(model, state, "optimizer.state.exp_avg", span), data

    if experts:
        source = [fragment(t, rank, (0, i, len(reference)))[0] for i, t in enumerate(reference)]
    else:
        source, _ = fragment(reference, rank)
    dist_checkpointing.save({"state": source}, cpu_checkpoint_dir)
    target = ShardedTensor.from_rank_offsets(
        "optimizer.state.exp_avg.weight", torch.zeros_like(reference), replica_id=(0, 0, rank)
    )
    dense = dist_checkpointing.load({"state": target}, cpu_checkpoint_dir)
    torch.testing.assert_close(dense["state"], reference, rtol=0, atol=0)
    request, expected = fragment(reference, world - 1 - rank, loading=True)
    loaded = dist_checkpointing.load({"state": request}, cpu_checkpoint_dir)
    assert loaded["state"].is_set_to(request.data)
    torch.testing.assert_close(loaded["state"], expected, rtol=0, atol=0)


@pytest.mark.parametrize("use_factory", [False, True])
def test_distributed_optimizer_retargets_hybrid_fragments(use_factory):
    from types import SimpleNamespace

    from megatron.core.dist_checkpointing.gpt_checkpoint_interop import (
        gpt_compatible_layer_maps,
        retarget_sharded_state_dict_to_gpt_checkpoint,
    )
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer

    parameter = torch.nn.Parameter(torch.arange(12, dtype=torch.float32).reshape(4, 3))
    moment = torch.arange(7, dtype=torch.float32) + 100
    span = SimpleNamespace(start=3, end=10)
    master = moment + 10
    owner = SimpleNamespace(
        distributed_optimizer_instance_id=0,
        gbuf_ranges=[{torch.float32: [{'param_map': {parameter: {'param': span}}}]}],
        _get_main_param_and_optimizer_states=lambda _: {'param': master, 'exp_avg': moment},
    )
    model = ShardedTensor.from_rank_offsets('weight', parameter, replica_id=(0, 0, 3))
    if use_factory:
        model = make_sharded_optimizer_fragment(model, parameter, 'decoder.layers.2', slice(0, 12))
    else:
        model.key = 'decoder.layers.2.weight'
    sharded = DistributedOptimizer.sharded_param_state_fs_model_space(owner, {'weight': model})
    retarget_sharded_state_dict_to_gpt_checkpoint(sharded, gpt_compatible_layer_maps("*-*-"))
    for key, expected in [('exp_avg', moment), ('fp32_param', master)]:
        factory = sharded[0][key]
        assert factory.data is expected and factory.flattened_range == slice(3, 10)
        for chunk in factory.build()['chunks'].values():
            chunk.validate_metadata_integrity()
            assert chunk.key == f'optimizer.state.{key}.decoder.layers.weight'
            assert chunk.global_shape == (2, 4, 3) and chunk.global_offset[0] == 1
            assert chunk.replica_id == (0, 0, 0)
            assert not chunk.has_regular_grid
