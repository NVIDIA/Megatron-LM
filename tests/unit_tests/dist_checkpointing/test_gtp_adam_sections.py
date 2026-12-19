# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Adam section layouts, PP identity and actual cross-topology DCP restoration."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from megatron.core import dist_checkpointing
from megatron.core.dist_checkpointing import ShardedTensor
from megatron.core.dist_checkpointing.dict_utils import dict_list_map_outplace
from megatron.core.dist_checkpointing.mapping import LocalNonpersistentObject
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.ssm.gated_delta_product import _gtp_split_tensor_factory
from megatron.core.ssm.utils import _split_tensor_factory

pytestmark = pytest.mark.internal
_SECTIONS = [4, 6]
_NAMES = ['query', 'value']
_WIDTH = 3


def _model(gtp_size, gtp_rank, *, stage=0, dp_rank=0, prepend=False):
    rows = sum(_SECTIONS)
    local_rows = (rows + gtp_size - 1) // gtp_size
    logical = torch.arange(rows * _WIDTH, dtype=torch.float32).reshape(rows, _WIDTH) + stage * 1000
    physical = torch.nn.functional.pad(logical, (0, 0, 0, local_rows * gtp_size - rows))
    parameter = torch.nn.Parameter(physical.chunk(gtp_size)[gtp_rank].clone())
    prefix = (
        'decoder.layers.in_proj.weight' if prepend else f'decoder.layers.{stage}.in_proj.weight'
    )
    offsets = ((0, stage, 2),) if prepend else ()
    source = ShardedTensor.from_rank_offsets(
        prefix,
        parameter,
        *offsets,
        (len(offsets), gtp_rank, gtp_size),
        prepend_axis_num=len(offsets),
        replica_id=(0, 0, dp_rank),
    )
    source.gtp_pad_length = local_rows * gtp_size - rows
    factory = (
        _gtp_split_tensor_factory(source, _SECTIONS, _NAMES, gtp_rank, 0, 1)
        if gtp_size > 1
        else _split_tensor_factory(source, _SECTIONS, _NAMES, 0)
    )
    return parameter, factory, logical


def _optimizer_state(parameter, factory, mode, fragment, *, loading=False, metadata=None):
    """Use distinct Adam slots and never seed a load template with the saved values."""
    flat = parameter.detach().flatten()
    states = {
        key: torch.full_like(flat, float("nan")) if loading else flat + 5000 + index * 100
        for index, key in enumerate(('param', 'exp_avg', 'exp_avg_sq'))
    }
    start, stop = (0, parameter.numel()) if fragment is None else fragment
    owner = DistributedOptimizer.__new__(DistributedOptimizer)
    owner.distributed_optimizer_instance_id = 0
    owner.ddp_config = SimpleNamespace(use_megatron_fsdp=False)
    owner.buffers = [
        SimpleNamespace(buckets=[None], param_index_map={parameter: (0, parameter.numel(), 0)})
    ]
    span = SimpleNamespace(start=start, end=stop)
    owner.gbuf_ranges = [{torch.float32: [{'param_map': {parameter: {'param': span}}}]}]
    owner.get_parameter_state_dp_zero = lambda **kw: {0: {torch.float32: states}}
    owner._get_main_param_and_optimizer_states = lambda param: {
        key: data[start:stop] for key, data in states.items()
    }
    owner.state_dict = dict
    owner.load_state_dict = lambda state: None
    if metadata is None:
        metadata = {"gtp_adam_semantic_sections": True} if loading else {}
    metadata = dict(metadata, distrib_optim_sharding_type=mode, checkpoint_version=3.1)
    return owner.sharded_state_dict({"weight": factory}, is_loading=loading, metadata=metadata)[
        "param_state"
    ]


def _dp_fragment(parameter, mode, rank, size):
    if mode == "fully_reshardable":
        return None
    count = parameter.numel()
    return rank * count // size, (rank + 1) * count // size


def _assert_adam_shard(state, mode, logical, rows, shard, fragment):
    """Slice independently from logical values. The writer adds 5000 before zero padding."""
    master = "param" if mode == "fully_reshardable" else "fp32_param"
    for slot, name in enumerate((master, "exp_avg", "exp_avg_sq")):
        expected = logical[shard * rows : (shard + 1) * rows] + 5000 + slot * 100
        expected = torch.nn.functional.pad(expected, (0, 0, 0, rows - len(expected))).flatten()
        if fragment is not None:
            expected = expected[slice(*fragment)]
        torch.testing.assert_close(state[name].flatten(), expected, rtol=0, atol=0)


def _restore(entry, parts):
    """Snapshot independent chunks, then invalidate the destination before merging."""
    loaded = dict_list_map_outplace(
        lambda x: x.unwrap() if isinstance(x, LocalNonpersistentObject) else x.data.clone(), parts
    )
    entry.data.detach().fill_(float("nan"))
    return entry.merge_fn(loaded)


def test_without_data_releases_optimizer_sources():
    _, factory, _ = _model(2, 1)
    empty = factory.without_data()
    assert empty.data is None and empty.optimizer_factory.data is None
    assert empty.optimizer_legacy_shard.data is None


@pytest.mark.parametrize('mode', ['fully_reshardable', 'fully_sharded_model_space'])
@pytest.mark.parametrize(
    'source_gtp,target_gtp,prepend', [(1, 2, False), (2, 1, True), (2, 4, True), (4, 2, False)]
)
def test_adam_sections_dcp_cross_topology(
    cpu_checkpoint_dir, mode, source_gtp, target_gtp, prepend
):
    """Read actual master/moments into independent target layouts on two PP stages."""
    rank, world = dist.get_rank(), dist.get_world_size()
    assert world >= 8 and world % 8 == 0, 'Run on eight ranks'

    def request(gtp_size, loading):
        dp, shard = divmod(rank // 2, gtp_size)
        parameter, factory, logical = _model(
            gtp_size, shard, stage=rank % 2, dp_rank=dp, prepend=prepend
        )
        factory = replace(factory, key="model_0." + factory.key)
        fragment = _dp_fragment(parameter, mode, dp, world // (2 * gtp_size))
        state = _optimizer_state(parameter, factory, mode, fragment, loading=loading)
        for slot, entry in state[0].items():
            prefix = f"optimizer.state.{slot}.{factory.key}"
            for part in entry.build().get("chunks", {}).values():
                assert part.key in (f"{prefix}.query", f"{prefix}.value")
                assert part.flattened_range is None
                if prepend:
                    assert part.global_offset[0] == rank % 2
        return state, (logical, parameter.shape[0], shard, fragment)

    source, _ = request(source_gtp, loading=False)
    dist_checkpointing.save({"optimizer": source}, cpu_checkpoint_dir)
    target, expected = request(target_gtp, loading=True)
    loaded = dist_checkpointing.load({"optimizer": target}, cpu_checkpoint_dir)["optimizer"][0]
    _assert_adam_shard(loaded, mode, *expected)


@pytest.mark.parametrize('fragment', [None, slice(1, 17)])
def test_gathered_model_factory_binds_the_physical_adam_shard(fragment):
    """Mamba-like gathered model data must not supply optimizer values or identity."""
    from unittest.mock import patch

    logical = torch.arange(30, dtype=torch.float32).reshape(10, 3)
    physical = torch.nn.functional.pad(logical, (0, 0, 0, 2))[6:].clone()
    parameter = torch.nn.Parameter(physical)
    source = ShardedTensor.from_rank_offsets('in_proj.weight', parameter, (0, 1, 2))
    gathered = ShardedTensor.from_rank_offsets('in_proj.weight', logical)
    factory = _split_tensor_factory(
        gathered, _SECTIONS, _NAMES, 0, optimizer_source=source, shard_offset=18
    )
    companion = factory.for_optimizer()
    assert companion.data is parameter and factory.data is not parameter
    data = parameter.detach().flatten().double() + 5000
    expected = torch.nn.functional.pad(logical.double() + 5000, (0, 0, 0, 2))[6:].flatten()
    span = fragment or slice(None)
    entry = replace(companion, data=data[span], flattened_range=fragment)
    with patch.object(
        dist, 'all_gather_into_tensor', side_effect=AssertionError('optimizer collective')
    ):
        parts = entry.build()
        restored = _restore(entry, parts)
    torch.testing.assert_close(restored.flatten(), expected[span], rtol=0, atol=0)


@pytest.mark.parametrize('mode', ['fully_reshardable', 'fully_sharded_model_space'])
def test_legacy_wrapped_adam_checkpoint_dcp(cpu_checkpoint_dir, mode):
    """Independent old writer -> explicit legacy templates, on two numbered layers."""
    from megatron.training.checkpointing import (
        _configure_legacy_gtp_adam,
        _remap_legacy_gtp_adam_keys,
    )

    dp_rank, gtp_rank = divmod(dist.get_rank(), 2)
    source, templates, references = [], [], []
    for layer in (0, 1):
        parameter, factory, _ = _model(2, gtp_rank, stage=layer, dp_rank=dp_rank)
        reference = {}
        written = {}
        fragment = _dp_fragment(parameter, mode, dp_rank, dist.get_world_size() // 2)
        master = 'param' if fragment is None else 'fp32_param'
        for index, name in enumerate((master, 'exp_avg', 'exp_avg_sq')):
            value = parameter.detach().clone() + 5000 + index * 100
            reference[name] = value if fragment is None else value.flatten()[slice(*fragment)]
            written[name] = ShardedTensor.from_rank_offsets(
                f'optimizer.state.{name}.module.module.{factory.key}',
                value,
                (0, gtp_rank, 2),
                replica_id=(0, 0, dp_rank),
            )
        source.append(written)
        templates.append((parameter, factory, mode, fragment))
        references.append(reference)
    dist_checkpointing.save({"state": source}, cpu_checkpoint_dir)
    args = SimpleNamespace(
        gtp_weight_remat_size=2, tensor_model_parallel_size=1, pipeline_model_parallel_size=1
    )
    metadata = {"distrib_optim_sharding_type": mode}
    aliases = _configure_legacy_gtp_adam(None, args, metadata, str(cpu_checkpoint_dir), 1)
    targets = [_optimizer_state(*t, loading=True, metadata=metadata)[0] for t in templates]
    _remap_legacy_gtp_adam_keys({'state': targets}, aliases)
    loaded = dist_checkpointing.load({'state': targets}, cpu_checkpoint_dir)['state']
    torch.testing.assert_close(loaded, references, rtol=0, atol=0)


@pytest.mark.parametrize("tp", [2, 4])
def test_legacy_gtp_swiglu_preserves_sections(cpu_checkpoint_dir, tp):
    """Read the old gate-first layout when metadata flags a different, unsplit projection."""
    from megatron.core.transformer.mlp import apply_swiglu_sharded_factory

    dp, shard = divmod(dist.get_rank(), 2 * tp)
    parameter = torch.nn.Parameter(torch.arange(4.0).view(4, 1) + 4 * shard)
    parameter.gtp_remat_size = 2
    source = ShardedTensor.from_rank_offsets(
        "linear_fc1.weight", parameter, (0, shard, 2 * tp), replica_id=(0, 0, dp)
    )
    # At GTP2 each TP rank owns one gate shard and one up shard. The file groups gates first.
    tp_rank, half = divmod(shard, 2)
    expected = parameter.detach() + 100
    writer = ShardedTensor.from_rank_offsets(
        "optimizer.state.exp_avg.linear_fc1.weight",
        expected.clone(),
        (0, half * tp + tp_rank, 2 * tp),
        replica_id=source.replica_id,
    )
    dist_checkpointing.save({"slot": writer}, cpu_checkpoint_dir)
    factory = apply_swiglu_sharded_factory(source, (), False)
    metadata = {"legacy_gtp_adam_projections": {"in_proj.weight"}}
    state = _optimizer_state(
        parameter, factory, "fully_reshardable", None, loading=True, metadata=metadata
    )
    loaded = dist_checkpointing.load({"slot": state[0]["exp_avg"]}, cpu_checkpoint_dir)
    torch.testing.assert_close(loaded["slot"].view_as(expected), expected, rtol=0, atol=0)


@pytest.mark.parametrize('companion_first', [False, True])
@pytest.mark.parametrize('legacy', [False, True])
def test_source_bound_metadata_wins_over_raw_alias(companion_first, legacy):
    from megatron.core.optimizer.distrib_optimizer import _optimizer_checkpoint_metadata

    parameter, factory, _ = _model(4, 3)
    factory = replace(factory, key='model_0.' + factory.key, replica_id=(7, 8, 9))
    raw = replace(factory.optimizer_legacy_shard, key='unrelated.raw.alias')
    entries = [factory, raw] if companion_first else [raw, factory]
    mapped = _optimizer_checkpoint_metadata(
        dict(enumerate(entries)),
        is_loading=True,
        metadata={"legacy_gtp_adam_projections": {factory.key} if legacy else ()},
    )
    entry = mapped[id(parameter)]
    assert entry.key == factory.key
    assert entry.replica_id == (7, 0, 9)
    assert isinstance(entry, ShardedTensor) is legacy
    if legacy:
        assert entry.gtp_pad_length == 2


def _check_section_fragment(parameter, factory, fragment, suffixes):
    state = _optimizer_state(parameter, factory, "fully_sharded_model_space", fragment)[0]
    for slot, offset in (("fp32_param", 5000), ("exp_avg", 5100), ("exp_avg_sq", 5200)):
        entry = state[slot]
        parts = entry.build()
        chunks = parts["chunks"].values()
        assert all(part.flattened_range is None for part in chunks)
        assert {part.key for part in chunks} == {entry.key + suffix for suffix in suffixes}
        expected = parameter.detach().flatten()[slice(*fragment)] + offset
        torch.testing.assert_close(_restore(entry, parts), expected, rtol=0, atol=0)


def test_gdp_conv_adam_fragment():
    """Use GDP's actual conv1d factory, including a fragment crossing two boundaries."""
    from megatron.core.ssm import gated_delta_product as gdp

    parameter = torch.nn.Parameter(torch.arange(24.0).reshape(8, 1, 3))
    source = ShardedTensor.from_rank_offsets("conv1d.weight", parameter, replica_id=(0, 0, 0))
    factory = gdp._split_tensor_factory(source, [4, 2, 2], ["v", "k", "q"], 0)
    _check_section_fragment(parameter, factory, (7, 20), {".v", ".k", ".q"})


@pytest.mark.parametrize("gtp_size", [1, 2])
@pytest.mark.parametrize("singleton", [False, True])
def test_swiglu_adam_sections(gtp_size, singleton):
    from megatron.core.transformer.mlp import apply_swiglu_sharded_factory

    parameter = torch.nn.Parameter(torch.arange(12.0).reshape(4, 3))
    parameter.gtp_remat_size = gtp_size
    source = ShardedTensor.from_rank_offsets(
        "weight", parameter, (0, 0, gtp_size), replica_id=(0, 0, 1)
    )
    factory = apply_swiglu_sharded_factory(source, (), singleton)
    assert factory.for_optimizer().data is parameter
    # The slice crosses both halves locally. GTP rank zero owns only gate rows.
    expected = {"_w", "_v"} if gtp_size == 1 else {"_w"}
    _check_section_fragment(parameter, factory, (4, 11), expected if singleton else {""})


@pytest.mark.parametrize("parts", [[], [None]])
def test_invalid_sections_are_not_treated_as_padding(parts):
    from megatron.core.dist_checkpointing.optimizer import attach_optimizer_factory

    _, factory, _ = _model(2, 1)
    invalid = replace(factory, build_fn=lambda *args: parts)
    with pytest.raises(ValueError, match="section metadata"):
        attach_optimizer_factory(invalid, factory.optimizer_legacy_shard).for_optimizer().build()


def test_dispatch_rejects_missing_metadata_before_gather():
    parameter, _, _ = _model(2, 1)
    owner = SimpleNamespace(
        ddp_config=SimpleNamespace(use_megatron_fsdp=False),
        buffers=[SimpleNamespace(param_index_map={parameter: None})],
    )
    with pytest.raises(ValueError, match="source-bound model metadata"):
        DistributedOptimizer.sharded_state_dict(
            owner, {}, metadata={"distrib_optim_sharding_type": "fully_reshardable"}
        )
