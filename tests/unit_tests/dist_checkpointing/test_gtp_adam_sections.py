# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Adam section layouts, PP identity and actual cross-topology DCP restoration."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from megatron.core import dist_checkpointing
from megatron.core.dist_checkpointing import ShardedTensor
from megatron.core.dist_checkpointing.dict_utils import dict_list_map_outplace
from megatron.core.dist_checkpointing.mapping import LocalNonpersistentObject
from megatron.core.dist_checkpointing.optimizer import attach_optimizer_factory
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer, Range
from megatron.core.ssm.gated_delta_product import _gtp_split_tensor_factory, _split_tensor_factory

pytestmark = pytest.mark.internal
_SECTIONS = [4, 6]
_NAMES = ['query', 'value']
_SLOT_OFFSETS = {"param": 5000, "exp_avg": 5100, "exp_avg_sq": 5200}


def _model(gtp_size, gtp_rank, *, stage=0, dp_rank=0, prepend=False):
    rows = sum(_SECTIONS)
    padding = -rows % gtp_size
    logical = torch.arange(rows * 3, dtype=torch.float32).view(rows, 3) + stage * 1000
    physical = torch.nn.functional.pad(logical, (0, 0, 0, padding))
    parameter = torch.nn.Parameter(physical.chunk(gtp_size)[gtp_rank].clone())
    prefix = "decoder.layers." if prepend else f"decoder.layers.{stage}."
    offsets = ((0, stage, 2),) if prepend else ()
    source = ShardedTensor.from_rank_offsets(
        prefix + "in_proj.weight",
        parameter,
        *offsets,
        (len(offsets), gtp_rank, gtp_size),
        prepend_axis_num=len(offsets),
        replica_id=(0, 0, dp_rank),
    )
    source.gtp_pad_length = padding
    if gtp_size > 1:
        factory = _gtp_split_tensor_factory(source, _SECTIONS, _NAMES, gtp_rank, 0, 1)
    else:
        factory = _split_tensor_factory(source, _SECTIONS, _NAMES, 0)
    return parameter, factory, logical


def _optimizer_state(parameter, factory, mode, fragment, *, loading=False, metadata=None):
    """Use distinct Adam slots and never seed a load template with the saved values."""
    flat = parameter.detach().flatten()
    states = {
        key: torch.full_like(flat, float("nan")) if loading else flat + offset
        for key, offset in _SLOT_OFFSETS.items()
    }
    owner = DistributedOptimizer.__new__(DistributedOptimizer)
    owner.distributed_optimizer_instance_id = 0
    owner.ddp_config = SimpleNamespace(use_megatron_fsdp=False)
    index = {parameter: (0, flat.numel(), 0)}
    owner.buffers = [SimpleNamespace(buckets=[None], param_index_map=index)]
    start, end = fragment or (0, flat.numel())
    ranges = {parameter: {"param": Range(start, end)}}
    owner.gbuf_ranges = [{flat.dtype: [{'param_map': ranges}]}]
    owner.get_parameter_state_dp_zero = lambda **kw: {0: {flat.dtype: states}}
    local = {k: v[start:end] for k, v in states.items()}
    owner._get_main_param_and_optimizer_states = lambda _: local.copy()
    owner.state_dict = dict
    owner.load_state_dict = lambda state: None
    if metadata is None:
        metadata = {"gtp_adam_semantic_sections": True} if loading else {}
    metadata = dict(metadata, distrib_optim_sharding_type=mode, checkpoint_version=3.1)
    state = owner.sharded_state_dict({"weight": factory}, is_loading=loading, metadata=metadata)
    return state["param_state"]


def _dp_fragment(parameter, mode, rank, size):
    if mode == "fully_reshardable":
        return None
    count = parameter.numel()
    return rank * count // size, (rank + 1) * count // size


def _assert_adam_shard(state, mode, logical, rows, shard, fragment):
    """Slice independently from logical values. The writer adds 5000 before zero padding."""
    master = "param" if mode == "fully_reshardable" else "fp32_param"
    local = logical[shard * rows : (shard + 1) * rows]
    span = slice(*fragment) if fragment is not None else slice(None)
    for slot, name in enumerate((master, "exp_avg", "exp_avg_sq")):
        expected = torch.nn.functional.pad(local + 5000 + slot * 100, (0, 0, 0, rows - len(local)))
        torch.testing.assert_close(state[name].flatten(), expected.flatten()[span], rtol=0, atol=0)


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
    with pytest.raises(ValueError, match="physical source tensor"):
        attach_optimizer_factory(factory, empty.optimizer_legacy_shard)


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
    with patch.object(dist, 'all_gather_into_tensor') as gather:
        restored = _restore(entry, entry.build())
        gather.assert_not_called()
    torch.testing.assert_close(restored.flatten(), expected[span], rtol=0, atol=0)


@pytest.mark.parametrize('mode', ['fully_reshardable', 'fully_sharded_model_space'])
def test_legacy_wrapped_adam_checkpoint_dcp(cpu_checkpoint_dir, mode):
    """Independent old writer -> explicit legacy templates, on two numbered layers."""
    from megatron.training import checkpointing as ckpt

    dp_rank, gtp_rank = divmod(dist.get_rank(), 2)
    source, templates, references = [], [], []
    for layer in (0, 1):
        parameter, factory, _ = _model(2, gtp_rank, stage=layer, dp_rank=dp_rank)
        reference, written = {}, {}
        fragment = _dp_fragment(parameter, mode, dp_rank, dist.get_world_size() // 2)
        master = 'param' if fragment is None else 'fp32_param'
        for index, name in enumerate((master, 'exp_avg', 'exp_avg_sq')):
            value = parameter.detach().clone() + 5000 + index * 100
            reference[name] = value if fragment is None else value.flatten()[slice(*fragment)]
            key = f'optimizer.state.{name}.module.module.{factory.key}'
            written[name] = ShardedTensor.from_rank_offsets(
                key, value, (0, gtp_rank, 2), replica_id=(0, 0, dp_rank)
            )
        source.append(written)
        templates.append((parameter, factory, mode, fragment))
        references.append(reference)
    dist_checkpointing.save({"state": source}, cpu_checkpoint_dir)
    args = SimpleNamespace(
        gtp_weight_remat_size=2, tensor_model_parallel_size=1, pipeline_model_parallel_size=1
    )
    metadata = {"distrib_optim_sharding_type": mode}
    aliases = ckpt._configure_legacy_gtp_adam(None, args, metadata, str(cpu_checkpoint_dir), 1)
    targets = [_optimizer_state(*t, loading=True, metadata=metadata)[0] for t in templates]
    ckpt._remap_legacy_gtp_adam_keys({'state': targets}, aliases)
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
    metadata = {"legacy_gtp_adam_projections": {factory.key}} if legacy else {}
    mapped = _optimizer_checkpoint_metadata(entries, is_loading=True, metadata=metadata)
    entry = mapped[id(parameter)]
    assert entry.key == factory.key
    assert entry.replica_id == (7, 0, 9)
    assert isinstance(entry, ShardedTensor) is legacy
    if legacy:
        assert entry.gtp_pad_length == 2


def _check_section_fragment(state, values, suffixes):
    for slot, offset in (("fp32_param", 5000), ("exp_avg", 5100), ("exp_avg_sq", 5200)):
        entry = state[slot]
        parts = entry.build()
        chunks = parts["chunks"].values()
        assert all(part.flattened_range is None for part in chunks)
        assert {part.key for part in chunks} == {entry.key + suffix for suffix in suffixes}
        torch.testing.assert_close(_restore(entry, parts), values + offset, rtol=0, atol=0)


def _gdp_conv_state(device):
    """Build a GDP conv1d Adam fragment crossing both section boundaries."""
    parameter = torch.nn.Parameter(torch.arange(24.0, device=device).reshape(8, 1, 3))
    source = ShardedTensor.from_rank_offsets("conv1d.weight", parameter, replica_id=(0, 0, 0))
    factory = _split_tensor_factory(source, [4, 2, 2], ["v", "k", "q"], 0)
    return _optimizer_state(parameter, factory, "fully_sharded_model_space", (7, 20))[0]


def test_gdp_conv_adam_fragment():
    _check_section_fragment(_gdp_conv_state("cpu"), torch.arange(7.0, 20.0), {".v", ".k", ".q"})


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
    # The slice crosses both halves locally. GTP rank zero owns only gate rows.
    expected = {"_w", "_v"} if gtp_size == 1 else {"_w"}
    state = _optimizer_state(parameter, factory, "fully_sharded_model_space", (4, 11))[0]
    _check_section_fragment(state, torch.arange(4.0, 11.0), expected if singleton else {""})


@pytest.mark.parametrize("parts", [[], [None]])
def test_invalid_sections_are_not_treated_as_padding(parts):
    _, factory, _ = _model(2, 1)
    invalid = replace(factory, build_fn=lambda *args: parts)
    with pytest.raises(ValueError, match="section metadata"):
        attach_optimizer_factory(invalid, factory.optimizer_legacy_shard).for_optimizer().build()


def test_dispatch_rejects_missing_metadata_before_gather():
    parameter, _, _ = _model(2, 1)
    with patch.object(DistributedOptimizer, "sharded_param_state_fully_reshardable") as gather:
        with pytest.raises(ValueError, match="source-bound model metadata"):
            _optimizer_state(parameter, None, "fully_reshardable", None)
        gather.assert_not_called()
