# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""GDN bias checkpoint migration and TP resharding on real CPU/Gloo process groups."""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from megatron.core import dist_checkpointing
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.ssm.gated_delta_net.common import _GDNBase
from megatron.core.tensor_parallel.layers import ColumnParallelLinear
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training.checkpointing import _load_gdn_bias_checkpoint_metadata
from tests.unit_tests.dist_checkpointing import TempNamedDir

pytestmark = pytest.mark.internal

_QKV = dict(query=4, key=4, value=4)
_KDA = dict(**_QKV, g=4, gate=4)
_GDN = dict(query=4, key=4, value=8, z=8, beta=4, alpha=4)
_GDN2 = dict(query=4, key=4, value=8, z=8, f=4, b=4, w=8)


@pytest.fixture(scope='module')
def gdn_groups():
    """Every TP layout covers the world with the complementary DP replica group."""
    # The session cleanup fixture owns WORLD across test modules.
    if not dist.is_initialized():
        dist.init_process_group(backend="gloo")
    world_size = dist.get_world_size()
    assert world_size % 4 == 0, 'Run with torchrun on 4 or 8 ranks'
    layouts = {}
    for size in (1, 2, 4):
        tp, _ = dist.new_subgroups(group_size=size, backend="gloo")
        dp, _ = dist.new_subgroups_by_enumeration(
            [list(range(i, world_size, size)) for i in range(size)], backend="gloo"
        )
        local = tp if size == 1 else layouts[1].tp
        layouts[size] = ProcessGroupCollection(tp=tp, dp_cp=dp, cp=local, gtp_remat=local)
    yield layouts
    for pg in reversed(layouts.values()):
        dist.destroy_process_group(pg.dp_cp)
        dist.destroy_process_group(pg.tp)


@torch.no_grad()
def _make_gdn(pg, bias=True, *, layout=_GDN):
    """Build the real checkpoint-producing modules without the CUDA-only FLA forward setup."""
    tp_size, tp_rank = pg.tp.size(), pg.tp.rank()
    config = TransformerConfig(
        num_layers=1,
        hidden_size=4,
        num_attention_heads=4,
        tensor_model_parallel_size=tp_size,
        use_cpu_initialization=True,
        perform_initialization=False,
        cuda_graph_modules=[],
    )
    module = _GDNBase.__new__(_GDNBase)
    torch.nn.Module.__init__(module)
    module.pg_collection = pg
    module.tp_size = tp_size
    module.in_proj_dim = sum(layout.values())
    module.conv_bias = False
    module.in_proj_split_sections = tuple(size // tp_size for size in layout.values())
    module.in_proj_split_names = list(layout)
    module.qk_dim_local_tp, _, module.v_dim_local_tp = module.in_proj_split_sections[:3]
    module.in_proj = ColumnParallelLinear(
        config.hidden_size,
        module.in_proj_dim,
        config=config,
        init_method=torch.nn.init.zeros_,
        bias=bias,
        tp_group=pg.tp,
        pg_collection=pg,
    )
    module.conv_dim_local_tp = conv_dim = sum(module.in_proj_split_sections[:3])
    module.conv1d = torch.nn.Conv1d(conv_dim, conv_dim, 1, groups=conv_dim, bias=False)
    sections = torch.arange(module.in_proj_dim, dtype=torch.float32).split(list(layout.values()))
    rows = torch.cat([s.chunk(tp_size)[tp_rank] for s in sections])
    module.in_proj.weight.copy_(rows[:, None] * 10 + torch.arange(config.hidden_size))
    if bias:
        module.in_proj.bias.copy_(rows)
    module.conv1d.weight.copy_(rows[:conv_dim, None, None])
    return module


def _state(module, **metadata):
    metadata['dp_cp_group'] = module.pg_collection.dp_cp
    return module.sharded_state_dict(metadata=metadata)


@torch.no_grad()
def _restore(target, path):
    metadata = _load_gdn_bias_checkpoint_metadata(dist_checkpointing.load_common_state_dict(path))
    expected = {name: p.clone() for name, p in target.named_parameters()}
    for parameter in target.parameters():
        parameter.fill_(-1)
    template = {'model': _state(target, **metadata)}
    target.load_state_dict(dist_checkpointing.load(template, path)['model'])
    torch.testing.assert_close(dict(target.named_parameters()), expected, rtol=0, atol=0)
    dist.barrier()


@pytest.fixture
def bias_dir(gdn_groups, tmp_path_dist_ckpt):
    with TempNamedDir(tmp_path_dist_ckpt / 'gdn_bias') as path:
        yield path


def _save(module, path):
    state = _state(module)
    assert [part.key for part in state['in_proj.bias'].build()] == [
        f'in_proj.bias.{name}' for name in module.in_proj_split_names
    ]
    dist_checkpointing.save(
        {'model': state}, path, content_metadata={'gdn_in_proj_bias_split': True}
    )


@pytest.mark.parametrize(
    'layout,source_tp,target_tp',
    [(_GDN, 2, 1), (_GDN2, 2, 4), (_KDA, 4, 2), (_QKV, 1, 2)],
    ids=['gdn', 'gdn2', 'kda', 'kda_two_stage'],
)
def test_gdn_in_proj_bias_reshards(gdn_groups, bias_dir, layout, source_tp, target_tp):
    """DCP preserves section order and values when the projection changes TP."""
    source = _make_gdn(gdn_groups[source_tp], layout=layout)
    _save(source, bias_dir)
    _restore(_make_gdn(gdn_groups[target_tp], layout=layout), bias_dir)


def test_gdn_legacy_bias_migration(gdn_groups, bias_dir):
    """Load an unmarked TP2 bias at TP2, then migrate it before changing TP."""
    source = _make_gdn(gdn_groups[2])
    state = _state(source)
    # The old producer left the column-parallel bias unsplit.
    state['in_proj.bias'] = source.in_proj.sharded_state_dict(
        prefix='in_proj.', metadata={'dp_cp_group': source.pg_collection.dp_cp}
    )['in_proj.bias']
    legacy = {'model': state, 'args': SimpleNamespace(tensor_model_parallel_size=2)}
    migrated = _make_gdn(gdn_groups[2])
    with TempNamedDir(bias_dir / 'legacy') as path:
        dist_checkpointing.save(legacy, path)
        with pytest.raises(ValueError, match='must first be loaded at their saved TP size'):
            _restore(_make_gdn(gdn_groups[1]), path)
        _restore(migrated, path)
    _save(migrated, bias_dir)
    _restore(_make_gdn(gdn_groups[1]), bias_dir)


@pytest.mark.parametrize('legacy_tp_size', [None, 0, -1, True, '2'])
def test_gdn_legacy_bias_rejects_invalid_metadata(gdn_groups, legacy_tp_size):
    target = _make_gdn(gdn_groups[1])
    with pytest.raises(ValueError, match='must be a positive integer'):
        _state(target, gdn_in_proj_bias_split=False, gdn_legacy_in_proj_bias_tp_size=legacy_tp_size)


def test_gdn_without_bias_ignores_legacy_metadata(gdn_groups, bias_dir):
    state = _state(_make_gdn(gdn_groups[2], bias=False))
    assert 'in_proj.bias' not in state
    dist_checkpointing.save({'model': state}, bias_dir)
    _restore(_make_gdn(gdn_groups[4], bias=False), bias_dir)
