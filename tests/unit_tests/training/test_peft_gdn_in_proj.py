# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""GDN-family in_proj adapters save linear_out per output section, like the base in_proj."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from torch import nn

from megatron.core import ModelParallelConfig, dist_checkpointing
from megatron.core.dist_checkpointing.mapping import ShardedTensor, ShardedTensorFactory
from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec
from megatron.core.ops.ssm.mamba2.mixer import MambaMixer
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.peft import adapters
from megatron.core.transformer.peft.adapters import ParallelLinearAdapter
from megatron.core.transformer.peft.lora import LoRALinear
from megatron.training.peft import LoRAConfig, transform
from tests.unit_tests.test_utilities import Utils

# Global in_proj output sections of a GDN layer (q, k, v, z, beta, alpha); adapter rank 3.
SECTIONS = (8, 8, 16, 16, 4, 4)
NAMES = ("query", "key", "value", "z", "beta", "alpha")
PREFIX = "decoder.layers.0.self_attention.in_proj.adapter."
KEY = f"{PREFIX}linear_out.weight"


class _Group:
    def __init__(self, size, rank):
        self._size, self._rank = size, rank

    def size(self):
        return self._size

    def rank(self):
        return self._rank


def _rows(tp_size, tp_rank):
    """linear_out rows on one TP rank: [q_r k_r v_r z_r beta_r alpha_r]."""
    whole = torch.arange(sum(SECTIONS) * 3, dtype=torch.float32).reshape(-1, 3)
    return torch.cat([section.chunk(tp_size)[tp_rank] for section in whole.split(SECTIONS)])


def _adapter(tp_size, tp_rank, data=None, split=True):
    """An adapter whose linear_out shards like a ColumnParallelLinear weight."""
    rows = _rows(tp_size, tp_rank) if data is None else data
    linear_in, linear_out = Mock(), Mock()
    linear_in.sharded_state_dict.return_value = {}
    linear_out.sharded_state_dict.return_value = {
        KEY: ShardedTensor.from_rank_offsets(KEY, rows, (0, tp_rank, tp_size), replica_id=(0, 0, 0))
    }
    with (
        patch.object(adapters, "ColumnParallelLinear", side_effect=[linear_in, linear_out]),
        patch.object(adapters, "RowParallelLinear"),
    ):
        adapter = ParallelLinearAdapter(
            in_features=4,
            out_features=sum(SECTIONS),
            dim=3,
            base_linear_name="decoder.layers.0.self_attention.in_proj",
            model_parallel_config=ModelParallelConfig(),
            pg_collection=SimpleNamespace(tp=_Group(tp_size, tp_rank), ep=None, expt_dp=None),
        )
    if split:
        adapter.in_proj_split = (tuple(size // tp_size for size in SECTIONS), NAMES)
    return adapter


def test_linear_out_is_saved_per_section_and_loads_at_any_tp():
    saved = {}
    for tp_rank in range(2):
        factory = _adapter(2, tp_rank).sharded_state_dict(prefix=PREFIX)[KEY]
        assert isinstance(factory, ShardedTensorFactory)
        for shard in factory.build():
            whole = saved.setdefault(shard.key, torch.zeros(shard.global_shape))
            start = shard.global_offset[0]
            whole[start : start + shard.local_shape[0]] = shard.data

    # One tensor per section in global row order, as Core saves the base in_proj.weight.
    assert sorted(saved) == sorted(f"{KEY}.{name}" for name in NAMES)
    for name, section in zip(NAMES, _rows(1, 0).split(SECTIONS)):
        torch.testing.assert_close(saved[f"{KEY}.{name}"], section)

    for tp_size, tp_rank in ((1, 0), (4, 3)):
        target = torch.zeros(sum(SECTIONS) // tp_size, 3)
        factory = _adapter(tp_size, tp_rank, data=target).sharded_state_dict(prefix=PREFIX)[KEY]
        loaded = [
            saved[shard.key][shard.global_offset[0] : shard.global_offset[0] + shard.local_shape[0]]
            for shard in factory.build()
        ]
        torch.testing.assert_close(factory.merge_fn(loaded), _rows(tp_size, tp_rank))


def test_adapter_without_split_keeps_one_tensor():
    sharded = _adapter(2, 0, split=False).sharded_state_dict(prefix=PREFIX)[KEY]

    assert isinstance(sharded, ShardedTensor)
    assert sharded.key == KEY


def test_rows_that_do_not_match_the_sections_raise():
    adapter = _adapter(2, 0, data=torch.zeros(sum(SECTIONS) // 2 + 1, 3))

    with pytest.raises(ValueError, match="in_proj output sections"):
        adapter.sharded_state_dict(prefix=PREFIX)


def test_apply_lora_gives_gdn_in_proj_adapters_their_sections(monkeypatch):
    gdn, mamba = nn.Module(), nn.Module()
    gdn.in_proj_split_sections, gdn.in_proj_split_names = [4, 4, 8, 8, 2, 2], list(NAMES)
    gdn.in_proj, mamba.in_proj = nn.Linear(4, 28), nn.Linear(4, 28)
    model = nn.Module()
    model.layers = nn.ModuleList([gdn, mamba])
    built = []

    def wrap(module, path, components, config, pg_collection):
        built.append(_adapter(2, 0, split=False))
        return LoRALinear(module, built[-1])

    monkeypatch.setattr(transform, "_wrap", wrap)
    transform.apply_lora(
        model, LoRAConfig(target_modules=["in_proj"]), pg_collection=None, training=False
    )

    assert built[0].in_proj_split == ((4, 4, 8, 8, 2, 2), NAMES)
    assert built[1].in_proj_split is None


def test_mamba_adapter_checkpoint_uses_mixer_dimensions(tmp_path_dist_ckpt):
    Utils.initialize_model_parallel(1, 1)
    try:
        # CPU-initialized DP replicas must start with the same adapter weights.
        torch.manual_seed(123)
        model_parallel_cuda_manual_seed(123)
        groups = ProcessGroupCollection.use_mpu_process_groups()
        config = TransformerConfig(
            num_layers=1, hidden_size=256, num_attention_heads=4, use_cpu_initialization=True
        )
        model = nn.Module()
        model.mixer = MambaMixer(
            config,
            hybrid_stack_spec.submodules.mamba_layer.submodules.mixer.submodules,
            config.hidden_size,
            layer_number=1,
            pg_collection=groups,
        ).cuda()
        assert config.mamba_num_heads is None
        transform.apply_lora(
            model, LoRAConfig(target_modules=["mixer.in_proj"], dim=4), pg_collection=groups
        )
        model.cuda()
        wrapper = model.mixer.in_proj
        with torch.no_grad():
            wrapper.adapter.linear_out.weight.normal_()
        expected = {name: p.detach().clone() for name, p in wrapper.adapter.named_parameters()}
        state = wrapper.sharded_state_dict(
            prefix="mixer.in_proj.", metadata={"dp_cp_group": groups.dp_cp}
        )
        state = {key: value for key, value in state.items() if ".adapter." in key}
        factory = state["mixer.in_proj.adapter.linear_out.weight"]
        assert isinstance(factory, ShardedTensorFactory)
        assert {part.key.rsplit(".", 1)[-1] for part in factory.build()} == {
            "z",
            "x",
            "B",
            "C",
            "dt",
        }
        dist_checkpointing.save(state, str(tmp_path_dist_ckpt))
        with torch.no_grad():
            for param in wrapper.adapter.parameters():
                param.zero_()
        state = wrapper.sharded_state_dict(
            prefix="mixer.in_proj.", metadata={"dp_cp_group": groups.dp_cp}
        )
        state = {key: value for key, value in state.items() if ".adapter." in key}
        loaded = dist_checkpointing.load(state, str(tmp_path_dist_ckpt))
        for name, param in wrapper.adapter.named_parameters():
            value = loaded[f"mixer.in_proj.adapter.{name}"]
            torch.testing.assert_close(value, expected[name], rtol=0, atol=0)
            with torch.no_grad():
                param.copy_(value)
    finally:
        Utils.destroy_model_parallel()
