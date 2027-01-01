# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Check the GDN/KDA projection layout on CPU without a process group."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from megatron.core.dist_checkpointing import ShardedTensor
from megatron.core.dist_checkpointing.mapping import LocalNonpersistentObject
from megatron.core.ssm.gated_delta_net import common as gdn_common

_KDA = [8] * 5
_UNEVEN = [8, 8, 16, 3, 5]
_NAMES = ["query", "key", "value", "g", "gate"]


def _in_proj_factory(sections, names, weight, tp_rank, tp_size, gtp_rank, gtp_size):
    """Exercise GDN with the projection shard a column-parallel layer would emit."""
    if gtp_size > 1:
        weight.gtp_remat_size = gtp_size
        weight.group = SimpleNamespace(rank=lambda: gtp_rank)
    rank = tp_rank * gtp_size + gtp_rank

    def projection(prefix, **kwargs):
        key = prefix + "weight"
        return {key: ShardedTensor.from_rank_offsets(key, weight, (0, rank, tp_size * gtp_size))}

    tp = SimpleNamespace(rank=lambda: tp_rank, size=lambda: tp_size)
    dp = SimpleNamespace(rank=lambda: 0, size=lambda: 1)
    in_proj = SimpleNamespace(weight=weight, sharded_state_dict=projection)
    conv_dim = sum(sections[:3])
    conv = SimpleNamespace(state_dict=lambda **kwargs: {"weight": torch.zeros(conv_dim, 1, 1)})
    layer = SimpleNamespace(
        pg_collection=SimpleNamespace(tp=tp),
        in_proj=in_proj,
        in_proj_dim=sum(sections) * tp_size,
        tp_size=tp_size,
        in_proj_split_sections=sections,
        in_proj_split_names=names,
        conv_bias=False,
        conv_dim_local_tp=conv_dim,
        qk_dim_local_tp=sections[0],
        v_dim_local_tp=sections[2],
        _save_to_state_dict=lambda *args, **kwargs: None,
        named_children=lambda: (("in_proj", in_proj), ("conv1d", conv)),
    )
    with (
        patch.multiple(gdn_common, HAVE_GTP=True, is_gtp_param=lambda w: hasattr(w, "group")),
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_rank", lambda group: group.rank()),
    ):
        state = gdn_common._GDNBase.sharded_state_dict(
            layer, prefix="mixer.", metadata={"dp_cp_group": dp}
        )
    return state["mixer.in_proj.weight"]


@pytest.mark.parametrize(
    "sections, gtp_size, local_rows",
    [(_KDA, 1, 40), (_UNEVEN, 2, 20), (_UNEVEN, 3, 16), (_KDA, 3, 20)],
    ids=["tp2_plain", "tp2_gtp2", "tp2_gtp3_partial_padding", "tp2_gtp3_padding_only"],
)
def test_gdn_in_proj_shards_cover_logical_sections(sections, gtp_size, local_rows):
    """Plain TP weights and concatenated GTP shards must cover each logical section exactly once."""
    rows = sum(sections)
    weights = torch.arange(2 * rows * 2, dtype=torch.float32).reshape(2, rows, 2)
    # Traverse shards in row order and consume each reference section exactly once.
    expected = {
        f"mixer.in_proj.weight.{name}": part.flatten(0, 1)
        for name, part in zip(_NAMES, weights.split(sections, dim=1))
    }
    offsets = dict.fromkeys(expected, 0)
    for tp_rank, weight in enumerate(weights):
        padded = torch.nn.functional.pad(weight, (0, 0, 0, gtp_size * local_rows - rows))
        source = padded.clone()
        source[rows:].fill_(-1)  # The restored padding must be zero.
        for rank, shard in enumerate(source.chunk(gtp_size)):
            factory = _in_proj_factory(sections, _NAMES, shard, tp_rank, 2, rank, gtp_size)
            parts = factory.build()
            if rank * local_rows >= rows:
                (placeholder,) = parts
                assert isinstance(placeholder, LocalNonpersistentObject)
                loaded = [placeholder.unwrap()]
                assert loaded[0].numel() == 0
            else:
                loaded = []
                for part in parts:
                    ref = expected[part.key]
                    start = offsets[part.key]
                    assert part.global_shape == ref.shape
                    assert part.global_offset == (start, 0)
                    offsets[part.key] += part.local_shape[0]
                    torch.testing.assert_close(
                        part.data, ref[start : offsets[part.key]], rtol=0, atol=0
                    )
                    loaded.append(part.data.clone())
            restored = factory.merge_fn(loaded)
            torch.testing.assert_close(restored, padded.chunk(gtp_size)[rank], rtol=0, atol=0)

    assert offsets == {key: len(ref) for key, ref in expected.items()}
