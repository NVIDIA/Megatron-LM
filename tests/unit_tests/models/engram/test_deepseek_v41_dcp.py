# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Read the native V4.1 HybridStack checkpoint numbering and row-sharded tensor layout."""

import json

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.multiprocessing as mp
from safetensors.torch import load_file
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard

from tools.engram.convert_deepseek_v41 import convert
from tools.engram.deepseek_v41_dcp import open_dcp_layer

# Logical block 3 is global HybridStack sublayer 6; its source table has two hash heads.
LAYOUT = dict(head_sizes=[5, 7], head_dim=3, hidden_size=2, num_streams=2, layer_ordinal=1)
PREFIX = "decoder.layers.6.engram."


def _values():
    return {
        "engram_hash.primes": torch.tensor([[[2, 3]], [[5, 7]]]),
        PREFIX + "embed.tables.0.weight": torch.arange(36, dtype=torch.bfloat16).view(12, 3),
        PREFIX + "wkv.weight": torch.arange(36, dtype=torch.float32).view(6, 6),
        PREFIX + "q_weight": torch.arange(4, dtype=torch.float32),
        PREFIX + "k_weight": -torch.arange(4, dtype=torch.bfloat16),
    }


def _save_sharded(rank, path, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        mesh = init_device_mesh("cpu", (2,))
        tensors = _values()
        key = PREFIX + "embed.tables.0.weight"
        table = tensors[key]
        tensors[key] = DTensor.from_local(table.chunk(2)[rank].contiguous(), mesh, [Shard(0)])
        dcp.save(tensors, checkpoint_id=path)
    finally:
        dist.destroy_process_group()


def test_reads_native_torch_dist_row_shards(tmp_path):
    path = tmp_path / "iter_0000001"
    mp.spawn(_save_sharded, args=(path, (tmp_path / "rendezvous").as_uri()), nprocs=2)
    metadata = dcp.FileSystemReader(path).read_metadata()
    key = PREFIX + "embed.tables.0.weight"
    assert len(metadata.state_dict_metadata[key].chunks) == 2
    source = _values()
    config = {
        "engram_layer_ids": [1, 3],
        "engram_num_embeddings": [5, 12],
        "engram_max_ngram_size": 2,
        "engram_n_heads": 2,
        "engram_head_dim": 3,
        "engram_vocab_size": 2,
        "engram_pad_token_id": 2,
        "engram_compressed_vocab_size": 31,
        "rms_norm_eps": 1e-20,
        "hc_mult": 2,
        "hidden_size": 2,
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    output = tmp_path / "output"
    convert(path, output, [3], source_format="torch-dist", config=config_path, chunk_rows=4)
    folder = output / "layer_3"
    assert json.loads((folder / "bundle.json").read_text())["head_sizes"] == [5, 7]
    # The second head's first output chunk spans row owners 0 and 1.
    expected = {
        "embedding.tables.0.weight": source[key][:5],
        "embedding.tables.1.weight": source[key][5:],
        "wkv.weight": source[PREFIX + "wkv.weight"],
        "q_weight": source[PREFIX + "q_weight"],
        "k_weight": source[PREFIX + "k_weight"],
    }
    for name, rows in expected.items():
        actual = torch.cat(
            [
                load_file(folder / f"{name}.{start}.safetensors")[name]
                for start in range(0, len(rows), 4)
            ]
        )
        torch.testing.assert_close(actual, rows, rtol=0, atol=0)
    with pytest.raises(ValueError, match="saved hash-head primes"):
        with open_dcp_layer(path, 3, dict(LAYOUT, head_sizes=[7, 5])):
            pass
    with pytest.raises(ValueError, match=r"decoder.layers.2.engram"):
        with open_dcp_layer(path, 1, LAYOUT):
            pass
