# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""HF import finalization with real Megatron-FSDP v2 buffers."""

from collections import OrderedDict
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Shard

from megatron.bridge.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.conversion.param_mapping import DirectMapping
from megatron.bridge.conversion.utils import _fsdp_v2_import_targets
from megatron.core.distributed.fsdp.src.megatron_fsdp import experimental as fsdp
from megatron.core.ssm.mamba_mixer import MambaInferenceParamCache, MambaMixer
from tests.unit_tests.test_utilities import Utils


class _Bridge(MegatronModelBridge):
    def mapping_registry(self):
        return MegatronMappingRegistry(
            *(DirectMapping(name, name) for name in self.hf_pretrained.state)
        )


@pytest.fixture(scope="module")
def mesh():
    if not torch.cuda.is_available() or Utils.world_size < 4 or Utils.world_size % 2:
        pytest.skip("Requires PP2 and at least two GPUs per data-parallel group")
    Utils.initialize_distributed()
    return init_device_mesh(
        "cuda", (2, Utils.world_size // 2, 1), mesh_dim_names=("pp", "dp", "tp")
    )


def _import(model, mesh, weights, *, tied=False):
    pp = mesh["pp"].get_group()
    model.pg_collection = SimpleNamespace(pp=pp, embd=pp, tp=mesh["tp"].get_group())
    model.config = SimpleNamespace(
        pipeline_model_parallel_size=2, share_embeddings_and_output_weights=tied
    )
    placements = fsdp.Placements(
        dp_axes=[0], parameter=[Shard(0)], gradient=[Shard(0)], optimizer=[Shard(0)]
    )
    with fsdp.fully_shard_context(fsdp.FsdpContext()):
        fsdp.fully_shard(model, mesh=mesh["dp"], placements=placements)
    sharded = dict(model.named_parameters())
    state = OrderedDict(weights)
    state.source = SimpleNamespace(get_all_keys=state.keys)
    source = SimpleNamespace(model_name_or_path="tiny", state=state)
    _Bridge().load_weights_hf_to_megatron(source, model)
    for name, param in sharded.items():
        assert model.get_parameter(name) is param


def test_v2_import_refreshes_mamba_cache(mesh):
    # Only the cache and its inputs are needed, so skip the mixer kernels and projections.
    mixer = MambaMixer.__new__(MambaMixer)
    nn.Module.__init__(mixer)
    mixer.A_log = nn.Parameter(torch.zeros(8, device="cuda"))
    mixer.conv1d_weight = nn.Parameter(torch.zeros(8, 1, 4, device="cuda", dtype=torch.bfloat16))
    mixer.conv1d_bias = nn.Parameter(torch.zeros(8, device="cuda", dtype=torch.bfloat16))
    mixer.dt_bias = nn.Parameter(torch.zeros(8, device="cuda"))
    cache = MambaInferenceParamCache(
        torch.empty(8, device="cuda"),
        torch.empty(8, 4, device="cuda"),
        torch.empty(8, device="cuda"),
        torch.empty(8, device="cuda"),
    )
    mixer._inference_cache = cache
    weights = {
        name: torch.arange(param.numel(), device="cuda").reshape(param.shape).float() / 9 + i
        for i, (name, param) in enumerate(mixer.named_parameters())
    }
    _import(mixer, mesh, weights)
    assert not cache.stale
    torch.testing.assert_close(cache.A_neg_exp, -weights["A_log"].exp())
    # The FP32 cache must reflect the rounded BF16 compute parameters.
    torch.testing.assert_close(
        cache.conv_weight, weights["conv1d_weight"].squeeze(1).bfloat16().float()
    )
    torch.testing.assert_close(cache.conv_bias, weights["conv1d_bias"].bfloat16().float())
    torch.testing.assert_close(cache.dt_bias, weights["dt_bias"])


def test_v2_import_tied_embeddings_across_pipeline_stages(mesh):
    model = nn.Module()
    # Use FP32 values that would lose precision in a broadcast of the BF16 compute weight.
    embedding = torch.arange(128, device="cuda", dtype=torch.float32).view(16, 8) + 0.001
    weights = {"embedding.word_embeddings.weight": embedding, "prefix": embedding[:8]}
    if mesh["pp"].get_local_rank() == 0:
        model.embedding = nn.Module()
        layer = nn.Embedding(16, 8, device="cuda", dtype=torch.bfloat16)
        model.embedding.word_embeddings = layer
    else:
        # Pack another tensor before the head so corresponding DP ranks own different rows.
        model.prefix = nn.Parameter(torch.zeros(8, 8, device="cuda", dtype=torch.bfloat16))
        layer = nn.Linear(8, 16, bias=False, device="cuda", dtype=torch.bfloat16)
        model.output_layer = layer
    _import(model, mesh, weights, tied=True)
    group, index = _fsdp_v2_import_targets([layer])[layer.weight]
    rows = group.main_weight.get_owned_rows(index)
    actual = group.main_weight.get_tensor_view(index)
    torch.testing.assert_close(actual, embedding[rows.start : rows.end], rtol=0, atol=0)

    model.context.allgather_stream.wait_stream(model.context.current_stream())
    model.unshard()
    try:
        torch.testing.assert_close(layer.weight, embedding.bfloat16(), rtol=0, atol=0)
    finally:
        model.reshard()
