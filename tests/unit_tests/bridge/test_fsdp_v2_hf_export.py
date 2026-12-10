# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Exact plain/v2 HF export comparisons through the current MLM builders.

Run with torchrun --nproc-per-node=2 -m pytest <this file>. Four-rank cases
also cover TP x DP, PP x DP and HSDP; they skip on smaller machines.
"""

import hashlib
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import Shard
from torch.distributed.tensor.debug import _clear_sharding_prop_cache
from transformers import ExaoneMoeConfig, LlamaConfig

from megatron.bridge import AutoBridge
from megatron.bridge.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.conversion.model_bridge import MegatronModelBridge, WeightConversionTask
from megatron.bridge.conversion.param_mapping import HCAlphaMapping
from megatron.bridge.conversion.utils import _get_v2_parameter_group
from megatron.core import parallel_state
from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental import (
    FsdpContext,
    Placements,
    fully_shard,
    fully_shard_context,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.parameter_group import (
    sync_model_weights_from_main_weights,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from tests.unit_tests.test_utilities import Utils


def _hf_config(moe, tied):
    common = dict(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=tied,
        dtype="bfloat16",
    )
    if not moe:
        return LlamaConfig(architectures=["LlamaForCausalLM"], **common)
    return ExaoneMoeConfig(
        architectures=["ExaoneMoeForCausalLM"],
        moe_intermediate_size=64,
        num_experts=4,
        num_experts_per_tok=2,
        num_shared_experts=1,
        n_group=1,
        topk_group=1,
        first_k_dense_replace=0,
        num_nextn_predict_layers=0,
        layer_types=["full_attention"] * 2,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        **common,
    )


@torch.no_grad()
def _initialize(models):
    for model in models:
        for name, param in model.named_parameters():
            seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:2], "little") % 32
            # Distinguish TP and EP shards, while keeping DP replicas identical.
            tp_rank = parallel_state.get_tensor_model_parallel_rank()
            ep_rank = parallel_state.get_expert_model_parallel_rank() if ".experts." in name else 0
            values = torch.arange(param.numel(), device=param.device).reshape(param.shape) % 32
            param.copy_((values + seed + 32 * tp_rank + 64 * ep_rank).float() / 128)
            if name.endswith(("layernorm.weight", "layer_norm_weight")):
                param.requires_grad_(False)
    return models


def _export(bridge, models, tasks=None):
    return {
        name: weight.detach().cpu().clone()
        for name, weight in bridge.export_hf_weights(
            models, cpu=True, show_progress=False, conversion_tasks=tasks
        )
    }


def _assert_equal(actual, expected):
    assert actual.keys() == expected.keys()
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0, msg=name)


def test_hyper_connection_export_saves_current_v2_weights(tmp_path):
    """Sibling alpha parameters must be gathered before HF concatenation and saving."""
    Utils.initialize_model_parallel(1, 1)
    try:
        device = torch.device("cuda", torch.cuda.current_device())
        model = torch.nn.Module()
        model.config = SimpleNamespace(share_embeddings_and_output_weights=False)
        source = torch.tensor([0.125, 0.25, 0.5], device=device, dtype=torch.bfloat16)
        for index, name in enumerate(("alpha_pre", "alpha_post", "alpha_res")):
            model.register_parameter(name, torch.nn.Parameter(source[index : index + 1].clone()))

        class AlphaBridge(MegatronModelBridge):
            def mapping_registry(self):
                return MegatronMappingRegistry()

        bridge = AlphaBridge()

        def tasks():
            return [
                WeightConversionTask(
                    name,
                    name,
                    HCAlphaMapping(name, "model.layers.0.hc_scale", index),
                    megatron_module=model,
                    param_weight=param,
                )
                for index, (name, param) in enumerate(model.named_parameters())
            ]

        cached_compute_tasks = tasks()
        mesh = DeviceMesh.from_group(parallel_state.get_data_parallel_group(), "cuda")
        with fully_shard_context(FsdpContext(device=device)):
            fully_shard(
                model,
                mesh=mesh,
                placements=Placements(
                    dp_axes=[0], parameter=[Shard(0)], gradient=[Shard(0)], optimizer=[Shard(0)]
                ),
            )
        cached_sharded_tasks = tasks()
        for update in (0.0, 0.125):
            with torch.no_grad():
                for param in model.parameters():
                    param.to_local().add_(update)
            # Do not refresh compute storage: export must read current main weights.
            expected = {"model.layers.0.hc_scale": (source.float() + update).cpu()}
            for conversion_tasks in (cached_sharded_tasks, cached_compute_tasks):
                exported = dict(
                    bridge.stream_weights_megatron_to_hf(
                        model,
                        SimpleNamespace(),
                        conversion_tasks=conversion_tasks,
                        show_progress=False,
                    )
                )
                path = tmp_path / "model.safetensors"
                save_file(exported, path)
                _assert_equal(load_file(path), expected)
    finally:
        _clear_sharding_prop_cache()
        Utils.destroy_model_parallel()


@pytest.mark.parametrize(
    "tp,pp,ep,instances,tied,min_ranks,storage_api",
    [
        (1, 1, 1, 1, False, 2, False),
        (1, 1, 1, 1, True, 2, False),
        (2, 1, 1, 1, False, 2, False),
        (1, 1, 2, 1, False, 2, False),
        (2, 1, 1, 1, False, 4, False),
        (1, 2, 1, 1, False, 4, False),
        (1, 1, 1, 2, False, 4, False),
        (2, 1, 1, 1, False, 2, True),
    ],
    ids=[
        "dense_dp2",
        "tied_dp2",
        "tp2",
        "moe_ep2",
        "tp2_dp2",
        "pp2_dp2",
        "hsdp",
        "tp2_storage_api",
    ],
)
def test_hf_export_matches_plain_after_update(tp, pp, ep, instances, tied, min_ranks, storage_api):
    Utils.initialize_distributed()
    world = torch.distributed.get_world_size()
    if world < min_ranks or world % (tp * pp * ep):
        pytest.skip(f"Requires at least {min_ranks} ranks divisible by TP*PP*EP")
    Utils.initialize_model_parallel(
        tp, pp, expert_model_parallel_size=ep, num_distributed_optimizer_instances=instances
    )
    model_parallel_cuda_manual_seed(1234)
    try:
        groups = ProcessGroupCollection.use_mpu_process_groups()
        bridge = AutoBridge.from_hf_config(_hf_config(ep > 1, tied))

        def config():
            result = bridge.get_model_config()
            result.transformer.gradient_accumulation_fusion = False
            result.transformer.tensor_model_parallel_size = tp
            result.transformer.pipeline_model_parallel_size = pp
            result.transformer.expert_model_parallel_size = ep
            result.transformer.expert_tensor_parallel_size = 1
            result.pre_wrap_hooks.append(_initialize)
            return result

        plain = bridge.get_model(
            config(), load_weights=False, wrap_with_ddp=False, pg_collection=groups
        )
        expected = _export(bridge, plain)
        assert expected
        del plain
        # Capture live Parameter objects before wrapping, then reuse them even
        # after FSDP releases their compute storage and installs sharded bindings.
        cached_compute_tasks = []
        fsdp_config = config()

        def capture_tasks(models):
            cached_compute_tasks.extend(
                bridge._model_bridge.build_conversion_tasks(bridge.hf_pretrained, models)
            )
            return models

        fsdp_config.pre_wrap_hooks.append(capture_tasks)
        if storage_api:
            # Exercise real v2 storage + TP collectives through the public
            # fully_shard API. This does not establish TP training support in
            # FullyShardedDataParallelV2, whose guard is checked separately.
            models = bridge.get_model(
                fsdp_config, load_weights=False, pg_collection=groups, wrap_with_ddp=False
            )
            mesh = DeviceMesh.from_group(groups.dp_cp, "cuda")
            with fully_shard_context(
                FsdpContext(device=torch.device("cuda", torch.cuda.current_device()))
            ):
                fully_shard(
                    models[0],
                    mesh=mesh,
                    placements=Placements(
                        dp_axes=[0], parameter=[Shard(0)], gradient=[Shard(0)], optimizer=[Shard(0)]
                    ),
                )
        else:
            try:
                models = bridge.get_model(
                    fsdp_config,
                    load_weights=False,
                    pg_collection=groups,
                    use_megatron_fsdp=True,
                    ddp_config=DistributedDataParallelConfig(
                        use_megatron_fsdp=True,
                        megatron_fsdp_version=2,
                        use_distributed_optimizer=False,
                        data_parallel_sharding_strategy="optim_grads_params",
                        num_distributed_optimizer_instances=instances,
                    ),
                )
            except ValueError as exc:
                if str(exc) == "MFSDP v2 does not currently support: tensor_model_parallel_size=2":
                    pytest.xfail(
                        "Core at #10324 rejects TP>1; Bridge TP mappings are tested separately"
                    )
                raise
        cached_sharded_tasks = bridge._model_bridge.build_conversion_tasks(
            bridge.hf_pretrained, models
        )
        parameters = list(models[0].parameters())
        assert all(_get_v2_parameter_group(p) is not None for p in parameters)
        assert any(not p.requires_grad for p in parameters)
        for tasks in [None, cached_sharded_tasks, cached_compute_tasks]:
            _assert_equal(_export(bridge, models, tasks), expected)
        with torch.no_grad():
            for param in parameters:
                param.to_local().mul_(0.5)
        sync_model_weights_from_main_weights(parameters)
        expected = {name: tensor * 0.5 for name, tensor in expected.items()}
        for tasks in [cached_sharded_tasks, cached_compute_tasks]:
            _assert_equal(_export(bridge, models, tasks), expected)
    finally:
        _clear_sharding_prop_cache()
        Utils.destroy_model_parallel()
