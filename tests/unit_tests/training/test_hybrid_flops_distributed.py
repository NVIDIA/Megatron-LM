# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Real collectives for missing and invalid Hybrid FLOP estimates."""

import math
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import timedelta
from typing import ClassVar

import pytest
import torch

from megatron.core.distributed import DistributedDataParallel
from megatron.core.hyper_comm_grid import HyperCommGrid
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.models.mimo import MimoModelConfig
from megatron.core.models.mimo.config.role import RankRole
from megatron.core.models.mimo.model.base import MimoModel
from megatron.core.models.multimodal.llava_model import LLaVAModel
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.mlp import MLP
from megatron.core.transformer.module import Float16Module, MegatronModule
from megatron.core.transformer.moe.moe_layer_config import MoELayerConfig
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training.models.hybrid import HybridModelBuilder, HybridModelConfig
from megatron.training.state import TrainState
from megatron.training.training import (
    _hybrid_config_list_moe_logging_metadata,
    _hybrid_model_chunks_for_runtime_metrics,
    _hybrid_model_flops,
    num_floating_point_operations,
)
from tests.unit_tests.models.hybrid.external_layer import ExternalGainConfig, ExternalGainLayer
from tests.unit_tests.test_utilities import Utils
from tests.unit_tests.test_utilities import make_flops_test_layer as _bare
from tests.unit_tests.test_utilities import make_hybrid_flops_test_chunk as _chunk


@pytest.fixture
def pipeline_group():
    Utils.initialize_distributed()
    if torch.distributed.get_world_size() < 2:
        pytest.skip("Requires at least two ranks")
    group = torch.distributed.new_group(backend="gloo", timeout=timedelta(seconds=30))
    yield group
    torch.distributed.destroy_process_group(group)


@pytest.mark.parametrize("case", ["encoder-only", "unsupported", "unsupported-and-error"])
def test_pipeline_flops_status_reaches_every_rank(pipeline_group, case):
    config = TransformerConfig(num_layers=1, hidden_size=16, num_attention_heads=2)
    rank = torch.distributed.get_rank(pipeline_group)
    size = torch.distributed.get_world_size(pipeline_group)
    mlp = _bare(MLP, config, _fc1_dims=(16, 64), _fc2_dims=(64, 16))
    chunks = [_chunk(config, [mlp], post_process=False)]
    if rank == 0:
        chunks = (
            []
            if case == "encoder-only"
            else [_chunk(config, [_bare(UncountedGainLayer, config)], post_process=False)]
        )
    elif rank == 1 and case == "unsupported-and-error":
        # A malformed estimator is an error even when another stage is unsupported.
        chunks[0].estimate_flops = lambda **kwargs: -1

    kwargs = dict(total_real_tokens_in_batch=7, seqlen_squared_sum_in_batch=49)
    if case == "encoder-only":
        assert _hybrid_model_flops(chunks, pipeline_group, **kwargs) == 86_016 * (size - 1)
        return
    warning = pytest.warns(RuntimeWarning, match="UncountedGainLayer.*estimate_flops")
    with warning if rank == 0 else nullcontext():
        if case == "unsupported":
            assert math.isnan(_hybrid_model_flops(chunks, pipeline_group, **kwargs))
        else:
            with pytest.raises(ValueError, match="invalid FLOP estimate"):
                _hybrid_model_flops(chunks, pipeline_group, **kwargs)


def test_wrapped_router_metadata_reaches_encoder_ranks(pipeline_group):
    root = TransformerConfig(num_layers=1, hidden_size=16, num_attention_heads=2)
    router = MoELayerConfig.from_config(
        TransformerConfig(
            num_layers=1,
            hidden_size=16,
            num_attention_heads=2,
            num_moe_experts=4,
            moe_router_load_balancing_type="seq_aux_loss",
        )
    )
    model_config = HybridModelConfig(transformer=root)
    decoder = None
    if torch.distributed.get_rank(pipeline_group) != 0:
        decoder = _chunk(root, [], post_process=False)
        decoder.hybrid_layer_config_list = (router,)
        decoder.mtp_num_depths = 0
    wrapper = _bare(
        LLaVAModel,
        root,
        language_model=decoder,
        add_decoder=decoder is not None,
        pg_collection=ProcessGroupCollection(pp=pipeline_group),
    )
    chunks = _hybrid_model_chunks_for_runtime_metrics([wrapper], model_config)
    assert _hybrid_config_list_moe_logging_metadata(chunks) == (
        ["seq_load_balancing_loss"],
        1,
        1,
        0,
    )


def test_mimo_counts_one_language_pipeline_and_propagates_missing_estimates(pipeline_group):
    size = torch.distributed.get_world_size(pipeline_group)
    rank = torch.distributed.get_rank()
    encoder_size = size // 2
    language_size = size - encoder_size
    pp_size = 2 if language_size >= 4 and language_size % 2 == 0 else 1
    language = HyperCommGrid(
        [language_size // pp_size, pp_size], ["dp", "pp"], rank_offset=encoder_size, backend="gloo"
    )
    grids = {"vision": HyperCommGrid([encoder_size], ["dp"]), "language": language}
    pp_group = language.create_pg("pp")
    try:
        config = TransformerConfig(num_layers=1, hidden_size=16, num_attention_heads=2)
        role = RankRole.build(["vision"], grids)
        decoder = None
        if role.has_language_module:
            layer = _bare(MLP, config, _fc1_dims=(16, 64), _fc2_dims=(64, 16))
            hybrid = _chunk(config, [layer], post_process=False, pp_group=pp_group)
            mixed_precision = _bare(Float16Module, config, module=hybrid)
            decoder = _bare(DistributedDataParallel, config, module=mixed_precision)
        model = _bare(
            MimoModel,
            config,
            role=role,
            language_model=decoder,
            mimo_config=MimoModelConfig(
                language_model_spec=ModuleSpec(module=HybridModel),
                modality_submodules_spec={"vision": ModuleSpec(module=torch.nn.Identity)},
                module_to_grid_map=grids,
            ),
            pg_collection=ProcessGroupCollection(pp=pp_group),
        )
        chunks = _hybrid_model_chunks_for_runtime_metrics([model], config)
        kwargs = dict(batch_size=1, sequence_length=7, hybrid_models=chunks)
        assert num_floating_point_operations(config, **kwargs) == 86_016 * pp_size

        if rank == size - 1:
            hybrid.decoder.layers[0] = _bare(UncountedGainLayer, config)
        warning = pytest.warns(RuntimeWarning, match="UncountedGainLayer.*estimate_flops")
        with warning if rank == size - 1 else nullcontext():
            assert math.isnan(num_floating_point_operations(config, **kwargs))
    finally:
        language.destroy()


class UncountedGainLayer(ExternalGainLayer):
    """The same trainable external layer, before FLOP support has been added."""

    estimate_flops = MegatronModule.estimate_flops


@dataclass
class UncountedGainConfig(ExternalGainConfig):
    layer_type: ClassVar[type[MegatronModule]] = UncountedGainLayer


def test_small_hybrid_training_and_resume(pipeline_group, tmp_path):
    # Each test rank builds its own small CPU model, with real singleton groups.
    rank = torch.distributed.get_rank()
    group = None
    for peer in range(torch.distributed.get_world_size()):
        candidate = torch.distributed.new_group([peer], backend="gloo")
        if peer == rank:
            group = candidate
    try:
        groups = ProcessGroupCollection()
        for name in (
            "tp",
            "cp",
            "pp",
            "embd",
            "pos_embd",
            "dp",
            "dp_cp",
            "mp",
            "ep",
            "expt_tp",
            "expt_dp",
            "expt_dp_cp",
            "tp_ep",
            "tp_cp",
        ):
            setattr(groups, name, group)
        root = ExternalGainConfig(
            num_layers=2, hidden_size=16, num_attention_heads=2, use_cpu_initialization=True
        )
        config = HybridModelConfig(
            transformer=root, hybrid_layer_config_list=[root, root], vocab_size=32
        )
        model = HybridModelBuilder(config).build_model(
            groups, pre_process=False, post_process=False
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        state = TrainState()
        inputs = torch.arange(112, dtype=torch.float32).reshape(7, 1, 16) / 112

        def step():
            optimizer.zero_grad()
            model.set_input_tensor(inputs)
            output = model(None, None, None)
            loss = output.square().mean()
            assert torch.isfinite(loss)
            loss.backward()
            assert all(
                p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
            )
            optimizer.step()
            chunks = _hybrid_model_chunks_for_runtime_metrics([model], config)
            flops = num_floating_point_operations(
                config, 1, sequence_length=7, hybrid_models=chunks
            )
            assert flops == 864
            state.iteration += 1
            state.num_floating_point_operations_so_far += flops
            return loss.detach()

        before = next(model.parameters()).detach().clone()
        step()
        step()
        assert not torch.equal(before, next(model.parameters()))
        path = tmp_path / "resume.pt"
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "train_state": state.state_dict(),
            },
            path,
        )
        expected_loss = step()
        expected_weights = {key: value.clone() for key, value in model.state_dict().items()}
        saved = torch.load(path, weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        state.load_state_dict(saved["train_state"])
        assert state.iteration == 2
        assert torch.equal(step(), expected_loss)
        assert all(
            torch.equal(value, expected_weights[key]) for key, value in model.state_dict().items()
        )
        assert state.iteration == 3
        assert state.num_floating_point_operations_so_far == 3 * 864
    finally:
        torch.distributed.destroy_process_group(group)
