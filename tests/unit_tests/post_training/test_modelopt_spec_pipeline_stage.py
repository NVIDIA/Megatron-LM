# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""The ModelOpt GPT spec and its builders keep the layers of the pipeline stage they are given."""

import pytest
import torch

from megatron.core import parallel_state
from megatron.core.hyper_comm_grid import HyperCommGrid
from megatron.core.post_training.modelopt.gpt.model_specs import (
    get_gpt_modelopt_layer_spec,
    get_gpt_modelopt_spec,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.moe.moe_layer import MoESubmodules
from megatron.core.transformer.spec_utils import get_submodules
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils

PP_SIZE = 2
VOCAB_SIZE = 128
SEQUENCE_LENGTH = 32

# Three layers split 1 + 2 over two pipeline stages; layers 1 and 3 are MoE.
UNEVEN_SPLIT = {
    "num_layers": 3,
    "num_layers_in_first_pipeline_stage": 1,
    "moe_layer_freq": [1, 0, 1],
}
# Four layers over two pipeline stages with two virtual stages each, one layer per virtual
# stage; layers 1 and 4 are MoE. Virtual stage v of pipeline rank p holds layer 2 * v + p + 1.
VIRTUAL_PIPELINE = {
    "num_layers": 4,
    "virtual_pipeline_model_parallel_size": 2,
    "moe_layer_freq": [1, 0, 0, 1],
}
# Three layers and the embedding (or the loss) as one more unit of the split, over two pipeline
# stages with two virtual stages each: one unit per virtual stage, so the chunk that holds the
# embedding (or the loss) builds no layer. Layers 1 and 3 are MoE.
EMBEDDING_IN_SPLIT = {
    "num_layers": 3,
    "virtual_pipeline_model_parallel_size": 2,
    "account_for_embedding_in_pipeline_split": True,
    "moe_layer_freq": [1, 0, 1],
}
LOSS_IN_SPLIT = {
    "num_layers": 3,
    "virtual_pipeline_model_parallel_size": 2,
    "account_for_loss_in_pipeline_split": True,
    "moe_layer_freq": [1, 0, 1],
}

# Layer numbers each pipeline rank builds for three dense layers split 1 + 2.
DENSE_STAGE_LAYER_NUMBERS = [[1], [2, 3]]


@pytest.fixture(autouse=True)
def padded_vocab_size(run_config):
    """The builders read the padded vocabulary size from the run's tokenizer settings."""
    run_config.tokenizer.padded_vocab_size = VOCAB_SIZE


def _forbid_global_pipeline_rank(monkeypatch):
    def forbidden():
        raise RuntimeError("the global pipeline rank was read")

    monkeypatch.setattr(parallel_state, "get_pipeline_model_parallel_rank", forbidden)


def _moe_config(**kwargs):
    return TransformerConfig(
        hidden_size=64,
        num_attention_heads=4,
        num_moe_experts=2,
        pipeline_model_parallel_size=PP_SIZE,
        pipeline_dtype=torch.bfloat16,
        **kwargs,
    )


def _is_moe(layer_spec):
    return isinstance(get_submodules(layer_spec.submodules.mlp), MoESubmodules)


@pytest.mark.parametrize(
    "config_kwargs, vp_stage, pp_rank, expected_is_moe",
    [
        pytest.param(UNEVEN_SPLIT, None, 0, [True], id="uneven-pp0"),
        pytest.param(UNEVEN_SPLIT, None, 1, [False, True], id="uneven-pp1"),
        pytest.param(VIRTUAL_PIPELINE, 0, 0, [True], id="virtual-vp0-pp0"),
        pytest.param(VIRTUAL_PIPELINE, 0, 1, [False], id="virtual-vp0-pp1"),
        pytest.param(VIRTUAL_PIPELINE, 1, 0, [False], id="virtual-vp1-pp0"),
        pytest.param(VIRTUAL_PIPELINE, 1, 1, [True], id="virtual-vp1-pp1"),
        pytest.param(EMBEDDING_IN_SPLIT, 0, 0, [], id="embedding-vp0-pp0"),
        pytest.param(EMBEDDING_IN_SPLIT, 1, 0, [False], id="embedding-vp1-pp0"),
        pytest.param(LOSS_IN_SPLIT, 0, 1, [False], id="loss-vp0-pp1"),
        pytest.param(LOSS_IN_SPLIT, 1, 1, [], id="loss-vp1-pp1"),
    ],
)
# get_gpt_modelopt_layer_spec is the entry point of a model config with transformations.
@pytest.mark.parametrize("get_spec", [get_gpt_modelopt_spec, get_gpt_modelopt_layer_spec])
def test_modelopt_spec_keeps_the_layers_of_the_given_stage(
    monkeypatch, get_spec, config_kwargs, vp_stage, pp_rank, expected_is_moe
):
    _forbid_global_pipeline_rank(monkeypatch)
    config = _moe_config(**config_kwargs)

    block_spec = get_spec(config, vp_stage=vp_stage, pp_rank=pp_rank)

    assert [_is_moe(layer_spec) for layer_spec in block_spec.layer_specs] == expected_is_moe


def test_modelopt_spec_without_pp_rank_uses_the_global_pipeline_rank(monkeypatch):
    monkeypatch.setattr(parallel_state, "get_pipeline_model_parallel_rank", lambda: 1)
    config = _moe_config(**UNEVEN_SPLIT)

    block_spec = get_gpt_modelopt_spec(config)

    assert [_is_moe(layer_spec) for layer_spec in block_spec.layer_specs] == [False, True]


def _dense_config():
    return TransformerConfig(
        num_layers=3,
        hidden_size=64,
        num_attention_heads=4,
        pipeline_model_parallel_size=PP_SIZE,
        num_layers_in_first_pipeline_stage=1,
        pipeline_dtype=torch.bfloat16,
        use_cpu_initialization=True,
        perform_initialization=False,
    )


def _build_with_gpt_model_builder(config, pg_collection, monkeypatch):
    from megatron.training.models.gpt import GPTModelBuilder, GPTModelConfig

    model_config = GPTModelConfig(
        transformer=config,
        vocab_size=VOCAB_SIZE,
        restore_modelopt_state=True,
        use_arbitrary_attention_mask=False,
    )
    return GPTModelBuilder(model_config).build_model(pg_collection)


def _build_with_transformations(config, pg_collection, monkeypatch):
    from megatron.training.models.gpt import GPTModelBuilder, GPTModelConfig
    from megatron.training.models.transforms import ModelTransformConfig

    model_config = GPTModelConfig(
        transformer=config, vocab_size=VOCAB_SIZE, transformations=ModelTransformConfig()
    )
    return GPTModelBuilder(model_config).build_model(pg_collection)


BUILDERS = [
    pytest.param(_build_with_gpt_model_builder, id="GPTModelBuilder"),
    pytest.param(_build_with_transformations, id="GPTModelBuilder-transformations"),
]


class TestModelOptBuildersOnTheirOwnPipelineGrid:
    """A builder given a PP=2 collection builds its stage while the global grid has PP=1."""

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize("forbid_global_pipeline_rank", [True, False])
    @pytest.mark.parametrize("build", BUILDERS)
    def test_builder_builds_the_stage_of_its_collection(
        self, monkeypatch, build, forbid_global_pipeline_rank
    ):
        if Utils.world_size % PP_SIZE != 0:
            pytest.skip(f"needs a world size divisible by {PP_SIZE}")
        # The global grid has one pipeline stage, so reading it selects stage 0 on every rank.
        Utils.initialize_model_parallel()
        model_parallel_cuda_manual_seed(123)
        grid = HyperCommGrid([1, 1, PP_SIZE, Utils.world_size // PP_SIZE], ["tp", "cp", "pp", "dp"])
        try:
            pg_collection = ProcessGroupCollection(
                tp=grid.create_pg("tp"), cp=grid.create_pg("cp"), pp=grid.create_pg("pp"), embd=None
            )
            pp_rank = pg_collection.pp.rank()

            if forbid_global_pipeline_rank:
                _forbid_global_pipeline_rank(monkeypatch)
            model = build(_dense_config(), pg_collection, monkeypatch)

            layer_numbers = [layer.layer_number for layer in model.decoder.layers]
            assert layer_numbers == DENSE_STAGE_LAYER_NUMBERS[pp_rank], f"{pp_rank=}"
        finally:
            grid.destroy()
