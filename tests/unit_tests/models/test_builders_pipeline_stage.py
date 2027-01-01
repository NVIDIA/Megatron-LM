# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Model builders build the pipeline stage of the process-group collection they are given."""

import json
from argparse import Namespace
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch

from megatron.core import parallel_state
from megatron.core.hyper_comm_grid import HyperCommGrid
from megatron.core.pipeline_parallel.utils import is_pp_first_stage, is_pp_last_stage
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.heterogeneous.heterogeneous_config import (
    HeterogeneousTransformerConfig,
)
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils

PP_SIZE = 2
VOCAB_SIZE = 128
SEQUENCE_LENGTH = 32

# Three layers split 1 + 2 over two pipeline stages. For each pipeline rank: (layer number,
# whether the layer has an MLP) of every layer it builds. In the heterogeneous config the last
# layer has no MLP.
STAGE_LAYERS = [[(1, True)], [(2, True), (3, False)]]
DENSE_STAGE_LAYERS = [[(1, True)], [(2, True), (3, True)]]


@pytest.fixture(autouse=True)
def padded_vocab_size(run_config):
    """The builders read the padded vocabulary size from the run's tokenizer settings."""
    run_config.tokenizer.padded_vocab_size = VOCAB_SIZE


def _heterogeneous_config():
    attention = {"no_op": False, "replace_with_linear": False, "num_query_groups": 4}
    mlp = {"no_op": False, "replace_with_linear": False, "ffn_hidden_size": 128}
    no_mlp = {"no_op": True, "replace_with_linear": False, "ffn_hidden_size": None}
    block_configs = [
        {"attention": attention, "mlp": mlp},
        {"attention": attention, "mlp": mlp},
        {"attention": attention, "mlp": no_mlp},
    ]
    return HeterogeneousTransformerConfig(
        num_layers=3,
        hidden_size=64,
        num_attention_heads=4,
        normalization="RMSNorm",
        transformer_impl="local",
        pipeline_model_parallel_size=PP_SIZE,
        num_layers_in_first_pipeline_stage=1,
        pipeline_dtype=torch.bfloat16,
        use_cpu_initialization=True,
        perform_initialization=False,
        heterogeneous_layers_config_encoded_json=json.dumps({"block_configs": block_configs}),
    )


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


def _model_args(**overrides):
    """The arguments the builders read to construct a GPT model with a heterogeneous spec."""
    args = Namespace(
        spec=None,
        transformer_impl="local",
        experimental_attention_variant=None,
        num_experts=None,
        # Any path selects the heterogeneous spec; the config carries the block configs.
        heterogeneous_layers_config_path="block_configs.json",
        mtp_num_layers=None,
        max_position_embeddings=SEQUENCE_LENGTH,
        fp16_lm_cross_entropy=False,
        untie_embeddings_and_output_weights=True,
        position_embedding_type="rope",
        rotary_percent=1.0,
        rotary_base=10000,
        use_rope_scaling=False,
        rope_scaling_factor=8.0,
    )
    vars(args).update(overrides)
    return args


def _build_with_gpt_builder(config, pg_collection, monkeypatch):
    from gpt_builders import gpt_builder

    return gpt_builder(
        _model_args(),
        is_pp_first_stage(pg_collection.pp),
        is_pp_last_stage(pg_collection.pp),
        config=config,
        pg_collection=pg_collection,
    )


def _build_with_gpt_model_builder(config, pg_collection, monkeypatch):
    from megatron.training.models.gpt import GPTModelBuilder, GPTModelConfig

    model_config = GPTModelConfig(transformer=config, vocab_size=VOCAB_SIZE)
    return GPTModelBuilder(model_config).build_model(pg_collection)


def _build_with_modelopt_restore(config, pg_collection, monkeypatch):
    from megatron.training.models.gpt import GPTModelBuilder, GPTModelConfig

    model_config = GPTModelConfig(
        transformer=config,
        vocab_size=VOCAB_SIZE,
        restore_modelopt_state=True,
        use_arbitrary_attention_mask=False,
    )
    return GPTModelBuilder(model_config).build_model(pg_collection)


def _build_with_modelopt_transformations(config, pg_collection, monkeypatch):
    from megatron.training.models.gpt import GPTModelBuilder, GPTModelConfig
    from megatron.training.models.transforms import ModelTransformConfig

    model_config = GPTModelConfig(
        transformer=config, vocab_size=VOCAB_SIZE, transformations=ModelTransformConfig()
    )
    return GPTModelBuilder(model_config).build_model(pg_collection)


# (builder, config factory, layers each pipeline rank builds)
BUILDERS = [
    pytest.param(_build_with_gpt_builder, _heterogeneous_config, STAGE_LAYERS, id="gpt_builder"),
    pytest.param(
        _build_with_gpt_model_builder, _heterogeneous_config, STAGE_LAYERS, id="GPTModelBuilder"
    ),
    # The ModelOpt GPT spec, through its two GPTModelBuilder entry points.
    pytest.param(
        _build_with_modelopt_restore,
        _dense_config,
        DENSE_STAGE_LAYERS,
        id="GPTModelBuilder-modelopt-restore",
    ),
    pytest.param(
        _build_with_modelopt_transformations,
        _dense_config,
        DENSE_STAGE_LAYERS,
        id="GPTModelBuilder-modelopt-transformations",
    ),
]


class TestBuildersOnTheirOwnPipelineGrid:
    """A builder given a PP=2 collection builds its stage while the global grid has PP=1."""

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize("forbid_global_pipeline_rank", [True, False])
    @pytest.mark.parametrize("build, make_config, stage_layers", BUILDERS)
    def test_builder_builds_the_stage_of_its_collection(
        self, monkeypatch, build, make_config, stage_layers, forbid_global_pipeline_rank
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

                def forbidden():
                    raise RuntimeError("the global pipeline rank was read")

                monkeypatch.setattr(parallel_state, "get_pipeline_model_parallel_rank", forbidden)
            model = build(make_config(), pg_collection, monkeypatch)

            layers = [
                (layer.layer_number, not isinstance(layer.mlp, IdentityOp))
                for layer in model.decoder.layers
            ]
            assert layers == stage_layers[pp_rank], f"{pp_rank=}"
        finally:
            grid.destroy()


def _moe_layout_config():
    """Four MoE layers in the layout Ettt|tL: three on the first stage and one on the last."""
    return TransformerConfig(
        num_layers=4,
        hidden_size=64,
        num_attention_heads=4,
        num_moe_experts=2,
        add_bias_linear=False,
        transformer_impl="local",
        pipeline_model_parallel_size=PP_SIZE,
        pipeline_model_parallel_layout="Ettt|tL",
        pipeline_dtype=torch.bfloat16,
        use_cpu_initialization=True,
        perform_initialization=False,
    )


def _moe_spec_from_gpt_builder(config, pg_collection):
    from gpt_builders import gpt_builder

    args = _model_args(
        heterogeneous_layers_config_path=None,
        num_experts=config.num_moe_experts,
        normalization="LayerNorm",
        qk_l2_norm=False,
    )
    with patch("gpt_builders.GPTModel") as gpt_model:
        gpt_builder(args, True, True, config=config, pg_collection=pg_collection)
    return gpt_model.call_args.kwargs["transformer_layer_spec"]


def _moe_spec_from_gpt_model_builder(config, pg_collection):
    from megatron.training.models.gpt import GPTModelBuilder, GPTModelConfig

    model_config = GPTModelConfig(transformer=config, vocab_size=VOCAB_SIZE)
    with patch("megatron.training.models.gpt.GPTModel") as gpt_model:
        GPTModelBuilder(model_config).build_model(
            pg_collection, pre_process=True, post_process=True
        )
    return gpt_model.call_args.kwargs["transformer_layer_spec"]


def _moe_spec_from_a_spec_function(config, pg_collection):
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_decoder_block_spec
    from megatron.training.models.gpt import GPTModelBuilder, GPTModelConfig

    def block_spec(model_config, vp_stage=None, pp_rank=None):
        return get_gpt_decoder_block_spec(
            model_config.transformer,
            use_transformer_engine=False,
            vp_stage=vp_stage,
            pp_rank=pp_rank,
        )

    model_config = GPTModelConfig(
        transformer=config, vocab_size=VOCAB_SIZE, transformer_layer_spec=block_spec
    )
    with patch("megatron.training.models.gpt.GPTModel") as gpt_model:
        GPTModelBuilder(model_config).build_model(
            pg_collection, pre_process=True, post_process=True
        )
    return gpt_model.call_args.kwargs["transformer_layer_spec"]


@pytest.mark.parametrize(
    "build_spec",
    [
        pytest.param(_moe_spec_from_gpt_builder, id="gpt_builder"),
        pytest.param(_moe_spec_from_gpt_model_builder, id="GPTModelBuilder"),
        pytest.param(_moe_spec_from_a_spec_function, id="GPTModelBuilder_spec_function"),
    ],
)
def test_moe_block_spec_keeps_the_layers_of_the_model_stage(monkeypatch, build_spec):
    """The MoE block spec of model pipeline rank 1 holds one layer while global rank 0 holds three.

    A spec sliced by the global rank would give the block three layers, numbered 4 to 6 from the
    model rank's offset, in a model of four layers.
    """
    monkeypatch.setattr(parallel_state, "get_pipeline_model_parallel_rank", lambda: 0)
    pg_collection = Mock()
    pg_collection.pp.rank.return_value = 1

    spec = build_spec(_moe_layout_config(), pg_collection)

    assert len(spec.layer_specs) == 1


@pytest.mark.parametrize(
    "args_overrides, spec_builder",
    [
        pytest.param(
            {"experimental_attention_variant": "gated_delta_net"},
            "get_transformer_block_with_experimental_attention_variant_spec",
            id="experimental_attention_variant",
        ),
        pytest.param({"num_experts": 4}, "get_gpt_decoder_block_spec", id="moe"),
        pytest.param({}, "get_gpt_heterogeneous_layer_spec", id="heterogeneous"),
    ],
)
@pytest.mark.parametrize("has_collection", [True, False])
def test_gpt_builder_passes_its_pipeline_position(args_overrides, spec_builder, has_collection):
    """gpt_builder gives each block spec its stage; without a collection, the global one."""
    from gpt_builders import gpt_builder

    if has_collection:
        pg_collection = Mock()
        pg_collection.pp.rank.return_value = 1
    else:
        pg_collection = None
    args = _model_args(
        normalization="RMSNorm", qk_l2_norm=False, mtp_num_layers=1, **args_overrides
    )

    # The mocked block spec has no layers, so the MTP block takes the plain layer spec.
    # A live run reads the rank of its pipeline group; the Mock group stands in for one.
    with (
        patch("gpt_builders.get_pg_rank", side_effect=lambda group: group.rank()),
        patch("gpt_builders.GPTModel"),
        patch(f"gpt_builders.{spec_builder}") as block_spec,
        patch("gpt_builders._get_transformer_layer_spec"),
        patch("gpt_builders.get_gpt_mtp_block_spec") as mtp_block_spec,
    ):
        gpt_builder(args, True, True, vp_stage=0, config=MagicMock(), pg_collection=pg_collection)

    expected_pp_rank = 1 if has_collection else None
    assert block_spec.call_args.kwargs["vp_stage"] == 0
    assert block_spec.call_args.kwargs["pp_rank"] == expected_pp_rank
    assert mtp_block_spec.call_args.kwargs["pp_rank"] == expected_pp_rank


@pytest.mark.parametrize(
    "args_overrides, spec_builder",
    [
        pytest.param(
            {"experimental_attention_variant": "gated_delta_net"},
            "get_transformer_block_with_experimental_attention_variant_spec",
            id="experimental_attention_variant",
        ),
        pytest.param({"num_experts": 4}, "get_gpt_decoder_block_spec", id="moe"),
        pytest.param({}, "get_gpt_heterogeneous_layer_spec", id="heterogeneous"),
        pytest.param(
            {"heterogeneous_layers_config_path": None}, "_get_transformer_layer_spec", id="dense"
        ),
    ],
)
@pytest.mark.parametrize("mtp_num_layers", [None, 1])
def test_gpt_builder_offline_with_none_pp_group(args_overrides, spec_builder, mtp_num_layers):
    """Offline, gpt_builder chooses its specs with pp_rank=0 when the pipeline group is None."""
    from gpt_builders import gpt_builder

    pg_collection = ProcessGroupCollection(tp=None, cp=None, pp=None, embd=None)
    args = _model_args(
        normalization="RMSNorm", qk_l2_norm=False, mtp_num_layers=mtp_num_layers, **args_overrides
    )

    # The dense path builds its layer spec with _get_transformer_layer_spec, which the other
    # paths use only for the MTP block.
    with (
        patch("torch.distributed.is_initialized", return_value=False),
        patch("gpt_builders.GPTModel") as gpt_model,
        patch("gpt_builders._get_transformer_layer_spec") as plain_layer_spec,
        patch("gpt_builders.get_gpt_mtp_block_spec") as mtp_block_spec,
    ):
        if spec_builder == "_get_transformer_layer_spec":
            layer_spec = plain_layer_spec
            gpt_builder(
                args, True, True, vp_stage=0, config=MagicMock(), pg_collection=pg_collection
            )
        else:
            with patch(f"gpt_builders.{spec_builder}") as layer_spec:
                gpt_builder(
                    args, True, True, vp_stage=0, config=MagicMock(), pg_collection=pg_collection
                )

    # A single offline process is the first and only pipeline stage.
    assert gpt_model.call_args.kwargs["pg_collection"] is pg_collection
    layer_spec.assert_called()
    # Every block spec builder takes the pipeline rank; the plain layer spec does not.
    if spec_builder != "_get_transformer_layer_spec":
        assert layer_spec.call_args_list[0].kwargs["pp_rank"] == 0
    if mtp_num_layers:
        assert mtp_block_spec.call_args.kwargs["pp_rank"] == 0
    else:
        mtp_block_spec.assert_not_called()
