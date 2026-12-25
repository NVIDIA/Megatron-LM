# Copyright (c) 2024-2026, NVIDIA CORPORATION. All rights reserved.
import inspect
import logging
import tempfile
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from packaging.version import Version

from megatron.core import _rank_utils, dist_checkpointing, parallel_state
from megatron.core.dist_checkpointing.layer_key_aliases import remap_sharded_state_dict_for_load
from megatron.core.dist_checkpointing.mapping import ShardedTensor
from megatron.core.dist_checkpointing.optimizer import make_sharded_optimizer_tensor
from megatron.core.inference.contexts import StaticInferenceContext
from megatron.core.inference.utils import InferenceMode
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_decoder_block_spec,
    get_gpt_layer_with_transformer_engine_spec,
)
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.ops.ssm.gated_delta.gdn import GatedDeltaNet
from megatron.core.post_training.modelopt.gpt.model_specs import (
    get_gpt_modelopt_layer_spec,
    get_gpt_modelopt_mtp_layer_spec,
    get_gpt_modelopt_spec,
)
from megatron.core.post_training.modelopt.gpt.state_dict_hooks import (
    mcore_gpt_load_te_state_dict_pre_hook,
)
from megatron.core.post_training.modelopt.hybrid.model_specs import get_hybrid_stack_modelopt_spec
from megatron.core.post_training.modelopt.layers import Linear, Norm, RealQuantTransformerLayer
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.layers import ColumnParallelLinear, RowParallelLinear
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.experimental_attention_variant.dsa import DSAIndexer, DSAttention
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.moe.moe_layer import MoESubmodules
from megatron.core.transformer.multi_latent_attention import MLASelfAttention
from megatron.core.transformer.multi_token_prediction import (
    MultiTokenPredictionBlock,
    MultiTokenPredictionLayer,
)
from megatron.core.transformer.spec_utils import get_submodules
from megatron.core.transformer.transformer_config import MLATransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer
from megatron.core.utils import get_te_version
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.test_utilities import Utils


def model_forward(model: torch.nn.Module, config: TransformerConfig, micro_batch_size: int = 2):
    inference_context: StaticInferenceContext = StaticInferenceContext(
        max_batch_size=micro_batch_size, max_sequence_length=model.max_sequence_length
    )
    prompt_length = model.max_sequence_length - 1

    with InferenceMode.active():
        # load-context/first-output-token, step/generate
        for offset in (0, prompt_length):
            if offset == 0:
                sequence_length = prompt_length
            else:
                sequence_length = 1
            inference_context.sequence_len_offset = offset

            data = list(range(sequence_length))
            input_ids = torch.tensor(data, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()
            position_ids = (
                torch.tensor(data, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()
            )
            attention_mask = torch.ones(
                (micro_batch_size, 1, sequence_length, sequence_length), dtype=bool
            ).cuda()

            logits = model.forward(
                input_ids=input_ids,
                position_ids=position_ids,
                attention_mask=attention_mask,
                inference_context=inference_context,
                runtime_gather_output=True,
            )

            assert logits.shape[0] == micro_batch_size
            # StaticInferenceContext always sets materialize_only_last_token_logits=True.
            assert logits.shape[1] == 1
            assert logits.shape[2] == model.vocab_size


class TestModelOptGPTModel:

    _test_inference = True

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        self._dist_checkpoint_name = "standard_gpt_model"

        transformer_config = TransformerConfig(
            num_layers=2, hidden_size=12, num_attention_heads=4, use_cpu_initialization=True
        )
        self.default_model = GPTModel(
            config=transformer_config,
            transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(),
            vocab_size=100,
            max_sequence_length=4,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )
        # Ensure that a GPTModel can be built with the modelopt spec.
        self.modelopt_model = GPTModel(
            config=transformer_config,
            transformer_layer_spec=get_gpt_modelopt_spec(
                transformer_config, remap_te_layernorm=True
            ),
            vocab_size=100,
            max_sequence_length=4,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )

    def test_sharded_state_dict_restore(self, tmp_path_dist_ckpt):
        """Save with the default TE spec and restore using the ModelOpt spec."""
        _dist_checkpoint_name = "default_model"
        metadata = {
            "dp_cp_group": parallel_state.get_data_parallel_group(with_context_parallel=True)
        }
        te_fused_sharded_state_dict = self.default_model.sharded_state_dict(metadata=metadata)
        modelopt_sharded_state_dict = self.modelopt_model.sharded_state_dict(metadata=metadata)

        with TempNamedDir(tmp_path_dist_ckpt / _dist_checkpoint_name, sync=True) as tmpdirname:
            dist_checkpointing.save(te_fused_sharded_state_dict, tmpdirname)
            state_dict = dist_checkpointing.load(modelopt_sharded_state_dict, tmpdirname)
            self.modelopt_model.load_state_dict(state_dict)

    def test_inference(self):
        if not self._test_inference:
            return
        config: TransformerConfig = self.modelopt_model.config
        model = self.modelopt_model.cuda()
        model_forward(model, config)

    def test_legacy_checkpoint_load_and_canonical_save(self, tmp_path_dist_ckpt):
        """Load real legacy weights and Adam moments, then save under canonical keys."""
        model = self.modelopt_model
        metadata = {
            "dp_cp_group": parallel_state.get_data_parallel_group(with_context_parallel=True)
        }
        # Distinct, rank-independent values so every DP replica expects the stored weights.
        with torch.no_grad():
            for i, param in enumerate(model.parameters()):
                param.fill_(i + 1)
        expected = {name: param.detach().clone() for name, param in model.named_parameters()}

        # Reproduce the old ModelOpt spec's checkpoint naming for the fixture only.
        originals = []
        try:
            for module in model.modules():
                submodules = getattr(module, "submodules_config", None)
                if getattr(submodules, "sharded_state_dict_keys_map", None):
                    originals.append((module, submodules))
                    module.submodules_config = replace(submodules, sharded_state_dict_keys_map={})
            legacy_sd = model.sharded_state_dict(metadata=metadata)
        finally:
            for module, submodules in originals:
                module.submodules_config = submodules

        def optimizer_template(model_sd, value):
            return {
                name: make_sharded_optimizer_tensor(
                    shard, torch.full_like(shard.data, value), "optimizer.state.exp_avg"
                )
                for name, shard in model_sd.items()
                if isinstance(shard, ShardedTensor)
            }

        canonical_keys = {
            shard.key
            for shard in model.sharded_state_dict(metadata=metadata).values()
            if isinstance(shard, ShardedTensor)
        }
        with (
            TempNamedDir(tmp_path_dist_ckpt / "legacy_keys", sync=True) as legacy_dir,
            TempNamedDir(tmp_path_dist_ckpt / "canonical_keys", sync=True) as canonical_dir,
        ):
            dist_checkpointing.save(
                {"model": legacy_sd, "optimizer": optimizer_template(legacy_sd, 0.25)}, legacy_dir
            )
            with torch.no_grad():
                for param in model.parameters():
                    param.fill_(-100)

            model_sd = model.sharded_state_dict(metadata=metadata)
            request = {"model": model_sd, "optimizer": optimizer_template(model_sd, 0)}
            remap_sharded_state_dict_for_load([model], request, legacy_dir)
            loaded = dist_checkpointing.load(request, legacy_dir, strict="raise_all")
            model.load_state_dict(loaded["model"])
            for name, param in model.named_parameters():
                torch.testing.assert_close(param, expected[name], rtol=0, atol=0)
            for value in loaded["optimizer"].values():
                torch.testing.assert_close(value, torch.full_like(value, 0.25), rtol=0, atol=0)

            # A fresh save template still uses canonical keys without a cleanup call.
            dist_checkpointing.save(
                {"model": model.sharded_state_dict(metadata=metadata)}, canonical_dir
            )
            assert canonical_keys <= dist_checkpointing.load_tensors_metadata(canonical_dir).keys()

    def teardown_method(self, method):
        Utils.destroy_model_parallel()


class TestModelOptMLAMoE(TestModelOptGPTModel):

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)

        # Early version of TE DotProductAttention does not support
        # q, k, v to have different shapes.
        self._test_inference = get_te_version() > Version("1.10")

        transformer_config = MLATransformerConfig(
            num_layers=2,
            hidden_size=512,
            num_attention_heads=8,
            add_bias_linear=False,
            num_moe_experts=2,
            moe_layer_freq=[0, 1],
            moe_ffn_hidden_size=128,
            moe_shared_expert_intermediate_size=128,
            moe_token_dispatcher_type="alltoall",
            qk_layernorm=True,
            use_cpu_initialization=True,
        )
        default_spec = get_gpt_decoder_block_spec(transformer_config, use_transformer_engine=True)
        self.default_model = GPTModel(
            config=transformer_config,
            transformer_layer_spec=default_spec,
            vocab_size=100,
            max_sequence_length=8,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )
        modelopt_spec = get_gpt_modelopt_spec(transformer_config, remap_te_layernorm=True)
        # Ensure that a GPTModel can be built with the modelopt spec.
        self.modelopt_model = GPTModel(
            config=transformer_config,
            transformer_layer_spec=modelopt_spec,
            vocab_size=100,
            max_sequence_length=8,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )


class TestModelOptLlama4MoE(TestModelOptGPTModel):

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)

        # Early version of TE DotProductAttention does not support
        # q, k, v to have different shapes.
        self._test_inference = get_te_version() > Version("1.10")

        transformer_config = TransformerConfig(
            num_layers=2,
            hidden_size=512,
            num_attention_heads=8,
            add_bias_linear=False,
            num_moe_experts=2,
            moe_layer_freq=[0, 1],
            moe_ffn_hidden_size=128,
            moe_shared_expert_intermediate_size=128,
            moe_token_dispatcher_type="alltoall",
            qk_layernorm=True,
            qk_l2_norm=True,
            use_cpu_initialization=True,
        )
        default_spec = get_gpt_decoder_block_spec(
            transformer_config, use_transformer_engine=True, qk_l2_norm=True
        )
        self.default_model = GPTModel(
            config=transformer_config,
            transformer_layer_spec=default_spec,
            vocab_size=100,
            max_sequence_length=8,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )
        modelopt_spec = get_gpt_modelopt_spec(
            transformer_config, remap_te_layernorm=True, qk_l2_norm=True
        )
        # Ensure that a GPTModel can be built with the modelopt spec.
        self.modelopt_model = GPTModel(
            config=transformer_config,
            transformer_layer_spec=modelopt_spec,
            vocab_size=100,
            max_sequence_length=8,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )


class TestModelOptHybridModel(TestModelOptGPTModel):

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        transformer_config = TransformerConfig(
            num_layers=3, hidden_size=256, num_attention_heads=4, use_cpu_initialization=True
        )

        # A Hybrid HybridModel using fused-TE spec (default)
        self.default_model = HybridModel(
            config=transformer_config,
            hybrid_stack_spec=hybrid_stack_spec,
            vocab_size=100,
            max_sequence_length=4,
            hybrid_layer_pattern="M*-",
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )

        # A Hybrid HybridModel using ModelOpt spec (local + TENorm).
        self.modelopt_model = HybridModel(
            config=transformer_config,
            hybrid_stack_spec=get_hybrid_stack_modelopt_spec(remap_te_layernorm=True),
            vocab_size=100,
            max_sequence_length=4,
            hybrid_layer_pattern="M*-",
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )

    def test_mhc_mtp_construction(self):
        """The local ModelOpt Hybrid spec provides the split mHC MTP projections."""
        config = TransformerConfig(
            num_layers=1,
            hidden_size=32,
            num_attention_heads=4,
            use_cpu_initialization=True,
            enable_mhc_connections=True,
            mhc_num_residual_streams=2,
            mhc_sinkhorn_iterations=3,
            hidden_dropout=0.0,
            mtp_num_layers=1,
        )
        model = HybridModel(
            config=config,
            hybrid_stack_spec=get_hybrid_stack_modelopt_spec(),
            vocab_size=64,
            max_sequence_length=8,
            hybrid_layer_pattern="-/-",
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )

        mtp_layer = model.mtp.layers[0]
        assert mtp_layer.e_proj is not None
        assert mtp_layer.h_proj is not None
        assert mtp_layer.eh_proj is None
        parameter_names = {name for name, _ in model.named_parameters()}
        assert any(name.startswith("mtp.layers.0.e_proj.") for name in parameter_names)
        assert any(name.startswith("mtp.layers.0.h_proj.") for name in parameter_names)


def test_get_gpt_modelopt_spec_interface():
    # Get the function signature
    sig = inspect.signature(get_gpt_modelopt_spec)

    # Define the expected signature
    expected_params = {
        "config": inspect.Parameter.POSITIONAL_OR_KEYWORD,
        "local_core_attention": inspect.Parameter.POSITIONAL_OR_KEYWORD,
        "remap_te_layernorm": inspect.Parameter.POSITIONAL_OR_KEYWORD,
        "real_quant_cfg": inspect.Parameter.POSITIONAL_OR_KEYWORD,
        "qk_l2_norm": inspect.Parameter.POSITIONAL_OR_KEYWORD,
        "use_arbitrary_attention_mask": inspect.Parameter.POSITIONAL_OR_KEYWORD,
        "vp_stage": inspect.Parameter.POSITIONAL_OR_KEYWORD,
        "pp_rank": inspect.Parameter.POSITIONAL_OR_KEYWORD,
    }

    expected_defaults = {
        "local_core_attention": False,
        "remap_te_layernorm": False,
        "real_quant_cfg": "None",
        "qk_l2_norm": False,
        "use_arbitrary_attention_mask": False,
        "vp_stage": None,
        "pp_rank": None,
    }

    # Check expected parameters are in function signature
    for param_name, param_kind in expected_params.items():
        assert param_name in sig.parameters, f"Unexpected parameter: {param_name}"
        assert (
            param_kind is sig.parameters[param_name].kind
        ), f"Wrong kind for parameter: {param_name}"

    # Check default values
    sig_defaults = {
        k: v.default for k, v in sig.parameters.items() if v.default is not inspect.Parameter.empty
    }
    for k, v in expected_defaults.items():
        assert (
            k in sig_defaults and v == sig_defaults[k]
        ), f"Default value of {sig_defaults[k]} does not match the expected value of {v} for parameter {k}."


def test_get_hybrid_stack_modelopt_spec_interface():
    # Get the function signature
    sig = inspect.signature(get_hybrid_stack_modelopt_spec)

    # Define the expected signature
    expected_params = {
        "local_core_attention": inspect.Parameter.POSITIONAL_OR_KEYWORD,
        "remap_te_layernorm": inspect.Parameter.POSITIONAL_OR_KEYWORD,
        "use_default_te_spec": inspect.Parameter.POSITIONAL_OR_KEYWORD,
    }

    expected_defaults = {
        "local_core_attention": False,
        "remap_te_layernorm": False,
        "use_default_te_spec": False,
    }

    # Check expected parameters are in function signature
    for param_name, param_kind in expected_params.items():
        assert param_name in sig.parameters, f"Unexpected parameter: {param_name}"
        assert (
            param_kind is sig.parameters[param_name].kind
        ), f"Wrong kind for parameter: {param_name}"

    # Check default values
    sig_defaults = {
        k: v.default for k, v in sig.parameters.items() if v.default is not inspect.Parameter.empty
    }
    for k, v in expected_defaults.items():
        assert (
            k in sig_defaults and v == sig_defaults[k]
        ), f"Default value of {sig_defaults[k]} does not match the expected value of {v} for parameter {k}."


def test_get_hybrid_stack_modelopt_spec_use_default_te_spec():
    """Test that use_default_te_spec=True returns the standard hybrid_stack_spec."""
    spec = get_hybrid_stack_modelopt_spec(use_default_te_spec=True)
    assert spec is hybrid_stack_spec


def test_get_hybrid_stack_modelopt_spec_local_feature_specs():
    """The local ModelOpt HybridStack spec covers all HybridModel layer families."""
    spec = get_hybrid_stack_modelopt_spec()
    submodules = spec.submodules

    gdn_layer = submodules.gdn_layer
    assert gdn_layer.module is TransformerLayer
    assert gdn_layer.submodules.input_layernorm is Norm
    assert gdn_layer.submodules.self_attention.module is GatedDeltaNet
    assert gdn_layer.submodules.self_attention.submodules.in_proj is ColumnParallelLinear
    assert gdn_layer.submodules.self_attention.submodules.out_norm is Norm
    assert gdn_layer.submodules.self_attention.submodules.out_proj is RowParallelLinear

    dsa_layer = submodules.dsa_layer
    assert dsa_layer.module is TransformerLayer
    assert dsa_layer.submodules.input_layernorm is Norm
    assert dsa_layer.submodules.self_attention.module is MLASelfAttention
    assert dsa_layer.submodules.self_attention.submodules.q_layernorm is IdentityOp
    assert dsa_layer.submodules.self_attention.submodules.kv_layernorm is IdentityOp
    dsa_attention = dsa_layer.submodules.self_attention.submodules.core_attention
    assert dsa_attention.module is DSAttention
    indexer = dsa_attention.submodules.indexer
    assert indexer.module is DSAIndexer
    assert indexer.submodules.linear_wq_b is Linear
    assert "parallel_mode" in inspect.signature(indexer.submodules.linear_wq_b).parameters
    assert indexer.submodules.linear_wk is Linear
    assert indexer.submodules.k_norm is Norm
    assert indexer.submodules.linear_weights_proj is Linear

    mtp_block_spec = submodules.mtp_block_spec
    assert mtp_block_spec.module is MultiTokenPredictionBlock
    mtp_layer_spec = mtp_block_spec.submodules.layer_specs[0]
    assert mtp_layer_spec.module is MultiTokenPredictionLayer
    assert mtp_layer_spec.submodules.enorm is Norm
    assert mtp_layer_spec.submodules.hnorm is Norm
    assert mtp_layer_spec.submodules.eh_proj is ColumnParallelLinear
    assert mtp_layer_spec.submodules.e_proj is ColumnParallelLinear
    assert mtp_layer_spec.submodules.h_proj is ColumnParallelLinear
    assert mtp_layer_spec.submodules.layer_norm is Norm


def test_get_hybrid_stack_modelopt_spec_remaps_gdn_layernorm():
    """GDN local spec can load checkpoints saved from the fused TE GDN spec."""
    spec = get_hybrid_stack_modelopt_spec(remap_te_layernorm=True)
    assert spec.submodules.gdn_layer.submodules.sharded_state_dict_keys_map == {
        'input_layernorm.': 'self_attention.in_proj.layer_norm_'
    }


def test_modelopt_linear_accepts_duplicated_parallel_mode():
    """ModelOpt Linear supports duplicated TELinear-compatible construction."""
    config = TransformerConfig(
        num_layers=1, hidden_size=4, num_attention_heads=1, use_cpu_initialization=True
    )
    linear = Linear(
        4, 4, config=config, init_method=config.init_method, bias=False, parallel_mode="duplicated"
    )

    assert linear.parallel_mode == "duplicated"
    assert linear.tp_group is None
    assert linear.weight.tensor_model_parallel is False

    with pytest.raises(ValueError, match="only supports parallel_mode"):
        Linear(4, 4, config=config, init_method=config.init_method, parallel_mode="column")


_GPT_MODELOPT_SPECS = "megatron.core.post_training.modelopt.gpt.model_specs"


def _modelopt_layer_spec_config(**overrides):
    values = dict(
        heterogeneous_block_specs=False,
        transformer_impl="transformer_engine",
        num_moe_experts=8,
        qk_layernorm=True,
        multi_latent_attention=False,
        experimental_attention_variant=None,
        qk_l2_norm=False,
        context_parallel_size=1,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_get_gpt_modelopt_layer_spec_heterogeneous_takes_precedence():
    config = _modelopt_layer_spec_config(heterogeneous_block_specs=True)
    with patch(f"{_GPT_MODELOPT_SPECS}.get_gpt_heterogeneous_layer_spec") as get_spec:
        result = get_gpt_modelopt_layer_spec(
            config, use_default_te_spec=True, vp_stage=1, pp_rank=1
        )
    get_spec.assert_called_once_with(config=config, use_te=True, vp_stage=1, pp_rank=1)
    assert result is get_spec.return_value


def test_get_gpt_modelopt_layer_spec_default_te_spec():
    config = _modelopt_layer_spec_config()
    with patch(f"{_GPT_MODELOPT_SPECS}.get_gpt_layer_with_transformer_engine_spec") as get_spec:
        result = get_gpt_modelopt_layer_spec(
            config, use_default_te_spec=True, moe_grouped_gemm=False
        )
    get_spec.assert_called_once_with(8, False, True, False, None, qk_l2_norm=False)
    assert result is get_spec.return_value


@pytest.mark.parametrize("cp_size,expected_local", [(1, True), (2, False)])
def test_get_gpt_modelopt_layer_spec_local_spec(cp_size, expected_local):
    config = _modelopt_layer_spec_config(context_parallel_size=cp_size)
    with patch(f"{_GPT_MODELOPT_SPECS}.get_gpt_modelopt_spec") as get_spec:
        result = get_gpt_modelopt_layer_spec(
            config,
            local_core_attention=True,
            remap_te_layernorm=True,
            real_quant_cfg="fp8_real_quant",
            vp_stage=1,
            pp_rank=1,
        )
    get_spec.assert_called_once_with(
        config=config,
        local_core_attention=expected_local,
        remap_te_layernorm=True,
        real_quant_cfg="fp8_real_quant",
        vp_stage=1,
        pp_rank=1,
    )
    assert result is get_spec.return_value


def test_get_gpt_modelopt_mtp_layer_spec_uses_standard_decoder_spec():
    config = _modelopt_layer_spec_config(transformer_impl="local")
    layer_specs = [object(), object()]
    with patch(
        f"{_GPT_MODELOPT_SPECS}.get_gpt_decoder_layer_specs", return_value=layer_specs
    ) as get_specs:
        assert get_gpt_modelopt_mtp_layer_spec(config) is layer_specs[-1]
    get_specs.assert_called_once_with(config, use_transformer_engine=False)


def test_real_quant_report_logs_without_a_barrier(monkeypatch, caplog):
    """The per-layer RealQuant report issues no WORLD barrier.

    Pipeline stages build different numbers of layers, so a per-layer barrier can hang.
    """

    def _fail(*args, **kwargs):
        raise AssertionError("the real-quant report must not call barrier")

    monkeypatch.setattr(torch.distributed, "barrier", _fail)
    monkeypatch.setattr(_rank_utils, "_DEFAULT_LOG_RANKS", (_rank_utils.safe_get_rank(),))
    layer = SimpleNamespace(
        state_dict=lambda: {"w": torch.zeros(2, dtype=torch.uint8)},
        _original_tensor_info={"w": ("torch.bfloat16", "torch.Size([2])")},
    )

    with caplog.at_level(logging.INFO, logger=RealQuantTransformerLayer.__module__):
        RealQuantTransformerLayer._report_quantize_tensor_info(layer)

    assert "torch.bfloat16" in caplog.text and "torch.uint8" in caplog.text


def test_modelopt_spec_keeps_the_layers_of_the_given_stage(monkeypatch):
    """get_gpt_modelopt_spec slices by the pp_rank and vp_stage it is given."""

    def forbidden():
        raise RuntimeError("the global pipeline rank was read")

    monkeypatch.setattr(parallel_state, "get_pipeline_model_parallel_rank", forbidden)

    def moe_layers(vp_stage, pp_rank, **config_kwargs):
        config = TransformerConfig(
            hidden_size=64,
            num_attention_heads=4,
            num_moe_experts=2,
            pipeline_model_parallel_size=2,
            pipeline_dtype=torch.bfloat16,
            **config_kwargs,
        )
        block_spec = get_gpt_modelopt_spec(config, vp_stage=vp_stage, pp_rank=pp_rank)
        return [
            isinstance(get_submodules(layer_spec.submodules.mlp), MoESubmodules)
            for layer_spec in block_spec.layer_specs
        ]

    # Layers 1 and 3 of three are MoE, split 1 + 2: pipeline rank 1 holds layers 2 and 3.
    uneven = dict(num_layers=3, num_layers_in_first_pipeline_stage=1, moe_layer_freq=[1, 0, 1])
    assert moe_layers(None, 1, **uneven) == [False, True]
    # Layers 1 and 4 of four are MoE, one per virtual stage: stage (1, 1) holds layer 4.
    virtual = dict(
        num_layers=4, virtual_pipeline_model_parallel_size=2, moe_layer_freq=[1, 0, 0, 1]
    )
    assert moe_layers(1, 1, **virtual) == [True]
