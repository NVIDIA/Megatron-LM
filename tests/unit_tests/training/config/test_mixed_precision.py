# Copyright (c) 2025-2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted from NVIDIA-NeMo/Megatron-Bridge under Apache-2.0.
# Source revision: 6c0946590e375b3ee207ca26352d768fd7479e14
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/6c0946590e375b3ee207ca26352d768fd7479e14/tests/unit_tests/training/test_mixed_precision.py

"""Unit tests for megatron.training.config.mixed_precision module."""

from dataclasses import dataclass
from unittest.mock import patch

import pytest
import torch

import megatron.training.config.mixed_precision as mixed_precision_module
from megatron.core.distributed.distributed_data_parallel_config import DistributedDataParallelConfig
from megatron.core.optimizer.optimizer_config import OptimizerConfig
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training.config.mixed_precision import (
    MixedPrecisionConfig,
    bf16_mixed,
    bf16_with_fp8_current_scaling_mixed,
    bf16_with_fp8_delayed_scaling_mixed,
    bf16_with_fp8_subchannel_scaling_mixed,
    bf16_with_mxfp8_mixed,
    bf16_with_nvfp4_mixed,
    fp16_mixed,
    fp16_with_fp8_current_scaling_mixed,
    fp16_with_fp8_delayed_scaling_mixed,
    fp16_with_fp8_subchannel_scaling_mixed,
    fp16_with_mxfp8_mixed,
    get_mixed_precision_config,
    nemotron_h_bf16_with_fp8_current_scaling_mixed,
    update_config_with_precision_overrides,
)
from megatron.training.models import GPTModelConfig, HybridModelConfig


class TestMegatronMixedPrecisionConfig:
    @pytest.mark.parametrize("precision", ["fp8", "fp4"])
    def test_setup_propagates_recipe_attributes(self, precision):
        field_name = f"{precision}_recipe_attrs"
        config = MixedPrecisionConfig(
            **{field_name: {"override_linear_precision": (False, False, True)}}
        )
        model = _make_gpt_model_config_for_mp()

        config.setup(model)

        assert getattr(model.transformer, field_name) == {
            "override_linear_precision": (False, False, True)
        }

    @pytest.mark.parametrize("precision", ["fp8", "fp4"])
    def test_param_alias(self, precision):
        param_name = f"{precision}_param"
        gather_name = f"{precision}_param_gather"
        config = MixedPrecisionConfig(**{gather_name: True})
        assert getattr(config, param_name) is True

        setattr(config, gather_name, False)
        assert getattr(config, param_name) is False

        setattr(config, param_name, True)
        assert getattr(config, gather_name) is True

        setattr(config, param_name, False)
        assert getattr(config, gather_name) is False

    def test_validate_rejects_fp4_with_fp8(self):
        config = MixedPrecisionConfig(fp4="e2m1", fp8="e4m3")
        with pytest.raises(ValueError, match="fp4 and fp8 cannot be used simultaneously"):
            config.validate()

    @pytest.mark.parametrize("supported", [False, True])
    def test_validate_fp4_requires_supported_transformer_engine(self, monkeypatch, supported):
        monkeypatch.setattr(mixed_precision_module, "is_te_min_version", lambda version: supported)
        config = MixedPrecisionConfig(fp4="e2m1")
        if supported:
            config.validate()
        else:
            with pytest.raises(ValueError, match="fp4 requires Transformer Engine"):
                config.validate()

    @patch("megatron.training.config.mixed_precision.logger.debug")
    def test_setup_with_gpt_config(self, mock_log):
        mixed_precision_config = MixedPrecisionConfig(
            fp16=True, bf16=False, params_dtype=torch.float16, loss_scale=1024.0
        )

        gpt_config = _make_gpt_model_config_for_mp()
        gpt_config.bf16 = True

        # Call setup
        mixed_precision_config.setup(gpt_config)

        # Verify attributes were updated
        assert gpt_config.fp16 is True
        assert gpt_config.bf16 is False
        assert gpt_config.params_dtype == torch.float16

        # Verify logging was called for the specific overwritten values
        debug_calls = [str(call) for call in mock_log.call_args_list]
        assert any("fp16" in call and "False -> True" in call for call in debug_calls)
        assert any("bf16" in call and "True -> False" in call for call in debug_calls)
        assert any("params_dtype" in call for call in debug_calls)

    def test_setup_with_optimizer_config(self):
        mixed_precision_config = MixedPrecisionConfig(
            grad_reduce_in_fp32=False, loss_scale=512.0, initial_loss_scale=1024.0
        )

        model_config = _make_gpt_model_config_for_mp()
        optimizer_config = OptimizerConfig()

        # Call setup
        mixed_precision_config.setup(model_config, optimizer_config=optimizer_config)

        # Verify optimizer config was updated
        assert not hasattr(optimizer_config, "grad_reduce_in_fp32")
        assert optimizer_config.loss_scale == 512.0
        assert optimizer_config.initial_loss_scale == 1024.0

    def test_setup_with_ddp_config(self):
        mixed_precision_config = MixedPrecisionConfig(grad_reduce_in_fp32=False, fp16=True)

        model_config = _make_gpt_model_config_for_mp()
        ddp_config = DistributedDataParallelConfig(grad_reduce_in_fp32=True)

        # Call setup
        mixed_precision_config.setup(model_config, ddp_config=ddp_config)

        # Verify DDP config was updated
        assert ddp_config.grad_reduce_in_fp32 is False
        assert model_config.fp16 is True
        assert not hasattr(ddp_config, "fp16")

    def test_setup_with_all_configs(self):
        mixed_precision_config = MixedPrecisionConfig(
            bf16=True, params_dtype=torch.bfloat16, grad_reduce_in_fp32=False
        )

        model_config = _make_gpt_model_config_for_mp()
        optimizer_config = OptimizerConfig()
        ddp_config = DistributedDataParallelConfig(grad_reduce_in_fp32=True)

        # Call setup
        mixed_precision_config.setup(model_config, optimizer_config, ddp_config)

        # Verify all configs were updated
        assert model_config.bf16 is True
        assert model_config.params_dtype == torch.bfloat16
        assert optimizer_config.bf16 is True
        assert optimizer_config.params_dtype == torch.bfloat16
        assert ddp_config.grad_reduce_in_fp32 is False


class TestUpdateConfigWithPrecisionOverrides:
    @patch("megatron.training.config.mixed_precision.logger.debug")
    def test_update_with_matching_fields(self, mock_log):
        mixed_precision_config = MixedPrecisionConfig(
            fp16=True, bf16=False, params_dtype=torch.float16
        )

        # Create mock config with matching attributes
        @dataclass
        class MockConfig:
            fp16: bool = False
            bf16: bool = True
            params_dtype: torch.dtype = torch.float32
            other_field: str = "unchanged"

        config = MockConfig()

        # Update config
        updated_config = update_config_with_precision_overrides(mixed_precision_config, config)

        # Verify updates
        assert updated_config.fp16 is True
        assert updated_config.bf16 is False
        assert updated_config.params_dtype == torch.float16
        assert updated_config.other_field == "unchanged"

        # Verify logging
        assert mock_log.call_count == 3

    def test_update_with_no_matching_fields(self):
        mixed_precision_config = MixedPrecisionConfig(fp16=True)

        # Create mock config with no matching attributes
        @dataclass
        class MockConfig:
            some_other_field: str = "value"
            another_field: int = 42

        config = MockConfig()

        # Update config (should not change anything)
        updated_config = update_config_with_precision_overrides(mixed_precision_config, config)

        # Verify nothing changed
        assert updated_config.some_other_field == "value"
        assert updated_config.another_field == 42

    def test_update_with_partial_matching_fields(self):
        mixed_precision_config = MixedPrecisionConfig(fp16=True, loss_scale=1024.0, fp8_margin=2)

        # Create mock config with some matching attributes
        @dataclass
        class MockConfig:
            fp16: bool = False
            loss_scale: float | None = None
            unrelated_field: str = "unchanged"

        config = MockConfig()

        # Update config
        updated_config = update_config_with_precision_overrides(mixed_precision_config, config)

        # Verify only matching fields were updated
        assert updated_config.fp16 is True
        assert updated_config.loss_scale == 1024.0
        assert updated_config.unrelated_field == "unchanged"

    def test_update_none_overrides_existing_values(self):
        mixed_precision_config = MixedPrecisionConfig(params_dtype=None, loss_scale=None)

        @dataclass
        class MockConfig:
            params_dtype: torch.dtype = torch.float32
            loss_scale: float = 512.0

        config = MockConfig()

        # Update config
        updated_config = update_config_with_precision_overrides(mixed_precision_config, config)

        # Verify None values override existing values
        assert updated_config.params_dtype is None
        assert updated_config.loss_scale is None

    def test_update_returns_same_object(self):
        mixed_precision_config = MixedPrecisionConfig(fp16=True)

        @dataclass
        class MockConfig:
            fp16: bool = False

        config = MockConfig()

        # Update config
        updated_config = update_config_with_precision_overrides(mixed_precision_config, config)

        # Verify it's the same object
        assert updated_config is config


class TestIntegration:
    def test_fp16_configuration_flow(self):
        mixed_precision_config = MixedPrecisionConfig(
            fp16=True,
            params_dtype=torch.float16,
            loss_scale=1024.0,
            initial_loss_scale=2048.0,
            min_loss_scale=1.0,
            loss_scale_window=1000.0,
            hysteresis=2,
        )

        model_config = _make_gpt_model_config_for_mp()
        optimizer_config = OptimizerConfig()

        # Apply configuration
        mixed_precision_config.setup(model_config, optimizer_config)

        # Verify FP16 settings
        assert model_config.fp16 is True
        assert model_config.params_dtype == torch.float16
        assert optimizer_config.loss_scale == 1024.0
        assert optimizer_config.initial_loss_scale == 2048.0
        assert optimizer_config.min_loss_scale == 1.0
        assert optimizer_config.loss_scale_window == 1000.0
        assert optimizer_config.hysteresis == 2.0

    def test_bf16_configuration_flow(self):
        mixed_precision_config = MixedPrecisionConfig(
            bf16=True,
            params_dtype=torch.bfloat16,
            enable_autocast=True,
            autocast_dtype=torch.bfloat16,
            first_last_layers_bf16=True,
            num_layers_at_start_in_bf16=2,
            num_layers_at_end_in_bf16=2,
        )

        model_config = _make_gpt_model_config_for_mp()

        # Apply configuration
        mixed_precision_config.setup(model_config)

        # Verify BF16 settings
        assert model_config.bf16 is True
        assert model_config.params_dtype == torch.bfloat16
        assert model_config.enable_autocast is True
        assert model_config.autocast_dtype == torch.bfloat16
        assert model_config.first_last_layers_bf16 is True
        assert model_config.num_layers_at_start_in_bf16 == 2
        assert model_config.num_layers_at_end_in_bf16 == 2

    def test_fp8_configuration_flow(self):
        mixed_precision_config = MixedPrecisionConfig(
            fp8="e4m3",
            fp8_recipe="delayed",
            fp8_margin=1,
            fp8_amax_history_len=24,
            fp8_amax_compute_algo="most_recent",
            fp8_wgrad=True,
            fp8_dot_product_attention=True,
            fp8_multi_head_attention=True,
            fp8_param_gather=True,
        )

        # Use real configs to exercise property aliases and model attribute forwarding.
        model_config = _make_gpt_model_config_for_mp()
        ddp_config = DistributedDataParallelConfig()

        # Apply configuration
        mixed_precision_config.setup(model_config, ddp_config=ddp_config)

        # Verify FP8 settings
        assert model_config.fp8 == "e4m3"
        assert model_config.fp8_recipe == "delayed"
        assert model_config.fp8_margin == 1
        assert model_config.fp8_amax_history_len == 24
        assert model_config.fp8_amax_compute_algo == "most_recent"
        assert model_config.fp8_wgrad is True
        assert model_config.fp8_dot_product_attention is True
        assert model_config.fp8_multi_head_attention is True
        assert model_config.fp8_param is True
        assert model_config.transformer.fp8_param is True
        assert ddp_config.fp8_param_gather is True

    @pytest.mark.parametrize("precision", ["fp8", "fp4"])
    @pytest.mark.parametrize(
        "model_type", [GPTModelConfig, HybridModelConfig], ids=["gpt", "hybrid"]
    )
    def test_param_alias_propagates_when_enabled_and_disabled(self, precision, model_type):
        param_name = f"{precision}_param"
        gather_name = f"{precision}_param_gather"
        config = MixedPrecisionConfig(**{gather_name: True})
        model_config = model_type(
            transformer=TransformerConfig(num_layers=2, hidden_size=128, num_attention_heads=1),
            vocab_size=32000,
        )
        ddp_config = DistributedDataParallelConfig()

        config.setup(model_config, ddp_config=ddp_config)

        assert getattr(model_config, param_name) is True
        assert getattr(model_config.transformer, param_name) is True
        assert getattr(ddp_config, gather_name) is True

        setattr(config, param_name, False)
        config.setup(model_config, ddp_config=ddp_config)

        assert getattr(model_config, param_name) is False
        assert getattr(model_config.transformer, param_name) is False
        assert getattr(ddp_config, gather_name) is False


class TestMixedPrecisionRecipes:
    def test_bf16_mixed(self):
        config = bf16_mixed()

        assert config.bf16 is True
        assert config.fp16 is False
        assert config.params_dtype == torch.bfloat16
        assert config.pipeline_dtype == torch.bfloat16
        assert config.enable_autocast is False
        assert config.grad_reduce_in_fp32 is True
        # Base BF16 recipe should have fp8_param as False
        assert config.fp8_param is False
        assert config.fp8_param_gather is False

    def test_fp16_mixed(self):
        config = fp16_mixed()

        assert config.fp16 is True
        assert config.bf16 is False
        assert config.params_dtype == torch.half
        assert config.pipeline_dtype == torch.half
        assert config.enable_autocast is False
        assert config.grad_reduce_in_fp32 is False
        # Base FP16 recipe should have fp8_param as False
        assert config.fp8_param is False
        assert config.fp8_param_gather is False

    def test_bf16_with_fp8_delayed_scaling_mixed(self):
        config = bf16_with_fp8_delayed_scaling_mixed()

        # Should inherit BF16 settings
        assert config.bf16 is True
        assert config.params_dtype == torch.bfloat16
        assert config.pipeline_dtype == torch.bfloat16

        # FP8 specific settings
        assert config.fp8 == "hybrid"
        assert config.fp8_recipe == "delayed"
        assert config.fp8_margin == 0
        assert config.fp8_amax_history_len == 1024
        assert config.fp8_amax_compute_algo == "max"
        assert config.fp8_param_gather is True
        assert config.fp8_param is True

    def test_fp16_with_fp8_delayed_scaling_mixed(self):
        config = fp16_with_fp8_delayed_scaling_mixed()

        # Should inherit FP16 settings
        assert config.fp16 is True
        assert config.params_dtype == torch.half
        assert config.pipeline_dtype == torch.half
        assert config.grad_reduce_in_fp32 is False

        # FP8 specific settings
        assert config.fp8 == "hybrid"
        assert config.fp8_recipe == "delayed"
        assert config.fp8_margin == 0
        assert config.fp8_amax_history_len == 1024
        assert config.fp8_amax_compute_algo == "max"
        assert config.fp8_param_gather is True
        assert config.fp8_param is True

    def test_bf16_with_mxfp8_mixed(self):
        config = bf16_with_mxfp8_mixed()

        # Should inherit BF16 settings
        assert config.bf16 is True
        assert config.params_dtype == torch.bfloat16

        # MXFP8 specific settings
        assert config.fp8 == "e4m3"
        assert config.fp8_recipe == "mxfp8"
        assert config.fp8_param_gather is True
        assert config.reuse_grad_buf_for_mxfp8_param_ag is True
        assert config.fp8_param is True

    def test_fp16_with_mxfp8_mixed(self):
        config = fp16_with_mxfp8_mixed()

        # Should inherit FP16 settings
        assert config.fp16 is True
        assert config.params_dtype == torch.half

        # MXFP8 specific settings
        assert config.fp8 == "e4m3"
        assert config.fp8_recipe == "mxfp8"
        assert config.fp8_param_gather is True
        assert config.reuse_grad_buf_for_mxfp8_param_ag is True
        assert config.fp8_param is True

    def test_bf16_with_fp8_current_scaling_mixed(self):
        config = bf16_with_fp8_current_scaling_mixed()

        # Should inherit BF16 settings
        assert config.bf16 is True
        assert config.params_dtype == torch.bfloat16

        # Tensorwise scaling specific settings
        assert config.fp8 == "hybrid"
        assert config.fp8_recipe == "tensorwise"
        assert config.first_last_layers_bf16 is True
        assert config.num_layers_at_start_in_bf16 == 1
        assert config.num_layers_at_end_in_bf16 == 1
        assert config.fp8_param_gather is True
        assert config.fp8_param is True

    def test_nemotron_h_bf16_with_fp8_current_scaling_mixed(self):
        config = nemotron_h_bf16_with_fp8_current_scaling_mixed()

        # Should inherit BF16 settings
        assert config.bf16 is True
        assert config.params_dtype == torch.bfloat16

        # Nemotron variant with more layers
        assert config.fp8 == "hybrid"
        assert config.fp8_recipe == "tensorwise"
        assert config.first_last_layers_bf16 is True
        assert config.num_layers_at_start_in_bf16 == 2
        assert config.num_layers_at_end_in_bf16 == 2
        assert config.fp8_param_gather is True
        assert config.fp8_param is True

    def test_fp16_with_fp8_current_scaling_mixed(self):
        config = fp16_with_fp8_current_scaling_mixed()

        # Should inherit FP16 settings
        assert config.fp16 is True
        assert config.params_dtype == torch.half

        # Tensorwise scaling specific settings
        assert config.fp8 == "hybrid"
        assert config.fp8_recipe == "tensorwise"
        assert config.first_last_layers_bf16 is True
        assert config.num_layers_at_start_in_bf16 == 1
        assert config.num_layers_at_end_in_bf16 == 1
        assert config.fp8_param_gather is True
        assert config.fp8_param is True

    def test_bf16_with_fp8_subchannel_scaling_mixed(self):
        config = bf16_with_fp8_subchannel_scaling_mixed()

        # Should inherit BF16 settings
        assert config.bf16 is True
        assert config.params_dtype == torch.bfloat16

        # Blockwise scaling specific settings
        assert config.fp8 == "hybrid"
        assert config.fp8_recipe == "blockwise"
        assert config.fp8_param_gather is False
        assert config.fp8_param is False

    def test_bf16_with_nvfp4_mixed(self):
        config = bf16_with_nvfp4_mixed()

        # Should inherit BF16 settings
        assert config.bf16 is True
        assert config.params_dtype == torch.bfloat16

        # NVFP4 specific settings
        assert config.fp8 is None
        assert config.fp4 == "e2m1"
        assert config.fp4_recipe == "nvfp4"
        assert config.fp8_param_gather is False

    def test_fp16_with_fp8_subchannel_scaling_mixed(self):
        config = fp16_with_fp8_subchannel_scaling_mixed()

        # Should inherit FP16 settings
        assert config.fp16 is True
        assert config.params_dtype == torch.half

        # Blockwise scaling specific settings
        assert config.fp8 == "hybrid"
        assert config.fp8_recipe == "blockwise"
        assert config.fp8_param_gather is False
        assert config.fp8_param is False

    def test_recipe_returns_new_instance(self):
        """Test that each recipe returns a new instance."""
        config1 = bf16_mixed()
        config2 = bf16_mixed()

        assert config1 is not config2

        # Modifying one should not affect the other
        config1.fp8 = "test"
        assert config2.fp8 is None

    def test_recipe_with_setup(self):
        """Test that recipe configs work with the setup method."""
        config = bf16_with_fp8_delayed_scaling_mixed()

        model_config = _make_gpt_model_config_for_mp()
        optimizer_config = OptimizerConfig()
        ddp_config = DistributedDataParallelConfig(grad_reduce_in_fp32=False)

        # Apply configuration to all configs
        config.setup(model_config, optimizer_config, ddp_config)

        # Verify model config settings were applied
        assert model_config.bf16 is True
        assert model_config.params_dtype == torch.bfloat16
        assert model_config.fp8 == "hybrid"
        assert model_config.fp8_recipe == "delayed"
        assert model_config.transformer.fp8_param is True

        # Verify optimizer config settings were applied
        assert optimizer_config.bf16 is True
        assert optimizer_config.params_dtype == torch.bfloat16
        assert optimizer_config.fp8_recipe == "delayed"

        # Verify DDP config settings were applied
        assert ddp_config.grad_reduce_in_fp32 is True
        assert ddp_config.fp8_param_gather is True


class TestRegisterAndGetMixedPrecisionConfig:
    """Tests for the `register` decorator and `get_mixed_precision_config` helper."""

    @pytest.fixture(autouse=True)
    def isolate_recipe_registry(self, monkeypatch):
        monkeypatch.setattr(
            mixed_precision_module,
            "MIXED_PRECISION_RECIPES",
            mixed_precision_module.MIXED_PRECISION_RECIPES.copy(),
        )

    def test_register_decorator_adds_recipe(self):
        """Ensure that the `register` decorator adds the factory function to the global registry
        and that each invocation returns a fresh `MixedPrecisionConfig` instance.
        """
        registry = mixed_precision_module.MIXED_PRECISION_RECIPES

        @mixed_precision_module.register
        def custom_precision_config() -> MixedPrecisionConfig:
            return MixedPrecisionConfig()

        # The recipe should now be registered under its function name.
        assert "custom_precision_config" in registry

        # Fetch two separate instances via different access paths.
        cfg_from_dict = registry["custom_precision_config"]()
        cfg_from_helper = get_mixed_precision_config("custom_precision_config")

        # They should both be `MixedPrecisionConfig` instances and distinct objects.
        assert isinstance(cfg_from_dict, MixedPrecisionConfig)
        assert isinstance(cfg_from_helper, MixedPrecisionConfig)
        assert cfg_from_dict is not cfg_from_helper

    def test_register_decorator_adds_hyphen_alias(self):
        """Ensure that the `register` decorator adds both underscore and hyphen versions."""
        registry = mixed_precision_module.MIXED_PRECISION_RECIPES

        @mixed_precision_module.register
        def test_mixed_config() -> MixedPrecisionConfig:
            return MixedPrecisionConfig(bf16=True)

        # Both underscore and hyphen versions should be registered
        assert "test_mixed_config" in registry
        assert "test-mixed-config" in registry

        # Both should point to the same function
        assert registry["test_mixed_config"] is registry["test-mixed-config"]

    def test_get_mixed_precision_config_with_hyphens(self):
        """Verify that recipes can be retrieved using hyphen separators (NeMo2 compatibility)."""
        # Test with built-in recipes
        config_underscore = get_mixed_precision_config("bf16_mixed")
        config_hyphen = get_mixed_precision_config("bf16-mixed")

        # Both should be valid MixedPrecisionConfig instances
        assert isinstance(config_underscore, MixedPrecisionConfig)
        assert isinstance(config_hyphen, MixedPrecisionConfig)

        # They should have the same configuration (but be different instances)
        assert config_underscore is not config_hyphen
        assert config_underscore == config_hyphen

    def test_get_mixed_precision_config_with_hyphens_and_underscores(self):
        """Edge case user input."""
        config_underscore = get_mixed_precision_config("fp16_with_mxfp8_mixed")
        config_both = get_mixed_precision_config("fp16-with-mxfp8_mixed")

        # Both should be valid MixedPrecisionConfig instances
        assert isinstance(config_both, MixedPrecisionConfig)
        assert isinstance(config_underscore, MixedPrecisionConfig)

        assert config_both == config_underscore

    def test_get_mixed_precision_config_hyphen_aliases_for_all_recipes(self):
        """Verify that all registered recipes with underscores also work with hyphens."""
        registry = mixed_precision_module.MIXED_PRECISION_RECIPES

        # Get all recipe names with underscores
        underscore_recipes = [name for name in registry.keys() if "_" in name]

        for recipe_name in underscore_recipes:
            hyphen_name = recipe_name.replace("_", "-")

            # Both should be in the registry
            assert recipe_name in registry, f"{recipe_name} should be registered"
            assert hyphen_name in registry, f"{hyphen_name} should be registered"

            # Both should return valid configs
            config_underscore = get_mixed_precision_config(recipe_name)
            config_hyphen = get_mixed_precision_config(hyphen_name)

            assert isinstance(config_underscore, MixedPrecisionConfig)
            assert config_underscore == config_hyphen
            assert config_underscore is not config_hyphen

    def test_get_mixed_precision_config_invalid_name(self):
        """Verify that an unknown recipe name raises a clear `ValueError`."""
        with pytest.raises(ValueError) as exc_info:
            get_mixed_precision_config("does_not_exist")

        assert "Unknown mixed-precision recipe" in str(exc_info.value)

    def test_get_mixed_precision_config_passthrough(self):
        """Ensure an existing MixedPrecisionConfig instance is passed through unchanged."""
        config = MixedPrecisionConfig(fp16=True)
        result = get_mixed_precision_config(config)

        assert result is config
        assert result.fp16 is True


def _make_gpt_model_config_for_mp():
    """Create a GPTModelConfig suitable for mixed precision tests."""
    tc = TransformerConfig(num_layers=2, hidden_size=128, num_attention_heads=1)
    return GPTModelConfig(transformer=tc, vocab_size=32000)


class TestMixedPrecisionSetupWithModelConfig:
    """Tests that MixedPrecisionConfig.setup() works with real GPTModelConfig instances.

    GPTModelConfig uses __setattr__ proxying to forward attribute writes to its
    embedded TransformerConfig, so these tests verify that the mixed-precision
    setup path correctly propagates values through that proxy layer.
    """

    @pytest.mark.parametrize(
        ("precision", "dtype"), [("bf16", torch.bfloat16), ("fp16", torch.float16)]
    )
    def test_setup_updates_nested_transformer(self, precision, dtype):
        mixed_precision_config = MixedPrecisionConfig(**{precision: True}, params_dtype=dtype)
        config = _make_gpt_model_config_for_mp()

        mixed_precision_config.setup(config)

        assert getattr(config, precision) is True
        assert getattr(config.transformer, precision) is True
        assert config.params_dtype == dtype
        assert config.transformer.params_dtype == dtype


@pytest.mark.parametrize(
    "recipe_factory, expected_recipe, precision_aware_path",
    [
        (bf16_mixed, None, True),
        (fp16_mixed, None, True),
        (bf16_with_fp8_delayed_scaling_mixed, "delayed", True),
        (bf16_with_fp8_current_scaling_mixed, "tensorwise", False),
        (bf16_with_mxfp8_mixed, "mxfp8", False),
        (bf16_with_fp8_subchannel_scaling_mixed, "blockwise", False),
        (bf16_with_nvfp4_mixed, "tensorwise", False),
    ],
)
def test_setup_selects_optimizer_parameter_handling(
    recipe_factory, expected_recipe, precision_aware_path
):
    precision = recipe_factory()
    model = _make_gpt_model_config_for_mp()
    optimizer = OptimizerConfig(
        fp8_recipe="stale", use_precision_aware_optimizer=True, main_params_dtype=torch.float32
    )

    original_recipe = precision.fp8_recipe
    precision.setup(model, optimizer)

    assert precision.fp8_recipe == original_recipe
    assert optimizer.fp8_recipe == expected_recipe
    assert optimizer.use_precision_aware_optimizer_no_fp8_or_ds_fp8 is precision_aware_path
    assert model.transformer.fp8_recipe == expected_recipe


def test_non_quantized_setup_does_not_log_recipe_overwrite(caplog):
    optimizer = OptimizerConfig(fp8_recipe=None)
    with caplog.at_level("DEBUG", logger=mixed_precision_module.__name__):
        bf16_mixed().setup(_make_gpt_model_config_for_mp(), optimizer)
    assert optimizer.fp8_recipe is None
    assert not any("OptimizerConfig.fp8_recipe" in record.message for record in caplog.records)


def test_setup_preserves_recipe_for_later_fp8_activation():
    precision = bf16_mixed()
    model = _make_gpt_model_config_for_mp()
    optimizer = OptimizerConfig()

    precision.setup(model, optimizer)
    assert model.transformer.fp8_recipe is None
    assert optimizer.fp8_recipe is None
    assert precision.fp8_recipe == "tensorwise"

    precision.fp8 = "e4m3"
    precision.setup(model, optimizer)
    assert model.transformer.fp8_recipe == "tensorwise"
    assert optimizer.fp8_recipe == "tensorwise"
