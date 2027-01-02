# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.

import inspect
import os
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from packaging.version import Version

import megatron.core.transformer.utils as transformer_utils
import megatron.core.utils as core_utils
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.enums import AttnBackend, AttnMaskType
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.utils import (
    check_te_flash_attention_4_window,
    is_layer_window_attention,
    set_attention_backend,
    set_model_config_attribute,
    set_model_to_sequence_parallel,
)
from tests.unit_tests.test_utilities import Utils, clear_nvte_env_vars

_NVTE_BACKEND_ENV_VARS = ('NVTE_FLASH_ATTN', 'NVTE_FUSED_ATTN', 'NVTE_UNFUSED_ATTN')
_NVTE_FLASH_VERSION_ENV_VARS = tuple(f'NVTE_FLASH_ATTN_V{version}' for version in (2, 3, 4))
_BACKEND_ENV_VALUES = {
    AttnBackend.local: ('0', '0', '0'),
    AttnBackend.flash: ('1', '0', '0'),
    AttnBackend.fused: ('0', '1', '0'),
    AttnBackend.unfused: ('0', '0', '1'),
    AttnBackend.auto: ('1', '1', '1'),
}


@pytest.fixture
def isolated_nvte_attention_env():
    """Restore process-wide NVTE attention settings after a test."""
    with patch.dict(os.environ):
        clear_nvte_env_vars()
        yield


def _attention_config(**overrides):
    return TransformerConfig(num_layers=1, hidden_size=16, num_attention_heads=4, **overrides)


@pytest.mark.single_rank
@pytest.mark.parametrize("backend", [*AttnBackend, "unfused"])
def test_set_attention_backend_accepts_all_enums_and_string(backend, isolated_nvte_attention_env):
    set_attention_backend(_attention_config(attention_backend=backend))

    expected_backend = AttnBackend[backend] if isinstance(backend, str) else backend
    assert (
        tuple(os.environ[name] for name in _NVTE_BACKEND_ENV_VARS)
        == _BACKEND_ENV_VALUES[expected_backend]
    )
    assert all(name not in os.environ for name in _NVTE_FLASH_VERSION_ENV_VARS)


@pytest.mark.single_rank
def test_set_attention_backend_rejects_process_wide_conflicts(isolated_nvte_attention_env):
    set_attention_backend(
        _attention_config(attention_backend=AttnBackend.flash, flash_attention_version=3)
    )
    assert tuple(os.environ[name] for name in _NVTE_FLASH_VERSION_ENV_VARS) == ('0', '1', '0')

    conflicts = (
        _attention_config(attention_backend=AttnBackend.fused, flash_attention_version=3),
        _attention_config(attention_backend=AttnBackend.flash, flash_attention_version=2),
    )
    for config in conflicts:
        with pytest.raises(AssertionError, match="process-wide"):
            set_attention_backend(config)


@contextmanager
def _te_flash_attention_4_pairing(te_version="2.20.2+44f31bbe", fa4_version="4.0.0b37"):
    """An SM100 GPU with the given Transformer Engine and installed flash-attn-4 versions.

    The flash-attn-4 version is set in get_fa_version's family-4 cache, which is what
    is_fa_min_version(family=4) and get_fa_version(family=4) read."""
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.get_device_capability", return_value=(10, 0)),
        patch.object(transformer_utils, "get_te_version", return_value=Version(te_version)),
        patch.dict(core_utils._fa_versions, {4: Version(fa4_version) if fa4_version else None}),
    ):
        yield


@pytest.mark.parametrize(
    "te_version, fa4_version, attention_backend, flash_attention_version, rejected",
    [
        # TE before 2.21 with FA4 4.0.0b30 or later, where TE can pick FA4.
        ("2.20.2+44f31bbe", "4.0.0b37", AttnBackend.flash, None, True),
        ("2.20.2+44f31bbe", "4.0.0b30", AttnBackend.auto, None, True),
        ("2.20.2+44f31bbe", "4.0.0b37", AttnBackend.flash, 4, True),
        # An FA4 before 4.0.0b30, a fixed TE, and backends that keep TE off FA4.
        ("2.20.2+44f31bbe", "4.0.0b29", AttnBackend.flash, 4, False),
        ("2.21.0", "4.0.0b37", AttnBackend.flash, 4, False),
        ("2.20.2+44f31bbe", "4.0.0b37", AttnBackend.fused, None, False),
        ("2.20.2+44f31bbe", "4.0.0b37", AttnBackend.unfused, None, False),
        ("2.20.2+44f31bbe", "4.0.0b37", AttnBackend.flash, 2, False),
        ("2.20.2+44f31bbe", "4.0.0b37", AttnBackend.flash, 3, False),
        ("2.20.2+44f31bbe", None, AttnBackend.flash, None, False),
    ],
)
def test_te_flash_attention_4_window_pairing_is_refused(
    isolated_nvte_attention_env,
    te_version,
    fa4_version,
    attention_backend,
    flash_attention_version,
    rejected,
):
    """A causal TE attention layer is refused when TE would run it on an FA4 that reads its
    unbounded-window value as an empty window. set_attention_backend, which models call before
    their layer spec is built, accepts every pairing, so a model whose spec builds no TE attention
    (such as get_gpt_layer_local_spec with the default transformer_impl) is not refused."""
    config = _attention_config(
        attention_backend=attention_backend, flash_attention_version=flash_attention_version
    )
    with _te_flash_attention_4_pairing(te_version, fa4_version):
        set_attention_backend(config)
        if rejected:
            with pytest.raises(RuntimeError, match="would return zeros"):
                check_te_flash_attention_4_window(config, AttnMaskType.causal, layer_number=1)
        else:
            check_te_flash_attention_4_window(config, AttnMaskType.causal, layer_number=1)


@pytest.mark.parametrize(
    "attn_mask_type, window_size, window_attn_skip_freq, layer_number, rejected",
    [
        # Causal masks get TE's unbounded left bound.
        (AttnMaskType.causal, None, None, 1, True),
        (AttnMaskType.padding_causal, None, None, 1, True),
        (AttnMaskType.causal_bottom_right, None, None, 1, True),
        # A sliding window with a bounded left edge reaches FA4 as its own bounds...
        (AttnMaskType.causal, (8, 0), None, 1, False),
        # ...except on the layers window_attn_skip_freq leaves unwindowed.
        (AttnMaskType.causal, (8, 0), 2, 2, True),
        # Noncausal masks, such as BERT's padding mask, get (-1, -1): no window for FA4.
        (AttnMaskType.padding, None, None, 1, False),
        (AttnMaskType.no_mask, None, None, 1, False),
        # With config.window_size set, single-token decode runs no_mask as causal_bottom_right.
        (AttnMaskType.no_mask, (8, 0), 2, 2, True),
        (AttnMaskType.no_mask, (8, 0), 2, 1, False),
    ],
)
def test_te_flash_attention_4_window_check_follows_the_effective_mask(
    isolated_nvte_attention_env,
    attn_mask_type,
    window_size,
    window_attn_skip_freq,
    layer_number,
    rejected,
):
    """Only a layer that TE would run as causal with an unbounded left edge is refused."""
    config = _attention_config(
        attention_backend=AttnBackend.flash,
        window_size=window_size,
        window_attn_skip_freq=window_attn_skip_freq,
    )
    with _te_flash_attention_4_pairing():
        set_attention_backend(config)
        if rejected:
            with pytest.raises(RuntimeError, match="would return zeros"):
                check_te_flash_attention_4_window(config, attn_mask_type, layer_number)
        else:
            check_te_flash_attention_4_window(config, attn_mask_type, layer_number)


def test_te_dot_product_attention_refuses_te_flash_attention_4_window_pairing(
    isolated_nvte_attention_env,
):
    """The check runs where TE attention is built, so a TE layer spec is checked even when
    config.transformer_impl is 'local', and the refusal comes before TE builds anything."""
    from megatron.core.extensions.transformer_engine import TEDotProductAttention

    config = _attention_config(
        transformer_impl="local", attention_backend=AttnBackend.flash, flash_attention_version=4
    )
    with _te_flash_attention_4_pairing():
        set_attention_backend(config)
        with pytest.raises(RuntimeError, match="would return zeros"):
            TEDotProductAttention(
                config=config,
                layer_number=1,
                attn_mask_type=AttnMaskType.causal,
                attention_type="self",
            )


class _TrackingConfig:
    def __init__(self, value):
        self._runtime_value = value
        self.update_count = 0

    @property
    def runtime_value(self):
        return self._runtime_value

    @runtime_value.setter
    def runtime_value(self, value):
        self._runtime_value = value
        self.update_count += 1


class _ConfigModule(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config


@pytest.mark.single_rank
def test_set_model_config_attribute_updates_distinct_configs_once():
    root_config = _TrackingConfig("original")
    child_config = _TrackingConfig("original")
    unsupported_config = SimpleNamespace()

    module = _ConfigModule(root_config)
    module.first_child = _ConfigModule(child_config)
    module.second_child = _ConfigModule(child_config)
    module.unsupported_child = _ConfigModule(unsupported_config)
    model = SimpleNamespace(config=root_config, module=SimpleNamespace(module=module))
    new_value = object()

    set_model_config_attribute(model, "runtime_value", new_value)

    assert root_config.runtime_value is new_value
    assert child_config.runtime_value is new_value
    assert root_config.update_count == 1
    assert child_config.update_count == 1
    assert not hasattr(unsupported_config, "runtime_value")


class TestGPTModel:

    def setup_method(self, method):
        os.environ.pop('NVTE_FUSED_ATTN', None)
        os.environ.pop('NVTE_FLASH_ATTN', None)
        os.environ.pop('NVTE_UNFUSED_ATTN', None)
        os.environ['CUDA_DEVICE_MAX_CONNECTIONS'] = '1'

        self.tensor_model_parallel_size = 2
        Utils.initialize_model_parallel(self.tensor_model_parallel_size, 1)
        model_parallel_cuda_manual_seed(123)
        transformer_config = TransformerConfig(
            num_layers=2,
            hidden_size=48,
            num_attention_heads=4,
            use_cpu_initialization=True,
            tensor_model_parallel_size=self.tensor_model_parallel_size,
            sequence_parallel=False,
        )
        self.gpt_model = GPTModel(
            config=transformer_config,
            transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(),
            vocab_size=100,
            max_sequence_length=8,
            position_embedding_type="rope",
            parallel_output=False,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.internal
    def test_post_process_forward(self):
        _ = self.gpt_model.config
        sequence_length = self.gpt_model.max_sequence_length
        micro_batch_size = 2

        self.gpt_model.cuda()

        data = list(range(sequence_length))
        input_ids = torch.tensor(data, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()
        position_ids = torch.tensor(data, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()
        attention_mask = torch.ones(
            (micro_batch_size, 1, sequence_length, sequence_length), dtype=bool
        ).cuda()

        logits = self.gpt_model.forward(
            input_ids=input_ids, position_ids=position_ids, attention_mask=attention_mask
        )
        assert logits.shape[0] == micro_batch_size
        assert logits.shape[1] == sequence_length
        assert logits.shape[2] == self.gpt_model.vocab_size

        set_model_to_sequence_parallel(self.gpt_model, set_to=True)
        logits = self.gpt_model.forward(
            input_ids=input_ids, position_ids=position_ids, attention_mask=attention_mask
        )
        # Test cache has been built
        assert transformer_utils._sequence_parallel_attr_cache is not None

        # Check the modules have been flipped
        for attribute, modules in transformer_utils._sequence_parallel_attr_cache[
            id(self.gpt_model)
        ].items():
            for module in modules:
                assert getattr(module, attribute) == True

        assert logits.shape[0] == micro_batch_size
        assert logits.shape[1] == sequence_length
        assert logits.shape[2] == self.gpt_model.vocab_size

        set_model_to_sequence_parallel(self.gpt_model, set_to=False)
        logits = self.gpt_model.forward(
            input_ids=input_ids, position_ids=position_ids, attention_mask=attention_mask
        )

        assert logits.shape[0] == micro_batch_size
        assert logits.shape[1] == sequence_length
        assert logits.shape[2] == self.gpt_model.vocab_size

        # Check the modules have been flipped
        for attribute, modules in transformer_utils._sequence_parallel_attr_cache[
            id(self.gpt_model)
        ].items():
            for module in modules:
                assert getattr(module, attribute) == False


@pytest.mark.single_rank
class TestIsLayerWindowAttention:
    """Comprehensive tests for is_layer_window_attention function."""

    def test_no_window_size(self):
        """Test when window_size is None or empty."""
        config = TransformerConfig(
            num_layers=4, hidden_size=64, num_attention_heads=8, window_size=None
        )

        # Should return False for any layer when window_size is None
        for layer_number in [1, 2, 3, 4]:
            assert (
                is_layer_window_attention(
                    config.window_size, config.window_attn_skip_freq, layer_number
                )
                == False
            )

        # Test with empty list
        config.window_size = []
        for layer_number in [1, 2, 3, 4]:
            assert (
                is_layer_window_attention(
                    config.window_size, config.window_attn_skip_freq, layer_number
                )
                == False
            )

    def test_window_size_with_no_skip_freq(self):
        """Test when window_size is set but window_attn_skip_freq is None."""
        config = TransformerConfig(
            num_layers=4,
            hidden_size=64,
            num_attention_heads=8,
            window_size=(10, 0),
            window_attn_skip_freq=None,
        )

        # Should return True for all layers when skip_freq is None
        for layer_number in [1, 2, 3, 4]:
            assert (
                is_layer_window_attention(
                    config.window_size, config.window_attn_skip_freq, layer_number
                )
                == True
            )

    def test_integer_skip_frequency(self):
        """Test window attention with integer skip frequency."""
        config = TransformerConfig(
            num_layers=8,
            hidden_size=64,
            num_attention_heads=8,
            window_size=(10, 0),
            window_attn_skip_freq=3,  # Skip every 3rd layer
        )

        # Layer numbers are 1-indexed
        # Layers 3, 6 should NOT use window attention (skip)
        # Other layers should use window attention
        expected_results = {
            1: True,  # 1 % 3 != 0
            2: True,  # 2 % 3 != 0
            3: False,  # 3 % 3 == 0
            4: True,  # 4 % 3 != 0
            5: True,  # 5 % 3 != 0
            6: False,  # 6 % 3 == 0
            7: True,  # 7 % 3 != 0
            8: True,  # 8 % 3 != 0
        }

        for layer_number, expected in expected_results.items():
            result = is_layer_window_attention(
                config.window_size, config.window_attn_skip_freq, layer_number
            )
            assert result == expected, f"Layer {layer_number}: expected {expected}, got {result}"

    def test_list_skip_frequency(self):
        """Test window attention with list-based skip frequency."""
        config = TransformerConfig(
            num_layers=6,
            hidden_size=64,
            num_attention_heads=8,
            window_size=(10, 0),
            window_attn_skip_freq=[True, False, True, False, True, False],
        )

        # List is 0-indexed, but layer_number is 1-indexed
        # So layer 1 uses index 0, layer 2 uses index 1, etc.
        expected_results = {
            1: True,  # index 0: True
            2: False,  # index 1: False
            3: True,  # index 2: True
            4: False,  # index 3: False
            5: True,  # index 4: True
            6: False,  # index 5: False
        }

        for layer_number, expected in expected_results.items():
            result = is_layer_window_attention(
                config.window_size, config.window_attn_skip_freq, layer_number
            )
            assert result == expected, f"Layer {layer_number}: expected {expected}, got {result}"

    def test_list_skip_frequency_boolean_conversion(self):
        """Test that list values are properly converted to boolean."""
        config = TransformerConfig(
            num_layers=4,
            hidden_size=64,
            num_attention_heads=8,
            window_size=(10, 0),
            window_attn_skip_freq=[1, 0, 2, 0],  # Non-boolean values
        )

        # bool(1) = True, bool(0) = False, bool(2) = True
        expected_results = {
            1: True,  # bool(1) = True
            2: False,  # bool(0) = False
            3: True,  # bool(2) = True
            4: False,  # bool(0) = False
        }

        for layer_number, expected in expected_results.items():
            result = is_layer_window_attention(
                config.window_size, config.window_attn_skip_freq, layer_number
            )
            assert result == expected, f"Layer {layer_number}: expected {expected}, got {result}"

    def test_invalid_skip_frequency_type(self):
        """Test error handling for invalid window_attn_skip_freq types."""
        config = TransformerConfig(
            num_layers=4,
            hidden_size=64,
            num_attention_heads=8,
            window_size=(10, 0),
            window_attn_skip_freq="invalid",  # String is invalid
        )

        with pytest.raises(ValueError) as exc_info:
            is_layer_window_attention(config.window_size, config.window_attn_skip_freq, 1)

        assert "Invalid `window_attn_skip_freq`" in str(exc_info.value)
        assert "str" in str(exc_info.value)
        assert "invalid" in str(exc_info.value)

    def test_edge_cases(self):
        """Test edge cases for is_layer_window_attention."""
        # Test with minimal configuration
        config = TransformerConfig(
            num_layers=1, hidden_size=64, num_attention_heads=8, window_size=(5, 0)
        )

        assert (
            is_layer_window_attention(config.window_size, config.window_attn_skip_freq, 1) == True
        )

        # Test with large layer numbers
        config = TransformerConfig(
            num_layers=100,
            hidden_size=64,
            num_attention_heads=8,
            window_size=(10, 0),
            window_attn_skip_freq=10,
        )

        # Layer 100 should not use window attention (100 % 10 == 0)
        assert (
            is_layer_window_attention(config.window_size, config.window_attn_skip_freq, 100)
            == False
        )
        # Layer 99 should use window attention (99 % 10 != 0)
        assert (
            is_layer_window_attention(config.window_size, config.window_attn_skip_freq, 99) == True
        )

    def test_window_size_different_formats(self):
        """Test with different window_size formats."""
        # Test with tuple
        config = TransformerConfig(
            num_layers=2, hidden_size=64, num_attention_heads=8, window_size=(10, 0)
        )

        assert (
            is_layer_window_attention(config.window_size, config.window_attn_skip_freq, 1) == True
        )

        # Test with single integer (if supported)
        try:
            config.window_size = 10
            result = is_layer_window_attention(config.window_size, config.window_attn_skip_freq, 1)
            # If this doesn't raise an error, it should return True
            assert result == True
        except (TypeError, ValueError):
            # Some implementations might not support single integer
            pass

    def test_layer_number_edge_cases(self):
        """Test with different layer number edge cases."""
        config = TransformerConfig(
            num_layers=4,
            hidden_size=64,
            num_attention_heads=8,
            window_size=[10, 0],
            window_attn_skip_freq=2,
        )

        # Test layer 0 (though typically layers are 1-indexed)
        # 0 % 2 == 0, so should return False
        assert (
            is_layer_window_attention(config.window_size, config.window_attn_skip_freq, 0) == False
        )

        # Test negative layer numbers
        # -1 % 2 != 0 in Python, so should return True
        assert (
            is_layer_window_attention(config.window_size, config.window_attn_skip_freq, -1) == True
        )
        assert (
            is_layer_window_attention(config.window_size, config.window_attn_skip_freq, -2) == False
        )  # -2 % 2 == 0

    def test_comprehensive_scenario(self):
        """Test a comprehensive scenario with multiple configurations."""
        scenarios = [
            {
                "config": TransformerConfig(
                    num_layers=12,
                    hidden_size=64,
                    num_attention_heads=8,
                    window_size=[16, 0],
                    window_attn_skip_freq=4,
                ),
                "expected": {
                    1: True,
                    2: True,
                    3: True,
                    4: False,  # First group
                    5: True,
                    6: True,
                    7: True,
                    8: False,  # Second group
                    9: True,
                    10: True,
                    11: True,
                    12: False,  # Third group
                },
            },
            {
                "config": TransformerConfig(
                    num_layers=6,
                    hidden_size=64,
                    num_attention_heads=8,
                    window_size=[8, 8],
                    window_attn_skip_freq=[True, True, False, False, True, False],
                ),
                "expected": {1: True, 2: True, 3: False, 4: False, 5: True, 6: False},
            },
        ]

        for i, scenario in enumerate(scenarios):
            config = scenario["config"]
            expected = scenario["expected"]

            for layer_number, expected_result in expected.items():
                result = is_layer_window_attention(
                    config.window_size, config.window_attn_skip_freq, layer_number
                )
                assert (
                    result == expected_result
                ), f"Scenario {i+1}, Layer {layer_number}: expected {expected_result}, got {result}"


@pytest.mark.single_rank
class TestIsLayerWindowAttentionIntegration:
    """Integration tests for is_layer_window_attention with other components."""

    def test_with_transformer_config_validation(self):
        """Test that function works with fully validated TransformerConfig objects."""
        config = TransformerConfig(
            num_layers=8,
            hidden_size=768,
            num_attention_heads=12,
            window_size=[128, 0],
            window_attn_skip_freq=2,
            use_cpu_initialization=True,
        )

        # Function should work with complete config
        for layer in range(1, 9):
            result = is_layer_window_attention(
                config.window_size, config.window_attn_skip_freq, layer
            )
            expected = layer % 2 != 0  # Skip every 2nd layer
            assert result == expected

    def test_performance_with_many_layers(self):
        """Test performance with a large number of layers."""
        config = TransformerConfig(
            num_layers=1000,
            hidden_size=64,
            num_attention_heads=8,
            window_size=[10, 0],
            window_attn_skip_freq=list(range(1000)),  # Large list
        )

        # This should complete without performance issues
        results = []
        for layer in range(1, 101):  # Test first 100 layers
            result = is_layer_window_attention(
                config.window_size, config.window_attn_skip_freq, layer
            )
            results.append(result)

        # Verify some results
        assert len(results) == 100
        assert isinstance(results[0], bool)


def _scale(value, factor=1):
    return value * factor


def _unexpected_checkpoint(*args, **kwargs):
    raise AssertionError("used the checkpoint implementation for the other precision")


@pytest.mark.single_rank
@pytest.mark.parametrize("precision", [{"fp8": "e4m3"}, {"fp4": "nvfp4"}])
def test_precision_aware_checkpoint_uses_te_checkpoint_for_fp8_and_fp4(precision, monkeypatch):
    calls = []

    def fake_te_checkpoint(
        function, distribute_saved_activations, get_rng_state_tracker, tp_group, *args, **kwargs
    ):
        calls.append((distribute_saved_activations, get_rng_state_tracker, tp_group, args, kwargs))
        return function(*args, **kwargs)

    monkeypatch.setattr(
        "megatron.core.extensions.transformer_engine.te_checkpoint", fake_te_checkpoint
    )
    monkeypatch.setattr(transformer_utils.tensor_parallel, "checkpoint", _unexpected_checkpoint)
    config = SimpleNamespace(**{"fp8": None, "fp4": None, **precision})
    tp_group = object()

    output = transformer_utils.precision_aware_checkpoint(
        _scale, config, tp_group, 3, distribute_saved_activations=True, factor=2
    )

    assert output == 6
    assert calls == [
        (
            True,
            transformer_utils.tensor_parallel.random.get_cuda_rng_tracker,
            tp_group,
            (3,),
            {"factor": 2},
        )
    ]


@pytest.mark.single_rank
def test_precision_aware_checkpoint_binds_kwargs_for_tensor_parallel_checkpoint(monkeypatch):
    calls = []

    def fake_checkpoint(function, distribute_saved_activations, *args, tp_group):
        calls.append((distribute_saved_activations, args, tp_group))
        return function(*args)

    monkeypatch.setattr(transformer_utils.tensor_parallel, "checkpoint", fake_checkpoint)
    monkeypatch.setattr(
        "megatron.core.extensions.transformer_engine.te_checkpoint", _unexpected_checkpoint
    )
    config = SimpleNamespace(fp8=None, fp4=None)
    tp_group = object()

    output = transformer_utils.precision_aware_checkpoint(
        _scale, config, tp_group, 3, distribute_saved_activations=True, factor=2
    )

    assert output == 6
    # The caller's TP group must reach tensor_parallel.checkpoint, which splits the saved
    # input over it; dropping it would fall back to the global tensor-parallel group.
    assert calls == [(True, (3,), tp_group)]


class TestCoreAttentionCheckpointPolicy:
    """Selective core-attention recompute keeps Megatron's checkpoint outside chunk-wise graphs."""

    @staticmethod
    def _config(**overrides):
        values = dict(fp8=None, fp4=None, cuda_graph_impl="none")
        values.update(overrides)
        return SimpleNamespace(**values)

    @pytest.mark.parametrize(
        "config_overrides, expects_te",
        [
            (dict(), False),
            (dict(fp8="e4m3"), False),
            (dict(fp4="e2m1"), False),
            (dict(fp8="e4m3", cuda_graph_impl="transformer_engine"), False),
            (dict(fp8="e4m3", cuda_graph_impl="local"), False),
            (dict(cuda_graph_impl="full_iteration"), False),
            (dict(fp8="e4m3", cuda_graph_impl="full_iteration"), False),
            (dict(cuda_graph_impl="chunk_wise"), True),
            (dict(fp8="e4m3", cuda_graph_impl="chunk_wise"), True),
        ],
    )
    def test_core_attention_checkpoint_dispatch(self, monkeypatch, config_overrides, expects_te):
        """FP8/FP4 alone must not route the core attention through TE's checkpoint: Megatron's
        checkpoint re-enters the quantization autocast, skips graph warm-up / capture and rewinds
        graph-safe RNG states; only a chunk-wise capture needs the recompute inside the graph."""
        import megatron.core.extensions.transformer_engine as te_ext

        calls = []
        monkeypatch.setattr(
            transformer_utils.tensor_parallel,
            "checkpoint",
            lambda function, distribute, *args: calls.append(("mcore", distribute, args))
            or function(*args),
        )
        monkeypatch.setattr(
            te_ext,
            "te_checkpoint",
            lambda function, distribute, get_rng_tracker, tp_group, *args: calls.append(
                ("te", distribute, args)
            )
            or function(*args),
        )
        config = self._config(**config_overrides)
        assert transformer_utils.use_te_checkpoint_for_core_attention(config) is expects_te
        out = transformer_utils.core_attention_checkpoint(
            lambda a, b: a + b, config, None, torch.ones(2), torch.ones(2)
        )
        assert torch.equal(out, torch.full((2,), 2.0))
        assert len(calls) == 1
        backend, distribute, args = calls[0]
        assert backend == ("te" if expects_te else "mcore")
        assert distribute is False and len(args) == 2
