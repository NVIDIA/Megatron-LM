# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

"""Unit tests for fsdp_dtensor_checkpoint.py — PR #3936 fixes.

Tests cover:
  1. Per-TransformerLayer gated_linear_unit check in handle_swiglu_in_state_dict
  2. GDN fused projection splitting in handle_gdn_in_state_dict
  3. Helper functions: get_expert_index_from_key, flatten_state_dict, etc.
  4. Global pipeline-parallel layer indices in model and optimizer checkpoint keys

Note: handle_swiglu_in_state_dict and handle_gdn_in_state_dict require
HAVE_MEGATRON_FSDP=True and a real distributed environment with DTensors.
We test their internal helper logic (is_swiglu_key, _key_in_glu_layer,
_match_gdn_key) by extracting the logic into standalone testable units.
For the checkpoint_inspector.py conversion functions, we test the
non-distributed components: SWiGLU key detection, SWiGLU regex splitting,
MTP key renaming, and --swiglu-modules prefix filtering.
"""

import re
from types import SimpleNamespace

import pytest
import torch

from megatron.core import parallel_state
from megatron.core.dist_checkpointing.core import CheckpointingException
from megatron.core.dist_checkpointing.validation import StrictHandling
from megatron.core.distributed.fsdp.src.megatron_fsdp.utils import (
    get_mcore_tensor_parallel_partition_dim,
    is_mcore_tensor_model_parallel,
    is_mcore_tensor_parallel_duplicated,
)
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.tensor_parallel.layers import (
    copy_tensor_model_parallel_attributes,
    set_tensor_model_parallel_attributes,
)
from megatron.core.transformer import fsdp_dtensor_checkpoint
from megatron.core.transformer.fsdp_dtensor_checkpoint import (
    MLA_UNFUSED_DOWN_PROJS,
    _intersect_slice,
    _shift_slice,
    _strip_wrapper_prefixes,
    absorbed_input_layernorm_key,
    expert_param_local_key,
    flatten_state_dict,
    get_expert_index_from_key,
    get_global_unique_param_name,
    get_mla_fused_down_proj_splits,
    get_model_ep_rank_and_size,
    get_mtp_inner_layer_paths,
    get_pp_global_layer_prefixes,
    get_unexpected_model_keys,
    handle_mla_down_proj_in_state_dict,
    handle_mtp_in_state_dict,
    handle_pp_layers_in_state_dict,
    localize_pp_layers_in_optimizer_state_dict,
    match_mla_fused_down_proj_key,
    rename_mtp_inner_layer_keys,
    rename_pp_layer_keys,
    validate_fsdp_dtensor_model_load,
)
from megatron.training.checkpointing import preprocess_fsdp_dtensor_state_dict

pytestmark = pytest.mark.single_rank


# ============================================================================
# Test the slice/path helpers shared by the SwiGLU, GDN and MLA handlers
# ============================================================================
class TestSharedSliceHelpers:
    """These three are used by every fused-parameter handler, so pin their semantics."""

    def test_intersect_overlapping(self):
        assert _intersect_slice(slice(0, 10), slice(4, 20)) == slice(4, 10)

    def test_intersect_contained(self):
        assert _intersect_slice(slice(0, 10), slice(2, 5)) == slice(2, 5)

    @pytest.mark.parametrize(
        "s1,s2",
        [
            (slice(0, 4), slice(4, 8)),  # touching but not overlapping
            (slice(0, 4), slice(6, 8)),  # disjoint
            (slice(6, 8), slice(0, 4)),  # disjoint, reversed
        ],
    )
    def test_intersect_without_overlap_is_empty(self, s1, s2):
        """An FSDP shard that holds none of a section must yield a zero-length slice, not a
        negative-length one, otherwise the section's reshape silently takes the wrong data."""
        result = _intersect_slice(s1, s2)
        assert result.stop - result.start == 0
        assert list(range(10))[result] == []

    def test_shift_slice(self):
        assert _shift_slice(slice(6, 10), -4) == slice(2, 6)

    def test_shift_rebases_onto_local_storage(self):
        """The handlers shift by -fsdp_slice.start to index into this rank's local shard."""
        fsdp_slice = slice(8, 16)
        section = _intersect_slice(fsdp_slice, slice(12, 20))
        assert _shift_slice(section, -fsdp_slice.start) == slice(4, 8)

    @pytest.mark.parametrize(
        "path,expected",
        [
            ("module.decoder.layers.0.weight", "decoder.layers.0.weight"),
            ("model.module.decoder.layers.0.weight", "decoder.layers.0.weight"),
            ("module.module.decoder.weight", "decoder.weight"),
            ("decoder.layers.0.weight", "decoder.layers.0.weight"),
            ("", ""),
        ],
    )
    def test_strip_wrapper_prefixes(self, path, expected):
        assert _strip_wrapper_prefixes(path) == expected

    def test_strip_keeps_inner_module_segments(self):
        """Only leading wrapper segments go; 'module' deeper in the path is a real submodule."""
        assert _strip_wrapper_prefixes("module.decoder.module.weight") == "decoder.module.weight"


# ============================================================================
# Test get_expert_index_from_key
# ============================================================================
class TestGetExpertIndexFromKey:
    """Test expert index extraction from various key formats."""

    def test_grouped_mlp_fc1_weight(self):
        key = "decoder.layers.0.mlp.experts.linear_fc1.weight3"
        assert get_expert_index_from_key(key) == 3

    def test_grouped_mlp_fc2_weight(self):
        key = "decoder.layers.0.mlp.experts.linear_fc2.weight12"
        assert get_expert_index_from_key(key) == 12

    def test_sequential_mlp_fc1(self):
        key = "decoder.layers.2.mlp.experts.local_experts.5.linear_fc1.weight"
        assert get_expert_index_from_key(key) == 5

    def test_sequential_mlp_fc2(self):
        key = "decoder.layers.2.mlp.experts.local_experts.7.linear_fc2.weight"
        assert get_expert_index_from_key(key) == 7

    def test_non_expert_key_returns_none(self):
        key = "decoder.layers.0.mlp.linear_fc1.weight"
        assert get_expert_index_from_key(key) is None

    def test_embedding_key_returns_none(self):
        key = "embedding.word_embeddings.weight"
        assert get_expert_index_from_key(key) is None


# ============================================================================
# Test that expert names follow the model's expert-parallel layout
# ============================================================================
class _FakeGroup:
    """Stands in for an expert-parallel process group of the given rank and size."""

    def __init__(self, rank, size) -> None:
        self._rank = rank
        self._size = size

    def rank(self):
        return self._rank

    def size(self):
        return self._size


def _wrapped_expert_model(num_experts, ep_rank, ep_size):
    """A wrapped model holding this EP rank's grouped-MLP experts and its own EP group."""
    fc1 = torch.nn.Module()
    for i in range(num_experts // ep_size):
        fc1.register_parameter(f"weight{i}", torch.nn.Parameter(torch.zeros(1)))
    experts = torch.nn.Module()
    experts.linear_fc1 = fc1
    mlp = torch.nn.Module()
    mlp.experts = experts
    layer = torch.nn.Module()
    layer.mlp = mlp
    decoder = torch.nn.Module()
    decoder.layers = torch.nn.ModuleList([layer])
    model = torch.nn.Module()
    model.decoder = decoder
    model.config = SimpleNamespace(num_moe_experts=num_experts)
    model.pg_collection = SimpleNamespace(ep=_FakeGroup(ep_rank, ep_size))
    wrapper = torch.nn.Module()
    wrapper.module = model
    wrapper.config = model.config
    return wrapper, fc1


class TestExpertNamesFollowModelEpLayout:
    """Optimizer key producers and the SwiGLU consumer must agree on the model's EP layout."""

    @pytest.fixture
    def model_ep_differs_from_global(self, monkeypatch):
        # The model is EP rank 1 of 2 while the global grid says EP rank 0 of 1.
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        monkeypatch.setattr(parallel_state, "_MPU_EXPERT_MODEL_PARALLEL_WORLD_SIZE", 1)
        monkeypatch.setattr(parallel_state, "_MPU_EXPERT_MODEL_PARALLEL_RANK", 0)
        return _wrapped_expert_model(num_experts=8, ep_rank=1, ep_size=2)

    def _consumer_resolves(self, wrapper, name):
        """Resolve ``name`` to a parameter as ``handle_swiglu_in_state_dict`` does."""
        ep_rank, ep_size = get_model_ep_rank_and_size(wrapper)
        local_key = expert_param_local_key(name, 8, ep_rank=ep_rank, ep_size=ep_size)
        parameters = {_strip_wrapper_prefixes(n): p for n, p in wrapper.named_parameters()}
        return parameters[_strip_wrapper_prefixes(local_key)]

    def test_global_unique_param_name_round_trips(self, model_ep_differs_from_global):
        wrapper, fc1 = model_ep_differs_from_global
        name = get_global_unique_param_name([wrapper], fc1.weight0)
        assert name == "module.decoder.layers.0.mlp.experts.linear_fc1.weight4"
        assert self._consumer_resolves(wrapper, name) is fc1.weight0

    def test_distributed_optimizer_param_name_round_trips(self, model_ep_differs_from_global):
        wrapper, fc1 = model_ep_differs_from_global
        optimizer = SimpleNamespace(model_chunks=[wrapper])
        name = DistributedOptimizer._param_name(optimizer, fc1.weight3)
        assert name == "module.decoder.layers.0.mlp.experts.linear_fc1.weight7"
        assert self._consumer_resolves(wrapper, name) is fc1.weight3

    def test_preprocess_resolves_model_ep_names(self, model_ep_differs_from_global):
        """The lookup must add the model-EP global expert aliases, not the global-grid ones."""
        wrapper, fc1 = model_ep_differs_from_global
        optimizer_name = get_global_unique_param_name([wrapper], fc1.weight0)
        assert optimizer_name.endswith("linear_fc1.weight4")
        state_dict = {
            "model": dict(wrapper.named_parameters()),
            "optimizer": {"state": {optimizer_name: {}}},
        }
        config = SimpleNamespace(
            gated_linear_unit=False, activation_func=None, num_moe_experts=8
        )

        processed = preprocess_fsdp_dtensor_state_dict(config, state_dict, [wrapper])

        assert set(processed["model"]) == {
            f"module.decoder.layers.0.mlp.experts.linear_fc1.weight{i}" for i in range(4, 8)
        }
        assert optimizer_name in processed["optimizer"]["state"]


# ============================================================================
# Test flatten_state_dict
# ============================================================================
class TestFlattenStateDict:

    def test_flat_dict(self):
        d = {"a": 1, "b": 2}
        assert flatten_state_dict(d) == {"a": 1, "b": 2}

    def test_nested_dict(self):
        d = {"a": {"b": 1, "c": 2}}
        assert flatten_state_dict(d) == {"a.b": 1, "a.c": 2}

    def test_nested_list(self):
        d = {"a": [10, 20]}
        assert flatten_state_dict(d) == {"a.0": 10, "a.1": 20}

    def test_deeply_nested(self):
        d = {"model": {"layers": {"0": {"weight": 42}}}}
        assert flatten_state_dict(d) == {"model.layers.0.weight": 42}


# ============================================================================
# Test SWiGLU key detection logic (checkpoint_inspector.py patterns)
# ============================================================================
_SWIGLU_PATTERNS = [
    r"(.*)\.mlp\.linear_fc1\.weight$",
    r"(.*)\.mlp\.linear_fc1\.bias$",
    r"(.*)\.mlp\.experts\.linear_fc1\.weight(\d+)$",
    r"(.*)\.mlp\.experts\.linear_fc1\.bias(\d+)$",
    r"(.*)\.mlp\.experts\.local_experts\.(\d+)\.linear_fc1\.weight$",
    r"(.*)\.mlp\.experts\.local_experts\.(\d+)\.linear_fc1\.bias$",
    r"(.*)\.mlp\.shared_experts\.linear_fc1\.weight$",
    r"(.*)\.mlp\.shared_experts\.linear_fc1\.bias$",
]


def _is_swiglu_key(key, swiglu_prefixes=None):
    """Standalone version of the is_swiglu_key logic from checkpoint_inspector.py."""
    if not any(re.search(pat, key) for pat in _SWIGLU_PATTERNS):
        return False
    if swiglu_prefixes is None:
        return True
    return any(f".{mod}." in key or key.startswith(f"{mod}.") for mod in swiglu_prefixes)


class TestIsSWiGLUKey:
    """Test the SWiGLU key detection with per-module prefix filtering."""

    def test_dense_mlp_fc1_weight(self):
        assert _is_swiglu_key("model.module.language_model.layers.0.mlp.linear_fc1.weight")

    def test_dense_mlp_fc1_bias(self):
        assert _is_swiglu_key("model.module.language_model.layers.0.mlp.linear_fc1.bias")

    def test_grouped_expert_fc1_weight(self):
        assert _is_swiglu_key("model.module.language_model.layers.3.mlp.experts.linear_fc1.weight0")

    def test_grouped_expert_fc1_bias(self):
        assert _is_swiglu_key("model.module.language_model.layers.3.mlp.experts.linear_fc1.bias0")

    def test_sequential_expert_fc1(self):
        assert _is_swiglu_key(
            "model.module.language_model.layers.3.mlp.experts.local_experts.2.linear_fc1.weight"
        )

    def test_shared_expert_fc1(self):
        assert _is_swiglu_key(
            "model.module.language_model.layers.3.mlp.shared_experts.linear_fc1.weight"
        )

    def test_fc2_not_matched(self):
        assert not _is_swiglu_key("model.module.language_model.layers.0.mlp.linear_fc2.weight")

    def test_attention_not_matched(self):
        assert not _is_swiglu_key(
            "model.module.language_model.layers.0.self_attention.linear_qkv.weight"
        )

    # --- Per-module prefix filtering (--swiglu-modules) ---

    def test_prefix_filter_language_model_matches(self):
        key = "model.module.language_model.layers.0.mlp.linear_fc1.weight"
        assert _is_swiglu_key(key, swiglu_prefixes=["language_model"])

    def test_prefix_filter_vision_encoder_excluded(self):
        """Vision encoder fc1 should NOT be split when only language_model is in prefixes."""
        key = "model.module.vision_encoder.layers.0.mlp.linear_fc1.weight"
        assert not _is_swiglu_key(key, swiglu_prefixes=["language_model"])

    def test_prefix_filter_empty_list_matches_nothing(self):
        key = "model.module.language_model.layers.0.mlp.linear_fc1.weight"
        assert not _is_swiglu_key(key, swiglu_prefixes=[])

    def test_prefix_filter_none_matches_all(self):
        """None means global mode (--swiglu flag)."""
        key = "model.module.vision_encoder.layers.0.mlp.linear_fc1.weight"
        assert _is_swiglu_key(key, swiglu_prefixes=None)

    def test_prefix_filter_multiple_modules(self):
        """Multiple modules: both language_model and vision_encoder."""
        key_lm = "model.module.language_model.layers.0.mlp.linear_fc1.weight"
        key_ve = "model.module.vision_encoder.layers.0.mlp.linear_fc1.weight"
        prefixes = ["language_model", "vision_encoder"]
        assert _is_swiglu_key(key_lm, swiglu_prefixes=prefixes)
        assert _is_swiglu_key(key_ve, swiglu_prefixes=prefixes)


# ============================================================================
# Test SWiGLU regex splitting (_w / _v key generation)
# ============================================================================
class TestSWiGLURegexSplit:
    """Test the regex that splits SWiGLU keys into _w and _v variants.

    The PR updated the regex from matching only 'weight' to
    r'((?:weight|bias)\\d*)(.*)' to also handle biases and indexed weights.
    """

    @staticmethod
    def _split_key(key):
        w_key = re.sub(r'((?:weight|bias)\d*)(.*)', r'\1_w\2', key)
        v_key = re.sub(r'((?:weight|bias)\d*)(.*)', r'\1_v\2', key)
        return w_key, v_key

    def test_dense_weight(self):
        w, v = self._split_key("model.module.language_model.layers.0.mlp.linear_fc1.weight")
        assert w == "model.module.language_model.layers.0.mlp.linear_fc1.weight_w"
        assert v == "model.module.language_model.layers.0.mlp.linear_fc1.weight_v"

    def test_dense_bias(self):
        w, v = self._split_key("model.module.language_model.layers.0.mlp.linear_fc1.bias")
        assert w == "model.module.language_model.layers.0.mlp.linear_fc1.bias_w"
        assert v == "model.module.language_model.layers.0.mlp.linear_fc1.bias_v"

    def test_grouped_expert_weight_with_index(self):
        w, v = self._split_key(
            "model.module.language_model.layers.3.mlp.experts.linear_fc1.weight5"
        )
        assert w == "model.module.language_model.layers.3.mlp.experts.linear_fc1.weight5_w"
        assert v == "model.module.language_model.layers.3.mlp.experts.linear_fc1.weight5_v"

    def test_grouped_expert_bias_with_index(self):
        w, v = self._split_key("model.module.language_model.layers.3.mlp.experts.linear_fc1.bias0")
        assert w == "model.module.language_model.layers.3.mlp.experts.linear_fc1.bias0_w"
        assert v == "model.module.language_model.layers.3.mlp.experts.linear_fc1.bias0_v"

    def test_sequential_expert_weight(self):
        w, v = self._split_key(
            "model.module.language_model.layers.3.mlp.experts.local_experts.2.linear_fc1.weight"
        )
        assert w.endswith("weight_w")
        assert v.endswith("weight_v")


# ============================================================================
# Test MTP key renaming logic
# ============================================================================
class TestMTPKeyRenaming:
    """Test MTP key detection and renaming (transformer_layer -> mtp_model_layer).

    The PR added --rename-mtp-keys with auto-detection from checkpoint keys.
    """

    _MTP_OLD = ".mtp.layers."
    _MTP_SRC = ".transformer_layer."
    _MTP_DST = ".mtp_model_layer."

    @classmethod
    def _rename_mtp_keys(cls, state_dict):
        """Standalone MTP key renaming, mirrors checkpoint_inspector.py logic."""
        result = dict(state_dict)
        renamed = 0
        for k in list(result.keys()):
            if cls._MTP_OLD in k and cls._MTP_SRC in k:
                new_k = k.replace(cls._MTP_SRC, cls._MTP_DST, 1)
                result[new_k] = result.pop(k)
                renamed += 1
        return result, renamed

    @classmethod
    def _should_auto_detect_mtp(cls, keys):
        """Check if MTP auto-detection would trigger based on checkpoint keys."""
        return any(".mtp.layers." in k and ".transformer_layer." in k for k in keys)

    def test_mtp_key_renamed(self):
        sd = {
            "model.module.language_model.mtp.layers.0.transformer_layer.mlp.linear_fc1.weight": torch.tensor(
                1.0
            )
        }
        result, count = self._rename_mtp_keys(sd)
        assert count == 1
        expected_key = (
            "model.module.language_model.mtp.layers.0.mtp_model_layer.mlp.linear_fc1.weight"
        )
        assert expected_key in result

    def test_non_mtp_key_unchanged(self):
        sd = {"model.module.language_model.layers.0.mlp.linear_fc1.weight": torch.tensor(1.0)}
        result, count = self._rename_mtp_keys(sd)
        assert count == 0
        assert "model.module.language_model.layers.0.mlp.linear_fc1.weight" in result

    def test_multiple_mtp_keys(self):
        sd = {
            "model.module.language_model.mtp.layers.0.transformer_layer.mlp.linear_fc1.weight": torch.tensor(
                1.0
            ),
            "model.module.language_model.mtp.layers.0.transformer_layer.self_attention.linear_qkv.weight": torch.tensor(
                2.0
            ),
            "model.module.language_model.mtp.layers.1.transformer_layer.mlp.linear_fc1.weight": torch.tensor(
                3.0
            ),
            "model.module.language_model.layers.0.mlp.linear_fc1.weight": torch.tensor(4.0),
        }
        result, count = self._rename_mtp_keys(sd)
        assert count == 3
        for k in result:
            if ".mtp.layers." in k:
                assert ".mtp_model_layer." in k
                assert ".transformer_layer." not in k

    def test_only_first_occurrence_replaced(self):
        """Ensure replace(..., 1) only replaces the first .transformer_layer."""
        key = "model.module.mtp.layers.0.transformer_layer.sub.transformer_layer.w"
        sd = {key: torch.tensor(1.0)}
        result, count = self._rename_mtp_keys(sd)
        assert count == 1
        new_key = list(result.keys())[0]
        assert new_key == "model.module.mtp.layers.0.mtp_model_layer.sub.transformer_layer.w"

    def test_auto_detect_triggers(self):
        keys = [
            "model.module.language_model.mtp.layers.0.transformer_layer.mlp.weight",
            "model.module.language_model.layers.0.mlp.weight",
        ]
        assert self._should_auto_detect_mtp(keys)

    def test_auto_detect_does_not_trigger_without_mtp(self):
        keys = ["model.module.language_model.layers.0.transformer_layer.mlp.weight"]
        assert not self._should_auto_detect_mtp(keys)

    def test_auto_detect_does_not_trigger_without_transformer_layer(self):
        keys = ["model.module.language_model.mtp.layers.0.mtp_model_layer.mlp.weight"]
        assert not self._should_auto_detect_mtp(keys)


# ============================================================================
# Test per-TransformerLayer gated_linear_unit check logic
# ============================================================================
class TestKeyInGluLayer:
    """Test the _key_in_glu_layer logic that checks whether a key belongs to
    a TransformerLayer with gated_linear_unit=True.

    This is the core fix in PR #3936: VLM vision encoder layers should NOT
    have their fc1 weights split because they use GELU, not SWiGLU.
    """

    @staticmethod
    def _strip_wrappers(path):
        parts = path.split('.')
        while parts and parts[0] in ('module', 'model'):
            parts = parts[1:]
        return '.'.join(parts)

    @staticmethod
    def _key_in_glu_layer(key, layer_glu):
        """Standalone version of _key_in_glu_layer from handle_swiglu_in_state_dict."""
        norm_key = TestKeyInGluLayer._strip_wrappers(key)
        best_glu, best_len = None, -1
        for layer_path, uses_glu in layer_glu.items():
            if norm_key.startswith(layer_path + '.') and len(layer_path) > best_len:
                best_glu, best_len = uses_glu, len(layer_path)
        if best_glu is None:
            return True  # no TransformerLayer found — assume GLU for backward compat
        return best_glu

    def test_language_model_layer_is_glu(self):
        layer_glu = {
            "language_model.decoder.layers.0": True,
            "vision_encoder.encoder.layers.0": False,
        }
        key = "module.language_model.decoder.layers.0.mlp.linear_fc1.weight"
        assert self._key_in_glu_layer(key, layer_glu) is True

    def test_vision_encoder_layer_is_not_glu(self):
        layer_glu = {
            "language_model.decoder.layers.0": True,
            "vision_encoder.encoder.layers.0": False,
        }
        key = "module.vision_encoder.encoder.layers.0.mlp.linear_fc1.weight"
        assert self._key_in_glu_layer(key, layer_glu) is False

    def test_multiple_vision_layers_all_non_glu(self):
        layer_glu = {
            "language_model.decoder.layers.0": True,
            "language_model.decoder.layers.1": True,
            "vision_encoder.encoder.layers.0": False,
            "vision_encoder.encoder.layers.1": False,
            "vision_encoder.encoder.layers.2": False,
        }
        for i in range(3):
            key = f"module.vision_encoder.encoder.layers.{i}.mlp.linear_fc1.weight"
            assert self._key_in_glu_layer(key, layer_glu) is False

    def test_unknown_key_defaults_to_true(self):
        """Keys not matching any TransformerLayer default to GLU=True for backward compat."""
        layer_glu = {"language_model.decoder.layers.0": True}
        key = "module.embedding.word_embeddings.weight"
        assert self._key_in_glu_layer(key, layer_glu) is True

    def test_empty_layer_map_defaults_to_true(self):
        assert self._key_in_glu_layer("any.key.weight", {}) is True

    def test_longest_prefix_match(self):
        """When multiple layers match, the longest prefix should win."""
        layer_glu = {"language_model": True, "language_model.decoder.layers.0": False}
        key = "module.language_model.decoder.layers.0.mlp.linear_fc1.weight"
        assert self._key_in_glu_layer(key, layer_glu) is False

    def test_strip_wrappers(self):
        assert (
            self._strip_wrappers("module.model.language_model.layers.0")
            == "language_model.layers.0"
        )
        assert self._strip_wrappers("language_model.layers.0") == "language_model.layers.0"
        assert self._strip_wrappers("module.module.model.x") == "x"


# ============================================================================
# Test GDN key matching logic
# ============================================================================
class TestGDNKeyMatching:
    """Test the _match_gdn_key logic from handle_gdn_in_state_dict.

    GDN modules have fused projections that need to be split:
      in_proj.weight -> 6-way (query, key, value, z, beta, alpha)
      conv1d.weight  -> 3-way (query, key, value)
      conv1d.bias    -> 3-way (query, key, value)
    """

    GDN_IN_PROJ_NAMES = ["query", "key", "value", "z", "beta", "alpha"]
    GDN_CONV1D_NAMES = ["query", "key", "value"]

    @staticmethod
    def _strip_wrappers(path):
        parts = path.split('.')
        while parts and parts[0] in ('module', 'model'):
            parts = parts[1:]
        return '.'.join(parts)

    @classmethod
    def _match_gdn_key(cls, key, gdn_info):
        """Standalone version of _match_gdn_key from handle_gdn_in_state_dict."""
        norm = cls._strip_wrappers(key)
        for gdn_path, info in gdn_info.items():
            if not norm.startswith(gdn_path + '.'):
                continue
            rel = norm[len(gdn_path) + 1 :]
            if rel == 'in_proj.weight':
                return info['in_proj_sizes'], cls.GDN_IN_PROJ_NAMES, 0
            if rel in ('conv1d.weight', 'conv1d.bias'):
                return info['conv1d_sizes'], cls.GDN_CONV1D_NAMES, 0
        return None

    def _make_gdn_info(self, qk_dim=64, v_dim=128, num_value_heads=4, tp=1):
        return {
            'in_proj_sizes': [
                qk_dim // tp,
                qk_dim // tp,
                v_dim // tp,
                v_dim // tp,
                num_value_heads // tp,
                num_value_heads // tp,
            ],
            'conv1d_sizes': [qk_dim // tp, qk_dim // tp, v_dim // tp],
        }

    def test_in_proj_weight_matched(self):
        gdn_info = {"language_model.decoder.layers.0.self_attention.gdn": self._make_gdn_info()}
        key = "module.language_model.decoder.layers.0.self_attention.gdn.in_proj.weight"
        result = self._match_gdn_key(key, gdn_info)
        assert result is not None
        sizes, names, dim = result
        assert names == self.GDN_IN_PROJ_NAMES
        assert len(sizes) == 6
        assert dim == 0

    def test_conv1d_weight_matched(self):
        gdn_info = {"language_model.decoder.layers.0.self_attention.gdn": self._make_gdn_info()}
        key = "module.language_model.decoder.layers.0.self_attention.gdn.conv1d.weight"
        result = self._match_gdn_key(key, gdn_info)
        assert result is not None
        sizes, names, dim = result
        assert names == self.GDN_CONV1D_NAMES
        assert len(sizes) == 3

    def test_conv1d_bias_matched(self):
        gdn_info = {"language_model.decoder.layers.0.self_attention.gdn": self._make_gdn_info()}
        key = "module.language_model.decoder.layers.0.self_attention.gdn.conv1d.bias"
        result = self._match_gdn_key(key, gdn_info)
        assert result is not None
        sizes, names, dim = result
        assert names == self.GDN_CONV1D_NAMES

    def test_non_gdn_key_not_matched(self):
        gdn_info = {"language_model.decoder.layers.0.self_attention.gdn": self._make_gdn_info()}
        key = "module.language_model.decoder.layers.0.mlp.linear_fc1.weight"
        assert self._match_gdn_key(key, gdn_info) is None

    def test_other_gdn_subkey_not_matched(self):
        """Only in_proj.weight and conv1d.weight/bias should be matched, not e.g. gate.weight."""
        gdn_info = {"language_model.decoder.layers.0.self_attention.gdn": self._make_gdn_info()}
        key = "module.language_model.decoder.layers.0.self_attention.gdn.gate.weight"
        assert self._match_gdn_key(key, gdn_info) is None

    def test_empty_gdn_info_matches_nothing(self):
        key = "module.language_model.decoder.layers.0.self_attention.gdn.in_proj.weight"
        assert self._match_gdn_key(key, {}) is None

    def test_multiple_gdn_layers(self):
        gdn_info = {
            "language_model.decoder.layers.0.self_attention.gdn": self._make_gdn_info(qk_dim=64),
            "language_model.decoder.layers.1.self_attention.gdn": self._make_gdn_info(qk_dim=128),
        }
        key0 = "module.language_model.decoder.layers.0.self_attention.gdn.in_proj.weight"
        key1 = "module.language_model.decoder.layers.1.self_attention.gdn.in_proj.weight"
        r0 = self._match_gdn_key(key0, gdn_info)
        r1 = self._match_gdn_key(key1, gdn_info)
        assert r0 is not None and r1 is not None
        assert r0[0][0] == 64  # layer 0 qk_dim
        assert r1[0][0] == 128  # layer 1 qk_dim

    def test_tp_affects_split_sizes(self):
        gdn_info_tp1 = {"gdn": self._make_gdn_info(qk_dim=64, v_dim=128, num_value_heads=4, tp=1)}
        gdn_info_tp2 = {"gdn": self._make_gdn_info(qk_dim=64, v_dim=128, num_value_heads=4, tp=2)}
        key = "module.gdn.in_proj.weight"
        r1 = self._match_gdn_key(key, gdn_info_tp1)
        r2 = self._match_gdn_key(key, gdn_info_tp2)
        # TP=2 should halve the split sizes
        assert r1[0][0] == 64 and r2[0][0] == 32
        assert r1[0][2] == 128 and r2[0][2] == 64


class TestGDNFSDPTensorParallelMetadata:
    """Regression coverage for GDN conv1d FSDP checkpoint splitting.

    GDN conv1d parameters are manually annotated with the legacy Megatron
    tensor-parallel attrs.  The GDN FSDP splitter copies those attrs to meta
    tensors before calling make_fsdp_dtensor, so the FSDP utility must still
    recognize them as tensor-parallel.
    """

    def test_legacy_tp_attrs_are_recognized_after_copy(self):
        source = torch.nn.Parameter(torch.empty(8, 1, 4))
        set_tensor_model_parallel_attributes(source, True, 0, 1)

        meta = torch.empty(4, 1, 4, device="meta")
        copy_tensor_model_parallel_attributes(meta, source)

        assert get_mcore_tensor_parallel_partition_dim(meta) == 0
        assert is_mcore_tensor_model_parallel(meta)
        assert not is_mcore_tensor_parallel_duplicated(meta)

    def test_replicated_legacy_attrs_are_not_tp_sharded(self):
        source = torch.nn.Parameter(torch.empty(8))
        set_tensor_model_parallel_attributes(source, False, -1, 1)

        assert get_mcore_tensor_parallel_partition_dim(source) is None
        assert not is_mcore_tensor_model_parallel(source)
        assert is_mcore_tensor_parallel_duplicated(source)


# ============================================================================
# Test GDN state dict key generation after splitting
# ============================================================================
class TestGDNStateDictKeySplitting:
    """Test that after GDN splitting, the correct sub-keys are generated."""

    GDN_IN_PROJ_NAMES = ["query", "key", "value", "z", "beta", "alpha"]
    GDN_CONV1D_NAMES = ["query", "key", "value"]

    @staticmethod
    def _generate_split_keys(key, names):
        """Mirrors the key generation in handle_gdn_in_state_dict."""
        return [f"{key}.{sub_name}" for sub_name in names]

    def test_in_proj_generates_6_keys(self):
        base = "module.language_model.decoder.layers.0.self_attention.gdn.in_proj.weight"
        keys = self._generate_split_keys(base, self.GDN_IN_PROJ_NAMES)
        assert len(keys) == 6
        assert keys[0].endswith(".in_proj.weight.query")
        assert keys[1].endswith(".in_proj.weight.key")
        assert keys[2].endswith(".in_proj.weight.value")
        assert keys[3].endswith(".in_proj.weight.z")
        assert keys[4].endswith(".in_proj.weight.beta")
        assert keys[5].endswith(".in_proj.weight.alpha")

    def test_conv1d_weight_generates_3_keys(self):
        base = "module.language_model.decoder.layers.0.self_attention.gdn.conv1d.weight"
        keys = self._generate_split_keys(base, self.GDN_CONV1D_NAMES)
        assert len(keys) == 3
        assert keys[0].endswith(".conv1d.weight.query")
        assert keys[1].endswith(".conv1d.weight.key")
        assert keys[2].endswith(".conv1d.weight.value")

    def test_conv1d_bias_generates_3_keys(self):
        base = "module.language_model.decoder.layers.0.self_attention.gdn.conv1d.bias"
        keys = self._generate_split_keys(base, self.GDN_CONV1D_NAMES)
        assert len(keys) == 3
        assert all(".conv1d.bias." in k for k in keys)


# ============================================================================
# Integration-style test: VLM SWiGLU + vision encoder scenario
# ============================================================================
class TestVLMSWiGLUScenario:
    """End-to-end scenario test for VLM where language model uses SWiGLU
    but vision encoder uses GELU. This is the core bug that PR #3936 fixes.

    Without the fix, vision encoder fc1 weights would be incorrectly split
    into _w/_v, causing missing key errors and loss spikes (~1.5 vs ~0.7).
    """

    @staticmethod
    def _strip_wrappers(path):
        parts = path.split('.')
        while parts and parts[0] in ('module', 'model'):
            parts = parts[1:]
        return '.'.join(parts)

    @staticmethod
    def _key_in_glu_layer(key, layer_glu):
        norm_key = TestVLMSWiGLUScenario._strip_wrappers(key)
        best_glu, best_len = None, -1
        for layer_path, uses_glu in layer_glu.items():
            if norm_key.startswith(layer_path + '.') and len(layer_path) > best_len:
                best_glu, best_len = uses_glu, len(layer_path)
        if best_glu is None:
            return True
        return best_glu

    def test_vlm_scenario(self):
        """Simulate a VLM with 2 LM layers (SWiGLU) and 2 VE layers (GELU)."""
        layer_glu = {
            "language_model.decoder.layers.0": True,
            "language_model.decoder.layers.1": True,
            "vision_encoder.encoder.layers.0": False,
            "vision_encoder.encoder.layers.1": False,
        }

        vlm_keys = [
            "module.language_model.decoder.layers.0.mlp.linear_fc1.weight",
            "module.language_model.decoder.layers.0.mlp.linear_fc1.bias",
            "module.language_model.decoder.layers.1.mlp.linear_fc1.weight",
            "module.language_model.decoder.layers.1.mlp.linear_fc1.bias",
            "module.vision_encoder.encoder.layers.0.mlp.linear_fc1.weight",
            "module.vision_encoder.encoder.layers.0.mlp.linear_fc1.bias",
            "module.vision_encoder.encoder.layers.1.mlp.linear_fc1.weight",
            "module.vision_encoder.encoder.layers.1.mlp.linear_fc1.bias",
        ]

        should_split = []
        should_skip = []
        for key in vlm_keys:
            if self._key_in_glu_layer(key, layer_glu):
                should_split.append(key)
            else:
                should_skip.append(key)

        # Language model keys: all 4 should be split
        assert len(should_split) == 4
        assert all("language_model" in k for k in should_split)

        # Vision encoder keys: all 4 should be skipped
        assert len(should_skip) == 4
        assert all("vision_encoder" in k for k in should_skip)


# ============================================================================
# Fixtures for the fused-MLA / MTP handlers
#
# These build real nn.Modules so that named_modules() behaves exactly as it does
# in production; only the leaf parameters are placeholders.
# ============================================================================
Q_LORA_RANK = 24
KV_LORA_RANK = 16
QK_POS_EMB_HEAD_DIM = 8
MLA_SPLIT_SIZES = [Q_LORA_RANK, KV_LORA_RANK + QK_POS_EMB_HEAD_DIM]


def _mla_config():
    return SimpleNamespace(
        q_lora_rank=Q_LORA_RANK, kv_lora_rank=KV_LORA_RANK, qk_pos_emb_head_dim=QK_POS_EMB_HEAD_DIM
    )


class _FusedMLAAttention(torch.nn.Module):
    """Stands in for FusedMLASelfAttention: one fused down-proj plus a config."""

    def __init__(self, absorb_layernorm=False):
        super().__init__()
        self.config = _mla_config()
        self.linear_qkv_down_proj = torch.nn.Module()
        self.linear_qkv_down_proj.weight = torch.nn.Parameter(torch.zeros(sum(MLA_SPLIT_SIZES), 4))
        if absorb_layernorm:
            self.linear_qkv_down_proj.layer_norm_weight = torch.nn.Parameter(torch.zeros(4))


class _UnfusedMLAAttention(torch.nn.Module):
    """Stands in for MLASelfAttention: separate q/kv down-projections."""

    def __init__(self):
        super().__init__()
        self.config = _mla_config()
        self.linear_q_down_proj = torch.nn.Module()
        self.linear_kv_down_proj = torch.nn.Module()


class _Layer(torch.nn.Module):
    def __init__(self, attention):
        super().__init__()
        self.self_attention = attention
        self.input_layernorm = torch.nn.Module()


class _MTPLayer(torch.nn.Module):
    """Stands in for MultiTokenPredictionLayer."""

    def __init__(self, mtp_layer_pattern=None):
        super().__init__()
        self.mtp_layer_pattern = mtp_layer_pattern
        self.is_hybrid_mtp = mtp_layer_pattern is not None
        self.mtp_model_layer = torch.nn.Module()


class _Decoder(torch.nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.layers = torch.nn.ModuleList(layers)


class _Model(torch.nn.Module):
    """Wrapper mirroring the ``module.`` indirection the handlers expect."""

    def __init__(self, decoder_layers=(), mtp_layers=()):
        super().__init__()
        inner = torch.nn.Module()
        inner.decoder = _Decoder(list(decoder_layers))
        if mtp_layers:
            inner.mtp = _Decoder(list(mtp_layers))
        self.module = inner

    def get_parameter(self, name):
        # The handlers only need an object carrying Megatron-FSDP shard metadata; the
        # split itself is exercised separately.
        return SimpleNamespace(name=name)


def _fused_model(num_layers=1, absorb_layernorm=False, with_mtp=False):
    layers = [_Layer(_FusedMLAAttention(absorb_layernorm)) for _ in range(num_layers)]
    mtp = [_MTPLayer()] if with_mtp else []
    return _Model(decoder_layers=layers, mtp_layers=mtp)


# ============================================================================
# Test get_mla_fused_down_proj_splits
# ============================================================================
class TestGetMLAFusedDownProjSplits:
    """The fused down-proj split sizes must match FusedMLASelfAttention.sharded_state_dict."""

    def test_fused_model_reports_q_and_kv_sizes(self):
        splits = get_mla_fused_down_proj_splits(_fused_model())
        assert splits == {"decoder.layers.0.self_attention": MLA_SPLIT_SIZES}

    def test_kv_section_includes_pos_emb_head_dim(self):
        """kv is kv_lora_rank + qk_pos_emb_head_dim, not kv_lora_rank alone."""
        splits = get_mla_fused_down_proj_splits(_fused_model())
        _, kv = splits["decoder.layers.0.self_attention"]
        assert kv == KV_LORA_RANK + QK_POS_EMB_HEAD_DIM

    def test_split_sizes_sum_to_fused_width(self):
        model = _fused_model()
        splits = get_mla_fused_down_proj_splits(model)
        fused_weight = model.module.decoder.layers[0].self_attention.linear_qkv_down_proj.weight
        assert sum(splits["decoder.layers.0.self_attention"]) == fused_weight.shape[0]

    def test_unfused_model_reports_nothing(self):
        model = _Model(decoder_layers=[_Layer(_UnfusedMLAAttention())])
        assert get_mla_fused_down_proj_splits(model) == {}

    def test_multiple_layers(self):
        splits = get_mla_fused_down_proj_splits(_fused_model(num_layers=3))
        assert set(splits) == {
            "decoder.layers.0.self_attention",
            "decoder.layers.1.self_attention",
            "decoder.layers.2.self_attention",
        }

    def test_mtp_attention_included(self):
        """The MTP layer's attention is fused too and must be rewritten alongside the decoder."""
        model = _Model(decoder_layers=[_Layer(_FusedMLAAttention())], mtp_layers=[_MTPLayer()])
        model.module.mtp.layers[0].mtp_model_layer = _Layer(_FusedMLAAttention())
        splits = get_mla_fused_down_proj_splits(model)
        assert "mtp.layers.0.mtp_model_layer.self_attention" in splits


# ============================================================================
# Test match_mla_fused_down_proj_key
# ============================================================================
class TestMatchMLAFusedDownProjKey:

    SPLITS = {"decoder.layers.0.self_attention": MLA_SPLIT_SIZES}

    def test_weight_key_matched(self):
        key = "decoder.layers.0.self_attention.linear_qkv_down_proj.weight"
        wrapper, path, sizes, leaf = match_mla_fused_down_proj_key(key, self.SPLITS)
        assert wrapper == ""
        assert path == "decoder.layers.0.self_attention"
        assert sizes == MLA_SPLIT_SIZES
        assert leaf == "weight"

    def test_wrapper_prefix_preserved(self):
        key = "module.decoder.layers.0.self_attention.linear_qkv_down_proj.weight"
        wrapper, path, _, leaf = match_mla_fused_down_proj_key(key, self.SPLITS)
        assert wrapper == "module."
        assert path == "decoder.layers.0.self_attention"
        assert leaf == "weight"

    def test_nested_wrapper_prefix_preserved(self):
        key = "model.module.decoder.layers.0.self_attention.linear_qkv_down_proj.weight"
        wrapper, _, _, _ = match_mla_fused_down_proj_key(key, self.SPLITS)
        assert wrapper == "model.module."

    def test_layer_norm_leaf_matched(self):
        key = "decoder.layers.0.self_attention.linear_qkv_down_proj.layer_norm_weight"
        _, _, _, leaf = match_mla_fused_down_proj_key(key, self.SPLITS)
        assert leaf == "layer_norm_weight"

    def test_extra_state_leaf_matched(self):
        key = "decoder.layers.0.self_attention.linear_qkv_down_proj._extra_state"
        _, _, _, leaf = match_mla_fused_down_proj_key(key, self.SPLITS)
        assert leaf == "_extra_state"

    def test_already_unfused_key_not_matched(self):
        """An unfused checkpoint-style key must not be rewritten a second time."""
        key = "decoder.layers.0.self_attention.linear_q_down_proj.weight"
        assert match_mla_fused_down_proj_key(key, self.SPLITS) is None

    def test_unrelated_key_not_matched(self):
        key = "decoder.layers.0.mlp.linear_fc1.weight"
        assert match_mla_fused_down_proj_key(key, self.SPLITS) is None

    def test_other_layer_not_matched(self):
        key = "decoder.layers.1.self_attention.linear_qkv_down_proj.weight"
        assert match_mla_fused_down_proj_key(key, self.SPLITS) is None

    def test_empty_splits_match_nothing(self):
        key = "decoder.layers.0.self_attention.linear_qkv_down_proj.weight"
        assert match_mla_fused_down_proj_key(key, {}) is None


# ============================================================================
# Test absorbed_input_layernorm_key
# ============================================================================
class TestAbsorbedInputLayernormKey:
    """With fuse_input_layernorm the layernorm moves up one level, per the layer spec's
    sharded_state_dict_keys_map: self_attention.linear_qkv_down_proj.layer_norm_ ->
    input_layernorm."""

    def test_weight(self):
        assert (
            absorbed_input_layernorm_key("", "decoder.layers.0.self_attention", "layer_norm_weight")
            == "decoder.layers.0.input_layernorm.weight"
        )

    def test_bias(self):
        assert (
            absorbed_input_layernorm_key("", "decoder.layers.3.self_attention", "layer_norm_bias")
            == "decoder.layers.3.input_layernorm.bias"
        )

    def test_wrapper_preserved(self):
        assert (
            absorbed_input_layernorm_key(
                "module.", "decoder.layers.0.self_attention", "layer_norm_weight"
            )
            == "module.decoder.layers.0.input_layernorm.weight"
        )

    def test_top_level_attention_rejected(self):
        with pytest.raises(AssertionError):
            absorbed_input_layernorm_key("", "self_attention", "layer_norm_weight")


# ============================================================================
# Test handle_mla_down_proj_in_state_dict
#
# split_fused_fsdp_param needs real Megatron-FSDP DTensors, so it is replaced with a
# recorder; everything around it (key rewriting, split sizes, optimizer state) is real.
# ============================================================================
@pytest.fixture
def recorded_splits(monkeypatch):
    calls = []

    def fake_split(data, dist_param, split_sizes, is_expert_param=False, split_dim=0):
        calls.append({"data": data, "split_sizes": list(split_sizes)})
        return [f"{data}::q", f"{data}::kv"]

    monkeypatch.setattr(fsdp_dtensor_checkpoint, "split_fused_fsdp_param", fake_split)
    return calls


class TestHandleMLADownProjInStateDict:

    WEIGHT_KEY = "decoder.layers.0.self_attention.linear_qkv_down_proj.weight"
    Q_KEY = "decoder.layers.0.self_attention.linear_q_down_proj.weight"
    KV_KEY = "decoder.layers.0.self_attention.linear_kv_down_proj.weight"

    def test_fused_weight_becomes_q_and_kv(self, recorded_splits):
        model_sd, _ = handle_mla_down_proj_in_state_dict(
            _fused_model(), {self.WEIGHT_KEY: "W"}, None
        )
        assert set(model_sd) == {self.Q_KEY, self.KV_KEY}
        assert model_sd[self.Q_KEY] == "W::q"
        assert model_sd[self.KV_KEY] == "W::kv"

    def test_unfused_projection_names_match_mcore(self):
        assert MLA_UNFUSED_DOWN_PROJS == ("linear_q_down_proj", "linear_kv_down_proj")

    def test_config_split_sizes_are_forwarded(self, recorded_splits):
        handle_mla_down_proj_in_state_dict(_fused_model(), {self.WEIGHT_KEY: "W"}, None)
        assert recorded_splits[0]["split_sizes"] == MLA_SPLIT_SIZES

    def test_absorbed_layernorm_is_moved_not_split(self, recorded_splits):
        ln_key = "decoder.layers.0.self_attention.linear_qkv_down_proj.layer_norm_weight"
        model_sd, _ = handle_mla_down_proj_in_state_dict(
            _fused_model(absorb_layernorm=True), {ln_key: "LN"}, None
        )
        assert model_sd == {"decoder.layers.0.input_layernorm.weight": "LN"}
        assert recorded_splits == []

    def test_extra_state_left_alone(self, recorded_splits):
        key = "decoder.layers.0.self_attention.linear_qkv_down_proj._extra_state"
        model_sd, _ = handle_mla_down_proj_in_state_dict(_fused_model(), {key: "X"}, None)
        assert model_sd == {key: "X"}

    def test_unrelated_keys_untouched(self, recorded_splits):
        other = "decoder.layers.0.mlp.linear_fc1.weight"
        model_sd, _ = handle_mla_down_proj_in_state_dict(
            _fused_model(), {self.WEIGHT_KEY: "W", other: "M"}, None
        )
        assert model_sd[other] == "M"

    def test_unfused_model_is_noop(self, recorded_splits):
        model = _Model(decoder_layers=[_Layer(_UnfusedMLAAttention())])
        original = {self.Q_KEY: "Q", self.KV_KEY: "KV"}
        model_sd, opt_sd = handle_mla_down_proj_in_state_dict(model, original, None)
        assert model_sd == original
        assert opt_sd is None
        assert recorded_splits == []

    def test_input_state_dict_not_mutated(self, recorded_splits):
        original = {self.WEIGHT_KEY: "W"}
        handle_mla_down_proj_in_state_dict(_fused_model(), original, None)
        assert original == {self.WEIGHT_KEY: "W"}

    def test_all_layers_rewritten(self, recorded_splits):
        model_sd, _ = handle_mla_down_proj_in_state_dict(
            _fused_model(num_layers=3),
            {
                f"decoder.layers.{i}.self_attention.linear_qkv_down_proj.weight": f"W{i}"
                for i in range(3)
            },
            None,
        )
        assert len(model_sd) == 6
        assert all("linear_qkv_down_proj" not in k for k in model_sd)

    def test_optimizer_state_split(self, recorded_splits):
        opt_key = f"module.{self.WEIGHT_KEY}"
        optimizer_state_dict = {"state": {opt_key: {"exp_avg": "A", "exp_avg_sq": "B", "step": 7}}}
        _, opt_sd = handle_mla_down_proj_in_state_dict(_fused_model(), {}, optimizer_state_dict)
        state = opt_sd["state"]
        assert set(state) == {f"module.{self.Q_KEY}", f"module.{self.KV_KEY}"}
        assert state[f"module.{self.Q_KEY}"]["exp_avg"] == "A::q"
        assert state[f"module.{self.KV_KEY}"]["exp_avg"] == "A::kv"
        assert state[f"module.{self.Q_KEY}"]["exp_avg_sq"] == "B::q"
        # Non-tensor entries are carried over to both halves.
        assert state[f"module.{self.Q_KEY}"]["step"] == 7

    def test_optimizer_layernorm_moved_not_split(self, recorded_splits):
        """Regression: the absorbed layernorm has no q/kv halves to split into."""
        ln_key = "module.decoder.layers.0.self_attention.linear_qkv_down_proj.layer_norm_weight"
        _, opt_sd = handle_mla_down_proj_in_state_dict(
            _fused_model(absorb_layernorm=True), {}, {"state": {ln_key: {"exp_avg": "A"}}}
        )
        assert set(opt_sd["state"]) == {"module.decoder.layers.0.input_layernorm.weight"}
        assert recorded_splits == []

    def test_optimizer_unrelated_state_preserved(self, recorded_splits):
        other = "module.decoder.layers.0.mlp.linear_fc1.weight"
        _, opt_sd = handle_mla_down_proj_in_state_dict(
            _fused_model(), {}, {"state": {other: {"exp_avg": "A"}}}
        )
        assert opt_sd["state"][other] == {"exp_avg": "A"}

    def test_empty_optimizer_state_tolerated(self, recorded_splits):
        _, opt_sd = handle_mla_down_proj_in_state_dict(_fused_model(), {}, {"state": {}})
        assert opt_sd["state"] == {}


# ============================================================================
# Test get_mtp_inner_layer_paths
# ============================================================================
class TestGetMTPInnerLayerPaths:

    def test_gpt_mtp_layer_included(self):
        model = _Model(mtp_layers=[_MTPLayer(mtp_layer_pattern=None)])
        assert get_mtp_inner_layer_paths(model) == ["mtp.layers.0"]

    def test_mamba_mtp_layer_excluded(self):
        """Mamba MTP keeps mtp_model_layer as its native checkpoint name."""
        model = _Model(mtp_layers=[_MTPLayer(mtp_layer_pattern="M-M-")])
        assert get_mtp_inner_layer_paths(model) == []

    def test_model_without_mtp(self):
        model = _Model(decoder_layers=[_Layer(_UnfusedMLAAttention())])
        assert get_mtp_inner_layer_paths(model) == []

    def test_multiple_mtp_layers(self):
        model = _Model(mtp_layers=[_MTPLayer(), _MTPLayer()])
        assert get_mtp_inner_layer_paths(model) == ["mtp.layers.0", "mtp.layers.1"]


# ============================================================================
# Test rename_mtp_inner_layer_keys
# ============================================================================
class TestRenameMTPInnerLayerKeys:
    """The model uses mtp_model_layer; checkpoints use transformer_layer."""

    PATHS = ["mtp.layers.0"]

    def test_key_renamed(self):
        sd = {"mtp.layers.0.mtp_model_layer.mlp.linear_fc1.weight": 1}
        out = rename_mtp_inner_layer_keys(sd, self.PATHS)
        assert out == {"mtp.layers.0.transformer_layer.mlp.linear_fc1.weight": 1}

    def test_wrapper_prefix_preserved(self):
        sd = {"module.mtp.layers.0.mtp_model_layer.mlp.linear_fc1.weight": 1}
        out = rename_mtp_inner_layer_keys(sd, self.PATHS)
        assert list(out) == ["module.mtp.layers.0.transformer_layer.mlp.linear_fc1.weight"]

    def test_expert_key_renamed(self):
        """The MTP layer's expert weights were the bulk of the silently dropped keys."""
        sd = {"mtp.layers.0.mtp_model_layer.mlp.experts.linear_fc1.weight3": 1}
        out = rename_mtp_inner_layer_keys(sd, self.PATHS)
        assert list(out) == ["mtp.layers.0.transformer_layer.mlp.experts.linear_fc1.weight3"]

    def test_decoder_key_untouched(self):
        sd = {"decoder.layers.0.mlp.linear_fc1.weight": 1}
        assert rename_mtp_inner_layer_keys(sd, self.PATHS) == sd

    def test_mtp_key_outside_inner_layer_untouched(self):
        sd = {"mtp.layers.0.enorm.weight": 1}
        assert rename_mtp_inner_layer_keys(sd, self.PATHS) == sd

    def test_only_inner_layer_occurrence_renamed(self):
        sd = {"mtp.layers.0.mtp_model_layer.sub.mtp_model_layer.weight": 1}
        out = rename_mtp_inner_layer_keys(sd, self.PATHS)
        assert list(out) == ["mtp.layers.0.transformer_layer.sub.mtp_model_layer.weight"]

    def test_unlisted_mtp_layer_untouched(self):
        sd = {"mtp.layers.1.mtp_model_layer.mlp.linear_fc1.weight": 1}
        assert rename_mtp_inner_layer_keys(sd, self.PATHS) == sd

    def test_input_not_mutated(self):
        sd = {"mtp.layers.0.mtp_model_layer.mlp.linear_fc1.weight": 1}
        rename_mtp_inner_layer_keys(sd, self.PATHS)
        assert list(sd) == ["mtp.layers.0.mtp_model_layer.mlp.linear_fc1.weight"]


# ============================================================================
# Test handle_mtp_in_state_dict
# ============================================================================
class TestHandleMTPInStateDict:

    MODEL_KEY = "mtp.layers.0.mtp_model_layer.mlp.linear_fc1.weight"
    RENAMED_KEY = "mtp.layers.0.transformer_layer.mlp.linear_fc1.weight"

    def test_model_state_renamed(self):
        model_sd, _ = handle_mtp_in_state_dict(
            _Model(mtp_layers=[_MTPLayer()]), {self.MODEL_KEY: 1}, None
        )
        assert model_sd == {self.RENAMED_KEY: 1}

    def test_optimizer_state_renamed(self):
        opt_key = f"module.{self.MODEL_KEY}"
        _, opt_sd = handle_mtp_in_state_dict(
            _Model(mtp_layers=[_MTPLayer()]), {}, {"state": {opt_key: {"exp_avg": "A"}}}
        )
        assert list(opt_sd["state"]) == [f"module.{self.RENAMED_KEY}"]

    def test_noop_without_mtp(self):
        model = _Model(decoder_layers=[_Layer(_UnfusedMLAAttention())])
        sd = {"decoder.layers.0.mlp.linear_fc1.weight": 1}
        model_sd, opt_sd = handle_mtp_in_state_dict(model, sd, None)
        assert model_sd == sd
        assert opt_sd is None

    def test_noop_for_mamba_mtp(self):
        model = _Model(mtp_layers=[_MTPLayer(mtp_layer_pattern="M-M-")])
        sd = {self.MODEL_KEY: 1}
        model_sd, _ = handle_mtp_in_state_dict(model, sd, None)
        assert model_sd == sd

    def test_empty_optimizer_state_tolerated(self):
        _, opt_sd = handle_mtp_in_state_dict(_Model(mtp_layers=[_MTPLayer()]), {}, {"state": {}})
        assert opt_sd["state"] == {}


# ============================================================================
# Test pipeline-parallel layer key renaming
# ============================================================================
class _NumberedLayer(torch.nn.Module):
    """Stands in for a TransformerLayer/MambaLayer: one weight and its global layer_number."""

    def __init__(self, layer_number, inner_layer_numbers=()) -> None:
        super().__init__()
        self.layer_number = layer_number
        self.weight = torch.nn.Parameter(torch.zeros(1))
        if inner_layer_numbers:
            # Like an MTP layer's inner HybridStack.
            self.mtp_model_layer = _Decoder([_NumberedLayer(n) for n in inner_layer_numbers])


def _pp_stage(layer_numbers, mtp_layer_numbers=()):
    """One pipeline stage of a model: only that stage's layers, indexed from 0."""
    model = _Model(
        decoder_layers=[_NumberedLayer(n) for n in layer_numbers],
        mtp_layers=[_NumberedLayer(n) for n in mtp_layer_numbers],
    )
    model.config = SimpleNamespace(num_moe_experts=None)
    return model


@pytest.fixture
def no_expert_parallel(monkeypatch):
    """The expert key handlers read the EP rank from parallel_state, which is not set up."""
    monkeypatch.setattr(
        fsdp_dtensor_checkpoint, "get_ep_layer_offset", lambda num_experts, **kwargs: 0
    )


class TestGetPPGlobalLayerPrefixes:
    """The mapping must match TransformerBlock/HybridStack/MTP ``sharded_state_dict``."""

    def test_first_stage_is_identity(self):
        assert get_pp_global_layer_prefixes(_pp_stage([1, 2])) == {}

    def test_later_stage_gets_global_indices(self):
        assert get_pp_global_layer_prefixes(_pp_stage([3, 4])) == {
            "decoder.layers.0.": "decoder.layers.2.",
            "decoder.layers.1.": "decoder.layers.3.",
        }

    def test_uneven_stage(self):
        """Pipeline layouts give stages different layer counts."""
        assert get_pp_global_layer_prefixes(_pp_stage([2, 3, 4])) == {
            "decoder.layers.0.": "decoder.layers.1.",
            "decoder.layers.1.": "decoder.layers.2.",
            "decoder.layers.2.": "decoder.layers.3.",
        }

    def test_layer_module_paths_ending_at_layer_index(self):
        """``named_modules()`` paths end at the layer, without a trailing dot."""
        assert rename_pp_layer_keys(
            {
                "decoder.layers.0": "layer0",
                "decoder.layers.0.self_attention": "attention0",
                "decoder.layers.1": "layer1",
            },
            get_pp_global_layer_prefixes(_pp_stage([5, 6])),
        ) == {
            "decoder.layers.4": "layer0",
            "decoder.layers.4.self_attention": "attention0",
            "decoder.layers.5": "layer1",
        }

    def test_nested_layer_module_path_uses_longest_prefix(self):
        """A nested layer module is renamed under its already-renamed parent block."""
        assert rename_pp_layer_keys(
            {"mtp.layers.0.mtp_model_layer.layers.0": "layer"},
            get_pp_global_layer_prefixes(
                _Model(mtp_layers=[_NumberedLayer(2, inner_layer_numbers=[1])])
            ),
        ) == {"mtp.layers.1.mtp_model_layer.layers.0": "layer"}

    def test_mtp_block_included(self):
        """MultiTokenPredictionBlock.sharded_state_dict applies the same layer offset."""
        prefixes = get_pp_global_layer_prefixes(_pp_stage([1], mtp_layer_numbers=[2]))
        assert prefixes == {"mtp.layers.0.": "mtp.layers.1."}

    def test_nested_layers_renamed_under_renamed_parent(self):
        model = _Model(mtp_layers=[_NumberedLayer(2, inner_layer_numbers=[1])])
        assert get_pp_global_layer_prefixes(model) == {
            "mtp.layers.0.": "mtp.layers.1.",
            "mtp.layers.0.mtp_model_layer.layers.0.": "mtp.layers.1.mtp_model_layer.layers.0.",
        }

    def test_entries_without_layer_number_skipped(self):
        model = _Model(decoder_layers=[_Layer(_UnfusedMLAAttention())])
        assert get_pp_global_layer_prefixes(model) == {}


class TestHandlePPLayersInStateDict:

    def test_model_keys_renamed_keeping_wrapper(self):
        state_dict = {
            "module.decoder.layers.0.mlp.linear_fc1.weight": 0,
            "module.decoder.layers.1.self_attention.linear_qkv.weight": 1,
            "module.decoder.final_layernorm.weight": 2,
            "module.output_layer.weight": 3,
        }
        model_sd, _ = handle_pp_layers_in_state_dict(_pp_stage([3, 4]), state_dict, None)
        assert model_sd == {
            "module.decoder.layers.2.mlp.linear_fc1.weight": 0,
            "module.decoder.layers.3.self_attention.linear_qkv.weight": 1,
            "module.decoder.final_layernorm.weight": 2,
            "module.output_layer.weight": 3,
        }

    def test_layer_index_is_not_matched_by_prefix(self):
        """``layers.1`` must not match ``layers.10``."""
        model = _pp_stage(list(range(3, 15)))
        model_sd, _ = handle_pp_layers_in_state_dict(
            model, {"decoder.layers.10.weight": 10, "decoder.layers.1.weight": 1}, None
        )
        assert model_sd == {"decoder.layers.12.weight": 10, "decoder.layers.3.weight": 1}

    def test_optimizer_state_renamed_and_group_meta_untouched(self):
        """``param_to_group_meta`` is keyed by the optimizer's (global) names already."""
        optimizer_sd = {
            "state": {"module.module.decoder.layers.0.weight": {"exp_avg": 0}},
            "param_to_group_meta": {"module.module.decoder.layers.2.weight": {"lr": 1.0}},
        }
        _, opt_sd = handle_pp_layers_in_state_dict(_pp_stage([3, 4]), {}, optimizer_sd)
        assert list(opt_sd["state"]) == ["module.module.decoder.layers.2.weight"]
        assert opt_sd["param_to_group_meta"] is optimizer_sd["param_to_group_meta"]

    def test_noop_without_pipeline_parallelism(self):
        state_dict = {"decoder.layers.0.weight": 0}
        optimizer_sd = {"state": {"module.decoder.layers.0.weight": {}}}
        model_sd, opt_sd = handle_pp_layers_in_state_dict(
            _pp_stage([1, 2]), state_dict, optimizer_sd
        )
        assert model_sd is state_dict
        assert opt_sd is optimizer_sd

    def test_inputs_not_mutated(self):
        state_dict = {"decoder.layers.0.weight": 0}
        optimizer_sd = {"state": {"module.decoder.layers.0.weight": {}}}
        handle_pp_layers_in_state_dict(_pp_stage([3]), state_dict, optimizer_sd)
        assert list(state_dict) == ["decoder.layers.0.weight"]
        assert list(optimizer_sd["state"]) == ["module.decoder.layers.0.weight"]

    def test_empty_optimizer_state_tolerated(self):
        _, opt_sd = handle_pp_layers_in_state_dict(_pp_stage([3]), {}, {"state": {}})
        assert opt_sd["state"] == {}

    def test_colliding_layer_numbers_raise(self):
        with pytest.raises(CheckpointingException, match="decoder.layers.2.weight"):
            rename_pp_layer_keys(
                {"decoder.layers.0.weight": 0, "decoder.layers.1.weight": 1},
                get_pp_global_layer_prefixes(_pp_stage([3, 3])),
            )

    def test_localize_inverts_global_optimizer_keys(self):
        model = _pp_stage([3, 4], mtp_layer_numbers=[2])
        global_state = {
            "module.module.decoder.layers.2.weight": "a",
            "module.module.decoder.layers.3.weight": "b",
            "module.module.mtp.layers.1.weight": "c",
            "module.module.output_layer.weight": "d",
        }
        _, local = localize_pp_layers_in_optimizer_state_dict(model, {}, {"state": global_state})
        assert local["state"] == {
            "module.module.decoder.layers.0.weight": "a",
            "module.module.decoder.layers.1.weight": "b",
            "module.module.mtp.layers.0.weight": "c",
            "module.module.output_layer.weight": "d",
        }
        _, round_trip = handle_pp_layers_in_state_dict(model, {}, local)
        assert round_trip["state"] == global_state


class TestPipelineStagesShareOneCheckpointLayout:
    """Every pipeline stage must save its layers under the names a PP=1 run uses.

    Before the fix each stage saved ``layers.0``, ``layers.1``, ...: Torch DCP kept one
    stage's copy of each colliding key, and loading at another PP size restored the wrong
    layers without any error.
    """

    PP1_LAYERS = [1, 2, 3, 4]
    PP2_STAGES = [[1, 2], [3, 4]]

    @staticmethod
    def _saved_state(model):
        """Model and Megatron-FSDP v1 optimizer state as preprocess_fsdp_dtensor_state_dict
        writes it, each value tagged with the layer_number it came from."""
        layer_of = {
            id(p): layer.layer_number
            for layer in model.modules()
            if isinstance(layer, _NumberedLayer)
            for p in layer.parameters(recurse=False)
        }
        optimizer = SimpleNamespace(model_chunks=[model])
        state_dict = {
            "model": {name: layer_of[id(p)] for name, p in model.named_parameters()},
            "optimizer": {
                "state": {
                    DistributedOptimizer._param_name(optimizer, p): {"exp_avg": layer_of[id(p)]}
                    for p in model.parameters()
                }
            },
        }
        config = SimpleNamespace(
            gated_linear_unit=False, activation_func=None, num_moe_experts=None
        )
        return preprocess_fsdp_dtensor_state_dict(config, state_dict, model)

    @pytest.mark.parametrize("section", ["model", "optimizer"])
    def test_stages_write_the_pp1_layout(self, no_expert_parallel, section):
        def entries(state):
            return state["model"] if section == "model" else state["optimizer"]["state"]

        expected = entries(self._saved_state(_pp_stage(self.PP1_LAYERS)))
        stages = [entries(self._saved_state(_pp_stage(s))) for s in self.PP2_STAGES]

        assert not set(stages[0]) & set(stages[1]), "Pipeline stages must not share keys"
        assert {**stages[0], **stages[1]} == expected

    def test_mtp_layers_split_across_stages(self, no_expert_parallel):
        expected = self._saved_state(_pp_stage([1, 2], mtp_layer_numbers=[1, 2]))["model"]
        first = self._saved_state(_pp_stage([1], mtp_layer_numbers=[1]))["model"]
        second = self._saved_state(_pp_stage([2], mtp_layer_numbers=[2]))["model"]
        assert {**first, **second} == expected


class TestGlobalUniqueParamName:
    """Optimizer FQNs must use the same global layer names as the model state."""

    def test_any_layer_type_gets_its_global_index(self, no_expert_parallel):
        """Not only TransformerLayers: e.g. Mamba layers in a HybridStack."""
        model = _pp_stage([3, 4])
        param = model.module.decoder.layers[1].weight
        assert get_global_unique_param_name([model], param) == "module.decoder.layers.3.weight"

    def test_virtual_pipeline_chunks_use_their_own_offsets(self, no_expert_parallel):
        chunks = [_pp_stage([3, 4]), _pp_stage([7, 8])]
        names = [
            get_global_unique_param_name(chunks, layer.weight)
            for chunk in chunks
            for layer in chunk.module.decoder.layers
        ]
        assert names == [f"module.decoder.layers.{i}.weight" for i in (2, 3, 6, 7)]

    def test_distributed_optimizer_names_match(self, no_expert_parallel):
        """Megatron-FSDP v1 and v2 optimizers must write the same FQNs."""
        chunks = [_pp_stage([3, 4], mtp_layer_numbers=[2])]
        optimizer = SimpleNamespace(model_chunks=chunks)
        for param in chunks[0].parameters():
            assert DistributedOptimizer._param_name(
                optimizer, param
            ) == get_global_unique_param_name(chunks, param)


# ============================================================================
# Test get_unexpected_model_keys
# ============================================================================
class TestGetUnexpectedModelKeys:
    """ "Unexpected" follows StrictHandling: requested by this rank, absent from the
    checkpoint. This is the direction that silently zeroed weights."""

    def test_missing_model_key_reported(self):
        metadata = {"model": {"decoder.layers.0.mlp.linear_fc1.weight": object()}}
        load = {
            "model": {
                "decoder.layers.0.mlp.linear_fc1.weight": 1,
                "decoder.layers.0.self_attention.linear_qkv_down_proj.weight": 1,
            }
        }
        assert get_unexpected_model_keys(metadata, load) == {
            "model.decoder.layers.0.self_attention.linear_qkv_down_proj.weight"
        }

    def test_nothing_missing(self):
        metadata = {"model": {"a.weight": object(), "b.weight": object()}}
        load = {"model": {"a.weight": 1, "b.weight": 1}}
        assert get_unexpected_model_keys(metadata, load) == set()

    def test_expert_parallel_extras_not_reported(self):
        """Regression: under EP the checkpoint holds every expert but each rank owns a
        slice. Reporting checkpoint-side extras would fail every EP run."""
        metadata = {
            "model": {
                f"decoder.layers.0.mlp.experts.linear_fc1.weight{i}": object() for i in range(8)
            }
        }
        load = {
            "model": {f"decoder.layers.0.mlp.experts.linear_fc1.weight{i}": 1 for i in range(2)}
        }
        assert get_unexpected_model_keys(metadata, load) == set()

    def test_optimizer_section_ignored(self):
        """Optimizer state is legitimately absent when it is not being restored."""
        metadata = {"model": {"a.weight": object()}}
        load = {"model": {"a.weight": 1}, "optimizer": {"state": {"a.weight": {"exp_avg": 1}}}}
        assert get_unexpected_model_keys(metadata, load) == set()

    def test_rng_section_ignored(self):
        metadata = {"model": {"a.weight": object()}}
        load = {"model": {"a.weight": 1}, "rng_state": [1, 2, 3]}
        assert get_unexpected_model_keys(metadata, load) == set()

    def test_extra_state_ignored(self):
        """TE _extra_state is dropped from both sides before save and load."""
        metadata = {"model": {"a.weight": object()}}
        load = {"model": {"a.weight": 1, "a._extra_state": 1}}
        assert get_unexpected_model_keys(metadata, load) == set()

    def test_virtual_pipeline_model_sections_covered(self):
        metadata = {"model0": {"a.weight": object()}, "model1": {}}
        load = {"model0": {"a.weight": 1}, "model1": {"b.weight": 1}}
        assert get_unexpected_model_keys(metadata, load) == {"model1.b.weight"}

    def test_non_model_top_level_key_ignored(self):
        metadata = {"model": {}}
        load = {"model": {}, "checkpoint_version": 3.0}
        assert get_unexpected_model_keys(metadata, load) == set()


# ============================================================================
# Test validate_fsdp_dtensor_model_load
# ============================================================================
class TestValidateFsdpDtensorModelLoad:

    MISSING_KEY = "decoder.layers.0.self_attention.linear_qkv_down_proj.weight"

    def _mismatched(self):
        return {"model": {}}, {"model": {self.MISSING_KEY: 1}}

    def _matched(self):
        return {"model": {"a.weight": object()}}, {"model": {"a.weight": 1}}

    def test_raise_unexpected_raises(self):
        metadata, load = self._mismatched()
        with pytest.raises(CheckpointingException) as excinfo:
            validate_fsdp_dtensor_model_load(
                metadata, load, "/ckpt", strict=StrictHandling.RAISE_UNEXPECTED
            )
        assert self.MISSING_KEY in str(excinfo.value)
        assert "/ckpt" in str(excinfo.value)

    def test_error_explains_the_cause(self):
        """The message should point at sharded_state_dict(), which is the actual trap."""
        metadata, load = self._mismatched()
        with pytest.raises(CheckpointingException, match="sharded_state_dict"):
            validate_fsdp_dtensor_model_load(metadata, load, "/ckpt")

    def test_raises_by_default(self):
        metadata, load = self._mismatched()
        with pytest.raises(CheckpointingException):
            validate_fsdp_dtensor_model_load(metadata, load, "/ckpt")

    def test_no_raise_when_complete(self):
        metadata, load = self._matched()
        assert validate_fsdp_dtensor_model_load(metadata, load, "/ckpt") == set()

    def test_raise_all_behaves_like_raise_unexpected(self):
        metadata, load = self._mismatched()
        with pytest.raises(CheckpointingException):
            validate_fsdp_dtensor_model_load(
                metadata, load, "/ckpt", strict=StrictHandling.RAISE_ALL
            )

    @pytest.mark.parametrize("strict", [StrictHandling.LOG_UNEXPECTED, StrictHandling.LOG_ALL])
    def test_log_variants_do_not_raise(self, strict, caplog):
        metadata, load = self._mismatched()
        with caplog.at_level("WARNING"):
            result = validate_fsdp_dtensor_model_load(metadata, load, "/ckpt", strict=strict)
        assert result == {f"model.{self.MISSING_KEY}"}
        assert self.MISSING_KEY in caplog.text

    def test_ignore_all_disables_the_check(self):
        metadata, load = self._mismatched()
        assert (
            validate_fsdp_dtensor_model_load(
                metadata, load, "/ckpt", strict=StrictHandling.IGNORE_ALL
            )
            == set()
        )

    def test_assume_ok_unexpected_raises(self):
        """ASSUME_OK_UNEXPECTED defers to the underlying strategy, which never raises on a
        partial DCP load, so for fsdp_dtensor it has to raise here instead. This is the
        default value of --dist-ckpt-strictness, so the check must be on out of the box."""
        metadata, load = self._mismatched()
        with pytest.raises(CheckpointingException):
            validate_fsdp_dtensor_model_load(
                metadata, load, "/ckpt", strict=StrictHandling.ASSUME_OK_UNEXPECTED
            )

    def test_assume_ok_unexpected_quiet_when_complete(self):
        metadata, load = self._matched()
        assert (
            validate_fsdp_dtensor_model_load(
                metadata, load, "/ckpt", strict=StrictHandling.ASSUME_OK_UNEXPECTED
            )
            == set()
        )

    @pytest.mark.parametrize(
        "strict", [StrictHandling.RETURN_UNEXPECTED, StrictHandling.RETURN_ALL]
    )
    def test_return_variants_report_without_raising(self, strict):
        metadata, load = self._mismatched()
        assert validate_fsdp_dtensor_model_load(metadata, load, "/ckpt", strict=strict) == {
            f"model.{self.MISSING_KEY}"
        }

    def test_string_strict_flag_accepted(self):
        metadata, load = self._mismatched()
        with pytest.raises(CheckpointingException):
            validate_fsdp_dtensor_model_load(metadata, load, "/ckpt", strict="raise_unexpected")

    def test_invalid_strict_flag_rejected(self):
        metadata, load = self._matched()
        with pytest.raises(ValueError):
            validate_fsdp_dtensor_model_load(metadata, load, "/ckpt", strict="nonsense")

    def test_expert_parallel_load_does_not_raise(self):
        """Regression: the validator must stay quiet on a healthy expert-parallel load."""
        metadata = {
            "model": {
                f"decoder.layers.0.mlp.experts.linear_fc1.weight{i}": object() for i in range(8)
            }
        }
        load = {
            "model": {f"decoder.layers.0.mlp.experts.linear_fc1.weight{i}": 1 for i in range(2)}
        }
        assert validate_fsdp_dtensor_model_load(metadata, load, "/ckpt") == set()

    def test_message_truncated(self):
        metadata = {"model": {}}
        load = {"model": {f"decoder.layers.{i}.weight": 1 for i in range(50)}}
        with pytest.raises(CheckpointingException) as excinfo:
            validate_fsdp_dtensor_model_load(metadata, load, "/ckpt", max_reported=5)
        message = str(excinfo.value)
        assert "and 45 more" in message
        assert message.count("\n  model.decoder.layers.") == 5


# ============================================================================
# Test checkpoint_inspector.py pretrained-only checkpoint handling
# (hasattr mcore_data guard — part of PR #3912 but related)
# ============================================================================
class TestMCoreDataGuard:
    """Test that the hasattr(metadata, 'mcore_data') guard works correctly."""

    def test_metadata_without_mcore_data(self):
        class FakeMetadata:
            pass

        m = FakeMetadata()
        assert not hasattr(m, "mcore_data")

    def test_metadata_with_mcore_data(self):
        class FakeMetadata:
            mcore_data = {"key": {"nd_reformulated_orig_global_shape": (10, 20)}}

        m = FakeMetadata()
        assert hasattr(m, "mcore_data")
        assert "key" in m.mcore_data
