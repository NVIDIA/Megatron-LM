# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/cce825743d2c6f0ae46ea9cf3dce1811d90e4d6d/tests/unit_tests/models/ernie/test_ernie55_model_config.py
# Source license: Apache-2.0.
# Adapted from https://github.com/jingqiny-99/Megatron-Bridge/blob/80890a212a6e7ed76d42721323967a1c22e3cfcd/tests/unit_tests/models/ernie/test_ernie55_model_config.py
# Source license: Apache-2.0.

"""CPU tests of :class:`Ernie55ModelConfig` and the ERNIE 5.5 hybrid layout helpers."""

import pytest
import torch

from megatron.bridge.models.ernie.ernie55_bridge import Ernie55Bridge
from megatron.bridge.models.ernie.ernie55_config import (
    Ernie55ModelConfig,
    ernie55_csa_compress_ratios,
    ernie55_hybrid_layer_pattern,
    ernie55_pipeline_layer_pattern,
    parse_ernie55_hybrid_pattern,
)
from megatron.bridge.models.ernie.modeling_ernie55 import (
    context_parallel,
    mtp_loss,
    validate_ernie55_hca_config,
)
from megatron.core.transformer.experimental_attention_variant import (
    deepseek_v4_hybrid_attention as dsv4,
)
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.bridge.ernie.ernie55_hf_configs import PROXY_CONFIG, PROXY_PATTERN
from tests.unit_tests.bridge.ernie.test_ernie55_bridge_config import _hf
from tests.unit_tests.bridge.ernie.test_ernie55_mhc_mtp import needs_hook

pytestmark = pytest.mark.unit

# Megatron-Core's opt-in zigzag partition of the DSv4 hybrid (H) layers.
_HAS_H_ZIGZAG = hasattr(TransformerConfig, "dsv4_cp_zigzag")


def _config(**overrides) -> Ernie55ModelConfig:
    """The proxy's model config with the PyTorch DSA fallback (``dsa_kernel_backend="none"``).

    The fused cuDNN backend needs a GPU to finalize.
    """
    bridge = Ernie55Bridge()
    config = bridge.hf_config_to_model_config(_hf(PROXY_CONFIG))
    config.dsa_kernel_backend = "none"
    for name, value in overrides.items():
        setattr(config, name, value)
    return config


class TestLayoutHelpers:
    def test_pattern_from_compress_ratios(self):
        assert (
            ernie55_hybrid_layer_pattern(
                [128, -2, 128, -2, -2],
                num_hidden_layers=4,
                first_k_dense_replace=1,
                num_mtp_layers=1,
            )
            == PROXY_PATTERN
        )
        assert (
            ernie55_hybrid_layer_pattern(
                [-2, 128, -2, -2], num_hidden_layers=2, first_k_dense_replace=0, num_mtp_layers=2
            )
            == "DEHE/DE/DE"
        )
        # Dense MTP depth when first_k_dense_replace covers it.
        assert ernie55_hybrid_layer_pattern(
            [-2, -2], num_hidden_layers=1, first_k_dense_replace=2, num_mtp_layers=1
        ) == ("D-/D-")

    def test_csa_compress_ratios(self):
        assert ernie55_csa_compress_ratios(PROXY_PATTERN) == [128, 0, 0, 0, 128, 0, 0, 0, 0, 0]
        assert ernie55_csa_compress_ratios("H-DE|HEDE/DE/DE") == [
            128,
            0,
            0,
            0,
            128,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ]
        assert ernie55_csa_compress_ratios("DE/HE") == [0, 0, 128, 0]

    def test_parse(self):
        layout = parse_ernie55_hybrid_pattern("H-DE|HEDE/DE")
        assert layout.layers == (("H", "-"), ("D", "E"), ("H", "E"), ("D", "E"))
        assert layout.mtp_layers == (("D", "E"),)
        assert layout.mtp_depths == 1
        assert layout.stage_boundaries == (2,)
        assert layout.num_hybrid_layers == 8

    @pytest.mark.parametrize(
        "pattern, message",
        [
            ("H-D", "splits an ERNIE layer"),
            ("C-DE", "layer 0"),
            ("HDDE", "layer 0"),
            ("H-D|E", "splits an ERNIE layer"),
            ("H-DE/D", "MTP pattern 'D' must pair"),
            ("/DE", "no decoder layer"),
        ],
    )
    def test_parse_rejects(self, pattern, message):
        with pytest.raises(ValueError, match=message):
            parse_ernie55_hybrid_pattern(pattern)

    def test_pipeline_split(self):
        assert ernie55_pipeline_layer_pattern(PROXY_PATTERN, 1) == PROXY_PATTERN
        assert ernie55_pipeline_layer_pattern(PROXY_PATTERN, 2) == "H-DE|HEDE/DE"
        assert ernie55_pipeline_layer_pattern(PROXY_PATTERN, 3) == "H-DE|HE|DE/DE"
        # Re-split a pattern saved under another pipeline size.
        assert ernie55_pipeline_layer_pattern("H-DE|HEDE/DE", 4) == "H-|DE|HE|DE/DE"
        with pytest.raises(ValueError, match="cannot fill 5"):
            ernie55_pipeline_layer_pattern(PROXY_PATTERN, 5)


@needs_hook
class TestFinalize:
    def test_proxy(self):
        config = _config()
        config.finalize()
        assert config.hybrid_layer_pattern == PROXY_PATTERN
        assert config.num_layers == 8
        assert config.mtp_num_layers == 1

    def test_csa_compress_ratios_are_derived_when_unset(self):
        config = _config(csa_compress_ratios=None)
        config.finalize()
        assert config.csa_compress_ratios == [128, 0, 0, 0, 128, 0, 0, 0, 0, 0]

    def test_stale_csa_compress_ratios_are_rejected(self):
        with pytest.raises(ValueError, match="csa_compress_ratios"):
            _config(csa_compress_ratios=[128, 0, 128, 0, 128, 0, 0, 0, 0, 0]).finalize()

    def test_mtp_depths_must_match_the_pattern(self):
        with pytest.raises(ValueError, match="MTP depths"):
            _config(mtp_num_layers=2).finalize()
        with pytest.raises(ValueError, match="MTP depths"):
            _config(hybrid_layer_pattern="H-DEHEDE").finalize()

    def test_mtp_override_pattern_is_rejected(self):
        with pytest.raises(ValueError, match="mtp_hybrid_override_pattern"):
            _config(mtp_hybrid_override_pattern="DE").finalize()

    @pytest.mark.parametrize(
        "overrides, message",
        [
            (dict(hybrid_layer_pattern="H-DCHEDE/DE"), "layer 1"),
            (dict(experimental_attention_variant="dsa"), "dsv4_hybrid"),
            (dict(position_embedding_type="rope"), "position_embedding_type"),
            (dict(share_embeddings_and_output_weights=True), "untied"),
            (dict(hybrid_layer_pattern=None), "hybrid_layer_pattern"),
        ],
    )
    def test_envelope(self, overrides, message):
        with pytest.raises(ValueError, match=message):
            _config(**overrides).finalize()

    def test_pipeline_parallel_splits_at_ernie_layers(self):
        config = _config(pipeline_model_parallel_size=2, pipeline_dtype=torch.float32)
        config.finalize()
        assert config.hybrid_layer_pattern == "H-DE|HEDE/DE"
        assert config.csa_compress_ratios == [128, 0, 0, 0, 128, 0, 0, 0, 0, 0]

    def test_explicit_pipeline_segments_are_kept(self):
        config = _config(
            hybrid_layer_pattern="H-|DEHEDE/DE",
            pipeline_model_parallel_size=2,
            pipeline_dtype=torch.float32,
        )
        config.finalize()
        assert config.hybrid_layer_pattern == "H-|DEHEDE/DE"

    def test_pipeline_parallel_exchanges_tensor_shapes(self):
        # Rows are packed THD rows of data-dependent length, so PP stages must exchange shapes before each
        # transfer; with static buffers the first micro-batch hangs in recv_forward.
        config = _config(pipeline_model_parallel_size=2, pipeline_dtype=torch.float32)
        config.finalize()
        assert config.transformer.variable_seq_lengths is True

        # The setting follows from the row format, so a preset False is overridden at PP > 1 as well.
        preset = _config(pipeline_model_parallel_size=2, pipeline_dtype=torch.float32)
        preset.transformer.variable_seq_lengths = False
        preset.finalize()
        assert preset.transformer.variable_seq_lengths is True

        single_stage = _config()
        single_stage.finalize()
        assert single_stage.transformer.variable_seq_lengths is False

    def test_pipeline_parallel_rejects_allgather_dispatcher(self):
        # Megatron-Core cannot combine the allgather dispatcher with variable sequence lengths; the ERNIE config
        # says so itself (Megatron-Core's own check would fire later with a message that names no cause).
        config = _config(pipeline_model_parallel_size=2, pipeline_dtype=torch.float32)
        config.transformer.moe_token_dispatcher_type = "allgather"
        with pytest.raises(
            ValueError, match="ERNIE 5.5 pipeline stages exchange rows .* 'allgather'"
        ):
            config.finalize()

        single_stage = _config()
        single_stage.transformer.moe_token_dispatcher_type = "allgather"
        single_stage.finalize()
        assert single_stage.transformer.variable_seq_lengths is False

    @pytest.mark.skipif(
        context_parallel.load_cp_layout_api() is None,
        reason="no CP partition converter (MCore main)",
    )
    def test_context_parallel_stack_is_contiguous(self):
        with pytest.raises(ValueError, match="contiguous"):
            _config(context_parallel_size=2, cp_partition_mode="zigzag").finalize()
        # MTP included: the per-row MTP loss normalizes each depth over the CP group.
        config = _config(
            context_parallel_size=2,
            cp_partition_mode="contiguous",
            cp_comm_type="all_gather",
            ernie_per_row_loss=True,
            calculate_per_token_loss=False,
        )
        config.finalize()
        assert config.cp_partition_mode == "contiguous"
        assert config.mtp_num_layers == 1

    @pytest.mark.skipif(
        context_parallel.load_cp_layout_api() is None,
        reason="no CP partition converter (MCore main)",
    )
    @pytest.mark.skipif(
        not _HAS_H_ZIGZAG, reason="Megatron-Core without dsv4_cp_zigzag (H-layer zigzag CP)"
    )
    def test_context_parallel_stack_is_zigzag_with_dsv4_cp_zigzag(self):
        """Megatron-Core's opt-in dsv4_cp_zigzag runs the whole stack, H layers included, in the zigzag partition."""
        per_row = dict(
            cp_comm_type="all_gather", ernie_per_row_loss=True, calculate_per_token_loss=False
        )
        config = _config(
            context_parallel_size=2,
            cp_partition_mode="zigzag",
            dsv4_cp_zigzag=True,
            thd_max_packed_sequences=2,
            **per_row,
        )
        config.finalize()
        transformer = config.transformer
        assert (
            transformer.cp_partition_mode,
            transformer.attention_cp_layout,
            transformer.linear_cp_layout,
        ) == ("zigzag", "zigzag", "zigzag")
        assert transformer.dsv4_cp_zigzag is True and config.mtp_num_layers == 1
        # Packed H attention now handles per-document halos, including a multi-document pack.
        assert transformer.thd_max_packed_sequences == 2
        # The zigzag partition needs the opt-in, and the opt-in needs the zigzag partition (Megatron-Core's check).
        with pytest.raises(ValueError, match="dsv4_cp_zigzag=True"):
            _config(context_parallel_size=2, cp_partition_mode="zigzag", **per_row).finalize()
        with pytest.raises(ValueError, match="dsv4_cp_zigzag requires cp_partition_mode"):
            _config(
                context_parallel_size=2,
                cp_partition_mode="contiguous",
                dsv4_cp_zigzag=True,
                **per_row,
            ).finalize()

    def test_zigzag_rejects_legacy_fused_compressor(self):
        """The typed model has no such option. Reject it on legacy layer configs as well."""
        from types import SimpleNamespace

        with pytest.raises(AttributeError, match="ernie_hca_fused_compressor"):
            _config(ernie_hca_fused_compressor=True)
        config = _config(
            context_parallel_size=2,
            cp_partition_mode="zigzag",
            dsv4_cp_zigzag=True,
            cp_comm_type="all_gather",
            ernie_per_row_loss=True,
            calculate_per_token_loss=False,
        )
        config.finalize()
        legacy = SimpleNamespace(**vars(config.transformer), ernie_hca_fused_compressor=True)
        with pytest.raises(ValueError, match="ernie_hca_fused_compressor is not validated"):
            validate_ernie55_hca_config(legacy)

    @pytest.mark.skipif(
        context_parallel.load_cp_layout_api() is None,
        reason="no CP partition converter (MCore main)",
    )
    @pytest.mark.skipif(
        not _HAS_H_ZIGZAG, reason="Megatron-Core without dsv4_cp_zigzag (H-layer zigzag CP)"
    )
    @pytest.mark.parametrize(
        "overrides, message",
        [
            (dict(cuda_graph_impl="transformer_engine"), "CUDA graphs"),
            (
                dict(dynamic_context_parallel=True, max_seqlen_per_dp_cp_rank=512),
                "dynamic_context_parallel",
            ),
            (dict(delay_wgrad_compute=True), "delay_wgrad_compute"),
        ],
        ids=["cuda-graphs", "dynamic-context-parallel", "delay-wgrad"],
    )
    def test_zigzag_stack_fails_closed(self, overrides, message):
        values = dict(
            context_parallel_size=2,
            cp_partition_mode="zigzag",
            dsv4_cp_zigzag=True,
            cp_comm_type="all_gather",
            ernie_per_row_loss=True,
            calculate_per_token_loss=False,
        )
        with pytest.raises(ValueError, match=message):
            _config(**values, **overrides).finalize()

    @pytest.mark.skipif(
        context_parallel.load_cp_layout_api() is None,
        reason="no CP partition converter (MCore main)",
    )
    def test_per_row_mtp_at_cp_needs_the_grouped_mtp_roll(self, monkeypatch):
        """With the CP converter but without dev's grouped MTP roll, MTP would silently be per-rank: fail instead."""
        monkeypatch.setattr(mtp_loss, "PER_ROW_MTP_LOSS_SUPPORTED", False)
        config = _config(
            context_parallel_size=2,
            cp_partition_mode="contiguous",
            cp_comm_type="all_gather",
            ernie_per_row_loss=True,
            calculate_per_token_loss=False,
        )
        with pytest.raises(RuntimeError, match="grouped MTP roll"):
            config.finalize()

    def test_context_parallelism_without_megatron_core_support_fails_loudly(self, monkeypatch):
        # Megatron-Core main has no CP partition modes; the stack must say so, not fail on a missing field.
        monkeypatch.setattr(context_parallel, "load_cp_layout_api", lambda: None)
        with pytest.raises(RuntimeError, match="Megatron-Core dev"):
            _config(
                context_parallel_size=2, ernie_per_row_loss=True, calculate_per_token_loss=False
            ).finalize()

    def test_indexer_metric_divisor_counts_ernie_layers_and_mtp_depths(self):
        assert _config().dsa_indexer_metric_num_layers() == 5
        assert (
            _config(
                hybrid_layer_pattern="H-DEHEDE/DE/DE", mtp_num_layers=2
            ).dsa_indexer_metric_num_layers()
            == 6
        )


def test_h_layers_need_the_hook(monkeypatch):
    monkeypatch.delattr(dsv4.DSv4HybridAttention, "_post_o_group_proj", raising=False)
    with pytest.raises(RuntimeError, match="_post_o_group_proj"):
        _config().finalize()


@needs_hook
def test_serialization_round_trip():
    config = _config()
    config.finalize()
    restored = Ernie55ModelConfig.from_dict(config.as_dict())
    assert isinstance(restored, Ernie55ModelConfig)
    assert restored.as_dict() == config.as_dict()
    assert restored.get_builder_cls().__name__ == "Ernie55ModelBuilder"


@needs_hook
def test_cp_key_gather_flag_reaches_the_transformer_config():
    """``model.ernie_cp_key_gather_inverse_grad`` (a flat override) lands on the transformer config and round-trips."""
    assert _config().transformer.ernie_cp_key_gather_inverse_grad is False
    config = _config(ernie_cp_key_gather_inverse_grad=True)
    config.finalize()
    assert config.transformer.ernie_cp_key_gather_inverse_grad is True
    restored = Ernie55ModelConfig.from_dict(config.as_dict())
    assert restored.transformer.ernie_cp_key_gather_inverse_grad is True
