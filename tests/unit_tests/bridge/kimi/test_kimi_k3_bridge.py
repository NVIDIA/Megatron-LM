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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/tests/unit_tests/models/kimi/test_kimi_k3_bridge.py
# Source license: Apache-2.0.

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron.bridge.conversion.model_bridge import (
    HFSourcedWeightTuple,
    HFWeightTuple,
    MegatronModelBridge,
)
from megatron.bridge.conversion.param_mapping import (
    ColumnParallelMapping,
    ReplicatedMapping,
    RowParallelMapping,
)
from megatron.bridge.hf_pretrained.causal_lm import PreTrainedCausalLM
from megatron.bridge.models.common.base import ModelConfig
from megatron.bridge.models.kimi.kimi_k3.kimi_k3_bridge import KimiK3Bridge
from megatron.bridge.models.kimi.kimi_k3.kimi_k3_config import (
    KimiK3ModelConfig,
    KimiK3TransformerConfig,
    kimi_k3_stack_spec,
)
from megatron.bridge.models.kimi.kimi_k3.modeling.pipeline import (
    pack_stage_boundary,
    unpack_stage_boundary,
)
from megatron.bridge.utils.attn_res import bank_num_rows
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.module import convert_module_to_dtype_except_fp32_marked
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer, TransformerLayerSubmodules
from tests.unit_tests.test_utilities import Utils

pytest.importorskip("fla", reason="Kimi K3 KDA layers require flash-linear-attention.")

from megatron.bridge.models.kimi.kimi_k3.modeling.layers import (  # noqa: E402
    KimiK3Attention,
    KimiK3MoELayer,
)


@pytest.fixture
def kimi_k3_text_config() -> SimpleNamespace:
    """Return the official K3 architecture truncated to four language layers."""
    return SimpleNamespace(
        attention_bias=False,
        attn_res_block_size=12,
        first_k_dense_replace=1,
        head_dim=256,
        hidden_act="situ",
        hidden_size=7168,
        initializer_range=0.006,
        intermediate_size=33792,
        kv_lora_rank=512,
        latent_moe_use_norm=True,
        linear_attn_config={
            "gate_lower_bound": -5.0,
            "head_dim": 128,
            "kda_layers": [1, 2, 3],
            "num_heads": 96,
            "short_conv_kernel_size": 4,
        },
        max_position_embeddings=1048576,
        moe_intermediate_size=3072,
        moe_layer_freq=1,
        moe_router_activation_func="sigmoid",
        num_attention_heads=96,
        num_expert_group=1,
        num_experts=896,
        num_experts_per_token=16,
        num_hidden_layers=4,
        num_key_value_heads=96,
        num_shared_experts=2,
        q_lora_rank=1536,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        rms_norm_eps=1e-5,
        routed_expert_hidden_size=3584,
        routed_scaling_factor=1.0,
        tie_word_embeddings=False,
        topk_group=1,
        torch_dtype="bfloat16",
        use_grouped_topk=True,
        v_head_dim=128,
        vocab_size=163840,
    )


@pytest.fixture
def kimi_k3_pretrained(kimi_k3_text_config: SimpleNamespace) -> Mock:
    """Return a config-only K3 wrapper."""
    pretrained = Mock(spec=PreTrainedCausalLM)
    pretrained.config = SimpleNamespace(
        architectures=["KimiK3ForConditionalGeneration"],
        model_type="kimi_k3",
        text_config=kimi_k3_text_config,
        torch_dtype="bfloat16",
    )
    return pretrained


def _assert_four_layer_proxy(config: KimiK3ModelConfig) -> None:
    """K3's heterogeneous attention and latent-MoE layout, read through either config."""
    assert config.num_layers == 8
    assert config.position_embedding_type == "none"
    assert config.hybrid_stack_spec is kimi_k3_stack_spec
    assert config.kimi_kda_layers == (1, 2, 3)
    assert config.hybrid_layer_pattern == "K-KEKE+E"
    assert config.multi_latent_attention is True
    assert config.q_lora_rank == 1536
    assert config.kv_lora_rank == 512
    assert config.num_moe_experts == 896
    assert config.moe_ffn_hidden_size == 3072
    assert config.moe_latent_size == 3584
    assert config.moe_shared_expert_intermediate_size == 6144
    assert config.moe_router_topk == 16
    assert config.moe_router_num_groups == 1
    assert config.moe_router_group_topk == 1
    assert config.moe_router_enable_expert_bias is True
    assert config.moe_router_dtype == "fp32"
    assert config.activation_func is torch.nn.functional.silu
    assert config.hidden_dropout == 0.0
    assert config.attention_dropout == 0.0
    assert config.make_vocab_size_divisible_by == 128
    assert config.use_te_activation_func is True
    assert config.variable_seq_lengths is True
    assert config.deallocate_pipeline_outputs is False
    assert config.bf16 is True
    assert config.params_dtype == torch.bfloat16


def test_conversion_uses_builder_config() -> None:
    assert KimiK3Bridge.MODEL_CONFIG_CLASS is KimiK3ModelConfig
    assert KimiK3ModelConfig.transformer_config_class is KimiK3TransformerConfig


def test_model_config_configures_four_layer_proxy(kimi_k3_pretrained: Mock) -> None:
    """The builder config preserves K3's heterogeneous attention and latent-MoE layout."""
    model_config = KimiK3Bridge().hf_config_to_model_config(kimi_k3_pretrained.config)

    assert isinstance(model_config, KimiK3ModelConfig)
    assert isinstance(model_config.transformer, KimiK3TransformerConfig)
    assert model_config.transformer.kimi_kda_layers == (1, 2, 3)
    _assert_four_layer_proxy(model_config)


def test_model_config_round_trip(kimi_k3_pretrained: Mock) -> None:
    model_config = KimiK3Bridge().hf_config_to_model_config(kimi_k3_pretrained.config)

    restored = ModelConfig.from_dict(model_config.as_dict())

    assert isinstance(restored, KimiK3ModelConfig)
    assert isinstance(restored.transformer, KimiK3TransformerConfig)
    assert restored.hybrid_stack_spec is kimi_k3_stack_spec
    assert list(restored.kimi_kda_layers) == [1, 2, 3]
    assert restored.kimi_attn_res_block_size == 12
    assert restored.position_embedding_type == "none"


def test_mapping_registry_covers_kda_latent_moe_and_attn_res(kimi_k3_pretrained: Mock) -> None:
    """Custom K3 weights resolve in both conversion directions."""
    bridge = KimiK3Bridge()
    bridge.hf_config = kimi_k3_pretrained.config
    registry = bridge.mapping_registry()

    cases = {
        "decoder.layers.0.self_attention.q_conv1d.weight": (
            "language_model.model.layers.0.self_attn.q_conv1d.weight",
            ColumnParallelMapping,
        ),
        "decoder.layers.2.self_attention.o_proj.weight": (
            "language_model.model.layers.1.self_attn.o_proj.weight",
            RowParallelMapping,
        ),
        "decoder.layers.5.mlp.routed_expert_norm.weight": (
            "language_model.model.layers.2.block_sparse_moe.routed_expert_norm.weight",
            ReplicatedMapping,
        ),
        "decoder.output_attn_res_proj.weight": (
            "language_model.model.output_attn_res_proj.weight",
            ReplicatedMapping,
        ),
    }
    for megatron_name, (hf_name, mapping_type) in cases.items():
        mapping = registry.megatron_to_hf_lookup(megatron_name)
        assert isinstance(mapping, mapping_type)
        assert mapping.hf_param == hf_name
        reverse = registry.hf_to_megatron_lookup(hf_name)
        assert reverse is not None
        assert reverse.megatron_param == megatron_name


def test_kda_a_log_import_drops_zero_padding(kimi_k3_pretrained: Mock) -> None:
    """K3 imports only the 96 active KDA heads from the padded HF tensor."""
    bridge = KimiK3Bridge()
    bridge.hf_config = kimi_k3_pretrained.config
    name = "language_model.model.layers.0.self_attn.A_log"
    active = torch.arange(96, dtype=torch.float32)
    source = torch.cat((active, torch.zeros(32)))

    result = bridge.maybe_modify_loaded_hf_weight(name, {name: source})

    torch.testing.assert_close(result, active, rtol=0, atol=0)


def test_kda_a_log_import_rejects_nonzero_padding(kimi_k3_pretrained: Mock) -> None:
    """K3 fails explicitly if a future HF checkpoint changes the padding contract."""
    bridge = KimiK3Bridge()
    bridge.hf_config = kimi_k3_pretrained.config
    name = "language_model.model.layers.0.self_attn.A_log"
    source = torch.cat((torch.arange(96, dtype=torch.float32), torch.ones(32)))

    with pytest.raises(ValueError, match="zero-padded inactive A_log"):
        bridge.maybe_modify_loaded_hf_weight(name, {name: source})


def test_kda_a_log_export_restores_zero_padding() -> None:
    """K3 exports the 96 active KDA heads in the 128-entry HF layout."""
    bridge = KimiK3Bridge()
    name = "language_model.model.layers.0.self_attn.A_log"
    active = torch.arange(96, dtype=torch.float32)
    task = SimpleNamespace(weight_dtype="source")

    result = bridge.maybe_modify_converted_hf_weight(task, {name: active}, {name: torch.zeros(128)})

    assert result[name].shape == (128,)
    torch.testing.assert_close(result[name][:96], active, rtol=0, atol=0)
    assert torch.count_nonzero(result[name][96:]).item() == 0


def test_export_preserves_unconverted_multimodal_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    """K3 keeps the published vision tower and projector in strict HF exports."""
    language = torch.tensor([1.0])
    vision = torch.tensor([2.0])
    projector = torch.tensor([3.0])
    unrelated = torch.tensor([4.0])
    tensors = {
        "vision_tower.encoder.weight": vision,
        "mm_projector.proj.weight": projector,
        "unrelated.weight": unrelated,
    }

    class _Source:
        @staticmethod
        def get_all_keys() -> list[str]:
            return list(tensors)

    class _State:
        source = _Source()

        def __getitem__(self, name: str) -> torch.Tensor:
            return tensors[name]

    monkeypatch.setattr(
        MegatronModelBridge,
        "stream_weights_megatron_to_hf",
        lambda *_args, **_kwargs: iter((HFWeightTuple("language_model.weight", language),)),
    )
    pretrained = SimpleNamespace(state=_State())

    result = list(KimiK3Bridge().stream_weights_megatron_to_hf([], pretrained))

    assert [item.param_name for item in result] == [
        "language_model.weight",
        "vision_tower.encoder.weight",
        "mm_projector.proj.weight",
    ]
    torch.testing.assert_close(result[1].weight, vision, rtol=0, atol=0)
    torch.testing.assert_close(result[2].weight, projector, rtol=0, atol=0)


def test_export_with_megatron_names_marks_passthrough_weights_sourceless(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The flag reaches the language-model export; HF-only multimodal tensors carry zero sources."""
    language = torch.tensor([1.0])
    vision = torch.tensor([2.0])
    tensors = {"vision_tower.encoder.weight": vision, "unrelated.weight": torch.tensor([4.0])}

    class _Source:
        @staticmethod
        def get_all_keys() -> list[str]:
            return list(tensors)

    class _State:
        source = _Source()

        def __getitem__(self, name: str) -> torch.Tensor:
            return tensors[name]

    seen_kwargs: dict = {}

    def fake_stream(*_args, **kwargs):
        seen_kwargs.update(kwargs)
        yield HFSourcedWeightTuple("language_model.weight", language, ("decoder.weight",))

    monkeypatch.setattr(MegatronModelBridge, "stream_weights_megatron_to_hf", fake_stream)
    monkeypatch.setattr(KimiK3Bridge, "_should_emit_hf_passthrough", lambda *_args, **_kwargs: True)

    result = list(
        KimiK3Bridge().stream_weights_megatron_to_hf(
            [],
            SimpleNamespace(state=_State()),
            with_megatron_names=True,
            current_pp_stage_only=True,
        )
    )

    assert seen_kwargs["with_megatron_names"] is True
    assert seen_kwargs["current_pp_stage_only"] is True
    assert [type(item) for item in result] == [HFSourcedWeightTuple, HFSourcedWeightTuple]
    assert result[0].megatron_param_names == ("decoder.weight",)
    assert result[1].param_name == "vision_tower.encoder.weight"
    assert result[1].megatron_param_names == ()
    assert result[1].megatron_param_name is None
    torch.testing.assert_close(result[1].weight, vision, rtol=0, atol=0)


def test_stage_boundary_pack_unpack_and_bank_schedule() -> None:
    """AttnRes state survives pipeline packing without mixing rows."""
    prefix_sum = torch.randn(5, 2, 16, dtype=torch.bfloat16)
    block_residual = torch.randn(5, 2, 3, 16, dtype=torch.bfloat16)

    packed = pack_stage_boundary(prefix_sum, block_residual)
    prefix_out, bank_out = unpack_stage_boundary(packed, hidden_size=16, num_rows=3)

    torch.testing.assert_close(prefix_out, prefix_sum, rtol=0, atol=0)
    torch.testing.assert_close(bank_out, block_residual, rtol=0, atol=0)
    assert [bank_num_rows(layer_idx, 12) for layer_idx in (1, 12, 13, 24, 25)] == [1, 1, 2, 2, 3]

    with pytest.raises(ValueError, match="stage-boundary payload width"):
        unpack_stage_boundary(torch.zeros(2, 1, 3 * 16), hidden_size=16, num_rows=3)


def test_latent_moe_normalizes_after_combine_and_before_up_projection() -> None:
    """K3's routed-expert norm is applied to the weighted expert output.

    The dispatcher then finalizes the completed output once, and its transform and
    backward hook both stay on the returned tensor.
    """

    class _Dispatcher:
        def __init__(self) -> None:
            self.finalized: list[torch.Tensor] = []
            self.backward_grads: list[torch.Tensor] = []

        @staticmethod
        def combine_postprocess(output: torch.Tensor) -> torch.Tensor:
            return output + 1

        def finalize_layer_output(self, output: torch.Tensor) -> torch.Tensor:
            self.finalized.append(output.detach().clone())
            output = output * 10
            output.register_hook(self.backward_grads.append)
            return output

    dispatcher = _Dispatcher()
    layer = SimpleNamespace(
        token_dispatcher=dispatcher,
        routed_expert_norm=lambda output: output * 2,
        fc2_latent_proj=lambda output: (output + 3, None),
        _latent_shared_expert_output=None,
    )
    routed_output = torch.tensor([1.0], requires_grad=True)
    shared_output = torch.tensor([5.0])

    output = KimiK3MoELayer.postprocess(layer, routed_output, shared_output)

    assert len(dispatcher.finalized) == 1
    assert torch.equal(dispatcher.finalized[0], torch.tensor([12.0]))
    assert torch.equal(output, torch.tensor([120.0]))
    output.backward()
    assert len(dispatcher.backward_grads) == 1
    assert torch.equal(dispatcher.backward_grads[0], torch.tensor([1.0]))
    assert torch.equal(routed_output.grad, torch.tensor([20.0]))


@pytest.mark.parametrize("layer_number, is_kda", [(1, True), (2, False)])
def test_attention_builds_through_mcore_transformer_layer(
    monkeypatch: pytest.MonkeyPatch, layer_number: int, is_kda: bool
) -> None:
    """MCore TransformerLayer can build KimiK3Attention with the kwargs it passes to self-attention."""
    monkeypatch.setattr(KimiK3Attention, "_init_kda", lambda self, config: None)
    monkeypatch.setattr(KimiK3Attention, "_init_mla", lambda self, config: None)
    config = TransformerConfig(
        num_layers=2, hidden_size=16, num_attention_heads=2, hidden_dropout=0.0
    )
    config.kimi_kda_layers = [1]
    group = SimpleNamespace(size=lambda: 1, rank=lambda: 0)
    pg_collection = ProcessGroupCollection(tp=group, cp=group)
    submodules = TransformerLayerSubmodules(self_attention=ModuleSpec(module=KimiK3Attention))

    layer = TransformerLayer(
        config, submodules, layer_number=layer_number, pg_collection=pg_collection
    )

    assert isinstance(layer.self_attention, KimiK3Attention)
    assert layer.self_attention.is_kda is is_kda


@contextmanager
def _uninitialized_memory_reads_as_nan():
    """Fill every uninitialized allocation with NaN, so a value nothing initialized shows up."""
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    fill = torch.utils.deterministic.fill_uninitialized_memory
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.utils.deterministic.fill_uninitialized_memory = True
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)
        torch.utils.deterministic.fill_uninitialized_memory = fill


def _kda_config(**kwargs) -> TransformerConfig:
    config = TransformerConfig(num_layers=2, num_attention_heads=2, hidden_dropout=0.0, **kwargs)
    config.kimi_kda_layers = [1]
    config.kimi_linear_num_heads = 2
    config.kimi_linear_head_dim = config.hidden_size // 2
    config.kimi_linear_conv_kernel_size = 4
    config.kimi_kda_gate_lower_bound = -5.0
    return config


def _build_cpu_kda_attention(monkeypatch: pytest.MonkeyPatch) -> KimiK3Attention:
    """Build a small KDA layer on CPU, with plain linears and no model-parallel RNG state."""
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    monkeypatch.setattr(
        "megatron.bridge.models.kimi.kimi_k3.modeling.layers.get_cuda_rng_tracker",
        lambda: SimpleNamespace(fork=nullcontext),
    )
    for builder in ("_column_linear", "_duplicated_linear", "_row_linear"):
        monkeypatch.setattr(
            KimiK3Attention,
            builder,
            lambda self, input_size, output_size: torch.nn.Linear(
                input_size, output_size, bias=False
            ),
        )
    group = SimpleNamespace(size=lambda: 1, rank=lambda: 0)
    return KimiK3Attention(
        _kda_config(hidden_size=16),
        layer_number=1,
        pg_collection=ProcessGroupCollection(tp=group, cp=group),
    )


def test_kda_float32_parameters_survive_the_float16_wrap(monkeypatch: pytest.MonkeyPatch) -> None:
    """Native training wraps models in Core's Float16Module, which keeps only marked tensors in FP32.

    KDA's A_log, dt_bias and short-convolution weights must stay FP32 there, as they do on the
    conversion path, which restores the parameters named in _keep_in_float32_parameter_names.
    """
    attention = _build_cpu_kda_attention(monkeypatch)

    convert_module_to_dtype_except_fp32_marked(attention, torch.bfloat16)

    dtypes = {name: parameter.dtype for name, parameter in attention.named_parameters()}
    float32 = {"A_log", "dt_bias", "q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight"}
    assert {name for name, dtype in dtypes.items() if dtype == torch.float32} == float32
    assert all(dtypes[name] == torch.bfloat16 for name in dtypes.keys() - float32)


def test_kda_decay_parameters_start_in_the_reference_ranges(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A from-scratch build draws exp(A_log) from [1, 16] and softplus(dt_bias) from [1e-3, 0.1]."""
    with _uninitialized_memory_reads_as_nan():
        attention = _build_cpu_kda_attention(monkeypatch)

    decay_scale = attention.A_log.exp()
    step_size = torch.nn.functional.softplus(attention.dt_bias)
    # The bounds allow for FP32 rounding in the log and softplus round trips.
    assert 1 <= decay_scale.min() and decay_scale.max() < 16.0001
    assert 0.000999 < step_size.min() and step_size.max() < 0.1001


@pytest.mark.skipif(not torch.cuda.is_available(), reason="KDA's kernels need a GPU.")
def test_fresh_kda_layer_gives_finite_outputs() -> None:
    """Training from scratch must not read uninitialized memory, so NaN filling changes nothing."""
    Utils.initialize_model_parallel(1, 1)
    try:
        model_parallel_cuda_manual_seed(123)
        config = _kda_config(hidden_size=256, bf16=True, params_dtype=torch.bfloat16)
        with _uninitialized_memory_reads_as_nan():
            attention = KimiK3Attention(config, layer_number=1)
            hidden_states = torch.randn(128, 2, 256, device="cuda", dtype=torch.bfloat16)
            output, _ = attention(hidden_states)

        assert torch.isfinite(output).all()
    finally:
        Utils.destroy_model_parallel()
