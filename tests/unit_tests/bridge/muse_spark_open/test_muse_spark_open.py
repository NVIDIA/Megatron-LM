# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/tests/unit_tests/models/muse_spark_open/test_muse_spark_open.py
# Source license: Apache-2.0.

"""Weight-independent checks for Hybrid schedules and the missing operations."""

import copy
import json
import math
import weakref
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock, patch

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn
from transformers import PretrainedConfig

from megatron.bridge.conversion.auto_bridge import AutoBridge
from megatron.bridge.conversion.model_bridge import (
    MegatronModelBridge,
    MegatronWeightTuple,
    WeightConversionTask,
)
from megatron.bridge.conversion.modelopt_utils import ModelOptExportPlan
from megatron.bridge.conversion.param_mapping import FusedExpertMapping, ReplicatedMapping
from megatron.bridge.conversion.peft_bridge import AdapterWeight
from megatron.bridge.hf_pretrained.state import SafeTensorsStateSource, StateDict
from megatron.bridge.models.muse.muse_glimmer.muse_glimmer_bridge import MuseGlimmerQKVGMapping
from megatron.bridge.models.muse.muse_spark_open import (
    MuseSparkBridge,
    MuseSparkModel,
    MuseSparkModelBuilder,
    MuseSparkModelConfig,
    MuseSparkTextBridge,
)
from megatron.bridge.models.muse.muse_spark_open.modeling.blocks import (
    InputScaledRMSNorm,
    MuseSparkExperts,
    MuseSparkResidualGate,
    MuseSparkRouter,
    MuseSparkSelfAttention,
)
from megatron.bridge.models.qwen.qwen3.qwen3_bridge import Qwen3Bridge
from megatron.core.models.hybrid.hybrid_layer_allocation import validate_segment_layers
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.transformer.module import convert_module_to_dtype_except_fp32_marked
from megatron.core.transformer.moe.experts import TEGroupedMLP
from megatron.core.transformer.moe.moe_utils import topk_routing_with_score_function
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.utils import is_layer_window_attention

pytestmark = pytest.mark.unit


def test_fp32_router_casts_bf16_activations_for_native_gemm():
    router = MuseSparkRouter.__new__(MuseSparkRouter)
    nn.Module.__init__(router)
    router.weight = nn.Parameter(torch.randn(4, 8, dtype=torch.float32))
    router.config = SimpleNamespace(output_multiplier=0.25)
    inputs = torch.randn(3, 8, dtype=torch.bfloat16, requires_grad=True)

    def native_gating(module, values):
        assert values.dtype == module.weight.dtype
        return F.linear(values, module.weight)

    with patch.object(TopKRouter, "gating", native_gating):
        actual = router.gating(inputs)
    expected = F.linear(inputs.float(), router.weight) * 0.25
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.sum().backward()
    assert inputs.grad is not None


def test_router_correction_buffer_retains_fp32_values_during_conversion():
    router = MuseSparkRouter.__new__(MuseSparkRouter)
    nn.Module.__init__(router)
    values = torch.tensor([0.1234567, -0.9876543], dtype=torch.float32)
    router.register_buffer("expert_bias", values.clone())
    # A device move replaces the buffer object before Float16Module converts it.
    router._apply(lambda tensor: tensor.clone())
    convert_module_to_dtype_except_fp32_marked(router, torch.bfloat16)
    assert router.expert_bias.dtype == torch.float32
    torch.testing.assert_close(router.expert_bias, values, rtol=0, atol=0)


@pytest.fixture
def hf_config():
    text = PretrainedConfig(
        num_hidden_layers=6,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=128,
        max_position_embeddings=256,
        layer_types=["sliding_attention", "full_attention"]
        + ["sliding_attention"] * 3
        + ["full_attention"],
        layer_rope_theta=[500000, 0, 500000, 500000, 500000, 0],
        mlp_layer_types=["sparse"] * 6,
        rope_parameters={"rope_type": "default", "rope_theta": 500000},
        sliding_window=16,
        num_local_experts=4,
        num_experts_per_tok=2,
        moe_hidden_size=16,
        moe_intermediate_size=32,
        hidden_act="silu",
        rms_norm_eps=1e-5,
        post_norm_eps=1e-8,
        residual_gate_temperature=0.3,
        attention_bias=False,
        attention_dropout=0.0,
        qk_scale_factor=2.0,
        routed_scaling_factor=1.0,
        output_multiplier=0.25,
        final_logit_softcapping=20.0,
        initializer_range=0.02,
        tie_word_embeddings=False,
    )
    return PretrainedConfig(
        architectures=["MuseSparkForConditionalGeneration"],
        text_config=text,
        vision_config={"hidden_size": 16},
        audio_config={"out_hidden_size": 32},
        image_token_id=120,
        video_token_id=121,
        audio_token_id=122,
        tie_word_embeddings=False,
    )


def test_hybrid_schedule_uses_attention_positions(hf_config):
    config = MuseSparkBridge().hf_config_to_model_config(hf_config)
    config.finalize()
    assert config.num_layers == 12
    assert config.hybrid_layer_pattern == "*E" * 6
    assert config.num_query_groups == 2
    assert config.attention_output_gate
    assert config.position_embedding_type == "rope"
    assert config.softmax_scale == pytest.approx(2 / math.sqrt(8))
    assert config.window_attn_skip_freq == [1, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0]
    attention_positions = range(1, 13, 2)
    actual = [
        is_layer_window_attention(config.window_size, config.window_attn_skip_freq, i)
        for i in attention_positions
    ]
    assert actual == [True, False, True, True, True, False]
    assert config.no_rope_freq[::2] == [0, 1, 0, 0, 0, 1]
    # MCore constructs new per-layer config types; custom fields must survive.
    layers = validate_segment_layers(config.hybrid_layer_pattern, config.transformer)
    assert all(layer.output_multiplier == 0.25 for layer in layers)
    assert all(layer.post_norm_epsilon == 1e-8 for layer in layers)


def test_config_roundtrip_preserves_perception_and_builder(hf_config):
    config = MuseSparkBridge().hf_config_to_model_config(hf_config)
    original = copy.deepcopy(config.hf_config)
    restored = MuseSparkModelConfig.from_dict(config.as_dict())
    assert restored.get_builder_cls() is MuseSparkModelBuilder
    assert restored.transformer.activation_func is F.silu
    assert restored.special_token_ids == {"images": 120, "videos": 121, "audio": 122}
    exported = MuseSparkBridge.megatron_to_hf_config(restored)
    for key in (
        "layer_types",
        "layer_rope_theta",
        "num_hidden_layers",
        "moe_hidden_size",
        "qk_scale_factor",
    ):
        assert exported["text_config"][key] == original["text_config"][key]
    assert exported["vision_config"] == original["vision_config"]
    assert exported["audio_config"] == original["audio_config"]
    assert config.hf_config == original


@pytest.mark.parametrize(
    "field,value", [("expert_tensor_parallel_size", 2), ("cuda_graph_impl", "local")]
)
def test_unsupported_execution_modes_fail_before_allocation(hf_config, field, value):
    config = MuseSparkBridge().hf_config_to_model_config(hf_config)
    assert hasattr(config.transformer, field)
    setattr(config.transformer, field, value)
    with pytest.raises(ValueError):
        config.finalize()


def test_dynamic_context_parallelism_fails_before_allocation(hf_config):
    config = MuseSparkBridge().hf_config_to_model_config(hf_config)
    config.transformer.dynamic_context_parallel = True
    with pytest.raises(ValueError, match="dynamic context parallelism"):
        config.finalize()


@pytest.mark.parametrize(
    "field",
    ["attention_cp_layout", "linear_cp_layout", "linear_attention_cp_layout", "global_cp_layout"],
)
def test_contiguous_context_parallel_layouts_fail_before_allocation(hf_config, field):
    """The wrapper selects each CP rank's tokens in the zigzag split."""
    config = MuseSparkBridge().hf_config_to_model_config(hf_config)
    for name, value in (("context_parallel_size", 2), (field, "contiguous")):
        if not hasattr(config.transformer, name):
            raise ValueError(f"Muse Spark Open transformer config has no field {name!r}")
        setattr(config.transformer, name, value)
    with pytest.raises(ValueError, match="zigzag"):
        config.finalize()


def test_default_zigzag_context_parallelism_reaches_hybrid_finalize(hf_config):
    config = MuseSparkBridge().hf_config_to_model_config(hf_config)
    config.transformer.context_parallel_size = 2
    with patch(
        "megatron.bridge.models.common.hybrid.model_config.BridgeHybridModelConfig.finalize"
    ) as finalize:
        config.finalize()
    finalize.assert_called_once()
    assert config.transformer.global_cp_layout == "zigzag"


def test_top1_routing_fails_before_allocation(hf_config):
    """HF normalizes the selected weight even for one expert; MCore's sigmoid top-1 does not."""
    hf_config.text_config.num_experts_per_tok = 1
    config = MuseSparkBridge().hf_config_to_model_config(hf_config)
    assert config.transformer.moe_router_topk == 1
    with pytest.raises(ValueError, match="top-1 routing"):
        config.finalize()


@pytest.mark.parametrize("topk", [2, 3])
def test_supported_top_k_routing_weights_match_hf_router(hf_config, topk):
    """The converted routing settings select, normalize and scale the weights as HF does."""
    modeling = pytest.importorskip("transformers.models.muse_spark.modeling_muse_spark")
    text = hf_config.text_config
    text.num_experts_per_tok = topk
    text.routed_scaling_factor = 2.5
    config = MuseSparkBridge().hf_config_to_model_config(hf_config)
    config.finalize()
    transformer = config.transformer
    torch.manual_seed(0)
    router = modeling.MuseSparkTopkRouter(text)
    with torch.no_grad():
        router.weight.normal_()
        router.e_score_correction_bias.normal_(std=0.1)
    logits, hf_weights, hf_indices = router(torch.randn(64, text.hidden_size))

    probs, routing_map = topk_routing_with_score_function(
        logits,
        transformer.moe_router_topk,
        use_pre_softmax=transformer.moe_router_pre_softmax,
        num_groups=transformer.moe_router_num_groups,
        group_topk=transformer.moe_router_group_topk,
        scaling_factor=transformer.moe_router_topk_scaling_factor,
        score_function=transformer.moe_router_score_function,
        expert_bias=router.e_score_correction_bias,
    )
    expected = torch.zeros_like(logits).scatter(1, hf_indices, hf_weights)
    assert torch.equal(routing_map, expected != 0)
    # The k selected weights are summed in a different order, so allow an FP32 rounding step.
    torch.testing.assert_close(probs, expected, rtol=1e-6, atol=0)


def test_bad_decoder_schedule_is_rejected(hf_config):
    hf_config.text_config.layer_types.pop()
    with pytest.raises(ValueError, match="schedules"):
        MuseSparkBridge().hf_config_to_model_config(hf_config)


def test_mappings_separate_attention_and_moe_positions(hf_config):
    bridge = MuseSparkBridge()
    bridge.hf_config = hf_config
    registry = bridge.mapping_registry()
    attention = registry.megatron_to_hf_lookup("decoder.layers.2.self_attention.linear_qkv.weight")
    assert attention.hf_param["q"] == "model.language_model.layers.1.self_attn.q_proj.weight"
    expert_norm = registry.megatron_to_hf_lookup(
        "decoder.layers.3.mlp.experts.post_expert_norm.weight"
    )
    assert (
        expert_norm.hf_param == "model.language_model.layers.1.mlp.experts.post_expert_norm.weight"
    )
    expert = registry.megatron_to_hf_lookup("decoder.layers.3.mlp.experts.linear_fc1.weight2")
    assert expert is not None
    audio = registry.megatron_to_hf_lookup("audio_tower.downsample_layers.0.0.weight")
    assert audio.hf_param == "model.audio_tower.downsample_layers.0.0.weight"
    assert registry.megatron_to_hf_lookup("decoder.layers.2.mlp.router.weight") is None


@pytest.mark.parametrize("bridge_type", [MuseSparkBridge, MuseSparkTextBridge, Qwen3Bridge])
@pytest.mark.parametrize("merge", [False, True])
def test_positional_merge_flag_is_independent_of_pipeline_filter(bridge_type, merge):
    bridge = bridge_type()
    model = nn.Module()
    model.config = SimpleNamespace(num_moe_experts=None)
    name = "proj.to_wrap.weight"
    base = torch.eye(2)
    task = WeightConversionTask(
        name, name, ReplicatedMapping(name, "proj.weight"), megatron_module=model, param_weight=base
    )
    adapter = AdapterWeight(
        "proj",
        None,
        1,
        1,
        MegatronWeightTuple("a", torch.ones(1, 2), 0),
        MegatronWeightTuple("b", torch.ones(2, 1), 0),
    )
    # The task belongs to another PP stage. Full export still produces its weight.
    bridge._cached_param_owners = {name: 1}
    with (
        patch.object(bridge, "build_adapter_conversion_tasks", return_value={"proj": [adapter]}),
        patch.object(bridge, "materialize_adapter_weights", return_value=[adapter]),
        patch("megatron.bridge.conversion.model_bridge._get_pp_rank", return_value=0),
    ):
        args = (model, SimpleNamespace(), True, False, [task], "source", False)
        if issubclass(bridge_type, MuseSparkBridge):
            weights = dict(bridge.stream_weights_megatron_to_hf(*args, merge))
            local = dict(
                bridge.stream_weights_megatron_to_hf(*args, merge, current_pp_stage_only=True)
            )
        else:
            weights = dict(bridge.stream_weights_megatron_to_hf(*args, False, merge))
            local = dict(bridge.stream_weights_megatron_to_hf(*args, True, merge))
    assert local == {}
    if merge:
        torch.testing.assert_close(weights["proj.weight"], base + 1)
    else:
        torch.testing.assert_close(weights["proj.base_layer.weight"], base)


@pytest.mark.parametrize("bridge_type", [MuseSparkBridge, MuseSparkTextBridge, Qwen3Bridge])
def test_export_completes_interleaved_hf_shards(bridge_type, tmp_path):
    bridge = bridge_type()
    assert (
        bridge_type.stream_weights_megatron_to_hf
        is MegatronModelBridge.stream_weights_megatron_to_hf
    )
    model = nn.Module()
    model.config = SimpleNamespace(num_moe_experts=2)
    tasks = []
    filenames = {}
    for expert in range(2):
        for shard in ("b", "a"):
            name = f"{shard}.local_experts.{expert}.weight"
            key = f"{shard}.packed"
            mapping = FusedExpertMapping(name, key)
            # Each input is already a complete local expert in this two-expert fixture.
            mapping._mapping = ReplicatedMapping(name, key)
            tasks.append(
                WeightConversionTask(
                    name,
                    name,
                    mapping,
                    megatron_module=model,
                    param_weight=torch.full((32,), float(len(tasks))),
                )
            )
            filenames[key] = shard + ".safetensors"
    for shard in ("a", "b"):
        key = f"{shard}.norm"
        tasks.append(
            WeightConversionTask(
                key,
                key,
                ReplicatedMapping(key, key),
                megatron_module=model,
                param_weight=torch.arange(16.0),
                required_hf_param_names=("import.only",),
            )
        )
        filenames[key] = shard + ".safetensors"
    # Only the index exists. Reading a source tensor during scheduling would fail.
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": filenames}))
    state = StateDict(SafeTensorsStateSource(tmp_path))
    hf = SimpleNamespace(state=state)

    def export(ordered_tasks):
        return list(
            bridge.stream_weights_megatron_to_hf(
                model,
                hf,
                conversion_tasks=ordered_tasks,
                show_progress=False,
                with_megatron_names=True,
            )
        )

    parameter_order = export(tasks)
    grouped_last = sorted(
        tasks, key=lambda task: bool(getattr(task.mapping, "is_grouped_export", False))
    )
    heuristic = export(grouped_last)
    auto = object.__new__(AutoBridge)
    auto.hf_pretrained = hf
    scheduled = {}
    live_bytes = []
    original_save = state.source.save_generator

    def save_and_record(generator, *args, **kwargs):
        def observed():
            for name, weight in generator:
                scheduled[name] = weakref.ref(weight)
                live_bytes.append(
                    sum(ref().nbytes for ref in scheduled.values() if ref() is not None)
                )
                yield name, weight
                del weight

        return original_save(observed(), *args, **kwargs)

    output = tmp_path / "saved"
    with (
        patch.object(AutoBridge, "_model_bridge", new_callable=PropertyMock, return_value=bridge),
        patch.object(bridge, "build_conversion_tasks", return_value=tasks),
        patch.object(state.source, "save_generator", side_effect=save_and_record),
    ):
        auto.save_hf_weights([model], output, show_progress=False)
        direct = export(None)
        groups = list(bridge._stream_weight_groups_megatron_to_hf(model, hf, show_progress=False))
    assert list(scheduled) == ["a.norm", "a.packed", "b.norm", "b.packed"]
    assert [out.param_name for out in parameter_order] == [
        "b.packed",
        "a.packed",
        "a.norm",
        "b.norm",
    ]
    # On main, Muse directly streams small tensors first; Qwen uses parameter order.
    muse = issubclass(bridge_type, MuseSparkBridge)
    direct_reference = heuristic if muse else parameter_order
    assert [out.param_name for out in direct] == [out.param_name for out in direct_reference]
    assert [len(group) for group in groups] == ([1, 1, 0, 0, 1, 1] if muse else [0, 0, 1, 1, 1, 1])
    flat_grouped = [item for group in groups for item in group]
    for item, group_item, expected in zip(direct, flat_grouped, direct_reference, strict=True):
        assert item.megatron_param_names == expected.megatron_param_names
        assert group_item.param_name == item.param_name
        torch.testing.assert_close(item.weight, expected.weight)
        torch.testing.assert_close(group_item.weight, expected.weight)
    if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
        # The first file's output tensors must be gone when the next norm arrives.
        assert live_bytes == [64, 320, 64, 320]
        assert all(ref() is None for ref in scheduled.values())
        index = json.loads((output / "model.safetensors.index.json").read_text())
        assert index["weight_map"] == filenames
        for filename in set(filenames.values()):
            saved = load_file(output / filename)
            assert saved.keys() == {name for name in filenames if filenames[name] == filename}
            for item in parameter_order:
                if item.param_name in saved:
                    assert torch.equal(saved[item.param_name], item.weight)
    # Public grouped ModelOpt consumes a prepared plan in its supplied order.
    plan = ModelOptExportPlan(tasks, {}, frozenset(), {})
    with patch.object(AutoBridge, "_model_bridge", new_callable=PropertyMock, return_value=bridge):
        planned = list(
            auto.export_hf_weight_groups_modelopt(
                model, export_plan=plan, cpu=True, show_progress=False
            )
        )
    assert [len(group) for group in planned] == [0, 0, 1, 1, 1, 1]
    for actual, expected in zip(
        (w for group in planned for w in group), parameter_order, strict=True
    ):
        assert actual.param_name == expected.param_name
        torch.testing.assert_close(actual.weight, expected.weight)
    fallback = grouped_last if muse else tasks
    assert bridge._order_tasks_by_hf_shard(tasks, {}, None) == fallback
    assert (
        bridge._order_tasks_by_hf_shard(tasks, dict.fromkeys(filenames, "only"), None) == fallback
    )


def test_shard_scheduler_keeps_per_expert_collectives_in_the_same_order_on_ep_ranks():
    bridge = MuseSparkBridge()
    shared = "mlp.shared_experts.linear_fc2.weight"
    files = {shared: "shard-b"}
    files.update({f"experts.{i}.down_proj": "shard-a" if i < 2 else "shard-c" for i in range(4)})

    for ep_rank in range(2):
        tasks = []
        for local_id in range(2):
            expert_id = 2 * ep_rank + local_id
            local = f"mlp.experts.linear_fc2.weight{local_id}"
            name = f"mlp.experts.linear_fc2.weight{expert_id}"
            mapping = ReplicatedMapping(name, f"experts.{expert_id}.down_proj")
            tasks.append(WeightConversionTask(local, name, mapping))
        tasks.append(WeightConversionTask(shared, shared, ReplicatedMapping(shared, shared)))

        ordered = bridge._order_tasks_by_hf_shard(tasks, files, None)
        assert [t.param_name for t in ordered] == [
            "mlp.experts.linear_fc2.weight0",
            "mlp.experts.linear_fc2.weight1",
            shared,
        ]


def test_shard_scheduler_cross_file_unknown_and_tied_outputs():
    bridge = MuseSparkBridge()

    def task(name):
        return WeightConversionTask(name, name, ReplicatedMapping(name, name))

    split = WeightConversionTask(
        "qkvg", "qkvg", MuseGlimmerQKVGMapping("qkvg", q="q", k="k", v="v", gate="gate")
    )
    embed = task("embedding.word_embeddings.weight")
    registry = Mock()
    registry.megatron_to_hf_lookup.return_value = ReplicatedMapping("output_layer.weight", "head")
    # A first-file key and a later alias make the tied embedding another cross-file task.
    filenames = {
        "q": "a",
        "k": "a",
        "v": "b",
        "gate": "b",
        "a": "a",
        "b": "b",
        embed.global_param_name: "a",
        "head": "b",
    }
    hooked = replace(task("a"), export_hook=lambda n, w: ())
    tasks = [task("b"), split, embed, task("a"), task("unknown"), hooked, task("b")]
    ordered = bridge._order_tasks_by_hf_shard(tasks, filenames, registry)
    assert [id(t) for t in ordered] == [id(tasks[i]) for i in (3, 1, 2, 0, 4, 5, 6)]
    assert ordered[5] is hooked

    class RenamingMapping(ReplicatedMapping):
        def megatron_to_hf(self, megatron_weights, megatron_module):
            return {"renamed": megatron_weights}

    renamed = replace(task("a"), mapping=RenamingMapping("a", "a"))
    assert bridge._order_tasks_by_hf_shard([renamed, task("b")], filenames, None)[0] is renamed
    # Keeping unknown scale outputs beside their weights lets each file flush on time.
    paired = [task("b"), task("b.scale"), task("a"), task("a.scale")]
    assert bridge._order_tasks_by_hf_shard(paired, filenames, None) == paired

    # Metadata and ordering are the same for a rank with no local parameter owners.
    remote = [replace(t, param_name="remote", param_weight=None) for t in tasks]
    assert [
        t.global_param_name for t in bridge._order_tasks_by_hf_shard(remote, filenames, registry)
    ] == [t.global_param_name for t in ordered]
    # An incomplete index must not assign a partially known projection to one file.
    del filenames["gate"]
    assert bridge._order_tasks_by_hf_shard([split, task("b")], filenames, None)[0] is split


def test_input_scaling_is_inside_normalization():
    config = SimpleNamespace(params_dtype=torch.float64)
    norm = InputScaledRMSNorm(2, eps=1e-8, config=config, sequence_parallel=True)
    with torch.no_grad():
        norm.weight.copy_(torch.tensor([1.0, 0.0]))
    x = torch.tensor([[1.0, 1.0]], dtype=torch.float64, requires_grad=True)
    expected = torch.tensor([[2.0, 1.0]], dtype=torch.float64) / math.sqrt(2.5 + 1e-8)
    torch.testing.assert_close(norm(x), expected)
    assert not torch.allclose(norm(x), F.rms_norm(x, (2,), eps=1e-8) * (1 + norm.weight))
    assert norm.weight.sequence_parallel
    assert torch.autograd.gradcheck(norm, (x,))


def test_residual_gate_zero_and_saturation():
    config = SimpleNamespace(
        residual_gate_temperature=0.3,
        hidden_size=2,
        sequence_parallel=True,
        perform_initialization=False,
        post_norm_epsilon=1e-8,
        params_dtype=torch.float32,
    )
    gate = MuseSparkResidualGate(config, input_scaled_norm=False)
    residual = torch.tensor([[2.0, -3.0]], requires_grad=True)
    branch = torch.tensor([[1.0, 2.0]], requires_grad=True)
    normalized = F.rms_norm(branch, (2,), eps=1e-8)
    actual = gate(True, False)((branch, None), residual, 0.0)
    torch.testing.assert_close(actual, math.sqrt(0.75) * residual + 0.5 * normalized)
    actual.sum().backward()
    assert gate.gate.grad is not None and torch.isfinite(gate.gate.grad).all()
    assert gate.gate.keep_in_fp32
    with torch.no_grad():
        gate.gate.fill_(100.0)
    torch.testing.assert_close(
        gate(False, False)((branch, None), residual, 0.0), math.sqrt(0.001) * residual + normalized
    )


def test_expert_normalization_precedes_routing_weight():
    experts = MuseSparkExperts.__new__(MuseSparkExperts)
    nn.Module.__init__(experts)
    experts.post_expert_norm = InputScaledRMSNorm(
        2, eps=1e-8, config=SimpleNamespace(params_dtype=torch.float32), sequence_parallel=True
    )
    raw = torch.tensor([[3.0, 4.0], [3.0, 4.0]], requires_grad=True)
    probs = torch.tensor([0.01, 0.9], requires_grad=True)
    tokens = torch.tensor([1, 1])
    with patch.object(TEGroupedMLP, "forward", return_value=(raw, None)) as grouped:
        actual, bias = experts(raw, tokens, probs)
    torch.testing.assert_close(grouped.call_args.args[2], torch.ones_like(probs))
    expected = F.rms_norm(raw, (2,), eps=1e-8) * probs[:, None]
    torch.testing.assert_close(actual, expected)
    assert bias is None
    actual.sum().backward()
    assert probs.grad is not None and (probs.grad != 0).all()
    assert experts.post_expert_norm.weight.grad is not None


def test_attention_output_norm_precedes_sigmoid_gate():
    attention = MuseSparkSelfAttention.__new__(MuseSparkSelfAttention)
    nn.Module.__init__(attention)
    attention.config = SimpleNamespace(kv_channels=2)
    attention.output_norm = nn.RMSNorm(2, eps=1e-5, elementwise_affine=False)
    x = torch.tensor([[[3.0, 4.0, 0.0, 2.0]]])
    gate = torch.tensor([[[0.0, 1.0, 2.0, -2.0]]])
    expected = F.rms_norm(x.reshape(1, 1, 2, 2), (2,), eps=1e-5).reshape_as(x) * torch.sigmoid(gate)
    torch.testing.assert_close(attention._apply_output_gate(x, gate), expected)


def test_shared_expert_norm_checkpoint_uses_ordinary_tp_replicas():
    experts = MuseSparkExperts.__new__(MuseSparkExperts)
    nn.Module.__init__(experts)
    experts.post_expert_norm = nn.Identity()
    experts.attention_tp_group = object()
    metadata = {"dp_cp_group": object()}
    key = "decoder.layers.1.mlp.experts.post_expert_norm.weight"
    with (
        patch.object(TEGroupedMLP, "sharded_state_dict", return_value={key: "expert-tp-replica"}),
        patch(
            "megatron.bridge.models.muse.muse_spark_open.modeling.blocks.sharded_state_dict_default",
            return_value={key: "ordinary-tp-replica"},
        ) as shared_state,
    ):
        state = experts.sharded_state_dict("decoder.layers.1.mlp.experts.", (), metadata)
    assert state[key] == "ordinary-tp-replica"
    assert shared_state.call_args.kwargs["tp_group"] is experts.attention_tp_group
    assert shared_state.call_args.args[3] is metadata


def test_media_features_call_hf_towers_and_trim_audio_padding():
    model = MuseSparkModel.__new__(MuseSparkModel)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(hidden_size=2, layernorm_epsilon=1e-5)
    model.audio_samples_per_token = 4
    audio = torch.arange(1, 13, dtype=torch.float32).reshape(2, 3, 2)
    model.audio_tower = Mock(return_value=SimpleNamespace(last_hidden_state=audio))
    waveforms = torch.zeros(2, 12)
    mask = torch.tensor([[1] * 5 + [0] * 7, [1] * 9 + [0] * 3])
    actual = model._audio_features(waveforms, mask)
    expected = torch.cat([audio[0, :2], audio[1, :3]])
    torch.testing.assert_close(actual, F.rms_norm(expected, (2,), eps=1e-5))
    model.audio_tower.assert_called_once_with(input_values=waveforms)
    pixels = torch.ones(3, 2)
    grid = torch.tensor([[1, 2, 2]])
    model.vision_tower = Mock(return_value=SimpleNamespace(last_hidden_state=pixels))
    model._restore_hf_vision_rope_buffers = Mock()
    model.vision_adapter = nn.Identity()
    model.vision_projection = nn.Identity()
    torch.testing.assert_close(
        model._vision_features(pixels, grid), F.rms_norm(pixels, (2,), eps=1e-5)
    )
    model.vision_tower.assert_called_once_with(pixel_values=pixels, grid_thw=grid)
    model._restore_hf_vision_rope_buffers.assert_called_once_with()


def test_vision_frequencies_are_rebuilt_by_hf_after_bf16_cast():
    model = MuseSparkModel.__new__(MuseSparkModel)
    nn.Module.__init__(model)
    expected = torch.tensor([1.0, 0.1234567, 0.0012345], dtype=torch.float32)
    rotary = SimpleNamespace(
        config=object(),
        inv_freq=expected.bfloat16(),
        compute_axial_rope_parameters=Mock(return_value=(expected, 1.0)),
    )
    model.vision_tower = SimpleNamespace(rotary_emb=rotary)
    model._restore_hf_vision_rope_buffers()
    torch.testing.assert_close(rotary.inv_freq, expected, rtol=0, atol=0)
    torch.testing.assert_close(rotary.original_inv_freq, expected, rtol=0, atol=0)
    assert rotary.inv_freq.dtype == torch.float32
    assert rotary.attention_scaling == 1.0
    rotary.compute_axial_rope_parameters.assert_called_once_with(
        rotary.config, device=torch.device("cpu")
    )


def test_media_placeholder_count_is_checked():
    with pytest.raises(ValueError, match="placeholders"):
        MuseSparkModel._insert_features(
            torch.zeros(1, 3, 2), torch.tensor([[1, 2, 3]]), torch.ones(2, 2), 2
        )


def test_media_ids_are_replaced_before_text_embedding():
    model = MuseSparkModel.__new__(MuseSparkModel)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(hidden_size=2, layernorm_epsilon=1e-5, sequence_parallel=False)
    model.model_config = SimpleNamespace(
        hf_model_text_only=False, special_token_ids={"images": 120, "videos": 121, "audio": 122}
    )
    model.pre_process = True
    model.pg_collection = SimpleNamespace()
    model.embedding = Mock(return_value=torch.ones(4, 1, 2))
    ids = torch.tensor([[1, 120, 121, 122]])
    with (
        patch(
            "megatron.bridge.models.muse.muse_spark_open.modeling.model.slice_batch_for_context_parallel",
            side_effect=lambda **kwargs: tuple(
                kwargs[key]
                for key in (
                    "inputs_embeds",
                    "labels",
                    "loss_mask",
                    "position_ids",
                    "attention_mask",
                )
            ),
        ),
        patch.object(HybridModel, "forward", return_value=torch.ones(1, 4, 2)),
    ):
        model.forward(input_ids=ids)
    torch.testing.assert_close(
        model.embedding.call_args.kwargs["input_ids"], torch.tensor([[1, 0, 0, 0]])
    )
    torch.testing.assert_close(ids, torch.tensor([[1, 120, 121, 122]]))


def test_text_config_retains_hybrid_schedules_and_serializes_selection(hf_config):
    from megatron.bridge.models.muse.muse_spark_open import MuseSparkTextBridge

    text = copy.deepcopy(hf_config.text_config)
    text.architectures = ["MuseSparkForCausalLM"]
    text.tie_word_embeddings = hf_config.tie_word_embeddings
    bridge = MuseSparkTextBridge()
    config = bridge.hf_config_to_model_config(text)
    assert config.hf_model_text_only
    assert config.special_token_ids == {}
    assert config.hybrid_layer_pattern == "*E" * 6
    assert config.num_query_groups == 2
    restored = MuseSparkModelConfig.from_dict(config.as_dict())
    assert restored.hf_model_text_only
    exported = bridge.megatron_to_hf_config(restored)
    assert "text_config" not in exported and "vision_config" not in exported
    assert exported["layer_types"] == text.layer_types
    assert exported["layer_rope_theta"] == text.layer_rope_theta


def test_text_model_rejects_perception_inputs_before_decoder():
    model = MuseSparkModel.__new__(MuseSparkModel)
    nn.Module.__init__(model)
    model.model_config = SimpleNamespace(hf_model_text_only=True)
    with pytest.raises(ValueError, match="does not accept perception inputs"):
        model.forward(input_ids=torch.ones(1, 2, dtype=torch.long), pixel_values=torch.zeros(1))
