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
"""ErgoBridge weight mapping, import placement, export and refusals, without forward passes."""

import copy
import dataclasses
import json
import logging
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tests.unit_tests.bridge.ergo import bridge_harness as bh
from tests.unit_tests.bridge.ergo import ergo_testing as et

pytest.importorskip("transformers", minversion=et.TRANSFORMERS_MIN_VERSION)

pytestmark = [pytest.mark.single_rank]


def test_ergo_for_causal_lm_resolves_to_ergo_bridge(toy_bridge):
    from megatron.bridge.models.ergo import ErgoBridge, ErgoModelConfig

    assert isinstance(toy_bridge._model_bridge, ErgoBridge), type(toy_bridge._model_bridge)
    assert isinstance(toy_bridge.get_model_config(), ErgoModelConfig)


def expected_name_table(num_layers: int, num_dense: int, experts) -> list[tuple]:
    """(megatron_name, raw_key, transform, expert) for every tensor; ``T`` raws are in x out."""
    rows = [
        ("embedding.word_embeddings.weight", "tok_embeddings.weight", "same", None),
        ("output_layer.weight", "output.weight", "same", None),
        ("decoder.final_norm.weight", "norm.weight", "same", None),
    ]
    for i in range(num_layers):
        hf, attn, ffn = f"layers.{i}", f"decoder.layers.{2 * i}", f"decoder.layers.{2 * i + 1}"
        same = {
            f"{attn}.input_layernorm.weight": "attention_norm.weight",
            f"{attn}.self_attention.q_layernorm.weight": "attention.q_norm.weight",
            f"{attn}.self_attention.k_layernorm.weight": "attention.k_norm.weight",
            f"{attn}.self_attention.linear_proj.weight": "attention.wo.weight",
            f"{attn}.self_attn_bda.post_norm.weight": "post_attention_norm.weight",
            f"{attn}.self_attn_bda.gate": "post_attention_residual.scale",
            f"{ffn}.pre_mlp_layernorm.weight": "ffn_norm.weight",
            f"{ffn}.mlp_bda.post_norm.weight": "post_ffn_norm.weight",
            f"{ffn}.mlp_bda.gate": "post_ffn_residual.scale",
        }
        qkv = f"{attn}.self_attention.linear_qkv.weight"
        rows.append((qkv, f"{hf}.attention.wqkv.weight", "qkv", None))
        mlp, ff = f"{ffn}.mlp", f"{hf}.feed_forward"
        if i < num_dense:
            same[f"{mlp}.linear_fc1.weight"] = "feed_forward.up.weight"
            same[f"{mlp}.linear_fc2.weight"] = "feed_forward.down.weight"
        else:
            same[f"{mlp}.router.expert_bias"] = "feed_forward.router_bias"
            shared_norm = "feed_forward.shared_expert_output_norm.scale"
            same[f"{mlp}.shared_experts.post_norm.weight"] = shared_norm
            rows += [
                (f"{mlp}.router.weight", f"{ff}.gate_kernel", "T", None),
                (f"{mlp}.shared_experts.linear_fc1.weight", f"{ff}.shared_up_proj", "T", None),
                (f"{mlp}.shared_experts.linear_fc2.weight", f"{ff}.shared_down_proj", "T", None),
            ]
            for e in experts:
                rows += [
                    (f"{mlp}.experts.linear_fc1.weight{e}", f"{ff}.up_proj", "expert_T", e),
                    (f"{mlp}.experts.linear_fc2.weight{e}", f"{ff}.down_proj", "expert_T", e),
                    (
                        f"{mlp}.experts.linear_fc2_norm.weight{e}",
                        f"{ff}.expert_output_norm.scale",
                        "expert",
                        e,
                    ),
                ]
        rows += [(name, f"{hf}.{raw}", "same", None) for name, raw in same.items()]
    return rows


def expected_transform(raw: torch.Tensor, kind: str, expert, config: dict) -> torch.Tensor:
    heads, kv_heads = config["num_attention_heads"], config["num_key_value_heads"]
    return {
        "same": lambda: raw,
        "qkv": lambda: et.hf_qkv_to_megatron(raw, heads, kv_heads, config["head_dim"]),
        "T": lambda: raw.T,
        "expert_T": lambda: raw[expert].T,
        "expert": lambda: raw[expert],
    }[kind]()


def test_registry_maps_every_raw_key_exactly_once(bridge_runtime, default_hf_config, tmp_path):
    """Each raw key transformers saves matches exactly one mapping, and every mapping a key.

    A toy at ``ErgoConfig``'s default depth, so the layer indices have one and two digits.
    """
    if not et.hf_saves_on_this_rank():
        pytest.skip("transformers writes the toy checkpoint on rank 0 only")
    config = et.toy_config_dict(num_hidden_layers=default_hf_config.num_hidden_layers)
    bridge = bridge_runtime.from_hf_config(et.hf_config_from_dict(config))
    registry = bridge._model_bridge.mapping_registry()
    keys = sorted(et.read_checkpoint(et.write_toy_checkpoint(tmp_path, config)))
    hits = {key: set() for key in keys}
    unused = []
    for mapping in registry.get_all_mappings():
        hf_param = mapping.hf_param
        patterns = [hf_param] if isinstance(hf_param, str) else list(hf_param.values())
        matched = [key for key in keys if key in patterns]
        for pattern in (p for p in patterns if "*" in p):
            regex = re.compile(f"^{registry._convert_pattern_to_regex(pattern)}$")
            matched += [key for key in keys if regex.match(key)]
        unused += [] if matched else [mapping.megatron_param]
        # Both expert backends map the same key; fold their names into one.
        name = re.sub(
            r"\.local_experts\.\*\.(linear_fc[12]\.weight)$", r".\1*", mapping.megatron_param
        )
        for key in matched:
            hits[key].add(name)
    missing = [key for key, names in hits.items() if not names]
    duplicated = {key: names for key, names in hits.items() if len(names) > 1}
    assert not (missing or duplicated or unused), (
        missing[:6],
        list(duplicated.items())[:4],
        unused[:6],
    )


def test_registry_maps_both_expert_backends_without_conversion_tasks(toy_hf_config):
    from megatron.bridge.models.ergo import ErgoBridge

    bridge = ErgoBridge()
    bridge.hf_config = toy_hf_config
    registry = bridge.mapping_registry()
    experts = "decoder.layers.3.mlp.experts"
    for name, raw in (("fc1", "up_proj"), ("fc2", "down_proj")):
        for megatron_name in (
            f"{experts}.linear_{name}.weight5",
            f"{experts}.local_experts.5.linear_{name}.weight",
        ):
            mapping = registry.megatron_to_hf_lookup(megatron_name)
            assert mapping is not None and mapping.hf_param == f"layers.1.feed_forward.{raw}"


@pytest.fixture(scope="module")
def fp32_model(toy_bridge, megatron_single_rank):
    return bh.build_model(toy_bridge, dtype=torch.float32)


@pytest.fixture(scope="module")
def bf16_model(toy_bridge, megatron_single_rank):
    return bh.build_model(toy_bridge, dtype=torch.bfloat16)


@et.requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_import_places_every_raw_tensor(request, dtype, toy_tensors, toy_config, toy_hf_config):
    """Every parameter holds its raw tensor's transform; BF16 builds keep FP32 sources in FP32."""
    from megatron.core.transformer.module import Float16Module

    model = request.getfixturevalue("bf16_model" if dtype == torch.bfloat16 else "fp32_model")
    assert isinstance(model[0], Float16Module) == (dtype == torch.bfloat16)
    tensors = {name: t.detach().cpu() for name, t in bh.named_tensors(model).items()}
    table = expected_name_table(
        toy_config["num_hidden_layers"],
        toy_hf_config.num_dense_blocks,
        range(toy_config["num_experts"]),
    )
    errors = sorted(set(dict(bh.unwrap(model).named_parameters())) - {row[0] for row in table})
    for name, raw_key, kind, expert in table:
        raw, actual = toy_tensors[raw_key], tensors.get(name)
        expected = expected_transform(raw, kind, expert, toy_config)
        if actual is None or actual.shape != expected.shape:
            errors.append(f"{name}: {None if actual is None else tuple(actual.shape)}")
        elif dtype == torch.bfloat16 and actual.dtype != raw.dtype:
            errors.append(f"{name}: held in {actual.dtype}, {raw_key} is {raw.dtype}")
        elif not torch.equal(actual.float(), expected.float()):
            errors.append(f"{name}: not the {kind} transform of {raw_key}")
    assert not errors, errors[:20]


@et.requires_cuda
@pytest.mark.parametrize(
    ("source", "build", "warnings"),
    [(torch.float32, torch.bfloat16, 1), (torch.bfloat16, torch.bfloat16, 0)],
    ids=["fp32_source", "bf16_source"],
)
def test_import_warns_once_when_it_rounds_an_fp32_gate_kernel(
    bridge_runtime, megatron_single_rank, toy_checkpoint, tmp_path, caplog, source, build, warnings
):
    from safetensors.torch import save_file

    tensors = {
        key: tensor.to(source) if key.endswith(".gate_kernel") else tensor
        for key, tensor in et.read_checkpoint(toy_checkpoint).items()
    }
    save_file(tensors, str(tmp_path / "model.safetensors"), metadata={"format": "pt"})
    shutil.copy(toy_checkpoint / "config.json", tmp_path)
    bridge = bridge_runtime.from_hf_pretrained(str(tmp_path))
    with caplog.at_level(logging.WARNING, logger="megatron.bridge.models.ergo.ergo_bridge"):
        bh.build_model(bridge, dtype=build)
    messages = [r.getMessage() for r in caplog.records if "gate_kernel" in r.getMessage()]
    assert len(messages) == warnings, messages
    assert all("torch.bfloat16 router weight" in message for message in messages)


@et.requires_cuda
def test_save_hf_pretrained_reproduces_the_source(toy_bridge, bf16_model, toy_checkpoint, tmp_path):
    """HF -> Megatron (BF16) -> HF writes every source tensor bitwise in its source dtype."""
    toy_bridge.save_hf_pretrained(bf16_model, tmp_path, show_progress=False)
    source, exported = et.read_checkpoint(toy_checkpoint), et.read_checkpoint(tmp_path)
    assert exported.keys() == source.keys()
    for key, tensor in source.items():
        et.assert_bitwise_equal(exported[key], tensor, key)
    # The saved config keeps local_attention_window, which ErgoConfig.to_dict() drops.
    source_config = json.loads((Path(toy_checkpoint) / "config.json").read_text())
    saved_config = json.loads((tmp_path / "config.json").read_text())
    kept = ("architectures", "model_type", "local_attention_window", "torch_dtype")
    assert {k: saved_config.get(k) for k in kept} == {k: source_config[k] for k in kept}
    assert "quantization_config" not in saved_config


@et.requires_cuda
def test_export_config_dtype_follows_the_exported_weights(
    bridge_runtime, toy_hf_config, fp32_model, tmp_path
):
    """A config-only export of the FP32 build writes FP32 matrices, and config.json says so."""
    bridge = bridge_runtime.from_hf_config(toy_hf_config)
    bridge.save_hf_pretrained(fp32_model, tmp_path, show_progress=False)
    assert et.read_checkpoint(tmp_path)["layers.0.attention.wqkv.weight"].dtype == torch.float32
    saved = json.loads((tmp_path / "config.json").read_text())
    assert {saved[key] for key in ("dtype", "torch_dtype") if key in saved} == {"float32"}


def test_export_refuses_a_source_directory_without_safetensors_headers(toy_checkpoint, tmp_path):
    from megatron.bridge.models.ergo import ergo_bridge

    readable = ergo_bridge._source_dtypes(SimpleNamespace(model_name_or_path=str(toy_checkpoint)))
    assert readable["layers.0.attention.wqkv.weight"] == torch.bfloat16
    assert readable["layers.0.attention_norm.weight"] == torch.float32
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="holds no safetensors tensors"):
        ergo_bridge._source_dtypes(SimpleNamespace(model_name_or_path=str(tmp_path)))


QKV = "layers.0.attention.wqkv.weight"


def _indexed_checkpoint(path: Path, shards: dict, weight_map: dict) -> Path:
    from safetensors.torch import save_file

    for filename, tensors in shards.items():
        (path / filename).parent.mkdir(parents=True, exist_ok=True)
        save_file(tensors, str(path / filename), metadata={"format": "pt"})
    index = {"metadata": {}, "weight_map": weight_map}
    (path / "model.safetensors.index.json").write_text(json.dumps(index))
    return path


@pytest.mark.parametrize("layout", ["unreferenced_shard", "shard_in_subdirectory"])
def test_source_dtypes_follow_the_checkpoint_index(layout, tmp_path):
    """The dtypes come from the shards the index names, as the state source loads them."""
    from megatron.bridge.hf_pretrained.state import SafeTensorsStateSource
    from megatron.bridge.models.ergo import ergo_bridge

    qkv = torch.full((4, 4), 1.001)
    if layout == "unreferenced_shard":
        shards = {"a.safetensors": {QKV: qkv.bfloat16()}, "stale.safetensors": {QKV: qkv}}
        weight_map = {QKV: "a.safetensors"}
    else:
        shards = {"weights/part.safetensors": {QKV: qkv.bfloat16()}}
        weight_map = {QKV: "weights/part.safetensors"}
    source = SafeTensorsStateSource(_indexed_checkpoint(tmp_path, shards, weight_map))
    assert source.load_tensors([QKV])[QKV].dtype == torch.bfloat16
    hf_pretrained = SimpleNamespace(state=SimpleNamespace(source=source))
    assert ergo_bridge._source_dtypes(hf_pretrained) == {QKV: torch.bfloat16}


def test_export_config_dtype_reads_the_written_index(bridge_runtime, toy_hf_config, tmp_path):
    """The exported config's dtype is the written QKV's, found through the written index."""
    bridge = bridge_runtime.from_hf_config(toy_hf_config)
    qkv = torch.ones(2, 2)
    shards = {"a.safetensors": {QKV: qkv}, "b.safetensors": {QKV: qkv.bfloat16()}}
    _indexed_checkpoint(tmp_path, shards, {QKV: "a.safetensors"})
    (tmp_path / "config.json").write_text(json.dumps({"dtype": "bfloat16"}))
    bridge._model_bridge.postprocess_hf_export_weights(tmp_path)
    assert json.loads((tmp_path / "config.json").read_text())["dtype"] == "float32"


@et.requires_cuda
def test_weight_dtype_is_refused_before_any_weight_is_written(toy_bridge, fp32_model, tmp_path):
    """The export keeps each tensor's source dtype, so it refuses a uniform ``weight_dtype``."""
    refused = r"does not support weight_dtype=torch\.bfloat16"
    with pytest.raises(ValueError, match=refused) as refusal:
        toy_bridge.save_hf_pretrained(
            fp32_model, tmp_path, show_progress=False, weight_dtype=torch.bfloat16
        )
    assert "build_conversion_tasks" in {entry.name for entry in refusal.traceback}
    assert not list(tmp_path.glob("*.safetensors*")), "a refused export must write no weight files"


@et.requires_cuda
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, "megatron"], ids=["bf16", "megatron"])
def test_weight_dtype_is_refused_in_the_task_build_for_export_hf_weights(
    toy_bridge, fp32_model, weight_dtype
):
    refused = rf"Ergo export does not support weight_dtype={re.escape(repr(weight_dtype))}"
    with pytest.raises(ValueError, match=refused) as refusal:
        next(iter(toy_bridge.export_hf_weights(fp32_model, cpu=True, weight_dtype=weight_dtype)))
    assert "build_conversion_tasks" in {entry.name for entry in refusal.traceback}


@et.requires_cuda
def test_weight_dtype_of_a_supplied_task_is_refused(toy_bridge, fp32_model):
    """Supplied tasks skip the task build; their ``weight_dtype`` is refused before streaming."""
    tasks = toy_bridge.get_conversion_tasks(fp32_model)
    tasks[0] = dataclasses.replace(tasks[0], weight_dtype=torch.bfloat16)
    with pytest.raises(ValueError, match=r"does not support weight_dtype=torch\.bfloat16"):
        next(iter(toy_bridge.export_hf_weights(fp32_model, cpu=True, conversion_tasks=tasks)))


def _identity_hook(name, tensor):
    from megatron.bridge.conversion.model_bridge import HFWeightTuple

    return (HFWeightTuple(name, tensor),)


@et.requires_cuda
def test_export_runs_a_generic_export_hook(toy_bridge, bf16_model):
    """An ``export_hook`` that is not ModelOpt's runs, and the source dtypes still apply."""
    tasks = toy_bridge.get_conversion_tasks(bf16_model)
    assert tasks and all(task.export_hook is None for task in tasks)
    hooked = [dataclasses.replace(task, export_hook=_identity_hook) for task in tasks]
    plain = dict(toy_bridge.export_hf_weights(bf16_model, cpu=True, conversion_tasks=tasks))
    exported = dict(toy_bridge.export_hf_weights(bf16_model, cpu=True, conversion_tasks=hooked))
    assert exported.keys() == plain.keys()
    for name, tensor in plain.items():
        et.assert_bitwise_equal(exported[name], tensor, name)


@et.requires_cuda
def test_export_refuses_modelopt_export_hooks(toy_bridge, bf16_model):
    """Tasks from a ModelOpt export plan, as ``export_hf_weights_modelopt`` passes them."""
    from megatron.bridge.conversion import modelopt_utils

    tasks = toy_bridge.get_conversion_tasks(bf16_model)
    hook = modelopt_utils._compose_export_hooks(_identity_hook, lambda outputs: outputs)
    tasks[0] = dataclasses.replace(tasks[0], export_hook=hook)
    with pytest.raises(NotImplementedError, match="ModelOpt quantized export"):
        next(iter(toy_bridge.export_hf_weights(bf16_model, cpu=True, conversion_tasks=tasks)))


@et.requires_cuda
def test_modelopt_checkpoint_export_is_refused_before_anything_is_written(
    toy_bridge, bf16_model, tmp_path
):
    with pytest.raises(NotImplementedError, match="post-processes exported weights"):
        toy_bridge.save_hf_pretrained_modelopt(bf16_model, tmp_path / "out", show_progress=False)
    assert not (tmp_path / "out").exists() or not any((tmp_path / "out").iterdir())


@et.requires_cuda
def test_local_hf_views_name_whole_checkpoint_tensors(toy_bridge, bf16_model, toy_tensors):
    """Each local HF view (M-to-N weight refit) names one checkpoint tensor whole, as at TP 1.

    Grouped and transposed mappings declare no view; nor do the expert-norm rows, because a row of
    the stacked tensor is not a checkpoint tensor. ``iter_local_hf_params`` yields the BF16 views
    bitwise and refuses the FP32 tensors (norms, residual gates, router bias, embedding).
    """
    tasks = [t for t in toy_bridge.get_conversion_tasks(bf16_model) if t.param_weight is not None]
    viewed = []
    for task in tasks:
        specs = task.local_hf_param_specs()
        for spec in specs:
            missing = f"{task.param_name}: {spec.name} is not in the checkpoint"
            assert spec.name in toy_tensors, missing
            shape = spec.selected_shape(task.param_weight.shape)
            assert shape == toy_tensors[spec.name].shape, (task.param_name, spec.name, shape)
        viewed += [task] if specs else []
    assert viewed and not any("linear_fc2_norm" in task.param_name for task in viewed)
    bf16 = [task for task in viewed if task.param_weight.dtype == torch.bfloat16]
    for view in toy_bridge.iter_local_hf_params(bf16):
        assert tuple(view.global_weight_shape) == tuple(toy_tensors[view.name].shape), view.name
        et.assert_bitwise_equal(view.weight.detach().cpu(), toy_tensors[view.name], view.name)
    with pytest.raises(ValueError, match=r"requires unquantized BF16 storage, got torch\.float32"):
        list(toy_bridge.iter_local_hf_params(tasks))


def test_quantized_export_is_refused_when_called(toy_bridge):
    """``export_hf_weights_quant`` has no fused-QKV path and would drop the source dtypes."""
    from megatron.core.models.hybrid.hybrid_model import HybridModel

    model = [HybridModel.__new__(HybridModel)]
    with pytest.raises(NotImplementedError, match="does not support export_hf_weights_quant"):
        toy_bridge.export_hf_weights_quant(
            model, lambda name: True, quant_fn=lambda weight, block: (weight, weight)
        )


@et.requires_cuda
def test_router_bias_stays_fp32_through_export_and_hf_reload(
    toy_bridge, megatron_single_rank, tmp_path
):
    """Router biases 1024 + k/4 collapse in BF16; a BF16 build exports and reloads them in FP32."""
    model = bh.build_model(toy_bridge, dtype=torch.bfloat16)
    biases = {n: t for n, t in bh.named_tensors(model).items() if n.endswith("router.expert_bias")}
    assert biases
    with torch.no_grad():
        for bias in biases.values():
            bias.copy_(1024 + torch.arange(bias.numel(), dtype=torch.float32) / 4)
    toy_bridge.save_hf_pretrained(model, tmp_path, show_progress=False)
    exported = et.read_checkpoint(tmp_path)
    reloaded = et.load_hf_reference(tmp_path, torch.bfloat16)
    hf_tensors = {**dict(reloaded.named_parameters()), **dict(reloaded.named_buffers())}
    for name, bias in biases.items():
        layer = int(re.search(r"layers\.(\d+)\.", name)[1]) // 2  # HF layer i is positions 2i, 2i+1
        for tensor in (
            exported[f"layers.{layer}.feed_forward.router_bias"],
            hf_tensors[f"model.layers.{layer}.mlp.gate.e_score_correction_bias"],
        ):
            assert tensor.dtype == torch.float32, (name, tensor.dtype)
            et.assert_bitwise_equal(tensor.detach().cpu(), bias.detach().cpu(), name)


# Megatron layouts the source's periodic raw keys cannot express (attention at 2i, FFN at 2i + 1).
def _full_attention_on_layer_1(model_config):
    model_config.transformer.window_attn_skip_freq[2] = 0
    model_config.transformer.no_rope_freq[2] = 1


def _dense_layer_after_sparse(model_config):
    pattern = list(model_config.hybrid_layer_pattern)
    pattern[2 * 4 + 1] = "-"
    model_config.hybrid_layer_pattern = "".join(pattern)


def _rope_on_full_attention(model_config):
    model_config.transformer.no_rope_freq = [0] * len(model_config.transformer.no_rope_freq)


def _no_window_and_rope_everywhere(model_config):
    model_config.transformer.window_size = None  # every layer is full attention
    _rope_on_full_attention(model_config)


# case -> (the config key the layout changes, the change)
NON_PERIODIC_LAYOUTS = {
    "layer_types": ("layer_types", _full_attention_on_layer_1),
    "mlp_layer_types": ("mlp_layer_types", _dense_layer_after_sparse),
    "rope_parameters": ("rope_parameters", _rope_on_full_attention),
    "no_window": ("layer_types", _no_window_and_rope_everywhere),
}


def _export_config(bridge_runtime, model_config, reference: dict, monkeypatch, tmp_path) -> dict:
    """The config.json that save_hf_pretrained writes for a Megatron checkpoint of
    ``model_config`` against ``reference``, without building a model."""
    from megatron.bridge.conversion import checkpoint

    (tmp_path / "reference").mkdir()
    (tmp_path / "reference" / "config.json").write_text(json.dumps(reference))
    # from_auto_config reads only the run config of the Megatron checkpoint, not its weights.
    (tmp_path / "megatron").mkdir()
    (tmp_path / "megatron" / "run_config.yaml").touch()
    monkeypatch.setattr(checkpoint, "resolve_checkpoint_path", Path)
    monkeypatch.setattr(
        checkpoint, "load_model_config", lambda path: (copy.deepcopy(model_config), None)
    )
    export_bridge = bridge_runtime.from_auto_config(
        str(tmp_path / "megatron"), str(tmp_path / "reference")
    )
    export_bridge._save_hf_artifacts(tmp_path / "out", None)  # save_hf_pretrained without weights
    return json.loads((tmp_path / "out" / "config.json").read_text())


@pytest.mark.parametrize("case", sorted(NON_PERIODIC_LAYOUTS))
def test_export_keeps_a_layout_the_source_keys_cannot_express(
    case, bridge_runtime, toy_bridge, toy_checkpoint, monkeypatch, tmp_path
):
    """Sliding and full attention share weight shapes, so a reverted layout would load silently."""
    from transformers import AutoConfig

    key, change = NON_PERIODIC_LAYOUTS[case]
    reference = json.loads((Path(toy_checkpoint) / "config.json").read_text())
    model_config = copy.deepcopy(toy_bridge.get_model_config())
    change(model_config)
    expected = toy_bridge._model_bridge.megatron_to_hf_config(model_config)[key]
    assert expected != getattr(AutoConfig.from_pretrained(str(toy_checkpoint)), key), case
    _export_config(bridge_runtime, model_config, reference, monkeypatch, tmp_path)
    assert getattr(AutoConfig.from_pretrained(str(tmp_path / "out")), key) == expected


@pytest.mark.parametrize("spelling", [None, "local_attention_window", "sliding_window"])
def test_export_writes_the_window_whatever_the_reference_spells(
    spelling, bridge_runtime, toy_bridge, toy_checkpoint, monkeypatch, tmp_path
):
    """The exported config reloads the model's window of 10 for each reference spelling.

    The reference either omits the window, which transformers then reads as its default, or
    sets 4 under one of its two keys.
    """
    from transformers import AutoConfig

    reference = json.loads((Path(toy_checkpoint) / "config.json").read_text())
    reference.pop("local_attention_window")
    if spelling is not None:
        reference[spelling] = 4
    model_config = copy.deepcopy(toy_bridge.get_model_config())
    model_config.transformer.window_size = (9, 0)
    exported = _export_config(bridge_runtime, model_config, reference, monkeypatch, tmp_path)
    assert AutoConfig.from_pretrained(str(tmp_path / "out")).sliding_window == 10
    added = {"sliding_window"} if spelling is None else set()
    assert exported.keys() == reference.keys() | added


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        # Full attention everywhere, but RoPE only on the toy's sliding layers.
        ({"window_size": None}, r"full_attention layers mix RoPE and NoPE"),
        ({"window_size": (3, 2)}, r"look back only, got window_size=\(3, 2\)"),
    ],
    ids=["no_window_mixed_rope", "two_sided_window"],
)
def test_export_refuses_a_window_ergo_cannot_express(toy_bridge, fields, message):
    model_config = copy.deepcopy(toy_bridge.get_model_config())
    for name, value in fields.items():
        setattr(model_config.transformer, name, value)
    with pytest.raises(ValueError, match=message):
        toy_bridge._model_bridge.megatron_to_hf_config(model_config)


# window_attn_skip_freq as Megatron-Core also takes it: None (every layer slides) or an int
# period; the HF layers with full attention (and NoPE). Megatron layer 7 is HF layer 3's attention.
WINDOW_FREQ_FORMS = {"none": (None, set()), "every_7th": (7, {3})}


@pytest.mark.parametrize("form", sorted(WINDOW_FREQ_FORMS))
def test_export_reads_every_window_attn_skip_freq_form(toy_bridge, form):
    window_attn_skip_freq, full = WINDOW_FREQ_FORMS[form]
    model_config = copy.deepcopy(toy_bridge.get_model_config())
    model_config.transformer.window_attn_skip_freq = window_attn_skip_freq
    model_config.transformer.no_rope_freq = [int(i // 2 in full and i % 2 == 0) for i in range(16)]
    exported = toy_bridge._model_bridge.megatron_to_hf_config(model_config)
    kinds = ["full_attention" if i in full else "sliding_attention" for i in range(8)]
    assert exported["layer_types"] == kinds


# kind -> whether the source is refused: a quantization_config, the routed experts' block
# scales, or neither (the checkpoint always holds an unrelated FP32 tensor named like a scale).
QUANTIZED_SOURCES = {
    "mxfp4_missing_scales": True,
    "mxfp8_config": True,
    "expert_scales": True,
    "unrelated_scale": False,
}


@pytest.mark.parametrize("kind", sorted(QUANTIZED_SOURCES))
def test_quantized_source_is_refused(kind, bridge_runtime, toy_checkpoint, tmp_path):
    from safetensors.torch import save_file

    config = json.loads((Path(toy_checkpoint) / "config.json").read_text())
    tensors = et.read_checkpoint(toy_checkpoint)
    if kind == "mxfp4_missing_scales":
        config["quantization_config"] = {"quant_method": "mxfp4"}
    elif kind == "mxfp8_config":
        config["quantization_config"] = {"quant_method": "mxfp8"}
    elif kind == "expert_scales":
        for key in [
            k for k in tensors if k.endswith(("feed_forward.up_proj", "feed_forward.down_proj"))
        ]:
            tensors[f"{key}_scale"] = torch.ones(1, dtype=torch.uint8)
    tensors["other.auxiliary_scale"] = torch.ones(1)
    save_file(tensors, str(tmp_path / "model.safetensors"), metadata={"format": "pt"})
    (tmp_path / "config.json").write_text(json.dumps(config))
    bridge = bridge_runtime.from_hf_pretrained(str(tmp_path))
    if QUANTIZED_SOURCES[kind]:
        with pytest.raises(ValueError, match=r"quantiz"):
            bridge.get_model_config()
    else:
        bridge.get_model_config()


def test_export_against_a_quantized_reference_drops_its_quantization_config(
    bridge_runtime, toy_bridge, toy_checkpoint, monkeypatch, tmp_path
):
    """Exported against a quantized reference, a Megatron checkpoint gets unquantized weights.

    The model is the reference's, so the export keeps exactly the reference's other keys.
    """
    reference = json.loads((Path(toy_checkpoint) / "config.json").read_text())
    reference["quantization_config"] = {"quant_method": "mxfp8"}
    model_config = toy_bridge.get_model_config()
    exported = _export_config(bridge_runtime, model_config, reference, monkeypatch, tmp_path)
    assert exported.keys() == reference.keys() - {"quantization_config"}


@pytest.mark.parametrize("blocked", [False, True])
def test_mxfp4_expert_import(bridge_runtime, blocked):
    """Select the global expert and decode low nibble first, with one exponent per 32 values."""
    config = et.hf_config_from_dict(
        et.toy_config_dict(
            hidden_size=64,
            head_dim=16,
            moe_intermediate_size=32,
            quantization_config={"quant_method": "mxfp4"},
        )
    )
    bridge = bridge_runtime.from_hf_config(config)._model_bridge
    registry = bridge.mapping_registry()
    key = "layers.1.feed_forward.up_proj"
    codes = torch.zeros(8, 32, 2, 16, dtype=torch.uint8)
    codes[5].fill_(0xC2)  # +1, -2
    scales = torch.full((8, 32, 2), 127, dtype=torch.uint8)
    scales[5, :, 1] = 128
    source = {key: codes if blocked else codes.flatten(-2), key + "_scale": scales}
    assert bridge.get_hf_import_param_names(key, source.keys()) == (key, key + "_scale")
    weights = bridge._load_hf_weights(key, source)
    mapping = registry.megatron_to_hf_lookup("decoder.layers.3.mlp.experts.linear_fc1.weight5")
    module = SimpleNamespace(config=SimpleNamespace(num_moe_experts=8))
    result = mapping.hf_to_megatron(weights, module)
    expected = torch.tensor([1, -2] * 16 + [2, -4] * 16, dtype=torch.bfloat16)
    torch.testing.assert_close(result, expected.expand(32, 64), atol=0, rtol=0)
    with pytest.raises(ValueError, match="Invalid MXFP4"):
        mapping.hf_to_megatron({**weights, "scale": scales[:, :, :1]}, module)


@pytest.mark.parametrize(
    "parameter,shape",
    [
        ("linear_fc1.weight5", (16, 32)),
        ("local_experts.5.linear_fc2.weight", (32, 16)),
        ("linear_fc2_norm.weight5", (32,)),
    ],
)
def test_expert_layout_round_trip(toy_bridge, parameter, shape):
    """Matrices transpose once in each direction, while norm vectors stay in place."""
    registry = toy_bridge._model_bridge.mapping_registry()
    mapping = registry.megatron_to_hf_lookup(f"decoder.layers.3.mlp.experts.{parameter}")
    bank = torch.arange(8 * torch.Size(shape).numel()).reshape(8, *shape).bfloat16()
    module = SimpleNamespace(config=SimpleNamespace(num_moe_experts=8))
    local = mapping.hf_to_megatron(bank, module)
    expected = bank[5].T if len(shape) == 2 else bank[5]
    torch.testing.assert_close(local, expected)
    exported = mapping.megatron_to_hf(local, module)
    torch.testing.assert_close(exported[mapping.hf_param], bank[5])
