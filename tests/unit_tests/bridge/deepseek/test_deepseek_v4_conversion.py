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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/tests/functional_tests/test_groups/models/deepseek/test_deepseek_v4_conversion.py
# Source license: Apache-2.0.

"""Toy DeepSeek-V4 checkpoints in the released format, converted through Megatron-LM's Hybrid builder."""

import json
import math
import re
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import DeepseekV4Config, DeepseekV4ForCausalLM

from megatron.bridge.conversion import quantization_utils
from megatron.bridge.hf_pretrained.state import SafeTensorsStateSource
from megatron.bridge.models import AutoBridge
from megatron.bridge.models.deepseek.deepseek_v4.deepseek_v4_bridge import DeepSeekV4Bridge
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.test_utilities import Utils

# The smallest shapes that keep DeepSeek-V4's structure: window (W), CSA (C) and HCA (H) attention,
# two hash-routed MoE layers, one MTP depth, and a vocabulary divisible by the bridge's 1280 padding.
_TOY_HF_CONFIG = {
    "architectures": ["DeepseekV4ForCausalLM"],
    "hidden_size": 1024,
    "head_dim": 256,
    "qk_rope_head_dim": 32,
    "max_position_embeddings": 65536,
    "moe_intermediate_size": 512,
    "n_routed_experts": 8,
    "n_shared_experts": 1,
    "num_attention_heads": 16,
    "num_experts_per_tok": 4,
    "num_hidden_layers": 4,
    "num_key_value_heads": 1,
    "num_nextn_predict_layers": 1,
    "q_lora_rank": 256,
    "o_lora_rank": 256,
    "o_groups": 4,
    "compress_ratios": [0, 4, 128, 4, 0],
    "num_hash_layers": 2,
    "sliding_window": 64,
    "index_n_heads": 4,
    "index_head_dim": 32,
    "index_topk": 32,
    "hc_mult": 4,
    "hc_sinkhorn_iters": 4,
    "norm_topk_prob": True,
    "scoring_func": "sqrtsoftplus",
    "routed_scaling_factor": 1.5,
    "swiglu_limit": 10.0,
    "rope_theta": 10000,
    "compress_rope_theta": 160000,
    "rope_scaling": {
        "type": "yarn",
        "factor": 16,
        "original_max_position_embeddings": 4096,
        "beta_fast": 32,
        "beta_slow": 1,
    },
    "vocab_size": 12800,
    "rms_norm_eps": 1e-6,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
}

# The released checkpoint's quantization config.
_FP8_QUANTIZATION_CONFIG = {
    "activation_scheme": "dynamic",
    "fmt": "e4m3",
    "quant_method": "fp8",
    "scale_fmt": "ue8m0",
    "weight_block_size": [128, 128],
}

# Native Transformers names -> released checkpoint names inside one decoder layer.
_LAYER_RENAMES = {
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "self_attn.q_a_proj.weight": "attn.wq_a.weight",
    "self_attn.q_a_norm.weight": "attn.q_norm.weight",
    "self_attn.q_b_proj.weight": "attn.wq_b.weight",
    "self_attn.kv_proj.weight": "attn.wkv.weight",
    "self_attn.kv_norm.weight": "attn.kv_norm.weight",
    "self_attn.o_a_proj.weight": "attn.wo_a.weight",
    "self_attn.o_b_proj.weight": "attn.wo_b.weight",
    "self_attn.sinks": "attn.attn_sink",
    "self_attn.compressor.kv_proj.weight": "attn.compressor.wkv.weight",
    "self_attn.compressor.gate_proj.weight": "attn.compressor.wgate.weight",
    "self_attn.compressor.position_bias": "attn.compressor.ape",
    "self_attn.compressor.kv_norm.weight": "attn.compressor.norm.weight",
    "self_attn.compressor.indexer.q_b_proj.weight": "attn.indexer.wq_b.weight",
    # Released checkpoints keep the indexer score projection outside `scorer`.
    "self_attn.compressor.indexer.scorer.weights_proj.weight": "attn.indexer.weights_proj.weight",
    "self_attn.compressor.indexer.kv_proj.weight": "attn.indexer.compressor.wkv.weight",
    "self_attn.compressor.indexer.gate_proj.weight": "attn.indexer.compressor.wgate.weight",
    "self_attn.compressor.indexer.position_bias": "attn.indexer.compressor.ape",
    "self_attn.compressor.indexer.kv_norm.weight": "attn.indexer.compressor.norm.weight",
    "mlp.gate.weight": "ffn.gate.weight",
    "mlp.gate.e_score_correction_bias": "ffn.gate.bias",
    "mlp.gate.tid2eid": "ffn.gate.tid2eid",
    "mlp.shared_experts.gate_proj.weight": "ffn.shared_experts.w1.weight",
    "mlp.shared_experts.up_proj.weight": "ffn.shared_experts.w3.weight",
    "mlp.shared_experts.down_proj.weight": "ffn.shared_experts.w2.weight",
    "attn_hc.fn": "hc_attn_fn",
    "attn_hc.base": "hc_attn_base",
    "attn_hc.scale": "hc_attn_scale",
    "ffn_hc.fn": "hc_ffn_fn",
    "ffn_hc.base": "hc_ffn_base",
    "ffn_hc.scale": "hc_ffn_scale",
}

# Tensors the released checkpoint stores in FP32; the other floating tensors are BF16.
_FP32_SUFFIXES = (
    "attn_sink",
    "hc_attn_fn",
    "hc_attn_base",
    "hc_attn_scale",
    "hc_ffn_fn",
    "hc_ffn_base",
    "hc_ffn_scale",
    "hc_head_fn",
    "hc_head_base",
    "hc_head_scale",
    ".ape",
    ".gate.bias",
)

# Weights the released checkpoint stores as FP8 with 128x128 block scales.
_FP8_SUFFIXES = (
    ".attn.wq_a.weight",
    ".attn.wq_b.weight",
    ".attn.wkv.weight",
    ".attn.wo_a.weight",
    ".attn.wo_b.weight",
    ".attn.indexer.wq_b.weight",
    ".shared_experts.w1.weight",
    ".shared_experts.w2.weight",
    ".shared_experts.w3.weight",
    ".e_proj.weight",
    ".h_proj.weight",
)

# Routed experts, which the released checkpoint packs as MXFP4 with one scale per 32 columns.
_MXFP4_PATTERN = re.compile(r"\.ffn\.experts\.\d+\.w[123]\.weight$")


def _toy_hf_config(**overrides) -> DeepseekV4Config:
    config = DeepseekV4Config(**{**_TOY_HF_CONFIG, **overrides})
    config.architectures = ["DeepseekV4ForCausalLM"]
    return config


def _released_state(config: DeepseekV4Config) -> dict[str, torch.Tensor]:
    """Random weights with the released checkpoint's names, shapes and dtypes.

    Transformers' native model supplies the shapes. It has no MTP layer, so the MTP depth reuses the
    window-attention shapes of layer 0 and the learned-routing MoE shapes of the last layer, as the
    released ``mtp.0`` block does. Every tensor gets its own random values, so a mapping that pairs
    two tensors of the same shape changes the exported values.
    """
    torch.manual_seed(1234)
    native = DeepseekV4ForCausalLM(config).state_dict()
    state = {
        "embed.weight": native["model.embed_tokens.weight"],
        "head.weight": native["lm_head.weight"],
        "norm.weight": native["model.norm.weight"],
    }
    for part in ("fn", "base", "scale"):
        state[f"hc_head_{part}"] = native[f"model.hc_head.hc_{part}"]
    for layer in range(config.num_hidden_layers):
        native_prefix = f"model.layers.{layer}"
        for native_name, released_name in _LAYER_RENAMES.items():
            if f"{native_prefix}.{native_name}" in native:
                state[f"layers.{layer}.{released_name}"] = native[f"{native_prefix}.{native_name}"]
        gate, up = native[f"{native_prefix}.mlp.experts.gate_up_proj"].chunk(2, dim=1)
        down = native[f"{native_prefix}.mlp.experts.down_proj"]
        for expert in range(gate.shape[0]):
            state[f"layers.{layer}.ffn.experts.{expert}.w1.weight"] = gate[expert]
            state[f"layers.{layer}.ffn.experts.{expert}.w3.weight"] = up[expert]
            state[f"layers.{layer}.ffn.experts.{expert}.w2.weight"] = down[expert]

    attention_source = "layers.0."
    moe_source = f"layers.{config.num_hidden_layers - 1}."
    for name in list(state):
        if name.startswith(attention_source) and name[len(attention_source) :].startswith(
            ("attn", "hc_attn")
        ):
            state["mtp.0." + name[len(attention_source) :]] = state[name]
        if name.startswith(moe_source) and name[len(moe_source) :].startswith(("ffn", "hc_ffn")):
            state["mtp.0." + name[len(moe_source) :]] = state[name]
    hidden = config.hidden_size
    for name in ("enorm", "hnorm", "norm"):
        state[f"mtp.0.{name}.weight"] = state["norm.weight"]
    for name in ("e_proj", "h_proj"):
        state[f"mtp.0.{name}.weight"] = torch.empty(hidden, hidden)
    for part in ("fn", "base", "scale"):
        state[f"mtp.0.hc_head_{part}"] = state[f"hc_head_{part}"]

    generator = torch.Generator().manual_seed(4321)
    for name, tensor in state.items():
        if not tensor.is_floating_point():
            # Hash routing reads each token's experts from this table.
            ranks = torch.rand(tensor.shape[0], config.n_routed_experts, generator=generator)
            state[name] = ranks.argsort(dim=1)[:, : tensor.shape[1]].to(tensor.dtype).contiguous()
            continue
        values = torch.randn(tensor.shape, generator=generator) * 0.05
        if name.endswith("norm.weight"):
            values += 1.0
        dtype = torch.float32 if name.endswith(_FP32_SUFFIXES) else torch.bfloat16
        state[name] = values.to(dtype).contiguous()
    return state


def _quantize(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Store weights like the released checkpoint: FP8 or packed MXFP4 codes with E8M0 scales."""
    quantized = dict(state)
    for name, weight in state.items():
        rows, columns = weight.shape if weight.ndim == 2 else (0, 0)
        if name.endswith(_FP8_SUFFIXES):
            template = torch.ones(math.ceil(rows / 128), math.ceil(columns / 128))
            codes, scale = quantization_utils.quantize_fp8_e4m3fn_like_scale(
                weight, template.to(torch.float8_e8m0fnu), name=name
            )
        elif _MXFP4_PATTERN.search(name):
            template = torch.ones(rows, columns // quantization_utils.MXFP4_BLOCK_SIZE)
            codes, scale = quantization_utils.quantize_mxfp4_e2m1_like_scale(
                weight, template.to(torch.float8_e8m0fnu), name=name
            )
        else:
            continue
        quantized[name] = codes
        quantized[name.removesuffix(".weight") + ".scale"] = scale
    return quantized


def _toy_checkpoint(
    directory,
    *,
    quantized: bool,
    drop_suffixes: tuple[str, ...] = (),
    second_shard: str | None = None,
):
    """Save a released-format toy checkpoint and return the path.

    Saving needs no Transformers model, so every rank could write it; tests still let rank 0 write
    one shared copy. ``drop_suffixes`` leaves out the tensors whose names end with them. With
    ``second_shard``, the output head goes to a shard of that name and an index lists both shards.
    """
    config = _toy_hf_config()
    state = _released_state(config)
    if quantized:
        state = _quantize(state)
        config.quantization_config = dict(_FP8_QUANTIZATION_CONFIG)
    state = {name: tensor for name, tensor in state.items() if not name.endswith(drop_suffixes)}
    checkpoint = directory / "checkpoint"
    config.save_pretrained(checkpoint)
    if second_shard is None:
        save_file(state, checkpoint / "model.safetensors")
        return checkpoint
    first_shard = "model-00001-of-00002.safetensors"
    shards = {first_shard: {}, second_shard: {}}
    for name, tensor in state.items():
        shards[second_shard if name == "head.weight" else first_shard][name] = tensor
    weight_map = {}
    for filename, tensors in shards.items():
        save_file(tensors, checkpoint / filename)
        weight_map.update(dict.fromkeys(tensors, filename))
    index = {"metadata": {}, "weight_map": weight_map}
    (checkpoint / "model.safetensors.index.json").write_text(json.dumps(index))
    return checkpoint


def _hf_router_bias_key(megatron_name: str) -> str:
    """The released checkpoint's name for a Megatron router expert-bias buffer."""
    mtp = re.match(r"mtp\.layers\.(\d+)\.", megatron_name)
    if mtp:
        return f"mtp.{mtp.group(1)}.ffn.gate.bias"
    # Logical layer i is an attention layer at hybrid position 2i and its MoE layer at 2i + 1.
    layer = int(re.match(r"decoder\.layers\.(\d+)\.", megatron_name).group(1))
    return f"layers.{(layer - 1) // 2}.ffn.gate.bias"


def _train_router_biases(models) -> dict[str, torch.Tensor]:
    """Give every learned router a nonzero expert bias, as training does; keyed by released name."""
    generator = torch.Generator().manual_seed(7)
    trained = {}
    for model in models:
        for name, buffer in model.named_buffers():
            if name.endswith("router.expert_bias"):
                # Multiples of 1/8 in [-1, 1], which BF16 stores exactly.
                values = torch.randint(-8, 9, buffer.shape, generator=generator).float() / 8
                buffer.copy_(values)
                trained[_hf_router_bias_key(name)] = values
    return trained


def _dequantized(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The weights a quantized state stores, without its scale tensors."""
    return {
        name: quantization_utils.maybe_dequantize_hf_quantized_weight(name, state)
        for name in state
        if not name.endswith(".scale")
    }


def _mapping_registry(config: DeepseekV4Config, source_keys: list[str]):
    """The bridge's mapping registry for a source checkpoint with these keys."""
    bridge = DeepSeekV4Bridge()
    bridge.hf_config = config
    # The registry names the indexer score projection the way the source checkpoint does.
    source = SimpleNamespace(get_all_keys=lambda: source_keys)
    bridge.hf_pretrained = SimpleNamespace(state=SimpleNamespace(source=source))
    return bridge.mapping_registry()


class TestDeepSeekV4CheckpointCoverage:
    """Every tensor of a released-format checkpoint maps to a Megatron parameter."""

    def test_every_source_tensor_has_a_mapping(self):
        config = _toy_hf_config()
        source_keys = list(_quantize(_released_state(config)))
        registry = _mapping_registry(config, source_keys)

        # Import consumes the scales while it dequantizes their weights.
        unmapped = [
            key
            for key in source_keys
            if not key.endswith(".scale") and registry.hf_to_megatron_lookup(key) is None
        ]

        assert unmapped == []
        assert "mtp.0.e_proj.scale" in source_keys
        assert "layers.0.ffn.gate.tid2eid" in source_keys
        assert "layers.0.ffn.gate.bias" not in source_keys
        assert "layers.3.attn.indexer.weights_proj.weight" in source_keys

    def test_quantized_toy_dequantizes_to_its_bf16_values(self):
        state = _released_state(_toy_hf_config())
        quantized = _quantize(state)

        restored = _dequantized(quantized)

        assert restored.keys() == state.keys()
        assert quantized["layers.0.attn.wq_a.weight"].dtype == torch.float8_e4m3fn
        assert quantized["layers.0.ffn.experts.0.w1.weight"].dtype == torch.int8
        assert quantized["layers.0.ffn.experts.0.w1.scale"].dtype == torch.float8_e8m0fnu
        for name, tensor in restored.items():
            if name.endswith(_FP8_SUFFIXES) or _MXFP4_PATTERN.search(name):
                assert tensor.dtype == torch.bfloat16, name
                # Quantization rounds the values; the conversion must then keep them exactly.
                error = (tensor.float() - state[name].float()).norm() / state[name].float().norm()
                assert error < 0.2, name
            else:
                assert tensor is quantized[name], name


@pytest.mark.parametrize("distributed_save", [False, True], ids=["rank0-save", "distributed-save"])
def test_trained_router_bias_loads_in_transformers_from_a_single_file_export(
    tmp_path, monkeypatch, distributed_save
):
    """Transformers loads model.safetensors whenever it exists, so the export must not keep one."""
    # The writer saves from rank 0 only; run it as one process under a distributed launch too.
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    config = _toy_hf_config()
    state = _released_state(config)
    source_state = {
        name: tensor for name, tensor in state.items() if not name.endswith(".ffn.gate.bias")
    }
    source = tmp_path / "source"
    config.save_pretrained(source)
    save_file(source_state, source / "model.safetensors")
    # A different bias per router, in multiples of 1/8 that every export dtype stores exactly.
    biases = sorted(name for name in state if name.endswith(".ffn.gate.bias"))
    trained = {
        name: (torch.arange(config.n_routed_experts, dtype=torch.float32) - 2 - index) / 8
        for index, name in enumerate(biases)
    }
    export = tmp_path / "export"

    registry = _mapping_registry(config, list(source_state))
    SafeTensorsStateSource(source).save_generator(
        iter({**source_state, **trained}.items()),
        export,
        distributed_save=distributed_save,
        export_if_missing_from_source=registry.exports_if_missing_from_source,
    )
    config.save_pretrained(export)
    model, info = DeepseekV4ForCausalLM.from_pretrained(export, output_loading_info=True)

    assert [key for key in info["missing_keys"] if "e_score_correction_bias" in key] == []
    scores = torch.rand(64, config.n_routed_experts, generator=torch.Generator().manual_seed(0))
    for layer in (2, 3):
        bias = trained[f"layers.{layer}.ffn.gate.bias"]
        loaded = model.model.layers[layer].mlp.gate.e_score_correction_bias.float()
        assert torch.equal(loaded, bias), layer
        selected = torch.topk(scores + bias, config.num_experts_per_tok).indices
        assert torch.equal(
            torch.topk(scores + loaded, config.num_experts_per_tok).indices, selected
        ), layer
    assert not (export / "model.safetensors").exists()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Builds a Megatron model on GPU.")
class TestDeepSeekV4WeightRoundTrip:
    """HF -> Megatron -> HF weight round trips through Megatron-LM's Hybrid builder.

    The model is built like the conversion CLI builds it, without the BF16 module wrapper, so FP32
    source tensors keep their precision. It uses the all-to-all token dispatcher: the bridge's
    HybridEP default needs DeepEP, which not every CI image installs, and the dispatcher does not
    change the weights.
    """

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @staticmethod
    def _import(directory):
        bridge = AutoBridge.from_hf_pretrained(directory / "checkpoint")
        model_config = bridge.get_model_config()
        model_config.moe_token_dispatcher_type = "alltoall"
        models = bridge.get_model(model_config, wrap_with_ddp=False, mixed_precision_wrapper=None)
        return bridge, models

    @staticmethod
    def _export(bridge, models, weight_dtype="source"):
        return dict(
            bridge.export_hf_weights(
                models, cpu=True, show_progress=False, weight_dtype=weight_dtype
            )
        )

    @staticmethod
    def _assert_same(exported, expected):
        assert set(exported) == set(expected)
        for name, tensor in exported.items():
            if name.endswith(".tid2eid"):
                # Megatron Core keeps the hash table in int32; the released checkpoint stores int64.
                assert not tensor.is_floating_point(), name
                assert torch.equal(tensor.to(expected[name].dtype), expected[name]), name
                continue
            assert tensor.dtype == expected[name].dtype, name
            torch.testing.assert_close(tensor, expected[name], rtol=0, atol=0, msg=name)

    def test_bf16_checkpoint_round_trips_exactly(self, tmp_path_dist_ckpt):
        # Rank 0 writes one shared checkpoint for every rank to read.
        with TempNamedDir(tmp_path_dist_ckpt / "deepseek_v4_bf16_round_trip") as directory:
            if torch.distributed.get_rank() == 0:
                _toy_checkpoint(directory, quantized=False)
            torch.distributed.barrier()
            source = load_file(directory / "checkpoint" / "model.safetensors")
            exported = self._export(*self._import(directory))

        self._assert_same(exported, source)

    @pytest.mark.parametrize(
        ("quantized", "weight_dtype", "strict", "distributed_save", "second_shard"),
        [
            (False, None, True, False, None),
            (True, torch.bfloat16, False, False, None),
            (False, None, True, True, None),
            # A checkpoint saved with an extra shard already has one with that name.
            (False, None, True, True, "model-extra-keys.safetensors"),
        ],
        ids=[
            "default-strict",
            "bf16-not-strict",
            "default-strict-distributed-save",
            "source-shard-named-like-the-extra-shard",
        ],
    )
    def test_trained_router_bias_absent_from_source_is_saved(
        self, tmp_path_dist_ckpt, quantized, weight_dtype, strict, distributed_save, second_shard
    ):
        """Import gives routers a zero bias when the source has none; saving keeps trained ones."""
        name = "deepseek_v4_trained_router_bias_" + ("quantized" if quantized else "bf16")
        name += "_distributed_save" if distributed_save else ""
        name += "_sharded" if second_shard else ""
        with TempNamedDir(tmp_path_dist_ckpt / name) as directory:
            if torch.distributed.get_rank() == 0:
                _toy_checkpoint(
                    directory,
                    quantized=quantized,
                    drop_suffixes=(".ffn.gate.bias",),
                    second_shard=second_shard,
                )
            torch.distributed.barrier()
            bridge, models = self._import(directory)
            trained = _train_router_biases(models)
            export = directory / "export"
            bridge.save_hf_weights(
                models,
                export,
                show_progress=False,
                strict=strict,
                distributed_save=distributed_save,
                weight_dtype=weight_dtype,
            )
            weight_map = json.loads((export / "model.safetensors.index.json").read_text())[
                "weight_map"
            ]
            saved = {
                key: load_file(export / filename)[key]
                for key, filename in weight_map.items()
                if key.endswith(".ffn.gate.bias")
            }
            # Transformers loads model.safetensors whenever it exists and then ignores the index.
            exported_files = sorted(path.name for path in export.glob("*.safetensors"))
            if torch.distributed.get_rank() == 0:
                _toy_hf_config().save_pretrained(export)
            torch.distributed.barrier()
            hf_model = DeepseekV4ForCausalLM.from_pretrained(export)
            loaded = {
                f"layers.{layer}.ffn.gate.bias": hf_model.model.layers[
                    layer
                ].mlp.gate.e_score_correction_bias.float()
                for layer in (2, 3)
            }

        for key, bias in loaded.items():
            assert torch.equal(bias, trained[key]), key
        assert "model.safetensors" not in exported_files
        if second_shard is not None:
            # The source's shard keeps its name and tensor; the biases go to a numbered shard.
            assert weight_map["head.weight"] == second_shard
            assert {weight_map[key] for key in trained} == {"model-extra-keys-1.safetensors"}
        # Layers 2 and 3 and the MTP layer route by learned scores; the hash layers have no bias.
        assert set(trained) == {
            "layers.2.ffn.gate.bias",
            "layers.3.ffn.gate.bias",
            "mtp.0.ffn.gate.bias",
        }
        assert saved.keys() == trained.keys()
        scores = torch.rand(
            64, _TOY_HF_CONFIG["n_routed_experts"], generator=torch.Generator().manual_seed(0)
        )
        top_k = _TOY_HF_CONFIG["num_experts_per_tok"]
        for key, bias in trained.items():
            assert torch.equal(saved[key].float(), bias), key
            selected = torch.topk(scores + bias, top_k).indices
            assert torch.equal(
                torch.topk(scores + saved[key].float(), top_k).indices, selected
            ), key

    def test_quantized_checkpoint_round_trips_exactly(self, tmp_path_dist_ckpt):
        with TempNamedDir(tmp_path_dist_ckpt / "deepseek_v4_quantized_round_trip") as directory:
            if torch.distributed.get_rank() == 0:
                _toy_checkpoint(directory, quantized=True)
            torch.distributed.barrier()
            source = load_file(directory / "checkpoint" / "model.safetensors")
            bridge, models = self._import(directory)
            requantized = self._export(bridge, models)
            plain = self._export(bridge, models, weight_dtype=torch.bfloat16)

        # The default export restores the source's FP8/MXFP4 codes and E8M0 scales. Requantizing can
        # pick a smaller power-of-two scale for a block, so compare the values the codes store.
        assert {k: v.dtype for k, v in requantized.items()} == {
            k: v.dtype for k, v in source.items()
        }
        for name, scale in source.items():
            if name.endswith(".scale"):
                weight = name.removesuffix(".scale") + ".weight"
                assert requantized[weight].dtype == source[weight].dtype, weight
                assert requantized[name].dtype == scale.dtype, name
                assert requantized[name].shape == scale.shape, name
        self._assert_same(_dequantized(requantized), _dequantized(source))

        # A plain-dtype export writes the dequantized weights and drops the scales.
        expected_plain = {
            name: tensor.to(torch.bfloat16) if tensor.is_floating_point() else tensor
            for name, tensor in _dequantized(source).items()
        }
        self._assert_same(plain, expected_plain)
