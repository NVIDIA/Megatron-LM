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

"""Quantized HF export of Megatron models matches ModelOpt's HF-side export of the same model.

Both sides quantize one tiny HF checkpoint with the same recipe: weight ranges come from max
calibration of the weights, and every input and KV-cache range is pinned to a value of its HF layer
and of the activation it reads, so both exports describe the same quantized model bit for bit.
"""

import json
import os
import re
import subprocess
import sys
import traceback
from collections.abc import Callable, Iterator
from copy import deepcopy
from pathlib import Path
from typing import NamedTuple

import pytest
import torch

mtq = pytest.importorskip("modelopt.torch.quantization")
pytest.importorskip("modelopt.torch.export")
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Collectives run over the NCCL test world."
)

from safetensors.torch import load_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import (
    DeepseekV3Config,
    LlamaConfig,
    NemotronHConfig,
    PretrainedConfig,
    PreTrainedTokenizerFast,
    Qwen3_5MoeTextConfig,
)

from megatron.bridge.models import AutoBridge
from megatron.core.tensor_parallel import model_parallel_cuda_manual_seed
from megatron.core.utils import unwrap_model
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.test_utilities import Utils, clear_nvte_env_vars

_NVFP4 = {
    "num_bits": (2, 1),
    "block_sizes": {-1: 16, "type": "dynamic", "scale_bits": (4, 3)},
    "axis": None,
}
# Deployments keep these in BF16: routers and MoE gates, embeddings, LM heads, convolutions, and
# GatedDeltaNet's beta / alpha projections (Megatron fuses them into in_proj, exported in BF16).
_UNQUANTIZED = (
    "*router*",
    "*output_layer*",
    "*lm_head*",
    "*embed*",
    "*conv1d*",
    "*mlp.gate.*",
    "*mixer.gate.*",
    "*shared_expert_gate*",
    "*in_proj_a*",
    "*in_proj_b*",
)
_FP8 = {"num_bits": (4, 3), "axis": None}


def _recipe(*formats: tuple[str, dict]) -> dict:
    return {
        "quant_cfg": [
            {"quantizer_name": "*", "enable": False},
            *({"quantizer_name": name, "cfg": cfg} for name, cfg in formats),
            *({"quantizer_name": name, "enable": False} for name in _UNQUANTIZED),
        ],
        "algorithm": "max",
    }


# NVFP4 MLPs and FP8 attention (and GatedDeltaNet), in Megatron and HF names.
_MIXED = (
    *((f"*mlp*{kind}_quantizer", _NVFP4) for kind in ("weight", "input")),
    *(
        (f"*{attention}*{kind}_quantizer", _FP8)
        for attention in ("self_attention", "self_attn", "linear_attn")
        for kind in ("weight", "input")
    ),
)
RECIPES = {
    "nvfp4": _recipe(("*weight_quantizer", _NVFP4), ("*input_quantizer", _NVFP4)),
    "mixed": _recipe(*_MIXED),
    "mixed_kv": _recipe(*_MIXED, ("*[kv]_bmm_quantizer", _FP8)),
}

# Projections reading the same activation, in Megatron and HF names. Projections deployments fuse
# (q/k/v, gate/up, MLA's q_a/kv_a) read one activation, so they get one input range.
_READS = {
    **dict.fromkeys(
        (
            "linear_qkv",
            "linear_q_proj",
            "linear_q_down_proj",
            "linear_kv_down_proj",
            "q_proj",
            "k_proj",
            "v_proj",
            "q_a_proj",
            "kv_a_proj_with_mqa",
        ),
        1,
    ),
    **dict.fromkeys(("linear_q_up_proj", "q_b_proj"), 2),
    **dict.fromkeys(("linear_kv_up_proj", "kv_b_proj"), 3),
    **dict.fromkeys(("linear_proj", "o_proj"), 4),
    **dict.fromkeys(("in_proj", "in_proj_qkv", "in_proj_z"), 5),
    "out_proj": 6,
    **dict.fromkeys(("linear_fc1", "gate_proj", "up_proj", "gate_up_proj"), 7),
    **dict.fromkeys(("linear_fc2", "down_proj"), 8),
}
_ACTIVATION_QUANTIZER = re.compile(r"(?:^|\.)(\w+?)[._]input_quantizer$|([kv])_bmm_quantizer$")


def activation_amax(hf_layer: int, quantizer_name: str) -> float:
    """Range pinned to an input or KV-cache quantizer, from its HF layer and what it reads."""
    projection, cache = _ACTIVATION_QUANTIZER.search(quantizer_name).groups()
    if cache is not None:
        # FP8 KV-cache scales are amax / 448, raised to at least one.
        return 448.0 * (2.0 + hf_layer + (cache == "v"))
    if "shared_expert" in quantizer_name:
        mlp = 1
    elif ".experts." in quantizer_name:
        mlp = 2
    else:
        mlp = 0
    return 1.0 + 0.01 * hf_layer + 0.1 * _READS[projection] + 0.03 * mlp


def _enabled_activation_quantizers(model: torch.nn.Module) -> Iterator[tuple[str, torch.nn.Module]]:
    from modelopt.torch.quantization.nn import TensorQuantizer

    for name, module in model.named_modules():
        if isinstance(module, TensorQuantizer) and module.is_enabled:
            if _ACTIVATION_QUANTIZER.search(name):
                yield name, module


def pin_hf_activation_ranges(model: torch.nn.Module) -> None:
    """Pin the input and KV-cache ranges of a quantized HF model."""
    for name, quantizer in _enabled_activation_quantizers(model):
        layer = int(re.search(r"\blayers\.(\d+)\.", name).group(1))
        quantizer.amax = torch.tensor(activation_amax(layer, name), device="cuda")


def pin_megatron_activation_ranges(chunk: torch.nn.Module, hf_layer: Callable[[int], int]) -> None:
    """Pin the input and KV-cache ranges of a quantized Megatron model chunk, by HF layer."""
    for name, quantizer in _enabled_activation_quantizers(chunk):
        layer = chunk.get_submodule(re.match(r"^.*?decoder\.layers\.\d+", name).group(0))
        # Layer numbers are global and one-based under pipeline parallelism.
        amax = activation_amax(hf_layer(layer.layer_number - 1), name)
        quantizer.amax = torch.tensor(amax, device="cuda")


# Tiny checkpoints of each family, with dimensions NVFP4 blocks of 16 divide.
_SMALL = {"hidden_size": 64, "vocab_size": 128, "max_position_embeddings": 256}
_MOE = {"num_experts_per_tok": 2, "moe_intermediate_size": 32}


def _llama() -> PretrainedConfig:
    return LlamaConfig(
        **_SMALL,
        architectures=["LlamaForCausalLM"],
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )


def _deepseek_v3(q_lora_rank: int | None) -> Callable[[], PretrainedConfig]:
    def config() -> PretrainedConfig:
        # A dense MLA layer, then one with routed and shared experts.
        return DeepseekV3Config(
            **_SMALL,
            **_MOE,
            architectures=["DeepseekV3ForCausalLM"],
            intermediate_size=128,
            num_hidden_layers=2,
            first_k_dense_replace=1,
            n_routed_experts=4,
            n_shared_experts=1,
            n_group=1,
            topk_group=1,
            num_attention_heads=4,
            num_key_value_heads=4,
            q_lora_rank=q_lora_rank,
            kv_lora_rank=32,
            qk_nope_head_dim=16,
            qk_rope_head_dim=16,
            v_head_dim=16,
            num_nextn_predict_layers=0,
            rope_scaling=None,
        )

    return config


def _nemotron_h() -> PretrainedConfig:
    # Mamba, attention, routed and shared experts, and a dense MLP; one stage each two under PP=2.
    return NemotronHConfig(
        **_SMALL,
        **_MOE,
        architectures=["NemotronHForCausalLM"],
        intermediate_size=128,
        num_hidden_layers=4,
        layers_block_type=["mamba", "attention", "moe", "mlp"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        # causal_conv1d needs in_proj's output dimension to be a multiple of 8.
        mamba_num_heads=8,
        mamba_head_dim=16,
        ssm_state_size=16,
        n_groups=2,
        n_routed_experts=4,
        moe_shared_expert_intermediate_size=64,
        num_nextn_predict_layers=0,
    )


def _qwen3_5_moe() -> PretrainedConfig:
    # A GatedDeltaNet layer, then a gated-attention one, each with routed and shared experts.
    return Qwen3_5MoeTextConfig(
        **_SMALL,
        **_MOE,
        architectures=["Qwen3_5MoeForCausalLM"],
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        num_experts=4,
        shared_expert_intermediate_size=32,
    )


class Family(NamedTuple):
    config: Callable[[], PretrainedConfig]
    # The HF layer of a (global, zero-based) Megatron layer.
    hf_layer: Callable[[int], int] = lambda layer: layer


FAMILIES = {
    "llama": Family(_llama),
    "deepseek_v3": Family(_deepseek_v3(q_lora_rank=32)),
    "deepseek_v3_no_q_lora": Family(_deepseek_v3(q_lora_rank=None)),
    "nemotron_h": Family(_nemotron_h),
    # Megatron splits each HF layer into its mixer and its MoE layer.
    "qwen3_5_moe": Family(_qwen3_5_moe, lambda layer: layer // 2),
}


def save_toy_checkpoint(family: str, path: Path) -> None:
    """Save the tiny checkpoint of ``family`` with random weights and a word-level tokenizer."""
    import transformers

    config = FAMILIES[family].config()
    config.dtype = torch.bfloat16
    model = getattr(transformers, config.architectures[0])(config)
    generator = torch.Generator().manual_seed(1234)
    with torch.no_grad():
        for name, param in model.named_parameters():
            # Some HF initializers leave parameters uninitialized.
            if param.dim() == 1 and "norm" in name:
                param.fill_(1.0)
            else:
                param.copy_(torch.randn(param.shape, generator=generator) * 0.05)
    model.to(torch.bfloat16).save_pretrained(path)
    vocab = {f"token{i}": i for i in range(config.vocab_size)}
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="token0")), unk_token="token0"
    ).save_pretrained(path)


# ModelOpt's HF-side exports, run alone: its exporter would treat the test world's ranks as holders
# of one distributed model. One process exports every case, as importing ModelOpt takes the longest.
_HF_SIDE_EXPORT = """
import sys
from copy import deepcopy
from pathlib import Path

import modelopt.torch.quantization as mtq
import torch
import transformers
from modelopt.torch.export import export_hf_checkpoint

from tests.unit_tests.bridge.test_modelopt_export_parity import (
    RECIPES,
    pin_hf_activation_ranges,
    save_toy_checkpoint,
)

root = Path(sys.argv[1])
for case in sys.argv[2:]:
    family, recipe = case.split(":")
    hf_path = root / family / "hf"
    if not hf_path.exists():
        save_toy_checkpoint(family, hf_path)
    config = transformers.AutoConfig.from_pretrained(hf_path)
    model_class = getattr(transformers, config.architectures[0])
    model = model_class.from_pretrained(hf_path, dtype=torch.bfloat16).cuda()
    # Without a forward loop, "max" calibrates the weights only.
    mtq.quantize(model, deepcopy(RECIPES[recipe]))
    pin_hf_activation_ranges(model)
    export_hf_checkpoint(model, export_dir=root / family / recipe)
"""


@pytest.fixture(scope="module")
def hf_side_exports(request, tmp_path_dist_ckpt) -> Iterator[Path]:
    """The checkpoints of the selected cases, and ModelOpt's HF-side exports of them."""
    Utils.initialize_distributed()
    cases = sorted(
        {
            f"{item.callspec.params['case'].family}:{item.callspec.params['case'].recipe}"
            for item in request.session.items
            if item.module is request.module and hasattr(item, "callspec")
        }
    )
    with TempNamedDir(tmp_path_dist_ckpt / "modelopt_export_parity") as root:
        # Rank 0 exports; every rank raises its error instead of waiting.
        error = [None]
        if torch.distributed.get_rank() == 0:
            env = {
                name: value
                for name, value in os.environ.items()
                if name not in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT")
                and not name.startswith(("TORCHELASTIC_", "GROUP_", "ROLE_", "LOCAL_WORLD"))
            }
            result = subprocess.run(
                [sys.executable, "-c", _HF_SIDE_EXPORT, str(root), *cases],
                cwd=Path(__file__).parents[3],
                env=env,
                capture_output=True,
                text=True,
                timeout=900,
            )
            if result.returncode:
                error[0] = f"HF-side export failed:\n{result.stderr[-4000:]}"
        torch.distributed.broadcast_object_list(error, src=0)
        if error[0] is not None:
            raise RuntimeError(error[0])
        yield root


def _load(path: Path) -> tuple[dict[str, torch.Tensor], dict]:
    weights = {}
    for shard in sorted(path.glob("*.safetensors")):
        weights.update(load_file(shard))
    return weights, json.loads((path / "config.json").read_text())


# ModelOpt's HF-side exporter attaches KV-cache scales to k_proj / v_proj, Megatron's export to the
# attention, unless the bridge's deployment reads only ModelOpt's names (DeepSeek-V3's MLA).
_KV_SCALE = re.compile(r"\.([kv])_proj\.\1_scale$")


def _kv_scale_name(name: str, on_kv_projections: bool) -> str:
    match = _KV_SCALE.search(name)
    if match is None or on_kv_projections:
        return name
    return f"{name[: match.start()]}.{match.group(1)}_scale"


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.view(torch.uint8) if tensor.element_size() == 1 else tensor


def _kept_in_float32(hf_config: dict) -> tuple[str, ...]:
    """Modules the HF model keeps in float32 whatever the checkpoint's dtype."""
    import transformers

    model_class = getattr(transformers, hf_config["architectures"][0])
    return tuple(getattr(model_class, "_keep_in_fp32_modules_strict", None) or ())


def _difference(
    name: str, tensor: torch.Tensor, expected: torch.Tensor, float32_modules: tuple[str, ...] = ()
) -> str | None:
    if name.endswith((".k_scale", ".v_scale")) and expected.shape == (1,):
        # ModelOpt's HF-side exporter stores KV-cache scales with shape (1,).
        expected = expected.reshape(tensor.shape)
    if (tensor.dtype, expected.dtype) == (torch.bfloat16, torch.float32) and any(
        module in name for module in float32_modules
    ):
        # Newer transformers keep e.g. MoE router weights in float32, loaded from the BF16
        # checkpoint, and ModelOpt's HF-side exporter saves them so; Megatron saves the BF16 values.
        tensor = tensor.float()
    if (tensor.dtype, tensor.shape) != (expected.dtype, expected.shape):
        layouts = [(t.dtype, tuple(t.shape)) for t in (tensor, expected)]
        return f"{name}: {layouts[0]} != {layouts[1]}"
    differs = _bits(tensor) != _bits(expected)
    if not differs.any():
        return None
    if tensor.numel() == 1:
        return f"{name}: {tensor.item()} != {expected.item()}"
    return f"{name}: {int(differs.sum())} of {tensor.numel()} elements differ"


_EXPERT_PROJECTION = re.compile(r"^(.*\.experts)\.(gate|up|down)_proj$")
_EXPERT_WEIGHT = re.compile(r"^(.*\.experts)\.(?:\d+\.)?(gate_up|gate|up|down)_proj\.weight$")


def _expert_projections(weights: dict[str, torch.Tensor]) -> dict[str, set[str]]:
    """The projections each experts module of a checkpoint holds weights for."""
    projections = {}
    for name in weights:
        if match := _EXPERT_WEIGHT.match(name):
            module, projection = match.groups()
            kinds = ("gate", "up") if projection == "gate_up" else (projection,)
            projections.setdefault(module, set()).update(kinds)
    return projections


def _by_experts_module(names: list[str], projections: dict[str, set[str]]) -> dict[str, str]:
    """Each name, or its experts module if the names cover all of the module's projections."""
    named = {}
    for name in names:
        if match := _EXPERT_PROJECTION.match(name):
            named.setdefault(match.group(1), set()).add(match.group(2))
    complete = {module for module, kinds in named.items() if kinds == projections.get(module)}
    return {
        name: (
            match.group(1)
            if (match := _EXPERT_PROJECTION.match(name)) and match.group(1) in complete
            else name
        )
        for name in names
    }


def _normalized(quantization_config: dict, projections: dict[str, set[str]]) -> dict:
    config = deepcopy(quantization_config)
    # The order of the ignored modules is not significant. ModelOpt's HF exporter orders them by
    # module name before renaming them to checkpoint names (e.g. Nemotron-H's model -> backbone).
    config["ignore"] = sorted(config.get("ignore", []))
    # A mixed-precision config names routed experts by their fused HF module (``mlp.experts``) in
    # ModelOpt's HF export, and by the projections under it (``mlp.experts.gate_proj``) in
    # Megatron's; both cover the same per-expert weights, so compare them by the module. Only
    # projections covering all of a module's weights collapse, so a missing one still differs.
    for group in config.get("config_groups", {}).values():
        group["targets"] = sorted(set(_by_experts_module(group["targets"], projections).values()))
    # Nor are the names of the config groups, which the exporters number in different orders.
    if "config_groups" in config:
        config["config_groups"] = sorted(
            config["config_groups"].values(), key=lambda group: json.dumps(group, sort_keys=True)
        )
    if "quantized_layers" in config:
        layers = {}
        modules = _by_experts_module(list(config["quantized_layers"]), projections)
        for name, layer in config["quantized_layers"].items():
            name = modules[name]
            # Projections of one experts module must share a format to collapse into it.
            layers.setdefault(name, []).append(layer)
        config["quantized_layers"] = {
            name: entries[0] if all(entry == entries[0] for entry in entries) else entries
            for name, entries in layers.items()
        }
    return config


def test_normalization_keeps_experts_missing_a_projection():
    """Routed experts compare by their module only if every projection is in the config."""
    layer = {"quant_algo": "NVFP4", "group_size": 16}
    module = "model.layers.1.mlp.experts"

    def config(names: list[str]) -> dict:
        return {
            "quant_algo": "MIXED_PRECISION",
            "config_groups": {"group_0": {"targets": names}},
            "quantized_layers": dict.fromkeys(names, layer),
        }

    weights = dict.fromkeys(
        f"{module}.{expert}.{projection}_proj.weight"
        for expert in range(2)
        for projection in ("gate", "up", "down")
    )
    held = _expert_projections(weights)
    assert held == {module: {"gate", "up", "down"}}
    hf_side = _normalized(config([module]), held)
    projections = [f"{module}.{projection}_proj" for projection in ("gate", "up", "down")]
    assert _normalized(config(projections), held) == hf_side
    for missing in projections:
        partial = config([name for name in projections if name != missing])
        assert _normalized(partial, held) != hf_side, missing


class Parallelism(NamedTuple):
    tp: int = 1
    pp: int = 1
    ep: int = 1
    etp: int | None = None

    @property
    def world_size(self) -> int:
        dense = self.tp * self.pp
        expert = (self.etp or self.tp) * self.ep * self.pp
        return max(dense, expert)


# By design, the exporters compute these tensors differently; they are compared by
# _check_fused_fp8_scales where an invariant holds, and otherwise not at all.
_GDN_IN_PROJ = r"\.linear_attn\.in_proj_(qkv|z)\.weight(_scale(_2)?)?$"
EXCLUDED = {
    # ModelOpt's HF exporter gives every projection reading one input a shared weight_scale_2, here
    # q_proj and kv_a_proj_with_mqa; Megatron shares MLA's down-projection scales only with q-LoRA.
    ("deepseek_v3_no_q_lora", "nvfp4"): r"\.kv_a_proj_with_mqa\.weight(_scale(_2)?)?$",
    # Megatron scales in_proj_qkv / in_proj_z by the range of its fused GatedDeltaNet in_proj,
    # which includes the in_proj_b / in_proj_a rows exported in BF16.
    ("qwen3_5_moe", "nvfp4"): _GDN_IN_PROJ,
    # As above; and projections fused into one Megatron GEMM (q/k/v, in_proj_qkv / in_proj_z) share
    # its FP8 weight scale, while ModelOpt's HF exporter gives FP8 projections their own.
    ("qwen3_5_moe", "mixed_kv"): rf"\.self_attn\.[qkv]_proj\.weight(_scale)?$|{_GDN_IN_PROJ}",
    # Megatron gives MLA's down-projections, which deployments fuse, one FP8 weight scale.
    ("deepseek_v3", "mixed_kv"): r"\.self_attn\.(q_a_proj|kv_a_proj_with_mqa)\.weight(_scale)?$",
}
# FP8 projections sharing one Megatron weight scale: their projections, and whether the fused range
# also covers rows exported unquantized (GatedDeltaNet's in_proj_b / in_proj_a).
_FUSED_FP8 = (
    (re.compile(r"(.*\.self_attn)\.[qkv]_proj\.weight_scale$"), False),
    (re.compile(r"(.*\.self_attn)\.(q_a_proj|kv_a_proj_with_mqa)\.weight_scale$"), False),
    (re.compile(r"(.*\.linear_attn)\.in_proj_(qkv|z)\.weight_scale$"), True),
)


def _check_fused_fp8_scales(
    weights: dict[str, torch.Tensor], expected: dict[str, torch.Tensor]
) -> Iterator[str]:
    """Megatron's FP8 scale of a fused GEMM is the largest of HF's per-projection scales."""
    unchecked = [
        name
        for name, tensor in weights.items()
        # FP8 weights; NVFP4 weights are packed in bytes, with FP8 block scales.
        if name.endswith(".weight")
        and tensor.dtype == torch.float8_e4m3fn
        and not any(pattern.match(f"{name}_scale") for pattern, _ in _FUSED_FP8)
    ]
    if unchecked:
        yield f"Excluded FP8 weights without a fused-scale check: {unchecked}"
    for pattern, widened in _FUSED_FP8:
        groups = {}
        for name, tensor in weights.items():
            if tensor.dtype == torch.float32 and (match := pattern.match(name)):
                groups.setdefault(match.group(1), []).append(name)
        for module, names in sorted(groups.items()):
            scale = weights[names[0]].item()
            largest = max(expected[name].item() for name in names)
            if any(weights[name].item() != scale for name in names):
                yield f"{module}: fused FP8 weight scales differ: {sorted(names)}"
            elif scale < largest or (scale != largest and not widened):
                yield f"{module}: fused FP8 weight scale {scale}, largest projection's {largest}"


def _compare(
    export: Path, baseline: Path, excluded: str | None, kv_scales_on_kv_projections: bool
) -> list[str]:
    """Differences of ``export`` from ``baseline``, apart from the ``excluded`` tensors."""
    weights, config = _load(export)
    expected, expected_config = _load(baseline)
    float32_modules = _kept_in_float32(expected_config)
    quantization = _normalized(config["quantization_config"], _expert_projections(weights))
    expected_quantization = _normalized(
        expected_config["quantization_config"], _expert_projections(expected)
    )
    if quantization != expected_quantization:
        return list(_config_differences(quantization, expected_quantization))
    expected = {
        _kv_scale_name(name, kv_scales_on_kv_projections): tensor
        for name, tensor in expected.items()
    }
    if weights.keys() != expected.keys():
        return [
            f"Only in Megatron's export: {sorted(weights.keys() - expected.keys())}",
            f"Only in ModelOpt's HF-side export: {sorted(expected.keys() - weights.keys())}",
        ]
    differences = []
    for name, tensor in sorted(weights.items()):
        if excluded is not None and re.search(excluded, name):
            if (tensor.dtype, tensor.shape) != (expected[name].dtype, expected[name].shape):
                differences.append(f"{name}: {tensor.dtype} {tuple(tensor.shape)}")
        elif (difference := _difference(name, tensor, expected[name], float32_modules)) is not None:
            differences.append(difference)
    if excluded is not None:
        excluded_weights = {name: weights[name] for name in weights if re.search(excluded, name)}
        if not excluded_weights:
            differences.append(f"No tensor matches the exclusion {excluded!r}")
        differences.extend(_check_fused_fp8_scales(excluded_weights, expected))
    return differences


def _config_differences(config, expected, path: str = "quantization_config") -> Iterator[str]:
    if isinstance(config, dict) and isinstance(expected, dict):
        for key in sorted(config.keys() | expected.keys()):
            yield from _config_differences(
                config.get(key, "<missing>"), expected.get(key, "<missing>"), f"{path}.{key}"
            )
    elif config != expected:
        yield f"{path}: {config} != {expected}"


class Case(NamedTuple):
    family: str
    recipe: str
    parallelism: Parallelism


# A world of two ranks can't host PP=2 with EP=2, so each MoE / hybrid family runs TP=2 with EP=2 or
# experts split by TP (ETP=2), and PP=2.
_TP2 = Parallelism(tp=2)
_TP2_EP2 = Parallelism(tp=2, ep=2, etp=1)
_PP2 = Parallelism(pp=2)
CASES = [
    Case("llama", "nvfp4", _TP2),
    # The MLA path without a query LoRA (linear_q_proj).
    Case("deepseek_v3_no_q_lora", "nvfp4", _TP2),
    # Experts split by TP.
    Case("qwen3_5_moe", "nvfp4", _TP2),
    Case("deepseek_v3", "nvfp4", _TP2_EP2),
    Case("nemotron_h", "nvfp4", _TP2_EP2),
    # FP8 gated attention and GatedDeltaNet with an FP8 KV cache, and NVFP4 MLPs.
    Case("qwen3_5_moe", "mixed_kv", _TP2_EP2),
    # FP8 MLA with an FP8 KV cache, with and without a query LoRA.
    Case("deepseek_v3", "mixed_kv", _TP2_EP2),
    Case("deepseek_v3_no_q_lora", "mixed_kv", _TP2),
    Case("deepseek_v3", "nvfp4", _PP2),
    Case("nemotron_h", "nvfp4", _PP2),
    Case("qwen3_5_moe", "nvfp4", _PP2),
]
_NAMES = {_TP2: "tp2", _TP2_EP2: "tp2_ep2", _PP2: "pp2"}


@pytest.fixture(scope="module")
def model_parallel(request) -> Iterator[Parallelism]:
    """Model-parallel state of one parallelism, kept for the cases sharing it."""
    parallelism = request.param
    if torch.distributed.get_world_size() % parallelism.world_size:
        pytest.skip(f"{parallelism} needs a world size divisible by {parallelism.world_size}")
    tp, pp, ep, etp = parallelism
    Utils.initialize_model_parallel(
        tp, pp, expert_model_parallel_size=ep, expert_tensor_parallel_size=etp
    )
    model_parallel_cuda_manual_seed(0)
    yield parallelism
    Utils.destroy_model_parallel()


# Module-scoped parameters keep the model-parallel state across the cases of one parallelism, as
# tearing it down takes seconds; pytest groups them, as each case is unique.
@pytest.mark.parametrize(
    ("case", "model_parallel"),
    [
        pytest.param(
            case, case.parallelism, id=f"{case.family}-{case.recipe}-{_NAMES[case.parallelism]}"
        )
        for case in CASES
    ],
    indirect=["model_parallel"],
    scope="module",
)
def test_export_matches_modelopt_hf_export(hf_side_exports, model_parallel, tmp_path, case):
    """Megatron's quantized HF export equals ModelOpt's HF-side export of the same model."""
    family, recipe, (tp, pp, ep, etp) = case
    # The conftest sets attention-backend variables for each test; the models choose their own.
    clear_nvte_env_vars()
    bridge = AutoBridge.from_hf_pretrained(
        hf_side_exports / family / "hf", torch_dtype=torch.bfloat16
    )
    model_config = bridge.get_model_config()
    transformer = model_config.transformer
    transformer.tensor_model_parallel_size = tp
    transformer.pipeline_model_parallel_size = pp
    transformer.expert_model_parallel_size = ep
    transformer.expert_tensor_parallel_size = etp
    transformer.pipeline_dtype = torch.bfloat16
    models = bridge.get_model(model_config, wrap_with_ddp=False)
    for chunk in models:
        chunk = unwrap_model(chunk)
        # Without a forward loop, "max" calibrates the weights only.
        mtq.quantize(chunk, deepcopy(RECIPES[recipe]))
        pin_megatron_activation_ranges(chunk, FAMILIES[family].hf_layer)
    # Only rank 0 writes and compares; every rank reports its outcome.
    bridge.save_hf_pretrained_modelopt(models, tmp_path / "megatron", show_progress=False)
    differences = [None]
    if torch.distributed.get_rank() == 0:
        try:
            differences[0] = _compare(
                tmp_path / "megatron",
                hf_side_exports / family / recipe,
                EXCLUDED.get((family, recipe)),
                bridge._model_bridge.KV_SCALES_ON_KV_PROJECTIONS,
            )
        except Exception:  # The other ranks wait for the outcome.
            differences[0] = [traceback.format_exc()]
    torch.distributed.broadcast_object_list(differences, src=0)
    assert not differences[0], "\n".join(differences[0])
