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

"""Amazon Ergo 1.0 (``ErgoForCausalLM``) config translation and raw-key weight mappings."""

from __future__ import annotations

import copy
import json
import logging
import os
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, NoReturn

import torch
from transformers import PretrainedConfig
from transformers.utils.versions import require_version

from megatron.bridge.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.conversion.model_bridge import (
    ExportWeightDtype,
    HFSourcedWeightTuple,
    HFWeightTuple,
    MegatronModelBridge,
    WeightConversionTask,
    validate_export_weight_dtype,
)
from megatron.bridge.conversion.param_mapping import (
    AutoMapping,
    ConcatenatedQKVMapping,
    FusedExpertMapping,
    ReplicatedMapping,
)
from megatron.bridge.conversion.quantization_utils import dequantize_mxfp4_e2m1_packed
from megatron.bridge.conversion.utils import mcore_to_hf_window_size
from megatron.bridge.hf_pretrained.causal_lm import PreTrainedCausalLM
from megatron.bridge.hf_pretrained.state import SafeTensorsStateSource
from megatron.bridge.models.ergo.ergo_config import ErgoModelConfig
from megatron.bridge.utils.common import extract_expert_number_from_param
from megatron.core.activations import squared_relu
from megatron.core.models.hybrid.hybrid_layer_allocation import Symbols
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.transformer.utils import is_layer_window_attention

require_version(
    "transformers>=5.25", "Ergo requires Transformers >=5.25 for its native configuration classes."
)

logger = logging.getLogger(__name__)

LAYER_TYPES = ("sliding_attention", "full_attention")
MLP_LAYER_TYPES = ("dense", "sparse")

_EXPERT_PROJECTIONS = (".feed_forward.up_proj", ".feed_forward.down_proj")
# Block scales stored next to the routed-expert stacks of the MXFP4 / MXFP8 releases.
_QUANTIZED_TENSOR = re.compile(r"\.feed_forward\.(?:up|down)_proj_scale(?:_inv|_2)?$")


def _source_tensor_names(path: str | os.PathLike | None) -> list[str]:
    """Tensor names of a local safetensors directory; ``[]`` without one or without tensors."""
    if not path or not os.path.isdir(str(path)):
        return []
    try:
        return SafeTensorsStateSource(path).get_all_keys()
    except FileNotFoundError:
        return []


_SAFETENSORS_DTYPES = {
    "F32": torch.float32,
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F64": torch.float64,
}


def _source_dtypes(hf_pretrained: PreTrainedCausalLM | PretrainedConfig) -> dict[str, torch.dtype]:
    """Floating dtypes of the source's safetensors tensors, or ``{}`` without local tensors.

    The tensors are found as the state source loads them. Raises ``ValueError`` for a local
    directory whose safetensors headers name no tensor.
    """
    source = getattr(getattr(hf_pretrained, "state", None), "source", None)
    if not isinstance(source, SafeTensorsStateSource):
        path = getattr(hf_pretrained, "model_name_or_path", None)
        if not (path and os.path.isdir(str(path))):
            return {}
        source = SafeTensorsStateSource(path)
    try:
        dtypes = _state_source_dtypes(source)
    except (OSError, ValueError) as error:
        # An unresolvable Hub source has no headers; export keeps the model dtype.
        logger.debug("Ergo export cannot read source dtypes from %r: %s", source, error)
        return {}
    if not dtypes:
        raise ValueError(
            "Ergo export writes each tensor in its source dtype, read from the safetensors "
            f"headers of {source.path}, but that directory holds no safetensors tensors."
        )
    return dtypes


def _state_source_dtypes(
    source: SafeTensorsStateSource, keys: Iterable[str] | None = None
) -> dict[str, torch.dtype]:
    """Floating dtypes of ``keys`` (default: every key), read from the shards that hold them."""
    from safetensors import safe_open

    key_map = source.key_to_filename_map
    shards = defaultdict(list)
    for key in key_map if keys is None else keys:
        if key in key_map:
            shards[key_map[key]].append(key)
    prefix = source.key_prefix or ""
    dtypes = {}
    for filename, shard_keys in sorted(shards.items()):
        with safe_open(str(source.path / filename), framework="pt") as handle:
            for key in shard_keys:
                dtype = _SAFETENSORS_DTYPES.get(handle.get_slice(prefix + key).get_dtype())
                if dtype is not None:
                    dtypes[key] = dtype
    return dtypes


# config.json's dtype names the projection matrices' dtype; the norms and embedding stay FP32.
_DTYPE_REFERENCE_TENSOR = "layers.0.attention.wqkv.weight"

# Raw config.json keys that ErgoConfig.to_dict() carries as rope_parameters and dtype.
_RAW_KEYS_CARRIED_ELSEWHERE = frozenset({"rope_theta", "torch_dtype"})


def _source_config_file(hf_config: PretrainedConfig) -> Path | None:
    """Source ``config.json`` in the source directory or the local Hub cache (never downloads)."""
    path = getattr(hf_config, "name_or_path", None) or getattr(hf_config, "_name_or_path", None)
    if not path:
        return None
    local_file = Path(str(path)) / "config.json"
    if local_file.is_file():
        return local_file
    if os.path.isdir(str(path)):
        return None
    from transformers.utils.hub import cached_file

    try:
        resolved = cached_file(
            str(path),
            "config.json",
            revision=getattr(hf_config, "_commit_hash", None),
            local_files_only=True,
            _raise_exceptions_for_gated_repo=False,
            _raise_exceptions_for_missing_entries=False,
            _raise_exceptions_for_connection_errors=False,
        )
    except (OSError, ValueError) as error:
        # Not a valid repo id (e.g. a missing local path) or an unreadable cache entry.
        logger.debug("Ergo cannot resolve the source config.json of %r: %s", path, error)
        return None
    return Path(resolved) if resolved else None


def _source_config_dict(hf_config: PretrainedConfig) -> dict[str, Any]:
    """``to_dict()`` plus the raw ``config.json`` keys it drops, e.g. ``local_attention_window``."""
    source = hf_config.to_dict()
    raw = _raw_source_config(hf_config)
    for key, value in (raw or {}).items():
        if key not in _RAW_KEYS_CARRIED_ELSEWHERE:
            source.setdefault(key, value)
    return source


def _raw_source_config(hf_config: PretrainedConfig) -> dict[str, Any] | None:
    """The source ``config.json`` as a dict, or ``None`` if it is not available locally."""
    config_file = _source_config_file(hf_config)
    if config_file is None:
        return None
    return json.loads(config_file.read_text())


def _is_mxfp4(hf_config: PretrainedConfig) -> bool:
    """Accept BF16 and the published MXFP4 layout, never infer the format from scales alone."""
    quantization = getattr(hf_config, "quantization_config", None)
    if hasattr(quantization, "to_dict"):
        quantization = quantization.to_dict()
    if not quantization:
        return False
    if isinstance(quantization, Mapping) and quantization.get("quant_method") == "mxfp4":
        if getattr(hf_config, "source_tp_size", 1) != 1:
            raise ValueError("Ergo MXFP4 requires the published source_tp_size=1 layout.")
        return True
    raise ValueError(f"Unsupported Ergo quantization_config={quantization!r}.")


def _check_expert_scales(
    names: list[str], hf_config: PretrainedConfig, source: str | os.PathLike | None
) -> None:
    """Require exactly one E8M0 sidecar per packed routed projection."""
    scales = {name for name in names if _QUANTIZED_TENSOR.search(name)}
    expected = (
        {f"{name}_scale" for name in names if name.endswith(_EXPERT_PROJECTIONS)}
        if _is_mxfp4(hf_config)
        else set()
    )
    if scales != expected:
        raise ValueError(
            f"{source} has missing or unexpected quantized expert scales: "
            f"{sorted(scales ^ expected)[:3]}. Only BF16 and MXFP4 Ergo sources are supported."
        )


_MODELOPT_EXPORT_REFUSAL = (
    "Ergo does not support ModelOpt quantized export: the bridge writes each tensor in its source "
    "dtype, which would recast quantized weights."
)

_QUANTIZED_EXPORT_REFUSAL = (
    "Ergo does not support export_hf_weights_quant: its fused QKV mapping has no quantized export, "
    "and that path would not keep each tensor's source dtype. Use export_hf_weights or "
    "save_hf_pretrained."
)


def _is_modelopt_export_hook(hook: object) -> bool:
    """Whether ``hook`` comes from a ModelOpt export plan (``prepare_modelopt_export_tasks``)."""
    from megatron.bridge.conversion import modelopt_utils

    return hook is not None and getattr(hook, "__module__", None) == modelopt_utils.__name__


def _refuse_weight_dtype(weight_dtype: ExportWeightDtype) -> None:
    if weight_dtype != "source":
        raise ValueError(
            f"Ergo export does not support weight_dtype={weight_dtype!r}: it writes each tensor "
            "in its source dtype (norms, residual gates, router bias and embedding in FP32). "
            "Use the default weight_dtype='source'."
        )


def _layer_types(hf_config: PretrainedConfig, name: str, allowed: tuple[str, ...]) -> list[str]:
    values = list(getattr(hf_config, name, None) or [])
    num_layers = int(hf_config.num_hidden_layers)
    if len(values) != num_layers:
        raise ValueError(f"Ergo {name} has {len(values)} entries for {num_layers} layers.")
    unknown = sorted(set(values) - set(allowed))
    if unknown:
        raise ValueError(
            f"Ergo {name} contains {unknown}; the bridge supports only {list(allowed)}."
        )
    return values


def _rope_settings(hf_config: PretrainedConfig, layer_types: list[str]) -> tuple[list[int], float]:
    """Per-HF-layer NoPE flags and the single RoPE base from ``rope_parameters`` by layer type."""
    rope_parameters = getattr(hf_config, "rope_parameters", None)
    if not (isinstance(rope_parameters, dict) and set(layer_types) <= set(rope_parameters)):
        raise ValueError(
            f"Ergo rope_parameters must be keyed by layer type ({sorted(set(layer_types))}), got "
            f"{rope_parameters!r}."
        )
    thetas = set()
    for layer_type in sorted(set(layer_types)):
        params = rope_parameters[layer_type]
        if params is None:
            continue
        rope_type = params.get("rope_type", "default")
        if rope_type != "default":
            raise ValueError(
                f"Ergo rope_parameters[{layer_type!r}] has rope_type={rope_type!r}; only the "
                "default RoPE is supported."
            )
        if params.get("rope_theta") is None:
            raise ValueError(f"Ergo rope_parameters[{layer_type!r}] has no rope_theta.")
        thetas.add(float(params["rope_theta"]))
    if len(thetas) > 1:
        raise ValueError(
            f"Megatron has one rotary_base, but the Ergo layer types use rope_theta {thetas}."
        )
    if not thetas:
        raise ValueError(
            "Ergo rope_parameters enable RoPE on no layer type; the bridge expects RoPE layers."
        )
    return [int(rope_parameters[layer_type] is None) for layer_type in layer_types], thetas.pop()


def _on_attention_positions(flags: list[int]) -> list[int]:
    """Spread per-HF-layer flags over positions: the flag at ``2i``, 0 at ``2i + 1``."""
    return [value for flag in flags for value in (flag, 0)]


def _no_rope_positions(no_rope_freq: int | list[int] | None, num_layers: int) -> list[int]:
    """Per-position NoPE flags, read as Megatron-Core reads ``no_rope_freq``.

    Unset means RoPE on every layer; an int N means NoPE on every Nth layer (1-based).
    """
    if not no_rope_freq:
        return [0] * num_layers
    if isinstance(no_rope_freq, int):
        if num_layers % no_rope_freq:
            raise ValueError(
                f"no_rope_freq={no_rope_freq} does not divide the {num_layers} Hybrid layers."
            )
        return ([0] * (no_rope_freq - 1) + [1]) * (num_layers // no_rope_freq)
    if len(no_rope_freq) != num_layers:
        raise ValueError(
            f"no_rope_freq has {len(no_rope_freq)} entries for {num_layers} Hybrid layers."
        )
    return list(no_rope_freq)


def _check_supported(hf_config: PretrainedConfig) -> None:
    """Refuse the Ergo settings that the bridge cannot represent exactly."""
    scale = getattr(hf_config, "global_attention_scale", None)
    if scale is not None:
        raise ValueError(
            f"Ergo global_attention_scale={scale!r} is not supported: Megatron does not scale "
            "the global layers' Q/K."
        )
    latent = getattr(hf_config, "moe_latent_size", 0) or 0
    if latent != 0:
        raise ValueError(f"Ergo latent MoE (moe_latent_size={latent}) is not supported.")
    if getattr(hf_config, "moe_expert_output_rms_norm", True) is not True:
        raise ValueError(
            "Ergo moe_expert_output_rms_norm=False is not supported: HF Ergo always normalizes "
            "each expert's output."
        )
    top_k = int(hf_config.num_experts_per_tok)
    if top_k < 2:
        raise ValueError(
            f"Ergo num_experts_per_tok={top_k} is not supported: Megatron-Core does not normalize "
            "top-1 sigmoid routing weights as transformers' Ergo does; expected at least 2."
        )
    routing = getattr(hf_config, "moe_routing_method", "sigmoid_topk")
    if routing != "sigmoid_topk":
        raise ValueError(
            f"Ergo moe_routing_method={routing!r} is not supported; expected 'sigmoid_topk'."
        )
    if getattr(hf_config, "tie_word_embeddings", False):
        raise ValueError(
            "Ergo tie_word_embeddings=True is not supported: the release has a separate "
            "output.weight."
        )
    derived_head_dim = int(hf_config.hidden_size) // int(hf_config.num_attention_heads)
    head_dim = getattr(hf_config, "head_dim", None)
    if head_dim is not None and int(head_dim) != derived_head_dim:
        raise ValueError(
            f"Ergo head_dim={head_dim} must equal hidden_size // num_attention_heads = "
            f"{derived_head_dim}: HF ErgoAttention uses the quotient, while its rotary embedding "
            "reads head_dim."
        )
    _check_source_tensors(hf_config)


def _check_source_tensors(hf_config: PretrainedConfig) -> None:
    """Validate the quantization metadata and any local routed-expert scales."""
    path = getattr(hf_config, "name_or_path", None) or getattr(hf_config, "_name_or_path", None)
    _check_expert_scales(_source_tensor_names(path), hf_config, path)


class ErgoExpertRowMapping(FusedExpertMapping):
    """One expert's row of a stacked ``[E, hidden]`` tensor (the routed experts' output norms).

    ``FusedExpertMapping`` selects experts only from tensors of three or more dimensions.
    """

    def hf_to_megatron(
        self, hf_weights: torch.Tensor, megatron_module: torch.nn.Module
    ) -> torch.Tensor:
        expert = extract_expert_number_from_param(self.megatron_param)
        return AutoMapping.hf_to_megatron(self, hf_weights[expert], megatron_module)

    def local_hf_param_specs(self, global_param_name: str | None = None) -> tuple:
        """No canonical local HF view: one expert's row of the stacked tensor is not an HF tensor.

        ``FusedExpertMapping`` names a per-expert ``down_proj`` view, which the release lacks.
        """
        return ()


class ErgoExpertStackMapping(FusedExpertMapping):
    """One expert of an ``[E, in, out]`` stack, transposed to Megatron's ``out x in``.

    Export swaps the last two axes instead of using ``permute_dims``, because under expert
    parallelism the gathered tensor has a leading EP axis.
    """

    def hf_to_megatron(
        self, hf_weights: torch.Tensor | dict[str, torch.Tensor], megatron_module: torch.nn.Module
    ) -> torch.Tensor:
        """Decode only the requested MXFP4 expert, already stored in Megatron's output-first order."""
        if not isinstance(hf_weights, dict):
            return super().hf_to_megatron(hf_weights, megatron_module)

        expert = extract_expert_number_from_param(self.megatron_param)
        num_experts = self._get_config(megatron_module).num_moe_experts
        weights, scales = hf_weights["weight"], hf_weights["scale"]
        if (
            weights.ndim not in (3, 4)
            or weights.numel() == 0
            or weights.size(0) != num_experts
            or (weights.ndim == 4 and weights.size(-1) != 16)
        ):
            raise ValueError(f"Invalid MXFP4 shape for {self.hf_param}: {weights.shape}")
        weight = weights[expert]
        codes = weight.reshape(weight.size(0), -1)
        if (
            codes.element_size() != 1
            or scales.element_size() != 1
            or codes.size(1) % 16
            or scales.shape != (num_experts, codes.size(0), codes.size(1) // 16)
        ):
            raise ValueError(f"Invalid MXFP4 weights or scales for {self.hf_param}")
        # Bound the decoder's FP32 and index temporaries independently of expert width.
        width = codes.size(1) * 2
        tile = max(1, 1_048_576 // width)
        output = codes.new_empty((codes.size(0), width), dtype=torch.bfloat16)
        for start in range(0, codes.size(0), tile):
            rows = slice(start, start + tile)
            output[rows] = dequantize_mxfp4_e2m1_packed(
                codes[rows], scales[expert, rows].view(torch.uint8)
            )
        return output

    def megatron_to_hf(
        self, megatron_weights: torch.Tensor | None, megatron_module: torch.nn.Module | None
    ) -> dict[str, torch.Tensor]:
        permute_dims, self.permute_dims = self.permute_dims, None
        try:
            result = super().megatron_to_hf(megatron_weights, megatron_module)
        finally:
            self.permute_dims = permute_dims
        if not result:
            return result
        return {
            str(self.hf_param): tensor.transpose(-1, -2).contiguous() for tensor in result.values()
        }


@MegatronModelBridge.register_bridge(
    source="ErgoForCausalLM", target=HybridModel, model_type="ergo"
)
class ErgoBridge(MegatronModelBridge):
    """Bridge between HF ``ErgoForCausalLM`` and a Megatron-Core ``HybridModel``.

    Example:
        >>> from megatron.bridge import AutoBridge
        >>> bridge = AutoBridge.from_hf_pretrained("Amazon-FMR/Ergo-bf16")
        >>> model = bridge.get_model(bridge.get_model_config())
    """

    MODEL_CONFIG_CLASS = ErgoModelConfig
    DEQUANTIZED_SOURCE_KEY_SUFFIXES = (".up_proj_scale", ".down_proj_scale")

    @staticmethod
    def get_hf_import_param_names(
        hf_param: str | dict[str, str], available_hf_param_names: set[str] | None = None
    ) -> tuple[str, ...]:
        """Wait for a packed projection's scale sidecar when importing incrementally."""
        names = MegatronModelBridge.get_hf_import_param_names(hf_param, available_hf_param_names)
        if isinstance(hf_param, str) and hf_param.endswith(_EXPERT_PROJECTIONS):
            scale = hf_param + "_scale"
            if available_hf_param_names is not None and scale in available_hf_param_names:
                return tuple(dict.fromkeys((*names, scale)))
        return names

    def maybe_modify_loaded_hf_weight(
        self, hf_param: str | dict[str, str], hf_state_dict: Mapping[str, torch.Tensor]
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """Keep the packed expert bank and its scales together until the mapping selects a row."""
        if isinstance(hf_param, str) and hf_param.endswith(_EXPERT_PROJECTIONS):
            scale = hf_param + "_scale"
            if _is_mxfp4(self.hf_config):
                return {"weight": hf_state_dict[hf_param], "scale": hf_state_dict[scale]}
            if scale in hf_state_dict:
                raise ValueError(f"Unexpected quantized expert scale {scale} for a BF16 source.")
        return super().maybe_modify_loaded_hf_weight(hf_param, hf_state_dict)

    def hf_config_to_model_config_kwargs(self, hf_config: PretrainedConfig) -> dict[str, Any]:
        """Map an ``ErgoConfig`` to ``ErgoModelConfig`` kwargs, refusing unsupported settings."""
        _check_supported(hf_config)
        num_layers = int(hf_config.num_hidden_layers)
        layer_types = _layer_types(hf_config, "layer_types", LAYER_TYPES)
        mlp_layer_types = _layer_types(hf_config, "mlp_layer_types", MLP_LAYER_TYPES)
        no_rope, rotary_base = _rope_settings(hf_config, layer_types)
        sliding = [int(layer_type == "sliding_attention") for layer_type in layer_types]
        sliding_window = getattr(hf_config, "sliding_window", None)
        if any(sliding) and (sliding_window is None or int(sliding_window) <= 0):
            raise ValueError(
                f"Ergo has sliding_attention layers but sliding_window={sliding_window!r}."
            )
        # ErgoConfig does not declare head_dim; the release config.json carries it.
        head_dim = getattr(hf_config, "head_dim", None)
        head_dim = int(head_dim or hf_config.hidden_size // hf_config.num_attention_heads)
        params_dtype = self.dtype_from_hf(hf_config, default=torch.bfloat16)

        # The base bridge maps the fields that HF and Megatron name alike (CONFIG_MAPPING).
        config_kwargs = super().hf_config_to_model_config_kwargs(hf_config)
        config_kwargs.update(
            num_layers=2 * num_layers,
            is_hybrid_model=True,
            kv_channels=head_dim,
            normalization="RMSNorm",
            layernorm_zero_centered_gamma=False,
            qk_layernorm=True,
            add_bias_linear=False,
            add_qkv_bias=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            attention_softmax_in_fp32=True,
            window_size=(int(sliding_window) - 1, 0) if any(sliding) else None,
            window_attn_skip_freq=_on_attention_positions(sliding),
            no_rope_freq=_on_attention_positions(no_rope),
            rotary_interleaved=True,
            apply_rope_fusion=False,
            # As in transformers' ErgoMLP.
            ffn_hidden_size=int(hf_config.first_dense_intermediate_size),
            activation_func=squared_relu,
            gated_linear_unit=False,
            moe_shared_expert_intermediate_size=int(hf_config.shared_intermediate_size),
            moe_shared_expert_overlap=False,
            moe_router_score_function="sigmoid",
            moe_router_enable_expert_bias=True,
            moe_router_topk_scaling_factor=float(hf_config.moe_routed_scaling_factor),
            moe_router_dtype="fp32",
            moe_router_load_balancing_type="none",
            moe_aux_loss_coeff=0.0,
            # Fixed by default: transformers' ErgoTopkRouter keeps the bias as a buffer.
            moe_router_bias_update_rate=0.0,
            moe_grouped_gemm=True,
            moe_token_dispatcher_type="alltoall",
            expert_tensor_parallel_size=1,
            fp32_residual_connection=True,
            params_dtype=params_dtype,
            fp16=params_dtype == torch.float16,
            bf16=params_dtype == torch.bfloat16,
            transformer_impl="transformer_engine",
            hf_config=_source_config_dict(hf_config),
            hybrid_layer_pattern="".join(
                Symbols.ATTENTION + (Symbols.MLP if kind == "dense" else Symbols.MOE)
                for kind in mlp_layer_types
            ),
            # FIXME: Pad the vocabulary on import and strip it on export to allow any TP size.
            should_pad_vocab=False,
            share_embeddings_and_output_weights=False,
            position_embedding_type="rope",
            rotary_base=rotary_base,
            logit_dtype=torch.float32,
        )
        return config_kwargs

    @classmethod
    def megatron_to_hf_config(cls, model_config: ErgoModelConfig) -> dict[str, Any]:
        """Return the source config dict with only the dimensions Megatron owns updated."""
        source = copy.deepcopy(model_config.hf_config)
        source.pop("quantization_config", None)  # MXFP4 imports are exported as BF16.
        transformer = model_config.transformer
        pattern = (
            (model_config.hybrid_layer_pattern or "")
            .split(Symbols.MTP_SEPARATOR)[0]
            .replace(Symbols.PIPE, "")
        )
        if (
            len(pattern) != transformer.num_layers
            or len(pattern) % 2
            or set(pattern[0::2]) - {Symbols.ATTENTION}
            or set(pattern[1::2]) - {Symbols.MLP, Symbols.MOE}
        ):
            raise ValueError(
                "Ergo exports need a hybrid_layer_pattern alternating attention '*' with MLP '-' / "
                f"MoE 'E', got {model_config.hybrid_layer_pattern!r} for "
                f"num_layers={transformer.num_layers}."
            )
        mlp_layer_types = [
            "dense" if symbol == Symbols.MLP else "sparse" for symbol in pattern[1::2]
        ]
        window_size = transformer.window_size
        if window_size is not None and window_size[1] != 0:
            raise ValueError(
                f"Ergo sliding windows look back only, got window_size={tuple(window_size)}."
            )
        # The attention of HF layer i is Megatron layer 2i + 1 (1-based); no window means full
        # attention everywhere.
        window_flags = [
            is_layer_window_attention(window_size, transformer.window_attn_skip_freq, 2 * i + 1)
            for i in range(len(mlp_layer_types))
        ]
        no_rope_flags = _no_rope_positions(transformer.no_rope_freq, len(pattern))[0::2]
        layer_types = ["sliding_attention" if flag else "full_attention" for flag in window_flags]
        rope_parameters = copy.deepcopy(source.get("rope_parameters") or {})
        for layer_type in LAYER_TYPES:
            flags = {
                bool(no_rope_flags[i]) for i, kind in enumerate(layer_types) if kind == layer_type
            }
            if not flags:
                continue
            if len(flags) > 1:
                raise ValueError(
                    f"Ergo keys RoPE by layer type, but the {layer_type} layers mix RoPE and NoPE."
                )
            if flags.pop():
                rope_parameters[layer_type] = None
            else:
                params = dict(rope_parameters.get(layer_type) or {"rope_type": "default"})
                params["rope_theta"] = float(model_config.rotary_base)
                rope_parameters[layer_type] = params
        source.update(
            num_hidden_layers=len(mlp_layer_types),
            hidden_size=transformer.hidden_size,
            num_attention_heads=transformer.num_attention_heads,
            num_key_value_heads=transformer.num_query_groups,
            first_dense_intermediate_size=transformer.ffn_hidden_size,
            moe_intermediate_size=transformer.moe_ffn_hidden_size,
            shared_intermediate_size=transformer.moe_shared_expert_intermediate_size,
            num_experts=transformer.num_moe_experts,
            num_experts_per_tok=transformer.moe_router_topk,
            moe_routed_scaling_factor=transformer.moe_router_topk_scaling_factor,
            rms_norm_eps=transformer.layernorm_epsilon,
            vocab_size=model_config.vocab_size,
            # The training seq_length is not the pretrained context limit; keep the source's.
            max_position_embeddings=source.get("max_position_embeddings", model_config.seq_length),
            layer_types=layer_types,
            mlp_layer_types=mlp_layer_types,
            rope_parameters=rope_parameters,
            tie_word_embeddings=model_config.share_embeddings_and_output_weights,
            # Always: a reference's head_dim would otherwise survive a model with other heads.
            head_dim=transformer.kv_channels,
        )
        if window_size is not None:
            source["sliding_window"] = mcore_to_hf_window_size(window_size)
            if "local_attention_window" in source:
                source["local_attention_window"] = source["sliding_window"]
        leading_dense = next(
            (i for i, kind in enumerate(mlp_layer_types) if kind != "dense"), len(mlp_layer_types)
        )
        if "num_dense_blocks" in source and "dense" not in mlp_layer_types[leading_dense:]:
            source["num_dense_blocks"] = leading_dense
        return source

    def postprocess_hf_export_artifacts(self, path: Path) -> None:
        """Rewrite the exported ``config.json`` with the source's raw keys and the exported values.

        Another saved key is kept only where reloading without it gives another value;
        ``quantization_config`` is never copied. Without a source ``config.json``, only missing
        keys are restored.
        """
        config_file = Path(path) / "config.json"
        if self.hf_config is None or not config_file.is_file():
            return
        saved = json.loads(config_file.read_text())
        removed_quantization = saved.pop("quantization_config", None)
        aliases = getattr(type(self.hf_config), "attribute_map", {}) or {}
        raw = _raw_source_config(self.hf_config)
        if raw is None:
            restored = {}
            for key, value in _source_config_dict(self.hf_config).items():
                if (
                    key in saved
                    or key in _RAW_KEYS_CARRIED_ELSEWHERE
                    or key == "quantization_config"
                ):
                    continue
                restored[key] = saved.get(aliases[key], value) if key in aliases else value
            if restored or removed_quantization is not None:
                saved.update(restored)
                config_file.write_text(json.dumps(saved, indent=2, sort_keys=True) + "\n")
            return
        exported = {}
        for key, value in raw.items():
            if key == "quantization_config":
                continue  # the bridge writes unquantized tensors
            if key in aliases and aliases[key] in saved:
                exported[key] = saved[aliases[key]]
            elif key == "rope_theta":
                sliding = (saved.get("rope_parameters") or {}).get("sliding_attention") or {}
                exported[key] = sliding.get("rope_theta", value)
            elif key == "torch_dtype":
                exported[key] = saved.get("dtype", saved.get("torch_dtype", value))
            else:
                exported[key] = saved.get(key, value)
        # Add each saved value that the source's keys alone would reload differently: a default
        # the source left implicit (e.g. the window) or a layout its periodic keys cannot express.
        config_class = type(self.hf_config)
        wanted = config_class.from_dict(saved).to_dict()
        reloaded = config_class.from_dict(exported).to_dict()
        for key, value in saved.items():
            if key in exported or key == "quantization_config" or key.startswith("_"):
                continue
            if reloaded.get(key) != wanted.get(key):
                exported[key] = value
                if key == "rope_parameters":
                    exported.pop("rope_theta", None)  # superseded by the per-layer-type form
        config_file.write_text(json.dumps(exported, indent=2) + "\n")

    def postprocess_hf_export_weights(self, path: Path) -> None:
        """Set the exported ``config.json`` dtype to the dtype the weights were written in."""
        config_file = Path(path) / "config.json"
        if not config_file.is_file():
            return
        written = SafeTensorsStateSource(path)
        dtype = _state_source_dtypes(written, [_DTYPE_REFERENCE_TENSOR]).get(
            _DTYPE_REFERENCE_TENSOR
        )
        if dtype is None:
            return
        saved = json.loads(config_file.read_text())
        name = str(dtype).removeprefix("torch.")
        keys = [key for key in ("dtype", "torch_dtype") if key in saved] or ["dtype"]
        if any(saved.get(key) != name for key in keys):
            saved.update(dict.fromkeys(keys, name))
            config_file.write_text(json.dumps(saved, indent=2) + "\n")

    def load_weights_hf_to_megatron(
        self,
        hf_pretrained: PreTrainedCausalLM,
        megatron_model: HybridModel | list[HybridModel],
        *args: Any,
        **kwargs: Any,
    ) -> list[HybridModel]:
        """Load the weights, warning once when an FP32 ``gate_kernel`` is rounded on import."""
        self._warn_if_router_kernel_is_rounded(hf_pretrained, megatron_model)
        return super().load_weights_hf_to_megatron(hf_pretrained, megatron_model, *args, **kwargs)

    def _warn_if_router_kernel_is_rounded(
        self, hf_pretrained: PreTrainedCausalLM, megatron_model: HybridModel | list[HybridModel]
    ) -> None:
        models = megatron_model if isinstance(megatron_model, list) else [megatron_model]
        router = next(
            (
                param
                for model in models
                for name, param in model.named_parameters()
                if name.endswith("mlp.router.weight")
            ),
            None,
        )
        state = getattr(hf_pretrained, "state", None)
        if router is None or router.dtype == torch.float32 or state is None:
            return
        sparse = _layer_types(self.hf_config, "mlp_layer_types", MLP_LAYER_TYPES).index("sparse")
        key = f"layers.{sparse}.feed_forward.gate_kernel"
        if state[key].dtype == torch.float32:
            # A transformers-saved checkpoint stores gate_kernel in FP32; the release stores BF16.
            logger.warning(
                "Ergo import rounds the FP32 gate_kernel tensors of %s to the %s router weight.",
                getattr(hf_pretrained, "model_name_or_path", "the source"),
                router.dtype,
            )

    def build_conversion_tasks(
        self,
        hf_pretrained: PreTrainedCausalLM | PretrainedConfig,
        megatron_model: list[HybridModel],
        weight_dtype: ExportWeightDtype = "source",
        *,
        exclude_module_types: tuple[type[torch.nn.Module], ...] = (),
        exclude_param_patterns: tuple[str, ...] = (),
    ) -> list[WeightConversionTask]:
        """Validate the source format and refuse a ``weight_dtype``, then build the tasks.

        The refusals fire here because ``save_hf_pretrained`` builds the tasks before it streams
        any weight.
        """
        validate_export_weight_dtype(weight_dtype)
        _refuse_weight_dtype(weight_dtype)
        self._check_source_state(hf_pretrained)
        return super().build_conversion_tasks(
            hf_pretrained,
            megatron_model,
            weight_dtype,
            exclude_module_types=exclude_module_types,
            exclude_param_patterns=exclude_param_patterns,
        )

    def stream_weights_megatron_to_hf_quant(self, *args: Any, **kwargs: Any) -> NoReturn:
        """Refuse quantized HF export when it is called, before any tensor is converted."""
        raise NotImplementedError(_QUANTIZED_EXPORT_REFUSAL)

    def _stream_weight_events_megatron_to_hf(
        self,
        megatron_model: HybridModel | list[HybridModel],
        hf_pretrained: PreTrainedCausalLM | PretrainedConfig,
        *,
        cpu: bool = True,
        show_progress: bool = True,
        conversion_tasks: list[WeightConversionTask] | None = None,
        weight_dtype: ExportWeightDtype = "source",
        with_megatron_names: bool = False,
        current_pp_stage_only: bool = False,
    ) -> Iterable[HFWeightTuple | HFSourcedWeightTuple | None]:
        """Export each tensor in its source dtype (FP32 norms and scales, BF16 matrices).

        Overrides the private method because the grouped-expert export skips
        ``maybe_modify_converted_hf_weight``. Supplied tasks bypass ``build_conversion_tasks``, so
        their ``weight_dtype`` and ModelOpt export hooks are refused here.
        """
        for task in conversion_tasks or ():
            if task is None:
                continue
            _refuse_weight_dtype(task.weight_dtype)
            if _is_modelopt_export_hook(task.export_hook):
                raise NotImplementedError(_MODELOPT_EXPORT_REFUSAL)
        events = super()._stream_weight_events_megatron_to_hf(
            megatron_model,
            hf_pretrained,
            cpu=cpu,
            show_progress=show_progress,
            conversion_tasks=conversion_tasks,
            weight_dtype=weight_dtype,
            with_megatron_names=with_megatron_names,
            current_pp_stage_only=current_pp_stage_only,
        )
        dtypes = _source_dtypes(hf_pretrained)
        mxfp4 = _is_mxfp4(getattr(hf_pretrained, "config", hf_pretrained))
        for event in events:
            if isinstance(event, (HFWeightTuple, HFSourcedWeightTuple)):
                dtype = dtypes.get(event[0])
                if mxfp4 and event[0].endswith(_EXPERT_PROJECTIONS):
                    dtype = torch.bfloat16
                weight = event[1]
                if dtype is not None and weight.is_floating_point() and weight.dtype != dtype:
                    event = event._replace(weight=weight.to(dtype))
            yield event

    @staticmethod
    def _check_source_state(hf_pretrained: PreTrainedCausalLM | PretrainedConfig) -> None:
        source = getattr(hf_pretrained, "model_name_or_path", None)
        names = _source_tensor_names(source)
        if not names:
            state_source = getattr(getattr(hf_pretrained, "state", None), "source", None)
            if state_source is not None:
                try:
                    names = list(state_source.get_all_keys())
                except FileNotFoundError as error:
                    logger.debug(
                        "Ergo cannot list the source tensors of %r: %s", state_source, error
                    )
                    names = []
        config = getattr(hf_pretrained, "config", hf_pretrained)
        _check_expert_scales(names, config, source or "the Ergo source")

    def mapping_registry(self) -> MegatronMappingRegistry:
        """Map each raw on-disk key of the release once.

        transformers renames these keys only at load time (``conversion_mapping.py``, ``"ergo"``).
        """
        if self.hf_config is None:
            raise RuntimeError(
                "ErgoBridge.mapping_registry() needs hf_config to lay out the hybrid layers."
            )
        # Replicated for AutoMapping's parallelism detection.
        AutoMapping.register_module_type("ErgoExpertNorm", "replicated")
        AutoMapping.register_module_type("ErgoRouter", "replicated")
        mappings: list = [
            AutoMapping("embedding.word_embeddings.weight", "tok_embeddings.weight"),
            AutoMapping("output_layer.weight", "output.weight"),
            AutoMapping("decoder.final_norm.weight", "norm.weight"),
        ]
        mlp_layer_types = _layer_types(self.hf_config, "mlp_layer_types", MLP_LAYER_TYPES)
        for i, kind in enumerate(mlp_layer_types):
            hf, attn, ffn = f"layers.{i}", f"decoder.layers.{2 * i}", f"decoder.layers.{2 * i + 1}"
            mappings += [
                ReplicatedMapping(f"{attn}.input_layernorm.weight", f"{hf}.attention_norm.weight"),
                ConcatenatedQKVMapping(
                    f"{attn}.self_attention.linear_qkv.weight", f"{hf}.attention.wqkv.weight"
                ),
                ReplicatedMapping(
                    f"{attn}.self_attention.q_layernorm.weight", f"{hf}.attention.q_norm.weight"
                ),
                ReplicatedMapping(
                    f"{attn}.self_attention.k_layernorm.weight", f"{hf}.attention.k_norm.weight"
                ),
                AutoMapping(
                    f"{attn}.self_attention.linear_proj.weight", f"{hf}.attention.wo.weight"
                ),
                ReplicatedMapping(
                    f"{attn}.self_attn_bda.post_norm.weight", f"{hf}.post_attention_norm.weight"
                ),
                ReplicatedMapping(
                    f"{attn}.self_attn_bda.gate", f"{hf}.post_attention_residual.scale"
                ),
                ReplicatedMapping(f"{ffn}.pre_mlp_layernorm.weight", f"{hf}.ffn_norm.weight"),
                ReplicatedMapping(f"{ffn}.mlp_bda.post_norm.weight", f"{hf}.post_ffn_norm.weight"),
                ReplicatedMapping(f"{ffn}.mlp_bda.gate", f"{hf}.post_ffn_residual.scale"),
            ]
            mappings += (
                self._dense_mappings(ffn, hf) if kind == "dense" else self._moe_mappings(ffn, hf)
            )
        return MegatronMappingRegistry(*mappings)

    @staticmethod
    def _dense_mappings(ffn: str, hf: str) -> list:
        # The raw dense weights are stored out x in, as Megatron's.
        return [
            AutoMapping(
                f"{ffn}.mlp.linear_fc1.weight", f"{hf}.feed_forward.up.weight", permute_dims=None
            ),
            AutoMapping(
                f"{ffn}.mlp.linear_fc2.weight", f"{hf}.feed_forward.down.weight", permute_dims=None
            ),
        ]

    @staticmethod
    def _moe_mappings(ffn: str, hf: str) -> list:
        ff = f"{hf}.feed_forward"
        experts = f"{ffn}.mlp.experts"
        return [
            # The router kernel and the shared-expert matrices are stored in x out.
            AutoMapping(f"{ffn}.mlp.router.weight", f"{ff}.gate_kernel", permute_dims=(1, 0)),
            ReplicatedMapping(f"{ffn}.mlp.router.expert_bias", f"{ff}.router_bias"),
            # Grouped-GEMM expert names, then SequentialMLP's (local_experts.{e}).
            ErgoExpertStackMapping(
                f"{experts}.linear_fc1.weight*", f"{ff}.up_proj", permute_dims=(1, 0)
            ),
            ErgoExpertStackMapping(
                f"{experts}.linear_fc2.weight*", f"{ff}.down_proj", permute_dims=(1, 0)
            ),
            ErgoExpertStackMapping(
                f"{experts}.local_experts.*.linear_fc1.weight", f"{ff}.up_proj", permute_dims=(1, 0)
            ),
            ErgoExpertStackMapping(
                f"{experts}.local_experts.*.linear_fc2.weight",
                f"{ff}.down_proj",
                permute_dims=(1, 0),
            ),
            # Both expert backends name the expert norm linear_fc2_norm, so one mapping serves both.
            # FIXME: Drop the weight{e} name once conversion has an EP rule for expert norms.
            ErgoExpertRowMapping(
                f"{experts}.linear_fc2_norm.weight*",
                f"{ff}.expert_output_norm.scale",
                permute_dims=None,
            ),
            AutoMapping(
                f"{ffn}.mlp.shared_experts.linear_fc1.weight",
                f"{ff}.shared_up_proj",
                permute_dims=(1, 0),
            ),
            AutoMapping(
                f"{ffn}.mlp.shared_experts.linear_fc2.weight",
                f"{ff}.shared_down_proj",
                permute_dims=(1, 0),
            ),
            ReplicatedMapping(
                f"{ffn}.mlp.shared_experts.post_norm.weight",
                f"{ff}.shared_expert_output_norm.scale",
            ),
        ]
