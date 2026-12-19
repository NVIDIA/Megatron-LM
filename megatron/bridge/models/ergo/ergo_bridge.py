# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Checkpoint conversion for the published Amazon-FMR Ergo model family.

Dense projections use PyTorch layout. Shared experts and routers are transposed.
Routed BF16 experts use [expert, in, out] and MXFP4 experts use [expert, out,
packed in] with one E8M0 exponent per 32 input values.
"""

import json
from pathlib import Path

import torch
from transformers import ErgoConfig, ErgoForCausalLM

from megatron.bridge.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.conversion.param_mapping import (
    AutoMapping,
    ConcatenatedQKVMapping,
    DirectMapping,
    ReplicatedMapping,
)
from megatron.bridge.conversion.quantization_utils import dequantize_mxfp4_e2m1_packed
from megatron.bridge.models.ergo.ergo_config import ErgoModelConfig
from megatron.bridge.utils.common import extract_expert_number_from_param
from megatron.core.activations import squared_relu
from megatron.core.models.hybrid.hybrid_model import HybridModel

_EXPERT_PROJECTIONS = (".feed_forward.up_proj", ".feed_forward.down_proj")


class _ExpertMapping(ReplicatedMapping):
    """Gather one TP1 expert per rank, merging them into Ergo's leading expert axis."""

    is_grouped_export = True

    @property
    def group_key(self):
        return self.hf_param

    def megatron_to_hf(self, megatron_weights, megatron_module):
        # Transpose each projection before the EP gather. Norm vectors keep their shape.
        if megatron_weights is not None and megatron_weights.ndim == 2:
            megatron_weights = megatron_weights.T.contiguous()
        return super().megatron_to_hf(megatron_weights, megatron_module)

    def local_hf_param_specs(self, global_param_name=None):
        # A single expert is not a view of the grouped HF parameter.
        return ()

    def hf_to_megatron(self, hf_weights, megatron_module):
        """Select the global expert before transposing or decoding its packed projection."""
        expert = extract_expert_number_from_param(self.megatron_param)
        num_experts = self._get_config(megatron_module).num_moe_experts
        packed = isinstance(hf_weights, dict)
        weights = hf_weights["weight"] if packed else hf_weights
        if weights.size(0) != num_experts:
            raise ValueError(
                f"Expected {num_experts} experts in {self.hf_param}, got {weights.size(0)}"
            )
        weight = weights[expert]
        if not packed:
            return weight.T if weight.ndim == 2 else weight

        # MXFP4 stores [expert, out, packed in], with one E8M0 scale per 32 values.
        scales = hf_weights["scale"]
        if weights.ndim not in (3, 4) or (weights.ndim == 4 and weights.size(-1) != 16):
            raise ValueError(f"Invalid MXFP4 shape for {self.hf_param}: {weights.shape}")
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

    def gather_from_ep_ranks(self, megatron_weights, megatron_module, hf_param_name):
        # All EP ranks contribute to a single HF tensor with a leading expert
        # axis. Allocate that batch once, avoiding repeated concatenation of
        # increasingly large projections as each rank is appended.
        if self.ep_size == 1:
            return {hf_param_name: megatron_weights}
        source = megatron_weights.contiguous()
        batch = source.new_empty((self.ep_size, *source.shape))
        torch.distributed.all_gather_into_tensor(
            batch.view(-1), source.view(-1), group=self.ep_group
        )
        return {hf_param_name: batch}


@MegatronModelBridge.register_bridge(source=ErgoForCausalLM, target=HybridModel, model_type="ergo")
class ErgoBridge(MegatronModelBridge):
    """Build a trainable Ergo and import the released raw MXFP4 or BF16 checkpoints."""

    MODEL_CONFIG_CLASS = ErgoModelConfig
    DEQUANTIZED_SOURCE_KEY_SUFFIXES = (".up_proj_scale", ".down_proj_scale")

    def hf_config_to_model_config_kwargs(self, hf_config: ErgoConfig):
        cfg = super().hf_config_to_model_config_kwargs(hf_config)
        num_layers = hf_config.num_hidden_layers
        every = hf_config.global_attention_every_n_layers
        if every < 1 or not (0 <= hf_config.num_dense_blocks <= num_layers):
            raise ValueError("Invalid Ergo attention frequency or dense block count.")
        if getattr(hf_config, "moe_latent_size", 0) or not getattr(
            hf_config, "moe_expert_output_rms_norm", True
        ):
            raise ValueError("Ergo requires non-latent experts with output RMSNorm.")
        if getattr(hf_config, "moe_routing_method", "sigmoid_topk") != "sigmoid_topk":
            raise ValueError("Ergo only supports sigmoid_topk routing.")
        if getattr(hf_config, "source_tp_size", 1) != 1:
            raise ValueError(
                "Only the published single-source-TP Ergo checkpoint layout is supported."
            )
        full = [int((i + 1) % every == 0) for i in range(num_layers)]
        pattern = "*-" * hf_config.num_dense_blocks + "*E" * (
            num_layers - hf_config.num_dense_blocks
        )
        if hf_config.layer_types != [
            "full_attention" if flag else "sliding_attention" for flag in full
        ]:
            raise ValueError("Ergo layer_types must match global_attention_every_n_layers.")
        if hf_config.mlp_layer_types != [
            "dense" if symbol == "-" else "sparse" for symbol in pattern[1::2]
        ]:
            raise ValueError("Ergo mlp_layer_types must match num_dense_blocks.")
        window = hf_config.sliding_window
        rope_params = getattr(hf_config, "rope_parameters", None) or {}
        rope = rope_params.get("sliding_attention", rope_params) or {}
        cfg.update(
            num_layers=len(pattern),
            hybrid_layer_pattern=pattern,
            is_hybrid_model=True,
            normalization="RMSNorm",
            activation_func=squared_relu,
            gated_linear_unit=False,
            params_dtype=torch.bfloat16,
            bf16=True,
            fp16=False,
            logit_dtype=torch.float32,
            add_bias_linear=False,
            add_qkv_bias=False,
            qk_layernorm=True,
            share_embeddings_and_output_weights=False,
            position_embedding_type="rope",
            rotary_base=getattr(hf_config, "rope_theta", None) or rope.get("rope_theta", 1_000_000),
            rotary_interleaved=True,
            apply_rope_fusion=False,
            window_size=(window - 1, 0),
            window_attn_skip_freq=[
                flag for global_attention in full for flag in (1 - global_attention, 0)
            ],
            no_rope_freq=[flag for global_attention in full for flag in (global_attention, 0)],
            ergo_global_attention_scale=hf_config.global_attention_scale,
            ffn_hidden_size=hf_config.first_dense_intermediate_size,
            moe_layer_freq=[int(symbol == "E") for symbol in pattern],
            moe_shared_expert_intermediate_size=hf_config.shared_intermediate_size,
            moe_shared_expert_overlap=False,
            moe_grouped_gemm=True,
            moe_single_grouped_weight=False,
            expert_tensor_parallel_size=1,
            moe_router_score_function="sigmoid",
            moe_router_topk_scaling_factor=hf_config.moe_routed_scaling_factor,
            moe_router_enable_expert_bias=True,
            moe_router_bias_update_rate=0.0,
            moe_router_load_balancing_type="none",
            moe_router_dtype="fp32",
            moe_aux_loss_coeff=0.0,
            moe_token_dispatcher_type="alltoall",
            moe_apply_probs_on_input=False,
            fp32_residual_connection=True,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            bias_activation_fusion=False,
            bias_dropout_fusion=False,
            use_te_activation_func=False,
            should_pad_vocab=False,
        )
        return cfg

    @classmethod
    def megatron_to_hf_config(cls, config):
        """Serialize the raw checkpoint's periodic attention and prefix of dense MLPs."""
        hf = super().megatron_to_hf_config(config)
        pattern = config.hybrid_layer_pattern.replace("|", "")
        if (
            len(pattern) != config.num_layers
            or len(pattern) % 2
            or any(
                pattern[i] != "*" or pattern[i + 1] not in "-E" for i in range(0, len(pattern), 2)
            )
        ):
            raise ValueError("Ergo requires alternating attention and dense or MoE Hybrid layers.")
        blocks = len(pattern) // 2
        global_layers = [i + 1 for i, flag in enumerate(config.no_rope_freq[::2]) if flag]
        freq = global_layers[0] if global_layers else blocks + 1
        if global_layers != list(range(freq, blocks + 1, freq)):
            raise ValueError("The Ergo checkpoint format requires periodic global attention.")
        mlps = pattern[1::2]
        dense = mlps.count("-")
        if mlps != "-" * dense + "E" * (blocks - dense):
            raise ValueError("The Ergo checkpoint format requires a dense prefix followed by MoE.")
        hf.update(
            num_hidden_layers=blocks,
            first_dense_intermediate_size=config.ffn_hidden_size,
            num_dense_blocks=dense,
            intermediate_size=config.moe_ffn_hidden_size,
            moe_intermediate_size=config.moe_ffn_hidden_size,
            shared_intermediate_size=config.moe_shared_expert_intermediate_size,
            local_attention_window=config.window_size[0] + 1,
            global_attention_every_n_layers=freq,
            global_attention_scale=config.ergo_global_attention_scale,
            moe_routed_scaling_factor=config.moe_router_topk_scaling_factor,
            moe_expert_output_rms_norm=True,
            source_tp_size=1,
        )
        return hf

    @staticmethod
    def _cast_export_weight_dtype(weights, weight_dtype):
        if weight_dtype != "source":
            return MegatronModelBridge._cast_export_weight_dtype(weights, weight_dtype)

        # V2 exposes FP32 optimizer master weights. Preserve FP32 routing, embeddings,
        # gains and residuals, and restore each projected matrix's checkpoint dtype.
        def projection(key):
            return key == "output.weight" or key.endswith(
                (
                    ".wqkv.weight",
                    ".wo.weight",
                    ".down.weight",
                    ".up.weight",
                    ".up_proj",
                    ".down_proj",
                    ".shared_up_proj",
                    ".shared_down_proj",
                )
            )

        return {
            name: tensor.to(torch.bfloat16 if projection(name) else torch.float32)
            for name, tensor in weights.items()
        }

    def mapping_registry(self):
        """Map HF block i to Hybrid attention slot 2i and MLP slot 2i + 1."""
        if self.hf_config is None:
            raise ValueError(
                "Ergo conversion requires the source block count and dense-block prefix."
            )
        AutoMapping.register_module_type("ErgoRouter", "replicated")
        mappings = [
            AutoMapping("embedding.word_embeddings.weight", "tok_embeddings.weight"),
            DirectMapping("decoder.final_norm.weight", "norm.weight"),
            AutoMapping("output_layer.weight", "output.weight"),
        ]
        for block in range(self.hf_config.num_hidden_layers):
            raw = f"layers.{block}."
            attention = f"decoder.layers.{2 * block}."
            mlp = f"decoder.layers.{2 * block + 1}."
            mappings.append(
                ConcatenatedQKVMapping(
                    attention + "self_attention.linear_qkv.weight", raw + "attention.wqkv.weight"
                )
            )
            mappings.append(
                AutoMapping(
                    attention + "self_attention.linear_proj.weight", raw + "attention.wo.weight"
                )
            )
            for prefix, megatron, source in (
                (attention, "self_attention.q_layernorm.weight", "attention.q_norm.weight"),
                (attention, "self_attention.k_layernorm.weight", "attention.k_norm.weight"),
                (attention, "input_layernorm.weight", "attention_norm.weight"),
                (attention, "self_attn_bda.post_norm.weight", "post_attention_norm.weight"),
                (attention, "self_attn_bda.scale", "post_attention_residual.scale"),
                (mlp, "pre_mlp_layernorm.weight", "ffn_norm.weight"),
                (mlp, "mlp_bda.post_norm.weight", "post_ffn_norm.weight"),
                (mlp, "mlp_bda.scale", "post_ffn_residual.scale"),
            ):
                mappings.append(DirectMapping(prefix + megatron, raw + source))

            ffn = raw + "feed_forward."
            if block < self.hf_config.num_dense_blocks:
                mappings.extend(
                    (
                        AutoMapping(mlp + "mlp.linear_fc1.weight", ffn + "up.weight"),
                        AutoMapping(mlp + "mlp.linear_fc2.weight", ffn + "down.weight"),
                    )
                )
                continue
            for megatron, source in (
                ("mlp.router.weight", "gate_kernel"),
                ("mlp.shared_experts.linear_fc1.weight", "shared_up_proj"),
                ("mlp.shared_experts.linear_fc2.weight", "shared_down_proj"),
            ):
                mappings.append(AutoMapping(mlp + megatron, ffn + source, permute_dims=(1, 0)))
            mappings.extend(
                (
                    DirectMapping(mlp + "mlp.router.expert_bias", ffn + "router_bias"),
                    DirectMapping(
                        mlp + "mlp.shared_experts.post_norm.weight",
                        ffn + "shared_expert_output_norm.scale",
                    ),
                    _ExpertMapping(mlp + "mlp.experts.linear_fc1.weight*", ffn + "up_proj"),
                    _ExpertMapping(mlp + "mlp.experts.linear_fc2.weight*", ffn + "down_proj"),
                    _ExpertMapping(
                        mlp + "mlp.experts.local_experts.*.post_norm.weight",
                        ffn + "expert_output_norm.scale",
                    ),
                )
            )
        return MegatronMappingRegistry(*mappings)

    @staticmethod
    def get_hf_import_param_names(hf_param, available_hf_param_names=None):
        names = MegatronModelBridge.get_hf_import_param_names(hf_param, available_hf_param_names)
        if isinstance(hf_param, str) and hf_param.endswith(_EXPERT_PROJECTIONS):
            scale = hf_param + "_scale"
            if available_hf_param_names is not None and scale in available_hf_param_names:
                return tuple(dict.fromkeys((*names, scale)))
        return names

    def maybe_modify_loaded_hf_weight(self, hf_param, hf_state_dict):
        """Keep the packed expert bank and its scales together until the mapping selects a row."""
        if isinstance(hf_param, str) and hf_param.endswith(_EXPERT_PROJECTIONS):
            scale = hf_param + "_scale"
            quant = getattr(self.hf_config, "quantization_config", None) or {}
            if hasattr(quant, "to_dict"):
                quant = quant.to_dict()
            if quant and quant.get("quant_method") != "mxfp4":
                raise ValueError(f"Unsupported Ergo quantization: {quant}.")
            if quant or scale in hf_state_dict:
                return {"weight": hf_state_dict[hf_param], "scale": hf_state_dict[scale]}
        return super().maybe_modify_loaded_hf_weight(hf_param, hf_state_dict)

    def postprocess_hf_export_artifacts(self, path: Path):
        """Describe the dequantized weights using the export config's floating dtype."""
        config = path / "config.json"
        with config.open() as stream:
            data = json.load(stream)
        data.pop("quantization_config", None)
        data["torch_dtype"] = data.get("dtype") or data.get("torch_dtype") or "bfloat16"
        config.write_text(json.dumps(data, indent=2) + "\n")
