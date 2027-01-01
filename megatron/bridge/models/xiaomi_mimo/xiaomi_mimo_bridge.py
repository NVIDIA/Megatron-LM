# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""HF conversion for the xiaomi-mimo V2 text backbone."""

import copy
import json

import torch
import torch.nn.functional as F

from megatron.bridge.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.conversion.param_mapping import (
    AutoMapping,
    ColumnParallelMapping,
    GatedMLPMapping,
    ReplicatedMapping,
)
from megatron.bridge.conversion.quantization_utils import (
    dequantize_fp8_scale_inv,
    dequantize_mxfp4_e2m1_packed,
)
from megatron.bridge.models.xiaomi_mimo.modeling.attention import xiaomi_mimo_stack_spec
from megatron.bridge.models.xiaomi_mimo.xiaomi_mimo_config import (
    XiaomiMiMoModelConfig,
    XiaomiMiMoTransformerConfig,
)
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.transformer.enums import AttnBackend


class XiaomiMiMoQKVMapping(ColumnParallelMapping):
    """Reorder concatenated HF Q/K/V into KV-group blocks before TP sharding."""

    def __init__(self, megatron_param, hf_param, *, heads, groups, qk_dim, v_dim) -> None:
        super().__init__(megatron_param, hf_param)
        self.heads, self.groups, self.qk_dim, self.v_dim = heads, groups, qk_dim, v_dim

    def local_hf_param_specs(self, global_param_name: str | None = None) -> tuple:
        """Grouped QKV rows require conversion to the contiguous HF projection order."""
        return ()

    def local_mxfp8_params(self, weight, weight_scale, *, global_param_name, megatron_module):
        """Direct MXFP8 transport cannot preserve the interleaved QKV row layout."""
        raise ValueError(f"{global_param_name}: interleaved QKV requires normal Bridge export.")

    def resolve(self, captures):
        megatron, hf = self._resolve_names(captures)
        return type(self)(
            megatron, hf, heads=self.heads, groups=self.groups, qk_dim=self.qk_dim, v_dim=self.v_dim
        )

    def interleave(self, weight):
        """Place each KV group's query rows, key rows and value rows together."""
        q, k, v = weight.split(
            (self.heads * self.qk_dim, self.groups * self.qk_dim, self.groups * self.v_dim), dim=0
        )
        tail = weight.shape[1:]
        return torch.cat([x.reshape(self.groups, -1, *tail) for x in (q, k, v)], dim=1).reshape_as(
            weight
        )

    def uninterleave(self, weight):
        """Restore the native HF concatenation after gathering TP shards."""
        tail = weight.shape[1:]
        pieces = weight.reshape(self.groups, -1, *tail).split(
            (self.heads // self.groups * self.qk_dim, self.qk_dim, self.v_dim), dim=1
        )
        return torch.cat([x.reshape(-1, *tail) for x in pieces], dim=0)

    def split_output_rows(self, rows, config, *, tp_size):
        """The gathered LoRA B has the same KV-group row order as the base weight."""
        return {self.hf_param: self.uninterleave(rows)}

    def hf_to_megatron(self, hf_weights, megatron_module):
        if hf_weights is not None:
            hf_weights = self.interleave(hf_weights)
        return super().hf_to_megatron(hf_weights, megatron_module)

    def megatron_to_hf(self, megatron_weights, megatron_module):
        return {
            k: self.uninterleave(v)
            for k, v in super().megatron_to_hf(megatron_weights, megatron_module).items()
        }

    def megatron_to_hf_quant(
        self,
        megatron_weights,
        megatron_module,
        quantization_checker,
        quant_fn,
        quant_block_size=None,
    ):
        """Use ordinary export unless the caller requests quantization of the QKV projection."""
        if quantization_checker(str(self.megatron_param)):
            raise ValueError(
                f"{self.megatron_param}: quantized QKV export does not support interleaved rows. "
                "Exclude this projection from quantization or use the floating-point HF export."
            )
        return self.megatron_to_hf(megatron_weights, megatron_module)


@MegatronModelBridge.register_bridge(
    source="MiMoV2ForCausalLM", target=HybridModel, model_type="mimo_v2"
)
class XiaomiMiMoBridge(MegatronModelBridge):
    """Convert the selected language model; perception and drafter are out of scope."""

    MODEL_CONFIG_CLASS = XiaomiMiMoModelConfig
    DEQUANTIZED_SOURCE_KEY_SUFFIXES = ("_scale_inv", "_scale")

    @staticmethod
    def _cast_export_weight_dtype(weights, weight_dtype):
        """Preserve the routing correction bias when exporting low-precision weights."""
        converted = MegatronModelBridge._cast_export_weight_dtype(weights, weight_dtype)
        for name, value in weights.items():
            if name.endswith(".mlp.gate.e_score_correction_bias"):
                converted[name] = value.float()
        return converted

    def hf_config_to_model_config(self, hf_config):
        source = hf_config.to_dict()
        if source.get("vision_config") or source.get("audio_config"):
            raise ValueError(
                "xiaomi-mimo initially supports the language backbone; use text_only=True."
            )
        if source.get("attention_projection_layout", "split") != "fused_qkv":
            raise ValueError(
                "This xiaomi-mimo bridge currently requires fused_qkv source projections."
            )
        if source.get("hidden_act") != "silu" or source.get("attention_bias", False):
            raise ValueError("xiaomi-mimo requires bias-free SwiGLU blocks.")
        if source.get("n_shared_experts") or source.get("scoring_func") != "sigmoid":
            raise ValueError("xiaomi-mimo requires sigmoid routing without shared experts.")
        if (
            source.get("n_group", 1) != 1
            or source.get("topk_group", 1) != 1
            or not source.get("norm_topk_prob")
        ):
            raise ValueError(
                "xiaomi-mimo initially supports normalized top-k routing with one expert group."
            )
        scale = source.get("routed_scaling_factor")
        if scale == 0:
            raise ValueError("xiaomi-mimo requires a nonzero routed_scaling_factor.")
        rope = source.get("rope_parameters") or {}
        if rope.get("rope_type", "default") != "default":
            raise ValueError("xiaomi-mimo initially supports default partial RoPE.")
        dtype = self.dtype_from_hf(hf_config, default=torch.bfloat16)
        n = source["num_hidden_layers"]
        t = XiaomiMiMoTransformerConfig(
            num_layers=2 * n,
            hidden_size=source["hidden_size"],
            num_attention_heads=source["num_attention_heads"],
            num_query_groups=source["num_key_value_heads"],
            kv_channels=source["head_dim"],
            ffn_hidden_size=source["intermediate_size"],
            normalization="RMSNorm",
            layernorm_epsilon=source["layernorm_epsilon"],
            gated_linear_unit=True,
            activation_func=F.silu,
            add_bias_linear=False,
            add_qkv_bias=False,
            hidden_dropout=0.0,
            attention_dropout=source.get("attention_dropout", 0.0),
            num_moe_experts=source["n_routed_experts"],
            moe_router_topk=source["num_experts_per_tok"],
            moe_ffn_hidden_size=source["moe_intermediate_size"],
            moe_grouped_gemm=True,
            moe_router_score_function="sigmoid",
            moe_router_dtype="fp32",
            moe_router_enable_expert_bias=True,
            moe_router_bias_update_rate=0.0,
            moe_router_topk_scaling_factor=1.0 if scale is None else scale,
            moe_router_load_balancing_type="none",
            moe_aux_loss_coeff=0.0,
            moe_token_dispatcher_type="alltoall",
            expert_tensor_parallel_size=1,
            params_dtype=dtype,
            bf16=dtype == torch.bfloat16,
            fp16=dtype == torch.float16,
            init_method_std=source["initializer_range"],
            transformer_impl="transformer_engine",
            attention_backend=AttnBackend.fused,
            cuda_graph_impl="none",
            xiaomi_mimo_swa_pattern=list(source["hybrid_layer_pattern"]),
            xiaomi_mimo_moe_pattern=list(source["moe_layer_freq"]),
            xiaomi_mimo_swa_heads=source["swa_num_attention_heads"],
            xiaomi_mimo_swa_groups=source["swa_num_key_value_heads"],
            xiaomi_mimo_swa_head_dim=source["swa_head_dim"],
            xiaomi_mimo_value_dim=source["v_head_dim"],
            xiaomi_mimo_swa_value_dim=source["swa_v_head_dim"],
            xiaomi_mimo_rotary_fraction=rope.get(
                "partial_rotary_factor", source["partial_rotary_factor"]
            ),
            xiaomi_mimo_global_rope_base=rope.get("rope_theta", source["rope_theta"]),
            xiaomi_mimo_swa_rope_base=source["swa_rope_theta"],
            xiaomi_mimo_window=source["sliding_window"],
            xiaomi_mimo_value_scale=source.get("attention_value_scale", 1.0),
            xiaomi_mimo_swa_sink=source.get("add_swa_attention_sink_bias", False),
            xiaomi_mimo_global_sink=source.get("add_full_attention_sink_bias", False),
        )
        return XiaomiMiMoModelConfig(
            transformer=t,
            hf_config=copy.deepcopy(source),
            hf_model_text_only=True,
            vocab_size=source["vocab_size"],
            seq_length=source["max_position_embeddings"],
            share_embeddings_and_output_weights=source.get("tie_word_embeddings", False),
            should_pad_vocab=True,
            make_vocab_size_divisible_by=128,
            hybrid_layer_pattern="".join("*E" if m else "*-" for m in t.xiaomi_mimo_moe_pattern),
            hybrid_stack_spec=xiaomi_mimo_stack_spec,
            position_embedding_type="none",
        )

    @classmethod
    def megatron_to_hf_config(cls, model_config):
        source = copy.deepcopy(model_config.hf_config)
        t = model_config.transformer
        fields = {
            "hidden_size": "hidden_size",
            "intermediate_size": "ffn_hidden_size",
            "num_attention_heads": "num_attention_heads",
            "num_key_value_heads": "num_query_groups",
            "head_dim": "kv_channels",
            "layernorm_epsilon": "layernorm_epsilon",
            "n_routed_experts": "num_moe_experts",
            "num_experts_per_tok": "moe_router_topk",
            "moe_intermediate_size": "moe_ffn_hidden_size",
            "initializer_range": "init_method_std",
            "attention_dropout": "attention_dropout",
            "routed_scaling_factor": "moe_router_topk_scaling_factor",
            "hybrid_layer_pattern": "xiaomi_mimo_swa_pattern",
            "moe_layer_freq": "xiaomi_mimo_moe_pattern",
            "swa_num_attention_heads": "xiaomi_mimo_swa_heads",
            "swa_num_key_value_heads": "xiaomi_mimo_swa_groups",
            "swa_head_dim": "xiaomi_mimo_swa_head_dim",
            "v_head_dim": "xiaomi_mimo_value_dim",
            "swa_v_head_dim": "xiaomi_mimo_swa_value_dim",
            "partial_rotary_factor": "xiaomi_mimo_rotary_fraction",
            "rope_theta": "xiaomi_mimo_global_rope_base",
            "swa_rope_theta": "xiaomi_mimo_swa_rope_base",
            "sliding_window": "xiaomi_mimo_window",
            "attention_value_scale": "xiaomi_mimo_value_scale",
            "add_swa_attention_sink_bias": "xiaomi_mimo_swa_sink",
            "add_full_attention_sink_bias": "xiaomi_mimo_global_sink",
        }
        source.update({key: copy.deepcopy(getattr(t, value)) for key, value in fields.items()})
        source.update(
            num_hidden_layers=len(t.xiaomi_mimo_swa_pattern),
            vocab_size=model_config.vocab_size,
            max_position_embeddings=model_config.seq_length,
            tie_word_embeddings=model_config.share_embeddings_and_output_weights,
        )
        source["rope_parameters"] = {
            **(source.get("rope_parameters") or {}),
            "rope_type": "default",
            "rope_theta": t.xiaomi_mimo_global_rope_base,
            "partial_rotary_factor": t.xiaomi_mimo_rotary_fraction,
        }
        source.pop("quantization_config", None)
        source.pop("xiaomi_mimo_checkpoint_tp_size", None)
        source["dtype"] = str(model_config.transformer.params_dtype).removeprefix("torch.")
        source["vision_config"] = None
        source["audio_config"] = None
        source["num_nextn_predict_layers"] = 0
        return source

    def postprocess_hf_export_artifacts(self, path):
        """A dequantized text export must not request the source quantizer on reload."""
        config_path = path / "config.json"
        config = json.loads(config_path.read_text())
        config.pop("quantization_config", None)
        config.pop("xiaomi_mimo_checkpoint_tp_size", None)
        config.update(vision_config=None, audio_config=None, num_nextn_predict_layers=0)
        config_path.write_text(json.dumps(config, indent=2) + "\n")
        # The published remote class does not declare the checkpoint's FP32
        # routing bias. Without a strict loader policy, dtype=BF16 rounds it
        # during reload and changes expert selection. Keep the computation intact.
        modeling_path = path / "modeling_mimo_v2.py"
        marker = "preserve checkpoint routing-bias precision."
        if not modeling_path.is_file():
            # Config-only exports have no remote modeling code to update.
            return
        source = modeling_path.read_text()
        if marker not in source:
            source += (
                f"\n\n# xiaomi-mimo Bridge: {marker}\n"
                "MiMoV2Model._keep_in_fp32_modules_strict = {\"e_score_correction_bias\"}\n"
                "MiMoV2ForCausalLM._keep_in_fp32_modules_strict = {\"e_score_correction_bias\"}\n"
            )
            modeling_path.write_text(source)

    def text_only_pretrained(self, hf_pretrained):
        from megatron.bridge.models.xiaomi_mimo.text_only import select_text_pretrained

        return select_text_pretrained(hf_pretrained)

    @staticmethod
    def get_hf_import_param_names(hf_param, available_hf_param_names=None):
        required = list(
            MegatronModelBridge.get_hf_import_param_names(hf_param, available_hf_param_names)
        )
        if available_hf_param_names is not None:
            names = [hf_param] if isinstance(hf_param, str) else hf_param.values()
            required.extend(
                name + "_scale" for name in names if name + "_scale" in available_hf_param_names
            )
        return tuple(dict.fromkeys(required))

    def maybe_modify_loaded_hf_weight(self, hf_param, hf_state_dict):
        if isinstance(hf_param, dict):
            return {
                key: self.maybe_modify_loaded_hf_weight(value, hf_state_dict)
                for key, value in hf_param.items()
            }
        weight = hf_state_dict[hf_param]
        if weight.dtype == torch.float8_e4m3fn and hf_param.endswith("self_attn.qkv_proj.weight"):
            tp = getattr(self.hf_config, "xiaomi_mimo_checkpoint_tp_size", None)
            if tp is None:
                raise ValueError(
                    "FP8 xiaomi-mimo QKV requires source checkpoint TP metadata; use text_only=True."
                )
            layer = int(hf_param.split(".")[2])
            c = self.hf_config
            swa = c.hybrid_layer_pattern[layer]
            heads, groups = (
                (c.swa_num_attention_heads, c.swa_num_key_value_heads)
                if swa
                else (c.num_attention_heads, c.num_key_value_heads)
            )
            qk, value = (c.swa_head_dim, c.swa_v_head_dim) if swa else (c.head_dim, c.v_head_dim)
            if heads % tp or groups % tp or weight.shape[0] % tp:
                raise ValueError(
                    "xiaomi-mimo source TP must divide query and KV heads without replication."
                )
            sizes = (heads // tp * qk, groups // tp * qk, groups // tp * value)
            scale = hf_state_dict[hf_param + "_scale_inv"]
            if scale.shape[0] % tp:
                raise ValueError("xiaomi-mimo QKV scale rows must divide source TP.")
            # Source storage is [Q0 K0 V0 Q1 K1 V1 ...], with a separate
            # block-128 scale grid per source shard. The HF module expects Q/K/V.
            pieces = [
                dequantize_fp8_scale_inv(w, s, name=hf_param).split(sizes, dim=0)
                for w, s in zip(weight.chunk(tp), scale.chunk(tp))
            ]
            return torch.cat([torch.cat([part[i] for part in pieces]) for i in range(3)])
        if weight.dtype in (torch.uint8, torch.int8):
            scale_key = hf_param + "_scale"
            if scale_key not in hf_state_dict:
                raise ValueError(f"Packed xiaomi-mimo weight has no scale: {hf_param}")
            return dequantize_mxfp4_e2m1_packed(weight, hf_state_dict[scale_key])
        return weight

    def mapping_registry(self):
        c = self.hf_config
        mappings = [
            AutoMapping("embedding.word_embeddings.weight", "model.embed_tokens.weight"),
            AutoMapping("output_layer.weight", "lm_head.weight"),
            ReplicatedMapping("decoder.final_norm.weight", "model.norm.weight"),
        ]
        for i, swa in enumerate(c.hybrid_layer_pattern):
            hf = f"model.layers.{i}"
            attention, mlp = f"decoder.layers.{2*i}", f"decoder.layers.{2*i+1}"
            heads = c.swa_num_attention_heads if swa else c.num_attention_heads
            groups = c.swa_num_key_value_heads if swa else c.num_key_value_heads
            qk, value = (c.swa_head_dim, c.swa_v_head_dim) if swa else (c.head_dim, c.v_head_dim)
            mappings.extend(
                [
                    XiaomiMiMoQKVMapping(
                        f"{attention}.self_attention.linear_qkv.weight",
                        f"{hf}.self_attn.qkv_proj.weight",
                        heads=heads,
                        groups=groups,
                        qk_dim=qk,
                        v_dim=value,
                    ),
                    AutoMapping(
                        f"{attention}.self_attention.linear_proj.weight",
                        f"{hf}.self_attn.o_proj.weight",
                    ),
                    ReplicatedMapping(
                        f"{attention}.input_layernorm.weight", f"{hf}.input_layernorm.weight"
                    ),
                ]
            )
            if c.add_swa_attention_sink_bias if swa else c.add_full_attention_sink_bias:
                mappings.append(
                    ColumnParallelMapping(
                        f"{attention}.self_attention.core_attention.softmax_offset",
                        f"{hf}.self_attn.attention_sink_bias",
                    )
                )
            if c.moe_layer_freq[i]:
                mappings.extend(
                    [
                        ReplicatedMapping(
                            f"{mlp}.pre_mlp_layernorm.weight",
                            f"{hf}.post_attention_layernorm.weight",
                        ),
                        ReplicatedMapping(f"{mlp}.mlp.router.weight", f"{hf}.mlp.gate.weight"),
                        ReplicatedMapping(
                            f"{mlp}.mlp.router.expert_bias",
                            f"{hf}.mlp.gate.e_score_correction_bias",
                        ),
                        GatedMLPMapping(
                            f"{mlp}.mlp.experts.linear_fc1.weight*",
                            gate=f"{hf}.mlp.experts.*.gate_proj.weight",
                            up=f"{hf}.mlp.experts.*.up_proj.weight",
                        ),
                        AutoMapping(
                            f"{mlp}.mlp.experts.linear_fc2.weight*",
                            f"{hf}.mlp.experts.*.down_proj.weight",
                        ),
                    ]
                )
            else:
                mappings.extend(
                    [
                        ReplicatedMapping(
                            f"{mlp}.mlp.linear_fc1.layer_norm_weight",
                            f"{hf}.post_attention_layernorm.weight",
                        ),
                        GatedMLPMapping(
                            f"{mlp}.mlp.linear_fc1.weight",
                            gate=f"{hf}.mlp.gate_proj.weight",
                            up=f"{hf}.mlp.up_proj.weight",
                        ),
                        AutoMapping(f"{mlp}.mlp.linear_fc2.weight", f"{hf}.mlp.down_proj.weight"),
                    ]
                )
        return MegatronMappingRegistry(*mappings)
