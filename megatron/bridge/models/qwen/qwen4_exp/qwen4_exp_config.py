# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c436ee3a9a484643e40cc6814dcd1e531073ef/src/megatron/bridge/models/qwen/modeling_qwen4_exp/model_config.py
# and the Qwen4ExpVLModelConfig of https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c436ee3a9a484643e40cc6814dcd1e531073ef/src/megatron/bridge/models/qwen/modeling_qwen4_exp/vl_model.py
# Source license: Apache-2.0.

"""Declarative configuration for the Qwen4-Exp language and vision-language models."""

from dataclasses import InitVar, dataclass
from typing import Any, ClassVar

import torch

from megatron.bridge.models.common.base import (
    ModelConfig,
    ModelConfigOverrideMixin,
    _TransformerOwnedField,
)
from megatron.bridge.models.common.transformer_config import TransformerConfig
from megatron.bridge.utils.activation_map import callable_to_str, str_to_callable
from megatron.training.models.hybrid import HybridModelConfig


@dataclass
class Qwen4ExpTransformerConfig(TransformerConfig):
    """Transformer settings for QSA, gated residuals and lexical embeddings."""

    hetereogenous_dist_checkpoint: bool = True
    qwen4_mrope: bool = False
    apply_rotary_pos_emb_in_fp32: bool = False
    linear_attention_output_gate_activation: str | None = None
    mhc_variant: str = "gated_residual"
    mhc_gated_residual_rank: int | None = None
    qsa_indexer_n_heads: int | None = None
    qsa_indexer_kv_heads: int = 1
    qsa_indexer_head_dim: int | None = None
    qsa_indexer_budget: int | None = None
    qsa_indexer_compress_ratio: int | None = None
    qsa_force_sparse: bool = False
    # Opt in only for the BF16 text recipe. Each fast path checks its input layout.
    qsa_fused_indexer: bool = False
    fused_gated_residual: bool = False
    gdn_fused_headwise_cp: bool = False
    qwen4_recompute_residual_gates: bool = False
    """Regenerate normalized residual streams and their up projection during backward."""
    qwen4_recompute_local_experts: bool = False
    """Checkpoint the routed expert MLP after dispatch and before combine."""
    qwen4_full_gdn_recompute_layers: int | None = None
    """For selective GDN recomputation, replay this many leading GDN layers in full.
    Replay only the local recurrence and gate in the remaining GDN layers. None
    keeps Core's ordinary all-or-nothing GDN recomputation policy.
    """
    # The cuDNN indexed training backend needs Frontend 1.35 and CUDA 13 CuTe DSL.
    qsa_sparse_backend: str = "flex"
    ple_layer_ids: list[int] | None = None
    ple_embed_dim: int | None = None
    ple_conv_kernel_size: int = 4
    ple_ngram_size: int = 3
    ple_heads_per_ngram: int = 8
    ple_ngram_vocab_size_base: int = 20_000_000
    ple_ngram_vocab_divisible_by: int = 128
    ple_seed: int = 1234
    ple_eos_token_id: int | None = None
    ple_unigram_vocab_size: int | None = None
    ple_freeze_ngram_embeddings: bool = False
    # TP preserves existing checkpoint layouts; EP distributes the frozen table
    # independently of attention tensor parallelism.
    ple_embedding_sharding: str = "tp"
    # Keep the vision builder on the qualified no-recompute path.
    vision_recompute_granularity: str | None = None


@dataclass(kw_only=True)
class Qwen4ExpModelConfig(ModelConfigOverrideMixin, HybridModelConfig, ModelConfig):
    """Build settings with one complete attention/MLP block per hybrid position."""

    builder: ClassVar[str] = (
        "megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_builder.Qwen4ExpModelBuilder"
    )
    transformer_config_class: ClassVar[type[TransformerConfig]] = Qwen4ExpTransformerConfig
    hybrid_attention_layers_include_mlp: ClassVar[bool] = True
    position_embedding_type: str = "rope"
    scatter_embedding_sequence_parallel: bool = True
    hf_model_text_only: bool = False
    bos_token_id: int | None = None
    eos_token_id: int | None = None
    # Constructor aliases retain old checkpoint compatibility; only transformer
    # owns and serializes these values, including flat recipe overrides.
    mrope_section: InitVar[list[int] | None] = _TransformerOwnedField()
    hetereogenous_dist_checkpoint: InitVar[bool | None] = _TransformerOwnedField()

    def __post_init__(
        self, mrope_section: list[int] | None, hetereogenous_dist_checkpoint: bool | None
    ) -> None:
        # Earlier serialized outer values took precedence over stale nested copies.
        if mrope_section is not None:
            self.transformer.mrope_section = mrope_section
        if hetereogenous_dist_checkpoint is not None:
            self.transformer.hetereogenous_dist_checkpoint = hetereogenous_dist_checkpoint

    def _validate_local_recomputation(self, gdn_layers: int) -> None:
        """Keep local activation replay separate from stateful and sharded paths."""
        full = self.qwen4_full_gdn_recompute_layers
        if not (
            self.qwen4_recompute_residual_gates
            or self.qwen4_recompute_local_experts
            or full is not None
        ):
            return
        if (
            self.qwen4_mrope
            or self.params_dtype != torch.bfloat16
            or (self.enable_autocast and self.autocast_dtype != torch.bfloat16)
            or self.fp4
            or self.tensor_model_parallel_size != 1
        ):
            raise ValueError("Qwen4 local recomputation requires BF16 text training with TP1.")
        if self.qwen4_recompute_residual_gates and not (
            self.fused_gated_residual
            and (self.mhc_num_residual_streams, self.hidden_size, self.mhc_gated_residual_rank)
            == (4, 2048, 256)
        ):
            raise ValueError("Qwen4 residual replay requires the fused 4 x 2048 BF16 read gate.")
        modules = set(self.recompute_modules or ()) if self.recompute_granularity else set()
        if full is not None:
            if type(full) is not int or not 0 <= full <= gdn_layers:
                raise ValueError(f"Expected a full GDN recompute count between 0 and {gdn_layers}.")
            if not (
                "gdn" in modules
                and self.gdn_fused_headwise_cp
                and self.gdn_pre_gated_delta_rule_fusion
                and self.context_parallel_size in (4, 8)
            ):
                raise ValueError(
                    "Partial GDN replay requires selective GDN recomputation and fused headwise CP4 or CP8."
                )
        if self.qwen4_recompute_local_experts:
            if not (
                self.expert_tensor_parallel_size == 1
                and self.moe_grouped_gemm
                and self.moe_use_grouped_tensor
                and self.use_transformer_engine_op_fuser
                and self.moe_megakernel_backend is None
            ):
                raise ValueError("Local expert replay requires TE grouped experts and ETP1.")
            if (
                "moe" in modules
                or self.moe_layer_recompute
                or self.moe_ncclep_zero_copy
                or self.moe_paged_stash
                or (
                    self.fine_grained_activation_offloading
                    and {"expert_fc1", "moe_act", "fused_group_mlp"}.intersection(
                        self.offload_modules or ()
                    )
                )
            ):
                raise ValueError(
                    "Local expert replay cannot combine with full MoE recomputation, "
                    "zero-copy buffers or expert activation offload."
                )

    def _validate_qwen4_exp(self) -> None:
        if self.ple_embedding_sharding not in ("tp", "ep"):
            raise ValueError("PLE embedding sharding must be 'tp' or 'ep'.")
        if self.ple_embedding_sharding == "ep":
            if not self.ple_freeze_ngram_embeddings:
                raise ValueError(
                    "EP-sharded PLE currently requires ple_freeze_ngram_embeddings=True."
                )
            if self.expert_tensor_parallel_size != 1:
                raise NotImplementedError(
                    "EP-sharded PLE currently requires expert_tensor_parallel_size=1."
                )
        if self.enable_mhc_connections:
            raise ValueError(
                "Disable Core mHC expansion/contraction for the local Qwen4-Exp model."
            )
        if self.pipeline_model_parallel_size != 1:
            raise NotImplementedError("Qwen4-Exp currently requires PP=1.")
        if self.context_parallel_size != 1:
            # QSA and PLE map tokens across ranks themselves and know the zigzag layout only.
            if self.qwen4_mrope:
                raise NotImplementedError(
                    "Qwen4-Exp vision-language models do not support context parallelism yet."
                )
            if self.tensor_model_parallel_size != 1:
                raise NotImplementedError(
                    "Qwen4-Exp context parallelism currently requires "
                    "tensor_model_parallel_size=1."
                )
            if self.linear_cp_mode != "headwise" or "contiguous" in (
                self.attention_cp_layout,
                self.linear_attention_cp_layout,
                # PLE runs on the residual stream, in the boundary layout.
                self.global_cp_layout,
            ):
                raise NotImplementedError(
                    "Qwen4-Exp context parallelism currently requires linear_cp_mode='headwise' "
                    "and zigzag attention and global layouts."
                )
        if self.virtual_pipeline_model_parallel_size is not None:
            raise NotImplementedError("Qwen4-Exp virtual pipeline stages are not supported.")
        if self.cuda_graph_impl != "none":
            raise NotImplementedError("Qwen4-Exp CUDA graphs are not supported yet.")
        # Replaying an entire layer would lose its forward-scoped PLE and rotary state.
        # GDN and the expert MLP are self-contained submodules of the text model.
        if self.recompute_granularity is not None and (
            self.qwen4_mrope
            or self.recompute_granularity != "selective"
            or not self.recompute_modules
            or not set(self.recompute_modules) <= {"gdn", "moe"}
        ):
            raise NotImplementedError(
                "Qwen4-Exp supports selective activation recomputation of text GDN and MoE only."
            )
        if self.vision_recompute_granularity is not None:
            raise NotImplementedError("Qwen4-Exp vision recomputation is not supported yet.")
        if self.mhc_recompute_layer_num is not None:
            raise NotImplementedError(
                "Core mHC recomputation is not supported by Qwen4-Exp gated residuals."
            )
        if self.mtp_num_layers or self.fp8:
            raise NotImplementedError("Qwen4-Exp MTP and FP8 are not supported yet.")
        if self.fp32_residual_connection and self.params_dtype != torch.float32:
            # The residual streams would be FP32 while the gated-residual projections hold
            # params_dtype weights.
            raise NotImplementedError(
                "Qwen4-Exp gated residuals do not support fp32_residual_connection with BF16 or "
                "FP16 parameters yet."
            )
        if (
            self.mhc_variant != "gated_residual"
            or not self.mhc_gated_residual_rank
            or self.mhc_gated_residual_rank < 1
        ):
            raise ValueError("Qwen4-Exp requires a positive gated-residual mixer rank.")
        if self.mhc_num_residual_streams < 1:
            raise ValueError("Qwen4-Exp requires at least one residual stream.")
        if self.linear_attention_output_gate_activation not in (None, "silu", "sigmoid"):
            raise ValueError("Qwen4-Exp output gate must be silu or sigmoid.")
        if self.qsa_indexer_n_heads is not None:
            for name in (
                "qsa_indexer_n_heads",
                "qsa_indexer_head_dim",
                "qsa_indexer_budget",
                "qsa_indexer_compress_ratio",
            ):
                value = getattr(self, name)
                if value is None or value <= 0:
                    raise ValueError(f"Qwen4-Exp requires a positive {name}.")
            if self.qsa_indexer_kv_heads != 1:
                raise ValueError("QSA requires one indexer key head.")
            # Narrow optional checkpoint fields after validating them above.
            assert self.qsa_indexer_budget is not None
            assert self.qsa_indexer_compress_ratio is not None
            assert self.qsa_indexer_head_dim is not None
            if self.qsa_indexer_budget % self.qsa_indexer_compress_ratio:
                raise ValueError("QSA budget must be divisible by its compression ratio.")
            if int(self.kv_channels * self.rotary_percent) > self.qsa_indexer_head_dim:
                raise ValueError("The attention RoPE width must fit in the QSA indexer head.")
        if self.ple_layer_ids:
            if len(set(self.ple_layer_ids)) != len(self.ple_layer_ids):
                raise ValueError(
                    "PLE layer IDs must be unique; their order defines the hash-table layout."
                )
            if any(layer < 1 or layer > self.num_layers for layer in self.ple_layer_ids):
                raise ValueError("PLE layer IDs must be one-indexed decoder layer numbers.")
            if (
                self.ple_eos_token_id is None
                or not self.ple_unigram_vocab_size
                or self.ple_unigram_vocab_size < 1
            ):
                raise ValueError("PLE requires EOS and unigram vocabulary settings.")
            heads = (self.ple_ngram_size - 1) * self.ple_heads_per_ngram
            if heads < 1 or (self.ple_embed_dim or self.hidden_size) % heads:
                raise ValueError("PLE embedding width must be divisible by its n-gram head count.")
            if (
                min(
                    self.ple_conv_kernel_size,
                    self.ple_ngram_vocab_size_base,
                    self.ple_ngram_vocab_divisible_by,
                )
                < 1
            ):
                raise ValueError("PLE convolution and vocabulary dimensions must be positive.")

    def finalize(self) -> None:
        """Resolve transformer settings and validate the supported hybrid architecture."""
        super().finalize()
        self._validate_qwen4_exp()
        if self.position_embedding_type != "rope":
            raise ValueError("Qwen4-Exp requires rotary position embeddings.")
        frequency = self.linear_attention_freq
        if isinstance(frequency, int):
            if frequency < 1:
                raise ValueError("linear_attention_freq must be positive.")
            frequency = [int((i + 1) % frequency != 0) for i in range(self.num_layers)]
        if (
            not isinstance(frequency, list)
            or len(frequency) != self.num_layers
            or any(value not in (0, 1) for value in frequency)
        ):
            raise ValueError(
                "linear_attention_freq must select one attention type per decoder layer."
            )
        self._validate_local_recomputation(sum(frequency))
        pattern = "".join("G" if value else "*" for value in frequency)
        if self.hybrid_layer_pattern is not None and self.hybrid_layer_pattern != pattern:
            raise ValueError("hybrid_layer_pattern must match the linear_attention_freq schedule.")
        self.hybrid_layer_pattern = pattern
        if (
            self.hybrid_override_pattern is not None
            or self.hybrid_attention_ratio
            or self.hybrid_mlp_ratio
        ):
            raise ValueError(
                "Use the Qwen4-Exp linear_attention_freq schedule rather than hybrid ratios."
            )
        if self.mrope_section is not None:
            width = int(self.kv_channels * self.rotary_percent)
            if len(self.mrope_section) != 3 or sum(self.mrope_section) * 2 != width:
                raise ValueError(
                    "mrope_section must partition the rotary head dimension into three axes."
                )

    def as_dict(self) -> dict[str, Any]:
        """Serialize the config with a symbolic activation function."""
        data = super().as_dict()
        transformer_data = data.get("transformer")
        if not isinstance(transformer_data, dict):
            raise TypeError("Serialized Qwen4-Exp model config must contain a transformer mapping.")

        activation_func = self.transformer.activation_func
        if isinstance(activation_func, str):
            str_to_callable(activation_func)
            activation_name = activation_func
        else:
            activation_name = callable_to_str(activation_func)
        if activation_name is None:
            raise ValueError(
                f"Cannot serialize unregistered activation callable: {activation_func!r}."
            )

        transformer_data["activation_func"] = activation_name
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Qwen4ExpModelConfig":
        """Deserialize a config while restoring its activation callable."""
        restored_data = dict(data)
        transformer_data = restored_data.get("transformer")
        if isinstance(transformer_data, dict):
            restored_transformer = dict(transformer_data)
            activation_name = restored_transformer.get("activation_func")
            if isinstance(activation_name, str):
                restored_transformer["activation_func"] = str_to_callable(activation_name)
            restored_data["transformer"] = restored_transformer

        result = ModelConfig.from_dict(restored_data)
        if not isinstance(result, cls):
            raise TypeError(f"Expected {cls.__name__}, got {type(result).__name__}.")
        return result


@dataclass(kw_only=True)
class Qwen4ExpVLModelConfig(Qwen4ExpModelConfig):
    """Serializable vision-language construction settings."""

    builder: ClassVar[str] = (
        "megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_builder.Qwen4ExpVLModelBuilder"
    )
    vision_config: dict[str, Any]
    image_token_id: int
    video_token_id: int
    vision_start_token_id: int
    vision_end_token_id: int
    scatter_embedding_sequence_parallel: bool = False

    def finalize(self) -> None:
        """Validate the supported Qwen4 vision architecture before allocating it."""
        self.qwen4_mrope = True
        self.apply_rope_fusion = False
        super().finalize()
        if self.vision_config.get("deepstack_visual_indexes"):
            raise ValueError("Qwen4-Exp does not use deepstack vision injections.")
        if self.vision_config["out_hidden_size"] != self.hidden_size:
            raise ValueError("Vision merger output width must match the language hidden size.")
        if self.vision_config["hidden_act"] != "gelu_pytorch_tanh":
            raise ValueError("Qwen4-Exp vision requires gelu_pytorch_tanh activation.")
        if self.mrope_section is None:
            raise ValueError("Qwen4-Exp vision-language models require mrope_section.")
        if self.scatter_embedding_sequence_parallel:
            raise ValueError("VLM embeddings must be combined before sequence-parallel scattering.")
