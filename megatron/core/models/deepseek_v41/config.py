# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Configuration for V4.1 conditional n-gram memory."""

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from megatron.core.transformer.transformer_config import MLATransformerConfig


@dataclass(frozen=True)
class EngramConfig:
    """Released n-gram table layout and tokenizer-compression contract."""

    layer_ids: list[int]
    """Zero-based backbone blocks receiving conditional memory."""

    num_embeddings: list[int]
    """Total fused-table rows per selected backbone block."""

    max_ngram_size: int
    """Largest n-gram order; all orders from two through this value are used."""

    vocab_size: int
    """Initial bucket-size budget for the distinct prime hash tables."""

    n_heads: int
    """Hash heads per n-gram order."""

    head_dim: int
    """Embedding channels returned by each hash head."""

    pad_token_id: int
    """Raw tokenizer ID used for missing causal history."""

    compressed_vocab_size: int
    """Exact number of normalized token identities used to derive hash multipliers."""

    embedding_lr_multiplier: float = 5.0
    """Learning-rate multiplier for the lookup tables, excluding projections and norms."""

    communication_backend: str = "nccl"
    """Embedding lookup transport, independently of the MoE dispatcher: "nccl", "hybridep",
    "symmetric" or "static". "static" sizes every exchange from the table's hash-column layout
    and the token count, without host planning, so cuda_graph_impl="full_iteration" can capture
    it. It requires the same token count on every rank of the shard group and does not support
    prefetch or defer_grad_transfer. "symmetric" also supports full-iteration graphs with a
    prepared fixed-input PP1/TP1 schedule and deferred gradient delivery."""

    hybridep_chunk_size: int = 4096
    """Maximum queries sent per rank per HybridEP dispatch; bounds communication workspace."""

    parallel_size: int | None = None
    """Row-sharding size within a physical pipeline stage; None preserves the EP topology."""

    prefetch: bool = False
    """Prefetch table rows before the consuming microbatch enters the model."""

    defer_grad_transfer: bool = False
    """Buffer row gradients and complete their delivery before replica gradient reduction."""

    buffer_budget_mb: int = 1024
    """MiB available for prefetched rows and pending row gradients, shared by local tables."""

    communication_workspace_mb: int = 256
    """MiB per shared symmetric transport workspace, charged to buffer_budget_mb."""

    def __post_init__(self):
        if self.parallel_size is not None and (
            type(self.parallel_size) is not int or self.parallel_size <= 0
        ):
            raise ValueError('Engram parallel_size must be a positive integer or None')
        if type(self.prefetch) is not bool or type(self.defer_grad_transfer) is not bool:
            raise ValueError('Engram prefetch and defer_grad_transfer must be booleans')
        if type(self.buffer_budget_mb) is not int or self.buffer_budget_mb <= 0:
            raise ValueError('Engram buffer_budget_mb must be a positive integer')
        if type(self.communication_workspace_mb) is not int or self.communication_workspace_mb <= 0:
            raise ValueError('Engram communication_workspace_mb must be a positive integer')
        if not math.isfinite(self.embedding_lr_multiplier) or self.embedding_lr_multiplier <= 0:
            raise ValueError("Engram embedding_lr_multiplier must be finite and positive")
        if self.communication_backend not in ("nccl", "hybridep", "symmetric", "static"):
            raise ValueError(
                "Engram communication_backend must be nccl, hybridep, symmetric or static"
            )
        if self.communication_backend == "static" and (self.prefetch or self.defer_grad_transfer):
            raise ValueError(
                "Engram communication_backend='static' does not support prefetch or "
                "defer_grad_transfer: the lookup runtime plans its exchanges on the host"
            )
        if self.hybridep_chunk_size <= 0 or self.hybridep_chunk_size % 64:
            raise ValueError("Engram hybridep_chunk_size must be a positive multiple of 64")


@dataclass
class DeepSeekV41Config(MLATransformerConfig):
    """V4.1 uses two Hybrid layers (attention and MoE) per logical block."""

    is_hybrid_model: bool = True
    """Each V/E entry owns one residual branch for depth-scaled initialization."""

    engram_config: EngramConfig | None = None
    """Conditional-memory modules; None constructs a backbone without Engram."""

    dsv41_pipeline_cp_sharding: bool = False
    """Keep shared CSA KV/K partitioned outside their local consumer interval.

    CSA2 restores keys at its first consumer and partitions after its last local
    use, inside attention CUDA graphs. Pipeline payloads carry these tensors as-is.
    """

    def __post_init__(self):
        if self.num_layers % 2 or self.num_layers <= 0:
            raise ValueError("V4.1 uses an attention/MoE pair for each logical block")
        if self.dsv4_version != "v4.1" or not self.mhc_single_pass:
            raise ValueError("V4.1 requires CSA2 and single-pass mHC")
        if self.moe_num_hash_layers:
            raise ValueError("V4.1 uses learned MoE routing; Engram has its own n-gram hashes")
        if self.fp32_residual_connection:
            raise ValueError(
                "V4.1 residual storage uses the model dtype; mixing arithmetic is FP32"
            )
        if self.recompute_granularity == 'full' and (
            self.recompute_method not in ('uniform', 'block')
            or type(self.recompute_num_layers) is not int
            or self.recompute_num_layers <= 0
        ):
            raise ValueError(
                "V4.1 full recompute requires uniform/block and a positive layer count"
            )
        if self.context_parallel_size > 1 and self.linear_cp_layout != 'contiguous':
            raise ValueError("V4.1 keeps a contiguous CP layout across attention and MoE layers")
        if self.engram_config is not None:
            ids = self.engram_config.layer_ids
            if len(ids) != len(set(ids)) or any(i < 0 or i >= self.num_layers // 2 for i in ids):
                raise ValueError("Engram layers must be distinct zero-based logical blocks")
            if (
                self.cuda_graph_impl == 'full_iteration'
                and self.engram_config.communication_backend == 'symmetric'
            ):
                if (
                    self.pipeline_model_parallel_size != 1
                    or self.tensor_model_parallel_size != 1
                    or self.virtual_pipeline_model_parallel_size is not None
                ):
                    raise ValueError(
                        'Symmetric Engram full-iteration graphs require PP1/TP1 without VPP'
                    )
                if not self.engram_config.defer_grad_transfer:
                    raise ValueError(
                        'Symmetric Engram full-iteration graphs require defer_grad_transfer'
                    )
        super().__post_init__()
        # After the base class, which migrates the deprecated cuda_graph_modules spelling.
        if self.engram_config is not None and self.cuda_graph_impl == "full_iteration":
            backend = self.engram_config.communication_backend
            if backend not in ("static", "symmetric"):
                raise NotImplementedError(
                    f"Engram communication_backend={backend!r} plans its EP lookup on the host "
                    "per batch, so it cannot be captured by cuda_graph_impl='full_iteration'; "
                    "use communication_backend='static', the fixed-input symmetric schedule, "
                    "transformer_engine partial graphs or drop --engram-config"
                )
            if self.cuda_graph_warmup_steps < 1:
                raise ValueError(
                    "Engram with cuda_graph_impl='full_iteration' requires "
                    "cuda_graph_warmup_steps >= 1: the first lookups validate the token counts "
                    "and compile kernels eagerly"
                )

    @classmethod
    def from_hf(cls, hf: dict[str, Any], **overrides) -> "DeepSeekV41Config":
        """Import architecture fields without loading weights or allocating the model.

        Overrides use Megatron names. The released config includes three DSpark
        ratios after the backbone; they belong to the draft module, not the stack.
        """
        text = hf.get("text_config", hf)
        depth = text["num_hidden_layers"]
        rope = text.get("rope_scaling", {})
        values = dict(
            params_dtype=torch.bfloat16,
            bf16=True,
            num_layers=2 * depth,
            hidden_size=text["hidden_size"],
            num_attention_heads=text["num_attention_heads"],
            multi_latent_attention=True,
            experimental_attention_variant="dsv4_hybrid",
            dsv4_version="v4.1",
            q_lora_rank=text["q_lora_rank"],
            v_head_dim=text["head_dim"],
            qk_pos_emb_head_dim=text["qk_rope_head_dim"],
            output_projection_groups=text["o_groups"],
            output_projection_lora_rank=text["o_lora_rank"],
            qk_layernorm=True,
            layernorm_epsilon=text["rms_norm_eps"],
            normalization="RMSNorm",
            rotary_base=text["rope_theta"],
            csa_compress_rotary_base=text["compress_rope_theta"],
            original_max_position_embeddings=rope.get("original_max_position_embeddings", 65536),
            rotary_scaling_factor=rope.get("factor", 16),
            beta_fast=rope.get("beta_fast", 32),
            beta_slow=rope.get("beta_slow", 1),
            mscale=0,
            mscale_all_dim=0,
            csa_compress_ratios=[
                value for ratio in text["compress_ratios"][:depth] for value in (ratio, 0)
            ],
            csa_window_size=text["sliding_window"],
            csa2_kv_source_layers=[2 * i for i in text["kv_source_layer_ids"]],
            csa2_index_source_layers=[2 * i for i in text["index_source_layer_ids"]],
            csa2_candidate_source_layer=2 * text["candidate_source_layer_id"],
            csa2_candidate_topk_blocks=text["candidate_topk_blocks"],
            csa2_candidate_block_size=text["candidate_block_size"],
            dsa_indexer_n_heads=text["index_n_heads"],
            dsa_indexer_head_dim=text["index_head_dim"],
            dsa_indexer_topk=text["index_topk"],
            dsa_indexer_rotate_activation=False,
            dsa_kernel_backend="none",
            enable_mhc_connections=True,
            mhc_single_pass=True,
            mhc_epsilon=text.get("hc_eps", 1e-6),
            mhc_num_residual_streams=text["hc_mult"],
            mhc_sinkhorn_iterations=text["hc_sinkhorn_iters"],
            num_moe_experts=text["n_routed_experts"],
            moe_router_topk=text["num_experts_per_tok"],
            moe_ffn_hidden_size=text["moe_intermediate_size"],
            moe_shared_expert_intermediate_size=text["moe_intermediate_size"]
            * text["n_shared_experts"],
            moe_router_score_function=text["scoring_func"],
            moe_router_topk_scaling_factor=text["routed_scaling_factor"],
            moe_router_dtype="fp32",
            moe_router_enable_expert_bias=True,
            moe_router_load_balancing_type="none",
            activation_func=F.silu,
            gated_linear_unit=True,
            activation_func_clamp_value=text["swiglu_limit"],
            add_bias_linear=False,
            attention_dropout=0,
            hidden_dropout=0,
            gradient_accumulation_fusion=False,
            engram_config=(
                EngramConfig(
                    **{
                        k.removeprefix("engram_"): v
                        for k, v in text.items()
                        if k.startswith("engram_")
                    }
                )
                if text.get("engram_layer_ids")
                else None
            ),
        )
        values.update(overrides)
        return cls(**values)

    @property
    def hybrid_pattern(self) -> str:
        """The text backbone composition, before optional PP/VPP separators."""
        return "VE" * (self.num_layers // 2)
