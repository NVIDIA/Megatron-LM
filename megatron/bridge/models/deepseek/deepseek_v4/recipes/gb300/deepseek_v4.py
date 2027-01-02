# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Adapted from NVIDIA-NeMo/Megatron-Bridge, Apache-2.0.
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/0ccde23a411049f90314d24d2ebb05a0b1cb753c/src/megatron/bridge/perf_recipes/deepseek/gb300/deepseek_v4.py

"""DeepSeek-V4-Pro pretraining on 256 GB300 GPUs with MXFP8, MoK and layer-wise Muon."""

import torch

from megatron.bridge.models.common.hybrid.hybrid_builder import transformer_engine_hybrid_stack_spec
from megatron.bridge.models.common.recipes.benchmark import apply_benchmark_defaults
from megatron.bridge.models.common.recipes.common import _pretrain_common
from megatron.bridge.models.common.recipes.optimizer_utils import (
    distributed_muon_with_cosine_annealing,
)
from megatron.bridge.models.common.transformer_config import MLATransformerConfig
from megatron.bridge.models.deepseek.deepseek_v4.deepseek_v4_bridge import (
    _dsv4_hybrid_csa_compress_ratios,
    set_deepseek_v4_pipeline_model_parallel_layout,
)
from megatron.bridge.models.deepseek.deepseek_v4.deepseek_v4_config import DeepSeekV4ModelConfig
from megatron.bridge.models.deepseek.deepseek_v4.recipes.packed_data import (
    FixedTHDMockDatasetConfig,
)
from megatron.training.config import PretrainConfigContainer
from megatron.training.config.comm_overlap import CommOverlapConfig
from megatron.training.config.mixed_precision import bf16_with_mxfp8_mixed


def _pro_model() -> DeepSeekV4ModelConfig:
    """Build the 61 attention/MoE pairs and one MTP depth without loading a checkpoint."""
    pattern = "HEHECE" + "HECE" * 29
    vocab_size = 129_280
    transformer = MLATransformerConfig(
        is_hybrid_model=True,
        num_layers=len(pattern),
        hidden_size=7168,
        ffn_hidden_size=19072,
        num_attention_heads=128,
        mtp_num_layers=1,
        mtp_hybrid_override_pattern="WE",
        csa_compress_ratios=_dsv4_hybrid_csa_compress_ratios(pattern, "WE", 1),
        experimental_attention_variant="dsv4_hybrid",
        q_lora_rank=1536,
        qk_layernorm=True,
        qk_head_dim=448,
        kv_lora_rank=448,
        qk_pos_emb_head_dim=64,
        v_head_dim=512,
        output_projection_groups=16,
        output_projection_lora_rank=1024,
        csa_compress_rotary_base=160_000,
        rotary_scaling_factor=16.0,
        original_max_position_embeddings=65_536,
        mscale_all_dim=1.0,
        dsa_indexer_n_heads=64,
        dsa_indexer_head_dim=128,
        dsa_indexer_topk=1024,
        dsa_indexer_loss_coeff=0.0,
        enable_mhc_connections=True,
        use_fused_mhc=True,
        normalization="RMSNorm",
        layernorm_epsilon=1e-6,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        add_bias_linear=False,
        activation_func=torch.nn.functional.silu,
        gated_linear_unit=True,
        activation_func_clamp_value=10.0,
        num_moe_experts=384,
        moe_num_hash_layers=3,
        hash_moe_vocab_size=vocab_size,
        moe_ffn_hidden_size=3072,
        moe_shared_expert_intermediate_size=3072,
        moe_router_topk=6,
        moe_router_load_balancing_type="noaux_tc",
        moe_router_score_function="sqrtsoftplus",
        moe_router_topk_scaling_factor=2.5,
        moe_router_enable_expert_bias=True,
        moe_router_dtype="fp32",
    )
    return DeepSeekV4ModelConfig(
        transformer=transformer,
        hybrid_layer_pattern=pattern,
        hybrid_stack_spec=transformer_engine_hybrid_stack_spec,
        position_embedding_type="rope",
        vocab_size=vocab_size,
        seq_length=65_536,
    )


def _apply_pro_benchmark(cfg: PretrainConfigContainer) -> None:
    """Use the benchmark's shorter RoPE scaling, auxiliary losses and one document per pack."""
    apply_benchmark_defaults(cfg)
    cfg.train.manual_gc_interval = 10
    cfg.validation.eval_interval = 200
    cfg.scheduler.lr_warmup_iters = 0
    transformer = cfg.model.transformer
    transformer.csa_compress_rotary_base = 40_000
    transformer.rotary_scaling_factor = 4.0
    transformer.dsa_indexer_loss_coeff = 0.01
    transformer.dsa_indexer_use_sparse_loss = True
    transformer.moe_router_load_balancing_type = "seq_aux_loss"
    transformer.moe_aux_loss_coeff = 1e-4

    # TE graph replay needs one source sequence per item and a fixed metadata capacity.
    transformer.mhc_recompute_attn_cuda_graph_split = True
    transformer.cuda_graph_impl = "transformer_engine"
    transformer.cuda_graph_modules = ["attn"]
    transformer.cuda_graph_warmup_steps = 1
    transformer.cuda_graph_thd_max_packed_sequences = 8
    cfg.rng.te_rng_tracker = True
    cfg.tokenizer.null_tokenizer_pad_id = 0
    cfg.data.dataloader.num_workers = 0
    cfg.data.dataloader.persistent_workers = False
    cfg.data.dataset = FixedTHDMockDatasetConfig(
        length=cfg.model.seq_length, vocab_size=cfg.model.vocab_size, seed=cfg.rng.seed
    )


def deepseek_v4_pro_pretrain_256gpu_gb300_fp8mx_config(
    *, benchmark_mode: bool = False
) -> PretrainConfigContainer:
    """Return the 65,536-token Pro recipe with PP4, VPP4, CP16 and EP64.

    Supply a GPT blend and matching tokenizer for real data. Benchmark mode uses
    single-document synthetic THD packs, forced routing and attention graphs
    (TE 2.18 or newer). Ordinary GPT rows can contain multiple documents.
    """
    cfg = _pretrain_common()
    cfg.model = _pro_model()
    transformer = cfg.model.transformer
    transformer.pipeline_model_parallel_size = 4
    transformer.virtual_pipeline_model_parallel_size = 4
    transformer.pipeline_dtype = torch.bfloat16
    transformer.context_parallel_size = 16
    transformer.linear_attention_cp_layout = transformer.attention_cp_layout = "contiguous"
    # V4 attention requires packed THD on every pipeline stage when CP > 1.
    transformer.sequence_packing_scheduler = "dp_balanced"
    transformer.max_seqlen_per_dp_cp_rank = (
        cfg.model.seq_length // transformer.context_parallel_size
    )
    transformer.pad_packed_seq_alignment = "max"
    transformer.expert_model_parallel_size = 64
    transformer.expert_tensor_parallel_size = 1
    transformer.deallocate_pipeline_outputs = True
    set_deepseek_v4_pipeline_model_parallel_layout(
        cfg.model, logical_layers_per_stage=[3] + [4] * 14 + [2]
    )

    transformer.dsa_kernel_backend = "cudnn"
    transformer.apply_rope_fusion = True
    transformer.bias_activation_fusion = True
    transformer.bias_dropout_fusion = True
    transformer.gradient_accumulation_fusion = True
    transformer.cross_entropy_loss_fusion = True
    transformer.cross_entropy_fusion_impl = "native"
    transformer.calculate_per_token_loss = True
    transformer.moe_router_fusion = True
    transformer.moe_permute_fusion = True
    transformer.moe_grouped_gemm = True
    transformer.moe_router_padding_for_quantization = True
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "hybridep"
    transformer.moe_flex_dispatcher_num_sms = 32
    transformer.moe_hybridep_routing_map_mode = "bool"
    transformer.moe_megakernel_backend = "mok"
    transformer.moe_megakernel_backend_config = {
        "fwd_num_comm_sms": 28,
        "bwd_num_comm_sms": 28,
        "minibatch_size": 4096,
        "macrobatch_size": 32768,
        "schedule_capacity_multiplier": 0.0625,
        "all_gather_top_experts_chunk_bytes": 2048,
    }

    transformer.recompute_granularity = "selective"
    transformer.recompute_modules = ["mla_up_proj", "mhc"]
    transformer.mhc_recompute_layer_num = 2

    cfg.train.global_batch_size = 256
    cfg.train.micro_batch_size = 1
    cfg.train.train_iters = 1_000_000
    cfg.train.manual_gc_interval = 5
    cfg.validation.eval_interval = 2000
    cfg.checkpoint.save_interval = 2000
    cfg.data.dataset.sequence_length = cfg.model.seq_length
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = cfg.model.vocab_size
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"

    cfg.mixed_precision = bf16_with_mxfp8_mixed()
    cfg.optimizer, cfg.scheduler = distributed_muon_with_cosine_annealing(
        muon_use_nesterov=False,
        muon_num_ns_steps=10,
        max_lr=2e-4,
        min_lr=2e-5,
        lr_warmup_iters=2000,
        lr_decay_iters=cfg.train.train_iters,
    )
    cfg.optimizer.use_distributed_optimizer = False
    cfg.optimizer.use_layer_wise_distributed_optimizer = True
    cfg.optimizer.layer_wise_param_layout = "compact"
    cfg.optimizer.muon_coefficient_type = "deepseekv4"
    cfg.scheduler.lr_warmup_init = 2e-5
    cfg.ddp.average_in_collective = False
    cfg.comm_overlap = CommOverlapConfig(
        tp_comm_overlap=False,
        overlap_grad_reduce=True,
        overlap_param_gather=False,
        align_param_gather=False,
        bucket_size=64_000_000,
        overlap_p2p_comm=True,
        batch_p2p_comm=False,
    )
    if benchmark_mode:
        _apply_pro_benchmark(cfg)
    else:
        cfg.data.dataset.inter_document_masking = True
    return cfg


__all__ = ["deepseek_v4_pro_pretrain_256gpu_gb300_fp8mx_config"]
