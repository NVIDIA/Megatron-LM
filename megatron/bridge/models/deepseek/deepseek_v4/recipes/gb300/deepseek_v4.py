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

# Adapted from NVIDIA-NeMo/Megatron-Bridge, Apache-2.0. Sources:
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/0ccde23a411049f90314d24d2ebb05a0b1cb753c/src/megatron/bridge/perf_recipes/deepseek/gb300/deepseek_v4.py
# (model, parallelism and benchmark settings) and
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/0ccde23a411049f90314d24d2ebb05a0b1cb753c/src/megatron/bridge/recipes/deepseek/gb300/deepseek_v4.py
# (training-mode run length, warmup, evaluation and checkpoint intervals).

"""DeepSeek-V4-Pro pretraining on 256 GB300 GPUs with MLM config types and training loop.

The recipe carries the model, parallelism, precision, optimizer and kernel settings of the
Megatron Bridge performance recipe of the same name at
0ccde23a411049f90314d24d2ebb05a0b1cb753c, adapted to native MLM config ownership. The model
is built from literals: nothing is read from Hugging Face. Every microbatch is one packed
64K-token mock document over 16 context-parallel ranks.

Without arguments the recipe is a from-scratch training preset: the run length, warmup,
evaluation interval and checkpoint interval are those of Bridge's DeepSeek-V4-Pro model recipe
(deepseek_v4_pro_pretrain_32gpu_gb300_fp8mx_config). Replace cfg.data and cfg.tokenizer
together to train on tokenized real data. With benchmark_mode=True it becomes the 50-step
throughput measurement that Bridge ran (see _benchmark_common).

Two parts of Bridge's benchmark have no native counterpart. Bridge fed pre-packed rows of
random tokens through its own forward step; here MockVarlenDataset yields 64K-token documents
of consecutive token IDs, and Megatron Core's dp_balanced scheduler packs one per microbatch
for the shared llm_step. Each rank builds its documents from Python lists and the scheduler
runs collectives in every iteration, work that Bridge's benchmark did not have, so step times
can differ from Bridge's for reasons other than the model. Bridge's DSA indexer metrics hook is
not ported.

The MoE layers run on Megatron Core's MoK megakernel, which needs the MoK package (see
megatron/core/transformer/moe/README.md). examples/bridge/recipes/run_script.py exports the
recipe's launch_env; examples/bridge/recipes/setup_experiment.py submits it to Slurm:

    python examples/bridge/recipes/setup_experiment.py --account <account> \\
        --partition <partition> --container-image <image> \\
        --model deepseek_v4_pro --system gb300 --dtype fp8mx --num-gpus 256
"""

import json

import torch

from megatron.bridge.models.common.hybrid.hybrid_builder import transformer_engine_hybrid_stack_spec
from megatron.bridge.models.common.recipes.common import (
    _benchmark_common,
    _pretrain_common,
    with_launch_env,
)
from megatron.bridge.models.common.recipes.optimizer_utils import (
    distributed_muon_with_cosine_annealing,
)
from megatron.bridge.models.common.transformer_config import MLATransformerConfig
from megatron.bridge.models.deepseek.deepseek_v4.deepseek_v4_bridge import (
    _dsv4_hybrid_csa_compress_ratios,
    set_deepseek_v4_pipeline_model_parallel_layout,
)
from megatron.bridge.models.deepseek.deepseek_v4.deepseek_v4_config import DeepSeekV4ModelConfig
from megatron.core.datasets.gpt_dataset import GPTDatasetConfig
from megatron.training.config import DataConfig, DataloaderConfig, PretrainConfigContainer
from megatron.training.config.comm_overlap import CommOverlapConfig
from megatron.training.config.mixed_precision import bf16_with_mxfp8_mixed
from megatron.training.datasets.varlen_dataset import MockVarlenDataset

# 61 blocks, each an attention layer (H: HCA, C: CSA) followed by a MoE layer (E).
_MAIN_PATTERN = "HEHECE" + "HECE" * 29
# The MTP depth: sliding-window attention and a MoE layer.
_MTP_PATTERN = "WE"
_VOCAB_SIZE = 129280
_SEQUENCE_LENGTH = 65536
_CONTEXT_PARALLEL_SIZE = 16

# The NCCL, allocator, HybridEP and Transformer Engine settings of the Megatron Core reference
# run, completed with Bridge's DeepSeek defaults where that run leaves a variable unset.
DEEPSEEK_V4_PRO_ENV = {
    "CUDA_DEVICE_MAX_CONNECTIONS": 32,
    "NCCL_GRAPH_REGISTER": 0,
    "NCCL_NVLS_ENABLE": 0,
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True,graph_capture_record_stream_reuse:True",
    "TORCH_NCCL_AVOID_RECORD_STREAMS": 0,
    "TORCH_NCCL_HIGH_PRIORITY": 1,
    "NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN": 64,
    "NUM_OF_IN_FLIGHT_S2G_DISPATCH_API": 8,
    "NUM_OF_STAGES_DISPATCH_API": 10,
    "NUM_OF_TOKENS_PER_CHUNK_COMBINE_API": 128,
    "NVLINK_DOMAIN_SIZE": 72,
    "USE_MNNVL": 1,
    "NVTE_BWD_LAYERNORM_SM_MARGIN": 20,
    "NVTE_FWD_LAYERNORM_SM_MARGIN": 20,
    "NVTE_CPU_OFFLOAD_V1": 1,
    "NVTE_CUTEDSL_FUSED_GROUPED_MLP": 1,
    "NVTE_FUSED_ATTN": 1,
    "NVTE_NORM_BWD_USE_CUDNN": 1,
    "NVTE_NORM_FWD_USE_CUDNN": 1,
    "NVTE_ALLOW_NONDETERMINISTIC_ALGO": 1,
    # Not from the reference run. Bridge selects PyTorch's legacy NCCL backend: the nccl2
    # default of PyTorch 26.11 deadlocked MoK's async barrier (pytorch#202783) and failed the
    # layer-wise parameter gather when a bucket's first two ranks own nothing (pytorch#200585).
    "TORCH_DIST_USE_NCCL2": 0,
    # Not from the reference run. Capturing per-layer graphs with PP > 1 makes PyTorch print a
    # C++ deprecation warning thousands of times per rank; the flood can stall ranks past the
    # NCCL timeout.
    "TORCH_CPP_LOG_LEVEL": "ERROR",
}


def _deepseek_v4_pro_model() -> DeepSeekV4ModelConfig:
    """Return DeepSeek-V4-Pro: 61 attention/MoE block pairs and one MTP depth, 384 experts."""
    transformer = MLATransformerConfig(
        num_layers=len(_MAIN_PATTERN),
        mtp_num_layers=1,
        mtp_hybrid_override_pattern=_MTP_PATTERN,
        mtp_loss_scaling_factor=0.1,
        is_hybrid_model=True,
        hidden_size=7168,
        num_attention_heads=128,
        ffn_hidden_size=19072,
        add_bias_linear=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        normalization="RMSNorm",
        layernorm_epsilon=1e-6,
        gated_linear_unit=True,
        activation_func=torch.nn.functional.silu,
        activation_func_clamp_value=10.0,
        # MLA over compressed keys and values. Megatron Core derives qk_head_dim and
        # kv_lora_rank (448) from the two head dimensions.
        experimental_attention_variant="dsv4_hybrid",
        csa_compress_ratios=_dsv4_hybrid_csa_compress_ratios(_MAIN_PATTERN, _MTP_PATTERN, 1),
        csa_window_size=128,
        csa_compress_rotary_base=40000,
        q_lora_rank=1536,
        v_head_dim=512,
        qk_pos_emb_head_dim=64,
        qk_layernorm=True,
        output_projection_groups=16,
        output_projection_lora_rank=1024,
        rope_type="yarn",
        rotary_base=10000,
        rotary_scaling_factor=4.0,
        original_max_position_embeddings=_SEQUENCE_LENGTH,
        mscale=1.0,
        mscale_all_dim=1.0,
        dsa_indexer_n_heads=64,
        dsa_indexer_head_dim=128,
        dsa_indexer_topk=1024,
        enable_mhc_connections=True,
        mhc_num_residual_streams=4,
        mhc_sinkhorn_iterations=20,
        num_moe_experts=384,
        moe_ffn_hidden_size=3072,
        moe_shared_expert_intermediate_size=3072,
        moe_router_topk=6,
        moe_router_topk_scaling_factor=2.5,
        moe_router_score_function="sqrtsoftplus",
        moe_router_enable_expert_bias=True,
        moe_router_dtype="fp32",
        # The first three MoE layers look their experts up by token ID.
        moe_num_hash_layers=3,
        hash_moe_vocab_size=_VOCAB_SIZE,
    )
    return DeepSeekV4ModelConfig(
        transformer=transformer,
        hybrid_layer_pattern=_MAIN_PATTERN,
        hybrid_stack_spec=transformer_engine_hybrid_stack_spec,
        vocab_size=_VOCAB_SIZE,
        seq_length=_SEQUENCE_LENGTH,
        position_embedding_type="rope",
    )


@with_launch_env(DEEPSEEK_V4_PRO_ENV)
def deepseek_v4_pro_pretrain_256gpu_gb300_fp8mx_config(
    benchmark_mode: bool = False,
) -> PretrainConfigContainer:
    """Return the DeepSeek-V4-Pro MXFP8 recipe for 256 GB300 GPUs (PP4, VPP4, CP16, EP64).

    It follows a Megatron Core reference run: layer-wise Muon, the MoK megakernel, attention
    captured in Transformer Engine CUDA graphs, and selective recompute of the MLA
    up-projection and mHC. Unlike that run, parameters are gathered without overlap, so step
    times are not comparable with it.
    """
    cfg = _pretrain_common()
    cfg.model = _deepseek_v4_pro_model()
    transformer = cfg.model.transformer
    transformer.pipeline_dtype = torch.bfloat16
    transformer.pipeline_model_parallel_size = 4
    transformer.virtual_pipeline_model_parallel_size = 4
    transformer.expert_model_parallel_size = 64
    transformer.expert_tensor_parallel_size = 1
    # 16 virtual stages: the three hash-routed blocks with the embedding, 14 stages of four
    # blocks, then two blocks with MTP and the loss.
    set_deepseek_v4_pipeline_model_parallel_layout(
        cfg.model, logical_layers_per_stage=[3] + [4] * 14 + [2]
    )
    # One packed document per microbatch, cut into consecutive slices of 4,096 tokens.
    transformer.context_parallel_size = _CONTEXT_PARALLEL_SIZE
    transformer.attention_cp_layout = "contiguous"
    transformer.linear_attention_cp_layout = "contiguous"
    transformer.sequence_packing_scheduler = "dp_balanced"
    transformer.max_seqlen_per_dp_cp_rank = _SEQUENCE_LENGTH // _CONTEXT_PARALLEL_SIZE
    transformer.pad_packed_seq_alignment = "max"
    transformer.calculate_per_token_loss = True

    transformer.apply_rope_fusion = True
    transformer.bias_activation_fusion = True
    transformer.bias_dropout_fusion = True
    transformer.cross_entropy_loss_fusion = True
    transformer.gradient_accumulation_fusion = True
    transformer.deallocate_pipeline_outputs = True
    transformer.dsa_kernel_backend = "cudnn"
    transformer.dsa_indexer_loss_coeff = 0.01
    transformer.dsa_indexer_use_sparse_loss = True
    transformer.use_fused_mhc = True

    transformer.moe_router_load_balancing_type = "seq_aux_loss"
    transformer.moe_aux_loss_coeff = 1e-4
    transformer.moe_router_fusion = True
    transformer.moe_permute_fusion = True
    transformer.moe_router_padding_for_quantization = True
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "hybridep"
    transformer.moe_flex_dispatcher_num_sms = 32
    transformer.moe_hybridep_routing_map_mode = "bool"
    transformer.moe_shared_expert_overlap = False
    # Dispatch, experts and combine of a MoE layer run as one kernel over the expert-parallel
    # group. The schedule capacity bounds the megakernel's buffers.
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
    # Attention-only Transformer Engine graphs: each attention layer captures its input norm and
    # self-attention. The mHC aggregate and the MoE layers stay eager, which selective mHC
    # recompute requires.
    transformer.cuda_graph_impl = "transformer_engine"
    transformer.cuda_graph_modules = ["attn"]
    transformer.cuda_graph_warmup_steps = 1
    # The packed-sequence metadata of a captured graph has 8 document slots; padding takes one.
    transformer.cuda_graph_thd_max_packed_sequences = 8
    transformer.mhc_recompute_attn_cuda_graph_split = True
    cfg.rng.te_rng_tracker = True

    cfg.mixed_precision = bf16_with_mxfp8_mixed()
    cfg.optimizer, cfg.scheduler = distributed_muon_with_cosine_annealing(
        muon_use_nesterov=False,
        muon_num_ns_steps=10,
        lr_warmup_iters=2000,
        max_lr=2e-4,
        min_lr=2e-5,
        weight_decay=0.1,
        clip_grad=1.0,
    )
    cfg.scheduler.lr_warmup_init = 2e-5
    # Megatron Core's layer-wise Muon without padding the shards to a common size.
    cfg.optimizer.use_distributed_optimizer = False
    cfg.optimizer.use_layer_wise_distributed_optimizer = True
    cfg.optimizer.layer_wise_param_layout = "compact"
    cfg.optimizer.muon_coefficient_type = "deepseekv4"
    cfg.optimizer.muon_split_qkv = True
    cfg.optimizer.adam_beta1 = 0.9
    cfg.optimizer.adam_beta2 = 0.999
    cfg.optimizer.adam_eps = 1e-8
    # Bridge gathers parameters synchronously; the reference run overlaps the gather.
    cfg.comm_overlap = CommOverlapConfig(
        tp_comm_overlap=False,
        overlap_grad_reduce=True,
        overlap_param_gather=False,
        overlap_param_gather_with_optimizer_step=False,
        overlap_p2p_comm=True,
        batch_p2p_comm=False,
        align_param_gather=False,
        bucket_size=64000000,
        overlap_moe_expert_parallel_comm=False,
        delay_wgrad_compute=False,
    )
    # The loss is a sum over tokens, divided by their number over all ranks afterwards.
    cfg.ddp.average_in_collective = False

    cfg.train.train_iters = 1_000_000
    cfg.train.global_batch_size = 256
    cfg.train.micro_batch_size = 1
    cfg.train.manual_gc_interval = 10  # The performance recipe's interval, in both modes.
    cfg.validation.eval_interval = 2000
    cfg.checkpoint.save_interval = 2000
    cfg.data = DataConfig(
        dataset=GPTDatasetConfig(
            random_seed=1234,
            sequence_length=_SEQUENCE_LENGTH,
            reset_attention_mask=False,
            reset_position_ids=False,
            eod_mask_loss=False,
            num_dataset_builder_threads=1,
            create_attention_mask=False,
            # Every mock document has the full length, so each fills one microbatch.
            varlen_mock_dataset_config_json=json.dumps(
                {
                    "mode": "distribution",
                    "type": "lognormal",
                    "min_seq_len": _SEQUENCE_LENGTH,
                    "max_seq_len": _SEQUENCE_LENGTH,
                    "mean_seq_len": _SEQUENCE_LENGTH,
                    "lognormal_sigma": 1.1,
                }
            ),
        ),
        dataset_type=MockVarlenDataset,
        dataloader=DataloaderConfig(num_workers=0, dataloader_type="single"),
    )
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = cfg.model.vocab_size
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    if benchmark_mode:
        _benchmark_common(cfg)
        # Bridge's benchmark has no warmup: the 50 steps start at the peak learning rate.
        cfg.scheduler.lr_warmup_iters = 0
    return cfg


__all__ = ["DEEPSEEK_V4_PRO_ENV", "deepseek_v4_pro_pretrain_256gpu_gb300_fp8mx_config"]
