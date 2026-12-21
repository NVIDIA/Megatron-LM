# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""DeepSeek-V4.1-Flash pretraining on GB300 using MLM config types and MLM's training loop.

A from-scratch throughput preset of the Bridge-local DeepSeek-V4.1 model on mock data, for 16
GPUs: every microbatch is one packed 64K-token document over 16 context-parallel ranks (4,096
tokens per GPU), with MXFP8 GEMMs and the Muon optimizer. The 16 GPUs carry the work per GPU of
the released model on 128: 48 of the 384 experts over 8 expert-parallel ranks (6 per GPU) and
3M rows of each Engram layer's tables per GPU. Routing is forced to be balanced, as it has to be
for random tokens. Model weights are not downloaded. Constructing the recipe reads the Hugging
Face model config and tokenizer of deepseek-ai/DeepSeek-V4.1-Flash (or their cached copies):
the Engram hashes are derived from the tokenizer.

The weights of the quantized layers are kept in MXFP8 (fp8_param) and the gradients are
accumulated in BF16 buffers, which leaves a 277 GiB GPU room for the activations of a pass
without recomputation next to the gradient buffers and the optimizer state. On 16 GB300 a step
of 32 microbatches takes about 36 s and allocates up to 210 GiB per GPU.
deepseek_v41_flash_pretrain_16gpu_megakernel_config runs the MoE layers on Megatron Core's MoK
megakernel, which needs the MoK package: 22 to 28 s per step, varying from step to step, up to
191 GiB per GPU. deepseek_v41_flash_pretrain_16gpu_cuda_graph_config also runs each step's
forward and backward passes in one CUDA graph, on ordinary 64K-token rows instead of packed
documents: 15.5 s per step, up to 193 GiB per GPU. (The two eager timings were taken without
the Muon SYRK kernels, which change a step by about 0.1 s; the first of them before the Engram
gate ran on its fused kernel.)

deepseek_v41_flash_pretrain_128gpu_cuda_graph_config is the graph recipe for the whole released
model on 128 GB300: all 384 experts over 64 expert-parallel ranks, the released Engram tables
and 8 data-parallel replicas, 256 microbatches per step. A step takes 16.1 s (the median of 18
steps was 16.13 s) and allocates up to 207 GiB per GPU; 256 GiB of a GPU's 277 GiB are in use,
46 GiB of them outside PyTorch's allocator, mostly NCCL's channel buffers. With the compact
layout of Megatron's layer-wise optimizer in place of the scalar optimizer for the Engram
projection (see that recipe), a step took 16.6 to 16.7 s and allocated up to 200 GiB.

Replace cfg.data and cfg.tokenizer together to train on tokenized real data.
"""

import json

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.models.common.recipes.common import _pretrain_common
from megatron.bridge.models.common.recipes.optimizer_utils import (
    distributed_muon_with_cosine_annealing,
)
from megatron.core.datasets.gpt_dataset import GPTDatasetConfig, MockGPTDataset
from megatron.training.config import DataConfig, DataloaderConfig, PretrainConfigContainer
from megatron.training.datasets.varlen_dataset import MockVarlenDataset

HF_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
SEQUENCE_LENGTH = 65536
CONTEXT_PARALLEL_SIZE = 16


def deepseek_v41_flash_pretrain_16gpu_config() -> PretrainConfigContainer:
    """Return the DeepSeek-V4.1-Flash mock pretraining recipe as native MLM configuration."""
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained(HF_MODEL).get_model_config()
    cfg.model.seq_length = SEQUENCE_LENGTH
    transformer = cfg.model.transformer
    transformer.bf16 = True
    transformer.params_dtype = torch.bfloat16
    transformer.fp8 = "e4m3"
    transformer.fp8_recipe = "mxfp8"
    transformer.fp8_param = True

    # One packed document per microbatch, cut into consecutive slices of 4,096 tokens.
    transformer.context_parallel_size = CONTEXT_PARALLEL_SIZE
    transformer.linear_cp_layout = transformer.attention_cp_layout = "contiguous"
    transformer.sequence_packing_scheduler = "dp_balanced"
    transformer.max_seqlen_per_dp_cp_rank = SEQUENCE_LENGTH // CONTEXT_PARALLEL_SIZE
    transformer.max_seq_length_per_sample = SEQUENCE_LENGTH
    transformer.calculate_per_token_loss = True
    transformer.cross_entropy_loss_fusion = True
    transformer.cross_entropy_fusion_impl = "native"

    transformer.num_moe_experts = 48
    transformer.expert_model_parallel_size = 8
    transformer.engram_table_vocab_size = 1_000_000
    transformer.moe_grouped_gemm = True
    transformer.moe_permute_fusion = True
    transformer.moe_router_fusion = True
    transformer.moe_router_padding_for_quantization = True
    transformer.moe_router_load_balancing_type = "seq_aux_loss"
    transformer.moe_aux_loss_coeff = 1e-4
    transformer.moe_router_bias_update_rate = 1e-3
    # Random tokens do not train a router; every expert gets the same share of them.
    transformer.moe_router_force_load_balancing = True

    transformer.dsa_indexer_loss_coeff = 1e-2
    transformer.dsa_indexer_use_sparse_loss = True

    cfg.train.train_iters = 50
    cfg.train.global_batch_size = 32
    cfg.train.micro_batch_size = 1
    cfg.train.manual_gc_interval = 10
    cfg.validation.eval_iters = 0
    cfg.validation.eval_interval = 200

    cfg.optimizer, cfg.scheduler = distributed_muon_with_cosine_annealing(
        muon_momentum=0.95,
        muon_use_nesterov=True,
        muon_num_ns_steps=10,
        muon_tp_mode="duplicated",
        muon_extra_scale_factor=0.18,
        muon_scalar_optimizer="adam",
        lr_warmup_iters=0,
        weight_decay=0.1,
        max_lr=2e-4,
        min_lr=2e-5,
        clip_grad=1.0,
    )
    cfg.optimizer.muon_split_qkv_per_head = True
    # The Triton SYRK kernels tune themselves for every matrix shape on first use: about half
    # an hour in the first step unless TRITON_CACHE_DIR holds an earlier run's results.
    cfg.optimizer.muon_use_syrk = True
    cfg.optimizer.adam_beta1 = 0.9
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.adam_eps = 1e-20
    cfg.optimizer.overlap_param_gather = True
    # MXFP8 weights are gathered as such, through the gradient buffer.
    cfg.optimizer.reuse_grad_buf_for_mxfp8_param_ag = True
    cfg.ddp.fp8_param_gather = True
    # Gradients are accumulated in BF16: FP32 buffers take 37 GiB more per GPU.
    cfg.ddp.grad_reduce_in_fp32 = False
    cfg.scheduler.lr_warmup_init = 2e-5
    # The loss is a sum over tokens, divided by their number over all ranks afterwards.
    cfg.ddp.average_in_collective = False

    cfg.data = DataConfig(
        dataset=GPTDatasetConfig(
            random_seed=1234,
            sequence_length=SEQUENCE_LENGTH,
            reset_attention_mask=False,
            reset_position_ids=False,
            eod_mask_loss=False,
            num_dataset_builder_threads=1,
            create_attention_mask=False,
            varlen_mock_dataset_config_json=json.dumps(
                {
                    "mode": "distribution",
                    "type": "lognormal",
                    "format": "thd",
                    "min_seq_len": SEQUENCE_LENGTH,
                    "max_seq_len": SEQUENCE_LENGTH,
                    "mean_seq_len": SEQUENCE_LENGTH,
                    "lognormal_sigma": 1.1,
                }
            ),
        ),
        dataset_type=MockVarlenDataset,
        dataloader=DataloaderConfig(num_workers=0, dataloader_type="single"),
    )
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = cfg.model.vocab_size

    cfg.checkpoint.save = None
    cfg.checkpoint.load = None
    cfg.logger.log_interval = 1
    cfg.logger.log_throughput = True
    return cfg


def deepseek_v41_flash_pretrain_16gpu_megakernel_config() -> PretrainConfigContainer:
    """Return the recipe with the MoE layers on Megatron Core's MoK megakernel.

    Dispatch, experts and combine of an MoE layer run as one kernel over the expert-parallel
    group instead of an all-to-all exchange around grouped GEMMs. Needs the MoK package (see
    megatron/core/transformer/moe/README.md).
    """
    cfg = deepseek_v41_flash_pretrain_16gpu_config()
    transformer = cfg.model.transformer
    transformer.moe_megakernel_backend = "mok"
    # The megakernel writes the experts' gradients into the gradient buffers itself.
    transformer.gradient_accumulation_fusion = True
    # The schedule capacity bounds the megakernel's buffers: the default keeps about 30 GiB more.
    transformer.moe_megakernel_backend_config = {
        "fwd_num_comm_sms": 34,
        "bwd_num_comm_sms": 34,
        "minibatch_size": 8192,
        "macrobatch_size": 32768,
        "schedule_capacity_multiplier": 0.0625,
        "all_gather_top_experts_chunk_bytes": 2048,
    }
    return cfg


def deepseek_v41_flash_pretrain_16gpu_cuda_graph_config() -> PretrainConfigContainer:
    """Return the megakernel recipe with each step's forward and backward passes in one CUDA graph.

    The first step runs eagerly, the second is captured, and every later step replays the
    captured kernels and messages, which the GPU then runs back to back. A replay has the
    shapes of the captured step, so every microbatch is one ordinary 64K-token row here, not
    a document that the packing scheduler lays out: the same work on mock data.
    """
    cfg = deepseek_v41_flash_pretrain_16gpu_megakernel_config()
    transformer = cfg.model.transformer
    transformer.cuda_graph_impl = "full_iteration"
    transformer.cuda_graph_warmup_steps = 1
    # The graph replays the random streams of Transformer Engine's tracker.
    cfg.rng.te_rng_tracker = True

    transformer.sequence_packing_scheduler = None
    transformer.max_seqlen_per_dp_cp_rank = None
    cfg.data = DataConfig(
        dataset=GPTDatasetConfig(
            random_seed=1234,
            sequence_length=SEQUENCE_LENGTH,
            reset_attention_mask=False,
            reset_position_ids=False,
            eod_mask_loss=False,
            num_dataset_builder_threads=1,
            create_attention_mask=False,
        ),
        dataset_type=MockGPTDataset,
        dataloader=DataloaderConfig(num_workers=0, dataloader_type="single"),
    )
    return cfg


def deepseek_v41_flash_pretrain_128gpu_cuda_graph_config() -> PretrainConfigContainer:
    """Return the CUDA-graph recipe for the whole released model on 128 GPUs.

    All 384 experts over 64 expert-parallel ranks (6 per GPU, as on 16 GPUs), the released
    Engram tables of 16M rows each over the same 64 ranks (6M rows of each Engram layer per
    GPU, twice the 16-GPU recipe's), and 8 data-parallel replicas of the 16 context-parallel
    ranks: a step is 256 microbatches of 64K tokens, 32 per replica. The megakernel needs an
    expert-parallel group inside one NVLink domain, so the job takes two racks of 16 nodes,
    each holding one group.

    The Engram projection is updated by the scalar optimizer here, not by Muon. Megatron's
    layer-wise optimizer gives each of the 128 ranks that share the Muon-updated weights a
    shard the size of the largest of them. With the projection among them (157M elements,
    four times the next) the buffer of the quantized weights' gradients has 20B elements on
    every GPU, 5.4B without it: 28 GiB less, without which the released tables do not fit
    a 277 GiB GPU. Setting cfg.optimizer.layer_wise_param_layout = "compact" instead (and
    engram_projection_use_muon back to True) keeps the projection under Muon without the
    padding, at a slower step; launch that with NCCL_GRAPH_REGISTER=0, without which the
    replay of the graph crashed in NCCL 2.31.

    On 128 GB300 a step takes 16.1 s from the third on, with single steps up to 3 s slower in
    the measured run and up to 207 GiB allocated per GPU. The first step runs eagerly and
    builds the kernels (about 7 minutes), the second captures the graph (52 s).
    """
    cfg = deepseek_v41_flash_pretrain_16gpu_cuda_graph_config()
    transformer = cfg.model.transformer
    transformer.num_moe_experts = 384
    transformer.expert_model_parallel_size = 64
    transformer.engram_table_vocab_size = 16_000_000
    transformer.engram_projection_use_muon = False
    cfg.train.global_batch_size = 256
    return cfg
