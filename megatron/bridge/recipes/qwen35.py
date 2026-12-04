# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Qwen3.5 text pretraining using MLM config types and MLM's training loop.

The architecture and training settings follow Bridge's Qwen3.5 GB200 text
pretraining recipes (d8cb81b3b7a2dc385e54beedd6bb12b19dc1e7fc). No Bridge package
or Hugging Face download is required. The recipes keep Qwen3.5's 248320-token
architecture vocabulary. Mock data and a NullTokenizer support from-scratch training.

Replace cfg.data and cfg.tokenizer together to train on tokenized real data.

Each Hugging Face block is a Hybrid mixer position (``G`` Gated DeltaNet, ``*`` gated
attention) followed by its feed-forward position (``-`` dense MLP, ``E`` MoE), so the
layer counts and patterns below count two positions per block. Every fourth block uses
full attention. Each recipe trains one multi-token prediction (MTP) layer.

Launch with ``--forward-step megatron.training.forward_steps.llm_step:forward_step``:
``scripts/run_recipe.py`` selects the text step only for configs whose type is
exactly ``GPTModelConfig`` or ``HybridModelConfig``.
"""

import torch
import torch.nn.functional as F

from megatron.bridge.models.qwen.modeling_qwen35.hybrid import qwen35_hybrid_stack_spec
from megatron.bridge.models.qwen.modeling_qwen35.model_config import Qwen35HybridModelConfig
from megatron.bridge.models.transformer_config import TransformerConfig
from megatron.core.datasets.gpt_dataset import GPTDatasetConfig, MockGPTDataset
from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.optimizer import OptimizerConfig
from megatron.training.config import (
    CheckpointConfig,
    DataConfig,
    DataloaderConfig,
    LoggerConfig,
    PretrainConfigContainer,
    RerunStateMachineConfig,
    RNGConfig,
    SchedulerConfig,
    TokenizerConfig,
    TrainingConfig,
    ValidationConfig,
)


def qwen35_text_9b_pretrain_8gpu_gb200_bf16_config() -> PretrainConfigContainer:
    """Return the Qwen3.5 9B text mock pretraining recipe for eight GB200 GPUs.

    All eight GPUs are data parallel. Transformer Engine CUDA graphs capture the
    attention and dense MLP modules.
    """
    hybrid_layer_pattern = "G-G-G-*-" * 8
    transformer = TransformerConfig(
        num_layers=64,
        hidden_size=4096,
        ffn_hidden_size=12288,
        num_attention_heads=16,
        num_query_groups=4,
        kv_channels=256,
        normalization="RMSNorm",
        layernorm_epsilon=1e-6,
        layernorm_zero_centered_gamma=True,
        activation_func=F.silu,
        gated_linear_unit=True,
        add_bias_linear=False,
        add_qkv_bias=False,
        qk_layernorm=True,
        attention_output_gate=True,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        init_method_std=0.02,
        is_hybrid_model=True,
        experimental_attention_variant="gdn",
        linear_attention_freq=[int(symbol == "G") for symbol in hybrid_layer_pattern],
        linear_conv_kernel_dim=4,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        moe_layer_freq=[int(symbol == "E") for symbol in hybrid_layer_pattern],
        mtp_num_layers=1,
        mtp_hybrid_override_pattern="*-",
        mtp_loss_scaling_factor=0.1,
        hetereogenous_dist_checkpoint=True,
        bf16=True,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        autocast_dtype=torch.bfloat16,
        attention_softmax_in_fp32=False,
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        expert_model_parallel_size=1,
        expert_tensor_parallel_size=1,
        sequence_parallel=False,
        transformer_impl="transformer_engine",
        bias_activation_fusion=True,
        masked_softmax_fusion=True,
        apply_rope_fusion=True,
        gradient_accumulation_fusion=True,
        deallocate_pipeline_outputs=True,
        cross_entropy_loss_fusion=True,
        cross_entropy_fusion_impl="native",
        cuda_graph_impl="transformer_engine",
        cuda_graph_modules=["attn", "mlp"],
        cuda_graph_warmup_steps=3,
        use_te_rng_tracker=True,
    )
    return PretrainConfigContainer(
        model=Qwen35HybridModelConfig(
            transformer=transformer,
            vocab_size=248320,
            seq_length=4096,
            hybrid_layer_pattern=hybrid_layer_pattern,
            hybrid_stack_spec=qwen35_hybrid_stack_spec,
            position_embedding_type="rope",
            rotary_base=10000000,
            rotary_percent=0.25,
            share_embeddings_and_output_weights=False,
        ),
        train=TrainingConfig(
            train_iters=300000,
            global_batch_size=128,
            micro_batch_size=2,
            manual_gc=True,
            manual_gc_interval=100,
            manual_gc_eval=True,
        ),
        validation=ValidationConfig(eval_interval=500, eval_iters=32),
        optimizer=OptimizerConfig(
            optimizer="adam",
            lr=3e-4,
            min_lr=3e-5,
            # Bridge's constant weight-decay schedule applies 0.033 at every step.
            weight_decay=0.033,
            adam_beta1=0.9,
            adam_beta2=0.95,
            adam_eps=1e-8,
            clip_grad=1.0,
            bf16=True,
            params_dtype=torch.bfloat16,
            use_distributed_optimizer=True,
            overlap_param_gather=True,
        ),
        scheduler=SchedulerConfig(
            lr_decay_style="cosine",
            lr_warmup_iters=500,
            lr_warmup_init=0.0,
            override_opt_param_scheduler=True,
        ),
        ddp=DistributedDataParallelConfig(
            use_distributed_optimizer=True,
            overlap_grad_reduce=True,
            overlap_param_gather=True,
            bucket_size=128 * 1024 * 1024,
            grad_reduce_in_fp32=False,
            average_in_collective=True,
            check_for_nan_in_grad=False,
        ),
        data=DataConfig(
            dataset=GPTDatasetConfig(
                random_seed=1234,
                sequence_length=4096,
                split="9999,8,2",
                reset_position_ids=False,
                reset_attention_mask=False,
                eod_mask_loss=False,
                create_attention_mask=False,
                num_dataset_builder_threads=1,
            ),
            dataset_type=MockGPTDataset,
            dataloader=DataloaderConfig(
                num_workers=8, data_sharding=True, dataloader_type="single"
            ),
        ),
        tokenizer=TokenizerConfig(tokenizer_type="NullTokenizer", vocab_size=248320),
        logger=LoggerConfig(log_interval=10, log_timers_to_tensorboard=True),
        checkpoint=CheckpointConfig(
            save_interval=500, ckpt_format="torch_dist", fully_parallel_save=True
        ),
        rng=RNGConfig(seed=1234, te_rng_tracker=True),
        rerun_state_machine=RerunStateMachineConfig(check_for_nan_in_loss=False),
    )


def qwen35_text_9b_pretrain_8gpu_gb200_bf16_deterministic_config() -> PretrainConfigContainer:
    """Return the bit-reproducible Qwen3.5 9B text mock pretraining recipe for eight GB200 GPUs.

    Megatron Core requires the torch Gated DeltaNet backend in deterministic mode, which
    needs micro batch size 1 to fit. At startup, deterministic mode sets NCCL_ALGO,
    CUBLAS_WORKSPACE_CONFIG, NVTE_ALLOW_NONDETERMINISTIC_ALGO and NCCL_EP_HT_EM_AG_SCAN_MODE
    to their deterministic defaults unless they are already set.
    """
    cfg = qwen35_text_9b_pretrain_8gpu_gb200_bf16_config()
    cfg.model.transformer.deterministic_mode = True
    cfg.model.transformer.cross_entropy_loss_fusion = False
    cfg.model.transformer.gdn_kernel_backend = "torch"
    cfg.model.transformer.gdn_pre_gated_delta_rule_fusion = False
    cfg.train.micro_batch_size = 1
    return cfg


def qwen35_text_35b_a3b_pretrain_8gpu_gb200_bf16_config() -> PretrainConfigContainer:
    """Return the Qwen3.5 35B-A3B text mock pretraining recipe for eight GB200 GPUs.

    EP8 with NCCL EP over the NVL72 domain, learned routing and the global auxiliary
    load-balancing loss. Transformer Engine CUDA graphs capture attention, the router
    and MoE preprocessing. Export NCCL_EP_HT_EM_PULL_PUSH=1 at launch to select NCCL
    EP's high-throughput expert-major mode (pull dispatch, push combine).

    NCCL EP maps its buffers into every GPU a process can see. On Grace Blackwell nodes,
    launch each rank with only its own GPU visible and set
    ``dist.external_gpu_device_mapping=true`` to avoid that per-step overhead.
    """
    hybrid_layer_pattern = "GEGEGE*E" * 10
    transformer = TransformerConfig(
        num_layers=80,
        hidden_size=2048,
        num_attention_heads=16,
        num_query_groups=2,
        kv_channels=256,
        normalization="RMSNorm",
        layernorm_epsilon=1e-6,
        layernorm_zero_centered_gamma=True,
        activation_func=F.silu,
        gated_linear_unit=True,
        add_bias_linear=False,
        add_qkv_bias=False,
        qk_layernorm=True,
        attention_output_gate=True,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        init_method_std=0.02,
        is_hybrid_model=True,
        experimental_attention_variant="gdn",
        linear_attention_freq=[int(symbol == "G") for symbol in hybrid_layer_pattern],
        linear_conv_kernel_dim=4,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        moe_layer_freq=[int(symbol == "E") for symbol in hybrid_layer_pattern],
        num_moe_experts=256,
        moe_ffn_hidden_size=512,
        moe_shared_expert_intermediate_size=512,
        moe_shared_expert_gate=True,
        moe_router_topk=8,
        moe_router_pre_softmax=False,
        moe_router_load_balancing_type="global_aux_loss",
        moe_aux_loss_coeff=1e-3,
        moe_router_dtype="fp32",
        moe_router_force_load_balancing=False,
        moe_router_padding_for_fp8=False,
        moe_grouped_gemm=True,
        moe_use_grouped_tensor=True,
        moe_token_dispatcher_type="flex",
        moe_flex_dispatcher_backend="ncclep",
        moe_flex_dispatcher_num_sms=32,
        moe_shared_expert_overlap=False,
        moe_router_fusion=True,
        moe_permute_fusion=True,
        mtp_num_layers=1,
        mtp_hybrid_override_pattern="*E",
        mtp_loss_scaling_factor=0.1,
        hetereogenous_dist_checkpoint=True,
        bf16=True,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        autocast_dtype=torch.bfloat16,
        attention_softmax_in_fp32=False,
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        expert_model_parallel_size=8,
        expert_tensor_parallel_size=1,
        sequence_parallel=False,
        transformer_impl="transformer_engine",
        bias_activation_fusion=True,
        masked_softmax_fusion=True,
        apply_rope_fusion=True,
        gradient_accumulation_fusion=True,
        deallocate_pipeline_outputs=True,
        cross_entropy_loss_fusion=True,
        cross_entropy_fusion_impl="native",
        # Fixed-length text batches can use the router and preprocessing scopes.
        cuda_graph_impl="transformer_engine",
        cuda_graph_modules=["attn", "moe_router", "moe_preprocess"],
        cuda_graph_warmup_steps=3,
        use_te_rng_tracker=True,
    )
    return PretrainConfigContainer(
        model=Qwen35HybridModelConfig(
            transformer=transformer,
            vocab_size=248320,
            seq_length=4096,
            hybrid_layer_pattern=hybrid_layer_pattern,
            hybrid_stack_spec=qwen35_hybrid_stack_spec,
            position_embedding_type="rope",
            rotary_base=10000000,
            rotary_percent=0.25,
            share_embeddings_and_output_weights=False,
        ),
        train=TrainingConfig(
            train_iters=300000,
            global_batch_size=512,
            # Learned routing runs out of memory at micro batch size 4 on GB200.
            micro_batch_size=1,
            manual_gc=True,
            manual_gc_interval=100,
            manual_gc_eval=True,
        ),
        validation=ValidationConfig(eval_interval=500, eval_iters=32),
        optimizer=OptimizerConfig(
            optimizer="adam",
            lr=3e-4,
            min_lr=3e-5,
            # Bridge's constant weight-decay schedule applies 0.033 at every step.
            weight_decay=0.033,
            adam_beta1=0.9,
            adam_beta2=0.95,
            adam_eps=1e-8,
            clip_grad=1.0,
            bf16=True,
            params_dtype=torch.bfloat16,
            use_distributed_optimizer=True,
            overlap_param_gather=False,
            overlap_param_gather_with_optimizer_step=False,
        ),
        scheduler=SchedulerConfig(
            lr_decay_style="cosine",
            lr_warmup_iters=500,
            lr_warmup_init=0.0,
            override_opt_param_scheduler=True,
        ),
        ddp=DistributedDataParallelConfig(
            use_distributed_optimizer=True,
            overlap_grad_reduce=False,
            overlap_param_gather=False,
            bucket_size=128 * 1024 * 1024,
            grad_reduce_in_fp32=True,
            average_in_collective=True,
            check_for_nan_in_grad=True,
        ),
        data=DataConfig(
            dataset=GPTDatasetConfig(
                random_seed=1234,
                sequence_length=4096,
                split="9999,8,2",
                reset_position_ids=False,
                reset_attention_mask=False,
                eod_mask_loss=False,
                create_attention_mask=False,
                num_dataset_builder_threads=1,
            ),
            dataset_type=MockGPTDataset,
            dataloader=DataloaderConfig(
                num_workers=8, data_sharding=True, dataloader_type="single"
            ),
        ),
        tokenizer=TokenizerConfig(tokenizer_type="NullTokenizer", vocab_size=248320),
        logger=LoggerConfig(log_interval=10, log_timers_to_tensorboard=True),
        checkpoint=CheckpointConfig(
            save_interval=500, ckpt_format="torch_dist", fully_parallel_save=True
        ),
        rng=RNGConfig(seed=1234, te_rng_tracker=True),
    )
