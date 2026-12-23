# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""GLM-5 and GLM-5.2 GB200 pretraining, SFT and LoRA using MLM config types and MLM's training loop.

The ``*_pretrain_*`` recipes follow the Megatron Bridge recipes of the same name at
d88be3081f5cc3ddeb3e7c62bb28cd758641a79f (``recipes/glm/gb200/glm5.py``), adapted to
native MLM config ownership. No separate Bridge package is required. These are bounded
from-scratch mock pretraining presets with the fused cuDNN DSA kernels. Model weights are not
downloaded: constructing a recipe reads the Hugging Face config of zai-org/GLM-5 or
zai-org/GLM-5.2 at the revision Bridge pins (or its cached copy). The GLM tokenizer loads at
startup from the repository's main branch, since MLM's TokenizerConfig has no revision field.
Replace cfg.data and cfg.tokenizer together to train them on tokenized real data.

The ``*_sft_*`` recipes follow Bridge's recipes of the same name at
c935cf1354b6b5e953b5fddc2d031e6237374be6, adapted the same way: bounded full fine-tuning
with NCCL EP, on conversations packed offline into rows of the recipe's sequence length and
tokenized with the checkpoint's own tokenizer and chat template (read from the main branch, as
above). The 8K recipes read the first 10,000 conversations of the Tulu 3 SFT mixture at the
revision Bridge pins from the Hugging Face Hub (or its cache) and write the packed data under
work/data/. The 128K recipes read chat JSONL that you provide in
work/data/<glm5|glm5-2>/synthetic-long-sft-128k. Set cfg.checkpoint.pretrained_checkpoint to
a Megatron checkpoint of the same model to fine-tune it; without one, training starts from
random weights.

The ``*_peft_*`` recipes follow Bridge's recipes of the same name at the same commit, adapted
the same way: bounded LoRA fine-tuning with the all-to-all dispatcher on the first 10,000 Tulu 3
conversations, packed offline into 2,048-token rows. They train rank-8 adapters (alpha 16) on
the MLA projections of every decoder and MTP layer; the base model stays frozen. Unlike Bridge,
native LoRA does not train the linear_kv_up_proj adapters yet (see the note in each recipe). Set
cfg.checkpoint.pretrained_checkpoint to a torch_dist Megatron checkpoint of the same model:
native LoRA loads the frozen base from it before attaching the adapters, and validation rejects
a LoRA recipe without one.

Launch with MLM's examples/bridge/recipes/run_recipe.py as shown in
megatron.bridge.models.glm.glm5.recipes.h100.glm5, with MODULE set to this module and --nnodes and
--nproc-per-node giving the GPU count in the recipe name.

Native configs carry no process environment. Bridge launches every recipe here with the
variables below; export them before launching.

    NCCL_GRAPH_REGISTER=0 NCCL_NVLS_ENABLE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    TORCH_NCCL_AVOID_RECORD_STREAMS=1 TORCH_NCCL_HIGH_PRIORITY=1

Bridge launches the SFT recipes with these as well; the second line selects NCCL EP's
high-throughput expert-major mode (pull dispatch, push combine).

    CUDA_DEVICE_MAX_CONNECTIONS=32 NVTE_BWD_LAYERNORM_SM_MARGIN=20 NVTE_FWD_LAYERNORM_SM_MARGIN=20
    NCCL_EP_HT_EM_PULL_PUSH=1
"""

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.models.common.recipes.common import _pretrain_common, _sft_common
from megatron.bridge.models.glm.glm5.glm5_config import glm_hybrid_pattern, split_glm_pattern
from megatron.training.config import PretrainConfigContainer
from megatron.training.config.mixed_precision import bf16_mixed
from megatron.training.peft import LoRAConfig


def glm52_pretrain_192gpu_gb200_bf16_config() -> PretrainConfigContainer:
    """Return the GLM-5.2 bounded pretraining recipe for 192 GB200 GPUs (TP1, PP6, EP32)."""
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained(
        "zai-org/GLM-5.2", revision="4d67f66cc64d3219133b767c253b2ad1425c6c88"
    ).get_model_config()
    # Match Bridge's tokenizer-owned vocabulary policy for from-scratch pretraining.
    # MLM binds the padded tokenizer size during startup when model.vocab_size is unset.
    cfg.model.vocab_size = None
    cfg.model.seq_length = 4096
    # The last stage also hosts the MTP layer and both loss heads, and 16 decoder layers there
    # leave no room for NCCL buffers when training resumes with loaded optimizer state. Every
    # stage after the first starts on a layer that computes its own DSA top-k indices.
    cfg.model.hybrid_layer_pattern = split_glm_pattern(
        cfg.model.hybrid_layer_pattern, [14, 16, 12, 12, 12, 12]
    )
    transformer = cfg.model.transformer
    transformer.pipeline_dtype = torch.bfloat16
    transformer.pipeline_model_parallel_size = 6
    transformer.expert_model_parallel_size = 32
    transformer.expert_tensor_parallel_size = 1
    transformer.dsa_kernel_backend = "cudnn"
    transformer.mtp_num_layers = 1
    transformer.calculate_per_token_loss = True
    transformer.cross_entropy_loss_fusion = False
    transformer.moe_token_dispatcher_type = "alltoall"
    transformer.moe_flex_dispatcher_backend = None
    transformer.moe_shared_expert_overlap = False
    transformer.persist_layer_norm = True
    transformer.bias_activation_fusion = True
    transformer.recompute_granularity = "full"
    transformer.recompute_method = "uniform"
    transformer.recompute_num_layers = 1
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 1024
    cfg.train.micro_batch_size = 1
    cfg.train.manual_gc_interval = 10
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.params_dtype = torch.bfloat16
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.overlap_param_gather = False
    cfg.scheduler.lr_warmup_iters = 40
    # Bridge fixes the decay horizon when it builds the recipe, so overriding train_iters keeps it.
    cfg.scheduler.lr_decay_iters = 100
    cfg.ddp.grad_reduce_in_fp32 = False
    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.average_in_collective = False
    cfg.data.dataloader.num_workers = 8
    cfg.logger.log_interval = 1
    cfg.tokenizer.tokenizer_model = "zai-org/GLM-5.2"
    cfg.checkpoint.save_interval = 50
    cfg.checkpoint.load = None
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def glm5_pretrain_192gpu_gb200_bf16_config() -> PretrainConfigContainer:
    """Return the GLM-5 bounded pretraining recipe for 192 GB200 GPUs (TP1, PP6, EP32)."""
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained(
        "zai-org/GLM-5", revision="4e6698ba8e85059d749020e3c4d2123719f23926"
    ).get_model_config()
    # Match Bridge's tokenizer-owned vocabulary policy for from-scratch pretraining.
    # MLM binds the padded tokenizer size during startup when model.vocab_size is unset.
    cfg.model.vocab_size = None
    cfg.model.seq_length = 4096
    # The last stage also hosts the MTP layer and both loss heads, and 16 decoder layers there
    # leave no room for NCCL buffers when training resumes with loaded optimizer state.
    cfg.model.hybrid_layer_pattern = split_glm_pattern(
        cfg.model.hybrid_layer_pattern, [14, 16, 12, 12, 12, 12]
    )
    transformer = cfg.model.transformer
    transformer.pipeline_dtype = torch.bfloat16
    transformer.pipeline_model_parallel_size = 6
    transformer.expert_model_parallel_size = 32
    transformer.expert_tensor_parallel_size = 1
    transformer.dsa_kernel_backend = "cudnn"
    transformer.mtp_num_layers = 1
    transformer.calculate_per_token_loss = True
    transformer.cross_entropy_loss_fusion = False
    transformer.moe_token_dispatcher_type = "alltoall"
    transformer.moe_flex_dispatcher_backend = None
    transformer.moe_shared_expert_overlap = False
    transformer.persist_layer_norm = True
    transformer.bias_activation_fusion = True
    transformer.recompute_granularity = "full"
    transformer.recompute_method = "uniform"
    transformer.recompute_num_layers = 1
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 1024
    cfg.train.micro_batch_size = 1
    cfg.train.manual_gc_interval = 10
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.params_dtype = torch.bfloat16
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.overlap_param_gather = False
    cfg.scheduler.lr_warmup_iters = 40
    # Bridge fixes the decay horizon when it builds the recipe, so overriding train_iters keeps it.
    cfg.scheduler.lr_decay_iters = 100
    cfg.ddp.grad_reduce_in_fp32 = False
    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.average_in_collective = False
    cfg.data.dataloader.num_workers = 8
    cfg.logger.log_interval = 1
    cfg.tokenizer.tokenizer_model = "zai-org/GLM-5"
    cfg.checkpoint.save_interval = 50
    cfg.checkpoint.load = None
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def glm52_proxy_pretrain_16gpu_gb200_bf16_config() -> PretrainConfigContainer:
    """Return the GLM-5.2 eight-layer proxy pretraining recipe for 16 GB200 GPUs (TP1, PP2, EP8).

    The proxy keeps GLM-5.2's layer widths, its 256-expert top-8 routing, DSA index sharing and
    the MTP layer, but only the first 8 of its 78 decoder layers: 3 dense and 5 MoE. DSA computes
    top-k indices in layers 0, 1, 2 and 6, and layers 3 to 5 and 7 reuse them, as in the full
    model. Warm-start it through ``checkpoint.pretrained_checkpoint`` from the same cut of the
    pinned checkpoint: decoder layers 0 to 7, the MTP layer renumbered as layer 8, the embedding
    and the output head, with ``num_hidden_layers`` set to 8. Every kept layer then sees the
    hidden states it was trained on. For that warm start the proxy keeps the checkpoint's
    154,880-row vocabulary instead of taking it from the tokenizer.
    """
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained(
        "zai-org/GLM-5.2", revision="4d67f66cc64d3219133b767c253b2ad1425c6c88"
    ).get_model_config()
    cfg.model.seq_length = 4096
    # The second stage starts on layer 6, which computes its own DSA top-k indices, and also
    # hosts the MTP layer and both loss heads.
    cfg.model.hybrid_layer_pattern = split_glm_pattern(
        glm_hybrid_pattern(num_layers=8, first_k_dense_replace=3), [6, 2]
    )
    transformer = cfg.model.transformer
    transformer.pipeline_dtype = torch.bfloat16
    transformer.pipeline_model_parallel_size = 2
    transformer.expert_model_parallel_size = 8
    transformer.expert_tensor_parallel_size = 1
    transformer.dsa_kernel_backend = "cudnn"
    transformer.mtp_num_layers = 1
    transformer.calculate_per_token_loss = True
    transformer.cross_entropy_loss_fusion = False
    transformer.moe_token_dispatcher_type = "alltoall"
    transformer.moe_flex_dispatcher_backend = None
    transformer.moe_shared_expert_overlap = False
    transformer.persist_layer_norm = True
    transformer.bias_activation_fusion = True
    transformer.recompute_granularity = "full"
    transformer.recompute_method = "uniform"
    transformer.recompute_num_layers = 1
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 128
    cfg.train.micro_batch_size = 1
    cfg.train.manual_gc_interval = 10
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    # The warm start's output head first adapts to layer-7 hidden states: a 3e-4 peak drives the
    # loss above 30 within 10 steps, while 3e-5 settles after a short rise during warmup.
    cfg.optimizer.lr = 3e-5
    cfg.optimizer.min_lr = 3e-6
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.params_dtype = torch.bfloat16
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.overlap_param_gather = False
    cfg.scheduler.lr_warmup_iters = 10
    # Bridge fixes the decay horizon when it builds the recipe, so overriding train_iters keeps it.
    cfg.scheduler.lr_decay_iters = 100
    cfg.ddp.grad_reduce_in_fp32 = False
    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.average_in_collective = False
    cfg.data.dataloader.num_workers = 8
    cfg.logger.log_interval = 1
    cfg.tokenizer.tokenizer_model = "zai-org/GLM-5.2"
    # A convergence check: one save of the 62B-parameter proxy with its optimizer state would
    # write about 0.9 TB.
    cfg.checkpoint.save = None
    cfg.checkpoint.load = None
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def glm52_sft_192gpu_gb200_bf16_config() -> PretrainConfigContainer:
    """Return the GLM-5.2 bounded full SFT recipe for 192 GB200 GPUs (TP1, PP6, CP4, EP32).

    Early, unoptimized recipe: it uses full activation recompute on every layer.

    It fine-tunes on the first 10,000 Tulu 3 conversations, packed offline into 8,192-token rows.
    """
    # Optional dataset dependencies are needed only when building an SFT recipe.
    from megatron.bridge.data.builders.gpt_sft import GPTSFTDatasetConfig
    from megatron.bridge.data.packing.config import PackedSequenceSpecs
    from megatron.bridge.data.sft_processing import ChatSFTPreprocessingConfig
    from megatron.bridge.data.sources.hf import HFDatasetSourceConfig

    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained(
        "zai-org/GLM-5.2", revision="4d67f66cc64d3219133b767c253b2ad1425c6c88"
    ).get_model_config()
    cfg.model.seq_length = 8192
    cfg.model.hybrid_layer_pattern = split_glm_pattern(
        cfg.model.hybrid_layer_pattern, [14, 12, 12, 12, 12, 16]
    )
    transformer = cfg.model.transformer
    transformer.pipeline_model_parallel_size = 6
    transformer.context_parallel_size = 4
    transformer.expert_model_parallel_size = 32
    transformer.expert_tensor_parallel_size = 1
    transformer.dsa_kernel_backend = "cudnn"
    transformer.mtp_num_layers = 1
    transformer.calculate_per_token_loss = True
    transformer.cross_entropy_loss_fusion = False
    transformer.moe_flex_dispatcher_backend = "ncclep"
    # Device-side expert token counts: the legacy grouped MLP syncs them to the host every
    # layer, which NCCL EP's faster dispatch exposes as a CPU stall.
    transformer.moe_use_grouped_tensor = True
    transformer.moe_shared_expert_overlap = False
    transformer.persist_layer_norm = True
    transformer.bias_activation_fusion = True
    transformer.recompute_granularity = "full"
    transformer.recompute_method = "uniform"
    transformer.recompute_num_layers = 1
    cfg.mixed_precision = bf16_mixed()
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 8
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 10
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 10
    # Bridge fixes the decay horizon when it builds the recipe, so overriding train_iters keeps it.
    cfg.scheduler.lr_decay_iters = 100
    cfg.ddp.average_in_collective = False
    cfg.data.dataset = GPTSFTDatasetConfig(
        seq_length=8192,
        hf_dataset=HFDatasetSourceConfig(
            dataset_name="tulu3",
            split="train[:10000]",
            load_kwargs={"revision": "b14afda60f1bbebe55d5d2fa1e4df5042f97f8be"},
        ),
        hf_output_root="work/data/glm5-2/tulu3-full-sft-gb200-8k-v5",
        preprocessing=ChatSFTPreprocessingConfig(),
        enable_offline_packing=True,
        # Context parallelism pads every conversation to a multiple of 2 x CP. The length cap
        # leaves room for that padding in the packed row.
        offline_packing_specs=PackedSequenceSpecs(
            packed_sequence_size=8192, max_single_sequence_length=8184, pad_seq_to_mult=8
        ),
        dataset_kwargs={"pad_to_max_length": True},
        seed=1234,
        do_validation=False,
        do_test=False,
    )
    cfg.data.dataloader.num_workers = 2
    cfg.tokenizer.tokenizer_model = "zai-org/GLM-5.2"
    cfg.checkpoint.load = None
    cfg.checkpoint.save_optim = False
    cfg.checkpoint.save_rng = False
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def glm5_sft_192gpu_gb200_bf16_config() -> PretrainConfigContainer:
    """Return the GLM-5 bounded full SFT recipe for 192 GB200 GPUs (TP1, PP6, CP4, EP32).

    Early, unoptimized recipe: it uses full activation recompute on every layer.

    It fine-tunes on the first 10,000 Tulu 3 conversations, packed offline into 8,192-token rows.
    """
    # Optional dataset dependencies are needed only when building an SFT recipe.
    from megatron.bridge.data.builders.gpt_sft import GPTSFTDatasetConfig
    from megatron.bridge.data.packing.config import PackedSequenceSpecs
    from megatron.bridge.data.sft_processing import ChatSFTPreprocessingConfig
    from megatron.bridge.data.sources.hf import HFDatasetSourceConfig

    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained(
        "zai-org/GLM-5", revision="4e6698ba8e85059d749020e3c4d2123719f23926"
    ).get_model_config()
    cfg.model.seq_length = 8192
    cfg.model.hybrid_layer_pattern = split_glm_pattern(
        cfg.model.hybrid_layer_pattern, [14, 12, 12, 12, 12, 16]
    )
    transformer = cfg.model.transformer
    transformer.pipeline_model_parallel_size = 6
    transformer.context_parallel_size = 4
    transformer.expert_model_parallel_size = 32
    transformer.expert_tensor_parallel_size = 1
    transformer.dsa_kernel_backend = "cudnn"
    transformer.mtp_num_layers = 1
    transformer.calculate_per_token_loss = True
    transformer.cross_entropy_loss_fusion = False
    transformer.moe_flex_dispatcher_backend = "ncclep"
    # Device-side expert token counts: the legacy grouped MLP syncs them to the host every
    # layer, which NCCL EP's faster dispatch exposes as a CPU stall.
    transformer.moe_use_grouped_tensor = True
    transformer.moe_shared_expert_overlap = False
    transformer.persist_layer_norm = True
    transformer.bias_activation_fusion = True
    transformer.recompute_granularity = "full"
    transformer.recompute_method = "uniform"
    transformer.recompute_num_layers = 1
    cfg.mixed_precision = bf16_mixed()
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 8
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 10
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 10
    # Bridge fixes the decay horizon when it builds the recipe, so overriding train_iters keeps it.
    cfg.scheduler.lr_decay_iters = 100
    cfg.ddp.average_in_collective = False
    cfg.data.dataset = GPTSFTDatasetConfig(
        seq_length=8192,
        hf_dataset=HFDatasetSourceConfig(
            dataset_name="tulu3",
            split="train[:10000]",
            load_kwargs={"revision": "b14afda60f1bbebe55d5d2fa1e4df5042f97f8be"},
        ),
        hf_output_root="work/data/glm5/tulu3-full-sft-gb200-8k-v5",
        preprocessing=ChatSFTPreprocessingConfig(),
        enable_offline_packing=True,
        # Context parallelism pads every conversation to a multiple of 2 x CP. The length cap
        # leaves room for that padding in the packed row.
        offline_packing_specs=PackedSequenceSpecs(
            packed_sequence_size=8192, max_single_sequence_length=8184, pad_seq_to_mult=8
        ),
        dataset_kwargs={"pad_to_max_length": True},
        seed=1234,
        do_validation=False,
        do_test=False,
    )
    cfg.data.dataloader.num_workers = 2
    cfg.tokenizer.tokenizer_model = "zai-org/GLM-5"
    cfg.checkpoint.load = None
    cfg.checkpoint.save_optim = False
    cfg.checkpoint.save_rng = False
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def glm52_sft_192gpu_gb200_bf16_128k_config() -> PretrainConfigContainer:
    """Return the GLM-5.2 128K packed SFT recipe for 192 GB200 GPUs (TP1, PP6, CP32, EP32).

    Early, unoptimized recipe: it uses full activation recompute on every layer.

    It packs the conversations of work/data/glm5-2/synthetic-long-sft-128k offline into
    131,072-token rows.
    """
    # Optional dataset dependencies are needed only when building an SFT recipe.
    from megatron.bridge.data.builders.gpt_sft import GPTSFTDatasetConfig
    from megatron.bridge.data.packing.config import PackedSequenceSpecs
    from megatron.bridge.data.sft_processing import ChatSFTPreprocessingConfig

    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained(
        "zai-org/GLM-5.2", revision="4d67f66cc64d3219133b767c253b2ad1425c6c88"
    ).get_model_config()
    cfg.model.seq_length = 131072
    cfg.model.hybrid_layer_pattern = split_glm_pattern(
        cfg.model.hybrid_layer_pattern, [14, 16, 12, 12, 12, 12]
    )
    transformer = cfg.model.transformer
    transformer.pipeline_model_parallel_size = 6
    transformer.context_parallel_size = 32
    transformer.expert_model_parallel_size = 32
    transformer.expert_tensor_parallel_size = 1
    transformer.dsa_kernel_backend = "cudnn"
    transformer.mtp_num_layers = 1
    transformer.calculate_per_token_loss = True
    transformer.cross_entropy_loss_fusion = False
    transformer.moe_flex_dispatcher_backend = "ncclep"
    # Device-side expert token counts: the legacy grouped MLP syncs them to the host every
    # layer, which NCCL EP's faster dispatch exposes as a CPU stall.
    transformer.moe_use_grouped_tensor = True
    transformer.moe_shared_expert_overlap = False
    transformer.persist_layer_norm = True
    transformer.bias_activation_fusion = True
    transformer.recompute_granularity = "full"
    transformer.recompute_method = "uniform"
    transformer.recompute_num_layers = 1
    cfg.mixed_precision = bf16_mixed()
    cfg.train.train_iters = 20
    cfg.train.global_batch_size = 56
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 10
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.optimizer.lr = 1e-6
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 2
    # Bridge fixes the decay horizon when it builds the recipe, so overriding train_iters keeps it.
    cfg.scheduler.lr_decay_iters = 20
    cfg.ddp.average_in_collective = False
    cfg.data.dataset = GPTSFTDatasetConfig(
        seq_length=131072,
        dataset_root="work/data/glm5-2/synthetic-long-sft-128k",
        preprocessing=ChatSFTPreprocessingConfig(),
        enable_offline_packing=True,
        # Context parallelism pads every conversation to a multiple of 2 x CP.
        offline_packing_specs=PackedSequenceSpecs(
            packed_sequence_size=131072, tokenizer_model_name="glm5", pad_seq_to_mult=64
        ),
        dataset_kwargs={"pad_to_max_length": True},
        seed=1234,
        do_validation=False,
        do_test=False,
    )
    cfg.data.dataloader.num_workers = 2
    cfg.tokenizer.tokenizer_model = "zai-org/GLM-5.2"
    cfg.checkpoint.save = None
    cfg.checkpoint.load = None
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def glm5_sft_192gpu_gb200_bf16_128k_config() -> PretrainConfigContainer:
    """Return the GLM-5 128K packed SFT recipe for 192 GB200 GPUs (TP1, PP6, CP32, EP32).

    Early, unoptimized recipe: it uses full activation recompute on every layer.

    It packs the conversations of work/data/glm5/synthetic-long-sft-128k offline into
    131,072-token rows.
    """
    # Optional dataset dependencies are needed only when building an SFT recipe.
    from megatron.bridge.data.builders.gpt_sft import GPTSFTDatasetConfig
    from megatron.bridge.data.packing.config import PackedSequenceSpecs
    from megatron.bridge.data.sft_processing import ChatSFTPreprocessingConfig

    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained(
        "zai-org/GLM-5", revision="4e6698ba8e85059d749020e3c4d2123719f23926"
    ).get_model_config()
    cfg.model.seq_length = 131072
    cfg.model.hybrid_layer_pattern = split_glm_pattern(
        cfg.model.hybrid_layer_pattern, [14, 16, 12, 12, 12, 12]
    )
    transformer = cfg.model.transformer
    transformer.pipeline_model_parallel_size = 6
    transformer.context_parallel_size = 32
    transformer.expert_model_parallel_size = 32
    transformer.expert_tensor_parallel_size = 1
    transformer.dsa_kernel_backend = "cudnn"
    transformer.mtp_num_layers = 1
    transformer.calculate_per_token_loss = True
    transformer.cross_entropy_loss_fusion = False
    transformer.moe_flex_dispatcher_backend = "ncclep"
    # Device-side expert token counts: the legacy grouped MLP syncs them to the host every
    # layer, which NCCL EP's faster dispatch exposes as a CPU stall.
    transformer.moe_use_grouped_tensor = True
    transformer.moe_shared_expert_overlap = False
    transformer.persist_layer_norm = True
    transformer.bias_activation_fusion = True
    transformer.recompute_granularity = "full"
    transformer.recompute_method = "uniform"
    transformer.recompute_num_layers = 1
    cfg.mixed_precision = bf16_mixed()
    cfg.train.train_iters = 20
    cfg.train.global_batch_size = 56
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 10
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.optimizer.lr = 1e-6
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 2
    # Bridge fixes the decay horizon when it builds the recipe, so overriding train_iters keeps it.
    cfg.scheduler.lr_decay_iters = 20
    cfg.ddp.average_in_collective = False
    cfg.data.dataset = GPTSFTDatasetConfig(
        seq_length=131072,
        dataset_root="work/data/glm5/synthetic-long-sft-128k",
        preprocessing=ChatSFTPreprocessingConfig(),
        enable_offline_packing=True,
        # Context parallelism pads every conversation to a multiple of 2 x CP.
        offline_packing_specs=PackedSequenceSpecs(
            packed_sequence_size=131072, tokenizer_model_name="glm5", pad_seq_to_mult=64
        ),
        dataset_kwargs={"pad_to_max_length": True},
        seed=1234,
        do_validation=False,
        do_test=False,
    )
    cfg.data.dataloader.num_workers = 2
    cfg.tokenizer.tokenizer_model = "zai-org/GLM-5"
    cfg.checkpoint.save = None
    cfg.checkpoint.load = None
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def glm52_peft_192gpu_gb200_bf16_config() -> PretrainConfigContainer:
    """Return the GLM-5.2 bounded LoRA recipe for 192 GB200 GPUs (TP1, PP6, EP32).

    Early, unoptimized recipe: it uses full activation recompute on every layer.

    It trains rank-8 attention adapters on the first 10,000 Tulu 3 conversations, packed offline
    into 2,048-token rows. Native SFT batches are always padded to the full row; Bridge pads this
    recipe's rows only to the length of their pack.
    """
    # Optional dataset dependencies are needed only when building an SFT recipe.
    from megatron.bridge.data.builders.gpt_sft import GPTSFTDatasetConfig
    from megatron.bridge.data.packing.config import PackedSequenceSpecs
    from megatron.bridge.data.sft_processing import ChatSFTPreprocessingConfig
    from megatron.bridge.data.sources.hf import HFDatasetSourceConfig

    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained(
        "zai-org/GLM-5.2", revision="4d67f66cc64d3219133b767c253b2ad1425c6c88"
    ).get_model_config()
    cfg.model.seq_length = 2048
    cfg.model.hybrid_layer_pattern = split_glm_pattern(
        cfg.model.hybrid_layer_pattern, [14, 12, 12, 12, 12, 16]
    )
    transformer = cfg.model.transformer
    transformer.pipeline_model_parallel_size = 6
    transformer.expert_model_parallel_size = 32
    transformer.expert_tensor_parallel_size = 1
    transformer.dsa_kernel_backend = "cudnn"
    transformer.mtp_num_layers = 1
    transformer.calculate_per_token_loss = True
    transformer.cross_entropy_loss_fusion = False
    transformer.moe_token_dispatcher_type = "alltoall"
    transformer.moe_flex_dispatcher_backend = None
    transformer.moe_shared_expert_overlap = False
    transformer.persist_layer_norm = True
    transformer.bias_activation_fusion = True
    transformer.recompute_granularity = "full"
    transformer.recompute_method = "uniform"
    transformer.recompute_num_layers = 1
    cfg.mixed_precision = bf16_mixed()
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 32
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 10
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.optimizer.lr = 1e-4
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 10
    # Bridge fixes the decay horizon when it builds the recipe, so overriding train_iters keeps it.
    cfg.scheduler.lr_decay_iters = 100
    cfg.ddp.average_in_collective = False
    cfg.data.dataset = GPTSFTDatasetConfig(
        seq_length=2048,
        hf_dataset=HFDatasetSourceConfig(
            dataset_name="tulu3",
            split="train[:10000]",
            load_kwargs={"revision": "b14afda60f1bbebe55d5d2fa1e4df5042f97f8be"},
        ),
        hf_output_root="work/data/glm5-2/tulu3-peft-gb200",
        preprocessing=ChatSFTPreprocessingConfig(),
        enable_offline_packing=True,
        offline_packing_specs=PackedSequenceSpecs(packed_sequence_size=2048, pad_seq_to_mult=4),
        seed=1234,
        do_validation=False,
        do_test=False,
    )
    cfg.data.dataloader.num_workers = 2
    cfg.tokenizer.tokenizer_model = "zai-org/GLM-5.2"
    cfg.checkpoint.load = None
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    # GLM's absorbed MLA reads linear_kv_up_proj.weight instead of calling the layer, and native
    # LoRA's wrapper returns the base weight there, so that adapter gets no gradient. Bridge's
    # returns the base plus the LoRA update and trains it; the target is kept as Bridge has it.
    cfg.model.peft = LoRAConfig(
        target_modules=[
            "linear_q_down_proj",
            "linear_q_up_proj",
            "linear_kv_down_proj",
            "linear_kv_up_proj",
            "linear_proj",
        ],
        dim=8,
        alpha=16,
    )
    return cfg


def glm5_peft_192gpu_gb200_bf16_config() -> PretrainConfigContainer:
    """Return the GLM-5 bounded LoRA recipe for 192 GB200 GPUs (TP1, PP6, EP32).

    Early, unoptimized recipe: it uses full activation recompute on every layer.

    It trains rank-8 attention adapters on the first 10,000 Tulu 3 conversations, packed offline
    into 2,048-token rows.
    """
    # Optional dataset dependencies are needed only when building an SFT recipe.
    from megatron.bridge.data.builders.gpt_sft import GPTSFTDatasetConfig
    from megatron.bridge.data.packing.config import PackedSequenceSpecs
    from megatron.bridge.data.sft_processing import ChatSFTPreprocessingConfig
    from megatron.bridge.data.sources.hf import HFDatasetSourceConfig

    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained(
        "zai-org/GLM-5", revision="4e6698ba8e85059d749020e3c4d2123719f23926"
    ).get_model_config()
    cfg.model.seq_length = 2048
    cfg.model.hybrid_layer_pattern = split_glm_pattern(
        cfg.model.hybrid_layer_pattern, [14, 12, 12, 12, 12, 16]
    )
    transformer = cfg.model.transformer
    transformer.pipeline_model_parallel_size = 6
    transformer.expert_model_parallel_size = 32
    transformer.expert_tensor_parallel_size = 1
    transformer.dsa_kernel_backend = "cudnn"
    transformer.mtp_num_layers = 1
    transformer.calculate_per_token_loss = True
    transformer.cross_entropy_loss_fusion = False
    transformer.moe_token_dispatcher_type = "alltoall"
    transformer.moe_flex_dispatcher_backend = None
    transformer.moe_shared_expert_overlap = False
    transformer.persist_layer_norm = True
    transformer.bias_activation_fusion = True
    transformer.recompute_granularity = "full"
    transformer.recompute_method = "uniform"
    transformer.recompute_num_layers = 1
    cfg.mixed_precision = bf16_mixed()
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 32
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 10
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.optimizer.lr = 1e-4
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 10
    # Bridge fixes the decay horizon when it builds the recipe, so overriding train_iters keeps it.
    cfg.scheduler.lr_decay_iters = 100
    cfg.ddp.average_in_collective = False
    cfg.data.dataset = GPTSFTDatasetConfig(
        seq_length=2048,
        hf_dataset=HFDatasetSourceConfig(
            dataset_name="tulu3",
            split="train[:10000]",
            load_kwargs={"revision": "b14afda60f1bbebe55d5d2fa1e4df5042f97f8be"},
        ),
        hf_output_root="work/data/glm5/tulu3-peft-gb200",
        preprocessing=ChatSFTPreprocessingConfig(),
        enable_offline_packing=True,
        offline_packing_specs=PackedSequenceSpecs(packed_sequence_size=2048, pad_seq_to_mult=4),
        # GLM-5's fully fused cuDNN indexer needs a 64-aligned top-k width: keep K at 2,048 even
        # for packs shorter than the row.
        dataset_kwargs={"pad_to_max_length": True},
        seed=1234,
        do_validation=False,
        do_test=False,
    )
    cfg.data.dataloader.num_workers = 2
    cfg.tokenizer.tokenizer_model = "zai-org/GLM-5"
    cfg.checkpoint.load = None
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    # GLM's absorbed MLA reads linear_kv_up_proj.weight instead of calling the layer, and native
    # LoRA's wrapper returns the base weight there, so that adapter gets no gradient. Bridge's
    # returns the base plus the LoRA update and trains it; the target is kept as Bridge has it.
    cfg.model.peft = LoRAConfig(
        target_modules=[
            "linear_q_down_proj",
            "linear_q_up_proj",
            "linear_kv_down_proj",
            "linear_kv_up_proj",
            "linear_proj",
        ],
        dim=8,
        alpha=16,
    )
    return cfg


__all__ = [
    "glm5_peft_192gpu_gb200_bf16_config",
    "glm5_pretrain_192gpu_gb200_bf16_config",
    "glm5_sft_192gpu_gb200_bf16_128k_config",
    "glm5_sft_192gpu_gb200_bf16_config",
    "glm52_peft_192gpu_gb200_bf16_config",
    "glm52_pretrain_192gpu_gb200_bf16_config",
    "glm52_proxy_pretrain_16gpu_gb200_bf16_config",
    "glm52_sft_192gpu_gb200_bf16_128k_config",
    "glm52_sft_192gpu_gb200_bf16_config",
]
