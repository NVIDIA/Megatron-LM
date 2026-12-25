# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""GLM-5 and GLM-5.2 LoRA on 192 GB200 GPUs with MLM's training loop.

The recipes follow Megatron Bridge's recipes of the same name at
c935cf1354b6b5e953b5fddc2d031e6237374be6 (recipes/glm/gb200/glm5.py). Each reads the
Hugging Face config of zai-org/GLM-5 or zai-org/GLM-5.2 at the revision Bridge pins
and loads the tokenizer from the repository's main branch at startup.

The recipes use the all-to-all dispatcher and train on the first 10,000 Tulu 3
conversations, packed offline into 2,048-token rows. They train rank-8 adapters (alpha 16) on
the MLA projections of every decoder and MTP layer; the base model stays frozen. Unlike Bridge,
native LoRA does not train the linear_kv_up_proj adapters yet (see the note in each recipe). Set
cfg.checkpoint.pretrained_checkpoint to a torch_dist Megatron checkpoint of the same model:
native LoRA loads the frozen base from it before attaching the adapters, and validation rejects
a LoRA recipe without one.

Launch examples/bridge/recipes/run_recipe.py with torch.distributed.run on 192 GPUs.
For GLM-5.2, set MODULE=megatron.bridge.models.glm.glm5.recipes.gb200.glm5 and pass

    --recipe $MODULE:glm52_peft_192gpu_gb200_bf16_config \\
        checkpoint.pretrained_checkpoint=<torch_dist checkpoint of GLM-5.2>

Native configs carry no process environment. Bridge launches every recipe here with the
variables below; export them before launching.

    NCCL_GRAPH_REGISTER=0 NCCL_NVLS_ENABLE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    TORCH_NCCL_AVOID_RECORD_STREAMS=1 TORCH_NCCL_HIGH_PRIORITY=1
"""

from megatron.bridge import AutoBridge
from megatron.bridge.models.common.recipes.common import _sft_common
from megatron.bridge.models.glm.glm5.glm5_config import split_glm_pattern
from megatron.training.config import PretrainConfigContainer
from megatron.training.config.mixed_precision import bf16_mixed
from megatron.training.peft import LoRAConfig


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


__all__ = ["glm52_peft_192gpu_gb200_bf16_config", "glm5_peft_192gpu_gb200_bf16_config"]
