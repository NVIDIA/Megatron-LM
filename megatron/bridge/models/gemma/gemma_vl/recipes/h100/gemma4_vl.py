# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Gemma 4 VL full SFT using MLM config types and MLM's training loop.

The settings follow Megatron Bridge's H100 Gemma 4 VL recipe of the same name at
c935cf1354b6b5e953b5fddc2d031e6237374be6, adapted to native MLM config ownership. The recipe
fine-tunes gemma-4-26B-A4B-it, a mixture-of-experts vision-language model, on CORD-v2 receipts
from the Hugging Face Hub (``naver-clova-ix/cord-v2``), processed into chat turns. Load the
base checkpoint with ``checkpoint.pretrained_checkpoint=<path>``.

Constructing the recipe reads the checkpoint's config from the Hugging Face Hub; no weights are
downloaded. Training startup loads the processor and downloads CORD-v2. The recipe trains with
the VLM forward step, which reads its own batch on every rank.

Launch it from the repository root with MLM's recipe runner:

    RECIPE_MODULE=megatron.bridge.models.gemma.gemma_vl.recipes.h100.gemma4_vl
    python -m torch.distributed.run --nproc-per-node=8 examples/bridge/recipes/run_recipe.py \\
        --recipe $RECIPE_MODULE:gemma4_vl_26b_sft_8gpu_h100_bf16_config \\
        checkpoint.pretrained_checkpoint=<Megatron checkpoint of google/gemma-4-26B-A4B-it>

Bridge launches the recipe with NCCL_GRAPH_REGISTER=0, NCCL_NVLS_ENABLE=0,
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True, TORCH_NCCL_AVOID_RECORD_STREAMS=1 and
TORCH_NCCL_HIGH_PRIORITY=1; export them before launching.

MLM's direct Hugging Face dataset reads the complete training split each epoch. Bridge's repeats
rows to fill the schedule's samples, so the two frameworks see the samples in different orders.
Both pad every batch to the full sequence length.
"""

from megatron.bridge import AutoBridge
from megatron.bridge.data.builders.direct_hf_sft import DirectHFSFTDatasetConfig
from megatron.bridge.data.sources.hf import HFDatasetSourceConfig
from megatron.bridge.models.common.recipes.common import _sft_common
from megatron.training.config import PretrainConfigContainer


def gemma4_vl_26b_sft_8gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return full SFT of Gemma 4 VL 26B-A4B on CORD-v2 for eight H100 GPUs.

    Early, unoptimized recipe: it uses full activation recompute on every layer.

    TP4 with sequence parallelism and EP8 (dense DP 2, expert DP 1), full recompute of every
    layer, MBS 1, GBS 32, sequence length 4096. The LR warms up to 5e-5 over 10 iterations and
    follows a cosine to 5e-6 over 50; the recipe trains 40 iterations and validates every 10.
    The vision tower is frozen; the vision projection and the language model train.
    """
    cfg = _sft_common()
    hf_path = "google/gemma-4-26B-A4B-it"
    cfg.model = AutoBridge.from_hf_pretrained(hf_path).get_model_config()
    cfg.model.seq_length = 4096
    cfg.model.freeze_vision_model = True
    transformer = cfg.model.transformer
    # The dense TP and expert EP meshes overlap: dense DP = 8 / TP = 2, expert DP = 8 / EP = 1.
    transformer.tensor_model_parallel_size = 4
    transformer.expert_model_parallel_size = 8
    transformer.sequence_parallel = True
    transformer.cp_comm_type = "a2a"
    # Real-data activations and the cross-entropy workspace vary by batch; checkpoint every layer.
    transformer.recompute_granularity = "full"
    transformer.recompute_method = "uniform"
    transformer.recompute_num_layers = 1
    transformer.offload_modules = None
    cfg.train.train_iters = 40
    cfg.train.global_batch_size = 32
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 10
    cfg.validation.eval_iters = 5
    cfg.optimizer.lr = 5e-5
    cfg.optimizer.min_lr = 5e-6
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 10
    cfg.scheduler.lr_decay_iters = 50
    cfg.scheduler.lr_wsd_decay_iters = 50
    cfg.ddp.average_in_collective = True
    cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"
    cfg.data.dataset = DirectHFSFTDatasetConfig(
        seq_length=4096,
        source=HFDatasetSourceConfig(dataset_name="cord_v2"),
        hf_processor_path=hf_path,
    )
    cfg.data.dataloader.num_workers = 2
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.logger.log_interval = 10
    cfg.checkpoint.save_interval = 500
    cfg.rng.seed = 1234
    # Saving a full checkpoint can outlast the default 10-minute process-group timeout.
    cfg.dist.distributed_timeout_minutes = 90
    cfg.mixed_precision = "bf16_mixed"
    cfg.forward_step = "megatron.training.forward_steps.vlm_step:forward_step"
    return cfg


__all__ = ["gemma4_vl_26b_sft_8gpu_h100_bf16_config"]
