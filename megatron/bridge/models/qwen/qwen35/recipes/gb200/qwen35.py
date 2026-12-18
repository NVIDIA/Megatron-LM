# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Qwen3.5 text pretraining and SFT using MLM config types and MLM's training loop.

The settings follow Bridge's Qwen3.5 GB200 text pretraining recipes of the same
names at 7ba8133b3ea091f6a528d9b5c5d84b7315a7fa9d, adapted to native MLM config
ownership. No separate Bridge package is required. These are from-scratch mock
training presets with the base checkpoint's tokenizer. Model weights are not
downloaded: constructing a recipe reads the text model config of
Qwen/Qwen3.5-9B-Base or Qwen/Qwen3.5-35B-A3B-Base at a pinned revision, and
training startup loads the same repository's tokenizer. Replace cfg.data and
cfg.tokenizer together to train them on tokenized real data.

The ``*_sft_*`` recipes follow Bridge's Qwen3.5-35B-A3B GB200 text SFT recipes of the
same names at c935cf1354b6b5e953b5fddc2d031e6237374be6: full fine-tuning on the
CoderForge Preview SWE-Rebench agent trajectories, with the checkpoint's own tokenizer
and vocabulary. Training reads that tokenizer and the dataset from the Hugging Face Hub
(or their caches). Set cfg.checkpoint.pretrained_checkpoint to a Megatron checkpoint of
the same model to fine-tune it; without one, training starts from random weights.

Launch a recipe from the repository root with MLM's recipe runner:

    RECIPE_MODULE=megatron.bridge.models.qwen.qwen35.recipes.gb200.qwen35
    python -m torch.distributed.run --nproc-per-node=8 examples/bridge/recipes/run_recipe.py \\
        --recipe $RECIPE_MODULE:qwen35_text_9b_pretrain_8gpu_gb200_bf16_config
"""

from copy import deepcopy

import torch
from transformers import AutoConfig

from megatron.bridge import AutoBridge
from megatron.bridge.models.common.recipes.common import _pretrain_common, _sft_common
from megatron.bridge.models.common.recipes.optimizer_utils import (
    distributed_fused_adam_with_cosine_annealing,
)
from megatron.training.config import PretrainConfigContainer
from megatron.training.config.mixed_precision import bf16_mixed, bf16_with_mxfp8_mixed

_QWEN35_9B_BASE = "Qwen/Qwen3.5-9B-Base"
_QWEN35_9B_BASE_REVISION = "68c46c4b3498877f3ef123c856ecfde50c39f404"
_QWEN35_35B_A3B_BASE = "Qwen/Qwen3.5-35B-A3B-Base"
_QWEN35_35B_A3B_BASE_REVISION = "0f0813072d2358973511097385626f21fcb6d422"
_QWEN35_35B_A3B_INSTRUCT_REVISION = "59d61f3ce65a6d9863b86d2e96597125219dc754"
_CODERFORGE_REVISION = "060fca96cf723b2ebab3181e9e59fafd273df3cb"


def qwen35_text_9b_pretrain_8gpu_gb200_bf16_config() -> PretrainConfigContainer:
    """Return the Qwen3.5-9B text pretraining recipe for eight GB200 GPUs."""
    cfg = _pretrain_common()
    text_config = AutoConfig.from_pretrained(
        _QWEN35_9B_BASE, revision=_QWEN35_9B_BASE_REVISION
    ).text_config
    # The nested text config omits architectures; AutoBridge needs it to pick the causal-LM bridge.
    text_config.architectures = ["Qwen3_5ForCausalLM"]
    cfg.model = AutoBridge.from_hf_config(text_config).get_model_config()
    # Match Bridge's tokenizer-owned vocabulary; MLM binds the padded tokenizer size at startup.
    cfg.model.vocab_size = None
    cfg.model.seq_length = 4096
    transformer = cfg.model.transformer
    transformer.pipeline_dtype = torch.bfloat16
    transformer.bias_activation_fusion = True
    transformer.apply_rope_fusion = True
    transformer.offload_modules = None
    transformer.cuda_graph_impl = "transformer_engine"
    transformer.cuda_graph_modules = ["attn", "mlp"]
    cfg.train.global_batch_size = 128
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.ddp.grad_reduce_in_fp32 = False
    cfg.ddp.check_for_nan_in_grad = False
    # Bridge's communication-overlap setup uses 128M-element gradient buckets when DP > 1.
    cfg.ddp.bucket_size = 128 * 1024 * 1024
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_model = _QWEN35_9B_BASE
    cfg.rerun_state_machine.check_for_nan_in_loss = False
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def qwen35_text_9b_pretrain_8gpu_gb200_bf16_deterministic_config() -> PretrainConfigContainer:
    """Return the deterministic Qwen3.5-9B text pretraining recipe for eight GB200 GPUs.

    With deterministic_mode set, MLM exports the deterministic NCCL, cuBLAS and
    Transformer Engine defaults itself (megatron.training.determinism).
    """
    cfg = qwen35_text_9b_pretrain_8gpu_gb200_bf16_config()
    transformer = cfg.model.transformer
    transformer.deterministic_mode = True
    transformer.cross_entropy_loss_fusion = False
    transformer.moe_router_aux_loss_fusion = False
    # Use the torch Gated DeltaNet backend, as Bridge's deterministic recipe does. Megatron Core
    # also accepts transformer_engine here, with nvidia-cudnn-frontend 1.33.0 or later.
    transformer.gdn_kernel_backend = "torch"
    # MBS 2 runs out of memory with the torch Gated DeltaNet backend.
    cfg.train.micro_batch_size = 1
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def qwen35_text_35b_a3b_pretrain_8gpu_gb200_bf16_config() -> PretrainConfigContainer:
    """Return the Qwen3.5-35B-A3B text pretraining recipe for eight GB200 GPUs.

    Bridge launches this recipe with NCCL_EP_HT_EM_PULL_PUSH=1 (NCCL EP's
    high-throughput expert-major mode); export it before launching. NCCL EP also
    maps its buffers into every GPU a rank can see, which adds per-step overhead on
    Grace Blackwell nodes, so Bridge makes only each rank's own GPU visible. To do
    the same, launch each rank with one visible GPU and set
    dist.external_gpu_device_mapping=true.
    """
    cfg = _pretrain_common()
    text_config = AutoConfig.from_pretrained(
        _QWEN35_35B_A3B_BASE, revision=_QWEN35_35B_A3B_BASE_REVISION
    ).text_config
    # The nested text config omits architectures; AutoBridge needs it to pick the causal-LM bridge.
    text_config.architectures = ["Qwen3_5MoeForCausalLM"]
    cfg.model = AutoBridge.from_hf_config(text_config).get_model_config()
    # Match Bridge's tokenizer-owned vocabulary; MLM binds the padded tokenizer size at startup.
    cfg.model.vocab_size = None
    cfg.model.seq_length = 4096
    transformer = cfg.model.transformer
    transformer.pipeline_dtype = torch.bfloat16
    transformer.expert_model_parallel_size = 8
    transformer.bias_activation_fusion = True
    transformer.moe_router_fusion = True
    transformer.apply_rope_fusion = True
    transformer.offload_modules = None
    transformer.cuda_graph_impl = "transformer_engine"
    transformer.cuda_graph_modules = ["attn", "moe_router", "moe_preprocess"]
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "ncclep"
    # Device-side expert token counts: the legacy grouped MLP syncs them to the host every layer,
    # which NCCL EP's faster dispatch exposes as a CPU stall.
    transformer.moe_use_grouped_tensor = True
    transformer.moe_flex_dispatcher_num_sms = 32
    cfg.train.global_batch_size = 512
    # MBS 4 suits force-balanced throughput benchmarks but runs out of memory with learned routing.
    cfg.train.micro_batch_size = 1
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.overlap_param_gather = False
    cfg.ddp.overlap_grad_reduce = False
    # Bridge's communication-overlap setup uses 128M-element gradient buckets when DP > 1.
    cfg.ddp.bucket_size = 128 * 1024 * 1024
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_model = _QWEN35_35B_A3B_BASE
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def qwen35_text_35b_a3b_sft_long_context_16gpu_gb200_bf16_config(
    seq_length: int = 131072,
    *,
    hf_path: str = "Qwen/Qwen3.5-35B-A3B",
    hf_revision: str | None = _QWEN35_35B_A3B_INSTRUCT_REVISION,
) -> PretrainConfigContainer:
    """BF16 text SFT with packed chat data, TP1/CP8/EP16 and one MTP layer.

    Set a pretrained text checkpoint before training. The default CoderForge
    source is normalized and packed by the dataset builder. The model config is
    read at hf_revision; MLM's tokenizer config has no revision field, so
    training loads the tokenizer from hf_path's default branch. Use
    ``hf_revision=None`` for an extracted local causal-LM checkpoint, which pins
    both. No vision model is constructed.

    Bridge launches this recipe with PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,
    CUDA_DEVICE_MAX_CONNECTIONS=1, NCCL_GRAPH_REGISTER=0, NCCL_NVLS_ENABLE=0,
    TORCH_NCCL_AVOID_RECORD_STREAMS=1, TORCH_NCCL_HIGH_PRIORITY=1,
    NVTE_FWD_LAYERNORM_SM_MARGIN=20, NVTE_BWD_LAYERNORM_SM_MARGIN=20 and
    NCCL_EP_HT_EM_PULL_PUSH=1 (NCCL EP's high-throughput expert-major mode);
    export them before launching. As for
    :func:`qwen35_text_35b_a3b_pretrain_8gpu_gb200_bf16_config`, Bridge also
    gives each NCCL EP rank only its own GPU.

    Args:
        seq_length: Packed token budget, a positive multiple of 16 for CP8.
        hf_path: HF model ID or extracted local text checkpoint.
        hf_revision: Model config revision, or None for local inputs.

    Returns:
        Training configuration with BF16 compute and parameter communication.
    """
    # Optional dataset dependencies are needed only when building an SFT recipe.
    from megatron.bridge.data.builders.gpt_sft import GPTSFTDatasetConfig
    from megatron.bridge.data.packing.config import PackedSequenceSpecs
    from megatron.bridge.data.sft_processing import ChatSFTPreprocessingConfig
    from megatron.bridge.data.sources.hf import HFDatasetSourceConfig

    if seq_length <= 0 or seq_length % 16:
        raise ValueError("seq_length must be positive and divisible by 16 for CP8.")
    cfg = _sft_common()
    hf_config = AutoConfig.from_pretrained(hf_path, revision=hf_revision)
    text_config = deepcopy(getattr(hf_config, "text_config", hf_config))
    if text_config.model_type != "qwen3_5_moe_text":
        raise ValueError("Expected a Qwen3.5 MoE text configuration.")
    if seq_length > text_config.max_position_embeddings:
        raise ValueError("seq_length exceeds the text model's max_position_embeddings.")
    if hasattr(hf_config, "text_config"):
        text_config.tie_word_embeddings = hf_config.tie_word_embeddings
    text_config.architectures = ["Qwen3_5MoeForCausalLM"]
    cfg.model = AutoBridge.from_hf_config(text_config).get_model_config()
    cfg.model.seq_length = seq_length
    transformer = cfg.model.transformer
    transformer.gdn_kernel_backend = "transformer_engine"
    transformer.gdn_pre_gated_delta_rule_fusion = True
    transformer.pipeline_dtype = torch.bfloat16
    transformer.context_parallel_size = 8
    transformer.expert_model_parallel_size = 16
    transformer.expert_tensor_parallel_size = 1
    transformer.bias_activation_fusion = True
    transformer.cross_entropy_fusion_impl = "te"
    transformer.calculate_per_token_loss = True
    transformer.recompute_granularity = "selective"
    transformer.recompute_modules = ["gdn_norm_out", "moe"]
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "ncclep"
    # NCCL EP sizes its dispatch buffers once; packed (THD) batches take their per-rank bound
    # from the pack length.
    transformer.max_seq_length_per_sample = seq_length
    # Device-side expert token counts: the legacy grouped MLP syncs them to the host every layer,
    # which NCCL EP's faster dispatch exposes as a CPU stall.
    transformer.moe_use_grouped_tensor = True
    transformer.moe_flex_dispatcher_num_sms = 32
    transformer.moe_hybridep_pad_uneven_dispatch_inputs = True
    transformer.moe_router_fusion = True
    cfg.mixed_precision = bf16_mixed()
    cfg.train.train_iters = 500
    cfg.train.global_batch_size = 32
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 50
    cfg.validation.eval_iters = 8
    # Preserve the VL baseline's LR schedule rather than silently retuning SFT.
    cfg.optimizer, cfg.scheduler = distributed_fused_adam_with_cosine_annealing(
        lr_warmup_iters=200, lr_decay_iters=300000, max_lr=2e-5, min_lr=2e-6
    )
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.ddp.use_distributed_optimizer = True
    cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"
    cfg.data.dataset = GPTSFTDatasetConfig(
        seq_length=seq_length,
        hf_dataset=HFDatasetSourceConfig(
            dataset_name="coderforge", load_kwargs={"revision": _CODERFORGE_REVISION}
        ),
        hf_validation_proportion=0.05,
        preprocessing=ChatSFTPreprocessingConfig(),
        enable_offline_packing=True,
        # Pad each runtime segment to 2*CP, not each conversation to seq_length.
        # Physical and logical cu_seqlens remain distinct for attention and MTP.
        offline_packing_specs=PackedSequenceSpecs(
            packed_sequence_size=seq_length, pad_seq_to_mult=16
        ),
        dataset_kwargs={"pad_to_max_length": True},
        do_test=False,
    )
    cfg.data.dataloader.num_workers = 2
    cfg.data.dataloader.persistent_workers = True
    cfg.tokenizer.tokenizer_model = hf_path
    cfg.checkpoint.load = None
    cfg.checkpoint.load_optim = False
    cfg.checkpoint.load_rng = False
    cfg.rng.seed = 1234
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def qwen35_text_35b_a3b_sft_long_context_16gpu_gb200_fp8mx_config(
    seq_length: int = 131072,
    *,
    hf_path: str = "Qwen/Qwen3.5-35B-A3B",
    hf_revision: str | None = _QWEN35_35B_A3B_INSTRUCT_REVISION,
) -> PretrainConfigContainer:
    """MXFP8 text SFT with packed chat data, TP1/CP8/EP16 and one MTP layer.

    This is :func:`qwen35_text_35b_a3b_sft_long_context_16gpu_gb200_bf16_config` with
    MXFP8 compute and parameter gather and the CuTeDSL grouped MLP. Bridge launches it
    with that recipe's environment plus NVTE_CUTEDSL_FUSED_GROUPED_MLP=1,
    CUDNN_FE_GROUPED_GEMM_DYNAMIC_MNKL=1 and NVTE_GROUPED_LINEAR_SINGLE_PARAM=1.

    Args:
        seq_length: Packed token budget, a positive multiple of 16 for CP8.
        hf_path: HF model ID or extracted local text checkpoint.
        hf_revision: Model config revision, or None for local inputs.

    Returns:
        Training configuration with MXFP8 parameter gather and CuTeDSL grouped MLP.
    """
    cfg = qwen35_text_35b_a3b_sft_long_context_16gpu_gb200_bf16_config(
        seq_length, hf_path=hf_path, hf_revision=hf_revision
    )
    cfg.mixed_precision = bf16_with_mxfp8_mixed()
    cfg.checkpoint.load_main_params_from_ckpt = True
    transformer = cfg.model.transformer
    transformer.use_transformer_engine_op_fuser = True
    transformer.moe_mlp_glu_interleave_size = 32
    transformer.moe_single_grouped_weight = True
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def qwen35_text_35b_a3b_sft_long_context_16gpu_gb200_fp8mx_dynamic_cp_config(
    seq_length: int = 131072,
    *,
    hf_path: str = "Qwen/Qwen3.5-35B-A3B",
    hf_revision: str | None = _QWEN35_35B_A3B_INSTRUCT_REVISION,
) -> PretrainConfigContainer:
    """MXFP8 128K text SFT on CoderForge with dynamic context parallelism on 16 GPUs.

    This is :func:`qwen35_text_35b_a3b_sft_long_context_16gpu_gb200_fp8mx_config` (TP1, base
    CP8, EP16, one MTP layer, offline packed CoderForge rows, selective recompute, NCCL EP)
    with global-batch packing and dynamic context parallelism switched on: the same rows,
    global batch, optimizer and schedule. Evaluation is shorter (two global batches instead
    of eight), because global-batch packing does not cycle the validation rows, and the
    Gated DeltaNet layers run without the fused pre-delta-rule kernels, which cannot run a
    16-rank group. Each step, Megatron Core's sequence-packing scheduler unpacks the step's
    rows and runs every packed bin on a CP1, CP2, CP4 or CP8 group sized for its longest
    sequence (``default_dynamic_cp``); a sequence of at most ``seq_length // 8`` tokens runs
    on one GPU. Every bin is padded to its group's capacity, so each rank always runs
    ``seq_length // 8`` tokens.

    The 16 ranks form the dynamic-CP pool; Megatron Core splits Gated DeltaNet's 16 key
    heads across a bin's group, so the pool cannot grow beyond 16 ranks for this model.
    Bridge measured the recipe on GB300 GPUs, where device memory in use peaked at 153 GiB
    per GPU on CoderForge. It launches the recipe with the MXFP8 recipe's environment.

    Args:
        seq_length: Packed token budget, a positive multiple of 256, so that each rank's
            ``seq_length // 8`` tokens are a multiple of the 32 that MXFP8 pads to.
        hf_path: HF model ID or extracted local text checkpoint.
        hf_revision: Model config revision, or None for local inputs.

    Returns:
        Training configuration with global-batch packing over offline rows and dynamic
        context parallelism.
    """
    cfg = qwen35_text_35b_a3b_sft_long_context_16gpu_gb200_fp8mx_config(
        seq_length, hf_path=hf_path, hf_revision=hf_revision
    )
    # The scheduler re-bins the sequences of each step's offline rows across the DP x CP pool.
    cfg.data.dataset.enable_global_batch_packing = True
    # 256-wide attention heads run on FlashAttention, which needs bins without padding
    # between sequences.
    cfg.data.dataset.fold_alignment_padding = True
    cfg.data.dataloader.dataloader_type = "single"
    # Global-batch packing draws the rows of every evaluation of the run from the validation
    # split without cycling: 11 evaluations of 2 x 32 rows (704) fit the 5% split of the
    # CoderForge trajectories (about 1,650 rows), which 11 evaluations of 8 x 32 rows (2,816)
    # do not.
    cfg.validation.eval_iters = 2
    transformer = cfg.model.transformer
    # Each rank runs max_seqlen_per_dp_cp_rank tokens and MXFP8 pads them to a multiple of 32,
    # which a multiple of 16 for CP8 alone does not guarantee (131104 // 8 = 16388).
    per_rank_multiple = 32 * transformer.context_parallel_size
    if seq_length % per_rank_multiple:
        raise ValueError(
            f"seq_length must be divisible by {per_rank_multiple} for MXFP8 with dynamic context "
            "parallelism, so that each rank's share is a multiple of 32 tokens."
        )
    transformer.dynamic_context_parallel = True
    transformer.max_seqlen_per_dp_cp_rank = seq_length // transformer.context_parallel_size
    # Pad every packed bin to its group's full capacity with a masked dummy sequence, so a rank
    # always runs max_seqlen_per_dp_cp_rank tokens, as it does on the static recipe's fixed-width
    # rows. Triton and CuTe DSL kernels on this path are autotuned or compiled per sequence
    # length: with the bins' own lengths, nearly every microbatch pays that again while the
    # other ranks wait.
    transformer.pad_packed_seq_alignment = "max"
    # A bin can run on the whole 16-rank pool, where each rank holds one Gated DeltaNet key head
    # and two value heads. Megatron Core's fused pre-delta-rule kernels need the channels a rank
    # holds to be a multiple of 8 and fail there (772 channels); the unfused path runs every
    # group size and is a few percent slower.
    transformer.gdn_pre_gated_delta_rule_fusion = False
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def qwen35_text_35b_a3b_sft_8gpu_gb200_bf16_dynamic_cp_config() -> PretrainConfigContainer:
    """Return a Qwen3.5-35B-A3B long-context SFT config with global-batch packing and dynamic CP.

    Early, unoptimized recipe: it uses full activation recompute on every layer.

    Fine-tunes on the CoderForge Preview SWE-Rebench trajectories (long, heavy-tailed chat
    samples) with Megatron Core's online sequence-packing scheduler: unpacked samples are
    packed into THD bins once per step across the DP x CP pool, and every bin runs on a
    context-parallel group sized for its longest sequence (``default_dynamic_cp``) instead
    of the static CP4 a 32k cap forces on every sample.

    Topology: TP1 PP1 CP4 EP8 on eight GB200 GPUs. A sample of at most
    ``max_seqlen_per_dp_cp_rank`` tokens runs on one GPU, up to twice that on CP2, and so on
    up to the full pool. Set ``checkpoint.pretrained_checkpoint`` to a converted Megatron
    checkpoint before training.

    Qwen3.5 attention uses 256-wide heads, which Transformer Engine only trains with
    FlashAttention; until Megatron Core derives ``pad_between_seqs`` from the actual
    ``cu_seqlens`` (https://github.com/NVIDIA/Megatron-LM/pull/7417), FlashAttention also
    needs bins without padding between sequences, which ``fold_alignment_padding`` provides.
    """
    # Optional dataset dependencies are needed only when building an SFT recipe.
    from megatron.bridge.data.builders.gpt_sft import GPTSFTDatasetConfig
    from megatron.bridge.data.sft_processing import ChatSFTPreprocessingConfig
    from megatron.bridge.data.sources.hf import HFDatasetSourceConfig

    cfg = _sft_common()
    text_config = AutoConfig.from_pretrained(_QWEN35_35B_A3B_BASE).text_config
    # The nested text config omits architectures; AutoBridge needs it to pick the causal-LM bridge.
    text_config.architectures = ["Qwen3_5MoeForCausalLM"]
    cfg.model = AutoBridge.from_hf_config(text_config).get_model_config()
    seq_length = 32768
    cfg.model.seq_length = seq_length
    transformer = cfg.model.transformer
    transformer.pipeline_dtype = torch.bfloat16
    transformer.context_parallel_size = 4
    transformer.expert_model_parallel_size = 8
    transformer.expert_tensor_parallel_size = 1
    # Dynamic CP over the DP x CP pool.
    transformer.dynamic_context_parallel = True
    transformer.max_seqlen_per_dp_cp_rank = seq_length // transformer.context_parallel_size
    transformer.calculate_per_token_loss = True
    # Full recompute keeps the peak near 110 GB per GPU. Selective recompute of moe_act and
    # layernorm runs faster but reserves over 170 GB, leaving no room for the communicators
    # dynamic CP creates as new group sizes appear (NCCL then fails with out of memory).
    # Optimizer moments stay in bf16.
    transformer.recompute_granularity = "full"
    transformer.recompute_method = "uniform"
    transformer.recompute_num_layers = 1
    cfg.mixed_precision = "bf16_mixed"
    cfg.train.global_batch_size = 64
    cfg.validation.eval_iters = 0
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.exp_avg_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_sq_dtype = torch.bfloat16
    cfg.ddp.use_distributed_optimizer = True
    cfg.data.dataset = GPTSFTDatasetConfig(
        seq_length=seq_length,
        hf_dataset=HFDatasetSourceConfig(dataset_name="coderforge"),
        seed=5678,
        preprocessing=ChatSFTPreprocessingConfig(),
        enable_global_batch_packing=True,
        # 256-wide heads: report the CP alignment padding as part of each sequence
        # (loss-masked) so the packed bins carry no padding between sequences.
        fold_alignment_padding=True,
        do_validation=False,
        do_test=False,
    )
    cfg.data.dataloader.dataloader_type = "single"
    # CoderForge trajectories are long chat transcripts that GPT-SFT tokenizes lazily (seconds
    # per sample), and the scheduler pulls a whole step's samples at once; two workers leave
    # the GPUs idle.
    cfg.data.dataloader.num_workers = 16
    cfg.tokenizer.tokenizer_model = _QWEN35_35B_A3B_BASE
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


__all__ = [
    "qwen35_text_9b_pretrain_8gpu_gb200_bf16_config",
    "qwen35_text_9b_pretrain_8gpu_gb200_bf16_deterministic_config",
    "qwen35_text_35b_a3b_pretrain_8gpu_gb200_bf16_config",
    "qwen35_text_35b_a3b_sft_long_context_16gpu_gb200_bf16_config",
    "qwen35_text_35b_a3b_sft_long_context_16gpu_gb200_fp8mx_config",
    "qwen35_text_35b_a3b_sft_long_context_16gpu_gb200_fp8mx_dynamic_cp_config",
    "qwen35_text_35b_a3b_sft_8gpu_gb200_bf16_dynamic_cp_config",
]
