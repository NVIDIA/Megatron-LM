# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import copy
import gc
import hashlib

# Keep this to make the env registered.
import itertools
import json
import logging
import math
import time
from collections import Counter, defaultdict
from collections.abc import Collection
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import (
    Any,
    AsyncIterator,
    Dict,
    Iterator,
    List,
    NamedTuple,
    Optional,
    Sequence,
    TypeAlias,
)

import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.nn

try:
    import transformer_engine_torch as tex

    HAVE_TEX = True
except ImportError:
    HAVE_TEX = False
import yaml
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter
from wandb import wandb_run

from megatron.core import mpu
from megatron.core.distributed import DistributedDataParallel
from megatron.core.full_cuda_graph import FullCudaGraphWrapper
from megatron.core.inference.contexts.dynamic_context import HAVE_TORCH_MEMORY_SAVER
from megatron.core.inference.inference_request import FinishedRequestRecord
from megatron.core.inference.unified_memory import (
    advise_managed_module_parameters_preferred_location,
    create_unified_mempool,
    prefetch_managed_module_parameters,
)
from megatron.core.inference.utils import (
    device_memory_summary,
    model_eos_token_ids,
    set_decode_expert_padding,
)
from megatron.core.models.common.embeddings.rotary_pos_embedding import RotaryEmbedding
from megatron.core.models.common.language_module.language_module import LanguageModule
from megatron.core.num_microbatches_calculator import reconfigure_num_microbatches_calculator
from megatron.core.optimizer import MegatronOptimizer
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.pipeline_parallel import get_forward_backward_func
from megatron.core.pipeline_parallel.utils import get_pp_last_rank, is_pp_last_stage
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.rerun_state_machine import RerunDataIterator
from megatron.core.resharding import prepare_swap_model_weights, swap_model_weights
from megatron.core.tokenizers import MegatronTokenizer
from megatron.core.tokenizers.text.libraries.huggingface_tokenizer import HuggingFaceTokenizer
from megatron.core.transformer.cuda_graphs import _CudagraphGlobalRecord
from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
    is_batch_invariant_mode_enabled,
)
from megatron.core.transformer.enums import CudaGraphModule
from megatron.core.transformer.utils import (
    set_model_config_attribute,
    toggle_cuda_graphs,
    transition_moe_cudagraphs,
)
from megatron.core.utils import (
    get_asyncio_loop,
    get_attr_wrapped_model,
    get_pg_rank,
    get_pg_size,
    log_single_rank,
    unwrap_model,
)
from megatron.rl.agent.api import (
    EvaluationRequest,
    EvaluationResponse,
    GroupedRolloutRequest,
    GroupedRollouts,
    RewardEvaluationResult,
    Rollout,
    RolloutGroup,
    TokenRollout,
)
from megatron.rl.agent.rollout_pipeline import RolloutPipeline
from megatron.rl.agent.weighted_multi_task import WeightedMultiTask
from megatron.rl.inference import ReturnsRaw, ReturnsTokens
from megatron.rl.inference.disagg import disagg_refit_pools
from megatron.rl.inference.megatron import MegatronLocal
from megatron.rl.logging import LOG_DIR as lang_rl_log_dir
from megatron.rl.logging import log as lang_rl_log
from megatron.rl.rollout_bank import (
    RolloutBank,
    load_finished_request_records,
    rebuild_turns,
    request_record_paths,
    resolve_bank_dir,
    unjoinable_reason,
)
from megatron.rl.rollout_granularity import ConsumptionGranularity, SubmissionGranularity
from megatron.rl.sequence_packing_utils import (
    compute_packed_inference_logprobs_stats,
    get_default_packed_seq_params,
    get_microbatch_dataloader,
    get_packing_actual_tokens,
    get_packing_avg_seq_length,
    get_packing_compute_tokens,
    get_packing_efficiency,
    get_sequence_packing_log_info,
    get_sequence_packing_tensorboard_metrics,
    load_packed_data_by_index,
    pack_all_trajectories,
    pack_inference_logprobs,
    update_microbatch_calculator,
)
from megatron.rl.server.inference.inference_interface_server import InferenceInterfaceServer
from megatron.rl.types import KNOWN_ROLLOUT_STATUSES
from megatron.training.global_vars import (
    get_args,
    get_run_config,
    get_tensorboard_writer,
    get_tokenizer,
    get_train_state,
    get_wandb_writer,
)
from megatron.training.utils import get_ltor_masks_and_position_ids, get_nvtx_range, print_rank_0

if HAVE_TORCH_MEMORY_SAVER:
    from torch_memory_saver import torch_memory_saver

logger = logging.getLogger(__name__)

# Global variable to store packing context for forward_step
_GLOBAL_PACKING_CONTEXT = None


# Track whether the inference model is currently paused (offloaded to CPU).
# Model starts on GPU after creation and is used immediately, so starts as False.
_INFERENCE_MODEL_IS_PAUSED = False


def inference_model_alloc_context():
    """Return the allocation context for a separate RL inference model."""
    rl_config = get_run_config().rl
    uvm_level = rl_config.rl_inference_model_unified_memory_level
    if rl_config.rl_offload_inference_model_weights and uvm_level == 0 and HAVE_TORCH_MEMORY_SAVER:
        return torch_memory_saver.region(tag="rl_inference_model", enable_cpu_backup=True)
    if uvm_level and uvm_level > 0:
        return torch.cuda.use_mem_pool(create_unified_mempool())
    return nullcontext()


def refit_inference_model(model, inference_model, args) -> int:
    """Copy training weights and return the number of destination pools."""

    rl_config = get_run_config().rl
    num_dst_pools, dst_pool_index = disagg_refit_pools(args.inference_shards, args.world_size)
    prepare_swap_model_weights(
        src_model=model,
        target_model=inference_model,
        num_dst_pools=num_dst_pools,
        dst_pool_index=dst_pool_index,
        execution_batch_bytes=rl_config.refit_execution_batch_bytes,
    )
    swap_model_weights(
        model,
        inference_model,
        rl_config.refit_method,
        num_dst_pools=num_dst_pools,
        dst_pool_index=dst_pool_index,
        execution_batch_bytes=rl_config.refit_execution_batch_bytes,
    )
    return num_dst_pools


def _torch_saver_swap_inference_model(*, to_cpu: bool) -> None:
    """Swap RL inference model weights between CPU and GPU using torch_memory_saver.

    Uses torch_memory_saver.pause()/resume() to transfer inference model weights
    that were allocated within a torch_memory_saver.region() context.

    Args:
        to_cpu: If True, move weights to CPU (pause). If False, restore weights to GPU (resume).
    """
    global _INFERENCE_MODEL_IS_PAUSED

    if not HAVE_TORCH_MEMORY_SAVER:
        raise RuntimeError(
            "torch_memory_saver is required for inference model offloading when not using UVM. "
            "Please install it: pip install torch_memory_saver "
            "(see https://github.com/fzyzcjy/torch_memory_saver)"
        )

    tag = "rl_inference_model"
    if to_cpu:
        if not _INFERENCE_MODEL_IS_PAUSED:
            print_rank_0(f"torch_memory_saver: pausing {tag}, before: {device_memory_summary()}")
            torch_memory_saver.pause(tag)
            _INFERENCE_MODEL_IS_PAUSED = True
            print_rank_0(f"torch_memory_saver: paused  {tag}, after:  {device_memory_summary()}")
    else:
        if _INFERENCE_MODEL_IS_PAUSED:
            torch.cuda.empty_cache()
            print_rank_0(f"torch_memory_saver: resuming {tag}, before: {device_memory_summary()}")
            torch_memory_saver.resume(tag)
            _INFERENCE_MODEL_IS_PAUSED = False
            print_rank_0(f"torch_memory_saver: resumed  {tag}, after:  {device_memory_summary()}")


def _maybe_prefetch_separate_inference_model_weights(model_core, *, to_cpu: bool) -> None:
    """Prefetch RL *separate inference model* weights to CPU/GPU.

    Supports two modes:
    1. UVM-based offloading (when --rl-inference-model-unified-memory-level=1)
    2. torch_memory_saver-based offloading (when offloading is enabled but UVM is not)

    Gated by the run config's RL section; this assumes the separate inference model was allocated
    with UVM or torch_memory_saver when enabled.
    """
    cfg = get_run_config()
    if not cfg.rl.rl_offload_inference_model_weights:
        return

    # Check for torch_memory_saver path (when offloading is enabled but UVM is not)
    if cfg.rl.rl_inference_model_unified_memory_level != 1:
        _torch_saver_swap_inference_model(to_cpu=to_cpu)
        return

    # UVM-based path (when UVM level is 1)
    device = -1 if to_cpu else int(torch.cuda.current_device())
    if not to_cpu:
        torch.cuda.empty_cache()
    # Note: include_buffers=False because buffers created with explicit device= in register_buffer()
    # are not allocated via the UVM mempool and will fail UVM operations. Only parameters are UVM-allocated.
    advise_managed_module_parameters_preferred_location(model_core, device=device, include_buffers=False)
    nbytes = prefetch_managed_module_parameters(model_core, device=device, include_buffers=False)
    # Ensure pages are resident before we enter CUDA-graph capture / inference, or before training continues.
    torch.cuda.synchronize()

    if to_cpu:
        print_rank_0(f"[Rank 0] offloaded {nbytes / 1024**2:.2f} MB of separate RL inference model weights to CPU (other ranks may vary)")
    else:
        print_rank_0(f"[Rank 0] prefetched {nbytes / 1024**2:.2f} MB of separate RL inference model weights to GPU (other ranks may vary)")


def verify_model_weights_swap(
    train_model: LanguageModule,
    inference_model: LanguageModule,
    padded_vocab_size: int = 128256,
    seq_len: int = 8,
    batch_size: int = 2,
    atol: float = 1e-4,
    rtol: float = 1e-4,
) -> None:
    """Verify that the inference model produces the same forward pass outputs
    as the training model after the weights have been swapped.

    This function should be called after swap_model_weights to ensure the weight
    transfer was successful. It runs a forward pass on both models and asserts
    the outputs match.  This is meant for debugging purposes only.

    Args:
        train_model: The training model (source of weights).
        inference_model: The inference model (target of weights).
        padded_vocab_size: Vocabulary size used to generate verification tokens.
        seq_len: Sequence length for test input.
        batch_size: Batch size for test input.
        atol: Absolute tolerance for comparing outputs.
        rtol: Relative tolerance for comparing outputs.

    Raises:
        AssertionError: If forward pass outputs do not match within tolerance.
    """
    args = get_args()

    # Unwrap models to get the core module
    train_lm = train_model[0] if isinstance(train_model, (list, tuple)) else train_model
    inf_lm = inference_model[0] if isinstance(inference_model, (list, tuple)) else inference_model

    train_core = unwrap_model(train_lm)
    inf_core = unwrap_model(inf_lm)

    actual_seq_len = min(seq_len, get_run_config().model.transformer.max_seq_length_per_sample)
    device = torch.device(f"cuda:{torch.cuda.current_device()}")

    # Generate deterministic test input - same across ALL ranks
    torch.manual_seed(1234)
    test_tokens = torch.randint(
        low=0, high=padded_vocab_size, size=(batch_size, actual_seq_len),
        device=device, dtype=torch.long
    )
    test_position_ids = (
        torch.arange(actual_seq_len, device=device, dtype=torch.long)
        .unsqueeze(0)
        .expand(batch_size, -1)
    )
    test_attention_mask = torch.ones(
        (batch_size, 1, actual_seq_len, actual_seq_len), device=device, dtype=torch.bool
    )

    # Save and restore training state
    train_was_training = train_core.training
    inf_was_training = inf_core.training

    train_core.eval()
    inf_core.eval()

    try:
        with torch.no_grad():
            train_output = train_lm(
                test_tokens, test_position_ids, test_attention_mask,
                runtime_gather_output=True
            )

            inf_output = inf_lm(
                test_tokens, test_position_ids, test_attention_mask,
                runtime_gather_output=True
            )

        # Only check on ranks that have output (last PP stage)
        if train_output is not None and inf_output is not None:
            assert train_output.shape == inf_output.shape, (
                f"Output shape mismatch: train={train_output.shape}, infer={inf_output.shape}"
            )

            max_diff = (train_output - inf_output).abs().max().item()
            assert torch.allclose(train_output, inf_output, atol=atol, rtol=rtol), (
                f"Forward pass outputs do not match: max_diff={max_diff:.6e}, atol={atol}, rtol={rtol}"
            )

    finally:
        # Restore training state
        if train_was_training:
            train_core.train()
        if inf_was_training:
            inf_core.train()


class EpochBoundary(NamedTuple):
    """RLE boundary: `epoch` applies from `start_token_index` until the next boundary."""

    start_token_index: int
    epoch: int


RolloutEpochBoundaries: TypeAlias = list[list[EpochBoundary]]
"""Per-turn lists of epoch boundaries over the turn's cumulative token sequence."""


class EpochSegment(NamedTuple):
    """A run of `token_count` consecutive tokens sharing one epoch."""

    epoch: int
    token_count: int


class AlignedEpochSegment(NamedTuple):
    """A run of `token_count` tokens whose policy and KV-cache epochs are both constant."""

    policy_epoch: int
    kv_cache_epoch: int
    token_count: int


RolloutEpochSegments: TypeAlias = list[EpochSegment]
"""One rollout's (epoch, token_count) segments, covering its trajectory in order."""

GroupedEpochSegments: TypeAlias = list[list[RolloutEpochSegments]]
"""Per-group, per-rollout epoch segments."""


@dataclass(slots=True)
class RolloutStats:
    rewards: list[list[float]] # inner list is for a group
    env_ids: list[str] # same length as len(rewards)
    turn_lens: list[list[int]] # tokens newly added by each turn, grouped.
    traj_lens: list[list[int]] # the final sequence is the full trajectory.
    num_turns: None | list[list[int]] # num_turns per traj
    advantages: None | list[list[float]]
    min_piold_to_inf_prob: None | float
    max_piold_to_inf_prob: None | float
    mean_piold_to_inf_prob: None | float
    min_inf_train_prob_abs_diff: None | float
    max_inf_train_prob_abs_diff: None | float
    mean_inf_train_prob_abs_diff: None | float
    min_inf_prob: None | float
    max_inf_prob: None | float
    mean_inf_prob: None | float
    policy_epoch_segments: GroupedEpochSegments
    kv_cache_epoch_segments: GroupedEpochSegments
    completed_epochs: list[list[int]]
    num_evictions: list[list[int]]
    rollout_statuses: list[list[str]]
    failure_reasons: list[list[str | None]]


# Runtime state container for RL-specific data that shouldn't be checkpointed
class RLRuntimeState:
    """Container for runtime state that is not checkpointed, tracking state between rollout collections"""

    def __init__(self):
        self.packing_context = None
        self.last_collection_iteration = 0
        # Rank 0's finished-request records awaiting the rollout they belong to.
        self.request_ledger = {}
        self.consumed_train_bins = 0
        # Durable rollout-bank state (rank 0 only). Recovered groups live on the
        # rollout agent, which treats them as per-environment producers.
        self.rollout_bank = None
        self.bank_restored = False
        # Derived throughput metrics (set by log_rl_throughput_metrics, read by RLProfiler).
        # Per-GPU variants are available via methods that divide by world_size.
        self.world_size = None
        # batch_size * seq_length / time: nominal throughput based on batch configuration
        self.tokens_per_sec = None
        # Total tokens in packed bins across all DP ranks / time: what the GPU actually processes.
        self.compute_tokens_per_sec = None
        # Real non-padding tokens across all DP ranks / time: true useful throughput.
        self.actual_tokens_per_sec = None
        # Fraction of bin capacity filled with real tokens (actual / total capacity)
        self.packing_efficiency = None
        # Cumulative rollout collections that ran the inference context switch vs skipped it.
        self.inference_ran = 0
        self.inference_skipped = 0

    def reset_iteration_counters(self, iteration):
        """Reset per-iteration counters."""
        self.last_collection_iteration = iteration
        self.tokens_per_sec = None
        self.compute_tokens_per_sec = None
        self.actual_tokens_per_sec = None
        self.packing_efficiency = None


# Global runtime state instance
_rl_runtime_state = RLRuntimeState()


def get_rl_runtime_state():
    """Get the global RL runtime state."""
    return _rl_runtime_state


def log_rl_throughput_metrics(args, batch_size, elapsed_time_per_iteration, iteration, wandb_writer):
    """Compute, log, and store RL token throughput metrics.

    Returns a string fragment to append to the training log line.
    Also logs metrics to wandb and stores them on RLRuntimeState for
    downstream consumers (e.g. RLProfiler).
    """
    cfg = get_run_config()
    log_string = ''
    tokens_per_sec = None
    tokens_per_sec_per_gpu = None
    compute_tokens_per_sec = None
    compute_tokens_per_sec_per_gpu = None
    actual_tokens_per_sec = None
    actual_tokens_per_sec_per_gpu = None
    packing_efficiency = None

    if cfg.model.transformer.max_seq_length_per_sample > 0:
        tokens_per_iteration = batch_size * cfg.model.transformer.max_seq_length_per_sample
        tokens_per_sec = tokens_per_iteration / elapsed_time_per_iteration
        tokens_per_sec_per_gpu = tokens_per_sec / args.world_size

        # For sequence packing, break down into compute vs actual tokens
        if cfg.rl.rl_use_sequence_packing:
            runtime_state = get_rl_runtime_state()
            if runtime_state.packing_context is not None:
                dp_world_size = mpu.get_data_parallel_world_size()

                compute_tokens = get_packing_compute_tokens(runtime_state.packing_context)
                all_ranks_compute_tokens = compute_tokens * dp_world_size
                compute_tokens_per_sec = all_ranks_compute_tokens / elapsed_time_per_iteration
                compute_tokens_per_sec_per_gpu = compute_tokens_per_sec / args.world_size

                actual_tokens = get_packing_actual_tokens(runtime_state.packing_context)
                all_ranks_actual_tokens = actual_tokens * dp_world_size
                actual_tokens_per_sec = all_ranks_actual_tokens / elapsed_time_per_iteration
                actual_tokens_per_sec_per_gpu = actual_tokens_per_sec / args.world_size

                packing_efficiency = get_packing_efficiency(runtime_state.packing_context)

        # Add tokens/sec to log string
        log_string += f' toks/s: {tokens_per_sec:.0f} |'
        log_string += f' toks/s/gpu: {tokens_per_sec_per_gpu:.0f} |'
        if compute_tokens_per_sec is not None:
            log_string += f' compute_toks/s: {compute_tokens_per_sec:.0f} |'
            log_string += f' compute_toks/s/gpu: {compute_tokens_per_sec_per_gpu:.0f} |'
        if actual_tokens_per_sec is not None:
            log_string += f' actual_toks/s: {actual_tokens_per_sec:.0f} |'
            log_string += f' actual_toks/s/gpu: {actual_tokens_per_sec_per_gpu:.0f} |'
            log_string += f' packing_eff: {packing_efficiency:.1%} |'

    # Log throughput metrics to wandb
    if wandb_writer is not None:
        if tokens_per_sec is not None:
            wandb_writer.log({
                'throughput/tokens_per_sec': tokens_per_sec,
                'throughput/tokens_per_sec_per_gpu': tokens_per_sec_per_gpu,
            }, iteration)
        if compute_tokens_per_sec is not None:
            wandb_writer.log({
                'throughput/compute_tokens_per_sec': compute_tokens_per_sec,
                'throughput/compute_tokens_per_sec_per_gpu': compute_tokens_per_sec_per_gpu,
            }, iteration)
        if actual_tokens_per_sec is not None:
            wandb_writer.log({
                'throughput/actual_tokens_per_sec': actual_tokens_per_sec,
                'throughput/actual_tokens_per_sec_per_gpu': actual_tokens_per_sec_per_gpu,
                'throughput/packing_efficiency': packing_efficiency,
            }, iteration)

    # Store derived throughput metrics on RLRuntimeState so that
    # downstream consumers (e.g. RLProfiler) can read them.
    # Per-GPU values are derived via methods on RLRuntimeState.
    runtime_state = get_rl_runtime_state()
    runtime_state.world_size = args.world_size
    runtime_state.tokens_per_sec = tokens_per_sec
    runtime_state.compute_tokens_per_sec = compute_tokens_per_sec
    runtime_state.actual_tokens_per_sec = actual_tokens_per_sec
    runtime_state.packing_efficiency = packing_efficiency

    # Log average sequence length. With packing this shows real sequence
    # lengths; without packing it equals seq_length as a baseline.
    packing_ctx = runtime_state.packing_context
    if cfg.rl.rl_use_sequence_packing and packing_ctx is not None:
        avg_seq_length = get_packing_avg_seq_length(packing_ctx)
        log_string += f' avg_seq_len: {avg_seq_length:.1f} |'
        if wandb_writer is not None:
            wandb_writer.log({'throughput/avg_seq_length': avg_seq_length}, iteration)
    elif cfg.logger.log_throughput:
        log_string += f' avg_seq_len: {cfg.model.transformer.max_seq_length_per_sample} |'

    return log_string


def update_inference_logprobs_group_stats(
    old_logprobs: torch.Tensor,
    inference_logprobs: torch.Tensor,
    mask: torch.Tensor,
    group_stats: Any,
) -> None:
    """Update group statistics with inference/train logprobs comparison metrics.

    This is the common statistics computation used by both packed and unpacked cases.

    Args:
        old_logprobs: Old logprobs tensor (train side)
        inference_logprobs: Inference logprobs tensor (aligned to match old_logprobs shape)
        mask: Boolean mask indicating valid positions for statistics
        group_stats: Statistics object to update with computed metrics
    """
    n_elems = mask.sum()
    if n_elems > 0:
        ratios = (old_logprobs - inference_logprobs).exp()[mask]
        abs_diffs = (old_logprobs.exp() - inference_logprobs.exp()).abs()[mask]

        group_stats.min_piold_to_inf_prob = ratios.min().item()
        group_stats.max_piold_to_inf_prob = ratios.max().item()
        group_stats.mean_piold_to_inf_prob = (ratios.sum() / n_elems).item()
        group_stats.min_inf_train_prob_abs_diff = abs_diffs.min().item()
        group_stats.max_inf_train_prob_abs_diff = abs_diffs.max().item()
        group_stats.mean_inf_train_prob_abs_diff = (abs_diffs.sum() / n_elems).item()

        inf_probs = inference_logprobs.exp()[mask]
        group_stats.min_inf_prob = inf_probs.min().item()
        group_stats.max_inf_prob = inf_probs.max().item()
        group_stats.mean_inf_prob = inf_probs.mean().item()


def align_unpacked_inference_logprobs(
    inference_logprobs: List[torch.Tensor],
    old_logprobs_for_data: torch.Tensor,
    generation_masks: torch.Tensor,
    group_stats: Any,
) -> torch.Tensor:
    """Align inference logprobs with old_logprobs for unpacked sequences and compute statistics.

    Args:
        inference_logprobs: List of inference logprobs tensors for each sequence
        old_logprobs_for_data: Template tensor with correct shape for alignment
        generation_masks: Tensor indicating which tokens were generated
        group_stats: Statistics object to update with computed metrics

    Returns:
        Aligned inference logprobs tensor
    """
    gen_masks_for_alignment = generation_masks

    # Align inference logprobs with old_logprobs
    # Note: We use old_logprobs_for_data as template since it has correct shape.
    # Inference logprobs ride in float32, matching pack_inference_logprobs: the
    # IS-correction ratio is precision-sensitive, and under bf16 training
    # old_logprobs arrives bf16 while the wire logprobs are float32 — cloning
    # the template dtype would silently downcast them in the assignment below.
    padded_inference_logprobs = old_logprobs_for_data.clone().float()
    width = padded_inference_logprobs.shape[1]

    # Inference logprobs cover only generated tokens; multi-turn rollouts have multiple regions.
    # Scatter each logprob: the logprob of the token at position p lives at index p-1.

    for i, inf_logprobs in enumerate(inference_logprobs):
        gen_positions = gen_masks_for_alignment[i].nonzero(as_tuple=True)[0]
        if gen_positions.numel() == 0:
            continue  # No generation tokens; nothing to align.
        target = gen_positions - 1
        # If inference returns fewer logprobs than generated tokens (e.g. an eod appended on
        # the train side), the trailing generated slots keep their old_logprobs value.
        n = min(len(inf_logprobs), target.numel())
        target = target[:n]
        in_range = (target >= 0) & (target < width)
        padded_inference_logprobs[i, target[in_range]] = inf_logprobs[:n][in_range].to(
            padded_inference_logprobs.dtype
        )

    # Create truncated mask for statistics
    if old_logprobs_for_data.shape[1] + 1 < gen_masks_for_alignment.shape[1]:
        gen_masks_for_alignment = gen_masks_for_alignment[:, : old_logprobs_for_data.shape[1] + 1]

    truncated_mask = gen_masks_for_alignment[:, 1:].bool()

    # Final safety check
    if truncated_mask.shape != old_logprobs_for_data.shape:
        if truncated_mask.shape[1] > old_logprobs_for_data.shape[1]:
            truncated_mask = truncated_mask[:, : old_logprobs_for_data.shape[1]]
        elif truncated_mask.shape[1] < old_logprobs_for_data.shape[1]:
            pad_size = old_logprobs_for_data.shape[1] - truncated_mask.shape[1]
            truncated_mask = torch.nn.functional.pad(truncated_mask, (0, pad_size), value=False)

    # Sanity check: Two probability values cannot be more than 1.0 apart
    abs_diffs = (old_logprobs_for_data.exp() - padded_inference_logprobs.exp()).abs()[truncated_mask]
    assert all(abs_diffs <= 1.0)

    # Update group statistics using common helper
    update_inference_logprobs_group_stats(
        old_logprobs=old_logprobs_for_data,
        inference_logprobs=padded_inference_logprobs,
        mask=truncated_mask,
        group_stats=group_stats,
    )

    return padded_inference_logprobs


def get_agent(env_config_path):
    """Build the rollout agent tree from the environment configuration."""
    with open(env_config_path, 'r') as f:
        config = yaml.safe_load(f)

    return WeightedMultiTask.from_config(config)


_INFERENCE_INTERFACE = None


def _eager_train_comm_warmup():
    """Run one tiny allreduce per training process group to initialize NCCL communicators."""
    group_getters = {
        'dp': partial(mpu.get_data_parallel_group),
        'dp_cp': partial(mpu.get_data_parallel_group, with_context_parallel=True),
        'cp': mpu.get_context_parallel_group,
        'mp': mpu.get_model_parallel_group,
        'tp_dp_cp': partial(mpu.get_tensor_and_data_parallel_group, with_context_parallel=True),
        'expert_dp': mpu.get_expert_data_parallel_group,
        'expert_tp': mpu.get_expert_tensor_parallel_group,
        'expert_mp': mpu.get_expert_model_parallel_group,
    }
    warmed = []
    start = time.perf_counter()
    for name, getter in group_getters.items():
        try:
            group = getter()
        except AssertionError:
            continue
        if group is None:
            continue
        group_start = time.perf_counter()
        dist.all_reduce(torch.zeros(1, device='cuda'), group=group)
        torch.cuda.synchronize()
        warmed.append(f'{name}={time.perf_counter() - group_start:.2f}s')
    log_single_rank(
        logger,
        logging.INFO,
        f'[EagerCommWarmup] initialized NCCL communicators in '
        f'{time.perf_counter() - start:.2f}s: {warmed}',
    )


def get_inference_interface(args, loop, model):
    global _INFERENCE_INTERFACE
    if _INFERENCE_INTERFACE is None:
        _eager_train_comm_warmup()
        _INFERENCE_INTERFACE = loop.run_until_complete(
            MegatronLocal.launch(
                model[0],
                host='0.0.0.0',
                port=8294,
                verbose=args.inference_text_gen_server_logging)
        )
    return _INFERENCE_INTERFACE


_ROLLOUT_GENERATOR = None
_ROLLOUT_PIPELINE = None
_ROLLOUT_AGENT = None
_ROLLOUT_BANK = None


def maybe_get_rollout_bank(args):
    """Return the durable rollout bank singleton, creating it on first use."""
    global _ROLLOUT_BANK
    cfg = get_run_config()
    if not cfg.rl.rl_durable_rollout_bank:
        logger.debug("Durable rollout bank is disabled; proceeding without it.")
        return None
    if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
        logger.debug("Durable rollout bank runs on rank 0 only; skipping on this rank.")
        return None
    if _ROLLOUT_BANK is None:
        bank_dir = resolve_bank_dir(cfg.rl.rl_rollout_bank_dir, cfg.checkpoint.save)
        _ROLLOUT_BANK = RolloutBank(bank_dir, max_bytes=cfg.rl.rl_rollout_bank_max_bytes)
        get_rl_runtime_state().rollout_bank = _ROLLOUT_BANK
        log_single_rank(logger, logging.INFO, f"Durable rollout bank enabled at {bank_dir}")
    return _ROLLOUT_BANK


def get_rollout_bank():
    """Return the rollout bank singleton, or None if disabled or not yet created."""
    return _ROLLOUT_BANK


def maybe_compact_rollout_bank(iteration):
    """Compact the bank at a durable-checkpoint boundary."""
    bank = get_rollout_bank()
    if bank is not None:
        # The engines append to the window the last collection's drain opened;
        # every earlier window is closed and may be folded.
        bank.checkpoint(iteration, open_window=get_rl_runtime_state().last_collection_iteration + 1)


def _get_or_create_rollout_agent(env_config_path):
    """Return the cached rollout agent used by the persistent pipeline."""
    global _ROLLOUT_AGENT
    if _ROLLOUT_AGENT is None:
        _ROLLOUT_AGENT = get_agent(env_config_path)
    return _ROLLOUT_AGENT


def get_rollout_generator(
    inference_interface: ReturnsRaw | ReturnsTokens,
    n_prompts: int,
    samples_per_group: int,
    *,
    generation_args: dict[str, Any],
    filter_groups_with_same_reward: bool,
    submission_granularity: SubmissionGranularity,
    consumption_granularity: ConsumptionGranularity,
    generation_lag: int,
    env_config_path: str,
    current_iteration: int,
) -> AsyncIterator[RolloutGroup]:
    """Return the rollout group iterator for this step.

    Returns:
        The async iterator produced by RolloutPipeline.run().
    """
    global _ROLLOUT_GENERATOR, _ROLLOUT_PIPELINE
    if _ROLLOUT_GENERATOR is None:
        request = GroupedRolloutRequest(
            num_groups=n_prompts,
            rollouts_per_group=samples_per_group,
            inference_interface=inference_interface,
            generation_args=generation_args,
            filter_groups_with_same_reward=filter_groups_with_same_reward,
            submission_granularity=submission_granularity,
            consumption_granularity=consumption_granularity,
        )
        # Keep the pipeline handle so logging can read its queues, gate state, and per-env counters.
        _ROLLOUT_PIPELINE = RolloutPipeline(
            agent=_get_or_create_rollout_agent(env_config_path),
            request=request,
            parallel_generation_tasks=generation_lag + 1,
            bank=get_rollout_bank(),
            initial_batch_id=current_iteration,
        )
        log_single_rank(
            logger,
            logging.INFO,
            f"Rollout pipeline gate: {_ROLLOUT_PIPELINE.gate.capacity} "
            f"{submission_granularity}-granularity slots (generation lag {generation_lag}).",
        )
        _ROLLOUT_GENERATOR = _ROLLOUT_PIPELINE.run()
    return _ROLLOUT_GENERATOR


def join_request_records(
    rollouts: GroupedRollouts, request_ledger: dict[str, FinishedRequestRecord]
) -> None:
    """Pop each turn's finished-request record onto its TokenRollout."""
    for group in rollouts:
        for rollout in group:
            if not isinstance(rollout, TokenRollout) or rollout.policy_epochs is not None:
                continue
            if rollout.is_placeholder:
                # A failed episode: the caller released the records of the calls it made.
                rollout.policy_epochs, rollout.kv_cache_epochs, rollout.num_evictions = [], [], []
                continue
            if rollout.trajectory is not None:
                assert len(rollout.completion_ids) == len(rollout.trajectory), (
                    f"finished-request ledger: {len(rollout.completion_ids)} completion ids for "
                    f"{len(rollout.trajectory)} turns."
                )
            records = []
            for completion_id in rollout.completion_ids:
                record = request_ledger.pop(completion_id, None)
                assert (
                    record is not None
                ), f"finished-request ledger: no record for {completion_id!r}."
                assert (
                    record.policy_epoch and record.kv_cache_epoch
                ), f"finished-request ledger: record {completion_id!r} has no epoch stamps."
                records.append(record)
            if rollout.trajectory is None:
                # Staged payloads (the Megatron interface): the records hold the turns.
                for completion_id, record in zip(rollout.completion_ids, records, strict=True):
                    # The engine appends and trims generated tokens and their log probs together;
                    # a mismatched payload fails here instead of misaligning the IS correction.
                    reason = unjoinable_reason(record)
                    assert (
                        reason is None
                    ), f"finished-request ledger: record {completion_id!r} {reason}."
                for field, value in rebuild_turns(records).items():
                    setattr(rollout, field, value)
                continue
            if rollout.logprobs is None and records:
                for completion_id, record, mask in zip(
                    rollout.completion_ids, records, rollout.generation_mask, strict=True
                ):
                    log_probs = (
                        None if record.payload is None else record.payload.generated_log_probs
                    )
                    assert (
                        log_probs is not None
                    ), f"finished-request ledger: record {completion_id!r} has no logprob payload."
                    # The engine appends and trims generated tokens and their log probs together,
                    # so a mismatched payload fails here instead of misaligning the IS correction.
                    generated = sum(mask)
                    assert generated == len(log_probs), (
                        f"finished-request ledger: record {completion_id!r} has "
                        f"{len(log_probs)} log probs for {generated} generated tokens."
                    )
                rollout.logprobs = [record.payload.generated_log_probs for record in records]
            rollout.policy_epochs = [record.policy_epoch for record in records]
            rollout.kv_cache_epochs = [record.kv_cache_epoch for record in records]
            rollout.num_evictions = [record.num_evictions for record in records]


def settle_request_ledger(
    request_ledger: dict[str, FinishedRequestRecord],
    rollouts: GroupedRollouts,
    release_ids: list[str],
) -> tuple[list[str], set[str]]:
    """Release the records nothing trains on, then join the rest onto `rollouts`.

    `release_ids` names the calls of dropped groups or of an evaluation's requests; a delivered
    placeholder's calls and every delivered rollout's `retired_completion_ids` (its episode's
    retries and dead branches) are released with them. A record nothing claims stays in the
    ledger: it may be a turn of an episode still in flight.
    Returns ids to retire in the bank and ids whose held prefix can be forgotten.
    """
    ledgered = set(request_ledger)
    released = list(release_ids)
    for rollout in (r for group in rollouts for r in group if isinstance(r, TokenRollout)):
        # A placeholder's calls and an episode's retries or dead branches train on nothing.
        released += rollout.completion_ids if rollout.is_placeholder else []
        released += rollout.retired_completion_ids
    for completion_id in released:
        # A release trains on nothing: an id with no record (a streamed call is never staged)
        # is ignored.
        request_ledger.pop(completion_id, None)
    join_request_records(rollouts, request_ledger)
    return released, ledgered - set(request_ledger)


def can_skip_inference() -> bool:
    """Return True when a full batch of rollout groups is already banked; no context switch."""
    if _ROLLOUT_PIPELINE is None:
        return False
    skip = False
    if torch.distributed.get_rank() == 0:
        skip = _ROLLOUT_PIPELINE.settle(get_asyncio_loop()) >= 1
    result = [skip]
    torch.distributed.broadcast_object_list(result, src=0)
    return result[0]


def colocated_inference(
    model: LanguageModule,
    inference_model: LanguageModule,
    optimizer: MegatronOptimizer,
    n_prompts: int,
    samples_per_group: int
) -> GroupedRollouts:
    """Swap to the inference engine and collect rollout groups from it.

    Args:
        model: Model to sample from.
        inference_model: Separate inference model to refit and sample from, if any.
        optimizer: Optimizer to offload to CPU before the switch when configured.
        n_prompts: Number of prompts to sample for across *all* data parallel workers.
        samples_per_group: Amount of trajectories per prompt.

    Returns:
        Collected rollout groups on rank 0; same-shaped placeholders on every other rank.
    """
    args = get_args()
    cfg = get_run_config()
    train_state = get_train_state()
    nvtx_range = get_nvtx_range()

    if cfg.rl.rl_offload_optimizer_during_inference:
        with nvtx_range("rl/offload-optimizer-before-inference", time=True):
            if not cfg.rl.rl_training_cuda_graphs:
                with nvtx_range("rl/offload/grad-buffers", time=True):
                    model[0].offload_grad_buffers()
            else:
                logger.warning(
                    "Gradient buffers will not be offloaded when training cudagraphs are enabled!")
            with nvtx_range("rl/offload/optimizer-state", time=True):
                optimizer.offload_to_cpu()

    # If we have separate training and inference models we to refit weights from the training model to the inference model.
    has_separate_inference_model = inference_model is not None
    if has_separate_inference_model:
        # If the separate inference model weights were prefetched to CPU while idle, bring them
        # back to GPU before refit/copy and before any CUDA-graph'd inference.
        with nvtx_range("rl/prefetch-weights-to-gpu", time=True):
            inf_core = unwrap_model(inference_model[0])
            _maybe_prefetch_separate_inference_model_weights(inf_core, to_cpu=False)
        num_dst_pools = refit_inference_model(model, inference_model, args)
        if cfg.rl.rl_verify_model_weights_swap and num_dst_pools == 1:
            verify_model_weights_swap(
                train_model=model,
                inference_model=inference_model,
                padded_vocab_size=cfg.tokenizer.padded_vocab_size,
                atol=.1,
                rtol=5e-4,
            )
    else:
        inference_model = model

    inference_pg_collection = get_attr_wrapped_model(inference_model[0], "pg_collection")
    pg_size = get_pg_size(inference_pg_collection.ep)
    assert (n_prompts % pg_size == 0), f"{n_prompts=} must be divisible by {pg_size=}"

    with nvtx_range("rl/rollout-collection", time=True):
        loop = get_asyncio_loop()
        with megatron_rl_inference_mode(
            inference_model,
            optimizer,
            args.cuda_graph_impl,
            False, # offload optimizer during rollout collection is handled above
            training_model=model if has_separate_inference_model else None,
        ) as inference_interface:

            runtime_state = get_rl_runtime_state()
            bank = maybe_get_rollout_bank(args)
            if bank is not None:
                agent = _get_or_create_rollout_agent(cfg.rl.langrl_env_config)
                if not runtime_state.bank_restored:
                    # Restored groups come back fully joined with their durable request records.
                    records = load_finished_request_records(request_record_paths(bank.bank_dir))
                    restored_groups: GroupedRollouts = bank.recover(
                        train_state.resume_iteration, request_records=records
                    )
                    total_restored_groups = agent.set_restored_groups(restored_groups)
                    runtime_state.bank_restored = True
                    if total_restored_groups:
                        log_single_rank(
                            logger,
                            logging.INFO,
                            f"RolloutBank restored {total_restored_groups} completed groups from "
                            f"disk at resume iteration {train_state.resume_iteration}",
                        )
                bank.set_collection(train_state.iteration)

            with nvtx_range("rl/inference-setup", time=True):
                # Asyncronously run inference and rollout collection
                rollout_generator = get_rollout_generator(
                    inference_interface,
                    n_prompts,
                    samples_per_group,
                    generation_args={
                        'temperature': cfg.rl.rl_default_temperature,
                        'max_tokens': args.inference_max_seq_length,
                        'top_p': cfg.rl.rl_default_top_p,
                        'top_k': cfg.rl.rl_default_top_k,
                    },
                    filter_groups_with_same_reward=cfg.rl.grpo_filter_groups_with_same_reward,
                    submission_granularity=cfg.rl.rl_submission_granularity,
                    consumption_granularity=cfg.rl.rl_consumption_granularity,
                    generation_lag=inference_interface.generation_lag,
                    env_config_path=cfg.rl.langrl_env_config,
                    current_iteration=train_state.iteration,
                )

            # NOTE(jbarker): we need to double check this when using PP>1
            rank = torch.distributed.get_rank()
            with nvtx_range("rl/collect-rollouts", time=True):
                if rank == 0:
                    log_single_rank(
                        logger,
                        logging.INFO,
                        f"Collecting rollouts, Iteration {train_state.iteration}...",
                    )
                    rollouts = [
                        loop.run_until_complete(anext(rollout_generator)) for _ in range(n_prompts)
                    ]
                    if not cfg.rl.rl_partial_rollouts:
                        _ROLLOUT_PIPELINE.assert_no_inflight_rollouts()
                    # Record consumption for every group handed to the trainer. On a
                    # rollback (restart before this update) the marker > T rule restores
                    # these; once a checkpoint includes the update they are pruned.
                    if bank is not None:
                        bank.mark_consumed_many(
                            (group.uid for group in rollouts), train_state.iteration + 1
                        )
                else:
                    # Just set up space to collect the rollouts
                    rollouts = [[None for _ in range(samples_per_group)] for _ in range(n_prompts)]

    return rollouts


def get_environment_rollouts(
    model: LanguageModule,
    inference_model: LanguageModule,
    optimizer: MegatronOptimizer,
    n_prompts: int,
    samples_per_group: int,
    run_inference: bool = True,
) -> GroupedRollouts:
    """Sample environment rollouts from an LLM.

    Args:
        model: Model to sample from.
        inference_model: Inference model to use for inference.
        n_prompts: Number of prompts to sample for across *all* data parallel workers.
        samples_per_group: Amount of trajectories per prompt.
        run_inference: If True, swap to the inference engine to collect rollouts.
            If False, consume a batch already banked by the rollout pipeline.

    Returns:
        Rollout groups, identical on every rank after the broadcast from rank 0. Token
        rollouts come back joined with their finished-request records, popped from the ledger
        on rank 0 before the broadcast: the turns, masks and log probs the interface left with
        the engine (all three for the Megatron interface), staleness stamps, eviction counts.
    """
    args = get_args()
    cfg = get_run_config()
    train_state = get_train_state()
    nvtx_range = get_nvtx_range()
    rank = torch.distributed.get_rank()

    if run_inference:
        rollouts = colocated_inference(
            model, inference_model, optimizer, n_prompts, samples_per_group
        )
    elif rank == 0:
        log_single_rank(
            logger,
            logging.INFO,
            f"Consuming {n_prompts} buffered rollout groups without inference, "
            f"Iteration {train_state.iteration}...",
        )
        loop = get_asyncio_loop()
        rollouts = [
            loop.run_until_complete(anext(_ROLLOUT_GENERATOR)) for _ in range(n_prompts)
        ]
    else:
        # Just set up space to collect the rollouts
        rollouts = [[None for _ in range(samples_per_group)] for _ in range(n_prompts)]

    if rank == 0 and torch.are_deterministic_algorithms_enabled():
        # In deterministic mode, sort rollouts by problem_id for consistent ordering
        # regardless of completion order due to system timing jitter.
        rollouts.sort(key=lambda group: group[0].problem_id if group and group[0].problem_id else "")

    with nvtx_range("rl/sync-rollout-state", time=True):
        runtime_state = get_rl_runtime_state()
        assert (
            _INFERENCE_INTERFACE is not None
        ), "rollouts were collected before the inference interface was launched"
        with nvtx_range("rl/sync-request-ledger", time=True):
            # Every engine drains its ledger and rank 0 receives the union.
            # Rotating to the next window's file waits until this window's records are flushed.
            runtime_state.request_ledger.update(
                _INFERENCE_INTERFACE.merge_global_request_ledgers(
                    rotate_to=train_state.iteration + 1
                )
            )
        failure = None
        if rank == 0:
            try:
                # Every record is popped by the one consumer that owns it, or released: groups
                # the pipeline dropped never reach the trainer, a placeholder's calls belong to an
                # episode that failed, and a rollout's retired calls are its episode's retries
                # and dead branches. A record nothing claims stays (a disconnected call, a
                # transport-level retry, a call an agent does not report) and shows in the
                # unjoined-records metric.
                retire, forget = settle_request_ledger(
                    runtime_state.request_ledger,
                    rollouts,
                    _ROLLOUT_PIPELINE.take_dropped_completion_ids(),
                )
                bank = get_rollout_bank()
                if bank is not None:
                    bank.retire_records(retire)
                # Consumed and released calls need no prefix any more; unconsumed ones stay held.
                _INFERENCE_INTERFACE.forget_held_prefixes(forget)
            except Exception as error:  # pylint: disable=broad-except
                # Logged here: the teardown's hard exit prints no traceback.
                logger.exception("rollout collection failed on rank 0")
                failure = error
        # A failure on rank 0 is raised on every rank, not left to the broadcast's timeout.
        failed = [None if failure is None else repr(failure)]
        torch.distributed.broadcast_object_list(failed, src=0)
        if failed[0] is not None:
            raise failure or RuntimeError(f"rollout collection failed on rank 0: {failed[0]}")
        # Wait for Rollouts to be collected
        # TODO(jbarker): double check why this isn't causing rank 0 memory allocations
        torch.distributed.broadcast_object_list(rollouts, src=0)
    logger.debug(f"Got rollouts on rank {rank}")

    if lang_rl_log_dir:
        inference_pg_collection = get_attr_wrapped_model(
            (inference_model if inference_model is not None else model)[0], "pg_collection"
        )
        if rank == get_pg_rank(inference_pg_collection.tp):
            with open(
                lang_rl_log_dir
                + f'/rollouts_rank{rank}_iteration{train_state.iteration}_'
                + f'{Path(cfg.rl.langrl_env_config).stem}.json',
                'w',
            ) as f:
                json.dump([[r.model_dump() for r in group] for group in rollouts], f)

    return rollouts


def selective_log_softmax(logits, index):
    """Taken from: https://github.com/huggingface/trl/blob/26d86757a7c7e24e397ea44f57ecce6031dfac01/trl/trainer/utils.py#L1659.

    A memory-efficient implementation of the common `log_softmax -> gather` operation.

    This function is equivalent to the following naive implementation:
    ```python
    logps = torch.gather(logits.log_softmax(-1), dim=-1, index=index.unsqueeze(-1)).squeeze(-1)
    ```

    Args:
        logits (`torch.Tensor`):
            Logits tensor of shape `(..., num_classes)`.
        index (`torch.Tensor`):
            Index tensor of shape `(...)`, specifying the positions to gather from the log-softmax output.

    Returns:
        `torch.Tensor`:
            Gathered log probabilities with the same shape as `index`.
    """
    use_bik_logsoftmax = is_batch_invariant_mode_enabled()
    if logits.dtype in [torch.float32, torch.float64] and not use_bik_logsoftmax:
        selected_logits = torch.gather(logits, dim=-1, index=index.unsqueeze(-1)).squeeze(-1)
        # loop to reduce peak mem consumption
        logsumexp_values = torch.stack([torch.logsumexp(lg, dim=-1) for lg in logits])
        per_token_logps = (
            selected_logits - logsumexp_values
        )  # log_softmax(x_i) = x_i - logsumexp(x)
    else:
        # logsumexp approach is unstable with bfloat16, fall back to slightly less efficent approach
        per_token_logps = []
        for row_logits, row_labels in zip(logits, index):  # loop to reduce peak mem consumption
            # Match inference by running batch-invariant log-softmax in FP32.
            if use_bik_logsoftmax:
                row_logits = row_logits.float()
            row_logps = torch.nn.functional.log_softmax(row_logits, dim=-1)
            row_per_token_logps = row_logps.gather(dim=-1, index=row_labels.unsqueeze(-1)).squeeze(
                -1
            )
            per_token_logps.append(row_per_token_logps)
        per_token_logps = torch.stack(per_token_logps)
    return per_token_logps


def _vp_chunk_tokens(partition_vocab_size: int, target_bytes: int = 512 * 2**20) -> int:
    """Derive tokens-per-chunk so that the buffers' memory-usage stays bounded."""
    return max(1, target_bytes // 2 // (partition_vocab_size * 4))


class _VocabParallelSelectiveLogProbs(torch.autograd.Function):
    """`selective_log_softmax` over vocab-parallel (TP-sharded) logits."""

    @staticmethod
    def forward(ctx, vocab_parallel_logits, target, tp_group, chunk_tokens, out_dtype, owns_logits):
        """See `vocab_parallel_selective_log_softmax` for the contract."""
        orig_shape = target.shape
        partition_vocab_size = vocab_parallel_logits.size(-1)
        logits_2d = vocab_parallel_logits.reshape(-1, partition_vocab_size)
        target_1d = target.reshape(-1)

        if tp_group is not None and torch.distributed.is_initialized():
            tp_rank = torch.distributed.get_rank(tp_group)
            tp_world = torch.distributed.get_world_size(tp_group)
        else:
            tp_rank, tp_world = 0, 1

        # Same partition convention as the vocab-parallel output layer
        # (VocabUtility.vocab_range_from_per_partition_vocab_size).
        vocab_start = tp_rank * partition_vocab_size
        vocab_end = vocab_start + partition_vocab_size

        target_mask = (target_1d < vocab_start) | (target_1d >= vocab_end)
        masked_target = (target_1d - vocab_start).masked_fill(target_mask, 0)

        n = logits_2d.size(0)
        chunk = chunk_tokens or _vp_chunk_tokens(partition_vocab_size)
        # local_lse[i]: this rank's log-sum-exp over its own vocab partition for row i
        #   (the local log_softmax normalizer). Recovered from log_softmax's output,
        #   since log_softmax(x)_c = x_c - lse(x) for every column c.
        #   Read at c = argmax: there the kernel's own value is exactly -log(sum(exp(x - max))),
        #   so the recovery is max + log(sum) with a single rounding, and a -inf
        #   logit elsewhere in the row cannot turn it into NaN.
        # raw_target_logit[i]: logit[i, target] in fp32, nonzero only on the rank that
        #   owns the target id (masked, same convention as the pre-log_softmax design).
        local_lse = torch.empty(n, dtype=torch.float32, device=logits_2d.device)
        raw_target_logit = torch.empty(n, dtype=torch.float32, device=logits_2d.device)
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            # copy=True: `.float()` would alias (and log_softmax writing through
            # that alias would corrupt) the saved logits when input is already fp32.
            chunk_fp32 = logits_2d[s:e].to(torch.float32, copy=True)
            row_log_softmax = torch.nn.functional.log_softmax(chunk_fp32, dim=-1)
            row_max, row_argmax = chunk_fp32.max(dim=-1, keepdim=True)
            local_lse[s:e] = (row_max - row_log_softmax.gather(-1, row_argmax)).squeeze(-1)
            raw_target_logit[s:e] = chunk_fp32.gather(
                -1, masked_target[s:e].unsqueeze(-1)
            ).squeeze(-1)
        raw_target_logit.masked_fill_(target_mask, 0.0)

        # global_lse = logsumexp_r(local_lse_r)
        if tp_world > 1:
            # All gather LSE and logits across ranks.
            local_stats = torch.stack([local_lse, raw_target_logit])  # [2, n]
            gathered = torch.empty(
                tp_world * local_stats.numel(), dtype=torch.float32, device=local_stats.device
            )
            torch.distributed.all_gather_into_tensor(gathered, local_stats.view(-1), group=tp_group)
            rank_lse, rank_target = gathered.view(tp_world, 2, n).unbind(1)  # [tp_world, n] each
            # Local calculations.
            rank_max = rank_lse.amax(dim=0)
            total = torch.zeros_like(rank_max)
            target_logit = torch.zeros_like(rank_max)
            # Loop bounded by TP; launch latency is hidden in CUDA graphs.
            for r in range(tp_world):
                total += (rank_lse[r] - rank_max).exp()
                target_logit += rank_target[r]  # one nonzero term per row: the owner's logit
            global_lse = rank_max + total.log()
        else:
            global_lse = local_lse
            target_logit = raw_target_logit

        # log p(target) = logit[target] - logsumexp(logits)
        logprobs = target_logit - global_lse

        ctx.save_for_backward(vocab_parallel_logits, global_lse, target_mask, masked_target)
        ctx.vp_chunk = chunk
        ctx.vp_owns_logits = owns_logits
        return logprobs.view(orig_shape).to(out_dtype)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        """d log p(target) / d logit_j = (1 if j == target else 0) - softmax_j."""
        vocab_parallel_logits, global_lse, target_mask, masked_target = ctx.saved_tensors
        partition_vocab_size = vocab_parallel_logits.size(-1)
        logits_2d = vocab_parallel_logits.reshape(-1, partition_vocab_size)
        n = logits_2d.size(0)

        grad_out_1d = grad_output.reshape(-1).float()
        base = vocab_parallel_logits._base
        if (
            vocab_parallel_logits.is_contiguous()
            and vocab_parallel_logits.grad_fn is not None
            and (base is None or base.grad_fn is not None)
            and ctx.vp_owns_logits
        ):
            grad_input = vocab_parallel_logits.detach()
        else:
            grad_input = torch.empty_like(vocab_parallel_logits)
        grad_2d = grad_input.reshape(-1, partition_vocab_size)

        chunk = ctx.vp_chunk
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            go = grad_out_1d[s:e]
            # softmax_j = exp(logit_j - global_lse) (global_lse is TP-global);
            # grad_j = go * delta_{j==target} - go * softmax_j.
            sm = logits_2d[s:e].to(torch.float32, copy=True)
            sm.sub_(global_lse[s:e].unsqueeze(-1)).exp_().mul_(go.unsqueeze(-1)).neg_()
            # One-hot term via fixed-size arange + masked grad: no torch.nonzero,
            # so no device-host sync (CUDA-graph-capture-safe).
            arange = torch.arange(e - s, device=sm.device)
            sm[arange, masked_target[s:e]] += go * (~target_mask[s:e]).to(go.dtype)
            # A row with zero upstream gradient gets none, even if its softmax is not finite.
            sm.masked_fill_(go.unsqueeze(-1) == 0, 0.0)
            grad_2d[s:e] = sm.to(grad_input.dtype)
        return grad_input, None, None, None, None, None


def vocab_parallel_selective_log_softmax(
    vocab_parallel_logits,
    index,
    tp_group=None,
    chunk_tokens=None,
    owns_logits=False
):
    """Vocab-parallel, sequence-chunked drop-in for `selective_log_softmax`.

    Args:
        vocab_parallel_logits: [..., vocab/tp] logits sharded over the TP group.
            Rank `r` owns rows `[r * Vp, (r + 1) * Vp]`.
        index: target token ids.
        tp_group: process group over which the vocab dimension is sharded.
        chunk_tokens: tokens per chunk; used to restrict size of the temporary buffers.
        owns_logits: the caller allows the logits to be modified.

    Returns:
        Logprobs with the same shape as `index`; fp32 under `--batch-invariant-mode`,
        otherwise the dtype of `vocab_parallel_logits`.
    """
    # Same dtype contract as selective_log_softmax; compute_logprobs_batch asserts it.
    out_dtype = torch.float32 if is_batch_invariant_mode_enabled() else vocab_parallel_logits.dtype
    return _VocabParallelSelectiveLogProbs.apply(
        vocab_parallel_logits, index, tp_group, chunk_tokens, out_dtype, owns_logits
    )


@dataclass
class _CPScatterCache:
    """Per-bin CP partition artifacts, derived once from (packed_seq_params, cp_group).

    Attributes:
        seq_len: Full (pre-partition) sequence length of the bin.
        cp_group: Process group the partition was derived for.
        cp_packed_seq_params: Copy of the bin's params annotated for the local CP forward.
        partition_index: Full-sequence positions owned by this rank  [seq_len // cp_size].
        inverse_gather_perm: Used to restore full-sequence order after the all-gather [seq_len].
    """

    seq_len: int
    cp_group: torch.distributed.ProcessGroup
    cp_packed_seq_params: PackedSeqParams
    partition_index: torch.Tensor
    inverse_gather_perm: torch.Tensor


def _build_cp_scatter_cache(
    packed_seq_params: PackedSeqParams, seq_len: int, cp_group: torch.distributed.ProcessGroup
) -> _CPScatterCache:
    """Derive the CP partition for one bin: annotated params copy + partition indices."""
    assert HAVE_TEX, (
        "Context-parallel RL logprobs require Transformer Engine to compute THD indices."
    )
    cp_rank = torch.distributed.get_rank(cp_group)
    cp_size = torch.distributed.get_world_size(cp_group)

    # TE's THD context parallelism splits every sequence into 2*cp_size chunks to balance load:
    # rank r owns the chunks at `r` and at `2*cp_size-1-r`.
    assert seq_len % (2 * cp_size) == 0, (
        f"Sequence length {seq_len} must be divisible by 2*context_parallel_size."
    )

    # Shallow-copy so we do not mutate the main sequence params.
    cp_packed_seq_params = copy.copy(packed_seq_params)
    cp_packed_seq_params.cp_scatter_cache = None
    cp_packed_seq_params.cp_group = cp_group
    cp_packed_seq_params.local_cp_size = cp_size
    # THD CP expects to have padded seqlens; if we don't need to pad, use the unpadded version.
    if cp_packed_seq_params.cu_seqlens_q_padded is None:
        cp_packed_seq_params.cu_seqlens_q_padded = cp_packed_seq_params.cu_seqlens_q
    if cp_packed_seq_params.cu_seqlens_kv_padded is None:
        cp_packed_seq_params.cu_seqlens_kv_padded = cp_packed_seq_params.cu_seqlens_kv

    # Rank-major concatenation of every rank's partition indices:
    # a permutation of range(seq_len) whose position j is owned by rank j // local_len.
    gather_perm = torch.cat(
        [
            tex.thd_get_partitioned_indices(
                cp_packed_seq_params.cu_seqlens_q_padded, seq_len, cp_size, rank
            )
            for rank in range(cp_size)
        ]
    ).long()
    local_len = seq_len // cp_size
    partition_index = gather_perm[cp_rank * local_len : (cp_rank + 1) * local_len]

    return _CPScatterCache(
        seq_len=seq_len,
        cp_group=cp_group,
        cp_packed_seq_params=cp_packed_seq_params,
        partition_index=partition_index,
        inverse_gather_perm=torch.argsort(gather_perm),
    )


def _scatter_for_context_parallel(
    tokens: torch.Tensor,
    position_ids: torch.Tensor,
    packed_seq_params: PackedSeqParams,
    cp_group: torch.distributed.ProcessGroup,
) -> tuple:
    """Prepare local inputs for one context-parallel rank.

    Formats the bins to allow for the use of Transformer Engine's `thd_get_partitioned_indices`.

    Args:
        tokens:            Full token tensor  [batch, seq_len].
        position_ids:      Full position-id tensor  [batch, seq_len].
        packed_seq_params: PackedSeqParams for the full bin. All slots are divisible by 2*cp_size.
        cp_group:          Context-parallel process group.

    Returns:
        (local_tokens, local_position_ids, cp_packed_seq_params, local_labels, cp_scatter)
        where every local tensor has sequence length `seq_len // cp_size` and `cp_scatter`
        is this bin's _CPScatterCache.
    """
    seq_len = tokens.shape[1]
    # The partition depends only on the bin layout and CP topology. Derive it once per bin.
    cp_scatter = packed_seq_params.cp_scatter_cache
    if cp_scatter is None:
        cp_scatter = _build_cp_scatter_cache(packed_seq_params, seq_len, cp_group)
        packed_seq_params.cp_scatter_cache = cp_scatter
    assert cp_scatter.cp_group is cp_group and cp_scatter.seq_len == seq_len, (
        "Cached CP partition was derived for a different (cp_group, seq_len)."
    )

    # We do not need logprobs for the n+1 token.
    tokens_shifted = torch.cat([tokens[:, 1:], tokens[:, -1:]], dim=1)

    local_tokens = tokens.index_select(1, cp_scatter.partition_index)
    local_position_ids = position_ids.index_select(1, cp_scatter.partition_index)
    local_labels = tokens_shifted.index_select(1, cp_scatter.partition_index)

    return (
        local_tokens,
        local_position_ids,
        cp_scatter.cp_packed_seq_params,
        local_labels,
        cp_scatter,
    )


def get_logprobs(model, tokens, position_ids, no_grad=False, sequence_packing=False, packed_seq_params=None):
    """Get sequence logprobs from their token ids.

    Args:
        model: model to predict with.
        tokens: inputs for which we want to get logprobs.
        position_ids: position ids that come with tokens.
        no_grad: whether to run in no_grad mode.
        sequence_packing: whether tokens holds packed bins.
        packed_seq_params: Optional PackedSeqParams for sequence packing with TE.
            When provided with qkv_format='thd', the input tokens are sliced to
            remove padding before the forward pass, and outputs are padded back.

    Returns:
        Next-token logprobs from `forward()` over the input sequences  [batch, seq_len - 1].
    """

    args = get_args()
    cfg = get_run_config()
    # Ensure packed_seq_params is always provided for CUDA graph signature consistency.
    # When sequence_packing is enabled, construct from packing config (max_sequences_per_bin).
    # When sequence_packing is disabled, construct a single-sequence default so the CUDA
    # graph signature matches the training forward_step in train_rl.py.
    # This is necessary because reference logprobs steps will reuse the training forward graph.
    if packed_seq_params is None:
        if sequence_packing:
            packed_seq_params = get_default_packed_seq_params(
                seq_length=tokens.shape[1],
                max_sequences_per_bin=cfg.rl.rl_sequence_packing_max_sequences_per_bin,
                device=tokens.device,
            )
        else:
            cu_seqlens = torch.tensor([0, tokens.shape[1]], dtype=torch.int32, device=tokens.device)
            # Make sure to omit `total_tokens` to prevent `seq_idx` from being auto-computed.
            # That would cause a sequence packing kernel to be incorrectly used.
            packed_seq_params = PackedSeqParams(
                qkv_format='thd',
                cu_seqlens_q=cu_seqlens,
                cu_seqlens_kv=cu_seqlens,
                max_seqlen_q=tokens.shape[1],
                max_seqlen_kv=tokens.shape[1],
                pad_between_seqs=False,
            )

    pg_collection = get_attr_wrapped_model(model, "pg_collection")
    cp_group = pg_collection.cp
    cp_size = torch.distributed.get_world_size(cp_group) if cp_group is not None else 1
    nvtx_range = get_nvtx_range()

    with nvtx_range("rl/get-logprobs", time=True):
        with nvtx_range("rl/forward-pass", time=True):
            # TODO(vitalyk): use fp16/bf16 as a function argument. Do not use args.

            attention_mask_for_forward = None

            # This is a hack to fix megatron's behaviour when flash-decode affects the training code flow.
            flash_decode = model.config.flash_decode
            set_model_config_attribute(model, "flash_decode", False)
            fp32_output = not (args.fp16 or args.bf16)

            # Keep the logits TP-sharded and compute logprobs without gathering the full vocab.

            if cp_size > 1:
                # Scatter: each rank processes seq_len // cp_size tokens.
                tokens_in, position_ids_in, packed_seq_params_in, local_labels, cp_scatter = (
                    _scatter_for_context_parallel(tokens, position_ids, packed_seq_params, cp_group)
                )
            else:
                tokens_in, position_ids_in, packed_seq_params_in = (
                    tokens,
                    position_ids,
                    packed_seq_params,
                )

            with torch.no_grad() if no_grad else nullcontext():
                logits_or_hidden_states = model(
                    tokens_in,
                    position_ids_in,
                    attention_mask_for_forward,
                    packed_seq_params=packed_seq_params_in,
                    runtime_gather_output=False,
                    fp32_output=fp32_output,
                )

            set_model_config_attribute(model, "flash_decode", flash_decode)

        pp_group = pg_collection.pp

        if not is_pp_last_stage(pp_group):
            return logits_or_hidden_states

        logits = logits_or_hidden_states
        tp_group = pg_collection.tp
        with nvtx_range("rl/log-softmax", time=True):
            # No one else reads the logits, the model's backward pass included: hand them over.
            if cp_size > 1:
                local_logprobs = vocab_parallel_selective_log_softmax(
                    logits, local_labels, tp_group, owns_logits=True
                )
                # Differentiable all-gather so training pass can backprop through the reassembly.
                # With no-grad, this acts as a plain all_gather.
                gathered = torch.distributed.nn.functional.all_gather(
                    local_logprobs.contiguous(), group=cp_scatter.cp_group
                )
                full = torch.cat(gathered, dim=1).index_select(1, cp_scatter.inverse_gather_perm)
                # Drop the dummy boundary position appended by the label shift.
                logprobs = full[:, :-1]
            else:
                # We do not need logprobs for the n+1 token: the last position gets a dummy
                # label and its logprob is dropped, as with context parallelism above.
                labels = torch.cat([tokens[:, 1:], tokens[:, -1:]], dim=1)
                logprobs = vocab_parallel_selective_log_softmax(
                    logits, labels, tp_group, owns_logits=True
                )[:, :-1]
        return logprobs


def calculate_grpo_advantages(
    rewards: list[list[float]], num_turns: list[list[int]]
) -> list[float]:
    """Calculate GRPO advantages from rewards.

    Each multi-turn episode is trained as a single trajectory with a single advantage.
    The result is flattened group-major, matching the order of `[r for g in rollouts for r in g]`.

    Args:
        rewards: One inner list per group, one entry per rollout in that group:
            `rewards[g][i]` is the reward of rollout `i` in group `g`.
            All groups are assumed to be the same size. Shape: (num_groups, group_size).
            e.g. rewards = [[-1, 1], [4, 4]]  # 2 groups, 2 rollouts each
        num_turns: Same shape as `rewards`; turns per rollout. Zero marks a placeholder.

    Returns:
        A flat list with one advantage per rollout, in group-major order
        (group 0's rollouts, then group 1's, ...); aligned with `[r for g in rollouts for r in g]`.

    Example:
        calculate_grpo_advantages([[-1, 1], [4, 4]], [[1, 1], [1, 1]]) ~= [-1.0, 1.0, 0.0, 0.0]
        # approximate: stds are damped by the +1e-4 epsilon
        # group 0 (mean 0, std 1) -> [-1, +1]; group 1 (zero variance) -> [0, 0]
    """

    rewards = np.asarray(rewards, dtype=np.float64)
    num_turns = np.asarray(num_turns, dtype=np.int64)
    assert rewards.shape == num_turns.shape, (
        f"rewards and num_turns must have matching shape, got {rewards.shape} and {num_turns.shape}"
    )

    # rewards are [num_groups, group_size]; making an assumption that all groups are the same size!
    # @vitalyk: this will go away when we start sending env-based sample reqs.
    # Zero-turn rollouts are empty-trajectory placeholders for failed episodes: they are masked
    # out of the group statistics and pinned to advantage 0.0 (they train no rows).
    real_mask = num_turns > 0
    # Clamping to 1 avoids 0/0 for all-placeholder groups.
    real_counts = np.maximum(real_mask.sum(axis=-1, keepdims=True), 1)
    reward_means = np.where(real_mask, rewards, 0.0).sum(axis=-1, keepdims=True) / real_counts
    reward_stds = np.sqrt(
        (np.where(real_mask, rewards - reward_means, 0.0) ** 2).sum(axis=-1, keepdims=True)
        / real_counts
    )

    advantages = (rewards - reward_means) / (1e-4 + reward_stds)
    return np.where(real_mask, advantages, 0.0).flatten().tolist()


def expand_epoch_segments(
    per_turn_boundaries: RolloutEpochBoundaries,
    per_turn_token_counts: list[int],
) -> RolloutEpochSegments:
    """Expand RLE (start_token_index, epoch) boundaries into (epoch, token_count) segments."""
    segments: RolloutEpochSegments = []
    for boundaries, total_len in zip(per_turn_boundaries, per_turn_token_counts, strict=True):
        if not boundaries:
            continue
        for idx, (start, epoch) in enumerate(boundaries):
            end = boundaries[idx + 1][0] if idx + 1 < len(boundaries) else total_len
            count = end - start
            if count > 0:
                segments.append(EpochSegment(epoch=epoch, token_count=count))
    return segments


def merge_epoch_segments(
    policy_segments: RolloutEpochSegments, kv_segments: RolloutEpochSegments
) -> Iterator[AlignedEpochSegment]:
    """Yield (policy_epoch, kv_cache_epoch, token_count) runs over shared token positions."""
    pol_idx = kv_idx = 0
    pol_left = policy_segments[0].token_count if policy_segments else 0
    kv_left = kv_segments[0].token_count if kv_segments else 0
    while pol_idx < len(policy_segments) and kv_idx < len(kv_segments):
        take = min(pol_left, kv_left)
        yield AlignedEpochSegment(
            policy_epoch=policy_segments[pol_idx].epoch,
            kv_cache_epoch=kv_segments[kv_idx].epoch,
            token_count=take,
        )
        pol_left -= take
        kv_left -= take
        if pol_left == 0:
            pol_idx += 1
            if pol_idx < len(policy_segments):
                pol_left = policy_segments[pol_idx].token_count
        if kv_left == 0:
            kv_idx += 1
            if kv_idx < len(kv_segments):
                kv_left = kv_segments[kv_idx].token_count


def single_turn_termination_ok(
    rollout: TokenRollout, turn_traj: Sequence[int], seq_len: int, eod: int | Collection[int]
) -> bool:
    """Whether a single-turn trajectory ends in a known-legitimate way."""
    if len(turn_traj) == seq_len:
        return True
    end_tokens = eod if isinstance(eod, Collection) else (eod,)
    if len(turn_traj) > 0 and turn_traj[-1] in end_tokens:
        return True
    if rollout.generation_cap is None or not rollout.generation_mask:
        return False
    return int(sum(rollout.generation_mask[-1])) == rollout.generation_cap


def compute_group_stats(
    rollouts: GroupedRollouts, tokenizer: MegatronTokenizer, seq_len: int
) -> RolloutStats:
    """Add group-based rollout stats for logging.

    Args:
        rollouts: Rollouts to generate the stats for. Each inner list is a group (as in GRPO group), i.e. all rollouts are for the same prompt.
        tokenizer: Tokenizer to tokenize the rollouts in case they are raw strings.
        seq_len: Maximum sequence length.

    Returns:
       RolloutStats object containing all the stats.
    """
    # TODO (rkirby) Maybe do some of this after the tensor building
    group_reward_means = []
    group_reward_stds = []
    turn_lens = []
    traj_lens = []
    rewards = []
    env_ids = []
    group_reward_ids = []
    num_turns = [] # num_turns per traj
    all_policy_epoch_segments = []
    all_kv_cache_epoch_segments = []
    all_completed_epochs = []
    all_num_evictions = []
    all_rollout_statuses = []
    all_failure_reasons = []
    end_tokens = model_eos_token_ids(tokenizer)
    for group in rollouts:
        group_rewards = []
        group_traj_lengths = []
        group_turn_lengths = []
        group_num_turns = []
        group_policy_epoch_segments = []
        group_kv_epoch_segments = []
        group_completed_epochs = []
        group_num_evictions = []
        group_rollout_statuses = []
        group_failure_reasons = []
        for rollout in group:
            if isinstance(rollout, TokenRollout):
                for turn_traj in rollout.trajectory:
                    detokenized_traj = tokenizer.detokenize(turn_traj)
                    lang_rl_log(
                        f"Rollout: [{rollout.env_id}] [{rollout.reward} : {len(turn_traj)} tokens] {detokenized_traj}"
                    )
                    # A turn must never exceed the model's context window.
                    assert len(turn_traj) <= seq_len, (
                        f"Rollout too long: {len(turn_traj)} > {seq_len} "
                        f"(last token {turn_traj[-1]})\n{detokenized_traj}"
                    )
                    # A single-turn completion can only end in one of the model's end tokens,
                    # be truncated at seq_len, or stop exactly at the agent's stamped output cap.
                    # Multi-turn agents can additionally end a turn on a tool-call boundary.
                    if len(rollout.trajectory) == 1:
                        assert single_turn_termination_ok(
                            rollout, turn_traj, seq_len, end_tokens
                        ), (
                            f"Single-turn rollout under seq_length must end in eod (any of the "
                            f"model's end tokens, {sorted(end_tokens)}) or exactly "
                            f"at its generation cap: "
                            f"env={rollout.env_id} "
                            f"len={len(turn_traj)} "
                            f"last={turn_traj[-1] if turn_traj else None} "
                            f"generated={int(sum(rollout.generation_mask[-1])) if rollout.generation_mask else None} "
                            f"cap={rollout.generation_cap}\n{detokenized_traj}"
                        )
            else:
                lang_rl_log(
                    f"Rollout: [{rollout.env_id}] [{rollout.reward} : {len(rollout.trajectory)} turns] {rollout.trajectory}"
                )
            group_num_turns.append(len(rollout.trajectory))
            group_rewards.append(rollout.reward)
            # Multi-turn TokenRollout turns re-encode the full prior conversation.
            # Report the incremental tokens each turn adds (env observation + generation);
            # these sum to the final conversation length.
            # Single-turn and raw (string) rollouts can use the plain per-turn length.
            if isinstance(rollout, TokenRollout) and len(rollout.trajectory) > 1:
                cumulative = [len(t) for t in rollout.trajectory]
                roll_turn_lens = [cumulative[0]] + [
                    cumulative[i] - cumulative[i - 1] for i in range(1, len(cumulative))
                ]
            else:
                roll_turn_lens = [len(t) for t in rollout.trajectory]
            group_turn_lengths.extend(roll_turn_lens)
            group_traj_lengths.append(sum(roll_turn_lens))
            if (
                isinstance(rollout, TokenRollout)
                and rollout.completion_ids
                and not rollout.is_placeholder
            ):
                # Staleness stamps were joined from the finished-request ledger per turn.
                assert (
                    rollout.policy_epochs is not None
                ), f"TokenRollout {rollout.completion_ids} was not joined with its records"
                cumulative_turn_lens = [len(t) for t in rollout.trajectory]
                group_policy_epoch_segments.append(
                    expand_epoch_segments(rollout.policy_epochs, cumulative_turn_lens)
                )
                group_kv_epoch_segments.append(
                    expand_epoch_segments(rollout.kv_cache_epochs, cumulative_turn_lens)
                )
                group_completed_epochs.extend(epochs[-1][1] for epochs in rollout.policy_epochs)
                group_num_evictions.append(sum(rollout.num_evictions))
            else:
                # Placeholders and text rollouts have no records: empty rows.
                group_policy_epoch_segments.append([])
                group_kv_epoch_segments.append([])
                group_num_evictions.append(0)
            rollout_status = rollout.rollout_status
            # All empty-trajectory rollouts are placeholders.
            if not rollout.trajectory and rollout_status == 'ok':
                rollout_status = 'placeholder'
            group_rollout_statuses.append(rollout_status)
            group_failure_reasons.append(rollout.failure_reason)
        all_policy_epoch_segments.append(group_policy_epoch_segments)
        all_kv_cache_epoch_segments.append(group_kv_epoch_segments)
        all_completed_epochs.append(group_completed_epochs)
        all_num_evictions.append(group_num_evictions)
        all_rollout_statuses.append(group_rollout_statuses)
        all_failure_reasons.append(group_failure_reasons)
        traj_lens.append(group_traj_lengths)
        turn_lens.append(group_turn_lengths)
        env_ids.append(group[0].env_id) # All rollouts in a group share the env_id by design.
        rewards.append(group_rewards)
        # https://arxiv.org/abs/2504.21233 reports that lens variance hurts.
        # Let's track this.
        num_turns.append(group_num_turns)

    stats = RolloutStats(
        traj_lens=traj_lens,
        turn_lens=turn_lens,
        rewards=rewards,
        # --------
        # Everything above is per-group, i.e. it is a list of lists,
        # with the inner list being the group data.
        env_ids=env_ids,
        num_turns=num_turns,
        advantages=calculate_grpo_advantages(rewards, num_turns),
        min_piold_to_inf_prob=None,
        max_piold_to_inf_prob=None,
        mean_piold_to_inf_prob=None,
        min_inf_train_prob_abs_diff=None,
        max_inf_train_prob_abs_diff=None,
        mean_inf_train_prob_abs_diff=None,
        min_inf_prob=None,
        max_inf_prob=None,
        mean_inf_prob=None,
        policy_epoch_segments=all_policy_epoch_segments,
        kv_cache_epoch_segments=all_kv_cache_epoch_segments,
        completed_epochs=all_completed_epochs,
        num_evictions=all_num_evictions,
        rollout_statuses=all_rollout_statuses,
        failure_reasons=all_failure_reasons,
    )
    return stats


def _safe_metric_key(label):
    """Sanitize a free-form label for use inside a wandb metric key."""
    return ''.join(c if c.isalnum() or c in ('_', '-') else '_' for c in label)


def _bounded_artifact_key(key, limit=100):
    """Bound a metric key so the artifact name wandb derives from it stays within wandb's limit.

    wandb rejects artifact names longer than 128 characters with a ValueError
    (`NAME_MAXLEN` in wandb/sdk/artifacts/_validators.py)

    A table or plot logged under key K is stored as artifact 'run-{run.id}-{K}'
    (13 chars of prefix with the default 8-char run id)

    wandb.plot.* charts log their backing table under '{K}_table' (6 more)

    keys containing characters outside [a-zA-Z0-9_.-] (env ids contain ':') are given
    a 7-char CRC suffix by wandb's sanitizer.

    Worst-case key budget: 128 - 13 - 6 - 7 = 102 ~= 100.
    """
    if len(key) <= limit:
        return key
    # 9 = 1 ('_' separator) + 8 (hex chars of the md5 digest).
    digest = hashlib.md5(key.encode()).hexdigest()[:8]
    return f'{key[: limit - 9]}_{digest}'


def prep_wandb_metrics(
        wandb_writer: wandb_run.Run,
        traj_lens: List[List[int]],
        turn_lens: List[List[int]],
        rewards: List[List[float]],
        num_turns: List[List[int]],
        advantages: List[float],
        policy_epoch_segments: GroupedEpochSegments,
        kv_cache_epoch_segments: GroupedEpochSegments,
        completed_epochs: List[List[int]],
        num_evictions: List[List[int]],
        current_iteration: int,
        rollout_statuses: List[List[str]] | None = None,
        failure_reasons: List[List[str | None]] | None = None,
        example_group: list[TokenRollout | Rollout] | None = None,
        tokenizer: MegatronTokenizer | None = None,
    ):

    """Make a wandb-parseable dictionary of metrics for logging.

    Zero-turn rollouts are empty-trajectory placeholders for failed episodes.
    Their rewards are excluded from GRPO group normalization; the stats reflect this.

    Args:
        wandb_writer: Wandb run to log to.
        traj_lens: Grouped list of trajectory lengths.
        turn_lens: Grouped list of turn lengths.
        rewards: Grouped list of rewards.
        num_turns: Grouped list of number of turns in the trajectories. Zero means failure.
        advantages: Flattened list of advantages.
        policy_epoch_segments: Grouped list of per-rollout (epoch, token_count) segments.
        kv_cache_epoch_segments: Grouped list of per-rollout (epoch, token_count) segments.
        completed_epochs: Grouped list of per-turn max policy epoch stamps.
        num_evictions: Grouped list of per-rollout number of evictions.
        current_iteration: Current training iteration.
        rollout_statuses: Grouped adapter-stamped statuses; None means all 'ok'.
        failure_reasons: Grouped failure-cause labels; None means all None.
        example_group: A list of rollouts of one group to log examples of trajectories.
        tokenizer: Tokenizer to untokenize trajectories for logging.
    """
    # Zero-turn rollouts are failure placeholders.
    real_mask = [[nt > 0 for nt in g] for g in num_turns]
    total_rollouts = sum(len(g) for g in num_turns)
    failed_rollouts = sum(not keep for g in real_mask for keep in g)
    rollout_metrics = {
        'rollout/count': total_rollouts,
        'failed_rollouts/count': failed_rollouts,
        'failed_rollouts/ratio': (
            failed_rollouts / total_rollouts if total_rollouts else 0.0
        ),
    }

    if rollout_statuses is None:
        rollout_statuses = [['ok'] * len(g) for g in rewards]
    if failure_reasons is None:
        failure_reasons = [[None] * len(g) for g in rewards]
    status_counts = Counter(s for g in rollout_statuses for s in g)
    status_counts.update({status: 0 for status in KNOWN_ROLLOUT_STATUSES})
    for status, count in sorted(status_counts.items()):
        safe_status = _safe_metric_key(status)
        rollout_metrics[f'rollout/{safe_status}_count'] = count
        rollout_metrics[f'rollout/{safe_status}_rate'] = (
            count / total_rollouts if total_rollouts else 0.0
        )
    reason_counts = Counter(r for g in failure_reasons for r in g if r)
    rollout_metrics['failure_reason_table'] = wandb_writer.Table(
        columns=['failure_reason', 'count', 'rate'],
        data=[
            [reason, count, count / total_rollouts if total_rollouts else 0.0]
            for reason, count in sorted(reason_counts.items())
        ],
    )

    # All-empty wave: every episode failed and was dropped (nothing to aggregate),
    # or every surviving rollout is a zero-turn placeholder (rewards exist but the
    # length/turn stats below would reduce over empty sequences). Keep the failure
    # counters: they are the one signal such a wave still carries.
    if (
        len(advantages) == 0
        or not rewards
        or not any(keep for g in real_mask for keep in g)
    ):
        logger.warning(
            "prep_wandb_metrics: empty wave (0 usable rollouts); "
            "skipping rollout metrics this iteration."
        )
        return rollout_metrics

    def _real(grouped):
        """Grouped per-rollout entries with placeholder (zero-turn) rollouts removed."""
        return [
            [x for x, keep in zip(g, m) if keep] for g, m in zip(grouped, real_mask)
        ]

    # Raw delivery aggregates (mean_reward, rewards_hist) keep failures. All other metrics do
    # not. Staleness and eviction telemetry filters through `joined` instead: placeholders pop
    # no ledger records, so they have no epoch rows and never join.
    rewards_real = _real(rewards)
    table_rewards = [r for g in rewards_real for r in g]
    traj_lens_real = _real(traj_lens)
    num_turns_real = _real(num_turns)

    # Mirror calculate_grpo_advantages: group means/stds over real rollouts only.
    group_table = wandb_writer.Table(
        columns=['group_means', 'group_stds'],
        data=[[np.mean(g) if g else 0.0, np.std(g) if g else 0.0] for g in rewards_real],
    )

    flat_rewards = [r for g in rewards for r in g]
    flat_traj_lens = [l for g in traj_lens for l in g]
    flat_num_evictions = [e for g in num_evictions for e in g]
    flat_statuses = [s for g in rollout_statuses for s in g]
    flat_policy_epochs = [r for g in policy_epoch_segments for r in g]
    flat_kv_epochs = [r for g in kv_cache_epoch_segments for r in g]
    joined = [i for i, row in enumerate(flat_policy_epochs) if row]
    joined_rewards = [flat_rewards[i] for i in joined]
    joined_traj_lens = [flat_traj_lens[i] for i in joined]
    joined_num_evictions = [flat_num_evictions[i] for i in joined]
    joined_statuses = [flat_statuses[i] for i in joined]
    per_rollout_policy_epochs = [flat_policy_epochs[i] for i in joined]
    per_rollout_kv_epochs = [flat_kv_epochs[i] for i in joined]
    # Per-rollout staleness (oldest token). Epoch rows are (epoch, token_count) segments;
    # a segment's first/last epoch is its first/last token's epoch.
    rollout_policy_staleness = [current_iteration - r[0].epoch for r in per_rollout_policy_epochs]
    rollout_kv_staleness = [current_iteration - r[0].epoch for r in per_rollout_kv_epochs]
    # Per-rollout staleness (newest token)
    rollout_policy_last_token_staleness = [
        current_iteration - r[-1].epoch for r in per_rollout_policy_epochs
    ]
    rollout_kv_last_token_staleness = [
        current_iteration - r[-1].epoch for r in per_rollout_kv_epochs
    ]
    # Exact token-weighted per-rollout average staleness.
    rollout_policy_avg_staleness = [
        current_iteration
        - sum(s.epoch * s.token_count for s in r) / sum(s.token_count for s in r)
        for r in per_rollout_policy_epochs
    ]
    rollout_kv_avg_staleness = [
        current_iteration
        - sum(s.epoch * s.token_count for s in r) / sum(s.token_count for s in r)
        for r in per_rollout_kv_epochs
    ]
    # Token-weighted within-rollout staleness dispersion.
    rollout_policy_staleness_std = [
        (
            sum(s.token_count * (current_iteration - s.epoch - m) ** 2 for s in r)
            / sum(s.token_count for s in r)
        )
        ** 0.5
        for r, m in zip(per_rollout_policy_epochs, rollout_policy_avg_staleness)
    ]
    rollout_kv_staleness_std = [
        (
            sum(s.token_count * (current_iteration - s.epoch - m) ** 2 for s in r)
            / sum(s.token_count for s in r)
        )
        ** 0.5
        for r, m in zip(per_rollout_kv_epochs, rollout_kv_avg_staleness)
    ]
    # Per-token staleness as (rollout, policy, kv, token_count) rows.
    per_token_staleness_rows = [
        (
            rollout_idx,
            current_iteration - aligned.policy_epoch,
            current_iteration - aligned.kv_cache_epoch,
            aligned.token_count,
        )
        for rollout_idx, (pol_row, kv_row) in enumerate(
            zip(per_rollout_policy_epochs, per_rollout_kv_epochs, strict=True)
        )
        for aligned in merge_epoch_segments(pol_row, kv_row)
    ]

    metrics = {
            'group_means_hist': wandb_writer.plot.histogram(
                group_table, 'group_means', 'Group Means'
            ),
            'group_stds_hist': wandb_writer.plot.histogram(
                group_table, 'group_stds', 'Group STDs'
            ),
            'rewards_hist': wandb_writer.plot.histogram(
                wandb_writer.Table(
                    columns=['reward'], data=[[r] for g in rewards for r in g]
                ),
                'reward', 'All Rewards'
            ),
            'advantages_hist': wandb_writer.plot.histogram(
                wandb_writer.Table(
                    columns=['advantages'], data=[[x] for x in advantages]
                ),
                'advantages', 'Advantages'
            ),
            # Group-level length/turn stats skip groups with all failed rollouts.
            'mean_turn_length': np.mean([np.mean(g) for g in turn_lens if g]),
            'mean_turn_length_std': np.mean([np.std(g) for g in turn_lens if g]),
            'max_turn_length': max(max(g) for g in turn_lens if g),
            'min_turn_length': min(min(g) for g in turn_lens if g),
            'mean_traj_length': np.mean([np.mean(g) for g in traj_lens_real if g]),
            'mean_traj_length_std': np.mean([np.std(g) for g in traj_lens_real if g]),
            'max_traj_length': max(max(g) for g in traj_lens_real if g),
            'min_traj_length': min(min(g) for g in traj_lens_real if g),
            'mean_num_turns': np.mean([np.mean(g) for g in num_turns_real if g]),
            'max_num_turns': max(max(g) for g in num_turns_real if g),
            'min_num_turns': min(min(g) for g in num_turns_real if g),
            'mean_reward': np.mean([np.mean(g) for g in rewards]),
            'valid_mean_reward': np.mean(table_rewards) if table_rewards else 0.0,
            'mean_advantage': np.mean(advantages),
            'nonzero_groups_ratio': np.count_nonzero(advantages)
            / len(advantages),
            **rollout_metrics,
    }

    # Staleness/eviction telemetry: joined rollouts only; skip when nothing joined.
    if joined:
        metrics |= {
            'rollout_table': wandb_writer.Table(
                columns=[
                    'reward', 'traj_length', 'num_evictions',
                    'policy_staleness', 'kv_staleness',
                    'policy_last_token_staleness', 'kv_last_token_staleness',
                    'policy_avg_staleness', 'kv_avg_staleness',
                    'policy_staleness_std', 'kv_staleness_std',
                    'rollout_status',
                ],
                data=list(zip(
                    joined_rewards,
                    joined_traj_lens,
                    joined_num_evictions,
                    rollout_policy_staleness,
                    rollout_kv_staleness,
                    rollout_policy_last_token_staleness,
                    rollout_kv_last_token_staleness,
                    rollout_policy_avg_staleness,
                    rollout_kv_avg_staleness,
                    rollout_policy_staleness_std,
                    rollout_kv_staleness_std,
                    joined_statuses,
                )),
            ),
            # NOTE: rows are not individual tokens, but instead compressed data.
            # The same information is contained, but it takes less space.
            'per_token_table': wandb_writer.Table(
                columns=['rollout', 'policy_staleness', 'kv_staleness', 'token_count'],
                data=per_token_staleness_rows,
            ),
            'mean_policy_staleness': np.mean(rollout_policy_staleness),
            'max_policy_staleness': max(rollout_policy_staleness),
            'min_policy_staleness': min(rollout_policy_staleness),
            'mean_kv_cache_staleness': np.mean(rollout_kv_staleness),
            'max_kv_cache_staleness': max(rollout_kv_staleness),
            'min_kv_cache_staleness': min(rollout_kv_staleness),
            'mean_policy_last_token_staleness': np.mean(rollout_policy_last_token_staleness),
            'max_policy_last_token_staleness': max(rollout_policy_last_token_staleness),
            'min_policy_last_token_staleness': min(rollout_policy_last_token_staleness),
            'mean_kv_cache_last_token_staleness': np.mean(rollout_kv_last_token_staleness),
            'max_kv_cache_last_token_staleness': max(rollout_kv_last_token_staleness),
            'min_kv_cache_last_token_staleness': min(rollout_kv_last_token_staleness),
            'total_eviction_count': sum(joined_num_evictions),
            'max_num_evictions': max(joined_num_evictions),
            'mean_completion_gap': np.mean([current_iteration - s for g in completed_epochs for s in g]),
            'rollout_avg_policy_staleness_hist': wandb_writer.plot.histogram(
                wandb_writer.Table(
                    columns=['staleness'], data=[[s] for s in rollout_policy_avg_staleness]
                ),
                'staleness', 'Per-Rollout Token-Weighted Avg Policy Staleness'
            ),
            'rollout_avg_kv_staleness_hist': wandb_writer.plot.histogram(
                wandb_writer.Table(
                    columns=['staleness'], data=[[s] for s in rollout_kv_avg_staleness]
                ),
                'staleness', 'Per-Rollout Token-Weighted Avg KV Cache Staleness'
            ),
        }



    if example_group:
        if tokenizer is None:
            raise ValueError("If you provide an example group to log, you need to provide a tokenizer too.")
        # Each turn in a trajectory is a cumulative sequence (prompt + all turns so far), so
        # one row per rollout: the final turn already contains the whole conversation.
        metrics['rollouts'] = wandb_writer.Table(
            columns=['Trajectories', 'Tokens', 'Rewards'],
            rows=[
                [
                    tokenizer.detokenize(r.trajectory[-1])
                    if isinstance(r, TokenRollout)
                    else r.trajectory[-1],
                    r.trajectory,
                    r.reward,
                ]
                for r in example_group if r.trajectory
            ],
        )
    return metrics


def _collect_rollout_pipeline_metrics() -> dict:
    """Snapshot pipeline instrumentation into wandb-loggable scalars.

    Reads the RolloutPipeline held by get_rollout_generator: queue sizes, gate state,
    per-stage dwell times, and rate counters, plus per-env group counters.

    Returns:
        Metric name -> value dict; empty when no pipeline exists yet.
    """
    if _ROLLOUT_PIPELINE is None:
        return {}
    pipeline = _ROLLOUT_PIPELINE
    metrics: dict = {}
    gate = pipeline.gate
    metrics.update({
        # Queue sizes and gate held are point-in-time reads.
        "rollout_pipeline_infer_queue_size": pipeline.infer_queue.qsize(),
        "rollout_pipeline_assemble_queue_size": pipeline.assemble_queue.qsize(),
        "rollout_pipeline_output_queue_size": pipeline.output_queue.qsize(),
        "rollout_pipeline_assemble_pending_groups": len(pipeline._assemble_pending),
        "rollout_pipeline_consume_pending_groups": len(pipeline._consume_pending),
        "rollout_pipeline_ready_batches": pipeline.ready_batches,
        "rollout_pipeline_regen_pending_groups": len(pipeline._regen_tasks),
        # Drained records not yet joined: turns of in-flight episodes, plus any record no rollout
        # or evaluation result will ever name (a retried or disconnected call, a judge call).
        "finished_request_ledger_unjoined_records": len(get_rl_runtime_state().request_ledger),
        "rollout_pipeline_gate_capacity": gate.capacity,
        "rollout_pipeline_gate_held": gate.held,
        "rollout_pipeline_gate_utilization": (
            gate.held / gate.capacity if gate.capacity else 0.0
        ),
        # Counters below accumulate since the previous collection.
        "rollout_pipeline_gate_prepare_blocked_seconds": gate.prepare_blocked_seconds,
        "rollout_pipeline_gate_acquire_calls": gate.acquire_calls,
        "rollout_pipeline_gate_release_calls": gate.release_calls,
        "rollout_pipeline_prepared_count": pipeline.prepared_count,
        "rollout_pipeline_inferred_count": pipeline.inferred_count,
        "rollout_pipeline_assembled_count": pipeline.assembled_count,
        "rollout_pipeline_filtered_count": pipeline.filtered_count,
        "rollout_pipeline_refilled_placeholder_groups": pipeline.refilled_placeholder_groups,
        "rollout_pipeline_restored_count": pipeline.restored_count,
        "rollout_pipeline_yielded_count": pipeline.yielded_count,
    })
    # Refilled groups never reach the trainer-side failure accounting,
    # so their members' failure reasons are surfaced here instead.
    for reason, count in sorted(pipeline.refill_failure_reasons.items()):
        key = f"rollout_pipeline_refill_reason_{_safe_metric_key(reason)}_count"
        metrics[_bounded_artifact_key(key)] = count
    for name, samples in (
        ("infer_queue_dwell", pipeline.infer_queue_dwell),
        ("engine_dwell", pipeline.engine_dwell),
        ("assemble_queue_dwell", pipeline.assemble_queue_dwell),
        ("output_queue_dwell", pipeline.output_queue_dwell),
    ):
        if samples:
            arr = np.asarray(samples, dtype=np.float64)
            metrics[f"rollout_pipeline_mean_{name}_s"] = float(arr.mean())
            metrics[f"rollout_pipeline_max_{name}_s"] = float(arr.max())
            metrics[f"rollout_pipeline_p50_{name}_s"] = float(np.percentile(arr, 50))
            metrics[f"rollout_pipeline_p99_{name}_s"] = float(np.percentile(arr, 99))
    # Per-env metrics, in env layout order (the pipeline arrays are env-indexed;
    # weighted env_ids are unique by construction).
    for env_index, allocation in enumerate(pipeline.allocations):
        restored_groups = pipeline.restored_groups_per_env[env_index]
        yielded_groups = pipeline.yielded_groups_per_env[env_index]
        if yielded_groups:
            restored_groups_percentage = 100.0 * restored_groups / yielded_groups
            fresh_groups_percentage = 100.0 - restored_groups_percentage
        else:
            restored_groups_percentage = 0.0
            fresh_groups_percentage = 0.0
        metrics[f"{allocation.env_id}_prepared_groups"] = (
            pipeline.prepared_groups_per_env[env_index]
        )
        metrics[f"{allocation.env_id}_assembled_groups"] = (
            pipeline.assembled_groups_per_env[env_index]
        )
        metrics[f"{allocation.env_id}_restored_groups"] = restored_groups
        metrics[f"{allocation.env_id}_restored_groups_percentage"] = restored_groups_percentage
        metrics[f"{allocation.env_id}_fresh_groups_percentage"] = fresh_groups_percentage
        metrics[f"{allocation.env_id}_yielded_groups"] = yielded_groups
        metrics[f"{allocation.env_id}_agent_groups"] = allocation.num_groups
        # The realized weight: the constant share of each batch the env actually owns.
        metrics[f"{allocation.env_id}_weight"] = (
            allocation.num_groups / pipeline.request.num_groups
        )
    # Reset accumulators; queue sizes and gate held are point-in-time.
    pipeline.infer_queue_dwell = []
    pipeline.engine_dwell = []
    pipeline.assemble_queue_dwell = []
    pipeline.output_queue_dwell = []
    pipeline.prepared_count = 0
    pipeline.inferred_count = 0
    pipeline.assembled_count = 0
    pipeline.dropped_count = 0
    pipeline.filtered_count = 0
    pipeline.refilled_placeholder_groups = 0
    pipeline.refill_failure_reasons = {}
    pipeline.restored_count = 0
    pipeline.yielded_count = 0
    num_envs = len(pipeline.gran_policy.num_groups_per_env)
    pipeline.prepared_groups_per_env = [0] * num_envs
    pipeline.assembled_groups_per_env = [0] * num_envs
    pipeline.restored_groups_per_env = [0] * num_envs
    pipeline.yielded_groups_per_env = [0] * num_envs
    gate.prepare_blocked_seconds = 0.0
    gate.acquire_calls = 0
    gate.release_calls = 0

    return metrics


def maybe_log_training_metrics(
    group_stats: RolloutStats,
    current_iteration: int,
    tokenizer: MegatronTokenizer,
    example_groups: dict[str, list[TokenRollout | Rollout]],
):
    """Log training metrics if writers are available.

    Args:
        group_stats: RolloutStats object to pass to writers.
        current_iteration: Current training iteration.
        tokenizer: Tokenizer to untokenize trajectories for logging.
        example_groups: A dict with values as list of rollouts of one group to log examples of trajectories. Keys are env names.
    """

    wandb_writer = get_wandb_writer()
    tb_writer = get_tensorboard_writer()
    if tb_writer:
        tb_writer.add_scalar('mean_reward', np.mean([np.mean(g) for g in group_stats.rewards]), current_iteration)

    # Pipeline instrumentation lives on rank 0 (the only rank that drives
    # rollout generation), while the wandb writer lives on the last rank.
    # Collect on rank 0 and broadcast so the writer rank can log it. This is
    # a collective, so it must run on every rank before the early return.
    pipeline_metrics = _collect_rollout_pipeline_metrics()
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        payload = [pipeline_metrics]
        dist.broadcast_object_list(payload, src=0)
        pipeline_metrics = payload[0]

    if not wandb_writer:
        return

    # We log these metrics for the aggregated data, no split per env.
    metrics = {
        'min_piold_to_inf_prob': group_stats.min_piold_to_inf_prob,
        'max_piold_to_inf_prob': group_stats.max_piold_to_inf_prob,
        'mean_piold_to_inf_prob': group_stats.mean_piold_to_inf_prob,
        'min_inf_train_prob_abs_diff': group_stats.min_inf_train_prob_abs_diff,
        'max_inf_train_prob_abs_diff': group_stats.max_inf_train_prob_abs_diff,
        'mean_inf_train_prob_abs_diff': group_stats.mean_inf_train_prob_abs_diff,
        'min_inf_prob': group_stats.min_inf_prob,
        'max_inf_prob': group_stats.max_inf_prob,
        'mean_inf_prob': group_stats.mean_inf_prob,
    }

    traj_lens = group_stats.traj_lens
    turn_lens = group_stats.turn_lens
    rewards = group_stats.rewards
    num_turns = group_stats.num_turns
    advantages = group_stats.advantages
    policy_epoch_segments = group_stats.policy_epoch_segments
    kv_cache_epoch_segments = group_stats.kv_cache_epoch_segments
    completed_epochs = group_stats.completed_epochs
    num_evictions = group_stats.num_evictions
    rollout_statuses = group_stats.rollout_statuses
    failure_reasons = group_stats.failure_reasons

    metrics = metrics | prep_wandb_metrics(wandb_writer=wandb_writer,
        traj_lens=traj_lens, turn_lens=turn_lens, rewards=rewards, num_turns=num_turns, advantages=advantages,
        policy_epoch_segments=policy_epoch_segments,
        kv_cache_epoch_segments=kv_cache_epoch_segments, completed_epochs=completed_epochs,
        num_evictions=num_evictions, current_iteration=current_iteration,
        rollout_statuses=rollout_statuses, failure_reasons=failure_reasons)


    env_stats = lambda cont, idx: [cont[i] for i in idx]
    # advantages is flattened with ONE entry per rollout; it is sliced by per-group rollout counts
    group_rollout_counts = [len(g) for g in rewards]

    for env_id in set(group_stats.env_ids):
        env_idx = [i for i, eidx in enumerate(group_stats.env_ids) if eidx == env_id]

        # Advantages are flattened, we need to be more careful with those.
        env_advantages = []
        for i in env_idx:
            st = sum(group_rollout_counts[:i])
            end = st + group_rollout_counts[i]
            env_advantages.extend(advantages[st:end])

        env_metrics = prep_wandb_metrics(wandb_writer=wandb_writer, traj_lens=env_stats(traj_lens, env_idx),
            turn_lens=env_stats(turn_lens, env_idx),
            rewards=env_stats(rewards, env_idx),
            num_turns=env_stats(num_turns, env_idx),
            advantages=env_advantages,
            policy_epoch_segments=env_stats(policy_epoch_segments, env_idx),
            kv_cache_epoch_segments=env_stats(kv_cache_epoch_segments, env_idx),
            completed_epochs=env_stats(completed_epochs, env_idx),
            num_evictions=env_stats(num_evictions, env_idx),
            current_iteration=current_iteration,
            rollout_statuses=env_stats(rollout_statuses, env_idx),
            failure_reasons=env_stats(failure_reasons, env_idx),
            example_group=example_groups[env_id],
            tokenizer=tokenizer,
        )
        for k, v in env_metrics.items():
            # Only table/plot values have a character length limit.
            # Scalar keys are fine.
            full_key = f"{env_id}_{k}"
            if not isinstance(v, (int, float, bool)):
                full_key = _bounded_artifact_key(full_key)
            metrics[full_key] = v

    runtime_state = get_rl_runtime_state()
    inference_collections = runtime_state.inference_ran + runtime_state.inference_skipped
    metrics['rl_inference_ran'] = runtime_state.inference_ran
    metrics['rl_inference_skipped'] = runtime_state.inference_skipped
    metrics['rl_inference_skip_fraction'] = (
        runtime_state.inference_skipped / inference_collections if inference_collections else 0.0
    )

    # Per-pipeline instrumentation (queue sizes, gate state, per-stage
    # timings) and the multi-task work distribution, collected on rank 0
    # and broadcast above.
    metrics.update(pipeline_metrics)

    wandb_writer.log(metrics, step=current_iteration)


PAD_ROW = None
"""Special filler entry to pad rollout turns for logprobs calculation.
Used to equalize per-rank trajectory counts without contributing to the loss."""


def _to_list(x):
    """Normalize a token / mask / logprob sequence (list or 1-D tensor) to a plain list."""
    return x.tolist() if torch.is_tensor(x) else list(x)


def _is_collapsible_rollout(rollout) -> bool:
    """Whether a rollout can be trained as one combined sequence.

    A multi-turn rollout collapses only if each turn's token_ids is an exact token-prefix of
    the next (so the per-turn generated regions are disjoint in the final frame) and the
    per-turn logprob counts match the generated-token counts (so the concatenated inference
    logprobs line up with the union mask).
    Single-turn and raw rollouts are trivially collapsible.
    Non-collapsible rollouts must fall back to one row per turn so that logprobs are not misaligned.
    """
    if not isinstance(rollout, TokenRollout) or len(rollout.trajectory) == 1:
        return True
    turns = [_to_list(t) for t in rollout.trajectory]
    for prev, cur in zip(turns, turns[1:]):
        if len(prev) > len(cur) or cur[: len(prev)] != prev:
            return False
    # Make sure that every turn's logprobs count matches the generated token count exactly.
    # (the final turn may be short by one: the EOD)
    for k, (mask, lps) in enumerate(zip(rollout.generation_mask, rollout.logprobs)):
        short = int(sum(_to_list(mask))) - len(_to_list(lps))
        if short != 0 and not (k == len(rollout.logprobs) - 1 and short == 1):
            return False
    return True


def prepare_trajectories(
    rows: list[TokenRollout | Rollout | None], tokenizer: MegatronTokenizer, seq_length: int, skip_bos_token: bool
):
    """Pad trajectories and extract the generation masks.

    Each (possibly multi-turn) rollout becomes one training row: the last turn's token_ids
    already contain the whole conversation, so we train it once with a multi-region
    generation mask (the union of every turn's generated span) rather than re-encoding the
    prefix once per turn.

    Args:
        rows: one entry per training row: a rollout, or PAD_ROW (None) for inert padding.
        tokenizer: Tokenizer to get the padding token and potentially tokenize.
        seq_length:  Maximum sequence length to pad to.

    Returns:
        Trajectories, their generation masks, and per-row inference logprobs
        (unpadded tensor per real row, None per PAD row).
    """
    # Track counts for each environment ID
    env_id_counts = Counter()

    DEFAULT_PAD_TOKENS = ['<|finetune_right_pad_id|>', '<SPECIAL_999>']

    if tokenizer.library == "huggingface":
        tokenizer : HuggingFaceTokenizer
        if not tokenizer.pad:
            for pad_token in DEFAULT_PAD_TOKENS:
                if pad_token in tokenizer._tokenizer.tokenizer.get_vocab():
                    log_single_rank(
                        logger, logging.INFO, f"Updating tokenizer pad token to {pad_token}"
                    )
                    tokenizer._tokenizer.pad_token = pad_token
                    break
            else:
                raise ValueError("No pad token found in tokenizer vocabulary")
    elif tokenizer.library == "tiktoken":
        assert "<SPECIAL_233>" in tokenizer.vocab, "Pad token is NOT in the tokenizer"
        tokenizer._pad_id = tokenizer.vocab["<SPECIAL_233>"]

    log_single_rank(logger, logging.INFO, f"Tokenizer vocab size: {tokenizer.vocab_size}")
    log_single_rank(
        logger,
        logging.INFO,
        f"Tokenizer PAD: '{tokenizer.detokenize([tokenizer.pad])} ({tokenizer.pad})'",
    )
    log_single_rank(
        logger,
        logging.INFO,
        f"Tokenizer EOD: '{tokenizer.detokenize([tokenizer.eod])} ({tokenizer.eod})'",
    )

    trajs = []
    generation_masks = []
    inference_logprobs = []
    single_turn_rows = []  # for the single-turn-only "one eod" sanity check below
    for row in rows:
        if row is None:
            # PAD_ROW: inert filler so all DP ranks hold the same number of trajectories.
            # All pad tokens, nothing generated, no inference logprobs.
            trajs.append([tokenizer.pad] * seq_length)
            generation_masks.append([False] * seq_length)
            inference_logprobs.append(None)
            single_turn_rows.append(False)
            continue

        if isinstance(row, tuple):
            # Fallback row: one turn of a rollout whose turns are NOT a prefix chain,
            # so it could not be safely collapsed. Train this turn on its own. It is a
            # multi-turn-origin turn, hence exempt from the single-turn end-token check.
            rollout, turn_idx = row
            trajectory = _to_list(rollout.trajectory[turn_idx])
            generation_mask = _to_list(rollout.generation_mask[turn_idx])
            inf_logprobs = _to_list(rollout.logprobs[turn_idx])
            single_turn_rows.append(False)
        elif isinstance(row, TokenRollout):
            # Collapse the (possibly multi-turn) rollout into ONE training sequence. The last
            # turn's token_ids already contain the whole conversation (each turn re-encodes the
            # prior context). The generation mask is the union of every turn's generated span;
            # inference logprobs are the per-turn logprobs concatenated in turn order.
            rollout = row
            trajectory = _to_list(rollout.trajectory[-1])
            generation_mask = [False] * len(trajectory)
            for turn_mask in rollout.generation_mask:
                for pos, generated in enumerate(_to_list(turn_mask)):
                    if generated:
                        generation_mask[pos] = True
            inf_logprobs = [lp for turn in rollout.logprobs for lp in _to_list(turn)]
            single_turn_rows.append(len(rollout.trajectory) == 1)
        else:
            # Raw (non-token) rollout: tokenize the final turn; there is no per-token mask.
            rollout = row
            trajectory = tokenizer.tokenize(rollout.trajectory[-1])
            generation_mask = None
            inf_logprobs = None
            single_turn_rows.append(len(rollout.trajectory) == 1)

        length = len(trajectory)
        assert length <= seq_length, "Rollout too long, how did this happen?"
        # Single-turn completions under seq_length must end in one of the model's end tokens or
        # exactly at their stamped generation cap (enforced upstream in compute_group_stats);
        # multi-turn turns may stop on a tool-call boundary.
        if length < seq_length:
            trajectory.extend([tokenizer.pad] * (seq_length - length))
            if generation_mask:
                generation_mask = generation_mask + [False] * (seq_length - length)
        trajs.append(trajectory)
        generation_masks.append(generation_mask)
        inference_logprobs.append(torch.Tensor(inf_logprobs) if inf_logprobs else None)

        # A non-prefix rollout expands to one tuple row per turn; count the rollout once.
        if not isinstance(row, tuple) or row[1] == 0:
            env_id_counts[rollout.env_id] += 1

    if torch.distributed.is_initialized():
        logger.info(f"[{dist.get_rank()}] Rollout counts:")
        for env_id, count in env_id_counts.items():
            logger.info(f"[{dist.get_rank()}] \t{env_id}: {count}")

    generation_masks = torch.tensor(generation_masks, dtype=torch.bool, device='cpu')
    trajs = torch.tensor(trajs, device='cpu')

    # Some sanity checks regarding the tokenization. Pad units start with the pad
    # token rather than bos, so the bos-equality check only applies to real rows.
    real_rows = torch.tensor(
        [rollout is not None for rollout in rows], dtype=torch.bool
    )
    if not skip_bos_token:
        assert (
            tokenizer.bos is None or (trajs[real_rows][:, 0] == tokenizer.bos).all()
        ), "First token should be bos"
    else:
        assert (
            tokenizer.bos is None or (trajs[:, 0] != tokenizer.bos).all()
        ), "First token should not be bos"
    assert (
        tokenizer.bos is None or (trajs[:, 1] != tokenizer.bos).all()
    ), "Second token should not be bos"
    # A multi-turn row legitimately contains one eod per turn (each turn can end on eod),
    # so the "single eod" sanity check only applies to single-turn rows.
    single_turn = torch.tensor(single_turn_rows, dtype=torch.bool)
    assert (
        (trajs[single_turn] * generation_masks[single_turn].int() == tokenizer.eod).sum(axis=1)
        <= 1
    ).all(), "Only one eod per trajectory in single-turn generated tokens."
    # TODO(rkirby):
    # We should avoid the tokenizer pad token being the same as the eod token for proper loss masking,
    # But now the deepseek tokenizer has the pad token set to eod, we need to handle this.
    # assert (tokenizer.pad != tokenizer.eod), "Pad and eod should be different"
    return trajs, generation_masks, inference_logprobs


def logprobs_forward_step(data_iterator, model, is_correction, packing_context=None):
    # Avoid self.training checks which will trigger cudagraph capture; this path reuses
    # the forward pass from training after it has been captured on the 1st iteration.
    model.eval()

    if packing_context is not None:
        # When using sequence packing, the data iterator returns a tuple with a single element, the bin index.
        bin_tensor = next(data_iterator)[0]
        #TODO(jalbericiola): change for named tuple
        (b_trajs, _, _, _, b_posids, _, _, _, _, _, b_packed_seq_params) = (
            load_packed_data_by_index(bin_tensor.item(), packing_context, is_correction)
        )
    else:
        b_trajs, b_posids = next(data_iterator)
        b_packed_seq_params = None

    logprobs = (
        get_logprobs(
            model,
            b_trajs.cuda(),
            b_posids.cuda(),
            no_grad=True,
            sequence_packing=packing_context is not None,
            packed_seq_params=b_packed_seq_params,
        ),
        None,
    )
    model.train()
    return logprobs


def compute_logprobs_batch(
    model,
    data_loader,
    forward_backward_func,
    packing_context,
    trajs_batch_size, # n_bins for seq packing, and batch_size for non seq packing
    seq_length,
    logprobs_batch_size,
    dtype,
    pp_group,
    is_correction,
    collect_non_loss_data=False,
):
    """Compute logprobs for all batches in the data loader."""
    logprobs_list = []
    data_iterator = iter(data_loader)
    for i in range(len(data_loader)):
        output_tensor = forward_backward_func(
            forward_step_func=partial(logprobs_forward_step, is_correction=is_correction, packing_context=packing_context),
            data_iterator=data_iterator,
            model=model,
            num_microbatches=1,
            seq_length=seq_length,
            micro_batch_size=logprobs_batch_size,
            forward_only=True,
            adjust_tensor_shapes_fn=None,
            collect_non_loss_data=collect_non_loss_data,
        )
        if is_pp_last_stage(pp_group):
            logprobs_list.append(output_tensor[0].detach())

    if is_pp_last_stage(pp_group):
        logprobs = torch.concat(logprobs_list, dim=0)
        assert logprobs.dtype == dtype
    else:
        logprobs = torch.empty(
            trajs_batch_size,
            seq_length-1,
            dtype=dtype,
            device=torch.cuda.current_device(),
        )

    # Only PP>1 needs a broadcast from the last stage; for PP=1 the output is already local.
    if get_pg_size(pp_group) > 1:
        dist.broadcast(logprobs, src=get_pp_last_rank(pp_group), group=pp_group)
    return logprobs.cpu()


def prepare_data_for_update(
    model: list[LanguageModule],
    ref_state_dict: Dict[str, Any],
    rollouts: GroupedRollouts,
    tokenizer: MegatronTokenizer,
    sequence_packing: bool,
    is_correction: bool,
) -> tuple[RerunDataIterator, RolloutStats, dict]:
    """Extract data for the update from raw rollouts.

    Args:
        model: Current policy as the zero-eth element.
        ref_state_dict: Reference policy state dict.
        rollouts: Rollouts to extract the data from.
        tokenizer: Tokenizer to pad/tokenize data.
        sequence_packing: Use sequence packing if True.
        is_correction: Prepare data for IS correction if True.

    Returns:
        Tuple of (cycled iterator over dataset batches, group stats, example groups per env).
    """
    args = get_args()
    cfg = get_run_config()
    nvtx_range = get_nvtx_range()
    runtime_state = get_rl_runtime_state()

    if args.cuda_graph_impl != "none" and not cfg.rl.rl_training_cuda_graphs:
        lang_module = (
            model[0].module.module if hasattr(model[0].module, "module") else model[0].module
        )
        toggle_cuda_graphs(lang_module, "none")

    model = model[0]
    dtype = torch.bfloat16 if args.bf16 else (torch.float16 if args.fp16 else torch.float32)

    with nvtx_range("rl/prepare-data-for-update", time=True):
        with nvtx_range("rl/compute-group-stats", time=True):
            group_stats = compute_group_stats(
                rollouts, tokenizer, cfg.model.transformer.max_seq_length_per_sample
            )

        # Now split the rollouts across the data parallel ranks for training
        # This needs to be done at this point because we are about to calculate logprobs
        # Note :- For EP, do not use the expert data parallel group here. Always
        # use the regular data parallel group.

        # Get example group per environment to log their rollouts.
        example_groups = {}
        for g in rollouts:
            if g[0].env_id not in example_groups:
                example_groups[g[0].env_id] = g

        # Let's expand rollouts getting rid of the groups.
        # We need this to correctly split the rollouts across dp groups.
        # And we do not actually need them grouped in anything below anyways.
        rollouts = [r for g in rollouts for r in g]

        # We might sample more than we consume in one step.
        samples_ratio_per_step = cfg.train.global_batch_size / cfg.rl.grpo_samples_per_iteration
        assert samples_ratio_per_step <= 1, "You cannot use more data than you sampled."

        # Build training rows. A rollout collapses to one combined row when its turns form a
        # prefix chain (the common case: each turn re-encodes the prior conversation); if not,
        # it falls back to one row per turn so logprobs are never misaligned. group_stats.advantages
        # has one entry per rollout (group-major, matching `rollouts`); expand it to one per row.
        rows = []
        row_advantages = []
        for rollout, adv in zip(rollouts, group_stats.advantages):
            if not rollout.trajectory:
                # Zero-turn placeholder (failed episode): nothing to train.
                continue
            if _is_collapsible_rollout(rollout):
                rows.append(rollout)
                row_advantages.append(adv)
            else:
                rows.extend((rollout, turn_idx) for turn_idx in range(len(rollout.trajectory)))
                row_advantages.extend(adv for _ in range(len(rollout.trajectory)))
        if not rows:
            raise RuntimeError("prepare_data_for_update: 0 usable rollouts; all groups were empty.")
        # TODO(vitalyk): why do we need global_advantages here? go inside packing
        advantages = global_advantages = torch.tensor(row_advantages, dtype=dtype).cuda()

        data_parallel_world_size = mpu.get_data_parallel_world_size()
        # The rollout count is data-dependent (oversampling, group filtering), so it need not
        # divide evenly across ranks and microbatches. Pad to the next multiple of
        # (DP size * micro_batch_size) with inert rows (zero advantage, no loss contribution).
        pad_to_multiple = data_parallel_world_size * cfg.train.micro_batch_size
        if pad_n := -len(rows) % pad_to_multiple:
            rows = rows + [PAD_ROW] * pad_n
            advantages = global_advantages = torch.cat(
                [advantages, torch.zeros(pad_n, dtype=advantages.dtype, device=advantages.device)]
            )
        total_rows = len(rows)

        has_inference_logprobs = any(isinstance(row, (tuple, TokenRollout)) for row in rows)

        if data_parallel_world_size > 0:
            data_split_size = len(rows) // data_parallel_world_size
            data_split_range = (
                mpu.get_data_parallel_rank() * data_split_size,
                (mpu.get_data_parallel_rank() + 1) * data_split_size,
            )
            rows = rows[data_split_range[0] : data_split_range[1]]
            advantages = advantages[data_split_range[0] : data_split_range[1]]
            # First we calculate them on a global level and then we split and recalculate on a local level.
            # Sequence packing and reporting needs it global but non-packing wants it local.

        with nvtx_range("rl/prepare-trajectories", time=True):
            trajs, generation_masks, inference_logprobs = prepare_trajectories(
                rows, tokenizer, cfg.model.transformer.max_seq_length_per_sample, cfg.rl.rl_skip_bos_token,
            )
        if not has_inference_logprobs:
            inference_logprobs = None
        elif sequence_packing:
            # Pad each row to seq_length and stack; an all-PAD (all-None) local slice becomes an
            # all-zero [num_rows, seq_length] tensor so this rank still joins the all_gather.
            inference_logprobs = _pad_nonnull_with_zeros(inference_logprobs, cfg.model.transformer.max_seq_length_per_sample)

        packing_context = None
        # Build trajectories based on sequence packing or standard processing
        if sequence_packing:
            with nvtx_range("rl/sequence-packing", time=True):
                runtime_state.packing_context = packing_context = pack_all_trajectories(
                    trajs,
                    generation_masks,
                    inference_logprobs,
                    global_advantages,
                    cfg.model.transformer.max_seq_length_per_sample,
                    cfg.rl.rl_sequence_packing_max_sequences_per_bin,
                    cfg.rl.rl_sequence_packing_algo
                    )

                compute_trajs = packing_context.packed_trajs
                compute_position_ids = packing_context.packed_position_ids
                # Use batch_size=1 for packed computation to enable proper attention masking
                # via PackedSeqParams (TE needs cu_seqlens per bin)
                dataset = TensorDataset(torch.arange(len(compute_trajs)))
                data_loader = DataLoader(dataset, batch_size=1)
                logprobs_batch_size = 1
        else:
            # Compute the loss mask and position ids for the original data (we'll need them later).
            # No dense attention mask: the forward pass masks via PackedSeqParams (see
            # get_logprobs), even when sequence packing is disabled.
            with nvtx_range("rl/get-ltor-masks", time=True):
                _, original_loss_mask, original_position_ids = get_ltor_masks_and_position_ids(
                    trajs,
                    tokenizer.eod,
                    tokenizer.pad,
                    args.reset_position_ids,
                    reset_attention_mask=False,
                    eod_mask_loss=False,
                    pad_mask_loss=True,
                    create_attention_mask=False,
                )
                original_loss_mask[~generation_masks] = 0.0
                compute_trajs = trajs
                compute_position_ids = original_position_ids
                data_loader = DataLoader(
                    TensorDataset(compute_trajs, compute_position_ids),
                    batch_size=cfg.train.micro_batch_size,
                )
                logprobs_batch_size = cfg.train.micro_batch_size


        with torch.no_grad(), nvtx_range("rl/compute-logprobs", time=True):
            # Before we can update the model, we need to get the logprobs for the \pi_{old} model.

            forward_backward_func = get_forward_backward_func()
            if args.cuda_graph_impl == "full_iteration":
                forward_backward_func = FullCudaGraphWrapper(
                    forward_backward_func,
                    cuda_graph_warmup_steps=args.cuda_graph_warmup_steps,
                    use_single_mempool=args.cuda_graph_use_single_mempool,
                )

            if is_batch_invariant_mode_enabled():
                dtype = torch.float32
            else:
                dtype = (
                    torch.bfloat16 if args.bf16 else (torch.float16 if args.fp16 else torch.float32)
                )

            pg_collection = get_attr_wrapped_model(model, "pg_collection")
            pp_group = pg_collection.pp

            with torch.no_grad(), nvtx_range("rl/compute-old-logprobs", time=True):
                old_logprobs = compute_logprobs_batch(
                    model=model,
                    data_loader=data_loader,
                    forward_backward_func=forward_backward_func,
                    packing_context=packing_context,
                    trajs_batch_size=len(compute_trajs),
                    seq_length=cfg.model.transformer.max_seq_length_per_sample,
                    logprobs_batch_size=logprobs_batch_size,
                    dtype=dtype,
                    pp_group=pp_group,
                    is_correction=cfg.rl.rl_inference_logprobs_is_correction,
                )

            with torch.no_grad(), nvtx_range("rl/compute-ref-logprobs", time=True):
                cur_st_dict = {
                    k: (v.detach().clone() if v is not None else v)
                    for k, v in model.state_dict().items()
                }
                model.load_state_dict(ref_state_dict)
                ref_logprobs = compute_logprobs_batch(
                    model=model,
                    data_loader=data_loader,
                    forward_backward_func=forward_backward_func,
                    packing_context=packing_context,
                    trajs_batch_size=len(compute_trajs),
                    seq_length=cfg.model.transformer.max_seq_length_per_sample,
                    logprobs_batch_size=logprobs_batch_size,
                    dtype=dtype,
                    pp_group=pp_group,
                    is_correction=cfg.rl.rl_inference_logprobs_is_correction,
                )

                # logprobs are [b, seq, h] now.
                model.load_state_dict(cur_st_dict)
                del cur_st_dict

                with nvtx_range("rl/synchronize-cuda-and-collect-garbage", time=True):
                    torch.cuda.synchronize()
                    gc.collect()
                    torch.cuda.empty_cache()


        if sequence_packing:
            with nvtx_range("rl/pack-logprobs", time=True):
                # Store logprobs on gpu in packing context
                # Since PackingContext is a dataclass, we add these as new attributes
                packing_context.old_logprobs = old_logprobs.cuda()
                packing_context.ref_logprobs = ref_logprobs.cuda()

                if inference_logprobs is not None:
                    # Pack the inference logprobs using the helper function
                    # We do this for logging purposes even if is_correction is disabled
                    packed_inference_logprobs, packed_inference_filled_mask = (
                        pack_inference_logprobs(
                            inference_logprobs=packing_context.original_inference_logprobs,
                            packing_info=packing_context.packing_info,
                            generation_masks=packing_context.original_generation_masks,
                            bin_size=cfg.model.transformer.max_seq_length_per_sample,
                        )
                    )

                    # Compute statistics for logging using packed data
                    compute_packed_inference_logprobs_stats(
                        old_logprobs=old_logprobs,
                        packed_inference_logprobs=packed_inference_logprobs,
                        packed_loss_mask=packing_context.packed_loss_mask,
                        group_stats=group_stats,
                        filled_mask=packed_inference_filled_mask,
                    )


                    # Store packed inference logprobs in packing context
                    packing_context.packed_inference_logprobs = packed_inference_logprobs.cuda()
            with nvtx_range("rl/create-dataloader", time=True):
                # @vitalyk: This function also reconfigures the data loader to count the
                # global_batch_size in the bins frame of reference.
                # I think it will be a better design if we split the data loader creating and logic
                # that reconfigures the microbatch calculator.

                update_microbatch_calculator(
                    samples_ratio_per_step=samples_ratio_per_step,
                    num_bins_this_rank = len(packing_context.packed_trajs),
                    bin_seq_indices = packing_context.packing_info.bin_seq_indices,
                    global_batch_size=cfg.train.global_batch_size,
                    micro_batch_size=cfg.train.micro_batch_size,
                    decrease_batch_size_if_needed=cfg.train.decrease_batch_size_if_needed,
               )
                loader = get_microbatch_dataloader(len(packing_context.packed_trajs), cfg.train.micro_batch_size)
        else:
            with nvtx_range("rl/align-inference-logprobs", time=True):
                if inference_logprobs is not None:
                    inference_logprobs = align_unpacked_inference_logprobs(
                        inference_logprobs=inference_logprobs,
                        old_logprobs_for_data=old_logprobs,
                        generation_masks=generation_masks,
                        group_stats=group_stats,
                    )
                    # We run the above to fill in the inference/train side mismatch stats.
                    # We do the above for logging purposes.
                    # Nullify logprobs if not used in IS correction,
                    if not cfg.rl.rl_inference_logprobs_is_correction:
                        inference_logprobs = None
            with nvtx_range("rl/create-dataloader", time=True):
                # Because of multiturn, our batch sizes for non-sequence packed trajectories are not fixed anymore.
                # As in sequence packing above, we need to reconfigure it too.
                runtime_state.packing_context = None

                reconfigure_num_microbatches_calculator(
                    rank=torch.distributed.get_rank() if torch.distributed.is_initialized() else 0,
                    global_batch_size=math.ceil(samples_ratio_per_step*total_rows),
                    micro_batch_size=cfg.train.micro_batch_size,
                    decrease_batch_size_if_needed=cfg.train.decrease_batch_size_if_needed,
                    data_parallel_size=mpu.get_data_parallel_world_size(),
                )

                dataset_tensors = [
                    compute_trajs,
                    advantages,
                    old_logprobs,
                    original_loss_mask,
                    original_position_ids,
                    ref_logprobs,
                ]
                if is_correction and inference_logprobs is not None:
                    dataset_tensors.append(inference_logprobs)
                else:
                    dataset_tensors.append(torch.zeros_like(old_logprobs))
                data = TensorDataset(*dataset_tensors)
                loader = DataLoader(data, batch_size=cfg.train.micro_batch_size)

    return RerunDataIterator(itertools.cycle(loader)), group_stats, example_groups


def get_grpo_data_iterator(
    model: LanguageModule,
    inference_model: LanguageModule | None,
    optimizer: MegatronOptimizer,
    iteration: int,
    ref_state_dict: Dict[str, torch.Tensor],
    grpo_iterations: int,
    grpo_prompts_per_step: int,
    grpo_group_size: int,
    global_batch_size: int,
    sequence_packing: bool,
    is_correction: bool,
    buffered_rollouts: RerunDataIterator | None = None,
    optimizer_is_on_cpu: bool = False,
) -> RerunDataIterator:
    """
    Get the data iterator for GRPO training.

    Depending on the sampling parameters either performs data collections or returns
    the buffered_rollouts as is.

    Args:
        model: The language model
        optimizer: The Megatron optimizer
        iteration: Current training iteration
        ref_state_dict: Reference model state dict for GRPO
        grpo_iterations: How many steps we reuse the sampled data for.
        grpo_prompts_per_step: How many prompts we sample per data collection.
        grpo_group_size: How many samples we do per prompt.
        global_batch_size: Global batch size.
        sequence_packing: Use sequence packing if True.
        is_correction: Use IS correction if True.
        buffered_rollouts: Previously collected rollouts (if any)
        optimizer_is_on_cpu: If True, the optimizer is offloaded to CPU during inference.

    Returns:
        RerunDataIterator for the current training step
    """
    runtime_state = get_rl_runtime_state()
    tokenizer = get_tokenizer()

    # We collect new rollouts when we've gone over the collected data 'grpo_iterations' times.
    global_batches_per_collection = (grpo_prompts_per_step * grpo_group_size) // global_batch_size
    if (
        buffered_rollouts is None or
        iteration == runtime_state.last_collection_iteration +
        (grpo_iterations * global_batches_per_collection)
    ):

        run_inference = not can_skip_inference()
        if run_inference:
            runtime_state.inference_ran += 1
        else:
            runtime_state.inference_skipped += 1
        rollouts = get_environment_rollouts(
            model, inference_model, optimizer, grpo_prompts_per_step, grpo_group_size,
            run_inference=run_inference,
        )
        buffered_rollouts, group_stats, example_groups = prepare_data_for_update(
            model=model,
            ref_state_dict=ref_state_dict,
            rollouts=rollouts,
            tokenizer=tokenizer,
            sequence_packing=sequence_packing,
            is_correction=is_correction,
        )
        # The optimizer is offloaded inside colocated_inference,
        # so there is nothing to restore when the inference context switch was skipped.
        if optimizer_is_on_cpu and run_inference:
            nvtx_range = get_nvtx_range()
            with nvtx_range("rl/restore-optimizer-after-inference", time=True):
                with nvtx_range("rl/restore/grad-buffers", time=True):
                    model[0].restore_grad_buffers()
                with nvtx_range("rl/restore/optimizer-state", time=True):
                    optimizer.restore_from_cpu()
        runtime_state.group_stats = group_stats
        runtime_state.example_groups = example_groups
        runtime_state.reset_iteration_counters(iteration)

    maybe_log_training_metrics(
        group_stats=runtime_state.group_stats,
        current_iteration=iteration,
        tokenizer=tokenizer,
        example_groups=runtime_state.example_groups,
    )

    return buffered_rollouts


def evaluate_and_print_results_rl(
    model: list[LanguageModule],
    optimizer: MegatronOptimizer,
    iteration: int,
    write_to_tensorboard: bool = True,
    training_model: Optional[list[LanguageModule]] = None,
):
    """Helper function to evaluate and dump results on screen.

    Args:
        model: Model to evaluate with (may be separate inference model).
        iteration: Current training iteration.
        write_to_tensorboard: Dumpt stuff to tensorboard or not.
        training_model: Training model (if separate from inference model). Used to offload
            grad buffers and restore to train mode. If None, uses model parameter.
    """
    args = get_args()
    cfg = get_run_config()
    train_state = get_train_state()

    # TODO(vitalyk): I do not track eval loss as in training. We probably should.
    # megatron-lm uses forward_step_func to do the above.

    # Use context manager to temporarily disable sequence parallelism for evaluation

    with torch.no_grad():
        with megatron_rl_inference_mode(
            model,
            optimizer,
            args.cuda_graph_impl,
            cfg.rl.rl_offload_optimizer_during_inference,
            training_model,
        ) as inference_interface:

            loop = get_asyncio_loop()

            rank = torch.distributed.get_rank()
            if rank == 0:
                logger.info("Collecting evaluation results...")
                agent = get_agent(cfg.rl.langrl_env_config)
                request = EvaluationRequest(
                    inference_interface=inference_interface,
                    num_prompts=cfg.rl.rl_prompts_per_eval,
                    validation=True,
                    rank_info=None,
                    generation_args={
                        'temperature': cfg.rl.rl_default_temperature,
                        'max_tokens': cfg.model.transformer.max_seq_length_per_sample,
                        'top_p': cfg.rl.rl_default_top_p,
                        'top_k': cfg.rl.rl_default_top_k,
                    },
                )
                with get_nvtx_range()("rl/run-evaluation", time=True):
                    evaluation_responses = loop.run_until_complete(agent.run_evaluation(request))
                    if not isinstance(evaluation_responses, list):
                        evaluation_responses = [evaluation_responses]
                eval_completion_ids = [
                    completion_id
                    for response in evaluation_responses
                    for result in response.results
                    for completion_id in result.completion_ids
                ]
            else:
                evaluation_responses = None
                eval_completion_ids = []

        # Evaluation requests are ledgered like any other; nothing joins them, so rank 0 pops
        # their records right away. Training stragglers that finished during the evaluation stay.
        runtime_state = get_rl_runtime_state()
        runtime_state.request_ledger.update(inference_interface.merge_global_request_ledgers())
        retire, forget = settle_request_ledger(
            runtime_state.request_ledger, [], eval_completion_ids
        )
        bank = get_rollout_bank()
        if bank is not None:
            bank.retire_records(retire)
        inference_interface.forget_held_prefixes(forget)

        dp_eval_results: list[None | list[EvaluationResponse]] = [
            None for _ in range(args.world_size)
        ]
        dist.gather_object(
            evaluation_responses,
            dp_eval_results if dist.get_rank() == (args.world_size - 1) else None,
            dst=args.world_size - 1,
        )

        if dist.get_rank() == args.world_size - 1:
            dp_eval_results = [x for x in dp_eval_results if x is not None]
            # TODO(rkirby): maybe factor this out into a function?
            eval_metrics = defaultdict(list)
            for responses in dp_eval_results:
                for response in responses:
                    if response is None:
                        continue
                    for k, v in response.metrics().items():
                        eval_metrics[f"{response.env_id}_eval_mean_{k}"].extend(v)
                    for result in response.results:
                        if isinstance(result, RewardEvaluationResult):
                            try:
                                lang_rl_log(
                                    f"Evaluation: [{response.env_id}] [{result.reward}] {result.prompt} {result.response}"
                                )
                            except Exception as e:
                                lang_rl_log(f"Error: {e}")
                                lang_rl_log(f"Result: {result}")
            logger.info(
                "Collected metrics:"
                + "".join([f"\n\t{k} count: {len(v)}" for k, v in eval_metrics.items()])
            )
            eval_metrics = {k: np.mean(v) for k, v in eval_metrics.items()}
            if write_to_tensorboard:
                tb_writer = get_tensorboard_writer()
                if tb_writer:
                    for k, v in eval_metrics.items():
                        tb_writer.add_scalar(k, v, iteration)
            wandb_writer = get_wandb_writer()
            if wandb_writer:
                if train_state.do_train:
                    wandb_writer.log(eval_metrics, step=iteration)
                else:
                    # Without a training loop the eval may target an arbitrary (older) checkpoint,
                    # breaking wandb step monotonicity.
                    wandb_writer.define_metric('eval_only/*', step_metric='eval_checkpoint_iter')
                    wandb_writer.log(
                        {
                            'eval_checkpoint_iter': iteration,
                            **{f'eval_only/{k}': v for k, v in eval_metrics.items()},
                        }
                    )
            logger.info(
                "Evaluation results:"
                + "".join([f"\n\t{k}: {v:0.4f}" for k, v in eval_metrics.items()])
            )
            if lang_rl_log_dir:
                with open(
                    lang_rl_log_dir
                    + f'/eval_rank{rank}_iteration{iteration}_'
                    + f'{Path(cfg.rl.langrl_env_config).stem}.json',
                    'w',
                ) as f:
                    json.dump([[r.model_dump() for r in group] for group in dp_eval_results], f)


def next_rollout_iterator(
    iteration: int,
    current_iterator: Any,
    *,
    model: list,
    inference_model: Optional[list],
    optimizer: Any,
    ref_state_dict: Optional[dict],
    rl_config: Any,
    train_config: Any,
) -> Any:
    """The rollout iterator for this iteration, rebuilt on the GRPO schedule."""
    assert model is not None, "RLSetupCallback has not run; pass it in pretrain(callbacks=...)"
    if optimizer is None:
        # Release stale CUDA cached memory before inference.
        torch.cuda.empty_cache()
    with torch.no_grad():
        return get_grpo_data_iterator(
            model,
            inference_model,
            optimizer,
            iteration,
            ref_state_dict,
            grpo_iterations=rl_config.grpo_iterations,
            grpo_prompts_per_step=rl_config.grpo_prompts_per_step,
            grpo_group_size=rl_config.grpo_group_size,
            global_batch_size=train_config.global_batch_size,
            sequence_packing=rl_config.rl_use_sequence_packing,
            buffered_rollouts=current_iterator,
            is_correction=rl_config.rl_inference_logprobs_is_correction,
            optimizer_is_on_cpu=rl_config.rl_offload_optimizer_during_inference,
        )


def evaluate_rollouts(
    *,
    model: list,
    inference_model: Optional[list],
    optimizer: Any,
    prefix: str,
    iteration: int,
    verbose: bool,
    write_to_tensorboard: bool,
) -> None:
    """Run the RL evaluation rollouts, on the separate inference model when there is one."""
    assert model is not None, "RLSetupCallback has not run; pass it in pretrain(callbacks=...)"
    eval_model, training_model = model, None
    if inference_model is not None:
        # Swap the training weights onto the inference model first.
        inf_core = unwrap_model(inference_model[0])
        _maybe_prefetch_separate_inference_model_weights(inf_core, to_cpu=False)
        refit_inference_model(model, inference_model, get_args())
        eval_model, training_model = inference_model, model
    evaluate_and_print_results_rl(
        eval_model,
        optimizer,
        iteration,
        write_to_tensorboard=write_to_tensorboard,
        training_model=training_model,
    )


def calculate_grpo_loss(
    current_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    clamp_eps_lower: float,
    clamp_eps_upper: float,
    kl_beta: float,
    entropy_weight: float,
    inference_logprobs: torch.Tensor | None = None,
    is_truncation_coef: float | None = None,
    seq_starts: list | None = None,
    seq_lengths: list | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Get GRPO loss, the kl term of the loss and the pi/pi_{old} ratios.

    Args:
        current_logprobs: pi logprobs, [batch, seq] for unpacked or [1, bin_size] for packed.
        old_logprobs: pi_{old} logprobs, [batch, seq] for unpacked or [1, bin_size] for packed.
        ref_logprobs: pi_{ref} logprobs, [batch, seq] for unpacked or [1, bin_size] for packed.
        advantages: advantages tensor, [batch,] for unpacked or [num_sequences_in_bin,] for packed.
        clamp_eps_lower: eps to clamp ratios from below.
        clamp_eps_upper: eps to clamp ratios from above, if vanilla GRPO, this should be equal to clamp_eps_lower.
        kl_beta: weight for the KL penalty term measuring the distance between pi and pi_{ref}.
        entropy_weight: weight for the entropy term.
        inference_logprobs: pi_{old} logprobs calculated by the inference engine.
            If not None, importance sampling correction will be applied.
        is_truncation_coef: importance sampling truncation coefficient. Will be applied if it is not None and inference_logprobs are present.
        seq_starts: (optional) For packed sequences: start positions of each sequence in the bin.
        seq_lengths: (optional) For packed sequences: original lengths of each sequence.

    Returns:
        total per-token GRPO loss [batch, seq] or [1, bin_size],
        kl_term of the loss [batch, seq] or [1, bin_size],
        pi/pi_{old} ratios [batch, seq] or [1, bin_size],
        entropy_term of the loss [batch, seq] or [1, bin_size],
        truncated_from_above [batch, seq] or [1, bin_size] (whether we clamped the ratios or not),
        truncated_from_below [batch, seq] or [1, bin_size] (whether we clamped the ratios or not).
    """
    # Ensure shapes match before computation
    if current_logprobs.shape != old_logprobs.shape:
        log_single_rank(
            logger,
            logging.WARNING,
            f"WARNING: Shape mismatch - current_logprobs: {current_logprobs.shape}, old_logprobs: {old_logprobs.shape}",
        )

    ratios = (current_logprobs - old_logprobs).exp()
    clamped_ratios = ratios.clamp(1 - clamp_eps_lower, 1 + clamp_eps_upper)
    truncated_from_above = torch.gt(ratios, 1 + clamp_eps_upper)
    truncated_from_below = torch.lt(ratios, 1 - clamp_eps_lower)

    # Handle advantages based on whether this is packed or unpacked
    if seq_starts is not None and seq_lengths is not None:
        # Packed sequences: map each sequence's advantage to its tokens
        bin_size = current_logprobs.shape[1]
        packed_advantages = torch.zeros(
            (1, bin_size), device=current_logprobs.device, dtype=current_logprobs.dtype
        )

        for seq_idx, (start, seq_len) in enumerate(zip(seq_starts, seq_lengths)):
            # Logprobs are 1 token shorter than sequences
            end = min(start + seq_len - 1, bin_size)
            if end > start:
                packed_advantages[0, start:end] = advantages[seq_idx].item()

        advantages = packed_advantages
    else:
        # Unpacked sequences: broadcast single advantage per sequence
        # Reshape to [batch, 1] to match logprobs shape [batch, seq]
        advantages = advantages.view(-1, 1)

    ref_diff = ref_logprobs - current_logprobs
    kl_term = ref_diff.exp() - ref_diff - 1
    entropy_term = -current_logprobs.exp() * current_logprobs

    is_weights = torch.tensor(1.0, dtype=old_logprobs.dtype).to(old_logprobs.device)
    if inference_logprobs is not None:
        is_weights = (old_logprobs - inference_logprobs).exp()
        if is_truncation_coef is not None:
            is_weights = torch.min(
                is_weights,
                torch.tensor(is_truncation_coef, dtype=old_logprobs.dtype).to(old_logprobs.device),
            )

    loss = (
        -is_weights * torch.min(ratios * advantages, clamped_ratios * advantages)
        + kl_beta * kl_term
        - entropy_weight * entropy_term
    )

    return loss, kl_term, ratios, entropy_term, truncated_from_above, truncated_from_below


@contextmanager
def megatron_rl_inference_mode(
    model: list[LanguageModule],
    optimizer: MegatronOptimizer,
    cuda_graph_impl: str,
    offload_optimizer_during_inference: bool,
    training_model: Optional[list[LanguageModule]] = None,
):
    """Manage the model inference context when collecting rollouts.

    Args:
        model: model to prepare for inference (may be separate inference model).
        optimizer: optimizer used to train the model.
        cuda_graph_impl: which cuda graph implementation to use.
        offload_optimizer_during_inference: move optimizer to cpu during inference or not.
        training_model: training model (if separate from inference model). Used to offload
            grad buffers and restore to train mode. If None, uses model parameter.

    Yields:
        None: this context manager does not return a value.

    """
    args = get_args()
    cfg = get_run_config()
    train_state = get_train_state()
    loop = get_asyncio_loop()
    nvtx_range = get_nvtx_range()

    logger.debug(f"[{dist.get_rank()}] Entering inference mode")

    # Use local CUDA graphs during rollout inference. An empty module list preserves
    # full-layer capture when the configured inference scope is layer.
    set_model_config_attribute(model[0], "cuda_graph_modules", [])
    set_model_config_attribute(model[0], "cuda_graph_impl", "local")
    set_model_config_attribute(
        model[0], "inference_cuda_graph_scope", args.inference_cuda_graph_scope
    )

    # If we get a lower precision wrapper, we go one object deeper.
    lang_module = model[0].module.module if hasattr(model[0].module, "module") else model[0].module
    training_lang_module = (
        unwrap_model(training_model[0]) if training_model is not None else lang_module
    )

    # Switch MoE layers to full CUDA graph capture for inference
    if cfg.rl.rl_training_cuda_graphs and args.num_experts is not None:
        transition_moe_cudagraphs(lang_module, 'full')

    lang_module.eval()
    # If this is a separate RL inference model with offloading enabled, ensure weights are on GPU
    # before any CUDA-graph capture/replay or inference. This is a no-op if already on GPU.
    model_core = unwrap_model(model[0])
    with nvtx_range("rl/prefetch-weights-to-gpu", time=True):
        _maybe_prefetch_separate_inference_model_weights(model_core, to_cpu=False)
    if training_model is None and optimizer is not None:
        # Complete parameter sync before inference bypasses training forward hooks.
        with torch.no_grad(), nvtx_range("rl/synchronize-inference-parameters", time=True):
            optimizer.prepare_model_params_for_param_sync()
            for model_chunk in model:
                # Non-overlapped gathers already completed in optimizer.step().
                if (
                    isinstance(model_chunk, DistributedDataParallel)
                    and model_chunk.ddp_config.overlap_param_gather
                ):
                    model_chunk.start_param_sync(force_sync=True)

    rotary_modules = (
        getattr(lang_module, "rotary_pos_emb", None),
        getattr(training_lang_module, "rotary_pos_emb", None),
    )
    # Release ordinary embeddings while retaining constants used by live CUDA graphs.
    for rotary_module in rotary_modules:
        if isinstance(rotary_module, RotaryEmbedding):
            rotary_module.clear_cache()

    with torch.no_grad():

        if offload_optimizer_during_inference:
            with nvtx_range("rl/offload-optimizer-before-inference", time=True):
                if not cfg.rl.rl_training_cuda_graphs:
                    with nvtx_range("rl/offload/grad-buffers", time=True):
                        model_for_grad_offload = (
                            training_model if training_model is not None else model
                        )
                        model_for_grad_offload[0].offload_grad_buffers()
                else:
                    logger.warning(
                        "Gradient buffers will not be offloaded when training cudagraphs are enabled!"
                    )
                with nvtx_range("rl/offload/optimizer-state", time=True):
                    optimizer.offload_to_cpu()

        if cuda_graph_impl != "none" and not cfg.rl.rl_training_cuda_graphs:
            toggle_cuda_graphs(lang_module, cuda_graph_impl)

        torch.cuda.empty_cache()

        inference_interface = get_inference_interface(args, loop, model)
        inference_interface.set_generation_epoch(train_state.iteration)
        loop.run_until_complete(inference_interface.resume())

        logger.debug(f"[{dist.get_rank()}] Entered inference mode")
        yield inference_interface

        with nvtx_range("rl/suspend-engine", time=True):
            loop.run_until_complete(inference_interface.suspend())

        if cuda_graph_impl != "none" and not cfg.rl.rl_training_cuda_graphs:
            toggle_cuda_graphs(lang_module, 'none')

        # Reset drop_and_pad leaked from inference decode
        set_decode_expert_padding(unwrap_model(model[0]), set_to=False)

        # Restore cudagraph scope for training.
        # MoE partial capture requires specific scopes that aren't user-facing.
        set_model_config_attribute(model[0], "cuda_graph_impl", args.cuda_graph_impl)
        set_model_config_attribute(
            model[0], "inference_cuda_graph_scope", args.inference_cuda_graph_scope
        )
        if args.num_experts is not None:
            set_model_config_attribute(
                model[0],
                "cuda_graph_modules",
                [
                    CudaGraphModule.mamba,
                    CudaGraphModule.attn,
                    CudaGraphModule.moe_router,
                    CudaGraphModule.moe_preprocess,
                ],
            )
        else:
            set_model_config_attribute(
                model[0], "cuda_graph_modules", copy.copy(args.cuda_graph_modules)
            )

        # Switch MoE layers to partial CUDA graph capture for training
        if cfg.rl.rl_training_cuda_graphs and args.num_experts is not None:
            transition_moe_cudagraphs(lang_module, 'partial')

        # If this is a separate RL inference model, prefetch weights back to CPU so they
        # don't consume GPU memory during training.
        with nvtx_range("prefetch-inference-model-weights-to-cpu"):
            _maybe_prefetch_separate_inference_model_weights(model_core, to_cpu=True)

        if offload_optimizer_during_inference:
            with nvtx_range("rl/restore-optimizer-after-inference", time=True):
                with nvtx_range("rl/restore/grad-buffers", time=True):
                    model_for_grad_offload = training_model if training_model is not None else model
                    model_for_grad_offload[0].restore_grad_buffers()
                with nvtx_range("rl/restore/optimizer-state", time=True):
                    optimizer.restore_from_cpu()

        # Set training model back to train mode (not inference model if they're separate)
        training_lang_module.train()

        for rotary_module in rotary_modules:
            if isinstance(rotary_module, RotaryEmbedding):
                rotary_module.clear_cache()

        logger.debug(f"[{dist.get_rank()}] Exiting inference mode")


def rl_inference_interface_shutdown():
    global _INFERENCE_INTERFACE
    global _ROLLOUT_GENERATOR
    global _ROLLOUT_PIPELINE

    if _ROLLOUT_GENERATOR is not None:
        loop = get_asyncio_loop()
        loop.run_until_complete(_ROLLOUT_GENERATOR.aclose())
        _ROLLOUT_GENERATOR = None
    _ROLLOUT_PIPELINE = None

    if _INFERENCE_INTERFACE is not None:
        loop = get_asyncio_loop()
        loop.run_until_complete(_INFERENCE_INTERFACE.kill())
        _INFERENCE_INTERFACE = None
    else:
        logger.warning("No inference interface to shutdown. This should not happen.")

    # TODO(rkirby): This is a hack to hard exit. There is a bug that is preventing us from using sys.exit(0).
    # It seem the Flask server has non-daemon threads that are preventing the program from exiting.
    # We need to find a way to gracefully complete all in progress requests and shutdown the Flask server.
    import os
    os._exit(0)


def _pad_nonnull_with_zeros(data: list[Optional[torch.Tensor]], max_len: int) -> torch.Tensor:
    """Pad each element of a list of tensors to the length required.
    Args:
        data: List of tensors to pad.
        max_len: Maximum length to pad to. Must be higher or equal than the max len of the data tensors.
    Returns:
        A padded tensor which is a stacked list of padded input tensors.

    """
    if all(el is None for el in data):
        # All rows are PAD; return an all-zero tensor so that no DP rank stalls.
        return torch.zeros((len(data), max_len))
    padded_data = []
    for chunk in data:
        if chunk is not None:
            padding_size = max_len - len(chunk)
            if padding_size > 0:
                # Pad with zeros (these positions will be masked anyway)
                padded = torch.nn.functional.pad(chunk, (0, padding_size), value=0.0)
                padded_data.append(padded)
            elif padding_size == 0:
                padded_data.append(chunk)
            else:
                raise ValueError("One of the input tensors has larger length than padding max len.")
        else:
            # Create zero tensor for None logprobs
            padded_data.append(torch.zeros(max_len))
    return torch.stack(padded_data)
