# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import logging
import os

import torch

from megatron.core._rank_utils import safe_get_rank
from megatron.training.config import ProfilingConfig
from megatron.training.utils.common_utils import print_rank_0

logger = logging.getLogger(__name__)


def start_memory_history_recording(profiling: ProfilingConfig | None) -> None:
    """Enable the CUDA caching allocator trace so memory snapshots contain history.

    ``torch.cuda.memory._snapshot()`` only includes allocation/free events and
    Python stack context after ``_record_memory_history()`` has been enabled.
    Without this call, dumped snapshots contain only the current live
    allocations — no timeline, no call sites.

    Must be invoked before model construction so every tensor allocation is
    captured. Guarded by ``profile_ranks`` so only ranks that will dump a
    snapshot pay the recording overhead.
    """
    if profiling is None or not profiling.record_memory_history:
        return
    if len(profiling.profile_ranks) != 0:
        if safe_get_rank() not in profiling.profile_ranks:
            return

    torch.cuda.memory._record_memory_history(
        True,
        # Retain up to 100k alloc/free events.
        trace_alloc_max_entries=100_000,
        # Record the Python stack at each event — lets memory_viz show call sites.
        trace_alloc_record_context=True,
    )

    def _oom_observer(device: int, alloc: int, device_alloc: int, device_free: int) -> None:
        """Dump a snapshot on OOM so we can inspect what was live at the failure."""
        rank = safe_get_rank()
        base, ext = os.path.splitext(profiling.memory_snapshot_path)
        filename = f"{base}_oom_rank_{rank}{ext}"
        torch.cuda.memory._dump_snapshot(filename)
        # logger.info so the message reaches stderr on any profiled rank, not just rank 0.
        logger.info(f"[OOM] rank {rank} saved memory snapshot to {filename}")

    torch._C._cuda_attach_out_of_memory_observer(_oom_observer)
    print_rank_0(
        f"Memory history recording enabled (rank {safe_get_rank()}); "
        f"snapshots will be written to '{profiling.memory_snapshot_path}'."
    )


def initialize_moe_expert_fake_quant_weights(model, optimizer) -> None:
    """Publish initial fake-quantized MoE expert weights before step 0 forward.

    Ensures fresh runs, ``--finetune`` / ``--no-load-optim`` runs, eval-only
    runs, and frozen-expert runs (e.g. LoRA / adapter / MTP-only training) all
    begin on the target quantization grid while keeping FP32 optimizer master
    weights unrounded.
    """
    from megatron.core.fp4_utils import is_nvfp4tensor
    from megatron.core.fp8_utils import (
        is_float8tensor,
        is_grouped_tensor_with_quantized_storage,
    )
    from megatron.core.quantization.fake_quant import (
        MOE_EXPERT_FAKE_QUANT_ATTR,
        maybe_fake_quantize_expert_weight,
    )

    has_active_optimizer = optimizer is not None and not getattr(
        optimizer, 'is_stub_optimizer', False
    )
    if has_active_optimizer:
        optimizer.quantize_and_sync_model_params_from_main_params()

    # Publish tagged expert parameters not owned by an active optimizer:
    # all tagged experts when no active optimizer exists (eval-only / stub),
    # or frozen (requires_grad=False) tagged experts alongside trainable params.
    chunks = [model] if isinstance(model, torch.nn.Module) else model
    with torch.no_grad():
        for chunk in chunks:
            for name, param in chunk.named_parameters():
                if getattr(param, MOE_EXPERT_FAKE_QUANT_ATTR, None) is None:
                    continue
                if has_active_optimizer and param.requires_grad:
                    continue
                if (
                    is_float8tensor(param)
                    or is_nvfp4tensor(param)
                    or is_grouped_tensor_with_quantized_storage(param)
                ):
                    raise ValueError(
                        f"Frozen or optimizer-less routed expert parameter '{name}' uses "
                        f"quantized primary storage ({type(param.data).__name__}) and has no "
                        "high-precision master weight to fake-quantize from. Omit "
                        "--fp8-param-gather so frozen experts stay in BF16/FP16, or unfreeze "
                        "the routed experts."
                    )
                maybe_fake_quantize_expert_weight(param)
