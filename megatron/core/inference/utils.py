# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

import asyncio
import contextlib
import gc
import logging
import multiprocessing
import sys
import weakref
from importlib.metadata import PackageNotFoundError, version
from typing import Any, Optional

import torch

from megatron.core.utils import accepts_parameter, get_model_config

try:
    FLASHINFER_JIT_CACHE_VERSION = version("flashinfer-jit-cache")
except PackageNotFoundError:
    FLASHINFER_JIT_CACHE_VERSION = None


def detokenize_tokens(
    tokenizer: Any, tokens: list[int], remove_EOD: bool = True, skip_special_tokens: bool = True
) -> str:
    """Convert token IDs to text using the inference detokenization policy.

    Args:
        tokenizer: Tokenizer that supplies ``detokenize`` and optionally ``eod``.
        tokens: Token IDs to detokenize.
        remove_EOD: Remove trailing end-of-sequence tokens before detokenization: every id in
            ``model_eos_token_ids``, which also stops generation.
        skip_special_tokens: Pass special-token removal through when supported.

    Returns:
        The decoded text.
    """
    if not tokens:
        return ""

    if remove_EOD:
        eos_token_ids = model_eos_token_ids(tokenizer)
        while tokens and tokens[-1] in eos_token_ids:
            tokens = tokens[:-1]
    if not tokens:
        return ""

    if accepts_parameter(tokenizer.detokenize, "skip_special_tokens"):
        return tokenizer.detokenize(tokens, skip_special_tokens=skip_special_tokens)
    return tokenizer.detokenize(tokens)


def get_language_model(model: torch.nn.Module) -> torch.nn.Module:
    """Return the language model: the one a multimodal wrapper holds, or the model itself.

    Multimodal wrappers (e.g. LLaVAModel) keep the language model under ``language_model``.
    Inference code that reads language-model state (vocab size, MTP block, embedding) resolves
    it here rather than checking for a specific wrapper class.
    """
    language_model = getattr(model, "language_model", None)
    return model if language_model is None else language_model


def lm_head_can_emit(output_layer: torch.nn.Module, dtype: torch.dtype) -> bool:
    """Whether the LM head `output_layer` can emit logits in `dtype`."""
    if dtype == output_layer.config.params_dtype:
        return True
    # Deferred to avoid import loops.
    from megatron.core.extensions.transformer_engine import te_general_gemm
    from megatron.core.tensor_parallel.layers import ColumnParallelLinear
    from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
        is_batch_invariant_mode_enabled,
    )

    # Batch-invariant mode guarantees logits bitwise-identical to the training forward.
    if is_batch_invariant_mode_enabled():
        return False
    return te_general_gemm is not None and isinstance(output_layer, ColumnParallelLinear)


def model_eos_token_ids(tokenizer: Any) -> frozenset:
    """Return the model-level EOS token IDs.

    Honors `generation_config.eos_token_id` (which HF may declare as a LIST, e.g.
    `[2, 11]`) in addition to the tokenizer's single `eod`. The generation_config is
    read off the tokenizer if present (HF tokenizers attach it; other tokenizers
    won't).
    """
    ids = set()
    eod = getattr(tokenizer, "eod", None)
    if eod is not None:
        ids.add(int(eod))
    gen_cfg = getattr(tokenizer, "generation_config", None)
    if isinstance(gen_cfg, dict):
        eos = gen_cfg.get("eos_token_id")
        if isinstance(eos, int) and not isinstance(eos, bool):
            ids.add(eos)
        elif isinstance(eos, (list, tuple)):
            ids.update(int(e) for e in eos if isinstance(e, int) and not isinstance(e, bool))
    return frozenset(ids)


class InferenceMode:
    """Process-wide flag indicating whether an inference engine is currently using the model.

    Modules that need to distinguish between inference and non-inference (e.g. training,
    RL logprobs) paths should read `InferenceMode.is_active()` rather than relying on
    `self.training`, `torch.is_grad_enabled()`, or `inference_context is not None`.
    """

    _is_active: bool = False
    _use_bounded_mxfp8_rows: bool = False

    @classmethod
    def is_active(cls) -> bool:
        """Return True while an inference engine is currently using the model."""
        return cls._is_active

    @classmethod
    def set_active(cls) -> None:
        """Mark the inference engine active and reset its phase to the safe default."""
        cls._is_active = True
        cls._use_bounded_mxfp8_rows = False

    @classmethod
    def set_bounded_mxfp8_rows(cls, enabled: bool) -> None:
        """Select bounded FlashInfer MXFP8 rows for the current inference step."""
        cls._use_bounded_mxfp8_rows = enabled

    @classmethod
    def use_bounded_mxfp8_rows(cls) -> bool:
        """Return whether the current step may use the configured bounded row prefix."""
        return cls._use_bounded_mxfp8_rows

    @classmethod
    @contextlib.contextmanager
    def bounded_mxfp8_rows(cls, enabled: bool):
        """Select bounded rows for the forwards in the `with` block, then restore the setting."""
        previous = cls._use_bounded_mxfp8_rows
        cls._use_bounded_mxfp8_rows = enabled
        try:
            yield
        finally:
            cls._use_bounded_mxfp8_rows = previous

    @classmethod
    def unset_active(cls) -> None:
        """Mark the inference engine as inactive. Idempotent."""
        cls._is_active = False
        cls._use_bounded_mxfp8_rows = False

    @classmethod
    @contextlib.contextmanager
    def active(cls):
        """Context manager: set the flag for the duration of the `with` block."""
        cls.set_active()
        try:
            yield
        finally:
            cls.unset_active()


class DeferredFullGC:
    """Process-wide switch that stops CPython's automatic full garbage collections.

    `defer_full` keeps CPython's automatic collection of young objects and stops its full
    collections for as long as the engine serves. A full collection walks every live
    container object of the process - that is to say, every request in flight, every record,
    etcetera. This is on the host's critical path and takes a very long time.
    Nothing is lost by skipping full garbage collection: young-object garbage collection
    has been observed to be sufficient to avoid memory leaks.

    An engine with `gc_mode="defer_full"` sets it at start and on `resume()`, and unsets it on
    `suspend()` and `shutdown()`. The collector's thresholds are process-wide, so is this state.
    """

    # CPython's generation-2 threshold while full collections are deferred.
    # This is meant to represent a very high-water mark.
    DEFERRED_THRESHOLD: int = 2**31 - 1
    # The generation-2 threshold that `set_active` replaced; None while inactive.
    _replaced_threshold: Optional[int] = None

    @classmethod
    def is_active(cls) -> bool:
        """Return True while automatic full collections are deferred."""
        return cls._replaced_threshold is not None

    @classmethod
    def set_active(cls) -> None:
        """Stop CPython's automatic full collections. Idempotent."""
        if cls.is_active():
            return
        threshold0, threshold1, cls._replaced_threshold = gc.get_threshold()
        gc.set_threshold(threshold0, threshold1, cls.DEFERRED_THRESHOLD)

    @classmethod
    def collect_if_due(cls) -> None:
        """Run the deferred full collection, if one is due, while the engine is idle."""
        if cls.is_active() and gc.get_count()[2] > cls._replaced_threshold:
            gc.collect()

    @classmethod
    def unset_active(cls) -> int:
        """Restore CPython's automatic full collections and run the deferred one. Idempotent.

        Returns:
            int: The number of unreachable objects the collection found; 0 when inactive.
        """
        if not cls.is_active():
            return 0
        threshold0, threshold1, _ = gc.get_threshold()
        gc.set_threshold(threshold0, threshold1, cls._replaced_threshold)
        cls._replaced_threshold = None
        # Reference cycles that outlived the young generations have waited for this collection.
        return gc.collect()
def mtp_cuda_graph_key(prefix: str, padded_count: int, depth: int | None) -> tuple:
    """Return the CUDA graph key of an MTP draft forward.

    A captured graph fixes whether its FlashInfer MoE kernels process only the bounded rows, so
    the key includes the setting in effect (InferenceMode); draft forwards always run with
    DynamicInferenceContext.mtp_draft_moe_rows_bounded.

    Args:
        prefix (str): "mtp" for the cache-free graphs, "mtp_kv" for the KV-aware ones.
        padded_count (int): Requests the forward is padded to.
        depth (int | None): MTP depth, or None for a repeated MTP layer.
    """
    return (prefix, padded_count, depth, InferenceMode.use_bounded_mxfp8_rows())


def get_moe_dp_replica_count(config) -> int:
    """Return how many data-parallel replicas share the inference MoE token collectives.

    The inference MoE dispatchers gather and scatter tokens over the expert tensor-and-model
    parallel (tp_ep) group of expert_tensor_parallel_size * expert_model_parallel_size ranks.
    The ranks of one attention TP group serve the same requests. TP is the innermost dimension
    of both the attention and the expert rank layouts, so tp_ep lies inside one attention TP
    group when its size divides TP, and is made of whole TP groups when TP divides its size.

    With more than one replica the tp_ep ranks serve different requests: they must step in
    lockstep (an idle rank runs dummy steps that issue every MoE collective its peers issue),
    and a decode-only step gathers the decode tokens of every replica.

    Args:
        config: Model config holding the tensor, expert-tensor and expert parallel sizes.

    Returns:
        int: The number of replicas, at least 1.

    Raises:
        ValueError: If neither size divides the other. Some tp_ep groups then hold part of an
            attention TP group, whose ranks would join different engine consensus groups and
            could not be kept in lockstep.
    """
    tp_size = config.tensor_model_parallel_size
    tp_ep_size = config.expert_tensor_parallel_size * config.expert_model_parallel_size
    if tp_size % tp_ep_size and tp_ep_size % tp_size:
        raise ValueError(
            "Inference needs each expert tensor-and-model-parallel group to lie inside one "
            "tensor-parallel group or to be made of whole ones, so tensor_model_parallel_size "
            "and expert_tensor_parallel_size * expert_model_parallel_size must divide one "
            f"another (got TP={tp_size}, ETP={config.expert_tensor_parallel_size}, "
            f"EP={config.expert_model_parallel_size})."
        )
    return max(1, tp_ep_size // tp_size)


def device_memory_summary() -> str:
    """One-line GPU memory summary for torch_memory_saver logging."""
    dev = torch.cuda.current_device()
    stats = torch.cuda.memory_stats(dev)
    try:
        segs = torch.cuda.memory_snapshot(include_traces=False)
    except TypeError:  # include_traces was added in PyTorch 2.11
        segs = torch.cuda.memory_snapshot()
    M = 1024**2
    private = sum(
        s.get("active_size", 0)
        for s in segs
        if s.get("device", dev) == dev and tuple(s.get("segment_pool_id", (0, 0))) != (0, 0)
    )
    alloc = stats.get("allocated_bytes.all.current", 0)
    resv = stats.get("reserved_bytes.all.current", 0)
    dev_mem = torch.cuda.device_memory_used()
    return (
        f"alloc={alloc/M:.0f}MiB private={private/M:.0f}MiB "
        f"resv-alloc={(resv-alloc)/M:.0f}MiB resv={resv/M:.0f}MiB dev_mem={dev_mem/M:.0f}MiB"
    )


class Counter:
    """A simple counter class

    This class is responsible for assigning request ids to incoming requests
    """

    def __init__(self, start: int = 0) -> None:
        self.counter = start

    def __next__(self) -> int:
        i = self.counter
        self.counter += 1
        return i

    def reset(self) -> None:
        """Reset counter"""
        self.counter = 0


def get_attention_mask(seq_length: int) -> torch.Tensor:
    """Constructs an attention mask given the input sequence length."""
    attention_mask = torch.tril(
        torch.ones((1, seq_length, seq_length), device=torch.cuda.current_device())
    ).view(1, 1, seq_length, seq_length)

    # Convert to boolean
    attention_mask = attention_mask < 0.5

    return attention_mask


# Initialize cache for sequence parallel modules
moe_layer_cache = None
_moe_metadata_sync_initialized = False
_moe_layer_cache_owner = None


def _init_moe_expert_cache(model):
    """
    Initialize the cache of MoE layers once
    """
    from megatron.core.transformer.moe.moe_layer import MoELayer

    global moe_layer_cache, _moe_layer_cache_owner, _moe_metadata_sync_initialized
    cached_owner = _moe_layer_cache_owner() if _moe_layer_cache_owner is not None else None
    if moe_layer_cache is not None and (_moe_layer_cache_owner is None or cached_owner is model):
        return  # already initialized

    # Cache for moe layers.
    moe_layer_cache = []
    seen_modules = set()

    def walk(module):
        # Collect from MoELayer fields
        if isinstance(module, MoELayer):
            oid = id(module)
            if oid not in seen_modules:
                moe_layer_cache.append(module)
                seen_modules.add(oid)

        for child in module.children():
            walk(child)

    walk(model)
    _moe_layer_cache_owner = weakref.ref(model)
    _moe_metadata_sync_initialized = False


def set_moe_metadata_sync(model) -> None:
    """Set _runs_metadata_sync on inference dispatchers.

    The dispatcher metadata (the valid-token count the experts read and, at EP > 1, the
    per-rank token layout) describes the rows of one forward pass, so exactly one dispatcher
    per forward fires update_metadata: that of the first inference MoE layer of the main model
    forward, and of each MTP layer. Speculative decoding runs every MTP layer as a forward
    of its own (`forward_single_position`) on request-shaped rows, without the decoder's MoE
    layers. All other layers skip it to avoid redundant collective calls.
    Must be called once after the model is built and put into eval mode.
    """
    from megatron.core.transformer.multi_token_prediction import MultiTokenPredictionLayer

    global moe_layer_cache, _moe_metadata_sync_initialized
    _init_moe_expert_cache(model)
    if _moe_metadata_sync_initialized:
        return
    if moe_layer_cache is None:
        _init_moe_expert_cache(model)
    # The forward each MoE layer runs in: its MTP layer, or None for the main forward.
    forward_of = {}
    for module in model.modules():
        if isinstance(module, MultiTokenPredictionLayer):
            for submodule in module.modules():
                forward_of[id(submodule)] = id(module)
    synced_forwards = set()
    for moe_layer in moe_layer_cache:
        forward = forward_of.get(id(moe_layer))
        dispatcher = getattr(moe_layer, '_inference_token_dispatcher', None)
        if dispatcher is not None:
            dispatcher._runs_metadata_sync = forward not in synced_forwards
            synced_forwards.add(forward)
    _moe_metadata_sync_initialized = True


def set_decode_expert_padding(model, set_to: bool = False, capacity_factor: int = None):
    """
    Toggle MoE drop-and-pad for decode.

    Applies ``capacity_factor`` to the router and all token dispatchers so
    decode runs with fixed shapes (CUDA graph-safe). When enabling
    (``set_to=True``), clears variable-size dispatcher metadata from prefill.
    For no-drop decode, use ``capacity_factor = num_moe_experts / moe_router_topk``.

    Args:
    - model: Module containing MoE layers.
    - set_to: Enable (True) or disable (False) padding.
    - capacity_factor: Capacity scaling shared by router and dispatchers.
    """
    global moe_layer_cache
    _init_moe_expert_cache(model)

    cfg = get_model_config(model)

    # Flip global/config knobs read by the router
    cfg.moe_pad_expert_input_to_capacity = bool(set_to)
    cfg.moe_expert_capacity_factor = capacity_factor

    # Update all token dispatchers
    for moe_layer in moe_layer_cache:

        dispatcher = moe_layer.token_dispatcher
        # turn padding on/off
        dispatcher.drop_and_pad = bool(set_to)

        # make sure attribute exists even if class didn't define it
        setattr(dispatcher, "moe_expert_capacity_factor", capacity_factor)

        # Check fliping the modules config
        if hasattr(dispatcher, "config"):
            dispatcher.config.moe_pad_expert_input_to_capacity = bool(set_to)
            dispatcher.config.moe_expert_capacity_factor = capacity_factor

        if set_to:
            # clear any variable-size metadata from dropless prefill
            for attr in (
                "input_splits",
                "output_splits",
                "output_splits_tp",
                "tokens_per_expert",
                "num_global_tokens_per_local_expert",
                "reversed_local_input_permutation_mapping",
                "capacity",
            ):
                if hasattr(dispatcher, attr):
                    setattr(dispatcher, attr, None)
            if hasattr(dispatcher, "cuda_sync_point"):
                dispatcher.cuda_sync_point = "no_sync"

        router = moe_layer.router
        setattr(router, "moe_expert_capacity_factor", capacity_factor)
        if hasattr(router, "config"):
            router.config.moe_expert_capacity_factor = capacity_factor
            router.config.moe_pad_expert_input_to_capacity = bool(set_to)


def check_flashinfer_jit_cache_installed(log_version: bool = False):
    """Verify that the flashinfer-jit-cache package is installed.

    The flashinfer-jit-cache package provides pre-compiled CUTLASS fused MoE kernels
    so they don't need to be JIT-compiled at runtime. This avoids a multi-minute
    compilation step during CUDA graph warmup.

    Raises:
        RuntimeError: If flashinfer-jit-cache is not installed and CUDA version is 12 or 13.
    """
    if FLASHINFER_JIT_CACHE_VERSION is not None:
        if log_version:
            logging.info(
                f"Found flashinfer-jit-cache {FLASHINFER_JIT_CACHE_VERSION} with "
                "pre-compiled CUTLASS kernels."
            )
        return

    cuda_major = torch.version.cuda.split(".")[0] if torch.version.cuda else None

    if cuda_major == "12":
        install_cmd = (
            "Install it with:\n\npip install flashinfer-jit-cache "
            "--index-url https://flashinfer.ai/whl/cu129\n"
        )
    elif cuda_major == "13":
        install_cmd = (
            "Install the 'inference' extra (e.g. `uv sync --extra inference`), or install "
            "it with:\n\npip install flashinfer-jit-cache "
            "--index-url https://flashinfer.ai/whl/cu130\n"
        )
    else:
        install_cmd = ""

    raise RuntimeError(
        "The 'flashinfer-jit-cache' package is required for expert parallel inference "
        f"but is not installed. {install_cmd}"
    )


def tensor_swap(x, src_idxs, dst_idxs):
    """
    Swap x[src_idxs] and x[dst_idxs]
    """
    x[dst_idxs], x[src_idxs] = x[src_idxs], x[dst_idxs]


async def await_process_call(call, process: multiprocessing.Process, timeout: float = 1.0):
    """Repeatedly wait for a multiprocessing callable to resolve, aborting upon process failure.

    Note that the timeout in this function is only for checking process liveness.
    Its value should be set to a relatively high number. The only problem a high timeout
    introduces is that an error is raised slighly later.
    The timeout does not have any effect on the event-waiting, only on process failure detection.

    Args:
        event: The multiprocessing event to wait on.
        process: The process to monitor for failure.
        timeout: The timeout for each wait iteration in seconds.
    """
    while True:
        if await asyncio.to_thread(call, timeout):
            return
        if not process.is_alive():
            raise RuntimeError(
                f"Process {process.name} (pid {process.pid}) has exited unexpectedly."
            )


# Compatibility for Python < 3.13 asyncio Queue functionality.
# This is necessary because asyncio Queues are broken in Python < 3.13.
if sys.version_info < (3, 13):

    _SHUTDOWN_SENTINEL = object()

    class asyncio_QueueShutDown(Exception):
        """Compatibility exception for Python < 3.13."""

        pass

    class asyncio_Queue(asyncio.Queue):
        """An asyncio.Queue with Python 3.13 compatibility features for Python < 3.13."""

        def __init__(self, maxsize: int = 0):
            super().__init__(maxsize)
            self._is_shutdown = False

        async def get(self):
            """Get an item from the queue with Python < 3.13 compatibility."""
            if self._is_shutdown and self.empty():
                raise asyncio_QueueShutDown
            ret = await super().get()
            if ret is _SHUTDOWN_SENTINEL:
                super().put_nowait(_SHUTDOWN_SENTINEL)
                super().task_done()
                raise asyncio_QueueShutDown
            return ret

        def put_nowait(self, item):
            """Put an item into the queue without blocking"""
            if self._is_shutdown:
                raise asyncio_QueueShutDown
            if item is _SHUTDOWN_SENTINEL:
                raise ValueError(f"{item} is reserved for shutdown purposes for Python < 3.13")
            super().put_nowait(item)

        def shutdown(self):
            """Shutdown the queue for Python < 3.13.

            Note that the listening side of the queue can continue to get old data
            off the queue even after it has already been shutdown. The listener only
            shutdowns when the queue is BOTH shutdown AND empty.
            """
            if not self._is_shutdown:
                super().put_nowait(_SHUTDOWN_SENTINEL)
                super().task_done()
                self._is_shutdown = True

else:
    asyncio_QueueShutDown = asyncio.QueueShutDown
    asyncio_Queue = asyncio.Queue
