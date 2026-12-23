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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/cce825743d2c6f0ae46ea9cf3dce1811d90e4d6d/tests/unit_tests/models/ernie/ernie55_test_utils.py
# Source license: Apache-2.0.

"""Helpers shared by the ERNIE 5.5 CPU unit tests."""

from __future__ import annotations

import importlib
import os
import sys
import types
from typing import Any

import pytest
import torch

_REAL_CURRENT_DEVICE = torch.cuda.current_device

# Test modules written for a single process: they build ERNIE 5.5 layers on CPU in a single-process gloo world, or
# check the files that an HF checkpoint save writes.
SINGLE_PROCESS_MODULES = (
    "test_ernie55_builder.py",
    "test_ernie55_hca.py",
    "test_ernie55_latent_mqa.py",
    "test_ernie55_mappings.py",
    "test_ernie55_mhc_mtp.py",
    "test_ernie55_moe.py",
    "test_ernie55_multimax.py",
)
# Set by test_ernie55_single_process.py for the single-process pytest it runs those modules in.
SINGLE_PROCESS_ENV = "ERNIE55_SINGLE_PROCESS"


def single_process_runs_here() -> bool:
    """Whether the single-process test modules (:data:`SINGLE_PROCESS_MODULES`) run in this process.

    Their fixtures create a single-process gloo world when no default process group exists; their CPU collectives
    and checkpoints need one, and their HF checkpoint saves write files only on global rank 0 of a distributed
    world. Under a ``torch.distributed`` launch, as Megatron-LM's CI runs the unit tests, the ranks share a world,
    and on a GPU host the GPU tests leave an NCCL-only default process group in place (NCCL cannot be set up twice
    in one process). These modules then skip, and ``test_ernie55_single_process.py`` runs them in a separate
    single-process pytest.
    """
    if os.environ.get(SINGLE_PROCESS_ENV) == "1":
        return True
    launched = "TORCHELASTIC_RUN_ID" in os.environ or int(os.environ.get("WORLD_SIZE", "1")) > 1
    return not launched and not torch.cuda.is_available()


SINGLE_PROCESS_SKIP = pytest.mark.skipif(
    not single_process_runs_here(),
    reason="runs in a single-process pytest of its own (test_ernie55_single_process.py)",
)


def consume_pending_cuda_error(device: torch.device | int | str) -> None:
    """Report, and so clear, a CUDA error that a failed kernel probe left pending on ``device``.

    A FlashMLA launch without a kernel image for the GPU (its sparse kernels on H100 in some builds) raises, but
    leaves the error pending: the next PyTorch launch reports it again, in whichever test runs next. Probes that
    catch a failed launch call this, so one throwaway launch reports it here instead.
    """
    try:
        torch.zeros(1, device=device).add_(1)
        torch.cuda.synchronize(device)
    except Exception:  # the pending error itself; the launch after it runs normally
        pass


# The released FP8 checkpoints' quantization_config.
FP8_QUANTIZATION = {
    "activation_scheme": "dynamic",
    "fmt": "e4m3",
    "quant_method": "fp8",
    "scale_fmt": "ue8m0",
    "weight_block_size": [128, 128],
}


def fp8_quantize(
    tensors: dict[str, torch.Tensor], names: list[str], block_size: int
) -> dict[str, torch.Tensor]:
    """``tensors`` with ``names`` stored as the released FP8 checkpoints store their linear weights.

    Each tensor becomes e4m3 with one power-of-two inverse scale per ``block_size`` x ``block_size`` block,
    stored in F32 under ``<name>_scale_inv`` (the ``ue8m0`` scale format); partial blocks at the edges are
    allowed, as in :func:`fp8_reference`.
    """
    quantized = dict(tensors)
    for name in names:
        weight = tensors[name].float()
        blocks = tuple(-(-size // block_size) for size in weight.shape)
        scale_inv = torch.empty(blocks, dtype=torch.float32)
        scaled = torch.empty_like(weight)
        for row in range(blocks[0]):
            for col in range(blocks[1]):
                rows, cols = (
                    slice(row * block_size, (row + 1) * block_size),
                    slice(col * block_size, (col + 1) * block_size),
                )
                amax = weight[rows, cols].abs().amax().clamp(min=2.0**-120)
                scale_inv[row, col] = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
                scaled[rows, cols] = weight[rows, cols] / scale_inv[row, col]
        quantized[name] = scaled.to(torch.float8_e4m3fn)
        quantized[f"{name}_scale_inv"] = scale_inv
    return quantized


def fp8_reference(
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
    block_size: int,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """What an FP8 checkpoint tensor stands for: each block times its inverse scale, in ``dtype``."""
    rows, cols = weight.shape
    scales = scale_inv.repeat_interleave(block_size, 0)[:rows].repeat_interleave(block_size, 1)[
        :, :cols
    ]
    return (weight.float() * scales).to(dtype)


# Callers that must see the real device: torch itself and the Triton runtime it drives.
_DEVICE_AWARE_PACKAGES = ("torch", "triton")


def cpu_current_device() -> int | str:
    """``torch.cuda.current_device`` for CPU tests: ``"cpu"`` for model code, the real index for torch.

    Megatron-Core allocates router buffers, RoPE tables, the compressor APE and the DSA loss tracker
    on ``torch.cuda.current_device()``. The ERNIE 5.5 CPU tests therefore patch it to return ``"cpu"``,
    so they run on CPU even when a GPU is visible. Callers inside torch and Triton get the real device
    index instead. With a visible GPU, the first ``torch.compile`` call checks the device's Triton
    and TMA support through ``current_device()`` and uses the answer as a list index or compares it
    with integers. A blanket ``"cpu"`` would make every compiled Megatron-Core helper fail to trace.
    Without CUDA, those checks never call ``current_device()``.

    Use as ``monkeypatch.setattr(torch.cuda, "current_device", cpu_current_device)``.

    Returns:
        ``"cpu"``, or the real current CUDA device index when the caller is in torch or Triton.
    """
    caller = sys._getframe(1).f_globals.get("__name__", "")
    if caller.partition(".")[0] in _DEVICE_AWARE_PACKAGES:
        return _REAL_CURRENT_DEVICE()
    return "cpu"


class _ModuleProxy:
    """Override selected module attributes without changing the shared module."""

    def __init__(self, module: types.ModuleType, **overrides: Any) -> None:
        self._module = module
        self._overrides = overrides

    def __getattr__(self, name: str) -> Any:
        if name in self._overrides:
            return self._overrides[name]
        return getattr(self._module, name)


def patch_cpu_rotary(monkeypatch: pytest.MonkeyPatch) -> None:
    """Adapt rotary CUDA device queries alongside :func:`cpu_current_device` in CPU tests.

    Newer Core builds a CUDA device from the patched current-device result and probes stream
    capture while caching embeddings. Override only the rotary module's device/capture bindings: retain
    Core's eager cache and embedding math, without claiming CUDA graph coverage or changing
    torch's process-wide device constructor. The caller's monkeypatch restores the binding.
    """
    from megatron.core.models.common.embeddings import rotary_pos_embedding

    def device(*args: Any, **kwargs: Any) -> torch.device:
        if args == ("cuda", "cpu") and not kwargs:
            return torch.device("cpu")
        return torch.device(*args, **kwargs)

    cuda = _ModuleProxy(torch.cuda, is_current_stream_capturing=lambda: False)
    monkeypatch.setattr(
        rotary_pos_embedding, "torch", _ModuleProxy(torch, device=device, cuda=cuda)
    )
    register_constant = getattr(rotary_pos_embedding, "register_capture_constant", None)
    if register_constant is not None:

        def register_capture_constant(tensor: torch.Tensor) -> None:
            # CPU constants have no CUDA graph owner; preserve registration for CUDA tensors.
            if tensor.is_cuda:
                register_constant(tensor)

        monkeypatch.setattr(
            rotary_pos_embedding, "register_capture_constant", register_capture_constant
        )


def mtp_row_loss_oracle(
    logits: torch.Tensor,
    labels: torch.Tensor,
    loss_mask: torch.Tensor,
    cu_seqlens: list[int],
    *,
    depth: int = 1,
) -> float:
    """fp64 per-row loss of MTP ``depth`` (1-based) of a packed ``b = 1`` row, written from the MTP definition.

    Depth ``k`` predicts the target ``k`` positions ahead inside the same document: labels and mask move ``k``
    positions left within each document of ``cu_seqlens``, and the last ``k`` positions of a document get no target.
    The row loss is the masked mean of the token cross entropies.

    Args:
        logits: ``[s, 1, vocab]`` logits of the depth.
        labels: ``[1, s]`` targets aligned with the inputs (``-100`` or any id where ``loss_mask`` is 0).
        loss_mask: ``[1, s]`` 1 for supervised tokens.
        cu_seqlens: Document boundaries of the row.
        depth: MTP depth, 1-based.

    Returns:
        The row's mean MTP cross entropy.
    """
    rolled_labels, rolled_mask = labels.clone(), loss_mask.clone()
    for start, end in zip(cu_seqlens[:-1], cu_seqlens[1:]):
        tail = min(depth, end - start)
        rolled_labels[0, start:end] = torch.cat(
            [labels[0, start + depth : end], labels.new_zeros(tail)]
        )
        rolled_mask[0, start:end] = torch.cat(
            [loss_mask[0, start + depth : end], loss_mask.new_zeros(tail)]
        )
    log_probs = torch.log_softmax(logits.double()[:, 0], dim=-1)
    nll = -log_probs.gather(-1, rolled_labels[0].clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return float((nll * rolled_mask[0].double()).sum() / rolled_mask.double().sum().clamp(min=1))


def mtp_tracked_losses() -> torch.Tensor | None:
    """Every MTP depth's loss in Megatron-Core's MTP tracker (``loss_sums`` on dev, ``loss_values`` on main)."""
    from megatron.core.transformer.multi_token_prediction import MTPLossLoggingHelper

    tracker = MTPLossLoggingHelper.tracker
    return tracker.get("loss_sums", tracker.get("loss_values"))


class CallRecorder:
    """Stand-in for a kernel entry point: records every call and returns ``result(*args, **kwargs)``."""

    def __init__(self, result) -> None:
        self.calls: list[tuple[tuple, dict]] = []
        self.result = result

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.result(*args, **kwargs)


def isolate_fused_dispatch(monkeypatch) -> types.ModuleType:
    """Give a test a clean ERNIE 5.5 fused-op dispatch; ``monkeypatch`` restores the process state afterwards.

    Megatron-Core's ``situ_glu`` bindings and ``cp_utils.apply_thd_cp_local_rope_unfused`` go back to the
    Megatron-Core functions (unwrapped), and the recorded SiTU-GLU scales, the one-time log keys and
    ``FUSED_OP_CALLS`` start empty. Building an ERNIE 5.5 model installs the dispatchers process-wide; without this, a test would
    see the dispatchers and counts of the tests before it.

    Args:
        monkeypatch: The test's ``monkeypatch`` fixture.

    Returns:
        The ``fused_dispatch`` module.
    """
    import collections

    from megatron.bridge.models.ernie.modeling_ernie55 import fused_dispatch

    for site in fused_dispatch.SITU_GLU_SITES:
        module = importlib.import_module(site)
        current = module.situ_glu
        monkeypatch.setattr(module, "situ_glu", getattr(current, "ernie55_eager", current))
    cp_utils = importlib.import_module(fused_dispatch.CP_UTILS_MODULE)
    current = cp_utils.apply_thd_cp_local_rope_unfused
    monkeypatch.setattr(
        cp_utils, "apply_thd_cp_local_rope_unfused", getattr(current, "ernie55_unfused", current)
    )
    monkeypatch.setattr(fused_dispatch, "_STATE", fused_dispatch._DispatchState())
    monkeypatch.setattr(fused_dispatch, "FUSED_OP_CALLS", collections.Counter())
    return fused_dispatch
